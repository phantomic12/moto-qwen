// Independent llama.cpp BF16-weight reference for the PPL gates.
// Modes:
//   ref_llama_ppl MODEL tok TEXTFILE OUTTOK
//   ref_llama_ppl MODEL score TOKFILE B OUTRESULT
// score runs tokens 0..B-1 and sums -log p(tok[i+1] | tok[0..i])
// for i = 0..B-1, the same definition as the Blood PPL mode.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

static std::vector<unsigned char> read_bytes(const std::string & p) {
    FILE * f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot read %s\n", p.c_str()); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<unsigned char> b((size_t)n);
    if (n > 0 && fread(b.data(), 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "short read %s\n", p.c_str()); exit(1); }
    fclose(f);
    return b;
}

static void write_file(const std::string & p, const void * data, size_t n) {
    FILE * f = fopen(p.c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", p.c_str()); exit(1); }
    if (n > 0) fwrite(data, 1, n, f);
    fclose(f);
}

static std::vector<int32_t> read_tokens(const std::string & p) {
    auto b = read_bytes(p);
    if (b.size() % 4 != 0) { fprintf(stderr, "bad token file %s\n", p.c_str()); exit(1); }
    size_t n = b.size() / 4;
    std::vector<int32_t> t(n);
    memcpy(t.data(), b.data(), b.size());
    return t;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: ref_llama_ppl MODEL tok TEXTFILE OUTTOK | score TOKFILE B OUTRESULT\n");
        return 2;
    }
    std::string mode = argv[2];
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    if (mode == "tok") mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    if (mode == "tok") {
        if (argc != 5) { fprintf(stderr, "usage: tok TEXTFILE OUTTOK\n"); return 2; }
        auto b = read_bytes(argv[3]);
        std::vector<llama_token> toks(4096);
        int nt = llama_tokenize(vocab, (const char *)b.data(), (int)b.size(), toks.data(), (int)toks.size(), false, true);
        if (nt < 0) {
            toks.resize((size_t)(-nt));
            nt = llama_tokenize(vocab, (const char *)b.data(), (int)b.size(), toks.data(), (int)toks.size(), false, true);
        }
        if (nt < 0) { fprintf(stderr, "tokenize failed: %d\n", nt); return 1; }
        toks.resize(nt);
        write_file(argv[4], toks.data(), toks.size() * sizeof(llama_token));
        printf("tokens: %d\n", nt);
    } else if (mode == "score" || mode == "score3") {
        bool score3 = (mode == "score3");
        if ((!score3 && argc != 6) || (score3 && argc != 5)) { fprintf(stderr, "usage: score TOKFILE B OUTRESULT | score3 TOKFILE OUTRESULT\n"); return 2; }
        auto toks = read_tokens(argv[3]);
        int B = score3 ? 1024 : atoi(argv[4]);
        if (B <= 0 || (size_t)B + 1u > toks.size()) { fprintf(stderr, "bad B=%d for %zu tokens\n", B, toks.size()); return 1; }
        int nth = 8;
        const char * e = getenv("Q4_THREADS");
        if (e) nth = atoi(e);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 2048;
        cp.n_batch = 1024;
        cp.n_ubatch = 1024;
        cp.n_threads = nth;
        cp.n_threads_batch = nth;
        cp.type_k = GGML_TYPE_F32;
        cp.type_v = GGML_TYPE_F32;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }
        llama_batch batch = llama_batch_init(B, 0, 1);
        batch.n_tokens = B;
        for (int i = 0; i < B; ++i) {
            batch.token[i] = toks[i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        int rc = llama_decode(ctx, batch);
        if (rc != 0) { fprintf(stderr, "decode failed rc=%d\n", rc); return 1; }
        int nv = llama_vocab_n_tokens(vocab);
        double sum = 0.0;
        const char * outpath = score3 ? argv[4] : argv[5];
        FILE * f = score3 ? fopen(outpath, "w") : nullptr;
        for (int i = 0; i < B; ++i) {
            const float * lg = llama_get_logits_ith(ctx, i);
            if (!lg) { fprintf(stderr, "missing logits %d\n", i); return 1; }
            double mx = -1e300;
            for (int v = 0; v < nv; ++v) if ((double)lg[v] > mx) mx = (double)lg[v];
            double se = 0.0;
            for (int v = 0; v < nv; ++v) se += exp((double)lg[v] - mx);
            int tgt = toks[i + 1];
            sum += mx + log(se) - (double)lg[tgt];
            int count = i + 1;
            if (score3 && (count == 31 || count == 255 || count == 1024)) {
                double nll = sum / (double)count;
                double ppl = exp(nll);
                if (f) fprintf(f, "ref_result: count=%d sum_nll=%.17g nll_per_token=%.17g ppl=%.17g\n", count, sum, nll, ppl);
                printf("ref_result: count=%d sum_nll=%.17g nll_per_token=%.17g ppl=%.17g\n", count, sum, nll, ppl);
                fflush(stdout);
            }
        }
        if (f) fclose(f);
        if (!score3) {
            double nll = sum / (double)B;
            double ppl = exp(nll);
            FILE * fo = fopen(argv[5], "w");
            if (fo) {
                fprintf(fo, "ref_result: count=%d sum_nll=%.17g nll_per_token=%.17g ppl=%.17g\n", B, sum, nll, ppl);
                fclose(fo);
            }
            printf("ref_result: count=%d sum_nll=%.17g nll_per_token=%.17g ppl=%.17g\n", B, sum, nll, ppl);
        }
        llama_batch_free(batch);
        llama_free(ctx);
    } else if (mode == "multi") {
        // ref_llama_ppl MODEL multi OUTRESULT TOKFILE [TOKFILE ...]
        if (argc < 5) { fprintf(stderr, "usage: multi OUTRESULT TOKFILE [TOKFILE ...]\n"); return 2; }
        struct Set { std::string path, name; std::vector<int32_t> toks; int B; };
        std::vector<Set> sets;
        for (int a = 4; a < argc; ++a) {
            Set s;
            s.path = argv[a];
            size_t slash = s.path.find_last_of("/\\");
            s.name = (slash == std::string::npos) ? s.path : s.path.substr(slash + 1);
            s.toks = read_tokens(s.path);
            if (s.toks.size() < 2) { fprintf(stderr, "short token file %s\n", s.path.c_str()); return 1; }
            s.B = (int)s.toks.size() - 1;
            if (s.B > 1024) { fprintf(stderr, "set too long %s B=%d\n", s.path.c_str(), s.B); return 1; }
            sets.push_back(std::move(s));
        }
        int nth = 8;
        const char * e = getenv("Q4_THREADS");
        if (e) nth = atoi(e);
        int max_batch = 2048;
        const char * be = getenv("Q4_REF_BATCH");
        if (be) max_batch = atoi(be);
        if (max_batch < 256 || max_batch > 8192) { fprintf(stderr, "bad Q4_REF_BATCH\n"); return 1; }
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = (uint32_t)(max_batch * 2);
        cp.n_batch = (uint32_t)max_batch;
        cp.n_ubatch = (uint32_t)max_batch;
        cp.n_seq_max = 4;
        cp.n_threads = nth;
        cp.n_threads_batch = nth;
        cp.type_k = GGML_TYPE_F32;
        cp.type_v = GGML_TYPE_F32;
        cp.kv_unified = false;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }
        int nv = llama_vocab_n_tokens(vocab);
        FILE * fo = fopen(argv[3], "w");
        if (!fo) { fprintf(stderr, "cannot write %s\n", argv[3]); return 1; }
        size_t idx = 0;
        while (idx < sets.size()) {
            std::vector<size_t> grp;
            int total = 0;
            while (idx < sets.size() && grp.size() < 4 && total + sets[idx].B <= max_batch) {
                total += sets[idx].B;
                grp.push_back(idx);
                idx++;
            }
            if (grp.empty()) { fprintf(stderr, "cannot batch set %s\n", sets[idx].path.c_str()); return 1; }
            llama_memory_clear(llama_get_memory(ctx), true);
            llama_batch batch = llama_batch_init(total, 0, (int)grp.size());
            batch.n_tokens = total;
            int t = 0;
            for (size_t gi = 0; gi < grp.size(); ++gi) {
                Set & s = sets[grp[gi]];
                for (int p = 0; p < s.B; ++p) {
                    batch.token[t] = s.toks[p];
                    batch.pos[t] = p;
                    batch.n_seq_id[t] = 1;
                    batch.seq_id[t][0] = (llama_seq_id)gi;
                    batch.logits[t] = 1;
                    t++;
                }
            }
            int rc = llama_decode(ctx, batch);
            if (rc != 0) { fprintf(stderr, "multi decode failed rc=%d\n", rc); return 1; }
            t = 0;
            for (size_t gi = 0; gi < grp.size(); ++gi) {
                Set & s = sets[grp[gi]];
                double sum = 0.0;
                for (int p = 0; p < s.B; ++p) {
                    const float * lg = llama_get_logits_ith(ctx, t);
                    if (!lg) { fprintf(stderr, "missing logits %s pos %d\n", s.name.c_str(), p); return 1; }
                    double mx = -1e300;
                    for (int v = 0; v < nv; ++v) if ((double)lg[v] > mx) mx = (double)lg[v];
                    double se = 0.0;
                    for (int v = 0; v < nv; ++v) se += exp((double)lg[v] - mx);
                    int tgt = s.toks[p + 1];
                    sum += mx + log(se) - (double)lg[tgt];
                    t++;
                }
                double nll = sum / (double)s.B;
                double ppl = exp(nll);
                fprintf(fo, "ref_result: set=%s B=%d sum_nll=%.17g nll_per_token=%.17g ppl=%.17g\n",
                        s.name.c_str(), s.B, sum, nll, ppl);
                fflush(fo);
                printf("ref_result: set=%s B=%d sum_nll=%.17g nll_per_token=%.17g ppl=%.17g\n",
                       s.name.c_str(), s.B, sum, nll, ppl);
                fflush(stdout);
            }
            llama_batch_free(batch);
        }
        fclose(fo);
        llama_free(ctx);
    } else {
        fprintf(stderr, "bad mode %s\n", mode.c_str());
        return 2;
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
