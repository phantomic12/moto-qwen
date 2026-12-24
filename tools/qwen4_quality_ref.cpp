// llama.cpp quality reference for Qwen4: tokenize fixed text, score a
// 255-token window (perplexity), sample 64 tokens at low temperature, detok.
// Usage:
//   qwen4_quality_ref MODEL tok TEXTFILE OUTTOK
//   qwen4_quality_ref MODEL perplex TOKFILE WINDOW OUTRESULT
//   qwen4_quality_ref MODEL gen TOKFILE OUTIDS MAXGEN
//   qwen4_quality_ref MODEL detok IDSFILE OUTFILE
#include "llama.h"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>

static const int WIN = 255;
static const double TEMP = 0.2;
static const uint32_t SEED = 12345u;
static const int STOP_A = 248044;
static const int STOP_B = 248046;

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

static std::vector<int32_t> read_text_ids(const std::string & p) {
    std::ifstream in(p);
    if (!in) { fprintf(stderr, "cannot read %s\n", p.c_str()); exit(1); }
    std::vector<int32_t> ids;
    long long v;
    while (in >> v) ids.push_back((int32_t)v);
    return ids;
}

static llama_model * load_model(const char * path, const llama_vocab ** vocab, int * nv) {
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(path, mp);
    if (!model) { fprintf(stderr, "model load failed\n"); exit(1); }
    *vocab = llama_model_get_vocab(model);
    *nv = llama_vocab_n_tokens(*vocab);
    return model;
}

static llama_context * make_ctx(llama_model * model) {
    int nth = 4;
    const char * e = getenv("Q4_THREADS");
    if (e) nth = atoi(e);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = nth;
    cp.n_threads_batch = nth;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); exit(1); }
    return ctx;
}

static int sample_lcg(const float * logits, int nv, uint32_t & rng) {
    double mx = -1e300;
    for (int v = 0; v < nv; ++v) if ((double)logits[v] > mx) mx = (double)logits[v];
    double sum = 0.0;
    for (int v = 0; v < nv; ++v) {
        sum += exp(((double)logits[v] - mx) / TEMP);
    }
    rng = rng * 1664525u + 1013904223u;
    double u = (double)rng / 4294967296.0;
    double target = u * sum;
    double cum = 0.0;
    int chosen = nv - 1;
    for (int v = 0; v < nv; ++v) {
        cum += exp(((double)logits[v] - mx) / TEMP);
        if (cum >= target) { chosen = v; break; }
    }
    return chosen;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: qwen4_quality_ref MODEL tok|perplex|gen|detok ...\n");
        return 2;
    }
    std::string mode = argv[2];
    const llama_vocab * vocab = nullptr;
    int nv = 0;
    llama_model * model = load_model(argv[1], &vocab, &nv);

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
    } else if (mode == "perplex") {
        if (argc != 6) { fprintf(stderr, "usage: perplex TOKFILE WINDOW OUTRESULT\n"); return 2; }
        auto toks = read_tokens(argv[3]);
        int window = atoi(argv[4]);
        int start = window * WIN;
        if (start + WIN >= (int)toks.size()) { fprintf(stderr, "window %d out of range for %zu tokens\n", window, toks.size()); return 1; }
        llama_context * ctx = make_ctx(model);
        llama_batch batch = llama_batch_init(WIN, 0, 1);
        batch.n_tokens = WIN;
        for (int i = 0; i < WIN; ++i) {
            batch.token[i] = toks[start + i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        int rc = llama_decode(ctx, batch);
        if (rc != 0) { fprintf(stderr, "decode failed rc=%d\n", rc); return 1; }
        double nll = 0.0;
        for (int i = 0; i < WIN; ++i) {
            const float * lg = llama_get_logits_ith(ctx, i);
            if (!lg) { fprintf(stderr, "missing logits %d\n", i); return 1; }
            double mx = -1e300;
            for (int v = 0; v < nv; ++v) if ((double)lg[v] > mx) mx = (double)lg[v];
            double sum = 0.0;
            for (int v = 0; v < nv; ++v) sum += exp((double)lg[v] - mx);
            double logz = mx + log(sum);
            int target = toks[start + i + 1];
            nll += logz - (double)lg[target];
        }
        double ppl = exp(nll / (double)WIN);
        FILE * f = fopen(argv[5], "w");
        if (f) {
            fprintf(f, "engine llama window %d start %d count %d sum_nll %.9f nll_per_token %.9f ppl %.9f\n",
                    window, start, WIN, nll, nll / (double)WIN, ppl);
            fclose(f);
        }
        printf("engine llama window %d start %d count %d sum_nll %.9f nll_per_token %.9f ppl %.9f\n",
               window, start, WIN, nll, nll / (double)WIN, ppl);
        llama_batch_free(batch);
        llama_free(ctx);
    } else if (mode == "gen") {
        if (argc != 6) { fprintf(stderr, "usage: gen TOKFILE OUTIDS MAXGEN\n"); return 2; }
        auto toks = read_tokens(argv[3]);
        int maxgen = atoi(argv[5]);
        llama_context * ctx = make_ctx(model);
        llama_batch batch = llama_batch_get_one(toks.data(), (int)toks.size());
        int rc = llama_decode(ctx, batch);
        if (rc != 0) { fprintf(stderr, "prompt decode failed rc=%d\n", rc); return 1; }
        const float * lg = llama_get_logits_ith(ctx, -1);
        std::vector<int32_t> gen;
        uint32_t rng = SEED;
        for (int step = 0; step < maxgen; ++step) {
            int tok = sample_lcg(lg, nv, rng);
            if (tok == STOP_A || tok == STOP_B) break;
            gen.push_back(tok);
            if (step + 1 == maxgen) break;
            llama_token t = tok;
            llama_batch b1 = llama_batch_get_one(&t, 1);
            rc = llama_decode(ctx, b1);
            if (rc != 0) { fprintf(stderr, "decode failed rc=%d\n", rc); return 1; }
            lg = llama_get_logits_ith(ctx, -1);
        }
        FILE * f = fopen(argv[4], "w");
        if (f) {
            for (int32_t t : gen) fprintf(f, "%d\n", (int)t);
            fclose(f);
        }
        printf("gen_ids:");
        for (int32_t t : gen) printf(" %d", (int)t);
        printf("\n");
        llama_free(ctx);
    } else if (mode == "detok") {
        if (argc != 5) { fprintf(stderr, "usage: detok IDSFILE OUTFILE\n"); return 2; }
        auto ids = read_text_ids(argv[3]);
        std::vector<llama_token> toks(ids.begin(), ids.end());
        std::string out;
        std::vector<char> buf(256);
        for (llama_token t : toks) {
            int n = llama_token_to_piece(vocab, t, buf.data(), (int)buf.size(), 0, true);
            if (n < 0) { buf.resize((size_t)(-n)); n = llama_token_to_piece(vocab, t, buf.data(), (int)buf.size(), 0, true); }
            if (n > 0) out.append(buf.data(), (size_t)n);
        }
        write_file(argv[4], out.data(), out.size());
        printf("%s", out.c_str());
        printf("\n");
    } else {
        fprintf(stderr, "unknown mode %s\n", mode.c_str());
        return 2;
    }

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
