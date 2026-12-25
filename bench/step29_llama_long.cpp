// Step 29 long-context llama.cpp reference harness (F32 KV, flash off).
// Usage:
//   step29_llama_long MODEL ppl TOKFILE NSTART NCOUNT OUTRESULT
//   step29_llama_long MODEL gen TOKFILE OUTIDS MAXGEN
#include "llama.h"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

static std::vector<int32_t> read_tokens(const std::string & p) {
    FILE * f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot read %s\n", p.c_str()); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n % 4 != 0) { fprintf(stderr, "bad token file\n"); exit(1); }
    std::vector<int32_t> t((size_t)n / 4);
    if (n > 0 && fread(t.data(), 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "short read\n"); exit(1); }
    fclose(f);
    return t;
}

static llama_context * make_ctx(llama_model * model, int nctx, int nbatch) {
    int nth = 4;
    const char * e = getenv("Q4_THREADS");
    if (e) nth = atoi(e);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)nctx;
    cp.n_batch = (uint32_t)nbatch;
    cp.n_ubatch = (uint32_t)nbatch;
    cp.n_threads = nth;
    cp.n_threads_batch = nth;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); exit(1); }
    return ctx;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: step29_llama_long MODEL ppl|gen ...\n");
        return 2;
    }
    std::string mode = argv[2];
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    int nv = llama_vocab_n_tokens(vocab);

    if (mode == "ppl") {
        if (argc != 7) { fprintf(stderr, "usage: ppl TOKFILE NSTART NCOUNT OUTRESULT\n"); return 2; }
        auto toks = read_tokens(argv[3]);
        int nstart = atoi(argv[4]);
        int ncount = atoi(argv[5]);
        if (nstart + ncount + 1 > (int)toks.size()) { fprintf(stderr, "range out of tokens %zu\n", toks.size()); return 1; }
        int nctx = nstart + ncount + 2;
        if (nctx < 4096) nctx = 4096;
        int nb = 128;
        llama_context * ctx = make_ctx(model, nctx, nb);
        llama_batch batch = llama_batch_init(nb, 0, 1);
        double nll = 0.0;
        for (int s = 0; s < ncount; s += nb) {
            int b = ncount - s; if (b > nb) b = nb;
            batch.n_tokens = b;
            for (int i = 0; i < b; ++i) {
                batch.token[i] = toks[nstart + s + i];
                batch.pos[i] = nstart + s + i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = 1;
            }
            int rc = llama_decode(ctx, batch);
            if (rc != 0) { fprintf(stderr, "decode failed rc=%d at %d\n", rc, s); return 1; }
            for (int i = 0; i < b; ++i) {
                const float * lg = llama_get_logits_ith(ctx, i);
                if (!lg) { fprintf(stderr, "missing logits %d\n", i); return 1; }
                double mx = -1e300;
                for (int v = 0; v < nv; ++v) if ((double)lg[v] > mx) mx = (double)lg[v];
                double sum = 0.0;
                for (int v = 0; v < nv; ++v) sum += exp((double)lg[v] - mx);
                double logz = mx + log(sum);
                int target = toks[nstart + s + i + 1];
                nll += logz - (double)lg[target];
            }
            fprintf(stderr, "ppl_chunk start=%d b=%d\n", s, b);
        }
        double ppl = exp(nll / (double)ncount);
        printf("ppl_result: count=%d sum_nll=%.9f nll_per_token=%.9f ppl=%.9f\n",
               ncount, nll, nll / (double)ncount, ppl);
        FILE * f = fopen(argv[6], "w");
        if (f) {
            fprintf(f, "ppl_result: count=%d sum_nll=%.9f nll_per_token=%.9f ppl=%.9f\n",
                    ncount, nll, nll / (double)ncount, ppl);
            fclose(f);
        }
        llama_batch_free(batch);
        llama_free(ctx);
    } else if (mode == "gen") {
        if (argc != 6) { fprintf(stderr, "usage: gen TOKFILE OUTIDS MAXGEN\n"); return 2; }
        auto toks = read_tokens(argv[3]);
        int maxgen = atoi(argv[5]);
        int np = (int)toks.size();
        int nctx = np + maxgen + 16;
        if (nctx < 4096) nctx = 4096;
        int nb = 512;
        llama_context * ctx = make_ctx(model, nctx, nb);
        llama_batch batch = llama_batch_init(nb, 0, 1);
        for (int s = 0; s < np; s += nb) {
            int b = np - s; if (b > nb) b = nb;
            batch.n_tokens = b;
            for (int i = 0; i < b; ++i) {
                batch.token[i] = toks[s + i];
                batch.pos[i] = s + i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = (s + i == np - 1) ? 1 : 0;
            }
            int rc = llama_decode(ctx, batch);
            if (rc != 0) { fprintf(stderr, "prompt decode failed rc=%d at %d\n", rc, s); return 1; }
            fprintf(stderr, "prompt_chunk start=%d b=%d\n", s, b);
        }
        const float * lg = llama_get_logits_ith(ctx, -1);
        std::vector<int32_t> gen;
        for (int step = 0; step < maxgen; ++step) {
            int tok = 0;
            for (int v = 1; v < nv; ++v) if (lg[v] > lg[tok]) tok = v;
            if (tok == 248044 || tok == 248046) break;
            gen.push_back(tok);
            if (step + 1 == maxgen) break;
            batch.n_tokens = 1;
            batch.token[0] = tok;
            batch.pos[0] = np + step;
            batch.n_seq_id[0] = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0] = 1;
            int rc = llama_decode(ctx, batch);
            if (rc != 0) { fprintf(stderr, "decode failed rc=%d at step %d\n", rc, step); return 1; }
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
        llama_batch_free(batch);
        llama_free(ctx);
    } else {
        fprintf(stderr, "unknown mode %s\n", mode.c_str());
        llama_model_free(model); llama_backend_free(); return 2;
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
