// llama.cpp F32-KV greedy trace for the Qwen4 short prompt.
// Usage: qwen4_llama_trace MODEL TOKFILE MAXGEN OUTTRACE OUTIDS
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

static void top5(const float * lg, int nv, int ids[5], float vals[5]) {
    for (int k = 0; k < 5; ++k) {
        int best = 0; float bv = -1e30f;
        for (int v = 0; v < nv; ++v) {
            bool used = false;
            for (int j = 0; j < k; ++j) if (ids[j] == v) used = true;
            if (!used && lg[v] > bv) { bv = lg[v]; best = v; }
        }
        ids[k] = best; vals[k] = bv;
    }
}

int main(int argc, char ** argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: qwen4_llama_trace MODEL TOKFILE MAXGEN OUTTRACE OUTIDS\n");
        return 2;
    }
    auto toks = read_tokens(argv[2]);
    int maxgen = atoi(argv[3]);
    int np = (int)toks.size();
    int nctx = np + maxgen + 16;
    if (nctx < 4096) nctx = 4096;
    int nb = 512;
    int nth = 8;
    const char * e = getenv("Q4_THREADS");
    if (e) nth = atoi(e);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    int nv = llama_vocab_n_tokens(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)nctx;
    cp.n_batch = (uint32_t)nb;
    cp.n_ubatch = (uint32_t)nb;
    cp.n_threads = nth;
    cp.n_threads_batch = nth;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }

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
    }
    const float * lg = llama_get_logits_ith(ctx, -1);
    FILE * tf = fopen(argv[4], "w");
    FILE * idf = fopen(argv[5], "w");
    if (!tf || !idf) { fprintf(stderr, "cannot open outputs\n"); return 1; }
    for (int step = 0; step < maxgen; ++step) {
        int tok = 0;
        for (int v = 1; v < nv; ++v) if (lg[v] > lg[tok]) tok = v;
        if (tok == 248044 || tok == 248046) break;
        int ids[5]; float vals[5];
        top5(lg, nv, ids, vals);
        fprintf(tf, "step %d top1 %d %.6f top2 %d %.6f gap %.6f top5", step, ids[0], vals[0], ids[1], vals[1], vals[0] - vals[1]);
        for (int k = 0; k < 5; ++k) fprintf(tf, " %d %.6f", ids[k], vals[k]);
        fprintf(tf, "\n");
        fprintf(idf, "%d\n", tok);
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
    fclose(tf); fclose(idf);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
