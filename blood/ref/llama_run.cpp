// llama.cpp reference run for Blood engine comparison.
// Usage: llama_run MODEL "PROMPT" N_GEN THREADS
// Prints prompt token ids, generated token ids, prompt/decode t/s.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <ctime>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}


int main(int argc, char ** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: llama_run MODEL \"PROMPT\" N_GEN THREADS\n");
        return 2;
    }
    const char * model_path = argv[1];
    std::string prompt = argv[2];
    int n_gen = atoi(argv[3]);
    int threads = atoi(argv[4]);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    int n_prompt = -llama_tokenize(vocab, prompt.c_str(), (int32_t)prompt.size(), NULL, 0, false, true);
    if (n_prompt <= 0) { fprintf(stderr, "tokenize size failed\n"); return 1; }
    std::vector<llama_token> prompt_tokens(n_prompt);
    if (llama_tokenize(vocab, prompt.c_str(), (int32_t)prompt.size(), prompt_tokens.data(), n_prompt, false, true) < 0) {
        fprintf(stderr, "tokenize failed\n"); return 1;
    }
    printf("prompt_ids: ");
    for (int i = 0; i < n_prompt; ++i) printf("%s%d", i ? "," : "", (int)prompt_tokens[i]);
    printf("\n");
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = 128;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 1; }
    int n_vocab = llama_vocab_n_tokens(vocab);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    llama_batch_ext_clear(batch);
    for (int i = 0; i < n_prompt; ++i) {
        int32_t idx = llama_batch_ext_add_token(batch, 0, prompt_tokens[i]);
        llama_pos pos = i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    llama_batch_ext_set_output_logits(batch, n_prompt - 1, true);
    uint64_t t0 = now_ns();
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        fprintf(stderr, "prompt decode failed\n"); return 1;
    }
    uint64_t t1 = now_ns();
    uint64_t prompt_ns = t1 - t0;
    uint64_t dec0 = now_ns();
    std::vector<int> gen;
    int n_dec = n_gen > 1 ? n_gen - 1 : 0;
    for (int gi = 0; gi < n_gen; ++gi) {
        float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) { fprintf(stderr, "null logits at %d\n", gi); return 1; }
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < n_vocab; ++i) {
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        }
        gen.push_back(best);
        if (gi + 1 < n_gen) {
            llama_batch_ext_clear(batch);
            int32_t idx = llama_batch_ext_add_token(batch, 0, best);
            llama_pos pos = n_prompt + gi;
            llama_batch_ext_set_pos(batch, idx, &pos);
            llama_batch_ext_set_output_logits(batch, 0, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                fprintf(stderr, "decode failed at %d\n", gi);
                return 1;
            }
        }
    }
    uint64_t dec1 = now_ns();
    uint64_t dec_ns = dec1 - dec0;
    printf("gen_ids: ");
    for (int i = 0; i < n_gen; ++i) printf("%s%d", i ? "," : "", gen[i]);
    printf("\n");
    double p_ms = (double)prompt_ns / 1e6;
    double d_ms = (double)dec_ns / 1e6;
    double p_tps = (double)n_prompt / ((double)prompt_ns / 1e9);
    double d_tps = (double)n_dec / ((double)dec_ns / 1e9);
    printf("prompt_tokens: %d prompt_ms: %.6f prompt_tps: %.6f\n", n_prompt, p_ms, p_tps);
    printf("decode_tokens: %d decode_ms: %.6f decode_tps: %.6f\n", n_dec, d_ms, d_tps);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
