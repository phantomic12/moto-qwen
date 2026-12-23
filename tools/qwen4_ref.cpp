// llama.cpp reference for the Qwen4 phone chat prompt: tokenize, prompt logits,
// greedy 8 tokens. Writes binary logits and token ids for comparison.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>

static const char * SHORT_PROMPT =
    "<|im_start|>system\n"
    "Reasoning effort is set to off.<|im_end|>\n"
    "<|im_start|>user\n"
    "What is 2+2?<|im_end|>\n"
    "<|im_start|>assistant\n"
    "<think></think>\n";

static const char * LONG_PROMPT =
    "<|im_start|>system\n"
    "Reasoning effort is set to off.<|im_end|>\n"
    "<|im_start|>user\n"
    "Please explain, in clear and simple words, why the sky appears blue during the day and red or orange near sunset. Include the main idea of light scattering, mention shorter blue wavelengths, and note what happens to longer wavelengths when the sun is low. Keep the answer under one hundred words and finish with one short example.<|im_end|>\n"
    "<|im_start|>assistant\n"
    "<think></think>\n";

static void write_bin(const std::string & path, const void * data, size_t bytes) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(1); }
    fwrite(data, 1, bytes, f);
    fclose(f);
}

static void top5(const float * logits, int nv, std::vector<int> & ids, std::vector<float> & vals) {
    ids.clear(); vals.clear();
    for (int i = 0; i < 5; ++i) {
        int best = -1; float bv = -1e30f;
        for (int v = 0; v < nv; ++v) {
            bool used = false;
            for (int j = 0; j < (int)ids.size(); ++j) if (ids[j] == v) { used = true; break; }
            if (!used && logits[v] > bv) { bv = logits[v]; best = v; }
        }
        ids.push_back(best); vals.push_back(bv);
    }
}

static int argmax(const float * logits, int nv) {
    int best = 0; float bv = logits[0];
    for (int v = 1; v < nv; ++v) if (logits[v] > bv) { bv = logits[v]; best = v; }
    return best;
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: qwen4_ref MODEL SHORT|LONG OUTPREFIX TOKENS_FILE\n");
        return 2;
    }
    const char * model_path = argv[1];
    std::string mode = argv[2];
    std::string prefix = argv[3];
    std::string tokfile = argv[4];
    const char * prompt = mode == "LONG" ? LONG_PROMPT : SHORT_PROMPT;

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> toks(1024);
    int nt = llama_tokenize(vocab, prompt, (int) strlen(prompt), toks.data(), (int) toks.size(), false, true);
    if (nt < 0) { fprintf(stderr, "tokenize failed: %d\n", nt); return 1; }
    toks.resize(nt);

    // write token ids as binary u32 and text
    std::vector<int32_t> tok32(toks.begin(), toks.end());
    write_bin(tokfile, tok32.data(), tok32.size() * sizeof(int32_t));

    printf("mode: %s prompt_tokens: %d\n", mode.c_str(), nt);
    printf("prompt_ids:");
    for (int i = 0; i < nt; ++i) printf(" %d", (int) toks[i]);
    printf("\n");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }

    llama_batch batch = llama_batch_get_one(toks.data(), nt);
    int rc = llama_decode(ctx, batch);
    if (rc != 0) { fprintf(stderr, "prompt decode failed rc=%d\n", rc); return 1; }
    const float * logits = llama_get_logits_ith(ctx, -1);
    std::vector<float> l0(logits, logits + nv);
    write_bin(prefix + "_logits_prompt.bin", l0.data(), l0.size() * sizeof(float));

    std::vector<int> tids; std::vector<float> tvals;
    top5(l0.data(), nv, tids, tvals);
    printf("prompt_top5:");
    for (int i = 0; i < 5; ++i) printf(" %d:%.9g", tids[i], tvals[i]);
    printf("\n");
    int greedy0 = argmax(l0.data(), nv);
    printf("prompt_argmax: %d\n", greedy0);

    std::vector<int32_t> gen;
    gen.push_back(greedy0);
    for (int step = 1; step < 8; ++step) {
        llama_token tok = gen.back();
        llama_batch b1 = llama_batch_get_one(&tok, 1);
        rc = llama_decode(ctx, b1);
        if (rc != 0) { fprintf(stderr, "decode step %d failed rc=%d\n", step, rc); return 1; }
        const float * lg = llama_get_logits_ith(ctx, -1);
        std::vector<float> lv(lg, lg + nv);
        char lpath[1024];
        snprintf(lpath, sizeof(lpath), "%s_logits_gen%d.bin", prefix.c_str(), step);
        write_bin(lpath, lv.data(), lv.size() * sizeof(float));
        top5(lv.data(), nv, tids, tvals);
        printf("gen%d_top5:", step);
        for (int i = 0; i < 5; ++i) printf(" %d:%.9g", tids[i], tvals[i]);
        printf("\n");
        int g = argmax(lv.data(), nv);
        printf("gen%d_argmax: %d\n", step, g);
        gen.push_back(g);
    }
    printf("ids8:");
    for (int i = 0; i < 8; ++i) printf(" %d", gen[i]);
    printf("\n");
    std::string idpath = prefix + "_ids.txt";
    FILE * f = fopen(idpath.c_str(), "w");
    if (f) {
        for (int i = 0; i < 8; ++i) fprintf(f, "%d\n", gen[i]);
        fclose(f);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
