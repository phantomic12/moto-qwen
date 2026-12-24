// llama.cpp-only chaos nudge harness for the Qwen4 short prompt.
// Usage: qwen4_nudge_ref MODEL LAYER EPS OUTDIR
// LAYER < 0 means no nudge (baseline).  EPS is added to the first element of
// the last prompt token at l_last-LAYER once during prompt evaluation.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/stat.h>

static const char * SHORT_PROMPT =
    "<|im_start|>system\n"
    "Reasoning effort is set to off.<|im_end|>\n"
    "<|im_start|>user\n"
    "What is 2+2?<|im_end|>\n"
    "<|im_start|>assistant\n"
    "<think></think>\n";

struct State {
    int layer;
    float eps;
    bool nudged;
    std::string target;
};

static bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    auto * st = (State *) ud;
    if (!t || st->layer < 0) return ask ? false : true;
    const char * n = ggml_get_name(t);
    if (!n || st->target != n) return ask ? false : true;
    if (ask) return true;
    if (!st->nudged && t->ne[2] > 1) {
        size_t n_tok = (size_t) t->ne[2];
        size_t elems = (size_t) t->ne[0] * (size_t) t->ne[1];
        size_t idx = elems * (n_tok - 1);
        float v = 0.0f;
        ggml_backend_tensor_get(t, &v, idx * sizeof(float), sizeof(float));
        float old = v;
        v += st->eps;
        ggml_backend_tensor_set(t, &v, idx * sizeof(float), sizeof(float));
        st->nudged = true;
        printf("NUDGE layer=%d idx=%zu old=%.9g new=%.9g eps=%.9g\n",
               st->layer, idx, old, v, st->eps);
    }
    return true;
}

static void write_bin(const std::string & path, const void * data, size_t bytes) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(1); }
    fwrite(data, 1, bytes, f);
    fclose(f);
}

static int argmax(const float * logits, int nv) {
    int best = 0; float bv = logits[0];
    for (int v = 1; v < nv; ++v) if (logits[v] > bv) { bv = logits[v]; best = v; }
    return best;
}

int main(int argc, char ** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s MODEL LAYER EPS OUTDIR\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    int layer = atoi(argv[2]);
    float eps = (float) atof(argv[3]);
    std::string outdir = argv[4];
    mkdir(outdir.c_str(), 0755);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> toks(1024);
    int nt = llama_tokenize(vocab, SHORT_PROMPT, (int) strlen(SHORT_PROMPT),
                            toks.data(), (int) toks.size(), false, true);
    if (nt < 0) { fprintf(stderr, "tokenize failed: %d\n", nt); return 1; }
    toks.resize(nt);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    State st{layer, eps, false, layer >= 0 ? ("l_last-" + std::to_string(layer)) : ""};
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &st;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }

    llama_batch batch = llama_batch_get_one(toks.data(), nt);
    int rc = llama_decode(ctx, batch);
    if (rc != 0) { fprintf(stderr, "prompt decode failed rc=%d\n", rc); return 1; }
    const float * logits = llama_get_logits_ith(ctx, -1);
    std::vector<float> l0(logits, logits + nv);
    write_bin(outdir + "/logits_prompt.bin", l0.data(), l0.size() * sizeof(float));

    std::vector<int32_t> gen;
    gen.push_back(argmax(l0.data(), nv));
    for (int step = 1; step < 8; ++step) {
        llama_token tok = gen.back();
        llama_batch b1 = llama_batch_get_one(&tok, 1);
        rc = llama_decode(ctx, b1);
        if (rc != 0) { fprintf(stderr, "decode step %d failed rc=%d\n", step, rc); return 1; }
        const float * lg = llama_get_logits_ith(ctx, -1);
        gen.push_back(argmax(lg, nv));
    }
    write_bin(outdir + "/ids.bin", gen.data(), gen.size() * sizeof(int32_t));
    printf("layer: %d eps: %.9g nudged: %d ids8:", layer, eps, st.nudged ? 1 : 0);
    for (int i = 0; i < 8; ++i) printf(" %d", (int) gen[i]);
    printf("\n");
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
