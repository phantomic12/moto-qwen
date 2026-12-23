// Reference runner for the llama.cpp thread-count noise floor.
// Usage: qwen4_noise_ref MODEL THREADS OUTDIR
// Flash attention off, F32 KV, short phone prompt. Saves logits, ids and
// per-layer l_last hidden tensors for the prompt batch and decode steps.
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
    std::string outdir;
    std::string tag;
    FILE * manifest;
};

static bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    auto * st = (State *) ud;
    if (!t) return true;
    const char * n = ggml_get_name(t);
    if (!n || strncmp(n, "l_last-", 7) != 0 || strstr(n, "reshaped") != nullptr) {
        return ask ? false : true;
    }
    if (ask) return true;
    size_t nb = ggml_nbytes(t);
    std::vector<unsigned char> buf(nb);
    ggml_backend_tensor_get(t, buf.data(), 0, nb);
    char path[1024];
    snprintf(path, sizeof(path), "%s/hidden/%s_%s.bin", st->outdir.c_str(), st->tag.c_str(), n);
    FILE * f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
    fwrite(buf.data(), 1, nb, f);
    fclose(f);
    if (st->manifest) {
        fprintf(st->manifest, "%s %s type=%s ne=[%lld,%lld,%lld,%lld] nbytes=%zu file=%s\n",
                st->tag.c_str(), n, ggml_type_name(t->type),
                (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3],
                nb, path);
        fflush(st->manifest);
    }
    return true;
}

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
    if (argc != 4) { fprintf(stderr, "usage: %s MODEL THREADS OUTDIR\n", argv[0]); return 2; }
    const char * model_path = argv[1];
    int nth = atoi(argv[2]);
    std::string outdir = argv[3];
    mkdir(outdir.c_str(), 0755);
    std::string hdir = outdir + "/hidden";
    mkdir(hdir.c_str(), 0755);
    std::string mpath = outdir + "/manifest.txt";
    FILE * manifest = fopen(mpath.c_str(), "w");

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> toks(1024);
    int nt = llama_tokenize(vocab, SHORT_PROMPT, (int) strlen(SHORT_PROMPT), toks.data(), (int) toks.size(), false, true);
    if (nt < 0) { fprintf(stderr, "tokenize failed: %d\n", nt); return 1; }
    toks.resize(nt);
    std::vector<int32_t> tok32(toks.begin(), toks.end());
    write_bin(outdir + "/tokens.bin", tok32.data(), tok32.size() * sizeof(int32_t));
    printf("threads: %d prompt_tokens: %d\n", nth, nt);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = nth;
    cp.n_threads_batch = nth;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    State st{outdir, "prompt", manifest};
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &st;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }

    st.tag = "prompt";
    llama_batch batch = llama_batch_get_one(toks.data(), nt);
    int rc = llama_decode(ctx, batch);
    if (rc != 0) { fprintf(stderr, "prompt decode failed rc=%d\n", rc); return 1; }
    const float * logits = llama_get_logits_ith(ctx, -1);
    std::vector<float> l0(logits, logits + nv);
    write_bin(outdir + "/logits_prompt.bin", l0.data(), l0.size() * sizeof(float));
    std::vector<int> tids; std::vector<float> tvals;
    top5(l0.data(), nv, tids, tvals);
    printf("prompt_top5:");
    for (int i = 0; i < 5; ++i) printf(" %d:%.9g", tids[i], tvals[i]);
    printf("\n");
    int greedy0 = argmax(l0.data(), nv);
    std::vector<int32_t> gen;
    gen.push_back(greedy0);

    for (int step = 1; step < 8; ++step) {
        llama_token tok = gen.back();
        st.tag = "gen" + std::to_string(step);
        llama_batch b1 = llama_batch_get_one(&tok, 1);
        rc = llama_decode(ctx, b1);
        if (rc != 0) { fprintf(stderr, "decode step %d failed rc=%d\n", step, rc); return 1; }
        const float * lg = llama_get_logits_ith(ctx, -1);
        std::vector<float> lv(lg, lg + nv);
        char lpath[1024];
        snprintf(lpath, sizeof(lpath), "%s/logits_gen%d.bin", outdir.c_str(), step);
        write_bin(lpath, lv.data(), lv.size() * sizeof(float));
        top5(lv.data(), nv, tids, tvals);
        printf("gen%d_top5:", step);
        for (int i = 0; i < 5; ++i) printf(" %d:%.9g", tids[i], tvals[i]);
        printf("\n");
        gen.push_back(argmax(lv.data(), nv));
    }
    printf("ids8:");
    for (int i = 0; i < 8; ++i) printf(" %d", (int)gen[i]);
    printf("\n");
    std::string idpath = outdir + "/ids.txt";
    FILE * f = fopen(idpath.c_str(), "w");
    if (f) { for (int i = 0; i < 8; ++i) fprintf(f, "%d\n", (int)gen[i]); fclose(f); }

    fclose(manifest);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
