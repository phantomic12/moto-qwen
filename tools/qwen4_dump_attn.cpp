// Dump full-attention block 3 tensors with flash attention disabled, F32 KV.
// Usage: qwen4_dump_attn MODEL OUTDIR TOKEN [TOKEN...]
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/stat.h>

struct State { std::string outdir; int tokidx; int seq; FILE * manifest; };

static bool wanted(const char * n) {
    static const char * keys[] = {
        "norm-3", "hc_norm-3", "hc_gate-3", "hc_mixed-3",
        "Qcur_full-3", "Kcur-3", "Vcur-3", "Qcur_reshaped-3",
        "Qcur_normed-3", "Kcur_normed-3", "gate_reshaped-3",
        "Qcur-3", "Kcur-3", "v_cont-3", "kq-3", "kq_soft_max-3",
        "kqv-3", "attn_pregate-3", "gate_sigmoid-3", "attn_gated-3",
        "attn_output-3", "l_last-2", "l_last-3",
        nullptr
    };
    for (int i = 0; keys[i]; ++i) if (strcmp(n, keys[i]) == 0) return true;
    return false;
}

static bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    auto * st = (State *) ud;
    if (!t) return true;
    const char * n = ggml_get_name(t);
    if (!n || !wanted(n)) return ask ? false : true;
    if (ask) return true;
    size_t nb = ggml_nbytes(t);
    std::vector<unsigned char> buf(nb);
    ggml_backend_tensor_get(t, buf.data(), 0, nb);
    char path[1024];
    snprintf(path, sizeof(path), "%s/t%d_%03d_%s.bin", st->outdir.c_str(), st->tokidx, st->seq, n);
    FILE * f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
    fwrite(buf.data(), 1, nb, f);
    fclose(f);
    if (st->manifest) {
        fprintf(st->manifest, "t%d %03d %s type=%s ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] nbytes=%zu file=%s\n",
                st->tokidx, st->seq, n, ggml_type_name(t->type),
                (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3],
                (size_t)t->nb[0], (size_t)t->nb[1], (size_t)t->nb[2], (size_t)t->nb[3],
                nb, path);
        fflush(st->manifest);
    }
    st->seq++;
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s MODEL OUTDIR TOKEN...\n", argv[0]); return 2; }
    const char * model_path = argv[1];
    const char * outdir = argv[2];
    std::vector<llama_token> toks;
    for (int i = 3; i < argc; ++i) toks.push_back((llama_token) atoi(argv[i]));
    mkdir(outdir, 0755);
    std::string mpath = std::string(outdir) + "/manifest.txt";
    FILE * manifest = fopen(mpath.c_str(), "w");
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = 16;
    cp.n_ubatch = 16;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    State st{std::string(outdir), 0, 0, manifest};
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &st;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }
    for (int i = 0; i < (int) toks.size(); ++i) {
        st.tokidx = i;
        st.seq = 0;
        llama_token tok = toks[i];
        llama_batch batch = llama_batch_get_one(&tok, 1);
        int rc = llama_decode(ctx, batch);
        if (rc != 0) { fprintf(stderr, "decode failed rc=%d\n", rc); return 1; }
    }
    fclose(manifest);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
