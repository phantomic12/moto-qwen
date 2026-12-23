// llama.cpp GGUF header dump used to check the Blood reader.
// Prints version, counts, model name, architecture, alignment and the tensor
// table in the same format as blood/src/gguf_read.blood.
//
// Build (inside the container, after building llama.cpp targets
// ggml-base and ggml-cpu):
//   clang++ -O2 -I llama.cpp/ggml/include ref/llama_gguf_info.cpp \
//     -L llama-build/bin -lggml-base -lggml-cpu -lm -lpthread -ldl \
//     -Wl,-rpath,llama-build/bin -o llama_gguf_info
#include "gguf.h"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: llama_gguf_info FILE.gguf\n");
        return 2;
    }
    gguf_init_params params;
    params.no_alloc = true;
    params.ctx = nullptr;
    gguf_context * ctx = gguf_init_from_file(argv[1], params);
    if (!ctx) {
        fprintf(stderr, "llama_gguf_info: cannot open file\n");
        return 1;
    }
    printf("version: %u\n", gguf_get_version(ctx));
    printf("tensors: %lld\n", (long long)gguf_get_n_tensors(ctx));
    printf("metadata: %lld\n", (long long)gguf_get_n_kv(ctx));
    printf("parsed_metadata: %lld\n", (long long)gguf_get_n_kv(ctx));
    long long id_name = gguf_find_key(ctx, "general.name");
    long long id_arch = gguf_find_key(ctx, "general.architecture");
    long long id_al = gguf_find_key(ctx, "general.alignment");
    printf("name: %s\n", id_name >= 0 ? gguf_get_val_str(ctx, id_name) : "?");
    printf("architecture: %s\n", id_arch >= 0 ? gguf_get_val_str(ctx, id_arch) : "?");
    printf("alignment: %u\n", id_al >= 0 ? gguf_get_val_u32(ctx, id_al) : 32u);
    long long nt = gguf_get_n_tensors(ctx);
    for (long long i = 0; i < nt; ++i) {
        const int64_t * ne = gguf_get_tensor_ne(ctx, i);
        int nd = 0;
        for (int d = 0; d < 4; ++d) if (ne[d] > 1) nd = d + 1;
        printf("tensor %lld name=%s type=%d dims=", i, gguf_get_tensor_name(ctx, i), (int)gguf_get_tensor_type(ctx, i));
        for (int d = 0; d < nd; ++d) {
            if (d > 0) printf("x");
            printf("%lld", (long long)ne[d]);
        }
        printf(" offset=%zu\n", gguf_get_tensor_offset(ctx, i));
    }
    printf("data_offset: %zu\n", gguf_get_data_offset(ctx));
    gguf_free(ctx);
    return 0;
}
