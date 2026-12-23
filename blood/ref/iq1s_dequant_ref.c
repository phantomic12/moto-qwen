// llama.cpp reference dequantization for IQ1_S blocks.
// Build in the container:
//   clang -O2 -I llama.cpp/ggml/include ref/iq1s_dequant_ref.c \
//     -L llama-build/bin -lggml-cpu -lggml-base -lm -lpthread -ldl \
//     -Wl,-rpath,llama-build/bin -o bin/iq1s_dequant_ref
// Usage: iq1s_dequant_ref MODEL OFFSET BLOCKS OUT_F32
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    uint16_t d;
    uint8_t qs[32];
    uint16_t qh[8];
} block_iq1_s;

void dequantize_row_iq1_s(const block_iq1_s * x, float * y, int64_t k);
void ggml_cpu_init(void);

int main(int argc, char ** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: iq1s_dequant_ref MODEL OFFSET BLOCKS OUT_F32\n");
        return 2;
    }
    const char * model = argv[1];
    uint64_t offset = strtoull(argv[2], NULL, 10);
    uint64_t blocks = strtoull(argv[3], NULL, 10);
    const char * out_path = argv[4];
    if (blocks == 0) return 2;
    ggml_cpu_init();
    uint64_t bytes = blocks * 50ull;
    int fd = open(model, O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat"); return 1; }
    if (offset > (uint64_t)st.st_size || bytes > (uint64_t)st.st_size - offset) {
        fprintf(stderr, "slice outside file\n");
        return 1;
    }
    const uint8_t * p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) { perror("mmap"); return 1; }
    float * y = (float *)calloc((size_t)(blocks * 256ull), sizeof(float));
    if (!y) return 1;
    dequantize_row_iq1_s((const block_iq1_s *)(p + offset), y, (int64_t)(blocks * 256ull));
    FILE * f = fopen(out_path, "wb");
    if (!f) { perror("fopen"); return 1; }
    if (fwrite(y, sizeof(float), (size_t)(blocks * 256ull), f) != blocks * 256ull) return 1;
    fclose(f);
    munmap((void *)p, (size_t)st.st_size);
    close(fd);
    free(y);
    return 0;
}
