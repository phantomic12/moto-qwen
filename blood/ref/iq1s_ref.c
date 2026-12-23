// llama.cpp reference harness for the IQ1_S matvec comparison.
//
// Uses llama.cpp's own quantize_row_q8_K_ref() to build the q8_K activation
// vector and ggml_vec_dot_iq1_s_q8_K() to dot every row of an IQ1_S tensor
// slice. Writes the q8_K bytes and the float output for Blood to compare.
//
// Build (inside the container, after building llama.cpp targets
// ggml-base and ggml-cpu):
//   clang -O2 -I llama.cpp/ggml/include ref/iq1s_ref.c \
//     -L llama-build/bin -lggml-cpu -lggml-base -lm -lpthread -ldl \
//     -Wl,-rpath,llama-build/bin -o iq1s_ref
//
// Usage: iq1s_ref MODEL OFFSET ROWS BLOCKS OUT_Q8 OUT_Y REPEATS
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
} block_q8_K;

void quantize_row_q8_K_ref(const float * x, block_q8_K * y, int64_t k);
void ggml_vec_dot_iq1_s_q8_K(int n, float * s, size_t bs, const void * vx,
                             size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_iq1_s_q8_K_generic(int n, float * s, size_t bs, const void * vx,
                                     size_t bx, const void * vy, size_t by, int nrc);
void ggml_cpu_init(void);

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static uint32_t xs_state = 0x12345678u;
static float next_f32(void) {
    xs_state ^= xs_state << 13;
    xs_state ^= xs_state >> 17;
    xs_state ^= xs_state << 5;
    return ((float)(xs_state & 0xffffu) / 32768.0f) - 1.0f;
}

int main(int argc, char ** argv) {
    if (argc != 8) {
        fprintf(stderr, "usage: iq1s_ref MODEL OFFSET ROWS BLOCKS OUT_Q8 OUT_Y REPEATS\n");
        return 2;
    }
    const char * model = argv[1];
    uint64_t offset = strtoull(argv[2], NULL, 10);
    uint64_t rows = strtoull(argv[3], NULL, 10);
    uint64_t blocks = strtoull(argv[4], NULL, 10);
    const char * q8_out = argv[5];
    const char * y_out = argv[6];
    uint64_t repeats = strtoull(argv[7], NULL, 10);
    if (rows == 0 || blocks == 0 || repeats == 0) return 2;

    ggml_cpu_init();
    uint64_t cols = blocks * 256ull;
    uint64_t row_bytes = blocks * 50ull;
    uint64_t bytes = rows * row_bytes;

    int fd = open(model, O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat"); return 1; }
    if (offset > (uint64_t)st.st_size || bytes > (uint64_t)st.st_size - offset) {
        fprintf(stderr, "slice outside file\n");
        return 1;
    }
    const uint8_t * iq = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (iq == MAP_FAILED) { perror("mmap"); return 1; }
    iq += offset;

    float * x = (float *)calloc((size_t)cols, sizeof(float));
    block_q8_K * q8 = (block_q8_K *)calloc((size_t)blocks, sizeof(block_q8_K));
    float * y = (float *)calloc((size_t)rows, sizeof(float));
    if (!x || !q8 || !y) return 1;
    for (uint64_t i = 0; i < cols; ++i) x[i] = next_f32();
    quantize_row_q8_K_ref(x, q8, (int64_t)cols);

    // Write q8_K bytes for Blood.
    FILE * fq = fopen(q8_out, "wb");
    if (!fq) { perror("fopen q8"); return 1; }
    if (fwrite(q8, 1, (size_t)(blocks * sizeof(block_q8_K)), fq) != blocks * sizeof(block_q8_K)) return 1;
    fclose(fq);

    // Compute the reference row dot products.
    for (uint64_t r = 0; r < rows; ++r) {
        ggml_vec_dot_iq1_s_q8_K((int)cols, &y[r], 0, iq + r * row_bytes, 0, q8, 0, 1);
    }
    {
        float dbg_generic = 0.0f;
        ggml_vec_dot_iq1_s_q8_K_generic((int)cols, &dbg_generic, 0, iq, 0, q8, 0, 1);
        fprintf(stderr, "dbg: x0=%g q8d=%g iq0=%u y0=%g generic0=%g\n", x[0], q8[0].d, (unsigned)iq[0], y[0], dbg_generic);
    }
    FILE * fy = fopen(y_out, "wb");
    if (!fy) { perror("fopen y"); return 1; }
    if (fwrite(y, sizeof(float), (size_t)rows, fy) != rows) return 1;
    fclose(fy);

    // Time the same rows loop.
    uint64_t t0 = now_ns();
    for (uint64_t k = 0; k < repeats; ++k) {
        for (uint64_t r = 0; r < rows; ++r) {
            ggml_vec_dot_iq1_s_q8_K((int)cols, &y[r], 0, iq + r * row_bytes, 0, q8, 0, 1);
        }
    }
    uint64_t t1 = now_ns();
    double ns_per = (double)(t1 - t0) / (double)repeats;
    double gbs = ((double)bytes / 1e9) / (ns_per / 1e9);
    printf("rows: %llu blocks: %llu cols: %llu\n", (unsigned long long)rows, (unsigned long long)blocks, (unsigned long long)cols);
    printf("bytes: %llu\n", (unsigned long long)bytes);
    printf("ns_per_matvec: %.0f\n", ns_per);
    printf("ms_per_matvec: %.4f\n", ns_per / 1e6);
    printf("gb_per_s: %.3f\n", gbs);
    printf("y0: %.9g\ny1: %.9g\n", y[0], y[1]);
    munmap((void *)(iq - offset), (size_t)st.st_size);
    close(fd);
    return 0;
}
