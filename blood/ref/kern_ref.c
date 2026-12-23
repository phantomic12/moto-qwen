// llama.cpp reference harness for activation quantizer + matvec kernels.
// Usage: kern_ref kind MODEL OFFSET ROWS COLS XFILE YFILE
// kind: q4_0 | q4_1 | q2_k | q3_k | q6_k
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } block_q8_K;

void quantize_row_q8_0_ref(const float * x, void * y, int64_t k);
void quantize_row_q8_1_ref(const float * x, void * y, int64_t k);
void quantize_row_q8_K_ref(const float * x, block_q8_K * y, int64_t k);
void ggml_vec_dot_q4_0_q8_0(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_q4_1_q8_1(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_q2_K_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_q3_K_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_q6_K_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_cpu_init(void);

static uint32_t xs_state = 0x12345678u;
static float next_f32(void) {
    xs_state ^= xs_state << 13;
    xs_state ^= xs_state >> 17;
    xs_state ^= xs_state << 5;
    return ((float)(xs_state & 0xffffu) / 32768.0f) - 1.0f;
}

int main(int argc, char ** argv) {
    if (argc != 8) {
        fprintf(stderr, "usage: kern_ref kind MODEL OFFSET ROWS COLS XFILE YFILE\n");
        return 2;
    }
    const char * kind = argv[1];
    const char * model = argv[2];
    uint64_t offset = strtoull(argv[3], NULL, 10);
    uint64_t rows = strtoull(argv[4], NULL, 10);
    uint64_t cols = strtoull(argv[5], NULL, 10);
    const char * x_out = argv[6];
    const char * y_out = argv[7];
    int k = 0;
    uint64_t block_bytes = 0, row_block = 0;
    if (strcmp(kind, "q4_0") == 0) { k = 0; block_bytes = 18; row_block = 32; }
    else if (strcmp(kind, "q4_1") == 0) { k = 1; block_bytes = 20; row_block = 32; }
    else if (strcmp(kind, "q2_k") == 0) { k = 2; block_bytes = 84; row_block = 256; }
    else if (strcmp(kind, "q3_k") == 0) { k = 3; block_bytes = 110; row_block = 256; }
    else if (strcmp(kind, "q6_k") == 0) { k = 4; block_bytes = 210; row_block = 256; }
    else { fprintf(stderr, "bad kind\n"); return 2; }
    if (cols % row_block != 0) { fprintf(stderr, "cols not multiple of block\n"); return 2; }
    ggml_cpu_init();

    int fd = open(model, O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat"); return 1; }
    uint64_t rb = (cols / row_block) * block_bytes;
    uint64_t bytes = rows * rb;
    if (offset > (uint64_t)st.st_size || bytes > (uint64_t)st.st_size - offset) {
        fprintf(stderr, "slice outside file\n"); return 1;
    }
    const uint8_t * w = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (w == MAP_FAILED) { perror("mmap"); return 1; }
    w += offset;

    float * x = (float *)calloc((size_t)cols, sizeof(float));
    float * y = (float *)calloc((size_t)rows, sizeof(float));
    uint8_t * q8 = (uint8_t *)calloc((size_t)(cols / 32 * 36 + 256), 1);
    if (!x || !y || !q8) return 1;
    for (uint64_t i = 0; i < cols; ++i) x[i] = next_f32();
    if (k == 0) quantize_row_q8_0_ref(x, q8, (int64_t)cols);
    else if (k == 1) quantize_row_q8_1_ref(x, q8, (int64_t)cols);
    else quantize_row_q8_K_ref(x, (block_q8_K *)q8, (int64_t)cols);

    FILE * fx = fopen(x_out, "wb");
    if (!fx) { perror("fopen x"); return 1; }
    if (fwrite(x, sizeof(float), (size_t)cols, fx) != cols) return 1;
    fclose(fx);

    for (uint64_t r = 0; r < rows; ++r) {
        const void * row = w + r * rb;
        if (k == 0) ggml_vec_dot_q4_0_q8_0((int)cols, &y[r], 0, row, 0, q8, 0, 1);
        else if (k == 1) ggml_vec_dot_q4_1_q8_1((int)cols, &y[r], 0, row, 0, q8, 0, 1);
        else if (k == 2) ggml_vec_dot_q2_K_q8_K((int)cols, &y[r], 0, row, 0, q8, 0, 1);
        else if (k == 3) ggml_vec_dot_q3_K_q8_K((int)cols, &y[r], 0, row, 0, q8, 0, 1);
        else ggml_vec_dot_q6_K_q8_K((int)cols, &y[r], 0, row, 0, q8, 0, 1);
    }
    FILE * fy = fopen(y_out, "wb");
    if (!fy) { perror("fopen y"); return 1; }
    if (fwrite(y, sizeof(float), (size_t)rows, fy) != rows) return 1;
    fclose(fy);
    munmap((void *)(w - offset), (size_t)st.st_size);
    close(fd);
    return 0;
}
