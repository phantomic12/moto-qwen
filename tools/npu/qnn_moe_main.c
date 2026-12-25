/* Run a MoE hot-subset gate/up QNN context on a batch of activations.
 * usage: qnn_moe <ctx.bin> <x.f32> <out.f32> [B]
 * x is B*2048 float32; out is B*K*1024 float32 (K from the context/env).
 */
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern int q4_accel_moe_gate_up(const float *x, uint64_t B, float *out);
extern int q4_accel_moe_hot_count(void);
void q4_matvec_q4k_q8(const uint8_t *w, size_t wlen, uint64_t abs_off,
                      uint64_t rows, uint64_t cols,
                      const int8_t *q8, size_t q8len,
                      const float *qd, size_t qdlen,
                      const int16_t *bs, size_t bslen,
                      float *y, size_t ylen) {
    (void)w;(void)wlen;(void)abs_off;(void)rows;(void)cols;(void)q8;(void)q8len;
    (void)qd;(void)qdlen;(void)bs;(void)bslen;(void)y;(void)ylen;
}
void q4_gpu_gemm_f32(const uint8_t *w, size_t wlen, uint64_t abs_off,
                     uint64_t rows, uint64_t cols, uint32_t type,
                     const float *x, size_t xlen, uint64_t B,
                     float *y, size_t ylen) {
    (void)w;(void)wlen;(void)abs_off;(void)rows;(void)cols;(void)type;
    (void)x;(void)xlen;(void)B;(void)y;(void)ylen;
}
void q4_gpu_warmup(void) {}
static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
int main(int argc, char **argv) {
    if (argc != 4 && argc != 5) {
        fprintf(stderr, "usage: %s ctx.bin x.f32 out.f32 [B]\n", argv[0]);
        return 2;
    }
    uint64_t B = argc == 5 ? strtoull(argv[4], NULL, 10) : 128;
    setenv("Q4_ACCEL_MOE", "1", 1);
    setenv("Q4_ACCEL_MOE_BIN", argv[1], 1);
    const char *npudir = getenv("Q4_ACCEL_NPU_DIR");
    if (!npudir || !*npudir) setenv("Q4_ACCEL_NPU_DIR", "/data/local/tmp/qnn-poc", 1);
    size_t xlen = (size_t)B * 2048u;
    int K = q4_accel_moe_hot_count();
    float *x = (float *)calloc(xlen, sizeof(float));
    float *y = (float *)calloc((size_t)B * (size_t)K * 1024u, sizeof(float));
    if (!x || !y) { fprintf(stderr, "calloc failed\n"); return 1; }
    FILE *f = fopen(argv[2], "rb");
    if (!f || fread(x, sizeof(float), xlen, f) != xlen) { perror("x"); return 1; }
    fclose(f);
    double t0 = now_ns();
    int rc = q4_accel_moe_gate_up(x, B, y);
    double t1 = now_ns();
    if (rc != 0) { fprintf(stderr, "q4_accel_moe_gate_up failed rc=%d\n", rc); return 1; }
    f = fopen(argv[3], "wb");
    if (!f || fwrite(y, sizeof(float), (size_t)B * (size_t)K * 1024u, f) != (size_t)B * (size_t)K * 1024u) {
        perror("out"); return 1;
    }
    fclose(f);
    printf("wrote B=%llu K=%d ms=%.3f out=%s\n", (unsigned long long)B, K, (t1 - t0) / 1e6, argv[3]);
    return 0;
}
