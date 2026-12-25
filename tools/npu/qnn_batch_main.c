/* Batch eval for a QNN output-head context: qnn_batch <ctx.bin> <list.txt> <out.bin>
 * Each list line is a path to a 2048-float hidden state file. Writes raw f32
 * logits (248320 floats) for each state, concatenated, to out.bin.
 * Uses blood/src/qwen4_accel.c for QNN loading/execution and stubs the CPU
 * head kernel because this tool only runs the NPU path.
 */
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern void q4_accel_warmup(void);
extern void q4_accel_head(const float *x, size_t xlen, float *y, size_t ylen,
                          const uint8_t *w, size_t wlen, uint64_t abs_off,
                          uint64_t rows, uint64_t cols,
                          const int8_t *q8, size_t q8len,
                          const float *qd, size_t qdlen,
                          const int16_t *bs, size_t bslen);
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
    if (argc != 4) { fprintf(stderr, "usage: %s ctx.bin list.txt out.bin\n", argv[0]); return 2; }
    setenv("Q4_ACCEL", "npu", 1);
    setenv("Q4_ACCEL_BIN", argv[1], 1);
    const char *npudir = getenv("Q4_ACCEL_NPU_DIR");
    if (!npudir || !*npudir) setenv("Q4_ACCEL_NPU_DIR", "/data/local/tmp/qnn-poc", 1);
    q4_accel_warmup();
    FILE *lf = fopen(argv[2], "r");
    FILE *of = fopen(argv[3], "wb");
    if (!lf || !of) { perror("open list/out"); return 1; }
    float *x = calloc(2048, sizeof(float));
    float *y = calloc(248320, sizeof(float));
    char line[1024];
    int n = 0;
    while (fgets(line, sizeof(line), lf)) {
        size_t len = strlen(line);
        while (len && (line[len-1] == '\n' || line[len-1] == '\r' || line[len-1] == ' ')) line[--len] = 0;
        if (!len) continue;
        FILE *xf = fopen(line, "rb");
        if (!xf || fread(x, sizeof(float), 2048, xf) != 2048) { fprintf(stderr, "bad input %s\n", line); return 1; }
        fclose(xf);
        double t0 = now_ns();
        q4_accel_head(x, 2048, y, 248320, NULL, 0, 0, 248320, 2048, NULL, 0, NULL, 0, NULL, 0);
        double t1 = now_ns();
        if (fwrite(y, sizeof(float), 248320, of) != 248320) { perror("write out"); return 1; }
        fprintf(stderr, "batch[%d] ms=%.3f\n", n, (t1 - t0) / 1e6);
        n++;
    }
    fclose(lf); fclose(of);
    printf("wrote %d states to %s\n", n, argv[3]);
    return 0;
}
