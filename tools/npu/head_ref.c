/* Host reference and top-K checker for the Qwen4 output head. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
extern void q4_matvec_q4k_q8(const uint8_t *w, size_t wlen, uint64_t abs_off,
                             uint64_t rows, uint64_t cols,
                             const int8_t *q8, size_t q8len,
                             const float *qd, size_t qdlen,
                             const int16_t *bs, size_t bslen,
                             float *y, size_t ylen);
static void quant_q8_k(const float *x, uint64_t cols, int8_t *q8, float *qd, int16_t *bs) {
    uint64_t blocks = cols / 256u;
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const float *xb = x + bi * 256u;
        float amax = 0.0f, maxv = 0.0f;
        for (uint64_t j = 0; j < 256u; ++j) {
            float v = xb[j], av = fabsf(v);
            if (av > amax) { amax = av; maxv = v; }
        }
        int8_t *q8b = q8 + bi * 256u;
        if (amax == 0.0f) { qd[bi] = 0.0f; memset(q8b, 0, 256u); memset(bs + bi * 16u, 0, 32u); continue; }
        float iscale = -127.0f / maxv;
        for (uint64_t g = 0; g < 16u; ++g) {
            int32_t s = 0;
            for (uint64_t jj = 0; jj < 16u; ++jj) {
                uint64_t j = g * 16u + jj;
                float fval = iscale * xb[j];
                float mv = fval + 12582912.0f;
                uint32_t bits; memcpy(&bits, &mv, 4);
                int32_t v = (int32_t)(bits & 0x007fffffu) - 0x00400000;
                if (v > 127) v = 127;
                q8b[j] = (int8_t)v; s += v;
            }
            bs[bi * 16u + g] = (int16_t)s;
        }
        qd[bi] = 1.0f / iscale;
    }
}

uint64_t q4_kv_prof_bytes(void) { return 0; }
void q4_kv_prof_reset_bytes(void) {}
int q4_gpu_moe_groups(const uint8_t *w, size_t wl, uint64_t wg, uint64_t wu, uint64_t wd,
    uint64_t gs, uint64_t ds, int gsel, int dsel, const int8_t *q8, const float *qd,
    const int16_t *bs, const uint16_t *et, const float *ew, const uint64_t *eo,
    uint64_t B, uint64_t thr, float *out) {
    (void)w;(void)wl;(void)wg;(void)wu;(void)wd;(void)gs;(void)ds;(void)gsel;(void)dsel;
    (void)q8;(void)qd;(void)bs;(void)et;(void)ew;(void)eo;(void)B;(void)thr;(void)out; return 0;
}
int main(int argc, char **argv) {
    if (argc != 7) { fprintf(stderr, "usage: %s shard abs_off rows cols input.f32 out.f32\n", argv[0]); return 2; }
    const char *shard = argv[1];
    uint64_t abs_off = strtoull(argv[2], NULL, 10);
    uint64_t rows = strtoull(argv[3], NULL, 10), cols = strtoull(argv[4], NULL, 10);
    size_t rb = (cols / 256u) * 144u, wbytes = rows * rb;
    uint8_t *w = malloc(wbytes);
    FILE *f = fopen(shard, "rb");
    if (!f || fseek(f, (long)abs_off, SEEK_SET) != 0 || fread(w, 1, wbytes, f) != wbytes) { perror("weights"); return 1; }
    fclose(f);
    float *x = malloc(cols * sizeof(float));
    f = fopen(argv[5], "rb");
    if (!f || fread(x, sizeof(float), cols, f) != cols) { perror("input"); return 1; }
    fclose(f);
    int8_t *q8 = calloc(cols, 1); float *qd = calloc(cols / 256u, sizeof(float)); int16_t *bs = calloc(cols / 16u, sizeof(int16_t));
    float *y = calloc(rows, sizeof(float));
    quant_q8_k(x, cols, q8, qd, bs);
    q4_matvec_q4k_q8(w, wbytes, 0, rows, cols, q8, cols, qd, cols / 256u, bs, cols / 16u, y, rows);
    f = fopen(argv[6], "wb");
    if (!f || fwrite(y, sizeof(float), rows, f) != rows) { perror("output"); return 1; }
    fclose(f);
    return 0;
}
