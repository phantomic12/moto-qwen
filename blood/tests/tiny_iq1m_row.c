// Standalone engine IQ1_M row-dot check.
//
// Input file (little endian):
//   uint64 cols, uint64 row_bytes, uint64 nblocks
//   row[row_bytes]
//   float qd[nblocks]
//   int8  q8[nblocks*256]
//   int16 bs[nblocks*16]
//
// Prints the dot from the engine's single-row IQ1_M routine and from its
// 4-token dot4 routine. New test only; no kernel source is changed.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/qwen4_simd.c"

uint64_t q4_kv_prof_bytes(void) { return 0; }
void q4_kv_prof_reset_bytes(void) {}

int q4_gpu_moe_groups(const uint8_t *w, size_t wlen,
    uint64_t w_gate, uint64_t w_up, uint64_t w_down,
    uint64_t gate_stride, uint64_t down_stride,
    int gate_sel, int down_sel,
    const int8_t *q8all, const float *qdall, const int16_t *bsall,
    const uint16_t *etok, const float *ew, const uint64_t *eoff,
    uint64_t B, uint64_t threshold, float *out) {
    (void)w; (void)wlen; (void)w_gate; (void)w_up; (void)w_down;
    (void)gate_stride; (void)down_stride; (void)gate_sel; (void)down_sel;
    (void)q8all; (void)qdall; (void)bsall; (void)etok; (void)ew; (void)eoff;
    (void)B; (void)threshold; (void)out;
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s INPUT.bin\n", argv[0]);
        return 2;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("fopen"); return 2; }
    uint64_t hdr[3];
    if (fread(hdr, sizeof(uint64_t), 3, f) != 3) {
        fprintf(stderr, "short header\n");
        return 2;
    }
    uint64_t cols = hdr[0], row_bytes = hdr[1], nblocks = hdr[2];
    uint8_t *row = (uint8_t *)malloc(row_bytes);
    float *qd = (float *)malloc(nblocks * sizeof(float));
    int8_t *q8 = (int8_t *)malloc(nblocks * 256u);
    int16_t *bs = (int16_t *)malloc(nblocks * 16u * sizeof(int16_t));
    if (!row || !qd || !q8 || !bs) { fprintf(stderr, "oom\n"); return 2; }
    if (fread(row, 1, row_bytes, f) != row_bytes ||
        fread(qd, sizeof(float), nblocks, f) != nblocks ||
        fread(q8, 1, nblocks * 256u, f) != nblocks * 256u ||
        fread(bs, sizeof(int16_t), nblocks * 16u, f) != nblocks * 16u) {
        fprintf(stderr, "short input\n");
        return 2;
    }
    fclose(f);
    float y_row = q4_dot_iq1m_q8_row(row, 0, cols, q8, qd, bs);
    const int8_t *q8a[4] = {q8, q8, q8, q8};
    const float *qda[4] = {qd, qd, qd, qd};
    const int16_t *bsa[4] = {bs, bs, bs, bs};
    float y4[4];
    q4_dot4_iq1m(row, 0, cols, q8a, qda, bsa, y4);
    printf("engine_row=%.9g\n", (double)y_row);
    printf("engine_dot4=%.9g\n", (double)y4[0]);
    free(row); free(qd); free(q8); free(bs);
    return 0;
}
