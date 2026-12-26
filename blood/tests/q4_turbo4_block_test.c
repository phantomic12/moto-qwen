/* Fixed-block turbo4 quantize/dequantize test for host and ARM.
 * Prints every dequantized value as a hex float and a bitwise checksum.
 * On ARM it also runs the NEON turbo4 decode and compares it with scalar.
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "../src/q4_kv.c"

void q4_prof_add(uint64_t slot, uint64_t ns) { (void)slot; (void)ns; }
void q4_parallel_rows_force(void (*fn)(void *, uint64_t), void *ctx, uint64_t rows) {
    for (uint64_t r = 0; r < rows; r++) fn(ctx, r);
}
void q4_parallel_rows_force_dyn(void (*fn)(void *, uint64_t), void *ctx, uint64_t rows) {
    for (uint64_t r = 0; r < rows; r++) fn(ctx, r);
}

static uint32_t lcg(uint32_t *s) {
    *s = *s * 1664525u + 1013904223u;
    return *s;
}
static float uni(uint32_t *s) {
    return ((float)((lcg(s) >> 8) & 0xffffu) / 32768.0f) - 1.0f;
}
static uint32_t bits_checksum(const float *x, int n) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, &x[i], 4);
        h = (h ^ (u & 0xffu)) * 16777619u;
        h = (h ^ ((u >> 8) & 0xffu)) * 16777619u;
        h = (h ^ ((u >> 16) & 0xffu)) * 16777619u;
        h = (h ^ ((u >> 24) & 0xffu)) * 16777619u;
    }
    return h;
}
static void make_block(int mode, float *v) {
    uint32_t s = 0x12345678u + (uint32_t)mode * 0x9e3779b9u;
    if (mode == 0) {
        for (int i = 0; i < 128; i++) v[i] = uni(&s);
    } else if (mode == 1) {
        for (int i = 0; i < 128; i++) v[i] = 100.0f * uni(&s);
    } else if (mode == 2) {
        for (int i = 0; i < 128; i++) v[i] = 0.001f * uni(&s);
    } else if (mode == 3) {
        static const float edge[8] = {-128.0f, -127.0f, -1.0f, 0.0f, 1.0f, 64.0f, 126.0f, 127.0f};
        for (int i = 0; i < 128; i++) v[i] = edge[(i * 5 + (i >> 2)) & 7] / 64.0f;
    } else if (mode == 4) {
        for (int i = 0; i < 128; i++) v[i] = 0.0f;
        v[0] = -0.001f; v[1] = 100.0f; v[63] = -100.0f; v[64] = 0.0001f; v[126] = 3.5f; v[127] = -0.25f;
    } else if (mode == 5) {
        for (int i = 0; i < 128; i++) v[i] = (i & 1) ? -0.5f : 0.5f;
        v[0] = 0.241529f; v[1] = -0.241529f; v[2] = 0.011349f; v[3] = -0.011349f;
    } else {
        for (int i = 0; i < 128; i++) v[i] = 0.0f;
    }
}

int main(void) {
    enum { NB = 7, N = 128 };
    float v[N], y[N];
    uint8_t p[66];
    for (int b = 0; b < NB; b++) {
        make_block(b, v);
        memset(p, 0, sizeof(p));
        q4_kv_pack_turbo4(v, p, N);
        q4_kv_unpack_turbo4(p, y, N);
        uint32_t ph = 0;
        for (int j = 0; j < 66; j++) ph = (ph ^ p[j]) * 16777619u + 0x9e3779b9u;
        printf("BLOCK %d packed_checksum=0x%08x scalar_checksum=0x%08x\n",
               b, ph, bits_checksum(y, N));
        for (int i = 0; i < N; i++) printf("B%d S %d %a\n", b, i, y[i]);
#if Q4KV_HAVE_NEON
        float yn[N];
        q4kv_turbo4_deq128_neon(p, yn);
        int diff = 0;
        float maxd = 0.0f;
        for (int i = 0; i < N; i++) {
            uint32_t a, c;
            memcpy(&a, &y[i], 4); memcpy(&c, &yn[i], 4);
            if (a != c && !(isnan(y[i]) && isnan(yn[i]))) diff++;
            float d = fabsf(y[i] - yn[i]);
            if (d > maxd) maxd = d;
        }
        printf("BLOCK %d neon_checksum=0x%08x neon_vs_scalar_diff=%d maxabs=%a\n",
               b, bits_checksum(yn, N), diff, maxd);
        for (int i = 0; i < N; i++) printf("B%d N %d %a\n", b, i, yn[i]);
        printf("ARM_RESULT block=%d neon_equal=%d\n", b, diff == 0 ? 1 : 0);
#else
        printf("HOST_SCALAR block=%d\n", b);
#endif
    }
    return 0;
}
