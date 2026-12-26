/* Turbo4 attention-path scalar vs NEON test (ARM) and scalar checksum (host). */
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

static uint32_t lcg(uint32_t *s) { *s = *s * 1664525u + 1013904223u; return *s; }
static float uni(uint32_t *s) { return ((float)((lcg(s) >> 8) & 0xffffu) / 32768.0f) - 1.0f; }
static uint32_t chk(const float *x, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) {
        uint32_t u; memcpy(&u, &x[i], 4);
        for (int k = 0; k < 4; k++) h = (h ^ ((u >> (8 * k)) & 255u)) * 16777619u;
    }
    return h;
}

int main(void) {
    enum { B = 8, NQ = B * 4096 };
    setenv("Q4_KV", "turbo4", 1);
    setenv("Q4_PROFILE", "0", 1);
    setenv("Q4_KV_VERIFY", "0", 1);
    q4_kv_cache_init(10, 64);
    float kv[512], vv[512], qn[NQ], gate[NQ], ref[NQ], got[NQ];
    uint32_t s = 0x31415926u;
    for (int j = 0; j < B; j++) {
        for (int i = 0; i < 512; i++) { kv[i] = uni(&s); vv[i] = uni(&s); }
        for (int kvh = 0; kvh < 2; kvh++) {
            q4_kv_cache_store(0, 0, (uint64_t)kvh, (uint64_t)j, kv, 256, (uint64_t)(kvh * 256), 256);
            q4_kv_cache_store(1, 0, (uint64_t)kvh, (uint64_t)j, vv, 256, (uint64_t)(kvh * 256), 256);
        }
    }
    for (int i = 0; i < NQ; i++) { qn[i] = uni(&s); gate[i] = uni(&s); }
    memset(ref, 0, sizeof(ref)); memset(got, 0, sizeof(got));
    q4_kv_prefill_attn_all_scalar(0, 0, B, qn, NQ, gate, NQ, ref, NQ);
    printf("SCALAR checksum=0x%08x first=%a last=%a\n", chk(ref, NQ), ref[0], ref[NQ - 1]);
#if Q4KV_HAVE_NEON
    q4_kv_prefill_attn_all_neon(0, 0, B, qn, NQ, gate, NQ, got, NQ);
    int diff = 0; float maxd = 0.0f; int first = -1;
    for (int i = 0; i < NQ; i++) {
        uint32_t a, b; memcpy(&a, &ref[i], 4); memcpy(&b, &got[i], 4);
        if (a != b) { if (first < 0) first = i; diff++; }
        float d = fabsf(ref[i] - got[i]); if (d > maxd) maxd = d;
        if (i % 4096 == 0) {
            /* per-head group checksum for the first token row */
            if (i < 16 * 256) printf("HEAD %d scalar=%a neon=%a diff=0x%08x\n", i / 256, ref[i], got[i], a ^ b);
        }
    }
    printf("NEON checksum=0x%08x diff_values=%d first_diff=%d maxabs=%a\n",
           chk(got, NQ), diff, first, maxd);
    printf("RESULT neon_close=%d\n", maxd <= 1e-5f ? 1 : 0);
#else
    printf("HOST_SCALAR attention checksum=0x%08x\n", chk(ref, NQ));
#endif
    return 0;
}
