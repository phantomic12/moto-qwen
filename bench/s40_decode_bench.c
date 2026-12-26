/* Host decode-cost microbenchmark: q8_0 vs turbo4 V decode, same shapes.
 * Measures WHT, sign-table/centroid work, unpack/axpy and full attention row. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "../blood/src/q4_kv.c"

void q4_prof_add(uint64_t slot, uint64_t ns) { (void)slot; (void)ns; }
void q4_parallel_rows_force(void (*fn)(void *, uint64_t), void *ctx, uint64_t rows) {
    for (uint64_t r = 0; r < rows; r++) fn(ctx, r);
}
void q4_parallel_rows_force_dyn(void (*fn)(void *, uint64_t), void *ctx, uint64_t rows) {
    for (uint64_t r = 0; r < rows; r++) fn(ctx, r);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
static float rnd(uint32_t *s) {
    *s = *s * 1664525u + 1013904223u;
    return ((float)((*s >> 8) & 0xffffu) / 32768.0f) - 1.0f;
}
__attribute__((noinline)) static void bench_signs(float *dst, const float *src) {
    for (int i = 0; i < 128; i++) dst[i] = src[i] * q4t4_fork_s2[i];
    for (int i = 0; i < 128; i++) dst[i] = dst[i] * q4t4_fork_s1[i];
}
__attribute__((noinline)) static void bench_cent(const uint8_t *d, float *dst) {
    for (int j = 0; j < 64; j++) {
        uint8_t q = d[2 + j];
        dst[2 * j] = q4t4_cent[q & 15u];
        dst[2 * j + 1] = q4t4_cent[q >> 4];
    }
}
__attribute__((noinline)) static void bench_norm_sign(float *dst, const float *tmp, float norm) {
    for (int i = 0; i < 128; i++) dst[i] = norm * (tmp[i] * q4t4_fork_s1[i]);
}

int main(void) {
    enum { N = 256, NP = 1024 };
    uint32_t seed = 0x12345678u;
    float v[N], y[N], qv[N], acc[N];
    for (int i = 0; i < N; i++) { v[i] = rnd(&seed); qv[i] = rnd(&seed); }
    uint8_t vt[N / 128 * 66], vq[N / 32 * 34];
    q4_kv_pack_turbo4(v, vt, N);
    q4_kv_pack_q8_0(v, vq, N);

    /* WHT alone on 128 floats. */
    float buf[128];
    for (int i = 0; i < 128; i++) buf[i] = rnd(&seed);
    int it = 200000;
    double t0 = now_s();
    for (int k = 0; k < it; k++) { q4kv_fwht128(buf); buf[0] += 1e-30f; }
    double t_wht = (now_s() - t0) / it * 1e9;

    /* s1/s2 sign multiplies and centroid expansion alone. */
    float tmp[128], base[128];
    for (int i = 0; i < 128; i++) base[i] = rnd(&seed);
    t0 = now_s();
    for (int k = 0; k < it; k++) { bench_signs(tmp, base); } 
    double t_sgn = (now_s() - t0) / it * 1e9;

    t0 = now_s();
    for (int k = 0; k < it; k++) { bench_cent(vt, tmp); }
    double t_load = (now_s() - t0) / it * 1e9;
    t0 = now_s();
    for (int k = 0; k < it; k++) { bench_norm_sign(y, tmp, 1.0f); }
    double t_norm = (now_s() - t0) / it * 1e9;

    /* Unpack 256 values, turbo4 vs q8_0. */
    it = 50000;
    volatile float sink = 0.0f;
    t0 = now_s();
    for (int k = 0; k < it; k++) { q4_kv_unpack_turbo4(vt, y, N); sink += y[k & 255]; }
    double t_ut4 = (now_s() - t0) / it * 1e9;
    t0 = now_s();
    for (int k = 0; k < it; k++) { q4_kv_unpack_q8_0(vq, y, N); sink += y[k & 255]; }
    double t_uq8 = (now_s() - t0) / it * 1e9;

    /* Axpy 256 values, turbo4 vs q8_0. */
    memset(acc, 0, sizeof acc);
    t0 = now_s();
    for (int k = 0; k < it; k++) { q4_kv_axpy_turbo4(0.1f, vt, acc, N); sink += acc[k & 255]; }
    double t_at4 = (now_s() - t0) / it * 1e9;
    memset(acc, 0, sizeof acc);
    t0 = now_s();
    for (int k = 0; k < it; k++) { q4_kv_axpy_q8_0(0.1f, vq, acc, N); sink += acc[k & 255]; }
    double t_aq8 = (now_s() - t0) / it * 1e9;

    /* Full attention scalar row at npos=1024, 10 repeats, slot 0. */
    static float qn[4096], gate[4096], out[4096];
    for (int i = 0; i < 4096; i++) { qn[i] = rnd(&seed) * 0.05f; gate[i] = rnd(&seed); }
    double attn_ms[2];
    const char *kvs[2] = { "q8_0", "turbo4" };
    for (int m = 0; m < 2; m++) {
        setenv("Q4_KV", kvs[m], 1);
        q4_kv_cache_init(1, NP);
        for (int j = 0; j < NP; j++) {
            float k[512], vv[512];
            for (int i = 0; i < 512; i++) { k[i] = rnd(&seed) * 0.05f; vv[i] = rnd(&seed); }
            q4_kv_cache_store(0, 0, 0, (uint64_t)j, k, 512, 0, 256);
            q4_kv_cache_store(0, 0, 1, (uint64_t)j, k, 512, 256, 256);
            q4_kv_cache_store(1, 0, 0, (uint64_t)j, vv, 512, 0, 256);
            q4_kv_cache_store(1, 0, 1, (uint64_t)j, vv, 512, 256, 256);
        }
        memset(out, 0, sizeof out);
        int reps = 20;
        t0 = now_s();
        for (int r = 0; r < reps; r++) {
            q4_kv_attn_full_scalar(0, NP, qn, 4096, gate, 4096, out, 4096);
            sink += out[r & 4095];
        }
        attn_ms[m] = (now_s() - t0) / reps * 1000.0;
    }
    printf("sink=%f\n", (double)sink);
    printf("wht128_ns=%.2f signs2x128_ns=%.2f centroid128_ns=%.2f norm_sign128_ns=%.2f\n", t_wht, t_sgn, t_load, t_norm);
    printf("unpack256_ns turbo4=%.2f q8_0=%.2f ratio=%.2f extra=%.2f\n", t_ut4, t_uq8, t_ut4 / t_uq8, t_ut4 - t_uq8);
    printf("axpy256_ns turbo4=%.2f q8_0=%.2f ratio=%.2f extra=%.2f\n", t_at4, t_aq8, t_at4 / t_aq8, t_at4 - t_aq8);
    printf("attn1024_ms q8_0=%.3f turbo4=%.3f delta_pct=%.2f\n", attn_ms[0], attn_ms[1],
           (attn_ms[1] / attn_ms[0] - 1.0) * 100.0);
    return 0;
}
