/* CPU NEON reference for the 256-token layer prototype.
 * usage: layer_ref <weights.f32> <x.f32> <ids.u16> <w.f32> <in_scale> <in_off> <out.f32>
 * All 256 experts in the prototype use the same ternary expert weights, so for
 * token t the expert output y(xq[t]) is multiplied by sum_k w[t,k].
 * xq is the dequantized UFIXED16 input with the graph's in_scale/in_off.
 * 4 pthreads over tokens.
 */
#define _GNU_SOURCE
#include <arm_neon.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

#define D 2048
#define H 512
#define B 256
#define TOPK 8

static const float *Wg, *Wu, *Wd;
static float *XQ, *OUT, *GW;
static uint16_t *IDS;

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
static inline float dot_neon(const float *w, const float *x, int n) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        a0 = vfmaq_f32(a0, vld1q_f32(w + i), vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
    }
    a0 = vaddq_f32(a0, a1);
    float s = vaddvq_f32(a0);
    for (; i < n; ++i) s += w[i] * x[i];
    return s;
}
static inline float silu_f(float v) { return v / (1.0f + expf(-v)); }
static void *worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    for (int t = tid; t < B; t += 4) {
        const float *x = XQ + (size_t)t * D;
        float *y = OUT + (size_t)t * D;
        float g[H], u[H], h[H];
        for (int r = 0; r < H; ++r) g[r] = dot_neon(Wg + (size_t)r * D, x, D);
        for (int r = 0; r < H; ++r) u[r] = dot_neon(Wu + (size_t)r * D, x, D);
        for (int r = 0; r < H; ++r) h[r] = silu_f(g[r]) * u[r];
        for (int r = 0; r < D; ++r) y[r] = dot_neon(Wd + (size_t)r * H, h, H);
        float sw = 0.0f;
        for (int k = 0; k < TOPK; ++k) sw += GW[t * TOPK + k];
        for (int r = 0; r < D; ++r) y[r] *= sw;
    }
    return NULL;
}
int main(int argc, char **argv) {
    if (argc != 8) {
        fprintf(stderr, "usage: %s weights.f32 x.f32 ids.u16 w.f32 in_scale in_off out.f32\n", argv[0]);
        return 2;
    }
    float in_scale = (float)atof(argv[5]);
    int32_t in_off = (int32_t)atoi(argv[6]);
    size_t wn = (size_t)H * D * 3;
    float *w = malloc(wn * sizeof(float));
    float *x = malloc((size_t)B * D * sizeof(float));
    XQ = malloc((size_t)B * D * sizeof(float));
    OUT = calloc((size_t)B * D, sizeof(float));
    GW = malloc(B * TOPK * sizeof(float));
    IDS = malloc(B * TOPK * sizeof(uint16_t));
    if (!w || !x || !XQ || !OUT || !GW || !IDS) return 1;
    FILE *f = fopen(argv[1], "rb");
    if (!f || fread(w, sizeof(float), wn, f) != wn) { perror("weights"); return 1; }
    fclose(f);
    f = fopen(argv[2], "rb");
    if (!f || fread(x, sizeof(float), (size_t)B * D, f) != B * D) { perror("x"); return 1; }
    fclose(f);
    f = fopen(argv[3], "rb");
    if (!f || fread(IDS, sizeof(uint16_t), B * TOPK, f) != B * TOPK) { perror("ids"); return 1; }
    fclose(f);
    f = fopen(argv[4], "rb");
    if (!f || fread(GW, sizeof(float), B * TOPK, f) != B * TOPK) { perror("w"); return 1; }
    fclose(f);
    for (size_t i = 0; i < (size_t)B * D; ++i) {
        long q = lround((double)x[i] / (double)in_scale - (double)in_off);
        if (q < 0) q = 0; if (q > 65535) q = 65535;
        XQ[i] = ((float)q + (float)in_off) * in_scale;
    }
    Wg = w; Wu = w + (size_t)H * D; Wd = w + (size_t)2 * H * D;
    pthread_t th[4];
    double t0 = now_ms();
    for (int i = 0; i < 4; ++i) pthread_create(&th[i], NULL, worker, (void *)(intptr_t)i);
    for (int i = 0; i < 4; ++i) pthread_join(th[i], NULL);
    double t1 = now_ms();
    printf("layer_ref B=%d threads=4 ms=%.1f (all experts share the same synthetic weights)\n", B, t1 - t0);
    f = fopen(argv[7], "wb");
    if (!f || fwrite(OUT, sizeof(float), (size_t)B * D, f) != B * D) { perror("out"); return 1; }
    fclose(f);
    return 0;
}
