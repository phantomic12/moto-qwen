/* NEON CPU reference for one Qwen4 routed expert (float32 weights).
 * usage: expert_ref_neon <weights.f32> <x.f32> <B> <iters> <out.f32>
 * weights.f32 = Wg[512][2048] Wd... layout: Wg, Wu (512x2048), Wd (2048x512),
 * all row-major [out][in]. x is B*2048 float32. Output y is B*2048 float32.
 * Computes silu(Wg*x)*Wu*x then Wd*h in float32 with 4 pthreads.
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

static const float *Wg, *Wu, *Wd;
static const float *X;
static float *Y;
static int g_B, g_it;
static float g_y[1]; /* unused */

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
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
    int nt = 4;
    for (int rep = 0; rep < g_it; ++rep) {
        for (int t = tid; t < g_B; t += nt) {
            const float *x = X + (size_t)t * D;
            float g[H], u[H], h[H], *y = Y + (size_t)t * D;
            for (int r = 0; r < H; ++r) g[r] = dot_neon(Wg + (size_t)r * D, x, D);
            for (int r = 0; r < H; ++r) u[r] = dot_neon(Wu + (size_t)r * D, x, D);
            for (int r = 0; r < H; ++r) h[r] = silu_f(g[r]) * u[r];
            for (int r = 0; r < D; ++r) y[r] = dot_neon(Wd + (size_t)r * H, h, H);
        }
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: %s weights.f32 x.f32 B iters out.f32\n", argv[0]);
        return 2;
    }
    int B = atoi(argv[3]);
    int iters = atoi(argv[4]);
    if (B <= 0 || iters <= 0) return 2;
    size_t wn = (size_t)H * D * 3;
    float *w = (float *)malloc(wn * sizeof(float));
    float *x = (float *)malloc((size_t)B * D * sizeof(float));
    float *y = (float *)malloc((size_t)B * D * sizeof(float));
    if (!w || !x || !y) { fprintf(stderr, "alloc failed\n"); return 1; }
    FILE *f = fopen(argv[1], "rb");
    if (!f || fread(w, sizeof(float), wn, f) != wn) { perror("weights"); return 1; }
    fclose(f);
    f = fopen(argv[2], "rb");
    if (!f || fread(x, sizeof(float), (size_t)B * D, f) != (size_t)B * D) { perror("x"); return 1; }
    fclose(f);
    Wg = w; Wu = w + (size_t)H * D; Wd = w + (size_t)2 * H * D;
    X = x; Y = y; g_B = B; g_it = iters;
    (void)g_y;

    pthread_t th[4];
    double t0 = now_ms();
    for (int i = 0; i < 4; ++i) pthread_create(&th[i], NULL, worker, (void *)(intptr_t)i);
    for (int i = 0; i < 4; ++i) pthread_join(th[i], NULL);
    double t1 = now_ms();
    double per = (t1 - t0) / iters;
    double macs = 3.0 * (double)B * H * D;
    printf("cpu_neon B=%d iters=%d ms_per_batch=%.3f gmac_s=%.3f threads=4\n",
           B, iters, per, macs / (per * 1e6));
    f = fopen(argv[5], "wb");
    if (!f || fwrite(y, sizeof(float), (size_t)B * D, f) != (size_t)B * D) { perror("out"); return 1; }
    fclose(f);
    printf("wrote %s (%d floats)\n", argv[5], B * D);
    free(w); free(x); free(y);
    return 0;
}
