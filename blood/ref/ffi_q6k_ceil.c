#include <immintrin.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MODEL "/home/yoav/models/Qwen3-1.7B-Q4_0.gguf"
#define Q8FILE "/home/yoav/blood/proj/data/q8_q6k.bin"
#define OFFSET 5960256UL
#define ROWS 512
#define BLOCKS 8
#define BSIZE 210
#define Q8B 292
static int TN = 1;
#define NTHREADS 8

static const uint8_t *W;
static int8_t Q8[BLOCKS * 256];
static float QD[BLOCKS];
static int16_t BS16[BLOCKS * 16];
static float Y[ROWS];
static pthread_barrier_t BAR;
static int ITERS;

static void load_files(void) {
    FILE *f = fopen(MODEL, "rb");
    if (!f) { perror("model"); exit(1); }
    size_t need = (size_t)ROWS * BLOCKS * BSIZE;
    uint8_t *w = (uint8_t*)aligned_alloc(64, need);
    if (fseek(f, OFFSET, SEEK_SET) != 0) { perror("seek"); exit(1); }
    if (fread(w, 1, need, f) != need) { perror("read model"); exit(1); }
    fclose(f);
    W = w;
    f = fopen(Q8FILE, "rb");
    if (!f) { perror("q8"); exit(1); }
    uint8_t *qb = malloc((size_t)BLOCKS * Q8B);
    if (fread(qb, 1, (size_t)BLOCKS * Q8B, f) != (size_t)BLOCKS * Q8B) { perror("read q8"); exit(1); }
    fclose(f);
    for (int bi = 0; bi < BLOCKS; bi++) {
        const uint8_t *b = qb + bi * Q8B;
        memcpy(&QD[bi], b, 4);
        memcpy(&Q8[bi * 256], b + 4, 256);
        memcpy(&BS16[bi * 16], b + 260, 32);
    }
    free(qb);
}

__attribute__((target("avx2,f16c")))
static inline int32_t hsum256(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2,f16c")))
static inline __m256i join16(uint16_t a, uint16_t b) {
    return _mm256_set_m128i(_mm_set1_epi16((short)b), _mm_set1_epi16((short)a));
}

__attribute__((target("avx2,f16c")))
static inline float dot_row(int r) {
    const uint8_t *row = W + (size_t)r * BLOCKS * BSIZE;
    float sumf = 0.0f;
    const __m256i m15 = _mm256_set1_epi8(15);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    for (int bi = 0; bi < BLOCKS; bi++) {
        const uint8_t *blk = row + bi * BSIZE;
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128;
        const int8_t *sc = (const int8_t*)(blk + 192);
        __m256i acc = _mm256_setzero_si256();
        for (int j = 0; j < 2; j++) {
            __m256i ql0 = _mm256_loadu_si256((const __m256i*)(ql + 64*j));
            __m256i ql1 = _mm256_loadu_si256((const __m256i*)(ql + 64*j + 32));
            __m256i qhv = _mm256_loadu_si256((const __m256i*)(qh + 32*j));
            __m256i w0 = _mm256_or_si256(_mm256_and_si256(ql0, m15), _mm256_and_si256(_mm256_slli_epi16(qhv, 4), m30));
            __m256i w1 = _mm256_or_si256(_mm256_and_si256(ql1, m15), _mm256_and_si256(_mm256_slli_epi16(qhv, 2), m30));
            __m256i w2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m15), _mm256_and_si256(qhv, m30));
            __m256i w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m15), _mm256_and_si256(_mm256_srli_epi16(qhv, 2), m30));
            const int8_t *qb = Q8 + bi * 256 + 128 * j;
            __m256i p0 = _mm256_maddubs_epi16(w0, _mm256_loadu_si256((const __m256i*)qb));
            __m256i p1 = _mm256_maddubs_epi16(w1, _mm256_loadu_si256((const __m256i*)(qb + 32)));
            __m256i p2 = _mm256_maddubs_epi16(w2, _mm256_loadu_si256((const __m256i*)(qb + 64)));
            __m256i p3 = _mm256_maddubs_epi16(w3, _mm256_loadu_si256((const __m256i*)(qb + 96)));
            int sb = 8 * j;
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p0, join16(sc[sb+0], sc[sb+1])));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p1, join16(sc[sb+2], sc[sb+3])));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p2, join16(sc[sb+4], sc[sb+5])));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p3, join16(sc[sb+6], sc[sb+7])));
        }
        uint16_t dh;
        memcpy(&dh, blk + 208, 2);
        float d = _cvtsh_ss(dh);
        float scale_f = QD[bi] * d;
        sumf += scale_f * (float)hsum256(acc);
        __m256i scv = _mm256_loadu_si256((const __m256i*)(blk + 192));
        __m256i bsv = _mm256_loadu_si256((const __m256i*)(BS16 + bi * 16));
        sumf += (-32.0f * scale_f) * (float)hsum256(_mm256_madd_epi16(scv, bsv));
    }
    return sumf;
}

static void *worker(void *arg) {
    int w = (int)(intptr_t)arg;
    int r0 = (ROWS * w) / TN;
    int r1 = (ROWS * (w + 1)) / TN;
    for (int it = 0; it < ITERS; it++) {
        pthread_barrier_wait(&BAR);
        for (int r = r0; r < r1; r++) Y[r] = dot_row(r);
        pthread_barrier_wait(&BAR);
    }
    return NULL;
}

int q6k_ceil(int threads, int iters) {
    (void)threads;
    ITERS = iters;
    load_files();
    /* 1-thread measurement */
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int it = 0; it < ITERS; it++) {
        for (int r = 0; r < ROWS; r++) Y[r] = dot_row(r);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ns1 = ((double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec)) / (double)ITERS;
    printf("ffi_q6k_threads=1 ns_per_matvec=%.0f us=%.3f y0=%.6f y1=%.6f\n", ns1, ns1/1000.0, Y[0], Y[1]);
    fflush(stdout);
    /* 8-thread measurement: 7 pthreads + main */
    TN = NTHREADS;
    pthread_barrier_init(&BAR, NULL, TN);
    pthread_t th[NTHREADS - 1];
    for (int w = 0; w < TN - 1; w++) pthread_create(&th[w], NULL, worker, (void*)(intptr_t)w);
    int mw = TN - 1;
    int r0 = (ROWS * mw) / TN;
    int r1 = (ROWS * (mw + 1)) / TN;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int it = 0; it < ITERS; it++) {
        pthread_barrier_wait(&BAR);
        for (int r = r0; r < r1; r++) Y[r] = dot_row(r);
        pthread_barrier_wait(&BAR);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    for (int w = 0; w < TN - 1; w++) pthread_join(th[w], NULL);
    double ns8 = ((double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec)) / (double)ITERS;
    printf("ffi_q6k_threads=8 ns_per_matvec=%.0f us=%.3f y0=%.6f y1=%.6f\n", ns8, ns8/1000.0, Y[0], Y[1]);
    fflush(stdout);
    return 0;
}
