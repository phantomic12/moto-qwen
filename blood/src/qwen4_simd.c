// Qwen4 matvec kernels in C with build-time SIMD path selection.
// Build with -DQ4_SIMD_AVX2 for x86 AVX2; aarch64/NEON is selected automatically
// and takes priority over the shared Q4_SIMD_AVX2 package flag.
// Define Q4_FORCE_SCALAR for the scalar fallback.
// All public functions compute each output row independently; the caller
// supplies the full weight slice and the q8/bf16/f32 activation vector.
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <pthread.h>
#include <math.h>
#include <stdio.h>
#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if defined(Q4_FORCE_SCALAR)
#define Q4_USE_SCALAR 1
#elif defined(__aarch64__) || defined(__ARM_NEON) || defined(Q4_SIMD_NEON)
#define Q4_USE_NEON 1
#include <arm_neon.h>
#elif defined(Q4_SIMD_AVX2) || defined(__AVX2__)
#define Q4_USE_AVX2 1
#include <immintrin.h>
#else
#define Q4_USE_SCALAR 1
#endif

#include "qwen4_grids.inc"

#if defined(Q4_USE_AVX2)
#if defined(__clang__) || defined(__GNUC__)
#define Q4_TARGET __attribute__((target("avx2,fma")))
#else
#define Q4_TARGET
#endif
#else
#define Q4_TARGET
#endif

// ---------------------------------------------------------------------------
// Persistent row pool. Each output row is computed by one worker; there is
// no cross-thread reduction, so results are identical for any thread count.
// ---------------------------------------------------------------------------
#define Q4_MAX_THREADS 16
static uint64_t g_q4_matvec_ns = 0;
static uint64_t g_q4_matvec_calls = 0;
static uint64_t g_q4_matvec_bytes = 0;
static uint64_t g_q4_barriers = 0;
static uint64_t g_q4_futex_sleeps = 0;
static uint64_t g_q4_futex_wakes = 0;
static inline uint64_t q4_now_ns(void);
typedef void (*q4_row_fn)(void *ctx, uint64_t r);
#define Q4_SPIN_ITERS 200000
static inline void q4_cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}
typedef struct {
    pthread_t workers[Q4_MAX_THREADS];
    int initialized;
    int nthreads;
    unsigned long gen;
    int done;
    int sleepers;
    q4_row_fn fn;
    void *ctx;
    uint64_t rows;
} Q4Pool;
static Q4Pool g_q4_pool;
static pthread_mutex_t g_q4_init_mu = PTHREAD_MUTEX_INITIALIZER;
static void *q4_worker_main(void *arg) {
    int id = (int)(intptr_t)arg;
    unsigned long seen = 0;
    for (;;) {
        int spins = 0;
        while (__atomic_load_n(&g_q4_pool.gen, __ATOMIC_ACQUIRE) == seen) {
            if (++spins < Q4_SPIN_ITERS) { q4_cpu_relax(); continue; }
#if defined(__linux__)
            __atomic_add_fetch(&g_q4_pool.sleepers, 1, __ATOMIC_ACQ_REL);
            if (__atomic_load_n(&g_q4_pool.gen, __ATOMIC_ACQUIRE) == seen) {
                __atomic_add_fetch(&g_q4_futex_sleeps, 1, __ATOMIC_RELAXED);
                (void)syscall(SYS_futex, &g_q4_pool.gen, FUTEX_WAIT_PRIVATE, seen, NULL, NULL, 0);
            }
            __atomic_sub_fetch(&g_q4_pool.sleepers, 1, __ATOMIC_ACQ_REL);
#endif
            spins = 0;
        }
        seen = __atomic_load_n(&g_q4_pool.gen, __ATOMIC_ACQUIRE);
        q4_row_fn fn = g_q4_pool.fn;
        void *ctx = g_q4_pool.ctx;
        uint64_t rows = g_q4_pool.rows;
        int nt = g_q4_pool.nthreads;
        uint64_t a = (rows * (uint64_t)id) / (uint64_t)nt;
        uint64_t b = (rows * (uint64_t)(id + 1)) / (uint64_t)nt;
        for (uint64_t r = a; r < b; ++r) fn(ctx, r);
        __atomic_add_fetch(&g_q4_pool.done, 1, __ATOMIC_ACQ_REL);
    }
    return NULL;
}
static int q4_thread_count(void) {
    const char *e = getenv("Q4_THREADS");
    if (!e || !*e) {
#if defined(__aarch64__)
        return 4;
#else
        return 1;
#endif
    }
    int n = atoi(e);
    if (n < 1) n = 1;
    if (n > Q4_MAX_THREADS) n = Q4_MAX_THREADS;
    return n;
}
static void q4_parallel_rows(q4_row_fn fn, void *ctx, uint64_t rows) {
    uint64_t t_start = q4_now_ns();
    int nt = q4_thread_count();
    if (nt > 1 && rows >= 128u) {
        if (!__atomic_load_n(&g_q4_pool.initialized, __ATOMIC_ACQUIRE)) {
            pthread_mutex_lock(&g_q4_init_mu);
            if (!g_q4_pool.initialized) {
                g_q4_pool.nthreads = nt;
                __atomic_store_n(&g_q4_pool.gen, 0, __ATOMIC_RELAXED);
                __atomic_store_n(&g_q4_pool.done, 0, __ATOMIC_RELAXED);
                __atomic_store_n(&g_q4_pool.sleepers, 0, __ATOMIC_RELAXED);
                for (int i = 1; i < nt; ++i) {
                    pthread_create(&g_q4_pool.workers[i], NULL, q4_worker_main, (void *)(intptr_t)i);
                }
                __atomic_store_n(&g_q4_pool.initialized, 1, __ATOMIC_RELEASE);
            }
            pthread_mutex_unlock(&g_q4_init_mu);
        } else if (g_q4_pool.nthreads != nt) {
            nt = g_q4_pool.nthreads;
        }
        if (nt > 1) {
            g_q4_pool.fn = fn;
            g_q4_pool.ctx = ctx;
            g_q4_pool.rows = rows;
            __atomic_store_n(&g_q4_pool.done, 0, __ATOMIC_RELAXED);
            unsigned long g = __atomic_load_n(&g_q4_pool.gen, __ATOMIC_RELAXED);
            __atomic_store_n(&g_q4_pool.gen, g + 1, __ATOMIC_RELEASE);
            if (__atomic_load_n(&g_q4_pool.sleepers, __ATOMIC_ACQUIRE) > 0) {
#if defined(__linux__)
                __atomic_add_fetch(&g_q4_futex_wakes, 1, __ATOMIC_RELAXED);
                (void)syscall(SYS_futex, &g_q4_pool.gen, FUTEX_WAKE_PRIVATE, Q4_MAX_THREADS, NULL, NULL, 0);
#endif
            }
            uint64_t b = rows / (uint64_t)nt;
            for (uint64_t r = 0; r < b; ++r) fn(ctx, r);
            while (__atomic_load_n(&g_q4_pool.done, __ATOMIC_ACQUIRE) < nt - 1) q4_cpu_relax();
            g_q4_barriers++;
            g_q4_matvec_ns += q4_now_ns() - t_start;
            g_q4_matvec_calls++;
            return;
        }
    }
    for (uint64_t r = 0; r < rows; ++r) fn(ctx, r);
    g_q4_matvec_ns += q4_now_ns() - t_start;
    g_q4_matvec_calls++;
}

// ---------------------------------------------------------------------------
// Expert pager/cache: copies expert matrices into a bounded LRU heap cache
// keyed by (offset, rows, cols, op). Hits use the cached copy; misses memcpy
// from the mapped weights and record load time. Disabled by default: the
// decode working set is 1080 expert/shared-expert matrices (1024 entries
// thrashed it and copied ~134 MB/token, ~500 ms/token). Q4_EXPERT_CACHE=N
// with N > 0 enables it for experiments.
// ---------------------------------------------------------------------------
typedef struct {
    uint64_t off, rows, cols;
    int op;
    uint64_t *pad;
    uint8_t *data;
    size_t size;
    int valid;
    int prev, next;
} Q4CacheEntry;
typedef struct {
    int init_done;
    int enabled;
    int cap;
    int count;
    int head, tail;
    Q4CacheEntry *entries;
    uint64_t hits, misses, evictions, bytes_copied, copy_ns;
} Q4ExpertCache;
static Q4ExpertCache g_q4_cache;

static inline uint64_t q4_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
static void q4_cache_init(void) {
    if (g_q4_cache.init_done) return;
    g_q4_cache.init_done = 1;
    const char *e = getenv("Q4_EXPERT_CACHE");
    int cap = 0;
    if (e && *e) cap = atoi(e);
    if (cap < 0) cap = 0;
    if (cap > 65536) cap = 65536;
    g_q4_cache.cap = cap;
    g_q4_cache.enabled = cap > 0;
    g_q4_cache.head = -1;
    g_q4_cache.tail = -1;
    if (g_q4_cache.enabled) {
        g_q4_cache.entries = (Q4CacheEntry *)calloc((size_t)cap, sizeof(Q4CacheEntry));
        if (!g_q4_cache.entries) {
            g_q4_cache.enabled = 0;
            g_q4_cache.cap = 0;
        }
    }
}
static void q4_cache_detach(Q4CacheEntry *e, int idx) {
    if (e->prev >= 0) g_q4_cache.entries[e->prev].next = e->next; else g_q4_cache.head = e->next;
    if (e->next >= 0) g_q4_cache.entries[e->next].prev = e->prev; else g_q4_cache.tail = e->prev;
    e->prev = -1; e->next = -1;
}
static void q4_cache_push_head(int idx) {
    Q4CacheEntry *e = &g_q4_cache.entries[idx];
    e->prev = -1;
    e->next = g_q4_cache.head;
    if (g_q4_cache.head >= 0) g_q4_cache.entries[g_q4_cache.head].prev = idx;
    g_q4_cache.head = idx;
    if (g_q4_cache.tail < 0) g_q4_cache.tail = idx;
}
static Q4CacheEntry *q4_cache_get(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows,
                                  uint64_t cols, size_t rb, int op) {
    if (op == 0) return NULL;
    size_t size = (size_t)(rows * rb);
    if (size == 0 || abs_off > (uint64_t)wlen || size > (size_t)wlen - (size_t)abs_off) return NULL;
    for (int i = 0; i < g_q4_cache.count; ++i) {
        Q4CacheEntry *e = &g_q4_cache.entries[i];
        if (e->valid && e->off == abs_off && e->rows == rows && e->cols == cols && e->op == op) {
            g_q4_cache.hits++;
            q4_cache_detach(e, i);
            q4_cache_push_head(i);
            return e;
        }
    }
    g_q4_cache.misses++;
    int idx;
    if (g_q4_cache.count < g_q4_cache.cap) {
        idx = g_q4_cache.count++;
    } else {
        idx = g_q4_cache.tail;
        Q4CacheEntry *old = &g_q4_cache.entries[idx];
        q4_cache_detach(old, idx);
        g_q4_cache.evictions++;
    }
    Q4CacheEntry *e = &g_q4_cache.entries[idx];
    if (e->size < size) {
        uint8_t *nd = (uint8_t *)realloc(e->data, size);
        if (!nd) {
            e->valid = 0;
            e->data = NULL;
            e->size = 0;
            // keep list consistent: remove entry from cache if it was counted
            return NULL;
        }
        e->data = nd;
        e->size = size;
    }
    e->valid = 1;
    e->off = abs_off;
    e->rows = rows;
    e->cols = cols;
    e->op = op;
    uint64_t t0 = q4_now_ns();
    memcpy(e->data, w + abs_off, size);
    uint64_t t1 = q4_now_ns();
    g_q4_cache.copy_ns += (t1 - t0);
    g_q4_cache.bytes_copied += (uint64_t)size;
    q4_cache_push_head(idx);
    return e;
}

enum Q4Op {
    Q4_OP_F32 = 1,
    Q4_OP_BF16,
    Q4_OP_Q80,
    Q4_OP_Q4K,
    Q4_OP_Q5K,
    Q4_OP_IQ1S,
    Q4_OP_IQ1M,
    Q4_OP_IQ2XXS,
    Q4_OP_IQ2XS
};
typedef struct {
    int op;
    const uint8_t *w;
    uint64_t abs_off, rows, cols, rb;
    const int8_t *q8;
    const float *qd;
    const int16_t *bs;
    const uint16_t *x16;
    const float *x32;
    float *y;
} Q4Ctx;

Q4_TARGET static float q4_dot_f32_row(const uint8_t *w, uint64_t row_off, uint64_t cols, const float *x);
Q4_TARGET static float q4_dot_bf16_row(const uint8_t *w, uint64_t row_off, uint64_t cols, const uint16_t *x);
Q4_TARGET static float q4_dot_q8_0_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols, const int8_t *q8, const float *qd);
Q4_TARGET static float q4_dot_q4k_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols, const int8_t *q8, const float *qd, const int16_t *bsum16);
Q4_TARGET static float q4_dot_q5k_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols, const int8_t *q8, const float *qd, const int16_t *bsum16);
Q4_TARGET static float q4_dot_iq1s_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols, const int8_t *q8, const float *qd, const int16_t *bsum16);
Q4_TARGET static float q4_dot_iq1m_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols, const int8_t *q8, const float *qd, const int16_t *bsum16);
Q4_TARGET static float q4_dot_iq2xxs_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols, const int8_t *q8, const float *qd, const int16_t *bsum16);
Q4_TARGET static float q4_dot_iq2xs_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols, const int8_t *q8, const float *qd, const int16_t *bsum16);

Q4_TARGET static void q4_run_row(void *vc, uint64_t r) {
    Q4Ctx *c = (Q4Ctx *)vc;
    if (r == 0u) __atomic_fetch_add(&g_q4_matvec_bytes, c->rows * c->rb, __ATOMIC_RELAXED);
    uint64_t off = c->abs_off + r * c->rb;
    float v = 0.0f;
    switch (c->op) {
        case Q4_OP_F32: v = q4_dot_f32_row(c->w, off, c->cols, c->x32); break;
        case Q4_OP_BF16: v = q4_dot_bf16_row(c->w, off, c->cols, c->x16); break;
        case Q4_OP_Q80: v = q4_dot_q8_0_q8_row(c->w, off, c->cols, c->q8, c->qd); break;
        case Q4_OP_Q4K: v = q4_dot_q4k_q8_row(c->w, off, c->cols, c->q8, c->qd, c->bs); break;
        case Q4_OP_Q5K: v = q4_dot_q5k_q8_row(c->w, off, c->cols, c->q8, c->qd, c->bs); break;
        case Q4_OP_IQ1S: v = q4_dot_iq1s_q8_row(c->w, off, c->cols, c->q8, c->qd, c->bs); break;
        case Q4_OP_IQ1M: v = q4_dot_iq1m_q8_row(c->w, off, c->cols, c->q8, c->qd, c->bs); break;
        case Q4_OP_IQ2XXS: v = q4_dot_iq2xxs_q8_row(c->w, off, c->cols, c->q8, c->qd, c->bs); break;
        case Q4_OP_IQ2XS: v = q4_dot_iq2xs_q8_row(c->w, off, c->cols, c->q8, c->qd, c->bs); break;
        default: break;
    }
    c->y[r] = v;
}

static void q4_expert_adjust(Q4Ctx *c, size_t wlen, int op) {
    q4_cache_init();
    if (g_q4_cache.enabled) {
        Q4CacheEntry *e = q4_cache_get(c->w, wlen, c->abs_off, c->rows, c->cols, (size_t)c->rb, op);
        if (e) {
            c->w = e->data;
            c->abs_off = 0;
        }
    }
}

static void q4_expert_exec(Q4Ctx *c, size_t wlen, int op) {
    q4_expert_adjust(c, wlen, op);
    q4_parallel_rows(q4_run_row, c, c->rows);
}

#define Q4_MAX_BATCH 16
typedef struct {
    Q4Ctx c[Q4_MAX_BATCH];
    int n;
    uint64_t rows_per;
} Q4BatchCtx;

static void q4_batch_row(void *vc, uint64_t r) {
    Q4BatchCtx *b = (Q4BatchCtx *)vc;
    uint64_t j = r / b->rows_per;
    uint64_t lr = r - j * b->rows_per;
    if (j < (uint64_t)b->n) q4_run_row(&b->c[j], lr);
}

static uint64_t q4_op_rb(int op, uint64_t cols) {
    uint64_t blocks = cols / 256u;
    switch (op) {
        case Q4_OP_IQ1S: return blocks * 50u;
        case Q4_OP_IQ1M: return blocks * 56u;
        case Q4_OP_IQ2XXS: return blocks * 66u;
        case Q4_OP_IQ2XS: return blocks * 74u;
        default: return 0u;
    }
}

static void q4_expert_gate_up_batch(int op, const uint8_t *w, size_t wlen,
                                    const uint64_t *gate_offs, size_t gate_len,
                                    const uint64_t *up_offs, size_t up_len,
                                    uint64_t rows, uint64_t cols,
                                    const int8_t *q8, const float *qd, const int16_t *bs,
                                    float *g, float *u) {
    Q4BatchCtx b;
    memset(&b, 0, sizeof b);
    if (gate_len < 8u || up_len < 8u) return;
    uint64_t rb = q4_op_rb(op, cols);
    b.n = 16;
    b.rows_per = rows;
    for (int k = 0; k < 8; ++k) {
        Q4Ctx *cg = &b.c[k];
        cg->op = op; cg->w = w; cg->abs_off = gate_offs[k]; cg->rows = rows; cg->cols = cols;
        cg->rb = rb; cg->q8 = q8; cg->qd = qd; cg->bs = bs; cg->y = g + (uint64_t)k * rows;
        q4_expert_adjust(cg, wlen, op);
        Q4Ctx *cu = &b.c[8 + k];
        cu->op = op; cu->w = w; cu->abs_off = up_offs[k]; cu->rows = rows; cu->cols = cols;
        cu->rb = rb; cu->q8 = q8; cu->qd = qd; cu->bs = bs; cu->y = u + (uint64_t)k * rows;
        q4_expert_adjust(cu, wlen, op);
    }
    q4_parallel_rows(q4_batch_row, &b, (uint64_t)b.n * rows);
}

static void q4_expert_down_batch(int op, const uint8_t *w, size_t wlen,
                                 const uint64_t *down_offs, size_t offs_len,
                                 const int8_t *q8_all, const float *qd_all, const int16_t *bs_all,
                                 uint64_t rows, uint64_t cols, float *down) {
    Q4BatchCtx b;
    memset(&b, 0, sizeof b);
    if (offs_len < 8u) return;
    uint64_t rb = q4_op_rb(op, cols);
    uint64_t blocks = cols / 256u;
    b.n = 8;
    b.rows_per = rows;
    for (int k = 0; k < 8; ++k) {
        Q4Ctx *c = &b.c[k];
        c->op = op; c->w = w; c->abs_off = down_offs[k]; c->rows = rows; c->cols = cols;
        c->rb = rb;
        c->q8 = q8_all + (uint64_t)k * cols;
        c->qd = qd_all + (uint64_t)k * blocks;
        c->bs = bs_all + (uint64_t)k * blocks * 16u;
        c->y = down + (uint64_t)k * rows;
        q4_expert_adjust(c, wlen, op);
    }
    q4_parallel_rows(q4_batch_row, &b, (uint64_t)b.n * rows);
}

Q4_TARGET static inline uint16_t q4_ld16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}
Q4_TARGET static inline uint32_t q4_ld32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}
Q4_TARGET static inline float q4_f32_bits(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}
Q4_TARGET static inline uint32_t q4_bits_f32(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}
Q4_TARGET static inline float q4_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 31u;
    uint32_t mant = h & 1023u;
    if (exp == 0u) {
        if (mant == 0u) return q4_f32_bits(sign);
        // subnormal half
        while ((mant & 1024u) == 0u) { mant <<= 1; exp--; }
        exp++;
        mant &= 1023u;
        return q4_f32_bits(sign | ((exp + 112u) << 23) | (mant << 13));
    }
    if (exp == 31u) {
        return q4_f32_bits(sign | 0x7f800000u | (mant << 13));
    }
    return q4_f32_bits(sign | ((exp + 112u) << 23) | (mant << 13));
}

Q4_TARGET static inline void q4_scale_min(const uint8_t *blk, uint32_t j, int32_t *sc, int32_t *mn) {
    if (j < 4u) {
        *sc = (int32_t)(blk[4u + j] & 63u);
        *mn = (int32_t)(blk[4u + 4u + j] & 63u);
    } else {
        int32_t s8 = (int32_t)blk[4u + j + 4u];
        int32_t s4 = (int32_t)blk[4u + j - 4u];
        int32_t sj = (int32_t)blk[4u + j];
        *sc = (s8 & 15) | ((s4 >> 6) << 4);
        *mn = (s8 >> 4) | ((sj >> 6) << 4);
    }
}

Q4_TARGET static inline float q4_fma_f32(float a, float b, float c) {
    return (float)((double)a * (double)b + (double)c);
}

// ---------------------------------------------------------------------------
// 8-byte int8 dot helpers (grid codebooks are packed u64 little-endian).
// ---------------------------------------------------------------------------
#if defined(Q4_USE_AVX2)
Q4_TARGET static inline int32_t q4_dot8_i8(const int8_t *g, const int8_t *a) {
    __m128i gv = _mm_loadl_epi64((const __m128i *)g);
    __m128i av = _mm_loadl_epi64((const __m128i *)a);
    __m128i g16 = _mm_cvtepi8_epi16(gv);
    __m128i a16 = _mm_cvtepi8_epi16(av);
    __m128i p = _mm_madd_epi16(g16, a16);
    p = _mm_add_epi32(p, _mm_srli_si128(p, 8));
    p = _mm_add_epi32(p, _mm_srli_si128(p, 4));
    return _mm_cvtsi128_si32(p);
}
Q4_TARGET static inline int32_t q4_dot8_i8_sign(const uint8_t *g, const int8_t *a, const int8_t *s) {
    __m128i gv = _mm_loadl_epi64((const __m128i *)g);
    __m128i av = _mm_loadl_epi64((const __m128i *)a);
    __m128i sv = _mm_loadl_epi64((const __m128i *)s);
    gv = _mm_sign_epi8(gv, sv);
    __m128i g16 = _mm_cvtepi8_epi16(gv);
    __m128i a16 = _mm_cvtepi8_epi16(av);
    __m128i p = _mm_madd_epi16(g16, a16);
    p = _mm_add_epi32(p, _mm_srli_si128(p, 8));
    p = _mm_add_epi32(p, _mm_srli_si128(p, 4));
    return _mm_cvtsi128_si32(p);
}
#elif defined(Q4_USE_NEON)
Q4_TARGET static inline int32_t q4_dot8_i8(const int8_t *g, const int8_t *a) {
    int8x8_t gv = vld1_s8(g);
    int8x8_t av = vld1_s8(a);
    int16x8_t p = vmull_s8(gv, av);
    return vaddlvq_s16(p);
}
Q4_TARGET static inline int32_t q4_dot8_i8_sign(const uint8_t *g, const int8_t *a, const int8_t *s) {
    int8x8_t gv = vreinterpret_s8_u8(vld1_u8(g));
    int8x8_t av = vld1_s8(a);
    int8x8_t sv = vld1_s8(s);
    gv = vmul_s8(gv, sv);
    int16x8_t p = vmull_s8(gv, av);
    return vaddlvq_s16(p);
}
#else
Q4_TARGET static inline int32_t q4_dot8_i8(const int8_t *g, const int8_t *a) {
    int32_t s = 0;
    for (int j = 0; j < 8; ++j) s += (int32_t)g[j] * (int32_t)a[j];
    return s;
}
Q4_TARGET static inline int32_t q4_dot8_i8_sign(const uint8_t *g, const int8_t *a, const int8_t *s) {
    int32_t sum = 0;
    for (int j = 0; j < 8; ++j) sum += (int32_t)(int8_t)g[j] * (int32_t)s[j] * (int32_t)a[j];
    return sum;
}
#endif

// ---------------------------------------------------------------------------
// f32 and BF16 matvec
// ---------------------------------------------------------------------------
Q4_TARGET static float q4_dot_f32_scalar(const uint8_t *w, uint64_t row_off, uint64_t cols, const float *x) {
    float sum = 0.0f;
    for (uint64_t i = 0; i < cols; ++i) {
        sum += q4_f32_bits(q4_ld32(w + row_off + 4u * i)) * x[i];
    }
    return sum;
}

Q4_TARGET static float q4_dot_f32_row(const uint8_t *w, uint64_t row_off, uint64_t cols, const float *x) {
#if defined(Q4_USE_AVX2)
    __m256 acc = _mm256_setzero_ps();
    uint64_t i = 0;
    for (; i + 8u <= cols; i += 8u) {
        __m256 wv = _mm256_loadu_ps((const float *)(w + row_off + 4u * i));
        __m256 xv = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(wv, xv, acc);
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, acc);
    float sum = ((tmp[0] + tmp[4]) + (tmp[1] + tmp[5])) + ((tmp[2] + tmp[6]) + (tmp[3] + tmp[7]));
    for (; i < cols; ++i) sum += q4_f32_bits(q4_ld32(w + row_off + 4u * i)) * x[i];
    return sum;
#elif defined(Q4_USE_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    uint64_t i = 0;
    for (; i + 8u <= cols; i += 8u) {
        acc0 = vfmaq_f32(acc0, vld1q_f32((const float *)(w + row_off + 4u * i)), vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32((const float *)(w + row_off + 4u * i + 16u)), vld1q_f32(x + i + 4u));
    }
    float tmp[4];
    vst1q_f32(tmp, vaddq_f32(acc0, acc1));
    float sum = (tmp[0] + tmp[2]) + (tmp[1] + tmp[3]);
    for (; i < cols; ++i) sum += q4_f32_bits(q4_ld32(w + row_off + 4u * i)) * x[i];
    return sum;
#else
    return q4_dot_f32_scalar(w, row_off, cols, x);
#endif
}

Q4_TARGET void q4_matvec_f32(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                   const float *x, size_t xlen, float *y, size_t ylen) {
    (void)wlen; (void)xlen; (void)ylen;
    Q4Ctx c; memset(&c, 0, sizeof c);
    c.op = Q4_OP_F32; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = cols * 4u; c.x32 = x; c.y = y;
    q4_parallel_rows(q4_run_row, &c, rows);
}

Q4_TARGET static float q4_dot_bf16_scalar(const uint8_t *w, uint64_t row_off, uint64_t cols, const uint16_t *x) {
    double sum = 0.0;
    for (uint64_t i = 0; i < cols; ++i) {
        float wf = q4_f32_bits((uint32_t)q4_ld16(w + row_off + 2u * i) << 16);
        float xf = q4_f32_bits((uint32_t)x[i] << 16);
        sum += (double)(wf * xf);
    }
    return (float)sum;
}

Q4_TARGET static float q4_dot_bf16_row(const uint8_t *w, uint64_t row_off, uint64_t cols, const uint16_t *x) {
#if defined(Q4_USE_AVX2)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint64_t i = 0;
    for (; i + 16u <= cols; i += 16u) {
        __m128i wb = _mm_loadu_si128((const __m128i *)(w + row_off + 2u * i));
        __m128i xb = _mm_loadu_si128((const __m128i *)(x + i));
        __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(wb), 16));
        __m256 x0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(xb), 16));
        __m128i wb1 = _mm_loadu_si128((const __m128i *)(w + row_off + 2u * i + 16u));
        __m128i xb1 = _mm_loadu_si128((const __m128i *)(x + i + 8u));
        __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(wb1), 16));
        __m256 x1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(xb1), 16));
        acc0 = _mm256_fmadd_ps(w0, x0, acc0);
        acc1 = _mm256_fmadd_ps(w1, x1, acc1);
    }
    float tmp[16];
    _mm256_storeu_ps(tmp, acc0);
    _mm256_storeu_ps(tmp + 8, acc1);
    float sum = 0.0f;
    for (int k = 0; k < 8; ++k) sum += tmp[k] + tmp[8 + k];
    for (; i < cols; ++i) {
        float wf = q4_f32_bits((uint32_t)q4_ld16(w + row_off + 2u * i) << 16);
        float xf = q4_f32_bits((uint32_t)x[i] << 16);
        sum += wf * xf;
    }
    return sum;
#elif defined(Q4_USE_NEON)
    float64x2_t acc0 = vdupq_n_f64(0.0), acc1 = vdupq_n_f64(0.0);
    uint64_t i = 0;
    for (; i + 8u <= cols; i += 8u) {
        uint16x8_t wb = vld1q_u16((const uint16_t *)(w + row_off + 2u * i));
        uint16x8_t xb = vld1q_u16(x + i);
        uint32x4_t wlo = vshlq_n_u32(vmovl_u16(vget_low_u16(wb)), 16);
        uint32x4_t xlo = vshlq_n_u32(vmovl_u16(vget_low_u16(xb)), 16);
        uint32x4_t whi = vshlq_n_u32(vmovl_u16(vget_high_u16(wb)), 16);
        uint32x4_t xhi = vshlq_n_u32(vmovl_u16(vget_high_u16(xb)), 16);
        float32x4_t p0 = vmulq_f32(vreinterpretq_f32_u32(wlo), vreinterpretq_f32_u32(xlo));
        float32x4_t p1 = vmulq_f32(vreinterpretq_f32_u32(whi), vreinterpretq_f32_u32(xhi));
        acc0 = vaddq_f64(acc0, vcvt_f64_f32(vget_low_f32(p0)));
        acc1 = vaddq_f64(acc1, vcvt_f64_f32(vget_high_f32(p0)));
        acc0 = vaddq_f64(acc0, vcvt_f64_f32(vget_low_f32(p1)));
        acc1 = vaddq_f64(acc1, vcvt_f64_f32(vget_high_f32(p1)));
    }
    double tmpd[2];
    vst1q_f64(tmpd, vaddq_f64(acc0, acc1));
    double sumd = tmpd[0] + tmpd[1];
    for (; i < cols; ++i) {
        float wf = q4_f32_bits((uint32_t)q4_ld16(w + row_off + 2u * i) << 16);
        float xf = q4_f32_bits((uint32_t)x[i] << 16);
        sumd += (double)(wf * xf);
    }
    return (float)sumd;
#else
    return q4_dot_bf16_scalar(w, row_off, cols, x);
#endif
}

Q4_TARGET void q4_matvec_bf16(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                    const uint16_t *x, size_t xlen, float *y, size_t ylen) {
    (void)wlen; (void)xlen; (void)ylen;
    Q4Ctx c; memset(&c, 0, sizeof c);
    c.op = Q4_OP_BF16; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = cols * 2u; c.x16 = x; c.y = y;
    q4_parallel_rows(q4_run_row, &c, rows);
}

Q4_TARGET static inline int32_t q4_dot32_i8(const uint8_t *wq, const int8_t *aq) {
#if defined(Q4_USE_AVX2)
    __m128i wl = _mm_loadu_si128((const __m128i *)wq);
    __m128i wh = _mm_loadu_si128((const __m128i *)(wq + 16u));
    __m128i al = _mm_loadu_si128((const __m128i *)aq);
    __m128i ah = _mm_loadu_si128((const __m128i *)(aq + 16u));
    __m256i w16 = _mm256_cvtepi8_epi16(wl);
    __m256i a16 = _mm256_cvtepi8_epi16(al);
    __m256i p0 = _mm256_madd_epi16(w16, a16);
    __m256i w16h = _mm256_cvtepi8_epi16(wh);
    __m256i a16h = _mm256_cvtepi8_epi16(ah);
    __m256i p1 = _mm256_madd_epi16(w16h, a16h);
    __m256i p = _mm256_add_epi32(p0, p1);
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
#elif defined(Q4_USE_NEON)
    int8x16_t wl = vld1q_s8((const int8_t *)wq);
    int8x16_t wh = vld1q_s8((const int8_t *)(wq + 16u));
    int8x16_t al = vld1q_s8(aq);
    int8x16_t ah = vld1q_s8(aq + 16u);
    // Widen each int16 product pair into int32 before adding, so extreme
    // int8 pairs (-128 * -128) cannot overflow int16.
    int16x8_t m0 = vmull_s8(vget_low_s8(wl), vget_low_s8(al));
    int16x8_t m1 = vmull_s8(vget_high_s8(wl), vget_high_s8(al));
    int16x8_t m2 = vmull_s8(vget_low_s8(wh), vget_low_s8(ah));
    int16x8_t m3 = vmull_s8(vget_high_s8(wh), vget_high_s8(ah));
    int32x4_t s = vpadalq_s16(vdupq_n_s32(0), m0);
    s = vpadalq_s16(s, m1);
    s = vpadalq_s16(s, m2);
    s = vpadalq_s16(s, m3);
    return vaddvq_s32(s);
#else
    int32_t s = 0;
    for (int j = 0; j < 32; ++j) s += (int32_t)(int8_t)wq[j] * (int32_t)aq[j];
    return s;
#endif
}

Q4_TARGET static float q4_dot_q8_0_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols, const int8_t *q8, const float *qd) {
    uint64_t blocks = cols / 32u;
    double sumf = 0.0;
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *off = w + row_off + bi * 34u;
        float d = q4_f16_to_f32(q4_ld16(off));
        int32_t sumi = q4_dot32_i8(off + 2u, q8 + bi * 32u);
        sumf += (double)sumi * (double)(d * qd[bi]);
    }
    return (float)sumf;
}

Q4_TARGET void q4_matvec_q8_0_q8(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                       const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                       float *y, size_t ylen) {
    (void)wlen; (void)q8len; (void)qdlen; (void)ylen;
    Q4Ctx c; memset(&c, 0, sizeof c);
    c.op = Q4_OP_Q80; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = (cols / 32u) * 34u; c.q8 = q8; c.qd = qd; c.y = y;
    q4_parallel_rows(q4_run_row, &c, rows);
}

// ---------------------------------------------------------------------------
// Q4_K x q8_K
// ---------------------------------------------------------------------------
Q4_TARGET static float q4_dot_q4k_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols, const int8_t *q8,
                               const float *qd, const int16_t *bsum16) {
    uint64_t blocks = cols / 256u;
    float acc[8] = {0};
    float am[4] = {0};
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *off = w + row_off + bi * 144u;
        const int8_t *aq = q8 + bi * 256u;
        const int16_t *bs = bsum16 + bi * 16u;
        float d = qd[bi] * q4_f16_to_f32(q4_ld16(off));
        float dmin = -qd[bi] * q4_f16_to_f32(q4_ld16(off + 2u));
        for (uint32_t k = 0; k < 4u; ++k) {
            int32_t sc0, mn0, sc1, mn1;
            q4_scale_min(off, 2u * k, &sc0, &mn0);
            q4_scale_min(off, 2u * k + 1u, &sc1, &mn1);
            (void)sc0; (void)sc1;
            int32_t b0 = (int32_t)bs[4u * k] + (int32_t)bs[4u * k + 1u];
            int32_t b1 = (int32_t)bs[4u * k + 2u] + (int32_t)bs[4u * k + 3u];
            int32_t prod = mn0 * b0 + mn1 * b1;
            am[k] = q4_fma_f32(dmin, (float)prod, am[k]);
        }
#if defined(Q4_USE_NEON)
        int32x4_t lanes0 = vdupq_n_s32(0), lanes1 = vdupq_n_s32(0);
#else
        int32_t lanes[8] = {0};
#endif
        for (uint32_t j = 0; j < 4u; ++j) {
            int32_t sc0, mn0, sc1, mn1;
            q4_scale_min(off, 2u * j, &sc0, &mn0);
            q4_scale_min(off, 2u * j + 1u, &sc1, &mn1);
            (void)mn0; (void)mn1;
            const uint8_t *qs = off + 16u + 32u * j;
            const int8_t *a0 = aq + 64u * j;
            const int8_t *a1 = a0 + 32u;
#if defined(Q4_USE_AVX2)
            __m256i qb = _mm256_loadu_si256((const __m256i *)qs);
            __m256i lo = _mm256_and_si256(qb, _mm256_set1_epi8(15));
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qb, 4), _mm256_set1_epi8(15));
            __m256i va0 = _mm256_loadu_si256((const __m256i *)a0);
            __m256i va1 = _mm256_loadu_si256((const __m256i *)a1);
            __m256i p0 = _mm256_maddubs_epi16(lo, va0);
            __m256i p1 = _mm256_maddubs_epi16(hi, va1);
            __m256i ones = _mm256_set1_epi16(1);
            int32_t slo[8], shi[8];
            _mm256_storeu_si256((__m256i *)slo, _mm256_madd_epi16(p0, ones));
            _mm256_storeu_si256((__m256i *)shi, _mm256_madd_epi16(p1, ones));
            for (uint32_t k = 0; k < 8u; ++k) lanes[k] += sc0 * slo[k] + sc1 * shi[k];
#elif defined(Q4_USE_NEON)
            uint8x8x4_t q = vld4_u8(qs);
            int8x8x4_t va0 = vld4_s8(a0);
            int8x8x4_t va1 = vld4_s8(a1);
            const uint8x8_t m0f = vdup_n_u8(0x0f);
            int16x8_t slo = vdupq_n_s16(0), shi = vdupq_n_s16(0);
            for (int m = 0; m < 4; ++m) {
                int8x8_t lo = vreinterpret_s8_u8(vand_u8(q.val[m], m0f));
                int8x8_t hi = vreinterpret_s8_u8(vshr_n_u8(q.val[m], 4));
                slo = vaddq_s16(slo, vmull_s8(lo, va0.val[m]));
                shi = vaddq_s16(shi, vmull_s8(hi, va1.val[m]));
            }
            lanes0 = vmlaq_n_s32(lanes0, vmovl_s16(vget_low_s16(slo)), sc0);
            lanes0 = vmlaq_n_s32(lanes0, vmovl_s16(vget_low_s16(shi)), sc1);
            lanes1 = vmlaq_n_s32(lanes1, vmovl_s16(vget_high_s16(slo)), sc0);
            lanes1 = vmlaq_n_s32(lanes1, vmovl_s16(vget_high_s16(shi)), sc1);
#else
            for (uint32_t k = 0; k < 8u; ++k) {
                int32_t slo = 0, shi = 0;
                for (uint32_t m = 0; m < 4u; ++m) {
                    int32_t qb = qs[4u * k + m];
                    slo += (qb & 15) * (int32_t)a0[4u * k + m];
                    shi += (qb >> 4) * (int32_t)a1[4u * k + m];
                }
                lanes[k] += sc0 * slo + sc1 * shi;
            }
#endif
        }
#if defined(Q4_USE_NEON)
        int32_t lanes[8];
        vst1q_s32(lanes, lanes0);
        vst1q_s32(lanes + 4, lanes1);
#endif
        for (uint32_t k = 0; k < 8u; ++k) {
            acc[k] = q4_fma_f32(d, (float)lanes[k], acc[k]);
        }
    }
    float hs = ((acc[4] + acc[0]) + (acc[6] + acc[2])) + ((acc[5] + acc[1]) + (acc[7] + acc[3]));
    float ms = (am[0] + am[2]) + (am[1] + am[3]);
    return hs + ms;
}

Q4_TARGET void q4_matvec_q4k_q8(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                      const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                      const int16_t *bs, size_t bslen, float *y, size_t ylen) {
    (void)wlen; (void)q8len; (void)qdlen; (void)bslen; (void)ylen;
    Q4Ctx c; memset(&c, 0, sizeof c);
    c.op = Q4_OP_Q4K; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = (cols / 256u) * 144u; c.q8 = q8; c.qd = qd; c.bs = bs; c.y = y;
    q4_parallel_rows(q4_run_row, &c, rows);
}

// ---------------------------------------------------------------------------
// Q5_K x q8_K
// ---------------------------------------------------------------------------
Q4_TARGET static float q4_dot_q5k_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols, const int8_t *q8,
                               const float *qd, const int16_t *bsum16) {
    uint64_t blocks = cols / 256u;
    double sumf = 0.0;
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *off = w + row_off + bi * 176u;
        const int8_t *aq = q8 + bi * 256u;
        const int16_t *bs = bsum16 + bi * 16u;
        float d = q4_f16_to_f32(q4_ld16(off));
        float dmin = q4_f16_to_f32(q4_ld16(off + 2u));
        int32_t sumi = 0;
        int32_t sumi_m = 0;
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint8_t *qs = off + 48u + 32u * j;
            const uint8_t *qh = off + 16u;
            const int8_t *a0 = aq + 64u * j;
            const int8_t *a1 = a0 + 32u;
            int32_t sc0, mn0, sc1, mn1;
            q4_scale_min(off, 2u * j, &sc0, &mn0);
            q4_scale_min(off, 2u * j + 1u, &sc1, &mn1);
#if defined(Q4_USE_AVX2)
            uint8_t hb0 = (uint8_t)(1u << (2u * j));
            uint8_t hb1 = (uint8_t)(1u << (2u * j + 1u));
            __m256i qb = _mm256_loadu_si256((const __m256i *)qs);
            __m256i hv = _mm256_loadu_si256((const __m256i *)qh);
            __m256i mask0 = _mm256_cmpeq_epi8(_mm256_and_si256(hv, _mm256_set1_epi8((char)hb0)), _mm256_set1_epi8((char)hb0));
            __m256i mask1 = _mm256_cmpeq_epi8(_mm256_and_si256(hv, _mm256_set1_epi8((char)hb1)), _mm256_set1_epi8((char)hb1));
            __m256i lo = _mm256_add_epi8(_mm256_and_si256(qb, _mm256_set1_epi8(15)),
                                         _mm256_and_si256(mask0, _mm256_set1_epi8(16)));
            __m256i hi = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(qb, 4), _mm256_set1_epi8(15)),
                                         _mm256_and_si256(mask1, _mm256_set1_epi8(16)));
            __m256i va0 = _mm256_loadu_si256((const __m256i *)a0);
            __m256i va1 = _mm256_loadu_si256((const __m256i *)a1);
            __m256i p0 = _mm256_maddubs_epi16(lo, va0);
            __m256i p1 = _mm256_maddubs_epi16(hi, va1);
            __m256i ones = _mm256_set1_epi16(1);
            int32_t slo[8], shi[8];
            _mm256_storeu_si256((__m256i *)slo, _mm256_madd_epi16(p0, ones));
            _mm256_storeu_si256((__m256i *)shi, _mm256_madd_epi16(p1, ones));
            int32_t tlo = 0, thi = 0;
            for (uint32_t k = 0; k < 8u; ++k) { tlo += slo[k]; thi += shi[k]; }
            sumi += sc0 * tlo + sc1 * thi;
#elif defined(Q4_USE_NEON)
            uint8_t hb0 = (uint8_t)(1u << (2u * j));
            uint8_t hb1 = (uint8_t)(1u << (2u * j + 1u));
            uint8x8x4_t q = vld4_u8(qs);
            uint8x8x4_t hv = vld4_u8(qh);
            int8x8x4_t va0 = vld4_s8(a0);
            int8x8x4_t va1 = vld4_s8(a1);
            const uint8x8_t m0f = vdup_n_u8(0x0f);
            const uint8x8_t b16 = vdup_n_u8(16);
            uint8x8_t hb0v = vdup_n_u8(hb0);
            uint8x8_t hb1v = vdup_n_u8(hb1);
            int16x8_t slo = vdupq_n_s16(0), shi = vdupq_n_s16(0);
            for (int m = 0; m < 4; ++m) {
                uint8x8_t lo = vand_u8(q.val[m], m0f);
                uint8x8_t hi = vshr_n_u8(q.val[m], 4);
                uint8x8_t has0 = vceq_u8(vand_u8(hv.val[m], hb0v), hb0v);
                uint8x8_t has1 = vceq_u8(vand_u8(hv.val[m], hb1v), hb1v);
                lo = vadd_u8(lo, vand_u8(has0, b16));
                hi = vadd_u8(hi, vand_u8(has1, b16));
                slo = vaddq_s16(slo, vmull_s8(vreinterpret_s8_u8(lo), va0.val[m]));
                shi = vaddq_s16(shi, vmull_s8(vreinterpret_s8_u8(hi), va1.val[m]));
            }
            int32x4_t acc = vdupq_n_s32(0);
            acc = vmlaq_n_s32(acc, vmovl_s16(vget_low_s16(slo)), sc0);
            acc = vmlaq_n_s32(acc, vmovl_s16(vget_high_s16(slo)), sc0);
            acc = vmlaq_n_s32(acc, vmovl_s16(vget_low_s16(shi)), sc1);
            acc = vmlaq_n_s32(acc, vmovl_s16(vget_high_s16(shi)), sc1);
            sumi += vaddvq_s32(acc);
#else
            int32_t slo = 0, shi = 0;
            uint8_t hb0 = (uint8_t)(1u << (2u * j));
            uint8_t hb1 = (uint8_t)(1u << (2u * j + 1u));
            for (uint32_t l = 0; l < 32u; ++l) {
                int32_t qb = qs[l];
                int32_t hb = qh[l];
                int32_t lo = (qb & 15) + ((hb & hb0) ? 16 : 0);
                int32_t hi = (qb >> 4) + ((hb & hb1) ? 16 : 0);
                slo += lo * (int32_t)a0[l];
                shi += hi * (int32_t)a1[l];
            }
            sumi += sc0 * slo + sc1 * shi;
#endif
            int32_t b0 = (int32_t)bs[4u * j] + (int32_t)bs[4u * j + 1u];
            int32_t b1 = (int32_t)bs[4u * j + 2u] + (int32_t)bs[4u * j + 3u];
            sumi_m += mn0 * b0 + mn1 * b1;
            // mark qh used in AVX2 path as well
            (void)qh;
        }
        float bracket = d * (float)sumi - dmin * (float)sumi_m;
        sumf += (double)qd[bi] * (double)bracket;
    }
    return (float)sumf;
}

Q4_TARGET void q4_matvec_q5k_q8(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                      const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                      const int16_t *bs, size_t bslen, float *y, size_t ylen) {
    (void)wlen; (void)q8len; (void)qdlen; (void)bslen; (void)ylen;
    Q4Ctx c; memset(&c, 0, sizeof c);
    c.op = Q4_OP_Q5K; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = (cols / 256u) * 176u; c.q8 = q8; c.qd = qd; c.bs = bs; c.y = y;
    q4_parallel_rows(q4_run_row, &c, rows);
}

// ---------------------------------------------------------------------------
// IQ1_S x q8_K
// ---------------------------------------------------------------------------
Q4_TARGET static float q4_dot_iq1s_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols, const int8_t *q8,
                                const float *qd, const int16_t *bsum16) {
    uint64_t blocks = cols / 256u;
    double sumf = 0.0;
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = w + row_off + bi * 50u;
        const uint8_t *blk8 = blk;
        const int8_t *aq = q8 + bi * 256u;
        const int16_t *bs = bsum16 + bi * 16u;
        float d = q4_f16_to_f32(q4_ld16(blk));
        int32_t sumi = 0, sumi1 = 0;
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            uint32_t qh = (uint32_t)q4_ld16(blk + 34u + 2u * ib);
            int32_t ls = (int32_t)(2u * ((qh >> 12) & 7u) + 1u);
            int32_t delta = (qh & 0x8000u) ? -1 : 1;
            uint32_t q4 = q4_ld32(blk + 2u + 4u * ib);
            int32_t lsum = 0;
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t idx = (uint64_t)(((q4 >> (8u * l)) & 0xFFu) | (((qh >> (3u * l)) & 7u) << 8));
                const int8_t *g = (const int8_t *)&Q4_IQ1S_GRID[idx];
                lsum += q4_dot8_i8(g, aq + ib * 32u + l * 8u);
            }
            sumi += ls * lsum;
            int32_t bsv = (int32_t)bs[2u * ib] + (int32_t)bs[2u * ib + 1u];
            sumi1 += ls * delta * bsv;
        }
        float bracket = (float)sumi + 0.125f * (float)sumi1;
        sumf += (double)d * (double)qd[bi] * (double)bracket;
        (void)blk8;
    }
    return (float)sumf;
}

Q4_TARGET void q4_matvec_iq1s_q8(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                      const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                      const int16_t *bs, size_t bslen, float *y, size_t ylen) {
    (void)wlen; (void)q8len; (void)qdlen; (void)bslen; (void)ylen;
    Q4Ctx c; memset(&c, 0, sizeof c);
    c.op = Q4_OP_IQ1S; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = (cols / 256u) * 50u; c.q8 = q8; c.qd = qd; c.bs = bs; c.y = y;
    q4_parallel_rows(q4_run_row, &c, rows);
}

// ---------------------------------------------------------------------------
// IQ1_M x q8_K
// ---------------------------------------------------------------------------
Q4_TARGET static float q4_dot_iq1m_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols, const int8_t *q8,
                                const float *qd, const int16_t *bsum16) {
    uint64_t blocks = cols / 256u;
    double sumf = 0.0;
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = w + row_off + bi * 56u;
        const int8_t *aq = q8 + bi * 256u;
        const int16_t *bs16 = bsum16 + bi * 16u;
        uint32_t s0 = (uint32_t)blk[48] | ((uint32_t)blk[49] << 8);
        uint32_t s1 = (uint32_t)blk[50] | ((uint32_t)blk[51] << 8);
        uint32_t s2 = (uint32_t)blk[52] | ((uint32_t)blk[53] << 8);
        uint32_t s3 = (uint32_t)blk[54] | ((uint32_t)blk[55] << 8);
        uint32_t scale_bits = (s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u);
        double d = (double)q4_f16_to_f32((uint16_t)scale_bits);
        uint32_t sc[4] = {s0, s1, s2, s3};
        double bsum = 0.0;
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            uint32_t s16 = sc[ib / 2u];
            uint32_t sh = 6u * (ib % 2u);
            float dl1f = (float)d * (float)(int32_t)(2u * ((s16 >> sh) & 7u) + 1u);
            float dl2f = (float)d * (float)(int32_t)(2u * ((s16 >> (sh + 3u)) & 7u) + 1u);
            double dl1 = (double)dl1f;
            double dl2 = (double)dl2f;
            uint64_t qob = 4u * ib;
            uint64_t qhb = 2u * ib;
            uint32_t qh0 = blk[32u + qhb];
            uint32_t qh1 = blk[32u + qhb + 1u];
            uint64_t idx0 = (uint64_t)(blk[qob] | ((qh0 << 8) & 0x700u));
            uint64_t idx1 = (uint64_t)(blk[qob + 1u] | ((qh0 << 4) & 0x700u));
            uint64_t idx2 = (uint64_t)(blk[qob + 2u] | ((qh1 << 8) & 0x700u));
            uint64_t idx3 = (uint64_t)(blk[qob + 3u] | ((qh1 << 4) & 0x700u));
            double dl[4] = {dl1, dl1, dl2, dl2};
            int32_t delta[4] = {
                (qh0 & 8u) ? -1 : 1,
                (qh0 & 0x80u) ? -1 : 1,
                (qh1 & 8u) ? -1 : 1,
                (qh1 & 0x80u) ? -1 : 1
            };
            uint64_t idxs[4] = {idx0, idx1, idx2, idx3};
            for (uint32_t l = 0; l < 4u; ++l) {
                const int8_t *g = (const int8_t *)&Q4_IQ1S_GRID[idxs[l]];
                int32_t lsum = q4_dot8_i8(g, aq + ib * 32u + l * 8u);
                int32_t bsv = (int32_t)bs16[2u * ib] + (int32_t)bs16[2u * ib + 1u];
                bsum += dl[l] * ((double)lsum + (double)delta[l] * 0.125 * (double)bsv);
            }
        }
        sumf += bsum * (double)qd[bi];
    }
    return (float)sumf;
}

Q4_TARGET void q4_matvec_iq1m_q8(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                      const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                      const int16_t *bs, size_t bslen, float *y, size_t ylen) {
    (void)wlen; (void)q8len; (void)qdlen; (void)bslen; (void)ylen;
    Q4Ctx c; memset(&c, 0, sizeof c);
    c.op = Q4_OP_IQ1M; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = (cols / 256u) * 56u; c.q8 = q8; c.qd = qd; c.bs = bs; c.y = y;
    q4_parallel_rows(q4_run_row, &c, rows);
}

// ---------------------------------------------------------------------------
// IQ2_XXS x q8_K
// ---------------------------------------------------------------------------
Q4_TARGET static float q4_dot_iq2xxs_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols, const int8_t *q8,
                                  const float *qd, const int16_t *bsum16) {
    (void)bsum16;
    uint64_t blocks = cols / 256u;
    double sumf = 0.0;
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = w + row_off + bi * 66u;
        const int8_t *aq = q8 + bi * 256u;
        float d = q4_f16_to_f32(q4_ld16(blk));
        int32_t bsum = 0;
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            uint64_t qo = 2u + 8u * ib;
            uint32_t a0 = q4_ld32(blk + qo);
            uint32_t a1 = q4_ld32(blk + qo + 4u);
            int32_t ls = (int32_t)(2u * (a1 >> 28) + 1u);
            int32_t sumi = 0;
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t idx = (uint64_t)((a0 >> (8u * l)) & 0xFFu);
                uint32_t sidx = (a1 >> (7u * l)) & 127u;
                const uint8_t *g = (const uint8_t *)&Q4_IQ2XXS_GRID[idx];
                int32_t term = q4_dot8_i8_sign(g, aq + ib * 32u + l * 8u, Q4_SIGN8[sidx]);
                sumi += term;
            }
            bsum += sumi * ls;
        }
        sumf += (double)d * (double)qd[bi] * (double)(float)bsum;
    }
    return 0.125f * (float)sumf;
}

Q4_TARGET void q4_matvec_iq2xxs_q8(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                      const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                      const int16_t *bs, size_t bslen, float *y, size_t ylen) {
    (void)wlen; (void)q8len; (void)qdlen; (void)bslen; (void)ylen;
    Q4Ctx c; memset(&c, 0, sizeof c);
    c.op = Q4_OP_IQ2XXS; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = (cols / 256u) * 66u; c.q8 = q8; c.qd = qd; c.bs = bs; c.y = y;
    q4_parallel_rows(q4_run_row, &c, rows);
}

// ---------------------------------------------------------------------------
// IQ2_XS x q8_K
// ---------------------------------------------------------------------------
Q4_TARGET static float q4_dot_iq2xs_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols, const int8_t *q8,
                                 const float *qd, const int16_t *bsum16) {
    (void)bsum16;
    uint64_t blocks = cols / 256u;
    double sumf = 0.0;
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = w + row_off + bi * 74u;
        const int8_t *aq = q8 + bi * 256u;
        float d = q4_f16_to_f32(q4_ld16(blk));
        double bsum = 0.0;
        for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
            uint32_t sc = blk[66u + ib32];
            float db0f = d * (0.5f + (float)(sc & 0x0fu)) * 0.25f;
            float db1f = d * (0.5f + (float)(sc >> 4)) * 0.25f;
            double db0 = (double)db0f;
            double db1 = (double)db1f;
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t qo = 2u + 2u * (4u * ib32 + l);
                uint32_t qv = (uint32_t)blk[qo] | ((uint32_t)blk[qo + 1u] << 8);
                uint64_t idx = (uint64_t)(qv & 511u);
                uint32_t sidx = qv >> 9;
                const uint8_t *g = (const uint8_t *)&Q4_IQ2XS_GRID[idx];
                int32_t lsum = q4_dot8_i8_sign(g, aq + ib32 * 32u + l * 8u, Q4_SIGN8[sidx]);
                bsum += (l < 2u ? db0 : db1) * (double)lsum;
            }
        }
        sumf += bsum * (double)qd[bi];
    }
    return (float)sumf;
}

Q4_TARGET void q4_matvec_iq2xs_q8(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                      const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                      const int16_t *bs, size_t bslen, float *y, size_t ylen) {
    (void)wlen; (void)q8len; (void)qdlen; (void)bslen; (void)ylen;
    Q4Ctx c; memset(&c, 0, sizeof c);
    c.op = Q4_OP_IQ2XS; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = (cols / 256u) * 74u; c.q8 = q8; c.qd = qd; c.bs = bs; c.y = y;
    q4_parallel_rows(q4_run_row, &c, rows);
}

Q4_TARGET static void q4_expert_iq1s_q8_impl(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                                             const int8_t *q8, const float *qd, const int16_t *bs, float *y) {
    Q4Ctx c; memset(&c, 0, sizeof c);
    c.op = Q4_OP_IQ1S; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = (cols / 256u) * 50u; c.q8 = q8; c.qd = qd; c.bs = bs; c.y = y;
    q4_expert_exec(&c, wlen, Q4_OP_IQ1S);
}

Q4_TARGET void q4_expert_iq1s_q8(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                                 const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                                 const int16_t *bs, size_t bslen, float *y, size_t ylen) {
    (void)q8len; (void)qdlen; (void)bslen; (void)ylen;
    q4_expert_iq1s_q8_impl(w, wlen, abs_off, rows, cols, q8, qd, bs, y);
}

Q4_TARGET static void q4_expert_iq1m_q8_impl(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                                             const int8_t *q8, const float *qd, const int16_t *bs, float *y) {
    Q4Ctx c; memset(&c, 0, sizeof c);
    c.op = Q4_OP_IQ1M; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = (cols / 256u) * 56u; c.q8 = q8; c.qd = qd; c.bs = bs; c.y = y;
    q4_expert_exec(&c, wlen, Q4_OP_IQ1M);
}

Q4_TARGET void q4_expert_iq1m_q8(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                                 const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                                 const int16_t *bs, size_t bslen, float *y, size_t ylen) {
    (void)q8len; (void)qdlen; (void)bslen; (void)ylen;
    q4_expert_iq1m_q8_impl(w, wlen, abs_off, rows, cols, q8, qd, bs, y);
}

Q4_TARGET static void q4_expert_iq2xxs_q8_impl(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                                              const int8_t *q8, const float *qd, const int16_t *bs, float *y) {
    Q4Ctx c; memset(&c, 0, sizeof c);
    c.op = Q4_OP_IQ2XXS; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = (cols / 256u) * 66u; c.q8 = q8; c.qd = qd; c.bs = bs; c.y = y;
    q4_expert_exec(&c, wlen, Q4_OP_IQ2XXS);
}

Q4_TARGET void q4_expert_iq2xxs_q8(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                                   const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                                   const int16_t *bs, size_t bslen, float *y, size_t ylen) {
    (void)q8len; (void)qdlen; (void)bslen; (void)ylen;
    q4_expert_iq2xxs_q8_impl(w, wlen, abs_off, rows, cols, q8, qd, bs, y);
}

Q4_TARGET static void q4_expert_iq2xs_q8_impl(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                                             const int8_t *q8, const float *qd, const int16_t *bs, float *y) {
    Q4Ctx c; memset(&c, 0, sizeof c);
    c.op = Q4_OP_IQ2XS; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = (cols / 256u) * 74u; c.q8 = q8; c.qd = qd; c.bs = bs; c.y = y;
    q4_expert_exec(&c, wlen, Q4_OP_IQ2XS);
}

Q4_TARGET void q4_expert_iq2xs_q8(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                                  const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                                  const int16_t *bs, size_t bslen, float *y, size_t ylen) {
    (void)q8len; (void)qdlen; (void)bslen; (void)ylen;
    q4_expert_iq2xs_q8_impl(w, wlen, abs_off, rows, cols, q8, qd, bs, y);
}

Q4_TARGET void q4_expert_gate_up_iq1s_q8(const uint8_t *w, size_t wlen,
                                         const uint64_t *gate_offs, size_t gate_len,
                                         const uint64_t *up_offs, size_t up_len,
                                         uint64_t rows, uint64_t cols,
                                         const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                                         const int16_t *bs, size_t bslen, float *g, size_t glen, float *u, size_t ulen) {
    (void)q8len; (void)qdlen; (void)bslen; (void)glen; (void)ulen;
    q4_expert_gate_up_batch(Q4_OP_IQ1S, w, wlen, gate_offs, gate_len, up_offs, up_len, rows, cols, q8, qd, bs, g, u);
}

Q4_TARGET void q4_expert_gate_up_iq1m_q8(const uint8_t *w, size_t wlen,
                                         const uint64_t *gate_offs, size_t gate_len,
                                         const uint64_t *up_offs, size_t up_len,
                                         uint64_t rows, uint64_t cols,
                                         const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                                         const int16_t *bs, size_t bslen, float *g, size_t glen, float *u, size_t ulen) {
    (void)q8len; (void)qdlen; (void)bslen; (void)glen; (void)ulen;
    q4_expert_gate_up_batch(Q4_OP_IQ1M, w, wlen, gate_offs, gate_len, up_offs, up_len, rows, cols, q8, qd, bs, g, u);
}

Q4_TARGET void q4_expert_gate_up_iq2xxs_q8(const uint8_t *w, size_t wlen,
                                           const uint64_t *gate_offs, size_t gate_len,
                                           const uint64_t *up_offs, size_t up_len,
                                           uint64_t rows, uint64_t cols,
                                           const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                                           const int16_t *bs, size_t bslen, float *g, size_t glen, float *u, size_t ulen) {
    (void)q8len; (void)qdlen; (void)bslen; (void)glen; (void)ulen;
    q4_expert_gate_up_batch(Q4_OP_IQ2XXS, w, wlen, gate_offs, gate_len, up_offs, up_len, rows, cols, q8, qd, bs, g, u);
}

Q4_TARGET void q4_expert_down_iq2xxs_q8(const uint8_t *w, size_t wlen,
                                        const uint64_t *offs, size_t offs_len,
                                        const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                                        const int16_t *bs, size_t bslen, uint64_t rows, uint64_t cols,
                                        float *down, size_t downlen) {
    (void)q8len; (void)qdlen; (void)bslen; (void)downlen;
    q4_expert_down_batch(Q4_OP_IQ2XXS, w, wlen, offs, offs_len, q8, qd, bs, rows, cols, down);
}

Q4_TARGET void q4_expert_down_iq2xs_q8(const uint8_t *w, size_t wlen,
                                       const uint64_t *offs, size_t offs_len,
                                       const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                                       const int16_t *bs, size_t bslen, uint64_t rows, uint64_t cols,
                                       float *down, size_t downlen) {
    (void)q8len; (void)qdlen; (void)bslen; (void)downlen;
    q4_expert_down_batch(Q4_OP_IQ2XS, w, wlen, offs, offs_len, q8, qd, bs, rows, cols, down);
}

void q4_expert_cache_report(void) {
    q4_cache_init();
    if (!g_q4_cache.enabled) {
        fprintf(stderr, "expert_cache: disabled matvec_ms %.1f matvec_calls %llu barriers %llu futex_sleeps %llu futex_wakes %llu bytes_mb %.1f\n",
                (double)g_q4_matvec_ns / 1000000.0,
                (unsigned long long)g_q4_matvec_calls,
                (unsigned long long)g_q4_barriers,
                (unsigned long long)g_q4_futex_sleeps,
                (unsigned long long)g_q4_futex_wakes,
                (double)g_q4_matvec_bytes / (1024.0 * 1024.0));
        return;
    }
    uint64_t total = g_q4_cache.hits + g_q4_cache.misses;
    double rate = total ? (double)g_q4_cache.hits * 100.0 / (double)total : 0.0;
    fprintf(stderr, "expert_cache: capacity %d entries hits %llu misses %llu hit_rate %.2f%% evictions %llu copied_mb %.1f copy_ms %.1f matvec_ms %.1f matvec_calls %llu barriers %llu futex_sleeps %llu futex_wakes %llu bytes_mb %.1f\n",
            g_q4_cache.cap,
            (unsigned long long)g_q4_cache.hits,
            (unsigned long long)g_q4_cache.misses,
            rate,
            (unsigned long long)g_q4_cache.evictions,
            (double)g_q4_cache.bytes_copied / (1024.0 * 1024.0),
            (double)g_q4_cache.copy_ns / 1000000.0,
            (double)g_q4_matvec_ns / 1000000.0,
            (unsigned long long)g_q4_matvec_calls,
            (unsigned long long)g_q4_barriers,
            (unsigned long long)g_q4_futex_sleeps,
            (unsigned long long)g_q4_futex_wakes,
            (double)g_q4_matvec_bytes / (1024.0 * 1024.0));
}

// ---------------------------------------------------------------------------
// Decode time breakdown (nanoseconds per slot, reported when Q4_PROFILE=1).
// ---------------------------------------------------------------------------
#define Q4_PROF_SLOTS 20
extern uint64_t q4_kv_prof_bytes(void);
extern void q4_kv_prof_reset_bytes(void);
static uint64_t g_q4_prof_ns[Q4_PROF_SLOTS];
void q4_prof_reset(void) {
    memset(g_q4_prof_ns, 0, sizeof g_q4_prof_ns);
    q4_kv_prof_reset_bytes();
}
void q4_prof_add(uint64_t slot, uint64_t ns) {
    if (slot < Q4_PROF_SLOTS) g_q4_prof_ns[slot] += ns;
}
void q4_prof_report(uint64_t tokens) {
    const char *e = getenv("Q4_PROFILE");
    if (!e || !*e || *e == '0') return;
    static const char *names[Q4_PROF_SLOTS] = {
        "dense_qkvz", "dense_ssm_out", "dense_attn_q", "dense_attn_output",
        "routed_experts", "attn_linear_state", "ple_ffn_elem_emb", "norms_hc",
        "sampling_head", "other_dense",
        "attn_scores", "attn_softmax", "attn_value", "kv_read_q4",
        "", "", "", "", "", ""
    };
    uint64_t tot = 0;
    for (int i = 0; i < Q4_PROF_SLOTS; ++i) tot += g_q4_prof_ns[i];
    double tk = tokens ? (double)tokens : 1.0;
    fprintf(stderr, "decode_profile tokens %llu total_ms_per_token %.3f\n",
            (unsigned long long)tokens, (double)tot / 1000000.0 / tk);
    for (int i = 0; i < Q4_PROF_SLOTS; ++i) {
        if (!names[i][0]) continue;
        fprintf(stderr, "decode_profile %-18s ms_per_token %.3f share %.1f%%\n",
                names[i], (double)g_q4_prof_ns[i] / 1000000.0 / tk,
                tot ? (double)g_q4_prof_ns[i] * 100.0 / (double)tot : 0.0);
    }
    uint64_t dense = g_q4_prof_ns[0] + g_q4_prof_ns[1] + g_q4_prof_ns[2]
                   + g_q4_prof_ns[3] + g_q4_prof_ns[9];
    uint64_t attn = g_q4_prof_ns[5] + g_q4_prof_ns[10] + g_q4_prof_ns[11] + g_q4_prof_ns[12];
    fprintf(stderr, "decode_profile SUMMARY moe_experts_ms %.3f dense_layers_ms %.3f attn_all_ms %.3f attn_scores_ms %.3f attn_softmax_ms %.3f attn_value_ms %.3f attn_linear_state_ms %.3f kv_read_q4_ms %.3f\n",
            (double)g_q4_prof_ns[4] / 1000000.0 / tk,
            (double)dense / 1000000.0 / tk,
            (double)attn / 1000000.0 / tk,
            (double)g_q4_prof_ns[10] / 1000000.0 / tk,
            (double)g_q4_prof_ns[11] / 1000000.0 / tk,
            (double)g_q4_prof_ns[12] / 1000000.0 / tk,
            (double)g_q4_prof_ns[5] / 1000000.0 / tk,
            (double)g_q4_prof_ns[13] / 1000000.0 / tk);
    uint64_t kvb = q4_kv_prof_bytes();
    double kv_s = (double)g_q4_prof_ns[13] / 1000000000.0;
    fprintf(stderr, "decode_profile KV_BYTES bytes_per_token %.0f total_bytes %llu kv_read_ms_per_token %.3f achieved_gb_s %.3f\n",
            (double)kvb / tk, (unsigned long long)kvb,
            (double)g_q4_prof_ns[13] / 1000000.0 / tk,
            kv_s > 0.0 ? (double)kvb / (kv_s * 1e9) : 0.0);
}
