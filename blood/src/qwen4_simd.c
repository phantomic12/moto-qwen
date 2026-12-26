#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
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
#include <errno.h>
#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <fcntl.h>
#include <sched.h>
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
static uint64_t g_q4_barrier_spin_ns = 0;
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
    uint64_t next;
    int dynamic;
} Q4Pool;
static int q4_pool_dynamic_enabled(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *ev = getenv("Q4_POOL_DYN");
        mode = (ev && ev[0] == '0') ? 0 : 1;
    }
    return mode;
}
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
        if (g_q4_pool.dynamic) {
            for (;;) {
                uint64_t r = __atomic_fetch_add(&g_q4_pool.next, 2u, __ATOMIC_RELAXED);
                if (r >= rows) break;
                uint64_t e = r + 2u; if (e > rows) e = rows;
                for (; r < e; ++r) fn(ctx, r);
            }
        } else {
            uint64_t a = (rows * (uint64_t)id) / (uint64_t)nt;
            uint64_t b = (rows * (uint64_t)(id + 1)) / (uint64_t)nt;
            for (uint64_t r = a; r < b; ++r) fn(ctx, r);
        }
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
static void q4_parallel_rows_min_mode(q4_row_fn fn, void *ctx, uint64_t rows, uint64_t minrows, int allow_dyn) {
    uint64_t t_start = q4_now_ns();
    int nt = q4_thread_count();
    if (nt > 1 && rows >= minrows) {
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
            int use_dyn = allow_dyn && q4_pool_dynamic_enabled();
            g_q4_pool.fn = fn;
            g_q4_pool.ctx = ctx;
            g_q4_pool.rows = rows;
            g_q4_pool.dynamic = use_dyn;
            __atomic_store_n(&g_q4_pool.done, 0, __ATOMIC_RELAXED);
            __atomic_store_n(&g_q4_pool.next, 0, __ATOMIC_RELAXED);
            unsigned long g = __atomic_load_n(&g_q4_pool.gen, __ATOMIC_RELAXED);
            __atomic_store_n(&g_q4_pool.gen, g + 1, __ATOMIC_RELEASE);
            if (__atomic_load_n(&g_q4_pool.sleepers, __ATOMIC_ACQUIRE) > 0) {
#if defined(__linux__)
                __atomic_add_fetch(&g_q4_futex_wakes, 1, __ATOMIC_RELAXED);
                (void)syscall(SYS_futex, &g_q4_pool.gen, FUTEX_WAKE_PRIVATE, Q4_MAX_THREADS, NULL, NULL, 0);
#endif
            }
            if (use_dyn) {
                for (;;) {
                    uint64_t r = __atomic_fetch_add(&g_q4_pool.next, 2u, __ATOMIC_RELAXED);
                    if (r >= rows) break;
                    uint64_t e = r + 2u; if (e > rows) e = rows;
                    for (; r < e; ++r) fn(ctx, r);
                }
            } else {
                uint64_t b = rows / (uint64_t)nt;
                for (uint64_t r = 0; r < b; ++r) fn(ctx, r);
            }
            uint64_t t_spin0 = q4_now_ns();
            while (__atomic_load_n(&g_q4_pool.done, __ATOMIC_ACQUIRE) < nt - 1) q4_cpu_relax();
            g_q4_barrier_spin_ns += q4_now_ns() - t_spin0;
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

static void q4_parallel_rows_min(q4_row_fn fn, void *ctx, uint64_t rows, uint64_t minrows) {
    q4_parallel_rows_min_mode(fn, ctx, rows, minrows, 0);
}
static void q4_parallel_rows_min_dyn(q4_row_fn fn, void *ctx, uint64_t rows, uint64_t minrows) {
    q4_parallel_rows_min_mode(fn, ctx, rows, minrows, 1);
}
static void q4_parallel_rows(q4_row_fn fn, void *ctx, uint64_t rows) {
    q4_parallel_rows_min(fn, ctx, rows, 128u);
}
void q4_parallel_rows_force(void (*fn)(void *, uint64_t), void *ctx, uint64_t rows) {
    q4_parallel_rows_min(fn, ctx, rows, 8u);
}
void q4_parallel_rows_force_dyn(void (*fn)(void *, uint64_t), void *ctx, uint64_t rows) {
    q4_parallel_rows_min_mode(fn, ctx, rows, 8u, 1);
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
    const int16_t *q8sum;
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
Q4_TARGET static float q4_dot_iq1m_q8_row_sum(const uint8_t *w, uint64_t row_off, uint64_t cols, const int8_t *q8, const float *qd, const int16_t *q8sum);
static void q4_iq1m_sum8_fill(const int8_t *q8, uint64_t cols, int16_t *out);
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
        case Q4_OP_IQ1M:
            v = c->q8sum ? q4_dot_iq1m_q8_row_sum(c->w, off, c->cols, c->q8, c->qd, c->q8sum)
                         : q4_dot_iq1m_q8_row(c->w, off, c->cols, c->q8, c->qd, c->bs);
            break;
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

/* ---- Decode expert explicit read layer ----------------------------------
 * Flags (default off):
 *   Q4_EXPERT_COALESCE=1       explicit pread of layer experts, merging
 *                              adjacent selected expert spans in file order
 *   Q4_EXPERT_PREFETCH=1       explicit pread on a small persistent reader
 *                              thread; down spans load while gate/up computes
 *   Q4_EXPERT_READ_PROFILE=1   explicit synchronous single-span reads used to
 *                              measure load wait vs compute (no coalesce).
 * The GGUF layout keeps each selected expert block contiguous; gate/up tensors
 * are adjacent, down is a separate tensor region.  Adjacent selected IDs can
 * be merged into one larger pread; non-adjacent IDs cannot without reading
 * unselected bytes. */
#define Q4_EIO_MAX_ITEMS 24
#define Q4_EIO_MAX_REQS 24
#define Q4_EIO_READERS 4
typedef struct {
    uint64_t off, len, buf_off;
    int kind; /* 0=gate 1=up 2=down */
    int idx;
} Q4EioItem;
typedef struct {
    uint64_t off, len, buf_off;
    int kind;
} Q4EioReq;
typedef struct {
    int inited, fd;
    int coalesce, prefetch, profile;
    int enabled;
    int pool_started;
    uint8_t *buf;
    size_t buf_cap;
    Q4EioItem items[Q4_EIO_MAX_ITEMS];
    Q4EioReq reqs[Q4_EIO_MAX_REQS];
    int nreq, n_non_down, n_down;
    int done_non_down, done_down, job_active, next_req, workers_active;
    uint64_t orig_gate[8], orig_up[8], orig_down[8];
    uint64_t map_gate[8], map_up[8], map_down[8];
    int have_map; /* 0 none, 1 gate/up ready, 2 down consumed */
    int async_mode;
    pthread_t workers[Q4_EIO_READERS];
    pthread_mutex_t mu;
    pthread_cond_t cv;
    uint64_t bytes_total, reqs_total, layers_total;
    uint64_t sync_read_ns, async_read_ns, block_ns, compute_ns;
} Q4EioState;
static Q4EioState g_eio;

static int q4_eio_pread_full(int fd, uint8_t *dst, size_t len, uint64_t off) {
#if defined(__linux__)
    size_t got = 0;
    while (got < len) {
        ssize_t n = pread(fd, dst + got, len - got, (off_t)(off + got));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        got += (size_t)n;
    }
    return 0;
#else
    (void)fd; (void)dst; (void)len; (void)off;
    return -1;
#endif
}

/* Persistent small queue: Q4_EIO_READERS worker threads pull the next span in
 * order.  Gate/up spans are first, so the compute thread starts as soon as
 * those complete while down spans are still in flight. */
static void *q4_eio_worker_main(void *arg) {
    Q4EioState *s = (Q4EioState *)arg;
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c = 3; c < 8; ++c) CPU_SET(c, &set);
    syscall(SYS_sched_setaffinity, 0, sizeof(set), &set);
#endif
    for (;;) {
        pthread_mutex_lock(&s->mu);
        while (!s->job_active) pthread_cond_wait(&s->cv, &s->mu);
        for (;;) {
            if (s->next_req >= s->nreq) {
                s->workers_active -= 1;
                if (s->workers_active <= 0) s->job_active = 0;
                pthread_cond_broadcast(&s->cv);
                break;
            }
            int i = s->next_req++;
            Q4EioReq r = s->reqs[i];
            pthread_mutex_unlock(&s->mu);
            uint64_t t0 = q4_now_ns();
            int rc = q4_eio_pread_full(s->fd, s->buf + r.buf_off, (size_t)r.len, r.off);
            uint64_t t1 = q4_now_ns();
            pthread_mutex_lock(&s->mu);
            s->async_read_ns += t1 - t0;
            if (rc == 0) {
                s->bytes_total += r.len;
                s->reqs_total += 1u;
            }
            if (r.kind == 2) s->done_down += 1; else s->done_non_down += 1;
            pthread_cond_broadcast(&s->cv);
        }
        pthread_mutex_unlock(&s->mu);
    }
    return NULL;
}

static void q4_eio_init(void) {
    if (g_eio.inited) return;
    g_eio.inited = 1;
    g_eio.fd = -1;
    const char *e;
    e = getenv("Q4_EXPERT_COALESCE");
    g_eio.coalesce = (e && e[0] == '1') ? 1 : 0;
    e = getenv("Q4_EXPERT_PREFETCH");
    g_eio.prefetch = (e && e[0] == '1') ? 1 : 0;
    e = getenv("Q4_EXPERT_READ_PROFILE");
    g_eio.profile = (e && e[0] == '1') ? 1 : 0;
    g_eio.enabled = g_eio.coalesce || g_eio.prefetch || g_eio.profile;
    pthread_mutex_init(&g_eio.mu, NULL);
    pthread_cond_init(&g_eio.cv, NULL);
}

void q4_expert_io_open(const uint8_t *path, size_t pathlen) {
    q4_eio_init();
    if (g_eio.fd >= 0 || !path || pathlen == 0u) return;
#if defined(__linux__)
    char *p = (char *)malloc(pathlen + 1u);
    if (!p) return;
    memcpy(p, path, pathlen);
    p[pathlen] = '\0';
    g_eio.fd = open(p, O_RDONLY);
    free(p);
#else
    (void)path; (void)pathlen;
#endif
    if (g_eio.fd >= 0 && (g_eio.prefetch || g_eio.coalesce)) {
        int made = 0;
        for (int i = 0; i < Q4_EIO_READERS; ++i) {
            if (pthread_create(&g_eio.workers[i], NULL, q4_eio_worker_main, &g_eio) == 0) {
                pthread_detach(g_eio.workers[i]);
                made++;
            } else break;
        }
        g_eio.pool_started = (made == Q4_EIO_READERS) ? 1 : 0;
    }
}

static int q4_eio_cmp_item(const void *a, const void *b) {
    const Q4EioItem *x = (const Q4EioItem *)a;
    const Q4EioItem *y = (const Q4EioItem *)b;
    if (x->off < y->off) return -1;
    if (x->off > y->off) return 1;
    return 0;
}

static void q4_eio_wait_gateup(void) {
    if (!g_eio.async_mode) return;
    pthread_mutex_lock(&g_eio.mu);
    while (g_eio.done_non_down < g_eio.n_non_down) {
        uint64_t t0 = q4_now_ns();
        pthread_cond_wait(&g_eio.cv, &g_eio.mu);
        g_eio.block_ns += q4_now_ns() - t0;
    }
    pthread_mutex_unlock(&g_eio.mu);
}

static void q4_eio_wait_down(void) {
    if (!g_eio.async_mode) return;
    pthread_mutex_lock(&g_eio.mu);
    while (g_eio.done_down < g_eio.n_down || g_eio.job_active) {
        uint64_t t0 = q4_now_ns();
        pthread_cond_wait(&g_eio.cv, &g_eio.mu);
        g_eio.block_ns += q4_now_ns() - t0;
    }
    pthread_mutex_unlock(&g_eio.mu);
}

static void q4_eio_wait_all(void) {
    pthread_mutex_lock(&g_eio.mu);
    while (g_eio.job_active || g_eio.done_non_down < g_eio.n_non_down || g_eio.done_down < g_eio.n_down) {
        uint64_t t0 = q4_now_ns();
        pthread_cond_wait(&g_eio.cv, &g_eio.mu);
        g_eio.block_ns += q4_now_ns() - t0;
    }
    pthread_mutex_unlock(&g_eio.mu);
}

void q4_expert_io_read_layer(const uint8_t *w, size_t wlen,
                             const uint64_t *gate_offs, size_t gate_len,
                             const uint64_t *up_offs, size_t up_len,
                             const uint64_t *down_offs, size_t down_len,
                             uint64_t gate_stride, uint64_t down_stride) {
    (void)w; (void)wlen;
    q4_eio_init();
    if (!g_eio.enabled || g_eio.fd < 0) return;
    if (gate_len < 8u || up_len < 8u || down_len < 8u) return;
    if (g_eio.have_map != 0) {
        if (g_eio.job_active) q4_eio_wait_all();
        g_eio.have_map = 0;
        g_eio.async_mode = 0;
    }
    for (int k = 0; k < 8; ++k) {
        g_eio.orig_gate[k] = gate_offs[k];
        g_eio.orig_up[k] = up_offs[k];
        g_eio.orig_down[k] = down_offs[k];
    }
    int n = 0;
    for (int k = 0; k < 8; ++k) {
        g_eio.items[n].off = gate_offs[k]; g_eio.items[n].len = gate_stride; g_eio.items[n].kind = 0; g_eio.items[n].idx = k; n++;
    }
    for (int k = 0; k < 8; ++k) {
        g_eio.items[n].off = up_offs[k]; g_eio.items[n].len = gate_stride; g_eio.items[n].kind = 1; g_eio.items[n].idx = k; n++;
    }
    for (int k = 0; k < 8; ++k) {
        g_eio.items[n].off = down_offs[k]; g_eio.items[n].len = down_stride; g_eio.items[n].kind = 2; g_eio.items[n].idx = k; n++;
    }
    if (g_eio.coalesce) qsort(g_eio.items, (size_t)n, sizeof(Q4EioItem), q4_eio_cmp_item);
    uint64_t cursor = 0u;
    for (int i = 0; i < n; ++i) {
        g_eio.items[i].buf_off = cursor;
        cursor += g_eio.items[i].len;
    }
    if (cursor > g_eio.buf_cap) {
        uint8_t *nb = (uint8_t *)realloc(g_eio.buf, (size_t)cursor);
        if (!nb) return;
        g_eio.buf = nb;
        g_eio.buf_cap = (size_t)cursor;
    }
    int nr = 0;
    g_eio.n_non_down = 0;
    g_eio.n_down = 0;
    for (int i = 0; i < n; ++i) {
        Q4EioItem *it = &g_eio.items[i];
        if (g_eio.coalesce && nr > 0) {
            Q4EioReq *pr = &g_eio.reqs[nr - 1];
            if (pr->off + pr->len == it->off && pr->buf_off + pr->len == it->buf_off) {
                pr->len += it->len;
                if (pr->kind != it->kind) pr->kind = 0;
                continue;
            }
        }
        Q4EioReq *r = &g_eio.reqs[nr++];
        r->off = it->off; r->len = it->len; r->buf_off = it->buf_off; r->kind = it->kind;
    }
    for (int i = 0; i < nr; ++i) {
        if (g_eio.reqs[i].kind == 2) g_eio.n_down++; else g_eio.n_non_down++;
    }
    g_eio.nreq = nr;
    for (int i = 0; i < n; ++i) {
        Q4EioItem *it = &g_eio.items[i];
        if (it->kind == 0) g_eio.map_gate[it->idx] = it->buf_off;
        else if (it->kind == 1) g_eio.map_up[it->idx] = it->buf_off;
        else g_eio.map_down[it->idx] = it->buf_off;
    }
    g_eio.have_map = 1;
    g_eio.layers_total += 1u;
    if (g_eio.pool_started && (g_eio.prefetch || g_eio.coalesce)) {
        g_eio.async_mode = g_eio.prefetch ? 1 : 0;
        pthread_mutex_lock(&g_eio.mu);
        g_eio.done_non_down = 0;
        g_eio.done_down = 0;
        g_eio.next_req = 0;
        g_eio.workers_active = Q4_EIO_READERS;
        g_eio.job_active = 1;
        pthread_cond_broadcast(&g_eio.cv);
        pthread_mutex_unlock(&g_eio.mu);
        if (!g_eio.prefetch) {
            q4_eio_wait_all();
        }
    } else {
        g_eio.async_mode = 0;
        for (int i = 0; i < nr; ++i) {
            Q4EioReq *r = &g_eio.reqs[i];
            uint64_t t0 = q4_now_ns();
            int rc = q4_eio_pread_full(g_eio.fd, g_eio.buf + r->buf_off, (size_t)r->len, r->off);
            uint64_t t1 = q4_now_ns();
            g_eio.sync_read_ns += t1 - t0;
            if (rc == 0) {
                g_eio.bytes_total += r->len;
                g_eio.reqs_total += 1u;
            }
        }
    }
}

static int q4_eio_remap_gateup(const uint64_t *gate_offs, const uint64_t *up_offs,
                               uint64_t *g2, uint64_t *u2) {
    if (!g_eio.enabled || g_eio.have_map != 1 || !g_eio.buf || g_eio.fd < 0) return 0;
    for (int k = 0; k < 8; ++k) {
        if (gate_offs[k] != g_eio.orig_gate[k] || up_offs[k] != g_eio.orig_up[k]) return 0;
    }
    q4_eio_wait_gateup();
    for (int k = 0; k < 8; ++k) {
        g2[k] = g_eio.map_gate[k];
        u2[k] = g_eio.map_up[k];
    }
    g_eio.have_map = 2;
    return 1;
}

static int q4_eio_remap_down(const uint64_t *down_offs, uint64_t *d2) {
    if (!g_eio.enabled || g_eio.have_map != 2 || !g_eio.buf || g_eio.fd < 0) return 0;
    for (int k = 0; k < 8; ++k) {
        if (down_offs[k] != g_eio.orig_down[k]) return 0;
    }
    q4_eio_wait_down();
    for (int k = 0; k < 8; ++k) d2[k] = g_eio.map_down[k];
    return 1;
}

static void q4_eio_stats_reset(void) {
    g_eio.bytes_total = 0u;
    g_eio.reqs_total = 0u;
    g_eio.layers_total = 0u;
    g_eio.sync_read_ns = 0u;
    g_eio.async_read_ns = 0u;
    g_eio.block_ns = 0u;
    g_eio.compute_ns = 0u;
}

void q4_eio_stats_print(uint64_t tokens) {
    if (!g_eio.enabled) return;
    double tk = tokens ? (double)tokens : 1.0;
    double wait_ms = ((double)g_eio.sync_read_ns + (double)g_eio.block_ns) / 1e6 / tk;
    double compute_ms = (double)g_eio.compute_ns / 1e6 / tk;
    double io_ms = ((double)g_eio.sync_read_ns + (double)g_eio.async_read_ns) / 1e6 / tk;
    fprintf(stderr, "decode_expert_io tokens=%llu layers_per_token=%.1f bytes_per_token=%.0f reads_per_token=%.2f io_ms_per_token=%.3f wait_ms_per_token=%.3f compute_ms_per_token=%.3f wall_ms_per_token=%.3f flags=coalesce:%d,prefetch:%d,profile:%d\n",
            (unsigned long long)tokens, (double)g_eio.layers_total / tk,
            (double)g_eio.bytes_total / tk, (double)g_eio.reqs_total / tk,
            io_ms, wait_ms, compute_ms, wait_ms + compute_ms,
            g_eio.coalesce, g_eio.prefetch, g_eio.profile);
    fflush(stderr);
}

/* ---- Decode hot-expert RAM cache ---------------------------------------
 * Offline hot list (blood/src/qwen4_expert_hot.bin) ranks (layer, expert)
 * slots by dump40 routing read share.  With Q4_EXPERT_RAM_MB=N > 0 the engine
 * allocates one arena at startup, reads the top-ranked slots' gate/up/down
 * spans once (merging only exact contiguous file spans), and keeps a hash
 * from file offset to arena pointer.  At decode, each selected expert uses
 * the arena pointer when resident and the mmap pointer otherwise; no bytes
 * are copied per token.  A 1.25 GiB MemAvailable reserve keeps the 1 GiB
 * headroom rule; an oversized request is clamped to the largest safe prefix. */
#define Q4_RAM_MAX_SLOTS 10240
#define Q4_RAM_HT_SIZE 65536u
#define Q4_RAM_GUARD_RESERVE_KB (1280u * 1024u)
typedef struct {
    uint64_t off;
    uint8_t *ptr;
    uint32_t len;
    uint32_t slot_bytes;
    uint32_t used;
} Q4RamSpan;
typedef struct {
    int inited, enabled, loaded;
    int requested_mb, effective_mb;
    int nslots, nreqs;
    uint64_t bytes, budget_bytes, load_ns, read_bytes;
    uint8_t *arena;
    Q4RamSpan ht[Q4_RAM_HT_SIZE];
    uint64_t hits, misses, bytes_from_ram, bytes_selected;
} Q4RamState;
static Q4RamState g_ram;

static long q4_ram_memavail_kb(void) {
#if defined(__linux__)
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemAvailable: %ld kB", &kb) == 1) break;
    }
    fclose(f);
    return kb;
#else
    return -1;
#endif
}

static inline uint64_t q4_ram_hash(uint64_t off) {
    uint64_t x = off >> 8;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}

static void q4_ram_ht_insert(uint64_t off, uint8_t *ptr, uint32_t len, uint32_t slot_bytes) {
    uint64_t h = q4_ram_hash(off) & (Q4_RAM_HT_SIZE - 1u);
    for (uint32_t n = 0; n < Q4_RAM_HT_SIZE; ++n) {
        Q4RamSpan *e = &g_ram.ht[h];
        if (!e->used) {
            e->off = off; e->ptr = ptr; e->len = len; e->slot_bytes = slot_bytes; e->used = 1;
            return;
        }
        h = (h + 1u) & (Q4_RAM_HT_SIZE - 1u);
    }
}

static inline const Q4RamSpan *q4_ram_find(uint64_t off, uint32_t len) {
    if (!g_ram.loaded) return NULL;
    uint64_t h = q4_ram_hash(off) & (Q4_RAM_HT_SIZE - 1u);
    for (uint32_t n = 0; n < Q4_RAM_HT_SIZE; ++n) {
        const Q4RamSpan *e = &g_ram.ht[h];
        if (!e->used) return NULL;
        if (e->off == off) return e->len == len ? e : NULL;
        h = (h + 1u) & (Q4_RAM_HT_SIZE - 1u);
    }
    return NULL;
}

typedef struct {
    uint64_t off;
    uint32_t len, dst, kind, slot_bytes;
} Q4RamItem;
typedef struct {
    uint64_t off;
    uint32_t len, dst;
} Q4RamReq;

static int q4_ram_cmp_item(const void *a, const void *b) {
    const Q4RamItem *x = (const Q4RamItem *)a;
    const Q4RamItem *y = (const Q4RamItem *)b;
    if (x->off < y->off) return -1;
    if (x->off > y->off) return 1;
    if (x->kind < y->kind) return -1;
    if (x->kind > y->kind) return 1;
    return 0;
}

void q4_expert_ram_load(const uint8_t *hot, size_t hotlen,
                        const uint64_t *gate_base, size_t gblen,
                        const uint64_t *up_base, size_t ublen,
                        const uint64_t *down_base, size_t dblen,
                        const uint64_t *gate_stride, size_t gslen,
                        const uint64_t *down_stride, size_t dslen,
                        uint64_t nlayers) {
    if (g_ram.inited) return;
    g_ram.inited = 1;
    const char *em = getenv("Q4_EXPERT_RAM_MB");
    int mb = (em && *em) ? atoi(em) : 0;
    if (mb < 0) mb = 0;
    g_ram.requested_mb = mb;
    if (mb == 0) {
        fprintf(stderr, "expert_ram: disabled Q4_EXPERT_RAM_MB=0\n");
        fflush(stderr);
        return;
    }
    if (!hot || hotlen < 32u || memcmp(hot, "Q4HOTL1\0", 8) != 0) {
        fprintf(stderr, "expert_ram: bad or missing hot list (len=%llu)\n", (unsigned long long)hotlen);
        fflush(stderr);
        return;
    }
    uint32_t ver = 0, count = 0;
    memcpy(&ver, hot + 8, 4); memcpy(&count, hot + 12, 4);
    if (ver != 1u || count == 0u || count > Q4_RAM_MAX_SLOTS || hotlen < 32u + (size_t)count * 16u) {
        fprintf(stderr, "expert_ram: hot list version/count invalid ver=%u count=%u len=%llu\n",
                ver, count, (unsigned long long)hotlen);
        fflush(stderr);
        return;
    }
    if (gblen < nlayers || ublen < nlayers || dblen < nlayers || gslen < nlayers || dslen < nlayers) {
        fprintf(stderr, "expert_ram: layer tables too short\n");
        fflush(stderr);
        return;
    }
    uint64_t budget = (uint64_t)mb * 1024ull * 1024ull;
    long avail_kb = q4_ram_memavail_kb();
    uint64_t safe_bytes = 0u;
    if (avail_kb > 0 && (uint64_t)avail_kb * 1024ull > (uint64_t)Q4_RAM_GUARD_RESERVE_KB * 1024ull) {
        safe_bytes = (uint64_t)avail_kb * 1024ull - (uint64_t)Q4_RAM_GUARD_RESERVE_KB * 1024ull;
    }
    int clamped = 0;
    if (avail_kb > 0 && budget > safe_bytes) {
        fprintf(stderr, "expert_ram: memory guard clamp requested_mb=%d MemAvailable_kb=%ld reserve_mb=1280 safe_mb=%.1f\n",
                mb, avail_kb, (double)safe_bytes / (1024.0 * 1024.0));
        budget = safe_bytes;
        clamped = 1;
    }
    uint32_t *slots = (uint32_t *)malloc((size_t)count * sizeof(uint32_t));
    uint64_t *sbytes = (uint64_t *)malloc((size_t)count * sizeof(uint64_t));
    if (!slots || !sbytes) { free(slots); free(sbytes); return; }
    int nsel = 0;
    uint64_t selected_bytes = 0u;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t slot = 0, rank = 0;
        uint64_t bytes = 0;
        memcpy(&slot, hot + 32u + (size_t)i * 16u, 4);
        memcpy(&rank, hot + 32u + (size_t)i * 16u + 4, 4);
        memcpy(&bytes, hot + 32u + (size_t)i * 16u + 8, 8);
        (void)rank;
        if (selected_bytes + bytes > budget) break;
        uint64_t layer = slot / 256ull;
        if (layer >= nlayers || (slot % 256ull) >= 256ull) continue;
        slots[nsel] = slot;
        sbytes[nsel] = bytes;
        nsel++;
        selected_bytes += bytes;
    }
    if (nsel <= 0 || selected_bytes == 0u) {
        fprintf(stderr, "expert_ram: no slots fit budget_mb=%.1f\n", (double)budget / (1024.0 * 1024.0));
        free(slots); free(sbytes);
        return;
    }
    uint64_t t0 = q4_now_ns();
    uint8_t *arena = (uint8_t *)malloc((size_t)selected_bytes);
    if (!arena) {
        fprintf(stderr, "expert_ram: malloc failed bytes=%llu\n", (unsigned long long)selected_bytes);
        free(slots); free(sbytes);
        return;
    }
    Q4RamItem *items = (Q4RamItem *)malloc((size_t)nsel * 3u * sizeof(Q4RamItem));
    if (!items) { free(arena); free(slots); free(sbytes); return; }
    int ni = 0;
    for (int i = 0; i < nsel; ++i) {
        uint64_t layer = slots[i] / 256ull;
        uint64_t expert = slots[i] % 256ull;
        uint64_t gs = gate_stride[layer], ds = down_stride[layer];
        uint32_t sb = (uint32_t)sbytes[i];
        items[ni].off = gate_base[layer] + expert * gs; items[ni].len = (uint32_t)gs; items[ni].kind = 0u; items[ni].slot_bytes = sb; ni++;
        items[ni].off = up_base[layer] + expert * gs; items[ni].len = (uint32_t)gs; items[ni].kind = 1u; items[ni].slot_bytes = sb; ni++;
        items[ni].off = down_base[layer] + expert * ds; items[ni].len = (uint32_t)ds; items[ni].kind = 2u; items[ni].slot_bytes = sb; ni++;
    }
    qsort(items, (size_t)ni, sizeof(Q4RamItem), q4_ram_cmp_item);
    uint32_t cursor = 0u;
    for (int i = 0; i < ni; ++i) { items[i].dst = cursor; cursor += items[i].len; }
    if ((uint64_t)cursor != selected_bytes) {
        fprintf(stderr, "expert_ram: span total mismatch cursor=%u selected=%llu\n", cursor, (unsigned long long)selected_bytes);
        free(items); free(arena); free(slots); free(sbytes);
        return;
    }
    Q4RamReq *reqs = (Q4RamReq *)malloc((size_t)ni * sizeof(Q4RamReq));
    if (!reqs) { free(items); free(arena); free(slots); free(sbytes); return; }
    int nr = 0;
    for (int i = 0; i < ni; ++i) {
        if (nr > 0 && reqs[nr - 1].off + reqs[nr - 1].len == items[i].off &&
            reqs[nr - 1].dst + reqs[nr - 1].len == items[i].dst) {
            reqs[nr - 1].len += items[i].len;
        } else {
            reqs[nr].off = items[i].off; reqs[nr].len = items[i].len; reqs[nr].dst = items[i].dst; nr++;
        }
    }
    /* Shard 1 fd is the one opened by q4_expert_io_open. */
    int wfd = g_eio.fd >= 0 ? g_eio.fd : -1;
    if (wfd < 0) {
        fprintf(stderr, "expert_ram: weight file not open; call q4_expert_io_open first\n");
        free(reqs); free(items); free(arena); free(slots); free(sbytes);
        return;
    }
    uint64_t read_bytes = 0u;
    int ok = 1;
    for (int i = 0; i < nr; ++i) {
        if (q4_eio_pread_full(wfd, arena + reqs[i].dst, (size_t)reqs[i].len, reqs[i].off) != 0) {
            fprintf(stderr, "expert_ram: pread failed req=%d off=%llu len=%u\n", i,
                    (unsigned long long)reqs[i].off, reqs[i].len);
            ok = 0;
            break;
        }
        read_bytes += reqs[i].len;
    }
    if (!ok) {
        free(reqs); free(items); free(arena); free(slots); free(sbytes);
        return;
    }
    for (int i = 0; i < ni; ++i) {
        q4_ram_ht_insert(items[i].off, arena + items[i].dst, items[i].len, items[i].slot_bytes);
    }
    g_ram.arena = arena;
    g_ram.bytes = selected_bytes;
    g_ram.budget_bytes = budget;
    g_ram.effective_mb = (int)(selected_bytes / (1024ull * 1024ull));
    g_ram.nslots = nsel;
    g_ram.nreqs = nr;
    g_ram.read_bytes = read_bytes;
    g_ram.load_ns = q4_now_ns() - t0;
    g_ram.loaded = 1;
    g_ram.enabled = 1;
    fprintf(stderr, "expert_ram: enabled requested_mb=%d effective_mb=%d clamped=%d slots=%d bytes=%llu spans=%d requests=%d load_ms=%.1f read_ms_per_byte=%.3f memavail_kb=%ld\n",
            mb, g_ram.effective_mb, clamped, nsel, (unsigned long long)selected_bytes, ni, nr,
            (double)g_ram.load_ns / 1e6,
            read_bytes ? (double)g_ram.load_ns / (double)read_bytes : 0.0,
            q4_ram_memavail_kb());
    fflush(stderr);
    free(reqs); free(items); free(slots); free(sbytes);
}

void q4_expert_ram_stats_reset(void) {
    g_ram.hits = 0u; g_ram.misses = 0u; g_ram.bytes_from_ram = 0u; g_ram.bytes_selected = 0u;
}

void q4_expert_ram_stats_print(uint64_t tokens) {
    if (!g_ram.loaded) return;
    double tk = tokens ? (double)tokens : 1.0;
    uint64_t sel = g_ram.hits + g_ram.misses;
    double hr = sel ? (double)g_ram.hits * 100.0 / (double)sel : 0.0;
    double br = g_ram.bytes_selected ? (double)g_ram.bytes_from_ram * 100.0 / (double)g_ram.bytes_selected : 0.0;
    fprintf(stderr, "decode_expert_ram tokens=%llu slots=%d bytes=%llu hits=%llu misses=%llu hit_rate_pct=%.3f bytes_from_ram_per_token=%.0f bytes_selected_per_token=%.0f hit_bytes_pct=%.3f\n",
            (unsigned long long)tokens, g_ram.nslots, (unsigned long long)g_ram.bytes,
            (unsigned long long)g_ram.hits, (unsigned long long)g_ram.misses, hr,
            (double)g_ram.bytes_from_ram / tk, (double)g_ram.bytes_selected / tk, br);
    fflush(stderr);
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
    uint64_t g2[8], u2[8];
    const uint64_t *go = gate_offs, *uo = up_offs;
    const uint8_t *use_w = w;
    size_t use_wlen = wlen;
    int eio_used = q4_eio_remap_gateup(gate_offs, up_offs, g2, u2);
    if (eio_used) {
        go = g2; uo = u2; use_w = g_eio.buf; use_wlen = g_eio.buf_cap;
    }
    uint64_t tc0 = q4_now_ns();
    uint64_t rb = q4_op_rb(op, cols);
    uint32_t span_len = (uint32_t)(rb * rows);
    b.n = 16;
    b.rows_per = rows;
    int16_t *sums = NULL;
    if (op == Q4_OP_IQ1M) {
        sums = (int16_t *)malloc((cols / 256u) * 8u * 12u * sizeof(int16_t));
        q4_iq1m_sum8_fill(q8, cols, sums);
    }
    for (int k = 0; k < 8; ++k) {
        const Q4RamSpan *rg = NULL, *ru = NULL;
        if (!eio_used && g_ram.loaded) {
            rg = q4_ram_find(gate_offs[k], span_len);
            ru = q4_ram_find(up_offs[k], span_len);
            uint32_t miss_bytes = 2u * span_len + (op == Q4_OP_IQ2XXS ? 303104u : 270336u);
            if (rg) {
                g_ram.hits++;
                g_ram.bytes_from_ram += rg->slot_bytes;
                g_ram.bytes_selected += rg->slot_bytes;
            } else {
                g_ram.misses++;
                g_ram.bytes_selected += miss_bytes;
            }
        }
        Q4Ctx *cg = &b.c[k];
        cg->op = op;
        if (rg) { cg->w = rg->ptr; cg->abs_off = 0u; } else { cg->w = use_w; cg->abs_off = go[k]; }
        cg->rows = rows; cg->cols = cols;
        cg->rb = rb; cg->q8 = q8; cg->qd = qd; cg->bs = bs; cg->q8sum = sums; cg->y = g + (uint64_t)k * rows;
        q4_expert_adjust(cg, use_wlen, op);
        Q4Ctx *cu = &b.c[8 + k];
        cu->op = op;
        if (ru) { cu->w = ru->ptr; cu->abs_off = 0u; } else { cu->w = use_w; cu->abs_off = uo[k]; }
        cu->rows = rows; cu->cols = cols;
        cu->rb = rb; cu->q8 = q8; cu->qd = qd; cu->bs = bs; cu->q8sum = sums; cu->y = u + (uint64_t)k * rows;
        q4_expert_adjust(cu, use_wlen, op);
    }
    q4_parallel_rows(q4_batch_row, &b, (uint64_t)b.n * rows);
    free(sums);
    if (eio_used) g_eio.compute_ns += q4_now_ns() - tc0;
}

static void q4_expert_down_batch(int op, const uint8_t *w, size_t wlen,
                                 const uint64_t *down_offs, size_t offs_len,
                                 const int8_t *q8_all, const float *qd_all, const int16_t *bs_all,
                                 uint64_t rows, uint64_t cols, float *down) {
    Q4BatchCtx b;
    memset(&b, 0, sizeof b);
    if (offs_len < 8u) return;
    uint64_t d2[8];
    const uint64_t *doffs = down_offs;
    const uint8_t *use_w = w;
    size_t use_wlen = wlen;
    int eio_used = q4_eio_remap_down(down_offs, d2);
    if (eio_used) {
        doffs = d2; use_w = g_eio.buf; use_wlen = g_eio.buf_cap;
    }
    uint64_t tc0 = q4_now_ns();
    uint64_t rb = q4_op_rb(op, cols);
    uint32_t span_len = (uint32_t)(rb * rows);
    uint64_t blocks = cols / 256u;
    b.n = 8;
    b.rows_per = rows;
    int16_t *sums_all = NULL;
    if (op == Q4_OP_IQ1M) {
        uint64_t per = (cols / 256u) * 8u * 12u;
        sums_all = (int16_t *)malloc(8u * per * sizeof(int16_t));
        for (int k = 0; k < 8; ++k) q4_iq1m_sum8_fill(q8_all + (uint64_t)k * cols, cols, sums_all + (uint64_t)k * per);
    }
    for (int k = 0; k < 8; ++k) {
        const Q4RamSpan *rd = NULL;
        if (!eio_used && g_ram.loaded) rd = q4_ram_find(down_offs[k], span_len);
        Q4Ctx *c = &b.c[k];
        c->op = op;
        if (rd) { c->w = rd->ptr; c->abs_off = 0u; } else { c->w = use_w; c->abs_off = doffs[k]; }
        c->rows = rows; c->cols = cols;
        c->rb = rb;
        c->q8 = q8_all + (uint64_t)k * cols;
        c->qd = qd_all + (uint64_t)k * blocks;
        c->bs = bs_all + (uint64_t)k * blocks * 16u;
        c->q8sum = sums_all ? sums_all + (uint64_t)k * (cols / 256u) * 8u * 12u : NULL;
        c->y = down + (uint64_t)k * rows;
        q4_expert_adjust(c, use_wlen, op);
    }
    q4_parallel_rows(q4_batch_row, &b, (uint64_t)b.n * rows);
    free(sums_all);
    if (eio_used) {
        g_eio.compute_ns += q4_now_ns() - tc0;
        g_eio.have_map = 0;
        g_eio.async_mode = 0;
    }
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
Q4_TARGET static inline uint64_t q4_ld64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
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
            int32_t lsum;
#if defined(Q4_USE_NEON)
            int16x8_t lv = vdupq_n_s16(0);
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t idx = (uint64_t)(((q4 >> (8u * l)) & 0xFFu) | (((qh >> (3u * l)) & 7u) << 8));
                const int8_t *g = (const int8_t *)&Q4_IQ1S_GRID[idx];
                lv = vaddq_s16(lv, vmull_s8(vld1_s8(g), vld1_s8(aq + ib * 32u + l * 8u)));
            }
            lsum = vaddlvq_s16(lv);
#else
            lsum = 0;
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t idx = (uint64_t)(((q4 >> (8u * l)) & 0xFFu) | (((qh >> (3u * l)) & 7u) << 8));
                const int8_t *g = (const int8_t *)&Q4_IQ1S_GRID[idx];
                lsum += q4_dot8_i8(g, aq + ib * 32u + l * 8u);
            }
#endif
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
static inline int32_t q4_q8_sum8(const int8_t *a) {
#if defined(Q4_USE_NEON)
    return (int32_t)vaddlv_s8(vld1_s8(a));
#else
    int32_t s = 0;
    for (int j = 0; j < 8; ++j) s += (int32_t)a[j];
    return s;
#endif
}

static const int8_t Q4_IQ1M_DELTA_TAB[16][32] = {
    {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1},
    {-1,-1,-1,-1,-1,-1,-1,-1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1},
    {1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1,-1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1},
    {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1,-1,1,1,1,1,1,1,1,1},
    {-1,-1,-1,-1,-1,-1,-1,-1,1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1,-1,1,1,1,1,1,1,1,1},
    {1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,1,1,1,1,1,1,1,1},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,1,1,1,1,1,1,1,1},
    {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1,-1},
    {-1,-1,-1,-1,-1,-1,-1,-1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1,-1,1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1,-1},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {-1,-1,-1,-1,-1,-1,-1,-1,1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1},
    {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1}
};

// Per-activation IQ1_M sums of each 8-element q8 sub-group (S0..S3), plus
// pair-correction values for the four delta-sign patterns of each l pair.
static void q4_iq1m_sum8_fill(const int8_t *q8, uint64_t cols, int16_t *out) {
    uint64_t blocks = cols / 256u;
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const int8_t *b = q8 + bi * 256u;
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            int32_t s0 = q4_q8_sum8(b + ib * 32u);
            int32_t s1 = q4_q8_sum8(b + ib * 32u + 8u);
            int32_t s2 = q4_q8_sum8(b + ib * 32u + 16u);
            int32_t s3 = q4_q8_sum8(b + ib * 32u + 24u);
            int16_t *o = out + (bi * 8u + ib) * 12u;
            o[0] = (int16_t)s0; o[1] = (int16_t)s1; o[2] = (int16_t)s2; o[3] = (int16_t)s3;
            o[4] = (int16_t)(s0 + s1); o[5] = (int16_t)(s1 - s0);
            o[6] = (int16_t)(s0 - s1); o[7] = (int16_t)(-s0 - s1);
            o[8] = (int16_t)(s2 + s3); o[9] = (int16_t)(s3 - s2);
            o[10] = (int16_t)(s2 - s3); o[11] = (int16_t)(-s2 - s3);
        }
    }
}

Q4_TARGET static float q4_dot_iq1m_q8_row_sum(const uint8_t *w, uint64_t row_off, uint64_t cols, const int8_t *q8,
                                const float *qd, const int16_t *q8sum) {
    uint64_t blocks = cols / 256u;
    double sumf = 0.0;
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = w + row_off + bi * 56u;
        const int8_t *aq = q8 + bi * 256u;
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
                int32_t bsv = (int32_t)q8sum[(bi * 8u + ib) * 12u + l];
                bsum += dl[l] * ((double)lsum + (double)delta[l] * 0.125 * (double)bsv);
            }
        }
        sumf += bsum * (double)qd[bi];
    }
    return (float)sumf;
}

Q4_TARGET static float q4_dot_iq1m_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols, const int8_t *q8,
                                const float *qd, const int16_t *bsum16) {
    (void)bsum16;
    int16_t *sums = (int16_t *)malloc((cols / 256u) * 8u * 12u * sizeof(int16_t));
    q4_iq1m_sum8_fill(q8, cols, sums);
    float v = q4_dot_iq1m_q8_row_sum(w, row_off, cols, q8, qd, sums);
    free(sums);
    return v;
}

Q4_TARGET void q4_matvec_iq1m_q8(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                      const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                      const int16_t *bs, size_t bslen, float *y, size_t ylen) {
    (void)wlen; (void)q8len; (void)qdlen; (void)bslen; (void)ylen;
    Q4Ctx c; memset(&c, 0, sizeof c);
    int16_t *sums = (int16_t *)malloc((cols / 256u) * 8u * 12u * sizeof(int16_t));
    q4_iq1m_sum8_fill(q8, cols, sums);
    c.op = Q4_OP_IQ1M; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = (cols / 256u) * 56u; c.q8 = q8; c.qd = qd; c.bs = bs; c.q8sum = sums; c.y = y;
    q4_parallel_rows(q4_run_row, &c, rows);
    free(sums);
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
            int32_t sumi;
#if defined(Q4_USE_NEON)
            int32x4_t lv = vdupq_n_s32(0);
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t idx = (uint64_t)((a0 >> (8u * l)) & 0xFFu);
                uint32_t sidx = (a1 >> (7u * l)) & 127u;
                const uint8_t *g = (const uint8_t *)&Q4_IQ2XXS_GRID[idx];
                int8x8_t gv = vmul_s8(vreinterpret_s8_u8(vld1_u8(g)), vld1_s8(Q4_SIGN8[sidx]));
                int16x8_t pv = vmull_s8(gv, vld1_s8(aq + ib * 32u + l * 8u));
                lv = vaddw_s16(lv, vget_low_s16(pv));
                lv = vaddw_s16(lv, vget_high_s16(pv));
            }
            sumi = vaddvq_s32(lv);
#else
            sumi = 0;
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t idx = (uint64_t)((a0 >> (8u * l)) & 0xFFu);
                uint32_t sidx = (a1 >> (7u * l)) & 127u;
                const uint8_t *g = (const uint8_t *)&Q4_IQ2XXS_GRID[idx];
                int32_t term = q4_dot8_i8_sign(g, aq + ib * 32u + l * 8u, Q4_SIGN8[sidx]);
                sumi += term;
            }
#endif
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
#if defined(Q4_USE_NEON)
            int32x4_t la = vdupq_n_s32(0), lb = la;
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t qo = 2u + 2u * (4u * ib32 + l);
                uint32_t qv = (uint32_t)blk[qo] | ((uint32_t)blk[qo + 1u] << 8);
                uint64_t idx = (uint64_t)(qv & 511u);
                uint32_t sidx = qv >> 9;
                const uint8_t *g = (const uint8_t *)&Q4_IQ2XS_GRID[idx];
                int8x8_t gv = vmul_s8(vreinterpret_s8_u8(vld1_u8(g)), vld1_s8(Q4_SIGN8[sidx]));
                int16x8_t pv = vmull_s8(gv, vld1_s8(aq + ib32 * 32u + l * 8u));
                if (l < 2u) { la = vaddw_s16(la, vget_low_s16(pv)); la = vaddw_s16(la, vget_high_s16(pv)); }
                else { lb = vaddw_s16(lb, vget_low_s16(pv)); lb = vaddw_s16(lb, vget_high_s16(pv)); }
            }
            bsum += db0 * (double)vaddvq_s32(la) + db1 * (double)vaddvq_s32(lb);
#else
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t qo = 2u + 2u * (4u * ib32 + l);
                uint32_t qv = (uint32_t)blk[qo] | ((uint32_t)blk[qo + 1u] << 8);
                uint64_t idx = (uint64_t)(qv & 511u);
                uint32_t sidx = qv >> 9;
                const uint8_t *g = (const uint8_t *)&Q4_IQ2XS_GRID[idx];
                int32_t lsum = q4_dot8_i8_sign(g, aq + ib32 * 32u + l * 8u, Q4_SIGN8[sidx]);
                bsum += (l < 2u ? db0 : db1) * (double)lsum;
            }
#endif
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
    int16_t *sums = (int16_t *)malloc((cols / 256u) * 8u * 12u * sizeof(int16_t));
    q4_iq1m_sum8_fill(q8, cols, sums);
    c.op = Q4_OP_IQ1M; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = (cols / 256u) * 56u; c.q8 = q8; c.qd = qd; c.bs = bs; c.q8sum = sums; c.y = y;
    q4_expert_exec(&c, wlen, Q4_OP_IQ1M);
    free(sums);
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
uint64_t q4_pool_ns(void) { return g_q4_matvec_ns; }
uint64_t q4_pool_spin_ns(void) { return g_q4_barrier_spin_ns; }
uint64_t q4_pool_barriers(void) { return g_q4_barriers; }
uint64_t q4_pool_calls(void) { return g_q4_matvec_calls; }

#define Q4_PROF_SLOTS 20
extern uint64_t q4_kv_prof_bytes(void);
extern void q4_kv_prof_reset_bytes(void);
static uint64_t g_q4_prof_ns[Q4_PROF_SLOTS];
void q4_eio_stats_reset(void);
void q4_eio_stats_print(uint64_t tokens);
void q4_expert_ram_stats_reset(void);
void q4_expert_ram_stats_print(uint64_t tokens);
void q4_prof_reset(void) {
    memset(g_q4_prof_ns, 0, sizeof g_q4_prof_ns);
    q4_kv_prof_reset_bytes();
    q4_eio_stats_reset();
    q4_expert_ram_stats_reset();
}
void q4_prof_add(uint64_t slot, uint64_t ns) {
    if (slot < Q4_PROF_SLOTS) g_q4_prof_ns[slot] += ns;
}

#define Q4_CHUNK_PROF_SLOTS 24
static uint64_t g_chunk_prof_ns[Q4_CHUNK_PROF_SLOTS];
static int g_chunk_prof_on = 0;
extern void q4_gpu_pref_prof_reset(void);
extern void q4_gpu_pref_prof_print(void);
void q4_chunk_prof_reset(void) {
    memset(g_chunk_prof_ns, 0, sizeof g_chunk_prof_ns);
    const char *e = getenv("Q4_CHUNK_PROFILE");
    g_chunk_prof_on = (e && e[0] == '1') ? 1 : 0;
    q4_gpu_pref_prof_reset();
}
uint64_t q4_chunk_prof_enabled(void) { return (uint64_t)g_chunk_prof_on; }
void q4_chunk_prof_add(uint64_t slot, uint64_t ns) {
    if (g_chunk_prof_on && slot < Q4_CHUNK_PROF_SLOTS) g_chunk_prof_ns[slot] += ns;
}
void q4_chunk_prof_print(uint64_t total_ns, uint64_t B) {
    if (!g_chunk_prof_on) return;
    uint64_t s = 0;
    for (uint64_t i = 0; i <= 16u; ++i) s += g_chunk_prof_ns[i];
    uint64_t rem = total_ns > s ? total_ns - s : 0u;
    g_chunk_prof_ns[17] = rem;
    fprintf(stderr, "q4_chunk_profile: B=%llu total_ms=%.3f timed_ms=%.3f remainder_ms=%.3f\n",
            (unsigned long long)B, (double)total_ns / 1e6, (double)s / 1e6, (double)rem / 1e6);
    struct { const char *name; uint64_t ns; } rows[] = {
        {"attention_qkv_projection", g_chunk_prof_ns[0]},
        {"attention_scores_softmax", g_chunk_prof_ns[1] + g_chunk_prof_ns[2]},
        {"attention_output_projection", g_chunk_prof_ns[3]},
        {"attention_kv_write", g_chunk_prof_ns[4]},
        {"dense_shared_ffn", g_chunk_prof_ns[5]},
        {"routed_expert_moe", g_chunk_prof_ns[6]},
        {"moe_router_quant_group", g_chunk_prof_ns[7]},
        {"norm_elementwise", g_chunk_prof_ns[8] + g_chunk_prof_ns[9] + g_chunk_prof_ns[10] + g_chunk_prof_ns[11] + g_chunk_prof_ns[12]},
        {"lm_head_sampling", g_chunk_prof_ns[13] + g_chunk_prof_ns[14] + g_chunk_prof_ns[15] + g_chunk_prof_ns[16]},
        {"remainder", rem},
    };
    double tot = total_ns ? (double)total_ns : 1.0;
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); ++i) {
        fprintf(stderr, "q4_chunk_section: section=%s ms=%.3f share_pct=%.2f\n",
                rows[i].name, (double)rows[i].ns / 1e6, (double)rows[i].ns * 100.0 / tot);
    }
    fprintf(stderr, "q4_chunk_detail: attn_recr_core_ms=%.3f attn_full_scores_ms=%.3f hc_mix_ms=%.3f hc_combine_ms=%.3f hc_norm_ms=%.3f hc_lowrank_proj_ms=%.3f ple_ms=%.3f ple_proj_ms=%.3f full_attn_prep_ms=%.3f embed_ms=%.3f lm_head_final_ms=%.3f ppl_head_prep_ms=%.3f ppl_head_matmul_ms=%.3f ppl_softmax_ms=%.3f\n",
            (double)g_chunk_prof_ns[1] / 1e6, (double)g_chunk_prof_ns[2] / 1e6,
            (double)g_chunk_prof_ns[8] / 1e6, (double)g_chunk_prof_ns[9] / 1e6,
            (double)g_chunk_prof_ns[18] / 1e6, (double)g_chunk_prof_ns[19] / 1e6,
            (double)g_chunk_prof_ns[10] / 1e6, (double)g_chunk_prof_ns[20] / 1e6,
            (double)g_chunk_prof_ns[11] / 1e6, (double)g_chunk_prof_ns[12] / 1e6,
            (double)g_chunk_prof_ns[13] / 1e6, (double)g_chunk_prof_ns[14] / 1e6,
            (double)g_chunk_prof_ns[15] / 1e6, (double)g_chunk_prof_ns[16] / 1e6);
    q4_gpu_pref_prof_print();
    fflush(stderr);
}
void q4_prof_report(uint64_t tokens) {
    q4_eio_stats_print(tokens);
    q4_expert_ram_stats_print(tokens);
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
// ---------------------------------------------------------------------------
// Prefill grouped MoE: route all B tokens, group assignments per expert, and
// share weight unpacks across up to 4 tokens per expert row.
// ---------------------------------------------------------------------------
static void q4_c_quant_q8_k(const float *x, uint64_t cols, int8_t *q8, float *qd, int16_t *bs) {
    uint64_t blocks = cols / 256u;
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const float *xb = x + bi * 256u;
        float amax = 0.0f, maxv = 0.0f;
        for (uint64_t j = 0; j < 256u; ++j) {
            float v = xb[j];
            float av = fabsf(v);
            if (av > amax) { amax = av; maxv = v; }
        }
        int8_t *q8b = q8 + bi * 256u;
        if (amax == 0.0f) {
            qd[bi] = 0.0f;
            memset(q8b, 0, 256u);
            memset(bs + bi * 16u, 0, 32u);
            continue;
        }
        float iscale = -127.0f / maxv;
        for (uint64_t g = 0; g < 16u; ++g) {
            int32_t s = 0;
            for (uint64_t jj = 0; jj < 16u; ++jj) {
                uint64_t j = g * 16u + jj;
                float fval = iscale * xb[j];
                float mv = fval + 12582912.0f;
                uint32_t bits = q4_bits_f32(mv);
                int32_t v = (int32_t)(bits & 0x007fffffu) - 0x00400000;
                if (v > 127) v = 127;
                q8b[j] = (int8_t)v;
                s += v;
            }
            bs[bi * 16u + g] = (int16_t)s;
        }
        qd[bi] = 1.0f / iscale;
    }
}

static int q4_sdot_enabled(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *ev = getenv("Q4_MOE_SDOT");
        mode = (ev && ev[0] == '0') ? 0 : 1;
    }
    return mode;
}
#if defined(Q4_USE_NEON)
#define Q4_DOT4_TARGET __attribute__((target("dotprod")))
#else
#define Q4_DOT4_TARGET
#endif

// ---------------------------------------------------------------------------
// Token-batched prefill QKV matmul (N tokens per weight read).
// Kernel style follows the Q4 SIMD dot kernels above: one worker owns an
// output row, decodes each weight block once, then applies the same integer
// lane dot and float accumulation to a token block. The integer lane mapping
// and per-block float order match the single-token kernels, so the output is
// bit-identical to the per-token path. IQ dequant is not used here because the
// QKV tensors are Q4_K/Q5_K/Q8_0; shared helpers are q4_scale_min, q4_fma_f32
// and the persistent row pool.
// ---------------------------------------------------------------------------
#define Q4_QKV_BATCH_MAX 256

typedef struct {
    int op;
    const uint8_t *w;
    uint64_t abs_off, rows, cols, rb, nt;
    const int8_t *q8_all;
    const float *qd_all;
    const int16_t *bs_all;
    float *y;
} Q4QkvBatchCtx;

Q4_DOT4_TARGET static void q4_qkv_batch_q8_0_row(void *vc, uint64_t r) {
    Q4QkvBatchCtx *c = (Q4QkvBatchCtx *)vc;
    uint64_t off = c->abs_off + r * c->rb;
    uint64_t blocks = c->cols / 32u;
    uint64_t nt = c->nt;
    double sumf[Q4_QKV_BATCH_MAX];
    for (uint64_t t = 0; t < nt; ++t) sumf[t] = 0.0;
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = c->w + off + bi * 34u;
        float d = q4_f16_to_f32(q4_ld16(blk));
        const int8_t *wq = (const int8_t *)(blk + 2u);
#if defined(Q4_USE_NEON)
        int8x16_t w0 = vld1q_s8(wq);
        int8x16_t w1 = vld1q_s8(wq + 16u);
#endif
        for (uint64_t t = 0; t < nt; ++t) {
            const int8_t *aq = c->q8_all + t * c->cols + bi * 32u;
            int32_t sumi;
#if defined(Q4_USE_NEON)
            int32x4_t s = vdupq_n_s32(0);
            s = vdotq_s32(s, w0, vld1q_s8(aq));
            s = vdotq_s32(s, w1, vld1q_s8(aq + 16u));
            sumi = vaddvq_s32(s);
#else
            sumi = 0;
            for (uint32_t p = 0; p < 32u; ++p) sumi += (int32_t)wq[p] * (int32_t)aq[p];
#endif
            sumf[t] += (double)sumi * (double)(d * c->qd_all[t * blocks + bi]);
        }
    }
    for (uint64_t t = 0; t < nt; ++t) c->y[t * c->rows + r] = (float)sumf[t];
}

Q4_DOT4_TARGET static void q4_qkv_batch_q4k_row(void *vc, uint64_t r) {
    Q4QkvBatchCtx *c = (Q4QkvBatchCtx *)vc;
    uint64_t off = c->abs_off + r * c->rb;
    uint64_t blocks = c->cols / 256u;
    uint64_t nt = c->nt;
    float acc[Q4_QKV_BATCH_MAX][8];
    float am[Q4_QKV_BATCH_MAX][4];
    for (uint64_t t = 0; t < nt; ++t) {
        for (uint32_t k = 0; k < 8u; ++k) acc[t][k] = 0.0f;
        for (uint32_t k = 0; k < 4u; ++k) am[t][k] = 0.0f;
    }
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = c->w + off + bi * 144u;
        int32_t sc[8], mn[8];
        for (uint32_t j = 0; j < 8u; ++j) q4_scale_min(blk, j, &sc[j], &mn[j]);
        int8_t wlo[4][32], whi[4][32];
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint8_t *qs = blk + 16u + 32u * j;
            for (uint32_t p = 0; p < 32u; ++p) {
                wlo[j][p] = (int8_t)(qs[p] & 15u);
                whi[j][p] = (int8_t)(qs[p] >> 4);
            }
        }
        float ws = q4_f16_to_f32(q4_ld16(blk));
        float wmin = q4_f16_to_f32(q4_ld16(blk + 2u));
#if defined(Q4_USE_NEON)
        int8x16_t wl0v[4], wl1v[4], wh0v[4], wh1v[4];
        for (uint32_t j = 0; j < 4u; ++j) {
            wl0v[j] = vld1q_s8(wlo[j]);
            wl1v[j] = vld1q_s8(wlo[j] + 16u);
            wh0v[j] = vld1q_s8(whi[j]);
            wh1v[j] = vld1q_s8(whi[j] + 16u);
        }
#endif
        for (uint64_t t = 0; t < nt; ++t) {
            float qd = c->qd_all[t * blocks + bi];
            float d = qd * ws;
            float dmin = -qd * wmin;
            const int16_t *bs = c->bs_all + (t * blocks + bi) * 16u;
            for (uint32_t k = 0; k < 4u; ++k) {
                int32_t b0 = (int32_t)bs[4u * k] + (int32_t)bs[4u * k + 1u];
                int32_t b1 = (int32_t)bs[4u * k + 2u] + (int32_t)bs[4u * k + 3u];
                int32_t prod = mn[2u * k] * b0 + mn[2u * k + 1u] * b1;
                am[t][k] = q4_fma_f32(dmin, (float)prod, am[t][k]);
            }
            int32_t lanes[8];
            const int8_t *aq = c->q8_all + t * c->cols + bi * 256u;
#if defined(Q4_USE_NEON)
            int32x4_t l0 = vdupq_n_s32(0), l1 = vdupq_n_s32(0);
            for (uint32_t j = 0; j < 4u; ++j) {
                const int8_t *a0 = aq + 64u * j;
                const int8_t *a1 = a0 + 32u;
                int32x4_t t0 = vdotq_s32(vdupq_n_s32(0), wl0v[j], vld1q_s8(a0));
                int32x4_t t1 = vdotq_s32(vdupq_n_s32(0), wl1v[j], vld1q_s8(a0 + 16u));
                int32x4_t u0 = vdotq_s32(vdupq_n_s32(0), wh0v[j], vld1q_s8(a1));
                int32x4_t u1 = vdotq_s32(vdupq_n_s32(0), wh1v[j], vld1q_s8(a1 + 16u));
                l0 = vmlaq_n_s32(l0, t0, sc[2u * j]);
                l0 = vmlaq_n_s32(l0, u0, sc[2u * j + 1u]);
                l1 = vmlaq_n_s32(l1, t1, sc[2u * j]);
                l1 = vmlaq_n_s32(l1, u1, sc[2u * j + 1u]);
            }
            vst1q_s32(lanes, l0);
            vst1q_s32(lanes + 4, l1);
#else
            for (uint32_t k = 0; k < 8u; ++k) lanes[k] = 0;
            for (uint32_t j = 0; j < 4u; ++j) {
                const int8_t *a0 = aq + 64u * j;
                const int8_t *a1 = a0 + 32u;
                for (uint32_t k = 0; k < 8u; ++k) {
                    int32_t slo = 0, shi = 0;
                    for (uint32_t m = 0; m < 4u; ++m) {
                        slo += (int32_t)wlo[j][4u * k + m] * (int32_t)a0[4u * k + m];
                        shi += (int32_t)whi[j][4u * k + m] * (int32_t)a1[4u * k + m];
                    }
                    lanes[k] += sc[2u * j] * slo + sc[2u * j + 1u] * shi;
                }
            }
#endif
            for (uint32_t k = 0; k < 8u; ++k) acc[t][k] = q4_fma_f32(d, (float)lanes[k], acc[t][k]);
        }
    }
    for (uint64_t t = 0; t < nt; ++t) {
        float hs = ((acc[t][4] + acc[t][0]) + (acc[t][6] + acc[t][2])) +
                   ((acc[t][5] + acc[t][1]) + (acc[t][7] + acc[t][3]));
        float ms = (am[t][0] + am[t][2]) + (am[t][1] + am[t][3]);
        c->y[t * c->rows + r] = hs + ms;
    }
}

Q4_DOT4_TARGET static void q4_qkv_batch_q5k_row(void *vc, uint64_t r) {
    Q4QkvBatchCtx *c = (Q4QkvBatchCtx *)vc;
    uint64_t off = c->abs_off + r * c->rb;
    uint64_t blocks = c->cols / 256u;
    uint64_t nt = c->nt;
    double sumf[Q4_QKV_BATCH_MAX];
    for (uint64_t t = 0; t < nt; ++t) sumf[t] = 0.0;
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = c->w + off + bi * 176u;
        int32_t sc[8], mn[8];
        for (uint32_t j = 0; j < 8u; ++j) q4_scale_min(blk, j, &sc[j], &mn[j]);
        int8_t wlo[4][32], whi[4][32];
        const uint8_t *qh = blk + 16u;
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint8_t *qs = blk + 48u + 32u * j;
            uint8_t hb0 = (uint8_t)(1u << (2u * j));
            uint8_t hb1 = (uint8_t)(1u << (2u * j + 1u));
            for (uint32_t p = 0; p < 32u; ++p) {
                int32_t lo = (qs[p] & 15u) + ((qh[p] & hb0) ? 16 : 0);
                int32_t hi = (qs[p] >> 4) + ((qh[p] & hb1) ? 16 : 0);
                wlo[j][p] = (int8_t)lo;
                whi[j][p] = (int8_t)hi;
            }
        }
        float wd = q4_f16_to_f32(q4_ld16(blk));
        float wmin = q4_f16_to_f32(q4_ld16(blk + 2u));
#if defined(Q4_USE_NEON)
        int8x16_t wl0v[4], wl1v[4], wh0v[4], wh1v[4];
        for (uint32_t j = 0; j < 4u; ++j) {
            wl0v[j] = vld1q_s8(wlo[j]);
            wl1v[j] = vld1q_s8(wlo[j] + 16u);
            wh0v[j] = vld1q_s8(whi[j]);
            wh1v[j] = vld1q_s8(whi[j] + 16u);
        }
#endif
        for (uint64_t t = 0; t < nt; ++t) {
            int32_t sumi = 0, sumi_m = 0;
            const int8_t *aq = c->q8_all + t * c->cols + bi * 256u;
            const int16_t *bs = c->bs_all + (t * blocks + bi) * 16u;
            for (uint32_t j = 0; j < 4u; ++j) {
                const int8_t *a0 = aq + 64u * j;
                const int8_t *a1 = a0 + 32u;
                int32_t tlo, thi;
#if defined(Q4_USE_NEON)
                int32x4_t p0 = vdotq_s32(vdupq_n_s32(0), wl0v[j], vld1q_s8(a0));
                int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), wl1v[j], vld1q_s8(a0 + 16u));
                int32x4_t q0 = vdotq_s32(vdupq_n_s32(0), wh0v[j], vld1q_s8(a1));
                int32x4_t q1 = vdotq_s32(vdupq_n_s32(0), wh1v[j], vld1q_s8(a1 + 16u));
                tlo = vaddvq_s32(vaddq_s32(p0, p1));
                thi = vaddvq_s32(vaddq_s32(q0, q1));
#else
                tlo = 0; thi = 0;
                for (uint32_t p = 0; p < 32u; ++p) {
                    tlo += (int32_t)wlo[j][p] * (int32_t)a0[p];
                    thi += (int32_t)whi[j][p] * (int32_t)a1[p];
                }
#endif
                sumi += sc[2u * j] * tlo + sc[2u * j + 1u] * thi;
                int32_t b0 = (int32_t)bs[4u * j] + (int32_t)bs[4u * j + 1u];
                int32_t b1 = (int32_t)bs[4u * j + 2u] + (int32_t)bs[4u * j + 3u];
                sumi_m += mn[2u * j] * b0 + mn[2u * j + 1u] * b1;
            }
            float bracket = wd * (float)sumi - wmin * (float)sumi_m;
            sumf[t] += (double)c->qd_all[t * blocks + bi] * (double)bracket;
        }
    }
    for (uint64_t t = 0; t < nt; ++t) c->y[t * c->rows + r] = (float)sumf[t];
}

Q4_DOT4_TARGET static void q4_qkv_batch_row(void *vc, uint64_t r) {
    Q4QkvBatchCtx *c = (Q4QkvBatchCtx *)vc;
    if (c->op == Q4_OP_Q4K) q4_qkv_batch_q4k_row(vc, r);
    else if (c->op == Q4_OP_Q5K) q4_qkv_batch_q5k_row(vc, r);
    else q4_qkv_batch_q8_0_row(vc, r);
}

Q4_DOT4_TARGET void q4_matvec_batch_q4k_q8(const uint8_t *w, size_t wlen, uint64_t abs_off,
                         uint64_t rows, uint64_t cols, const int8_t *q8_all,
                         const float *qd_all, const int16_t *bs_all, uint64_t nt, float *y) {
    (void)wlen;
    if (nt == 0 || nt > Q4_QKV_BATCH_MAX) return;
    Q4QkvBatchCtx c; memset(&c, 0, sizeof c);
    c.op = Q4_OP_Q4K; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = (cols / 256u) * 144u; c.nt = nt; c.q8_all = q8_all; c.qd_all = qd_all;
    c.bs_all = bs_all; c.y = y;
    q4_parallel_rows_min(q4_qkv_batch_row, &c, rows, 8u);
}

Q4_DOT4_TARGET void q4_matvec_batch_q5k_q8(const uint8_t *w, size_t wlen, uint64_t abs_off,
                         uint64_t rows, uint64_t cols, const int8_t *q8_all,
                         const float *qd_all, const int16_t *bs_all, uint64_t nt, float *y) {
    (void)wlen;
    if (nt == 0 || nt > Q4_QKV_BATCH_MAX) return;
    Q4QkvBatchCtx c; memset(&c, 0, sizeof c);
    c.op = Q4_OP_Q5K; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = (cols / 256u) * 176u; c.nt = nt; c.q8_all = q8_all; c.qd_all = qd_all;
    c.bs_all = bs_all; c.y = y;
    q4_parallel_rows_min(q4_qkv_batch_row, &c, rows, 8u);
}

#if defined(Q4_USE_NEON)
// Q4_PREFILL_FFN_FAST: Q5_K batched kernel for the dense shared FFN.
// Decodes the block scales and all 16 Q5_K nibble/high-bit vectors straight
// into NEON registers (no decoded-weight or per-token accumulator stacks).
// Four-token tiles hold their dot accumulators in registers and reduce the
// per-block double sums with vector FMA.  Arithmetic matches the per-token
// Q5_K kernel block by block.
__attribute__((noinline))
Q4_DOT4_TARGET static void q4_qkv_batch_q5k_fast_row(void *vc, uint64_t r) {
    Q4QkvBatchCtx *c = (Q4QkvBatchCtx *)vc;
    uint64_t off = c->abs_off + r * c->rb;
    uint64_t blocks = c->cols / 256u;
    uint64_t nt = c->nt;
    uint64_t stride = c->cols;
    double sumf[Q4_QKV_BATCH_MAX] __attribute__((aligned(16)));
    for (uint64_t t = 0; t < nt; ++t) sumf[t] = 0.0;
    const uint8x16_t mask0f = vdupq_n_u8(0x0fu);
    const uint8x16_t bit16 = vdupq_n_u8(16u);
    const int32x4_t zero = vdupq_n_s32(0);
#define Q5K_DECODE_J(J, WL0, WL1, WH0, WH1) do { \
        const uint8_t *qs_ = blk + 48u + 32u * (J); \
        uint8x16_t qa_ = vld1q_u8(qs_); \
        uint8x16_t qb_ = vld1q_u8(qs_ + 16u); \
        uint8x16_t ha_ = vld1q_u8(qh_); \
        uint8x16_t hb_ = vld1q_u8(qh_ + 16u); \
        uint8x16_t b0_ = vdupq_n_u8((uint8_t)(1u << (2u * (J)))); \
        uint8x16_t b1_ = vdupq_n_u8((uint8_t)(1u << (2u * (J) + 1u))); \
        uint8x16_t loa_ = vandq_u8(qa_, mask0f); \
        uint8x16_t lob_ = vandq_u8(qb_, mask0f); \
        uint8x16_t hia_ = vshrq_n_u8(qa_, 4); \
        uint8x16_t hib_ = vshrq_n_u8(qb_, 4); \
        uint8x16_t ma_ = vceqq_u8(vandq_u8(ha_, b0_), b0_); \
        uint8x16_t mb_ = vceqq_u8(vandq_u8(hb_, b0_), b0_); \
        loa_ = vaddq_u8(loa_, vandq_u8(ma_, bit16)); \
        lob_ = vaddq_u8(lob_, vandq_u8(mb_, bit16)); \
        ma_ = vceqq_u8(vandq_u8(ha_, b1_), b1_); \
        mb_ = vceqq_u8(vandq_u8(hb_, b1_), b1_); \
        hia_ = vaddq_u8(hia_, vandq_u8(ma_, bit16)); \
        hib_ = vaddq_u8(hib_, vandq_u8(mb_, bit16)); \
        WL0 = vreinterpretq_s8_u8(loa_); WL1 = vreinterpretq_s8_u8(lob_); \
        WH0 = vreinterpretq_s8_u8(hia_); WH1 = vreinterpretq_s8_u8(hib_); \
    } while (0)
#define Q5K_DOT_TOKEN(AQ, BS, SUMI, SUMM) do { \
        const int8_t *aq_ = (AQ); \
        int32x4_t l0_ = zero, l1_ = zero, p_; \
        p_ = vdotq_s32(zero, wl00, vld1q_s8(aq_ + 0)); \
        p_ = vdotq_s32(p_, wl01, vld1q_s8(aq_ + 16)); \
        l0_ = vmlaq_n_s32(l0_, p_, sc0); \
        p_ = vdotq_s32(zero, wh00, vld1q_s8(aq_ + 32)); \
        p_ = vdotq_s32(p_, wh01, vld1q_s8(aq_ + 48)); \
        l1_ = vmlaq_n_s32(l1_, p_, sc1); \
        p_ = vdotq_s32(zero, wl10, vld1q_s8(aq_ + 64)); \
        p_ = vdotq_s32(p_, wl11, vld1q_s8(aq_ + 80)); \
        l0_ = vmlaq_n_s32(l0_, p_, sc2); \
        p_ = vdotq_s32(zero, wh10, vld1q_s8(aq_ + 96)); \
        p_ = vdotq_s32(p_, wh11, vld1q_s8(aq_ + 112)); \
        l1_ = vmlaq_n_s32(l1_, p_, sc3); \
        p_ = vdotq_s32(zero, wl20, vld1q_s8(aq_ + 128)); \
        p_ = vdotq_s32(p_, wl21, vld1q_s8(aq_ + 144)); \
        l0_ = vmlaq_n_s32(l0_, p_, sc4); \
        p_ = vdotq_s32(zero, wh20, vld1q_s8(aq_ + 160)); \
        p_ = vdotq_s32(p_, wh21, vld1q_s8(aq_ + 176)); \
        l1_ = vmlaq_n_s32(l1_, p_, sc5); \
        p_ = vdotq_s32(zero, wl30, vld1q_s8(aq_ + 192)); \
        p_ = vdotq_s32(p_, wl31, vld1q_s8(aq_ + 208)); \
        l0_ = vmlaq_n_s32(l0_, p_, sc6); \
        p_ = vdotq_s32(zero, wh30, vld1q_s8(aq_ + 224)); \
        p_ = vdotq_s32(p_, wh31, vld1q_s8(aq_ + 240)); \
        l1_ = vmlaq_n_s32(l1_, p_, sc7); \
        (SUMI) = vaddvq_s32(vaddq_s32(l0_, l1_)); \
        const int16_t *bs_ = (BS); \
        (SUMM) = mn0 * ((int32_t)bs_[0] + (int32_t)bs_[1]) \
               + mn1 * ((int32_t)bs_[2] + (int32_t)bs_[3]) \
               + mn2 * ((int32_t)bs_[4] + (int32_t)bs_[5]) \
               + mn3 * ((int32_t)bs_[6] + (int32_t)bs_[7]) \
               + mn4 * ((int32_t)bs_[8] + (int32_t)bs_[9]) \
               + mn5 * ((int32_t)bs_[10] + (int32_t)bs_[11]) \
               + mn6 * ((int32_t)bs_[12] + (int32_t)bs_[13]) \
               + mn7 * ((int32_t)bs_[14] + (int32_t)bs_[15]); \
    } while (0)
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = c->w + off + bi * 176u;
        const uint8_t *qh_ = blk + 16u;
        float d = q4_f16_to_f32(q4_ld16(blk));
        float dmin = q4_f16_to_f32(q4_ld16(blk + 2u));
        int32_t sc0, mn0, sc1, mn1, sc2, mn2, sc3, mn3;
        int32_t sc4, mn4, sc5, mn5, sc6, mn6, sc7, mn7;
        q4_scale_min(blk, 0u, &sc0, &mn0);
        q4_scale_min(blk, 1u, &sc1, &mn1);
        q4_scale_min(blk, 2u, &sc2, &mn2);
        q4_scale_min(blk, 3u, &sc3, &mn3);
        q4_scale_min(blk, 4u, &sc4, &mn4);
        q4_scale_min(blk, 5u, &sc5, &mn5);
        q4_scale_min(blk, 6u, &sc6, &mn6);
        q4_scale_min(blk, 7u, &sc7, &mn7);
        int8x16_t wl00, wl01, wh00, wh01;
        int8x16_t wl10, wl11, wh10, wh11;
        int8x16_t wl20, wl21, wh20, wh21;
        int8x16_t wl30, wl31, wh30, wh31;
        Q5K_DECODE_J(0u, wl00, wl01, wh00, wh01);
        Q5K_DECODE_J(1u, wl10, wl11, wh10, wh11);
        Q5K_DECODE_J(2u, wl20, wl21, wh20, wh21);
        Q5K_DECODE_J(3u, wl30, wl31, wh30, wh31);
        uint64_t nt4 = nt & ~3ULL;
        for (uint64_t t = 0; t < nt4; t += 4) {
            const int8_t *aq0 = c->q8_all + t * stride + bi * 256u;
            const int8_t *aq1 = aq0 + stride;
            const int8_t *aq2 = aq1 + stride;
            const int8_t *aq3 = aq2 + stride;
            const int16_t *bs0 = c->bs_all + (t * blocks + bi) * 16u;
            const int16_t *bs1 = bs0 + blocks * 16u;
            const int16_t *bs2 = bs1 + blocks * 16u;
            const int16_t *bs3 = bs2 + blocks * 16u;
            int32_t s0, m0, s1, m1, s2, m2, s3, m3;
            Q5K_DOT_TOKEN(aq0, bs0, s0, m0);
            Q5K_DOT_TOKEN(aq1, bs1, s1, m1);
            Q5K_DOT_TOKEN(aq2, bs2, s2, m2);
            Q5K_DOT_TOKEN(aq3, bs3, s3, m3);
            float b0 = d * (float)s0 - dmin * (float)m0;
            float b1 = d * (float)s1 - dmin * (float)m1;
            float b2 = d * (float)s2 - dmin * (float)m2;
            float b3 = d * (float)s3 - dmin * (float)m3;
            float32x4_t qv = vdupq_n_f32(c->qd_all[(t + 0u) * blocks + bi]);
            qv = vsetq_lane_f32(c->qd_all[(t + 1u) * blocks + bi], qv, 1);
            qv = vsetq_lane_f32(c->qd_all[(t + 2u) * blocks + bi], qv, 2);
            qv = vsetq_lane_f32(c->qd_all[(t + 3u) * blocks + bi], qv, 3);
            float32x4_t bv = vdupq_n_f32(b0);
            bv = vsetq_lane_f32(b1, bv, 1);
            bv = vsetq_lane_f32(b2, bv, 2);
            bv = vsetq_lane_f32(b3, bv, 3);
            float64x2_t qlo = vcvt_f64_f32(vget_low_f32(qv));
            float64x2_t qhi = vcvt_f64_f32(vget_high_f32(qv));
            float64x2_t blo = vcvt_f64_f32(vget_low_f32(bv));
            float64x2_t bhi = vcvt_f64_f32(vget_high_f32(bv));
            float64x2_t acc01 = vld1q_f64(&sumf[t]);
            float64x2_t acc23 = vld1q_f64(&sumf[t + 2u]);
            acc01 = vfmaq_f64(acc01, qlo, blo);
            acc23 = vfmaq_f64(acc23, qhi, bhi);
            vst1q_f64(&sumf[t], acc01);
            vst1q_f64(&sumf[t + 2u], acc23);
        }
        for (uint64_t t = nt4; t < nt; ++t) {
            const int8_t *aq = c->q8_all + t * stride + bi * 256u;
            const int16_t *bs = c->bs_all + (t * blocks + bi) * 16u;
            int32_t sumi, sumi_m;
            Q5K_DOT_TOKEN(aq, bs, sumi, sumi_m);
            float bracket = d * (float)sumi - dmin * (float)sumi_m;
            sumf[t] += (double)c->qd_all[t * blocks + bi] * (double)bracket;
        }
    }
#undef Q5K_DOT_TOKEN
#undef Q5K_DECODE_J
    for (uint64_t t = 0; t < nt; ++t) c->y[t * c->rows + r] = (float)sumf[t];
}
#endif

Q4_DOT4_TARGET void q4_matvec_batch_q5k_q8_fast(const uint8_t *w, size_t wlen, uint64_t abs_off,
                         uint64_t rows, uint64_t cols, const int8_t *q8_all,
                         const float *qd_all, const int16_t *bs_all, uint64_t nt, float *y) {
    (void)wlen;
    if (nt == 0 || nt > Q4_QKV_BATCH_MAX) return;
#if defined(Q4_USE_NEON)
    Q4QkvBatchCtx c; memset(&c, 0, sizeof c);
    c.op = Q4_OP_Q5K; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = (cols / 256u) * 176u; c.nt = nt; c.q8_all = q8_all; c.qd_all = qd_all;
    c.bs_all = bs_all; c.y = y;
    q4_parallel_rows_min(q4_qkv_batch_q5k_fast_row, &c, rows, 8u);
#else
    q4_matvec_batch_q5k_q8(w, wlen, abs_off, rows, cols, q8_all, qd_all, bs_all, nt, y);
#endif
}

Q4_DOT4_TARGET void q4_matvec_batch_q8_0_q8(const uint8_t *w, size_t wlen, uint64_t abs_off,
                         uint64_t rows, uint64_t cols, const int8_t *q8_all,
                         const float *qd_all, uint64_t nt, float *y) {
    (void)wlen;
    if (nt == 0 || nt > Q4_QKV_BATCH_MAX) return;
    Q4QkvBatchCtx c; memset(&c, 0, sizeof c);
    c.op = Q4_OP_Q80; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = (cols / 32u) * 34u; c.nt = nt; c.q8_all = q8_all; c.qd_all = qd_all;
    c.y = y;
    q4_parallel_rows_min(q4_qkv_batch_row, &c, rows, 8u);
}

#if defined(Q4_USE_NEON)
// ---------------------------------------------------------------------------
// Q4_PREFILL_HC_FAST: HC low-rank batch kernels.  Same per-block arithmetic
// and output as the baseline batch kernels, but specialized to the two HC
// shapes: Q8_0 down (blocks > 1, four tokens reduced and accumulated in
// vector double lanes) and Q4_K up (cols = 256, one weight block, no acc/am
// stack arrays and no double round-trip for a zero-initial q4_fma_f32, which
// is exactly a correctly rounded float multiply).
// ---------------------------------------------------------------------------
__attribute__((noinline))
Q4_DOT4_TARGET static void q4_qkv_batch_q8_0_fast_row(void *vc, uint64_t r) {
    Q4QkvBatchCtx *c = (Q4QkvBatchCtx *)vc;
    uint64_t off = c->abs_off + r * c->rb;
    uint64_t blocks = c->cols / 32u;
    uint64_t nt = c->nt;
    uint64_t stride = c->cols;
    double sumf[Q4_QKV_BATCH_MAX] __attribute__((aligned(16)));
    for (uint64_t t = 0; t < nt; ++t) sumf[t] = 0.0;
    uint64_t nt4 = nt & ~3ULL;
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = c->w + off + bi * 34u;
        float d = q4_f16_to_f32(q4_ld16(blk));
        const int8_t *wq = (const int8_t *)(blk + 2u);
        int8x16_t w0 = vld1q_s8(wq);
        int8x16_t w1 = vld1q_s8(wq + 16u);
        int32x4_t zero = vdupq_n_s32(0);
        for (uint64_t t = 0; t < nt4; t += 4) {
            const int8_t *a0 = c->q8_all + t * stride + bi * 32u;
            const int8_t *a1 = a0 + stride;
            const int8_t *a2 = a1 + stride;
            const int8_t *a3 = a2 + stride;
            int32x4_t s0 = vdotq_s32(zero, w0, vld1q_s8(a0));
            s0 = vdotq_s32(s0, w1, vld1q_s8(a0 + 16u));
            int32x4_t s1 = vdotq_s32(zero, w0, vld1q_s8(a1));
            s1 = vdotq_s32(s1, w1, vld1q_s8(a1 + 16u));
            int32x4_t s2 = vdotq_s32(zero, w0, vld1q_s8(a2));
            s2 = vdotq_s32(s2, w1, vld1q_s8(a2 + 16u));
            int32x4_t s3 = vdotq_s32(zero, w0, vld1q_s8(a3));
            s3 = vdotq_s32(s3, w1, vld1q_s8(a3 + 16u));
            int32x4_t r01 = vpaddq_s32(s0, s1);
            int32x4_t r23 = vpaddq_s32(s2, s3);
            int32x4_t sums = vpaddq_s32(r01, r23);
            float64x2_t slo = vcvtq_f64_s64(vmovl_s32(vget_low_s32(sums)));
            float64x2_t shi = vcvtq_f64_s64(vmovl_s32(vget_high_s32(sums)));
            float p0 = d * c->qd_all[(t + 0u) * blocks + bi];
            float p1 = d * c->qd_all[(t + 1u) * blocks + bi];
            float p2 = d * c->qd_all[(t + 2u) * blocks + bi];
            float p3 = d * c->qd_all[(t + 3u) * blocks + bi];
            float32x4_t pv = vdupq_n_f32(p0);
            pv = vsetq_lane_f32(p1, pv, 1);
            pv = vsetq_lane_f32(p2, pv, 2);
            pv = vsetq_lane_f32(p3, pv, 3);
            float64x2_t plo = vcvt_f64_f32(vget_low_f32(pv));
            float64x2_t phi = vcvt_f64_f32(vget_high_f32(pv));
            float64x2_t acc01 = vld1q_f64(&sumf[t]);
            float64x2_t acc23 = vld1q_f64(&sumf[t + 2u]);
            acc01 = vaddq_f64(acc01, vmulq_f64(slo, plo));
            acc23 = vaddq_f64(acc23, vmulq_f64(shi, phi));
            vst1q_f64(&sumf[t], acc01);
            vst1q_f64(&sumf[t + 2u], acc23);
        }
        for (uint64_t t = nt4; t < nt; ++t) {
            const int8_t *aq = c->q8_all + t * stride + bi * 32u;
            int32x4_t s = vdotq_s32(zero, w0, vld1q_s8(aq));
            s = vdotq_s32(s, w1, vld1q_s8(aq + 16u));
            int32_t sumi = vaddvq_s32(s);
            sumf[t] += (double)sumi * (double)(d * c->qd_all[t * blocks + bi]);
        }
    }
    for (uint64_t t = 0; t < nt; ++t) c->y[t * c->rows + r] = (float)sumf[t];
}

__attribute__((noinline))
Q4_DOT4_TARGET static void q4_qkv_batch_q4k1_fast_row(void *vc, uint64_t r) {
    Q4QkvBatchCtx *c = (Q4QkvBatchCtx *)vc;
    uint64_t off = c->abs_off + r * c->rb;
    uint64_t nt = c->nt;
    const uint8_t *blk = c->w + off;
    int32_t sc[8], mn[8];
    for (uint32_t j = 0; j < 8u; ++j) q4_scale_min(blk, j, &sc[j], &mn[j]);
    float ws = q4_f16_to_f32(q4_ld16(blk));
    float wmin = q4_f16_to_f32(q4_ld16(blk + 2u));
    const uint8_t *qs = blk + 16u;
    const uint8x16_t mask = vdupq_n_u8(0x0fu);
    int8x16_t wl0[4], wl1[4], wh0[4], wh1[4];
    for (uint32_t j = 0; j < 4u; ++j) {
        const uint8_t *qj = qs + 32u * j;
        uint8x16_t qa = vld1q_u8(qj);
        uint8x16_t qb = vld1q_u8(qj + 16u);
        wl0[j] = vreinterpretq_s8_u8(vandq_u8(qa, mask));
        wl1[j] = vreinterpretq_s8_u8(vandq_u8(qb, mask));
        wh0[j] = vreinterpretq_s8_u8(vshrq_n_u8(qa, 4));
        wh1[j] = vreinterpretq_s8_u8(vshrq_n_u8(qb, 4));
    }
    int16_t mn16[8];
    for (uint32_t j = 0; j < 8u; ++j) mn16[j] = (int16_t)mn[j];
    int16x8_t mnv = vld1q_s16(mn16);
    for (uint64_t t = 0; t < nt; ++t) {
        float qd = c->qd_all[t];
        float d = qd * ws;
        float dmin = -qd * wmin;
        const int16_t *bs = c->bs_all + t * 16u;
        int16x8_t bsv0 = vld1q_s16(bs);
        int16x8_t bsv1 = vld1q_s16(bs + 8u);
        int16x8_t bsum8 = vpaddq_s16(bsv0, bsv1);
        int32x4_t amprod = vpaddq_s32(vmull_s16(vget_low_s16(bsum8), vget_low_s16(mnv)),
                                      vmull_s16(vget_high_s16(bsum8), vget_high_s16(mnv)));
        // q4_fma_f32(dmin, (float)prod, 0.0f): the double product is exact,
        // so add 0 and cast equals a single correctly rounded float multiply.
        float32x4_t amf = vmulq_f32(vcvtq_f32_s32(amprod), vdupq_n_f32(dmin));
        float32x2_t amsum = vadd_f32(vget_low_f32(amf), vget_high_f32(amf));
        float ms = vget_lane_f32(amsum, 0) + vget_lane_f32(amsum, 1);
        int32x4_t l0 = vdupq_n_s32(0), l1 = vdupq_n_s32(0);
        const int8_t *aq = c->q8_all + t * 256u;
        for (uint32_t j = 0; j < 4u; ++j) {
            const int8_t *a0 = aq + 64u * j;
            const int8_t *a1 = a0 + 32u;
            int32x4_t t0 = vdotq_s32(vdupq_n_s32(0), wl0[j], vld1q_s8(a0));
            int32x4_t t1 = vdotq_s32(vdupq_n_s32(0), wl1[j], vld1q_s8(a0 + 16u));
            int32x4_t u0 = vdotq_s32(vdupq_n_s32(0), wh0[j], vld1q_s8(a1));
            int32x4_t u1 = vdotq_s32(vdupq_n_s32(0), wh1[j], vld1q_s8(a1 + 16u));
            l0 = vmlaq_n_s32(l0, t0, sc[2u * j]);
            l0 = vmlaq_n_s32(l0, u0, sc[2u * j + 1u]);
            l1 = vmlaq_n_s32(l1, t1, sc[2u * j]);
            l1 = vmlaq_n_s32(l1, u1, sc[2u * j + 1u]);
        }
        float32x4_t fl0 = vmulq_f32(vcvtq_f32_s32(l0), vdupq_n_f32(d));
        float32x4_t fl1 = vmulq_f32(vcvtq_f32_s32(l1), vdupq_n_f32(d));
        float acc[8];
        vst1q_f32(acc, fl0);
        vst1q_f32(acc + 4, fl1);
        float hs = ((acc[4] + acc[0]) + (acc[6] + acc[2])) +
                   ((acc[5] + acc[1]) + (acc[7] + acc[3]));
        c->y[t * c->rows + r] = hs + ms;
    }
}
#endif

#define Q4_HC_Q80_TILE 8u
__attribute__((noinline))
Q4_DOT4_TARGET static void q4_qkv_batch_q8_0_tile_row(void *vc, uint64_t tile) {
    Q4QkvBatchCtx *c = (Q4QkvBatchCtx *)vc;
    uint64_t r0 = tile * Q4_HC_Q80_TILE;
    uint64_t nr = c->rows - r0;
    if (nr > Q4_HC_Q80_TILE) nr = Q4_HC_Q80_TILE;
    uint64_t blocks = c->cols / 32u;
    uint64_t nt = c->nt;
    uint64_t stride = c->cols;
    float drow[Q4_HC_Q80_TILE] __attribute__((aligned(16)));
    int8x16_t w0row[Q4_HC_Q80_TILE], w1row[Q4_HC_Q80_TILE];
    double sumf[Q4_HC_Q80_TILE][Q4_QKV_BATCH_MAX] __attribute__((aligned(16)));
    for (uint32_t rr = 0; rr < (uint32_t)nr; ++rr)
        for (uint64_t t = 0; t < nt; ++t) sumf[rr][t] = 0.0;
    uint64_t nt4 = nt & ~3ULL;
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        for (uint32_t rr = 0; rr < (uint32_t)nr; ++rr) {
            const uint8_t *blk = c->w + c->abs_off + (r0 + rr) * c->rb + bi * 34u;
            drow[rr] = q4_f16_to_f32(q4_ld16(blk));
            const int8_t *wq = (const int8_t *)(blk + 2u);
            w0row[rr] = vld1q_s8(wq);
            w1row[rr] = vld1q_s8(wq + 16u);
        }
        int32x4_t zero = vdupq_n_s32(0);
        for (uint64_t t = 0; t < nt4; t += 4) {
            const int8_t *ap = c->q8_all + t * stride + bi * 32u;
            float q0 = c->qd_all[(t + 0u) * blocks + bi];
            float q1 = c->qd_all[(t + 1u) * blocks + bi];
            float q2 = c->qd_all[(t + 2u) * blocks + bi];
            float q3 = c->qd_all[(t + 3u) * blocks + bi];
            float32x4_t qv = vdupq_n_f32(q0);
            qv = vsetq_lane_f32(q1, qv, 1);
            qv = vsetq_lane_f32(q2, qv, 2);
            qv = vsetq_lane_f32(q3, qv, 3);
            int8x16_t a00 = vld1q_s8(ap);
            int8x16_t a01 = vld1q_s8(ap + 16u);
            int8x16_t a10 = vld1q_s8(ap + stride);
            int8x16_t a11 = vld1q_s8(ap + stride + 16u);
            int8x16_t a20 = vld1q_s8(ap + 2u * stride);
            int8x16_t a21 = vld1q_s8(ap + 2u * stride + 16u);
            int8x16_t a30 = vld1q_s8(ap + 3u * stride);
            int8x16_t a31 = vld1q_s8(ap + 3u * stride + 16u);
            for (uint32_t rr = 0; rr < (uint32_t)nr; ++rr) {
                int8x16_t wv0 = w0row[rr], wv1 = w1row[rr];
                int32x4_t s0 = vdotq_s32(zero, wv0, a00);
                s0 = vdotq_s32(s0, wv1, a01);
                int32x4_t s1 = vdotq_s32(zero, wv0, a10);
                s1 = vdotq_s32(s1, wv1, a11);
                int32x4_t s2 = vdotq_s32(zero, wv0, a20);
                s2 = vdotq_s32(s2, wv1, a21);
                int32x4_t s3 = vdotq_s32(zero, wv0, a30);
                s3 = vdotq_s32(s3, wv1, a31);
                int32x4_t r01 = vpaddq_s32(s0, s1);
                int32x4_t r23 = vpaddq_s32(s2, s3);
                int32x4_t sums = vpaddq_s32(r01, r23);
                float64x2_t slo = vcvtq_f64_s64(vmovl_s32(vget_low_s32(sums)));
                float64x2_t shi = vcvtq_f64_s64(vmovl_s32(vget_high_s32(sums)));
                float32x4_t pv = vmulq_f32(qv, vdupq_n_f32(drow[rr]));
                float64x2_t plo = vcvt_f64_f32(vget_low_f32(pv));
                float64x2_t phi = vcvt_f64_f32(vget_high_f32(pv));
                float64x2_t acc01 = vld1q_f64(&sumf[rr][t]);
                float64x2_t acc23 = vld1q_f64(&sumf[rr][t + 2u]);
                acc01 = vfmaq_f64(acc01, slo, plo);
                acc23 = vfmaq_f64(acc23, shi, phi);
                vst1q_f64(&sumf[rr][t], acc01);
                vst1q_f64(&sumf[rr][t + 2u], acc23);
            }
        }
        for (uint32_t rr = 0; rr < (uint32_t)nr; ++rr) {
            for (uint64_t t = nt4; t < nt; ++t) {
                const int8_t *aq = c->q8_all + t * stride + bi * 32u;
                int32x4_t s = vdotq_s32(zero, w0row[rr], vld1q_s8(aq));
                s = vdotq_s32(s, w1row[rr], vld1q_s8(aq + 16u));
                int32_t sumi = vaddvq_s32(s);
                sumf[rr][t] += (double)sumi * (double)(drow[rr] * c->qd_all[t * blocks + bi]);
            }
        }
    }
    for (uint32_t rr = 0; rr < (uint32_t)nr; ++rr)
        for (uint64_t t = 0; t < nt; ++t)
            c->y[t * c->rows + r0 + rr] = (float)sumf[rr][t];
}

Q4_DOT4_TARGET void q4_matvec_batch_q8_0_q8_fast(const uint8_t *w, size_t wlen, uint64_t abs_off,
                         uint64_t rows, uint64_t cols, const int8_t *q8_all,
                         const float *qd_all, uint64_t nt, float *y) {
    (void)wlen;
    if (nt == 0 || nt > Q4_QKV_BATCH_MAX) return;
#if defined(Q4_USE_NEON)
    Q4QkvBatchCtx c; memset(&c, 0, sizeof c);
    c.op = Q4_OP_Q80; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = (cols / 32u) * 34u; c.nt = nt; c.q8_all = q8_all; c.qd_all = qd_all;
    c.y = y;
    uint64_t tiles = (rows + Q4_HC_Q80_TILE - 1u) / Q4_HC_Q80_TILE;
    q4_parallel_rows_min(q4_qkv_batch_q8_0_tile_row, &c, tiles, 8u);
#else
    q4_matvec_batch_q8_0_q8(w, wlen, abs_off, rows, cols, q8_all, qd_all, nt, y);
#endif
}

Q4_DOT4_TARGET void q4_matvec_batch_q4k_q8_fast(const uint8_t *w, size_t wlen, uint64_t abs_off,
                         uint64_t rows, uint64_t cols, const int8_t *q8_all,
                         const float *qd_all, const int16_t *bs_all, uint64_t nt, float *y) {
    (void)wlen;
    if (nt == 0 || nt > Q4_QKV_BATCH_MAX) return;
#if defined(Q4_USE_NEON)
    Q4QkvBatchCtx c; memset(&c, 0, sizeof c);
    c.op = Q4_OP_Q4K; c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = (cols / 256u) * 144u; c.nt = nt; c.q8_all = q8_all; c.qd_all = qd_all;
    c.bs_all = bs_all; c.y = y;
    if (cols == 256u)
        q4_parallel_rows_min(q4_qkv_batch_q4k1_fast_row, &c, rows, 8u);
    else
        q4_parallel_rows_min(q4_qkv_batch_row, &c, rows, 8u);
#else
    q4_matvec_batch_q4k_q8(w, wlen, abs_off, rows, cols, q8_all, qd_all, bs_all, nt, y);
#endif
}

typedef struct {
    const uint8_t *w;
    uint64_t abs_off, rows, cols, rb, nt;
    const uint16_t *x_all;
    float *y;
} Q4Bf16BatchCtx;

Q4_TARGET static void q4_bf16_batch_row(void *vc, uint64_t r) {
    Q4Bf16BatchCtx *c = (Q4Bf16BatchCtx *)vc;
    uint64_t off = c->abs_off + r * c->rb;
    uint64_t cols = c->cols;
    uint64_t nt = c->nt;
#if defined(Q4_USE_NEON)
    float64x2_t acc0[Q4_QKV_BATCH_MAX], acc1[Q4_QKV_BATCH_MAX];
    for (uint64_t t = 0; t < nt; ++t) {
        acc0[t] = vdupq_n_f64(0.0);
        acc1[t] = vdupq_n_f64(0.0);
    }
    uint64_t i = 0;
    for (; i + 8u <= cols; i += 8u) {
        uint16x8_t wb = vld1q_u16((const uint16_t *)(c->w + off + 2u * i));
        uint32x4_t wlo = vshlq_n_u32(vmovl_u16(vget_low_u16(wb)), 16);
        uint32x4_t whi = vshlq_n_u32(vmovl_u16(vget_high_u16(wb)), 16);
        float32x4_t fwlo = vreinterpretq_f32_u32(wlo);
        float32x4_t fwhi = vreinterpretq_f32_u32(whi);
        for (uint64_t t = 0; t < nt; ++t) {
            uint16x8_t xb = vld1q_u16(c->x_all + t * cols + i);
            uint32x4_t xlo = vshlq_n_u32(vmovl_u16(vget_low_u16(xb)), 16);
            uint32x4_t xhi = vshlq_n_u32(vmovl_u16(vget_high_u16(xb)), 16);
            float32x4_t p0 = vmulq_f32(fwlo, vreinterpretq_f32_u32(xlo));
            float32x4_t p1 = vmulq_f32(fwhi, vreinterpretq_f32_u32(xhi));
            acc0[t] = vaddq_f64(acc0[t], vcvt_f64_f32(vget_low_f32(p0)));
            acc1[t] = vaddq_f64(acc1[t], vcvt_f64_f32(vget_high_f32(p0)));
            acc0[t] = vaddq_f64(acc0[t], vcvt_f64_f32(vget_low_f32(p1)));
            acc1[t] = vaddq_f64(acc1[t], vcvt_f64_f32(vget_high_f32(p1)));
        }
    }
    for (uint64_t t = 0; t < nt; ++t) {
        double tmpd[2];
        vst1q_f64(tmpd, vaddq_f64(acc0[t], acc1[t]));
        double sumd = tmpd[0] + tmpd[1];
        for (uint64_t j = i; j < cols; ++j) {
            float wf = q4_f32_bits((uint32_t)q4_ld16(c->w + off + 2u * j) << 16);
            float xf = q4_f32_bits((uint32_t)c->x_all[t * cols + j] << 16);
            sumd += (double)(wf * xf);
        }
        c->y[t * c->rows + r] = (float)sumd;
    }
#else
    for (uint64_t t = 0; t < nt; ++t)
        c->y[t * c->rows + r] = q4_dot_bf16_row(c->w, off, cols, c->x_all + t * cols);
#endif
}

Q4_TARGET void q4_matvec_batch_bf16(const uint8_t *w, size_t wlen, uint64_t abs_off,
                         uint64_t rows, uint64_t cols, const uint16_t *x_all, uint64_t nt, float *y) {
    (void)wlen;
    if (nt == 0 || nt > Q4_QKV_BATCH_MAX) return;
    Q4Bf16BatchCtx c; memset(&c, 0, sizeof c);
    c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = cols * 2u; c.nt = nt; c.x_all = x_all; c.y = y;
    q4_parallel_rows_min(q4_bf16_batch_row, &c, rows, 8u);
}

static int q4_iq2xs_f32_enabled(void) {
    static int mode = -1;
    if (mode < 0) { const char *e = getenv("Q4_IQ2XS_F32ACC"); mode = (e && e[0] == '1') ? 1 : 0; }
    return mode;
}

static int q4_iq1m_f32_enabled(void) {
    static int mode = -1;
    if (mode < 0) { const char *e = getenv("Q4_IQ1M_F32ACC"); mode = (e && e[0] == '1') ? 1 : 0; }
    return mode;
}

static int q4_iq2xxs_wide_enabled(void) {
    static int mode = -1;
    if (mode < 0) { const char *e = getenv("Q4_IQ2XXS_WIDE"); mode = (e && e[0] == '1') ? 1 : 0; }
    return mode;
}

static int q4_iq1s_wide_enabled(void) {
    static int mode = -1;
    if (mode < 0) { const char *e = getenv("Q4_IQ1S_WIDE"); mode = (e && e[0] == '1') ? 1 : 0; }
    return mode;
}

Q4_DOT4_TARGET static void q4_dot4_iq1s(const uint8_t *w, uint64_t row_off, uint64_t cols,
                         const int8_t *q8a[4], const float *qda[4], const int16_t *bsa[4],
                         float out[4]) {
    uint64_t blocks = cols / 256u;
    double sumf[4] = {0.0, 0.0, 0.0, 0.0};
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = w + row_off + bi * 50u;
        float d = q4_f16_to_f32(q4_ld16(blk));
        int32_t sumi[4] = {0, 0, 0, 0};
        int32_t sumi1[4] = {0, 0, 0, 0};
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            uint32_t qh = (uint32_t)q4_ld16(blk + 34u + 2u * ib);
            int32_t ls = (int32_t)(2u * ((qh >> 12) & 7u) + 1u);
            int32_t delta = (qh & 0x8000u) ? -1 : 1;
            uint32_t q4 = q4_ld32(blk + 2u + 4u * ib);
            int32_t lsum[4];
#if defined(Q4_USE_NEON)
            if (q4_sdot_enabled()) {
                uint64_t i0 = (uint64_t)((q4 & 0xFFu) | (((qh >> 0u) & 7u) << 8));
                uint64_t i1 = (uint64_t)(((q4 >> 8) & 0xFFu) | (((qh >> 3u) & 7u) << 8));
                uint64_t i2 = (uint64_t)(((q4 >> 16) & 0xFFu) | (((qh >> 6u) & 7u) << 8));
                uint64_t i3 = (uint64_t)(((q4 >> 24) & 0xFFu) | (((qh >> 9u) & 7u) << 8));
                int8x16_t g01 = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ1S_GRID[i0]),
                                            vld1_s8((const int8_t *)&Q4_IQ1S_GRID[i1]));
                int8x16_t g23 = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ1S_GRID[i2]),
                                            vld1_s8((const int8_t *)&Q4_IQ1S_GRID[i3]));
                uint64_t off = bi * 256u + ib * 32u;
                for (int t = 0; t < 4; ++t) {
                    int32x4_t sv = vdupq_n_s32(0);
                    sv = vdotq_s32(sv, g01, vld1q_s8(q8a[t] + off));
                    sv = vdotq_s32(sv, g23, vld1q_s8(q8a[t] + off + 16u));
                    lsum[t] = vaddvq_s32(sv);
                }
            } else {
                int16x8_t lv0 = vdupq_n_s16(0), lv1 = lv0, lv2 = lv0, lv3 = lv0;
                for (uint32_t l = 0; l < 4u; ++l) {
                    uint64_t idx = (uint64_t)(((q4 >> (8u * l)) & 0xFFu) | (((qh >> (3u * l)) & 7u) << 8));
                    int8x8_t gv = vld1_s8((const int8_t *)&Q4_IQ1S_GRID[idx]);
                    uint64_t off = bi * 256u + ib * 32u + l * 8u;
                    lv0 = vaddq_s16(lv0, vmull_s8(gv, vld1_s8(q8a[0] + off)));
                    lv1 = vaddq_s16(lv1, vmull_s8(gv, vld1_s8(q8a[1] + off)));
                    lv2 = vaddq_s16(lv2, vmull_s8(gv, vld1_s8(q8a[2] + off)));
                    lv3 = vaddq_s16(lv3, vmull_s8(gv, vld1_s8(q8a[3] + off)));
                }
                lsum[0] = vaddlvq_s16(lv0); lsum[1] = vaddlvq_s16(lv1);
                lsum[2] = vaddlvq_s16(lv2); lsum[3] = vaddlvq_s16(lv3);
            }
#else
            for (int t = 0; t < 4; ++t) lsum[t] = 0;
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t idx = (uint64_t)(((q4 >> (8u * l)) & 0xFFu) | (((qh >> (3u * l)) & 7u) << 8));
                const int8_t *g = (const int8_t *)&Q4_IQ1S_GRID[idx];
                for (int t = 0; t < 4; ++t) lsum[t] += q4_dot8_i8(g, q8a[t] + bi * 256u + ib * 32u + l * 8u);
            }
#endif
            int32_t bsv[4];
            for (int t = 0; t < 4; ++t) bsv[t] = (int32_t)bsa[t][bi * 16u + 2u * ib] + (int32_t)bsa[t][bi * 16u + 2u * ib + 1u];
            for (int t = 0; t < 4; ++t) {
                sumi[t] += ls * lsum[t];
                sumi1[t] += ls * delta * bsv[t];
            }
        }
        for (int t = 0; t < 4; ++t) {
            float bracket = (float)sumi[t] + 0.125f * (float)sumi1[t];
            sumf[t] += (double)d * (double)qda[t][bi] * (double)bracket;
        }
    }
    for (int t = 0; t < 4; ++t) out[t] = (float)sumf[t];
}

Q4_DOT4_TARGET static void q4_dot4_iq1m_f32_sum(const uint8_t *w, uint64_t row_off, uint64_t cols,
                         const int8_t *q8a[4], const float *qda[4], const int16_t *bsa[4],
                         const int16_t **q8sum, float out[4]) {
    (void)bsa;
    uint64_t blocks = cols / 256u;
    double sumf[4] = {0.0, 0.0, 0.0, 0.0};
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = w + row_off + bi * 56u;
        uint32_t s0 = (uint32_t)blk[48] | ((uint32_t)blk[49] << 8);
        uint32_t s1 = (uint32_t)blk[50] | ((uint32_t)blk[51] << 8);
        uint32_t s2 = (uint32_t)blk[52] | ((uint32_t)blk[53] << 8);
        uint32_t s3 = (uint32_t)blk[54] | ((uint32_t)blk[55] << 8);
        uint32_t scale_bits = (s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u);
        float d = q4_f16_to_f32((uint16_t)scale_bits);
        uint32_t sc[4] = {s0, s1, s2, s3};
        float bsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            uint32_t s16 = sc[ib / 2u];
            uint32_t sh = 6u * (ib % 2u);
            float dl1f = (float)d * (float)(int32_t)(2u * ((s16 >> sh) & 7u) + 1u);
            float dl2f = (float)d * (float)(int32_t)(2u * ((s16 >> (sh + 3u)) & 7u) + 1u);
            float dl1 = dl1f;
            float dl2 = dl2f;
            uint64_t qob = 4u * ib;
            uint64_t qhb = 2u * ib;
            uint32_t qh0 = blk[32u + qhb];
            uint32_t qh1 = blk[32u + qhb + 1u];
            uint64_t idx0 = (uint64_t)(blk[qob] | ((qh0 << 8) & 0x700u));
            uint64_t idx1 = (uint64_t)(blk[qob + 1u] | ((qh0 << 4) & 0x700u));
            uint64_t idx2 = (uint64_t)(blk[qob + 2u] | ((qh1 << 8) & 0x700u));
            uint64_t idx3 = (uint64_t)(blk[qob + 3u] | ((qh1 << 4) & 0x700u));
            float dl[4] = {dl1, dl1, dl2, dl2};
            int32_t delta[4] = {
                (qh0 & 8u) ? -1 : 1,
                (qh0 & 0x80u) ? -1 : 1,
                (qh1 & 8u) ? -1 : 1,
                (qh1 & 0x80u) ? -1 : 1
            };
            uint64_t idxs[4] = {idx0, idx1, idx2, idx3};
#if defined(Q4_USE_NEON)
            if (q4_sdot_enabled()) {
                int8x16_t g01 = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ1S_GRID[idxs[0]]),
                                            vld1_s8((const int8_t *)&Q4_IQ1S_GRID[idxs[1]]));
                int8x16_t g23 = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ1S_GRID[idxs[2]]),
                                            vld1_s8((const int8_t *)&Q4_IQ1S_GRID[idxs[3]]));
                uint64_t off = bi * 256u + ib * 32u;
                uint64_t si = (bi * 8u + ib) * 12u;
                int pat01 = ((delta[0] < 0) ? 1 : 0) | ((delta[1] < 0) ? 2 : 0);
                int pat23 = ((delta[2] < 0) ? 1 : 0) | ((delta[3] < 0) ? 2 : 0);
                for (int t = 0; t < 4; ++t) {
                    int8x16_t a01 = vld1q_s8(q8a[t] + off), a23 = vld1q_s8(q8a[t] + off + 16u);
                    int32x4_t s01 = vdotq_s32(vdupq_n_s32(0), g01, a01);
                    int32x4_t s23 = vdotq_s32(vdupq_n_s32(0), g23, a23);
                    int32_t v01 = vaddvq_s32(s01), v23 = vaddvq_s32(s23);
                    int32_t c01 = (int32_t)q8sum[t][si + 4u + (uint64_t)pat01];
                    int32_t c23 = (int32_t)q8sum[t][si + 8u + (uint64_t)pat23];
                    bsum[t] += dl[0] * ((double)v01 + (double)c01 * 0.125);
                    bsum[t] += dl[2] * ((double)v23 + (double)c23 * 0.125);
                }
            } else
#endif
            {
                for (uint32_t l = 0; l < 4u; ++l) {
                    const int8_t *g = (const int8_t *)&Q4_IQ1S_GRID[idxs[l]];
                    for (int t = 0; t < 4; ++t) {
                        int32_t lsum = q4_dot8_i8(g, q8a[t] + bi * 256u + ib * 32u + l * 8u);
                        int32_t bsv = (int32_t)q8sum[t][((bi * 8u + ib) * 12u) + l];
                        bsum[t] += dl[l] * ((float)lsum + (float)delta[l] * 0.125f * (float)bsv);
                    }
                }
            }
        }
        for (int t = 0; t < 4; ++t) sumf[t] += (double)bsum[t] * (double)qda[t][bi];
    }
    for (int t = 0; t < 4; ++t) out[t] = (float)sumf[t];
}


Q4_DOT4_TARGET static void q4_dot4_iq1m_sum(const uint8_t *w, uint64_t row_off, uint64_t cols,
                         const int8_t *q8a[4], const float *qda[4], const int16_t *bsa[4],
                         const int16_t **q8sum, float out[4]) {
    (void)bsa;
    uint64_t blocks = cols / 256u;
    double sumf[4] = {0.0, 0.0, 0.0, 0.0};
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = w + row_off + bi * 56u;
        uint32_t s0 = (uint32_t)blk[48] | ((uint32_t)blk[49] << 8);
        uint32_t s1 = (uint32_t)blk[50] | ((uint32_t)blk[51] << 8);
        uint32_t s2 = (uint32_t)blk[52] | ((uint32_t)blk[53] << 8);
        uint32_t s3 = (uint32_t)blk[54] | ((uint32_t)blk[55] << 8);
        uint32_t scale_bits = (s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u);
        double d = (double)q4_f16_to_f32((uint16_t)scale_bits);
        uint32_t sc[4] = {s0, s1, s2, s3};
        double bsum[4] = {0.0, 0.0, 0.0, 0.0};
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
#if defined(Q4_USE_NEON)
            if (q4_sdot_enabled()) {
                int8x16_t g01 = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ1S_GRID[idxs[0]]),
                                            vld1_s8((const int8_t *)&Q4_IQ1S_GRID[idxs[1]]));
                int8x16_t g23 = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ1S_GRID[idxs[2]]),
                                            vld1_s8((const int8_t *)&Q4_IQ1S_GRID[idxs[3]]));
                uint64_t off = bi * 256u + ib * 32u;
                uint64_t si = (bi * 8u + ib) * 12u;
                int pat01 = ((delta[0] < 0) ? 1 : 0) | ((delta[1] < 0) ? 2 : 0);
                int pat23 = ((delta[2] < 0) ? 1 : 0) | ((delta[3] < 0) ? 2 : 0);
                for (int t = 0; t < 4; ++t) {
                    int8x16_t a01 = vld1q_s8(q8a[t] + off), a23 = vld1q_s8(q8a[t] + off + 16u);
                    int32x4_t s01 = vdotq_s32(vdupq_n_s32(0), g01, a01);
                    int32x4_t s23 = vdotq_s32(vdupq_n_s32(0), g23, a23);
                    int32_t v01 = vaddvq_s32(s01), v23 = vaddvq_s32(s23);
                    int32_t c01 = (int32_t)q8sum[t][si + 4u + (uint64_t)pat01];
                    int32_t c23 = (int32_t)q8sum[t][si + 8u + (uint64_t)pat23];
                    bsum[t] += dl[0] * ((double)v01 + (double)c01 * 0.125);
                    bsum[t] += dl[2] * ((double)v23 + (double)c23 * 0.125);
                }
            } else
#endif
            {
                for (uint32_t l = 0; l < 4u; ++l) {
                    const int8_t *g = (const int8_t *)&Q4_IQ1S_GRID[idxs[l]];
                    for (int t = 0; t < 4; ++t) {
                        int32_t lsum = q4_dot8_i8(g, q8a[t] + bi * 256u + ib * 32u + l * 8u);
                        int32_t bsv = (int32_t)q8sum[t][((bi * 8u + ib) * 12u) + l];
                        bsum[t] += dl[l] * ((double)lsum + (double)delta[l] * 0.125 * (double)bsv);
                    }
                }
            }
        }
        for (int t = 0; t < 4; ++t) sumf[t] += bsum[t] * (double)qda[t][bi];
    }
    for (int t = 0; t < 4; ++t) out[t] = (float)sumf[t];
}

Q4_DOT4_TARGET static void q4_dot4_iq1m_f32(const uint8_t *w, uint64_t row_off, uint64_t cols,
                         const int8_t *q8a[4], const float *qda[4], const int16_t *bsa[4],
                         float out[4]) {
    uint64_t per = (cols / 256u) * 8u * 12u;
    int16_t *buf = (int16_t *)malloc(4u * per * sizeof(int16_t));
    const int16_t *q8sum[4];
    for (int t = 0; t < 4; ++t) { q8sum[t] = buf + (uint64_t)t * per; q4_iq1m_sum8_fill(q8a[t], cols, buf + (uint64_t)t * per); }
    q4_dot4_iq1m_f32_sum(w, row_off, cols, q8a, qda, bsa, q8sum, out);
    free(buf);
}

Q4_DOT4_TARGET static void q4_dot4_iq1m(const uint8_t *w, uint64_t row_off, uint64_t cols,
                         const int8_t *q8a[4], const float *qda[4], const int16_t *bsa[4],
                         float out[4]) {
    uint64_t per = (cols / 256u) * 8u * 12u;
    int16_t *buf = (int16_t *)malloc(4u * per * sizeof(int16_t));
    const int16_t *q8sum[4];
    for (int t = 0; t < 4; ++t) { q8sum[t] = buf + (uint64_t)t * per; q4_iq1m_sum8_fill(q8a[t], cols, buf + (uint64_t)t * per); }
    q4_dot4_iq1m_sum(w, row_off, cols, q8a, qda, bsa, q8sum, out);
    free(buf);
}

Q4_DOT4_TARGET static void q4_dot4_iq2xxs(const uint8_t *w, uint64_t row_off, uint64_t cols,
                           const int8_t *q8a[4], const float *qda[4], const int16_t *bsa[4],
                           float out[4]) {
    (void)bsa;
    uint64_t blocks = cols / 256u;
    double sumf[4] = {0.0, 0.0, 0.0, 0.0};
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = w + row_off + bi * 66u;
        float d = q4_f16_to_f32(q4_ld16(blk));
        int32_t bsum[4] = {0, 0, 0, 0};
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            uint64_t qo = 2u + 8u * ib;
            uint32_t a0 = q4_ld32(blk + qo);
            uint32_t a1 = q4_ld32(blk + qo + 4u);
            int32_t ls = (int32_t)(2u * (a1 >> 28) + 1u);
            int32_t sumi[4];
#if defined(Q4_USE_NEON)
            if (q4_sdot_enabled()) {
                int8x8_t g0 = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XXS_GRID[(a0 & 0xFFu)])),
                                      vld1_s8(Q4_SIGN8[(a1 >> 0u) & 127u]));
                int8x8_t g1 = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XXS_GRID[((a0 >> 8) & 0xFFu)])),
                                      vld1_s8(Q4_SIGN8[(a1 >> 7u) & 127u]));
                int8x8_t g2 = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XXS_GRID[((a0 >> 16) & 0xFFu)])),
                                      vld1_s8(Q4_SIGN8[(a1 >> 14u) & 127u]));
                int8x8_t g3 = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XXS_GRID[((a0 >> 24) & 0xFFu)])),
                                      vld1_s8(Q4_SIGN8[(a1 >> 21u) & 127u]));
                int8x16_t g01 = vcombine_s8(g0, g1);
                int8x16_t g23 = vcombine_s8(g2, g3);
                uint64_t off = bi * 256u + ib * 32u;
                for (int t = 0; t < 4; ++t) {
                    int32x4_t sv = vdupq_n_s32(0);
                    sv = vdotq_s32(sv, g01, vld1q_s8(q8a[t] + off));
                    sv = vdotq_s32(sv, g23, vld1q_s8(q8a[t] + off + 16u));
                    sumi[t] = vaddvq_s32(sv);
                }
            } else {
                int32x4_t lv0 = vdupq_n_s32(0), lv1 = lv0, lv2 = lv0, lv3 = lv0;
                for (uint32_t l = 0; l < 4u; ++l) {
                    uint64_t idx = (uint64_t)((a0 >> (8u * l)) & 0xFFu);
                    uint32_t sidx = (a1 >> (7u * l)) & 127u;
                    const uint8_t *g = (const uint8_t *)&Q4_IQ2XXS_GRID[idx];
                    int8x8_t gv = vmul_s8(vreinterpret_s8_u8(vld1_u8(g)), vld1_s8(Q4_SIGN8[sidx]));
                    uint64_t off = bi * 256u + ib * 32u + l * 8u;
                    int16x8_t p0 = vmull_s8(gv, vld1_s8(q8a[0] + off));
                    int16x8_t p1 = vmull_s8(gv, vld1_s8(q8a[1] + off));
                    int16x8_t p2 = vmull_s8(gv, vld1_s8(q8a[2] + off));
                    int16x8_t p3 = vmull_s8(gv, vld1_s8(q8a[3] + off));
                    lv0 = vaddw_s16(lv0, vget_low_s16(p0)); lv0 = vaddw_s16(lv0, vget_high_s16(p0));
                    lv1 = vaddw_s16(lv1, vget_low_s16(p1)); lv1 = vaddw_s16(lv1, vget_high_s16(p1));
                    lv2 = vaddw_s16(lv2, vget_low_s16(p2)); lv2 = vaddw_s16(lv2, vget_high_s16(p2));
                    lv3 = vaddw_s16(lv3, vget_low_s16(p3)); lv3 = vaddw_s16(lv3, vget_high_s16(p3));
                }
                sumi[0] = vaddvq_s32(lv0); sumi[1] = vaddvq_s32(lv1);
                sumi[2] = vaddvq_s32(lv2); sumi[3] = vaddvq_s32(lv3);
            }
#else
            for (int t = 0; t < 4; ++t) sumi[t] = 0;
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t idx = (uint64_t)((a0 >> (8u * l)) & 0xFFu);
                uint32_t sidx = (a1 >> (7u * l)) & 127u;
                const uint8_t *g = (const uint8_t *)&Q4_IQ2XXS_GRID[idx];
                const int8_t *sgn = Q4_SIGN8[sidx];
                for (int t = 0; t < 4; ++t) {
                    sumi[t] += q4_dot8_i8_sign(g, q8a[t] + bi * 256u + ib * 32u + l * 8u, sgn);
                }
            }
#endif
            for (int t = 0; t < 4; ++t) bsum[t] += sumi[t] * ls;
        }
        for (int t = 0; t < 4; ++t) sumf[t] += (double)d * (double)qda[t][bi] * (double)(float)bsum[t];
    }
    for (int t = 0; t < 4; ++t) out[t] = 0.125f * (float)sumf[t];
}


Q4_DOT4_TARGET static void q4_dot4_iq2xxs_wide(const uint8_t *w, uint64_t row_off, uint64_t cols,
                           const int8_t *q8a[4], const float *qda[4], const int16_t *bsa[4],
                           float out[4]) {
    (void)bsa;
    uint64_t blocks = cols / 256u;
    double sumf[4] = {0.0, 0.0, 0.0, 0.0};
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = w + row_off + bi * 66u;
        float d = q4_f16_to_f32(q4_ld16(blk));
        int32_t bsum[4] = {0, 0, 0, 0};
        uint64_t pay[8];
        for (uint32_t ib = 0; ib < 8u; ++ib) pay[ib] = q4_ld64(blk + 2u + 8u * ib);
#if defined(Q4_USE_NEON)
        int8x16_t gv01[8], gv23[8];
        int32_t lsv[8];
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            uint32_t a0 = (uint32_t)pay[ib];
            uint32_t a1 = (uint32_t)(pay[ib] >> 32);
            lsv[ib] = (int32_t)(2u * (a1 >> 28) + 1u);
            int8x8_t g0 = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XXS_GRID[(a0 >> 0u) & 0xFFu])),
                                  vld1_s8(Q4_SIGN8[(a1 >> 0u) & 127u]));
            int8x8_t g1 = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XXS_GRID[(a0 >> 8u) & 0xFFu])),
                                  vld1_s8(Q4_SIGN8[(a1 >> 7u) & 127u]));
            int8x8_t g2 = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XXS_GRID[(a0 >> 16u) & 0xFFu])),
                                  vld1_s8(Q4_SIGN8[(a1 >> 14u) & 127u]));
            int8x8_t g3 = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XXS_GRID[(a0 >> 24u) & 0xFFu])),
                                  vld1_s8(Q4_SIGN8[(a1 >> 21u) & 127u]));
            gv01[ib] = vcombine_s8(g0, g1);
            gv23[ib] = vcombine_s8(g2, g3);
        }
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            int32_t sumi[4];
            int8x16_t g01 = gv01[ib];
            int8x16_t g23 = gv23[ib];
            if (q4_sdot_enabled()) {
                uint64_t off = bi * 256u + ib * 32u;
                for (int t = 0; t < 4; ++t) {
                    int32x4_t sv = vdupq_n_s32(0);
                    sv = vdotq_s32(sv, g01, vld1q_s8(q8a[t] + off));
                    sv = vdotq_s32(sv, g23, vld1q_s8(q8a[t] + off + 16u));
                    sumi[t] = vaddvq_s32(sv);
                }
            } else {
                int8x8_t g8[4] = {vget_low_s8(g01), vget_high_s8(g01), vget_low_s8(g23), vget_high_s8(g23)};
                int32x4_t lv0 = vdupq_n_s32(0), lv1 = lv0, lv2 = lv0, lv3 = lv0;
                for (uint32_t l = 0; l < 4u; ++l) {
                    uint64_t off = bi * 256u + ib * 32u + l * 8u;
                    int16x8_t p0 = vmull_s8(g8[l], vld1_s8(q8a[0] + off));
                    int16x8_t p1 = vmull_s8(g8[l], vld1_s8(q8a[1] + off));
                    int16x8_t p2 = vmull_s8(g8[l], vld1_s8(q8a[2] + off));
                    int16x8_t p3 = vmull_s8(g8[l], vld1_s8(q8a[3] + off));
                    lv0 = vaddw_s16(lv0, vget_low_s16(p0)); lv0 = vaddw_s16(lv0, vget_high_s16(p0));
                    lv1 = vaddw_s16(lv1, vget_low_s16(p1)); lv1 = vaddw_s16(lv1, vget_high_s16(p1));
                    lv2 = vaddw_s16(lv2, vget_low_s16(p2)); lv2 = vaddw_s16(lv2, vget_high_s16(p2));
                    lv3 = vaddw_s16(lv3, vget_low_s16(p3)); lv3 = vaddw_s16(lv3, vget_high_s16(p3));
                }
                sumi[0] = vaddvq_s32(lv0); sumi[1] = vaddvq_s32(lv1);
                sumi[2] = vaddvq_s32(lv2); sumi[3] = vaddvq_s32(lv3);
            }
            for (int t = 0; t < 4; ++t) bsum[t] += sumi[t] * lsv[ib];
        }
#else
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            uint32_t a0 = (uint32_t)pay[ib];
            uint32_t a1 = (uint32_t)(pay[ib] >> 32);
            int32_t ls = (int32_t)(2u * (a1 >> 28) + 1u);
            int32_t sumi[4] = {0, 0, 0, 0};
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t idx = (uint64_t)((a0 >> (8u * l)) & 0xFFu);
                uint32_t sidx = (a1 >> (7u * l)) & 127u;
                const uint8_t *g = (const uint8_t *)&Q4_IQ2XXS_GRID[idx];
                const int8_t *sgn = Q4_SIGN8[sidx];
                for (int t = 0; t < 4; ++t) sumi[t] += q4_dot8_i8_sign(g, q8a[t] + bi * 256u + ib * 32u + l * 8u, sgn);
            }
            for (int t = 0; t < 4; ++t) bsum[t] += sumi[t] * ls;
        }
#endif
        for (int t = 0; t < 4; ++t) sumf[t] += (double)d * (double)qda[t][bi] * (double)(float)bsum[t];
    }
    for (int t = 0; t < 4; ++t) out[t] = 0.125f * (float)sumf[t];
}

Q4_DOT4_TARGET static void q4_dot4_iq1s_wide(const uint8_t *w, uint64_t row_off, uint64_t cols,
                         const int8_t *q8a[4], const float *qda[4], const int16_t *bsa[4],
                         float out[4]) {
    uint64_t blocks = cols / 256u;
    double sumf[4] = {0.0, 0.0, 0.0, 0.0};
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = w + row_off + bi * 50u;
        float d = q4_f16_to_f32(q4_ld16(blk));
        uint64_t qsw[4];
        for (uint32_t i = 0; i < 4u; ++i) qsw[i] = q4_ld64(blk + 2u + 8u * i);
        uint64_t qhw[2];
        qhw[0] = q4_ld64(blk + 34u);
        qhw[1] = q4_ld64(blk + 42u);
        int32_t sumi[4] = {0, 0, 0, 0};
        int32_t sumi1[4] = {0, 0, 0, 0};
#if defined(Q4_USE_NEON)
        int8x16_t gv01[8], gv23[8];
        int32_t lsv[8], deltav[8];
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            uint32_t q4 = (uint32_t)(qsw[ib / 2u] >> (32u * (ib % 2u)));
            uint32_t qh = (uint32_t)(qhw[ib / 4u] >> (16u * (ib % 4u))) & 0xFFFFu;
            lsv[ib] = (int32_t)(2u * ((qh >> 12) & 7u) + 1u);
            deltav[ib] = (qh & 0x8000u) ? -1 : 1;
            uint64_t i0 = (uint64_t)((q4 & 0xFFu) | (((qh >> 0u) & 7u) << 8));
            uint64_t i1 = (uint64_t)(((q4 >> 8) & 0xFFu) | (((qh >> 3u) & 7u) << 8));
            uint64_t i2 = (uint64_t)(((q4 >> 16) & 0xFFu) | (((qh >> 6u) & 7u) << 8));
            uint64_t i3 = (uint64_t)(((q4 >> 24) & 0xFFu) | (((qh >> 9u) & 7u) << 8));
            gv01[ib] = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ1S_GRID[i0]),
                                   vld1_s8((const int8_t *)&Q4_IQ1S_GRID[i1]));
            gv23[ib] = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ1S_GRID[i2]),
                                   vld1_s8((const int8_t *)&Q4_IQ1S_GRID[i3]));
        }
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            int32_t lsum[4];
            int8x16_t g01 = gv01[ib];
            int8x16_t g23 = gv23[ib];
            if (q4_sdot_enabled()) {
                uint64_t off = bi * 256u + ib * 32u;
                for (int t = 0; t < 4; ++t) {
                    int32x4_t sv = vdupq_n_s32(0);
                    sv = vdotq_s32(sv, g01, vld1q_s8(q8a[t] + off));
                    sv = vdotq_s32(sv, g23, vld1q_s8(q8a[t] + off + 16u));
                    lsum[t] = vaddvq_s32(sv);
                }
            } else {
                int8x8_t g8[4] = {vget_low_s8(g01), vget_high_s8(g01), vget_low_s8(g23), vget_high_s8(g23)};
                int16x8_t lv0 = vdupq_n_s16(0), lv1 = lv0, lv2 = lv0, lv3 = lv0;
                for (uint32_t l = 0; l < 4u; ++l) {
                    uint64_t off = bi * 256u + ib * 32u + l * 8u;
                    lv0 = vaddq_s16(lv0, vmull_s8(g8[l], vld1_s8(q8a[0] + off)));
                    lv1 = vaddq_s16(lv1, vmull_s8(g8[l], vld1_s8(q8a[1] + off)));
                    lv2 = vaddq_s16(lv2, vmull_s8(g8[l], vld1_s8(q8a[2] + off)));
                    lv3 = vaddq_s16(lv3, vmull_s8(g8[l], vld1_s8(q8a[3] + off)));
                }
                lsum[0] = vaddlvq_s16(lv0); lsum[1] = vaddlvq_s16(lv1);
                lsum[2] = vaddlvq_s16(lv2); lsum[3] = vaddlvq_s16(lv3);
            }
            int32_t bsv[4];
            for (int t = 0; t < 4; ++t) bsv[t] = (int32_t)bsa[t][bi * 16u + 2u * ib] + (int32_t)bsa[t][bi * 16u + 2u * ib + 1u];
            for (int t = 0; t < 4; ++t) {
                sumi[t] += lsv[ib] * lsum[t];
                sumi1[t] += lsv[ib] * deltav[ib] * bsv[t];
            }
        }
#else
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            uint32_t q4 = (uint32_t)(qsw[ib / 2u] >> (32u * (ib % 2u)));
            uint32_t qh = (uint32_t)(qhw[ib / 4u] >> (16u * (ib % 4u))) & 0xFFFFu;
            int32_t ls = (int32_t)(2u * ((qh >> 12) & 7u) + 1u);
            int32_t delta = (qh & 0x8000u) ? -1 : 1;
            uint64_t idxs[4];
            idxs[0] = (uint64_t)((q4 & 0xFFu) | (((qh >> 0u) & 7u) << 8));
            idxs[1] = (uint64_t)(((q4 >> 8) & 0xFFu) | (((qh >> 3u) & 7u) << 8));
            idxs[2] = (uint64_t)(((q4 >> 16) & 0xFFu) | (((qh >> 6u) & 7u) << 8));
            idxs[3] = (uint64_t)(((q4 >> 24) & 0xFFu) | (((qh >> 9u) & 7u) << 8));
            int32_t lsum[4] = {0, 0, 0, 0};
            for (uint32_t l = 0; l < 4u; ++l) {
                const int8_t *g = (const int8_t *)&Q4_IQ1S_GRID[idxs[l]];
                for (int t = 0; t < 4; ++t) lsum[t] += q4_dot8_i8(g, q8a[t] + bi * 256u + ib * 32u + l * 8u);
            }
            int32_t bsv[4];
            for (int t = 0; t < 4; ++t) bsv[t] = (int32_t)bsa[t][bi * 16u + 2u * ib] + (int32_t)bsa[t][bi * 16u + 2u * ib + 1u];
            for (int t = 0; t < 4; ++t) {
                sumi[t] += ls * lsum[t];
                sumi1[t] += ls * delta * bsv[t];
            }
        }
#endif
        for (int t = 0; t < 4; ++t) {
            float bracket = (float)sumi[t] + 0.125f * (float)sumi1[t];
            sumf[t] += (double)d * (double)qda[t][bi] * (double)bracket;
        }
    }
    for (int t = 0; t < 4; ++t) out[t] = (float)sumf[t];
}

Q4_DOT4_TARGET static void q4_dot4_iq2xs_f32(const uint8_t *w, uint64_t row_off, uint64_t cols,
                          const int8_t *q8a[4], const float *qda[4], const int16_t *bsa[4],
                          float out[4]) {
    (void)bsa;
    uint64_t blocks = cols / 256u;
    double sumf[4] = {0.0, 0.0, 0.0, 0.0};
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = w + row_off + bi * 74u;
        float d = q4_f16_to_f32(q4_ld16(blk));
        float bsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
            uint32_t sc = blk[66u + ib32];
            float db0f = d * (0.5f + (float)(sc & 0x0fu)) * 0.25f;
            float db1f = d * (0.5f + (float)(sc >> 4)) * 0.25f;
            float db0 = db0f;
            float db1 = db1f;
#if defined(Q4_USE_NEON)
            if (q4_sdot_enabled()) {
                uint32_t qob = 2u + 8u * ib32;
                int8x8_t g0, g1, g2, g3;
                {
                    uint32_t qv = (uint32_t)blk[qob] | ((uint32_t)blk[qob + 1u] << 8);
                    g0 = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XS_GRID[qv & 511u])), vld1_s8(Q4_SIGN8[qv >> 9]));
                    qv = (uint32_t)blk[qob + 2u] | ((uint32_t)blk[qob + 3u] << 8);
                    g1 = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XS_GRID[qv & 511u])), vld1_s8(Q4_SIGN8[qv >> 9]));
                    qv = (uint32_t)blk[qob + 4u] | ((uint32_t)blk[qob + 5u] << 8);
                    g2 = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XS_GRID[qv & 511u])), vld1_s8(Q4_SIGN8[qv >> 9]));
                    qv = (uint32_t)blk[qob + 6u] | ((uint32_t)blk[qob + 7u] << 8);
                    g3 = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XS_GRID[qv & 511u])), vld1_s8(Q4_SIGN8[qv >> 9]));
                }
                int8x16_t g01 = vcombine_s8(g0, g1);
                int8x16_t g23 = vcombine_s8(g2, g3);
                uint64_t off = bi * 256u + ib32 * 32u;
                for (int t = 0; t < 4; ++t) {
                    int32x4_t s01 = vdupq_n_s32(0), s23 = vdupq_n_s32(0);
                    s01 = vdotq_s32(s01, g01, vld1q_s8(q8a[t] + off));
                    s23 = vdotq_s32(s23, g23, vld1q_s8(q8a[t] + off + 16u));
                    bsum[t] += db0 * (float)vaddvq_s32(s01) + db1 * (float)vaddvq_s32(s23);
                }
            } else {
                int32x4_t la0 = vdupq_n_s32(0), la1 = la0, la2 = la0, la3 = la0;
                int32x4_t lb0 = la0, lb1 = la0, lb2 = la0, lb3 = la0;
                for (uint32_t l = 0; l < 4u; ++l) {
                    uint64_t qo = 2u + 2u * (4u * ib32 + l);
                    uint32_t qv = (uint32_t)blk[qo] | ((uint32_t)blk[qo + 1u] << 8);
                    uint64_t idx = (uint64_t)(qv & 511u);
                    uint32_t sidx = qv >> 9;
                    int8x8_t gv = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XS_GRID[idx])), vld1_s8(Q4_SIGN8[sidx]));
                    uint64_t off = bi * 256u + ib32 * 32u + l * 8u;
                    int16x8_t p0 = vmull_s8(gv, vld1_s8(q8a[0] + off));
                    int16x8_t p1 = vmull_s8(gv, vld1_s8(q8a[1] + off));
                    int16x8_t p2 = vmull_s8(gv, vld1_s8(q8a[2] + off));
                    int16x8_t p3 = vmull_s8(gv, vld1_s8(q8a[3] + off));
                    if (l < 2u) {
                        la0 = vaddw_s16(la0, vget_low_s16(p0)); la0 = vaddw_s16(la0, vget_high_s16(p0));
                        la1 = vaddw_s16(la1, vget_low_s16(p1)); la1 = vaddw_s16(la1, vget_high_s16(p1));
                        la2 = vaddw_s16(la2, vget_low_s16(p2)); la2 = vaddw_s16(la2, vget_high_s16(p2));
                        la3 = vaddw_s16(la3, vget_low_s16(p3)); la3 = vaddw_s16(la3, vget_high_s16(p3));
                    } else {
                        lb0 = vaddw_s16(lb0, vget_low_s16(p0)); lb0 = vaddw_s16(lb0, vget_high_s16(p0));
                        lb1 = vaddw_s16(lb1, vget_low_s16(p1)); lb1 = vaddw_s16(lb1, vget_high_s16(p1));
                        lb2 = vaddw_s16(lb2, vget_low_s16(p2)); lb2 = vaddw_s16(lb2, vget_high_s16(p2));
                        lb3 = vaddw_s16(lb3, vget_low_s16(p3)); lb3 = vaddw_s16(lb3, vget_high_s16(p3));
                    }
                }
                bsum[0] += db0 * (double)vaddvq_s32(la0) + db1 * (double)vaddvq_s32(lb0);
                bsum[1] += db0 * (double)vaddvq_s32(la1) + db1 * (double)vaddvq_s32(lb1);
                bsum[2] += db0 * (double)vaddvq_s32(la2) + db1 * (double)vaddvq_s32(lb2);
                bsum[3] += db0 * (double)vaddvq_s32(la3) + db1 * (double)vaddvq_s32(lb3);
            }
#else
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t qo = 2u + 2u * (4u * ib32 + l);
                uint32_t qv = (uint32_t)blk[qo] | ((uint32_t)blk[qo + 1u] << 8);
                uint64_t idx = (uint64_t)(qv & 511u);
                uint32_t sidx = qv >> 9;
                const uint8_t *g = (const uint8_t *)&Q4_IQ2XS_GRID[idx];
                const int8_t *sgn = Q4_SIGN8[sidx];
                double db = (l < 2u) ? db0 : db1;
                for (int t = 0; t < 4; ++t) {
                    int32_t lsum = q4_dot8_i8_sign(g, q8a[t] + bi * 256u + ib32 * 32u + l * 8u, sgn);
                    bsum[t] += db * (float)lsum;
                }
            }
#endif
        }
        for (int t = 0; t < 4; ++t) sumf[t] += (double)bsum[t] * (double)qda[t][bi];
    }
    for (int t = 0; t < 4; ++t) out[t] = (float)sumf[t];
}


Q4_DOT4_TARGET static void q4_dot4_iq2xs(const uint8_t *w, uint64_t row_off, uint64_t cols,
                          const int8_t *q8a[4], const float *qda[4], const int16_t *bsa[4],
                          float out[4]) {
    (void)bsa;
    uint64_t blocks = cols / 256u;
    double sumf[4] = {0.0, 0.0, 0.0, 0.0};
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = w + row_off + bi * 74u;
        float d = q4_f16_to_f32(q4_ld16(blk));
        double bsum[4] = {0.0, 0.0, 0.0, 0.0};
        for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
            uint32_t sc = blk[66u + ib32];
            float db0f = d * (0.5f + (float)(sc & 0x0fu)) * 0.25f;
            float db1f = d * (0.5f + (float)(sc >> 4)) * 0.25f;
            double db0 = (double)db0f;
            double db1 = (double)db1f;
#if defined(Q4_USE_NEON)
            if (q4_sdot_enabled()) {
                uint32_t qob = 2u + 8u * ib32;
                int8x8_t g0, g1, g2, g3;
                {
                    uint32_t qv = (uint32_t)blk[qob] | ((uint32_t)blk[qob + 1u] << 8);
                    g0 = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XS_GRID[qv & 511u])), vld1_s8(Q4_SIGN8[qv >> 9]));
                    qv = (uint32_t)blk[qob + 2u] | ((uint32_t)blk[qob + 3u] << 8);
                    g1 = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XS_GRID[qv & 511u])), vld1_s8(Q4_SIGN8[qv >> 9]));
                    qv = (uint32_t)blk[qob + 4u] | ((uint32_t)blk[qob + 5u] << 8);
                    g2 = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XS_GRID[qv & 511u])), vld1_s8(Q4_SIGN8[qv >> 9]));
                    qv = (uint32_t)blk[qob + 6u] | ((uint32_t)blk[qob + 7u] << 8);
                    g3 = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XS_GRID[qv & 511u])), vld1_s8(Q4_SIGN8[qv >> 9]));
                }
                int8x16_t g01 = vcombine_s8(g0, g1);
                int8x16_t g23 = vcombine_s8(g2, g3);
                uint64_t off = bi * 256u + ib32 * 32u;
                for (int t = 0; t < 4; ++t) {
                    int32x4_t s01 = vdupq_n_s32(0), s23 = vdupq_n_s32(0);
                    s01 = vdotq_s32(s01, g01, vld1q_s8(q8a[t] + off));
                    s23 = vdotq_s32(s23, g23, vld1q_s8(q8a[t] + off + 16u));
                    bsum[t] += db0 * (double)vaddvq_s32(s01) + db1 * (double)vaddvq_s32(s23);
                }
            } else {
                int32x4_t la0 = vdupq_n_s32(0), la1 = la0, la2 = la0, la3 = la0;
                int32x4_t lb0 = la0, lb1 = la0, lb2 = la0, lb3 = la0;
                for (uint32_t l = 0; l < 4u; ++l) {
                    uint64_t qo = 2u + 2u * (4u * ib32 + l);
                    uint32_t qv = (uint32_t)blk[qo] | ((uint32_t)blk[qo + 1u] << 8);
                    uint64_t idx = (uint64_t)(qv & 511u);
                    uint32_t sidx = qv >> 9;
                    int8x8_t gv = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XS_GRID[idx])), vld1_s8(Q4_SIGN8[sidx]));
                    uint64_t off = bi * 256u + ib32 * 32u + l * 8u;
                    int16x8_t p0 = vmull_s8(gv, vld1_s8(q8a[0] + off));
                    int16x8_t p1 = vmull_s8(gv, vld1_s8(q8a[1] + off));
                    int16x8_t p2 = vmull_s8(gv, vld1_s8(q8a[2] + off));
                    int16x8_t p3 = vmull_s8(gv, vld1_s8(q8a[3] + off));
                    if (l < 2u) {
                        la0 = vaddw_s16(la0, vget_low_s16(p0)); la0 = vaddw_s16(la0, vget_high_s16(p0));
                        la1 = vaddw_s16(la1, vget_low_s16(p1)); la1 = vaddw_s16(la1, vget_high_s16(p1));
                        la2 = vaddw_s16(la2, vget_low_s16(p2)); la2 = vaddw_s16(la2, vget_high_s16(p2));
                        la3 = vaddw_s16(la3, vget_low_s16(p3)); la3 = vaddw_s16(la3, vget_high_s16(p3));
                    } else {
                        lb0 = vaddw_s16(lb0, vget_low_s16(p0)); lb0 = vaddw_s16(lb0, vget_high_s16(p0));
                        lb1 = vaddw_s16(lb1, vget_low_s16(p1)); lb1 = vaddw_s16(lb1, vget_high_s16(p1));
                        lb2 = vaddw_s16(lb2, vget_low_s16(p2)); lb2 = vaddw_s16(lb2, vget_high_s16(p2));
                        lb3 = vaddw_s16(lb3, vget_low_s16(p3)); lb3 = vaddw_s16(lb3, vget_high_s16(p3));
                    }
                }
                bsum[0] += db0 * (double)vaddvq_s32(la0) + db1 * (double)vaddvq_s32(lb0);
                bsum[1] += db0 * (double)vaddvq_s32(la1) + db1 * (double)vaddvq_s32(lb1);
                bsum[2] += db0 * (double)vaddvq_s32(la2) + db1 * (double)vaddvq_s32(lb2);
                bsum[3] += db0 * (double)vaddvq_s32(la3) + db1 * (double)vaddvq_s32(lb3);
            }
#else
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t qo = 2u + 2u * (4u * ib32 + l);
                uint32_t qv = (uint32_t)blk[qo] | ((uint32_t)blk[qo + 1u] << 8);
                uint64_t idx = (uint64_t)(qv & 511u);
                uint32_t sidx = qv >> 9;
                const uint8_t *g = (const uint8_t *)&Q4_IQ2XS_GRID[idx];
                const int8_t *sgn = Q4_SIGN8[sidx];
                double db = (l < 2u) ? db0 : db1;
                for (int t = 0; t < 4; ++t) {
                    int32_t lsum = q4_dot8_i8_sign(g, q8a[t] + bi * 256u + ib32 * 32u + l * 8u, sgn);
                    bsum[t] += db * (double)lsum;
                }
            }
#endif
        }
        for (int t = 0; t < 4; ++t) sumf[t] += bsum[t] * (double)qda[t][bi];
    }
    for (int t = 0; t < 4; ++t) out[t] = (float)sumf[t];
}

static int q4_moe_dot8_enabled(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *ev = getenv("Q4_MOE_DOT8");
        mode = (ev && ev[0] == '1') ? 1 : 0;
    }
    return mode;
}

static void q4_dot8_iq1s(const uint8_t *w, uint64_t row_off, uint64_t cols,
                         const int8_t *q8a[8], const float *qda[8], const int16_t *bsa[8],
                         float out[8]) {
    uint64_t blocks = cols / 256u;
    double sumf[8] = {0};
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = w + row_off + bi * 50u;
        float d = q4_f16_to_f32(q4_ld16(blk));
        int32_t sumi[8] = {0}, sumi1[8] = {0};
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            uint32_t qh = (uint32_t)q4_ld16(blk + 34u + 2u * ib);
            int32_t ls = (int32_t)(2u * ((qh >> 12) & 7u) + 1u);
            int32_t delta = (qh & 0x8000u) ? -1 : 1;
            uint32_t q4 = q4_ld32(blk + 2u + 4u * ib);
            int32_t lsum[8];
#if defined(Q4_USE_NEON)
            int16x8_t lv0 = vdupq_n_s16(0), lv1 = lv0, lv2 = lv0, lv3 = lv0;
            int16x8_t lv4 = lv0, lv5 = lv0, lv6 = lv0, lv7 = lv0;
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t idx = (uint64_t)(((q4 >> (8u * l)) & 0xFFu) | (((qh >> (3u * l)) & 7u) << 8));
                int8x8_t gv = vld1_s8((const int8_t *)&Q4_IQ1S_GRID[idx]);
                uint64_t off = bi * 256u + ib * 32u + l * 8u;
                lv0 = vaddq_s16(lv0, vmull_s8(gv, vld1_s8(q8a[0] + off)));
                lv1 = vaddq_s16(lv1, vmull_s8(gv, vld1_s8(q8a[1] + off)));
                lv2 = vaddq_s16(lv2, vmull_s8(gv, vld1_s8(q8a[2] + off)));
                lv3 = vaddq_s16(lv3, vmull_s8(gv, vld1_s8(q8a[3] + off)));
                lv4 = vaddq_s16(lv4, vmull_s8(gv, vld1_s8(q8a[4] + off)));
                lv5 = vaddq_s16(lv5, vmull_s8(gv, vld1_s8(q8a[5] + off)));
                lv6 = vaddq_s16(lv6, vmull_s8(gv, vld1_s8(q8a[6] + off)));
                lv7 = vaddq_s16(lv7, vmull_s8(gv, vld1_s8(q8a[7] + off)));
            }
            lsum[0] = vaddlvq_s16(lv0); lsum[1] = vaddlvq_s16(lv1);
            lsum[2] = vaddlvq_s16(lv2); lsum[3] = vaddlvq_s16(lv3);
            lsum[4] = vaddlvq_s16(lv4); lsum[5] = vaddlvq_s16(lv5);
            lsum[6] = vaddlvq_s16(lv6); lsum[7] = vaddlvq_s16(lv7);
#else
            for (int t = 0; t < 8; ++t) lsum[t] = 0;
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t idx = (uint64_t)(((q4 >> (8u * l)) & 0xFFu) | (((qh >> (3u * l)) & 7u) << 8));
                const int8_t *g = (const int8_t *)&Q4_IQ1S_GRID[idx];
                for (int t = 0; t < 8; ++t) lsum[t] += q4_dot8_i8(g, q8a[t] + bi * 256u + ib * 32u + l * 8u);
            }
#endif
            int32_t bsv[8];
            for (int t = 0; t < 8; ++t) bsv[t] = (int32_t)bsa[t][bi * 16u + 2u * ib] + (int32_t)bsa[t][bi * 16u + 2u * ib + 1u];
            for (int t = 0; t < 8; ++t) {
                sumi[t] += ls * lsum[t];
                sumi1[t] += ls * delta * bsv[t];
            }
        }
        for (int t = 0; t < 8; ++t) {
            float bracket = (float)sumi[t] + 0.125f * (float)sumi1[t];
            sumf[t] += (double)d * (double)qda[t][bi] * (double)bracket;
        }
    }
    for (int t = 0; t < 8; ++t) out[t] = (float)sumf[t];
}

static void q4_dot8_iq1m(const uint8_t *w, uint64_t row_off, uint64_t cols,
                         const int8_t *q8a[8], const float *qda[8], const int16_t *bsa[8],
                         float out[8]) {
    uint64_t blocks = cols / 256u;
    double sumf[8] = {0};
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = w + row_off + bi * 56u;
        uint32_t s0 = (uint32_t)blk[48] | ((uint32_t)blk[49] << 8);
        uint32_t s1 = (uint32_t)blk[50] | ((uint32_t)blk[51] << 8);
        uint32_t s2 = (uint32_t)blk[52] | ((uint32_t)blk[53] << 8);
        uint32_t s3 = (uint32_t)blk[54] | ((uint32_t)blk[55] << 8);
        uint32_t scale_bits = (s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u);
        double d = (double)q4_f16_to_f32((uint16_t)scale_bits);
        uint32_t sc[4] = {s0, s1, s2, s3};
        double bsum[8] = {0};
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            uint32_t s16 = sc[ib / 2u];
            uint32_t sh = 6u * (ib % 2u);
            double dl1 = (double)((float)d * (float)(int32_t)(2u * ((s16 >> sh) & 7u) + 1u));
            double dl2 = (double)((float)d * (float)(int32_t)(2u * ((s16 >> (sh + 3u)) & 7u) + 1u));
            uint64_t qob = 4u * ib, qhb = 2u * ib;
            uint32_t qh0 = blk[32u + qhb], qh1 = blk[32u + qhb + 1u];
            uint64_t idxs[4] = {
                (uint64_t)(blk[qob] | ((qh0 << 8) & 0x700u)),
                (uint64_t)(blk[qob + 1u] | ((qh0 << 4) & 0x700u)),
                (uint64_t)(blk[qob + 2u] | ((qh1 << 8) & 0x700u)),
                (uint64_t)(blk[qob + 3u] | ((qh1 << 4) & 0x700u))
            };
            double dl[4] = {dl1, dl1, dl2, dl2};
            int32_t delta[4] = {
                (qh0 & 8u) ? -1 : 1, (qh0 & 0x80u) ? -1 : 1,
                (qh1 & 8u) ? -1 : 1, (qh1 & 0x80u) ? -1 : 1
            };
            int32_t bsv[8];
            for (int t = 0; t < 8; ++t) bsv[t] = (int32_t)bsa[t][bi * 16u + 2u * ib] + (int32_t)bsa[t][bi * 16u + 2u * ib + 1u];
            for (uint32_t l = 0; l < 4u; ++l) {
                const int8_t *g = (const int8_t *)&Q4_IQ1S_GRID[idxs[l]];
                for (int t = 0; t < 8; ++t) {
                    int32_t lsum = q4_dot8_i8(g, q8a[t] + bi * 256u + ib * 32u + l * 8u);
                    bsum[t] += dl[l] * ((double)lsum + (double)delta[l] * 0.125 * (double)bsv[t]);
                }
            }
        }
        for (int t = 0; t < 8; ++t) sumf[t] += bsum[t] * (double)qda[t][bi];
    }
    for (int t = 0; t < 8; ++t) out[t] = (float)sumf[t];
}

static void q4_dot8_iq2xxs(const uint8_t *w, uint64_t row_off, uint64_t cols,
                           const int8_t *q8a[8], const float *qda[8], const int16_t *bsa[8],
                           float out[8]) {
    (void)bsa;
    uint64_t blocks = cols / 256u;
    double sumf[8] = {0};
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = w + row_off + bi * 66u;
        float d = q4_f16_to_f32(q4_ld16(blk));
        int32_t bsum[8] = {0};
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            uint64_t qo = 2u + 8u * ib;
            uint32_t a0 = q4_ld32(blk + qo), a1 = q4_ld32(blk + qo + 4u);
            int32_t ls = (int32_t)(2u * (a1 >> 28) + 1u);
            int32_t sumi[8];
#if defined(Q4_USE_NEON)
            int32x4_t lv0 = vdupq_n_s32(0), lv1 = lv0, lv2 = lv0, lv3 = lv0;
            int32x4_t lv4 = lv0, lv5 = lv0, lv6 = lv0, lv7 = lv0;
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t idx = (uint64_t)((a0 >> (8u * l)) & 0xFFu);
                uint32_t sidx = (a1 >> (7u * l)) & 127u;
                int8x8_t gv = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XXS_GRID[idx])), vld1_s8(Q4_SIGN8[sidx]));
                uint64_t off = bi * 256u + ib * 32u + l * 8u;
                int16x8_t p;
                p = vmull_s8(gv, vld1_s8(q8a[0] + off)); lv0 = vaddw_s16(lv0, vget_low_s16(p)); lv0 = vaddw_s16(lv0, vget_high_s16(p));
                p = vmull_s8(gv, vld1_s8(q8a[1] + off)); lv1 = vaddw_s16(lv1, vget_low_s16(p)); lv1 = vaddw_s16(lv1, vget_high_s16(p));
                p = vmull_s8(gv, vld1_s8(q8a[2] + off)); lv2 = vaddw_s16(lv2, vget_low_s16(p)); lv2 = vaddw_s16(lv2, vget_high_s16(p));
                p = vmull_s8(gv, vld1_s8(q8a[3] + off)); lv3 = vaddw_s16(lv3, vget_low_s16(p)); lv3 = vaddw_s16(lv3, vget_high_s16(p));
                p = vmull_s8(gv, vld1_s8(q8a[4] + off)); lv4 = vaddw_s16(lv4, vget_low_s16(p)); lv4 = vaddw_s16(lv4, vget_high_s16(p));
                p = vmull_s8(gv, vld1_s8(q8a[5] + off)); lv5 = vaddw_s16(lv5, vget_low_s16(p)); lv5 = vaddw_s16(lv5, vget_high_s16(p));
                p = vmull_s8(gv, vld1_s8(q8a[6] + off)); lv6 = vaddw_s16(lv6, vget_low_s16(p)); lv6 = vaddw_s16(lv6, vget_high_s16(p));
                p = vmull_s8(gv, vld1_s8(q8a[7] + off)); lv7 = vaddw_s16(lv7, vget_low_s16(p)); lv7 = vaddw_s16(lv7, vget_high_s16(p));
            }
            sumi[0] = vaddvq_s32(lv0); sumi[1] = vaddvq_s32(lv1);
            sumi[2] = vaddvq_s32(lv2); sumi[3] = vaddvq_s32(lv3);
            sumi[4] = vaddvq_s32(lv4); sumi[5] = vaddvq_s32(lv5);
            sumi[6] = vaddvq_s32(lv6); sumi[7] = vaddvq_s32(lv7);
#else
            for (int t = 0; t < 8; ++t) sumi[t] = 0;
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t idx = (uint64_t)((a0 >> (8u * l)) & 0xFFu);
                uint32_t sidx = (a1 >> (7u * l)) & 127u;
                const uint8_t *g = (const uint8_t *)&Q4_IQ2XXS_GRID[idx];
                const int8_t *sgn = Q4_SIGN8[sidx];
                for (int t = 0; t < 8; ++t) sumi[t] += q4_dot8_i8_sign(g, q8a[t] + bi * 256u + ib * 32u + l * 8u, sgn);
            }
#endif
            for (int t = 0; t < 8; ++t) bsum[t] += sumi[t] * ls;
        }
        for (int t = 0; t < 8; ++t) sumf[t] += (double)d * (double)qda[t][bi] * (double)(float)bsum[t];
    }
    for (int t = 0; t < 8; ++t) out[t] = 0.125f * (float)sumf[t];
}

static void q4_dot8_iq2xs(const uint8_t *w, uint64_t row_off, uint64_t cols,
                          const int8_t *q8a[8], const float *qda[8], const int16_t *bsa[8],
                          float out[8]) {
    (void)bsa;
    uint64_t blocks = cols / 256u;
    double sumf[8] = {0};
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const uint8_t *blk = w + row_off + bi * 74u;
        float d = q4_f16_to_f32(q4_ld16(blk));
        double bsum[8] = {0};
        for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
            uint32_t sc = blk[66u + ib32];
            double db0 = (double)(d * (0.5f + (float)(sc & 0x0fu)) * 0.25f);
            double db1 = (double)(d * (0.5f + (float)(sc >> 4)) * 0.25f);
#if defined(Q4_USE_NEON)
            int32x4_t la0 = vdupq_n_s32(0), la1 = la0, la2 = la0, la3 = la0;
            int32x4_t la4 = la0, la5 = la0, la6 = la0, la7 = la0;
            int32x4_t lb0 = la0, lb1 = la0, lb2 = la0, lb3 = la0;
            int32x4_t lb4 = la0, lb5 = la0, lb6 = la0, lb7 = la0;
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t qo = 2u + 2u * (4u * ib32 + l);
                uint32_t qv = (uint32_t)blk[qo] | ((uint32_t)blk[qo + 1u] << 8);
                uint64_t idx = (uint64_t)(qv & 511u);
                uint32_t sidx = qv >> 9;
                int8x8_t gv = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XS_GRID[idx])), vld1_s8(Q4_SIGN8[sidx]));
                uint64_t off = bi * 256u + ib32 * 32u + l * 8u;
                int16x8_t p;
#define Q4_XS_ACC(T, LA, LB) do { \
                p = vmull_s8(gv, vld1_s8(q8a[T] + off)); \
                if (l < 2u) { LA = vaddw_s16(LA, vget_low_s16(p)); LA = vaddw_s16(LA, vget_high_s16(p)); } \
                else { LB = vaddw_s16(LB, vget_low_s16(p)); LB = vaddw_s16(LB, vget_high_s16(p)); } \
            } while (0)
                Q4_XS_ACC(0, la0, lb0); Q4_XS_ACC(1, la1, lb1);
                Q4_XS_ACC(2, la2, lb2); Q4_XS_ACC(3, la3, lb3);
                Q4_XS_ACC(4, la4, lb4); Q4_XS_ACC(5, la5, lb5);
                Q4_XS_ACC(6, la6, lb6); Q4_XS_ACC(7, la7, lb7);
#undef Q4_XS_ACC
            }
            bsum[0] += db0 * (double)vaddvq_s32(la0) + db1 * (double)vaddvq_s32(lb0);
            bsum[1] += db0 * (double)vaddvq_s32(la1) + db1 * (double)vaddvq_s32(lb1);
            bsum[2] += db0 * (double)vaddvq_s32(la2) + db1 * (double)vaddvq_s32(lb2);
            bsum[3] += db0 * (double)vaddvq_s32(la3) + db1 * (double)vaddvq_s32(lb3);
            bsum[4] += db0 * (double)vaddvq_s32(la4) + db1 * (double)vaddvq_s32(lb4);
            bsum[5] += db0 * (double)vaddvq_s32(la5) + db1 * (double)vaddvq_s32(lb5);
            bsum[6] += db0 * (double)vaddvq_s32(la6) + db1 * (double)vaddvq_s32(lb6);
            bsum[7] += db0 * (double)vaddvq_s32(la7) + db1 * (double)vaddvq_s32(lb7);
#else
            for (int t = 0; t < 8; ++t) bsum[t] = 0.0;
            for (uint32_t l = 0; l < 4u; ++l) {
                uint64_t qo = 2u + 2u * (4u * ib32 + l);
                uint32_t qv = (uint32_t)blk[qo] | ((uint32_t)blk[qo + 1u] << 8);
                uint64_t idx = (uint64_t)(qv & 511u);
                uint32_t sidx = qv >> 9;
                const uint8_t *g = (const uint8_t *)&Q4_IQ2XS_GRID[idx];
                const int8_t *sgn = Q4_SIGN8[sidx];
                double db = (l < 2u) ? db0 : db1;
                for (int t = 0; t < 8; ++t) bsum[t] += db * (double)q4_dot8_i8_sign(g, q8a[t] + bi * 256u + ib32 * 32u + l * 8u, sgn);
            }
#endif
        }
        for (int t = 0; t < 8; ++t) sumf[t] += bsum[t] * (double)qda[t][bi];
    }
    for (int t = 0; t < 8; ++t) out[t] = (float)sumf[t];
}

static int q4_row_decode_once_enabled(void) {
    static int mode = -1;
    if (mode < 0) { const char *e = getenv("Q4_ROW_DECODE_ONCE"); mode = (e && e[0] == '0') ? 0 : 1; }
    return mode;
}

static int q4_moe_dec_dot8_enabled(void) {
    static int mode = -1;
    if (mode < 0) { const char *e = getenv("Q4_MOE_DEC_DOT8"); mode = (e && e[0] == '1') ? 1 : 0; }
    return mode;
}

static int q4_iq2xs_vec_enabled(void) {
    static int mode = -1;
    if (mode < 0) { const char *e = getenv("Q4_IQ2XS_VEC"); mode = (e && e[0] == '1') ? 1 : 0; }
    return mode;
}

static int q4_iq1m_vec_enabled(void) {
    static int mode = -1;
    if (mode < 0) { const char *e = getenv("Q4_IQ1M_VEC"); mode = (e && e[0] == '0') ? 0 : 1; }
    return mode;
}

static int q4_dec_rem_enabled(void) {
    static int mode = -1;
    if (mode < 0) { const char *e = getenv("Q4_DEC_REM"); mode = (e && e[0] == '0') ? 0 : 1; }
    return mode;
}

static int q4_row_pack64_enabled(void) {
    static int mode = -1;
    if (mode < 0) { const char *e = getenv("Q4_ROW_PACK64"); mode = (e && e[0] == '1') ? 1 : 0; }
    return mode;
}

static int q4_iq2xs_batch_enabled(void) {
    static int mode = -1;
    if (mode < 0) { const char *e = getenv("Q4_IQ2XS_BATCH"); mode = (e && e[0] == '1') ? 1 : 0; }
    return mode;
}

static int q4_iq2xs_intacc_enabled(void) {
    static int mode = -1;
    if (mode < 0) { const char *e = getenv("Q4_IQ2XS_INTACC"); mode = (e && e[0] == '1') ? 1 : 0; }
    return mode;
}

static int q4_iq2xs_lane_enabled(void) {
    static int mode = -1;
    if (mode < 0) { const char *e = getenv("Q4_IQ2XS_LANE"); mode = (e && e[0] == '0') ? 0 : 1; }
    return mode;
}

static int q4_iq1m_intacc_enabled(void) {
    static int mode = -1;
    if (mode < 0) { const char *e = getenv("Q4_IQ1M_INTACC"); mode = (e && e[0] == '0') ? 0 : 1; }
    return mode;
}

static int q4_iq1m_gufuse_enabled(void) {
    static int mode = -1;
    if (mode < 0) { const char *e = getenv("Q4_IQ1M_GUFUSE"); mode = (e && e[0] == '0') ? 0 : 1; }
    return mode;
}

static int q4_iq1m_lane_enabled(void) {
    static int mode = -1;
    if (mode < 0) { const char *e = getenv("Q4_IQ1M_LANE"); mode = (e && e[0] == '0') ? 0 : 1; }
    return mode;
}

static int q4_iq1m_corr_enabled(void) {
    static int mode = -1;
    if (mode < 0) { const char *e = getenv("Q4_IQ1M_CORR"); mode = (e && e[0] == '0') ? 0 : 1; }
    return mode;
}

static int q4_down_tile_width(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("Q4_DOWN_TILE");
        mode = (e && *e) ? atoi(e) : 32;
    }
    if (mode < 0) mode = 0;
    if (mode > 256) mode = 256;
    return mode;
}


#define Q4_DR_MAX_BLOCKS 8u
#define Q4_DR_MAX_IB 64u
typedef struct {
    int op;
    uint64_t blocks;
    int8_t w[Q4_DR_MAX_BLOCKS * 256u];
    double p0[Q4_DR_MAX_IB];   // IQ1_M: dl1, IQ2_XS: db0
    double p1[Q4_DR_MAX_IB];   // IQ1_M: dl2, IQ2_XS: db1
    int32_t s0[Q4_DR_MAX_IB];  // IQ1_S: ls, IQ1_M: delta01, IQ2_XXS: ls
    int32_t s1[Q4_DR_MAX_IB];  // IQ1_S: delta, IQ1_M: delta23
    int8_t ds[Q4_DR_MAX_IB * 4u]; // IQ1_M: individual delta signs per l
    int8_t ccoef[Q4_DR_MAX_IB * 4u]; // IQ1_M: odd * delta sign per l
    int8_t dpat[Q4_DR_MAX_IB]; // IQ1_M: delta pattern index for table
    uint8_t odd0[Q4_DR_MAX_IB]; // IQ1_M/IQ2_XS: integer scale multiplier odd1
    uint8_t odd1[Q4_DR_MAX_IB]; // IQ1_M/IQ2_XS: integer scale multiplier odd2
    float d[Q4_DR_MAX_BLOCKS];
} Q4DecodedRow;

static void q4_row_decode(Q4DecodedRow *dr, int op, const uint8_t *w, uint64_t row_off, uint64_t cols) {
    uint64_t blocks = cols / 256u;
    if (blocks > Q4_DR_MAX_BLOCKS) blocks = Q4_DR_MAX_BLOCKS;
    dr->op = op;
    dr->blocks = blocks;
    if (op == Q4_OP_IQ1S) {
        for (uint64_t bi = 0; bi < blocks; ++bi) {
            const uint8_t *blk = w + row_off + bi * 50u;
            dr->d[bi] = q4_f16_to_f32(q4_ld16(blk));
            for (uint32_t ib = 0; ib < 8u; ++ib) {
                uint32_t qh = (uint32_t)q4_ld16(blk + 34u + 2u * ib);
                uint32_t q4 = q4_ld32(blk + 2u + 4u * ib);
                uint64_t i0 = (uint64_t)((q4 & 0xFFu) | (((qh >> 0u) & 7u) << 8));
                uint64_t i1 = (uint64_t)(((q4 >> 8) & 0xFFu) | (((qh >> 3u) & 7u) << 8));
                uint64_t i2 = (uint64_t)(((q4 >> 16) & 0xFFu) | (((qh >> 6u) & 7u) << 8));
                uint64_t i3 = (uint64_t)(((q4 >> 24) & 0xFFu) | (((qh >> 9u) & 7u) << 8));
                int8_t *dst = dr->w + bi * 256u + ib * 32u;
                memcpy(dst + 0u, (const int8_t *)&Q4_IQ1S_GRID[i0], 8u);
                memcpy(dst + 8u, (const int8_t *)&Q4_IQ1S_GRID[i1], 8u);
                memcpy(dst + 16u, (const int8_t *)&Q4_IQ1S_GRID[i2], 8u);
                memcpy(dst + 24u, (const int8_t *)&Q4_IQ1S_GRID[i3], 8u);
                uint32_t k = (uint32_t)(bi * 8u + ib);
                dr->s0[k] = (int32_t)(2u * ((qh >> 12) & 7u) + 1u);
                dr->s1[k] = (qh & 0x8000u) ? -1 : 1;
            }
        }
    } else if (op == Q4_OP_IQ1M) {
        for (uint64_t bi = 0; bi < blocks; ++bi) {
            const uint8_t *blk = w + row_off + bi * 56u;
            uint32_t s0 = (uint32_t)blk[48] | ((uint32_t)blk[49] << 8);
            uint32_t s1 = (uint32_t)blk[50] | ((uint32_t)blk[51] << 8);
            uint32_t s2 = (uint32_t)blk[52] | ((uint32_t)blk[53] << 8);
            uint32_t s3 = (uint32_t)blk[54] | ((uint32_t)blk[55] << 8);
            uint32_t scale_bits = (s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u);
            float df = q4_f16_to_f32((uint16_t)scale_bits);
            double d = (double)df;
            dr->d[bi] = df;
            uint32_t sc[4] = {s0, s1, s2, s3};
            for (uint32_t ib = 0; ib < 8u; ++ib) {
                uint32_t s16 = sc[ib / 2u];
                uint32_t sh = 6u * (ib % 2u);
                int32_t odd1 = (int32_t)(2u * ((s16 >> sh) & 7u) + 1u);
                int32_t odd2 = (int32_t)(2u * ((s16 >> (sh + 3u)) & 7u) + 1u);
                float dl1f = (float)d * (float)odd1;
                float dl2f = (float)d * (float)odd2;
                uint64_t qob = 4u * ib;
                uint64_t qhb = 2u * ib;
                uint32_t qh0 = blk[32u + qhb];
                uint32_t qh1 = blk[32u + qhb + 1u];
                uint64_t idx0 = (uint64_t)(blk[qob] | ((qh0 << 8) & 0x700u));
                uint64_t idx1 = (uint64_t)(blk[qob + 1u] | ((qh0 << 4) & 0x700u));
                uint64_t idx2 = (uint64_t)(blk[qob + 2u] | ((qh1 << 8) & 0x700u));
                uint64_t idx3 = (uint64_t)(blk[qob + 3u] | ((qh1 << 4) & 0x700u));
                int8_t *dst = dr->w + bi * 256u + ib * 32u;
                memcpy(dst + 0u, (const int8_t *)&Q4_IQ1S_GRID[idx0], 8u);
                memcpy(dst + 8u, (const int8_t *)&Q4_IQ1S_GRID[idx1], 8u);
                memcpy(dst + 16u, (const int8_t *)&Q4_IQ1S_GRID[idx2], 8u);
                memcpy(dst + 24u, (const int8_t *)&Q4_IQ1S_GRID[idx3], 8u);
                uint32_t k = (uint32_t)(bi * 8u + ib);
                dr->p0[k] = (double)dl1f;
                dr->p1[k] = (double)dl2f;
                dr->odd0[k] = (uint8_t)odd1;
                dr->odd1[k] = (uint8_t)odd2;
                int32_t d0 = (qh0 & 8u) ? -1 : 1;
                int32_t d1 = (qh0 & 0x80u) ? -1 : 1;
                int32_t d2 = (qh1 & 8u) ? -1 : 1;
                int32_t d3 = (qh1 & 0x80u) ? -1 : 1;
                dr->s0[k] = d0 + d1;
                dr->s1[k] = d2 + d3;
                dr->ds[k * 4u + 0u] = (int8_t)d0;
                dr->ds[k * 4u + 1u] = (int8_t)d1;
                dr->ds[k * 4u + 2u] = (int8_t)d2;
                dr->ds[k * 4u + 3u] = (int8_t)d3;
                dr->ccoef[k * 4u + 0u] = (int8_t)(odd1 * d0);
                dr->ccoef[k * 4u + 1u] = (int8_t)(odd1 * d1);
                dr->ccoef[k * 4u + 2u] = (int8_t)(odd2 * d2);
                dr->ccoef[k * 4u + 3u] = (int8_t)(odd2 * d3);
                dr->dpat[k] = (int8_t)((d0 < 0 ? 1 : 0) | (d1 < 0 ? 2 : 0) |
                                       (d2 < 0 ? 4 : 0) | (d3 < 0 ? 8 : 0));
            }
        }
    } else if (op == Q4_OP_IQ2XXS) {
        for (uint64_t bi = 0; bi < blocks; ++bi) {
            const uint8_t *blk = w + row_off + bi * 66u;
            dr->d[bi] = q4_f16_to_f32(q4_ld16(blk));
            for (uint32_t ib = 0; ib < 8u; ++ib) {
                uint64_t qo = 2u + 8u * ib;
                uint32_t a0 = q4_ld32(blk + qo);
                uint32_t a1 = q4_ld32(blk + qo + 4u);
                int8_t *dst = dr->w + bi * 256u + ib * 32u;
                for (uint32_t l = 0; l < 4u; ++l) {
                    uint32_t idx = (a0 >> (8u * l)) & 0xFFu;
                    uint32_t sidx = (a1 >> (7u * l)) & 127u;
                    const uint8_t *g = (const uint8_t *)&Q4_IQ2XXS_GRID[idx];
                    const int8_t *sg = Q4_SIGN8[sidx];
                    for (uint32_t j = 0; j < 8u; ++j) {
                        int8_t gv = (int8_t)g[j];
                        dst[l * 8u + j] = (int8_t)(gv * sg[j]);
                    }
                }
                dr->s0[(uint32_t)(bi * 8u + ib)] = (int32_t)(2u * (a1 >> 28) + 1u);
            }
        }
    } else if (op == Q4_OP_IQ2XS) {
        int pack64 = q4_row_pack64_enabled();
        for (uint64_t bi = 0; bi < blocks; ++bi) {
            const uint8_t *blk = w + row_off + bi * 74u;
            float d = q4_f16_to_f32(q4_ld16(blk));
            dr->d[bi] = d;
            for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
                uint32_t sc = blk[66u + ib32];
                int32_t odd0 = (int32_t)(2u * (sc & 0x0fu) + 1u);
                int32_t odd1 = (int32_t)(2u * (sc >> 4) + 1u);
                float db0f = d * (0.5f + (float)(sc & 0x0fu)) * 0.25f;
                float db1f = d * (0.5f + (float)(sc >> 4)) * 0.25f;
                uint32_t qob = 2u + 8u * ib32;
                int8_t *dst = dr->w + bi * 256u + ib32 * 32u;
                uint64_t qw = pack64 ? q4_ld64(blk + qob) : 0;
                for (uint32_t l = 0; l < 4u; ++l) {
                    uint32_t qv = pack64 ? (uint32_t)((qw >> (16u * l)) & 0xffffu)
                                         : ((uint32_t)blk[qob + 2u * l] | ((uint32_t)blk[qob + 2u * l + 1u] << 8));
                    const uint8_t *g = (const uint8_t *)&Q4_IQ2XS_GRID[qv & 511u];
                    const int8_t *sg = Q4_SIGN8[qv >> 9];
                    for (uint32_t j = 0; j < 8u; ++j) {
                        int8_t gv = (int8_t)g[j];
                        dst[l * 8u + j] = (int8_t)(gv * sg[j]);
                    }
                }
                uint32_t k = (uint32_t)(bi * 8u + ib32);
                dr->p0[k] = (double)db0f;
                dr->p1[k] = (double)db1f;
                dr->odd0[k] = (uint8_t)odd0;
                dr->odd1[k] = (uint8_t)odd1;
            }
        }
    } else {
        dr->blocks = 0;
    }
}

Q4_DOT4_TARGET static inline int32_t q4_dec_sum16(const int8_t *g, const int8_t *a) {
#if defined(Q4_USE_NEON)
    int32x4_t sv = vdupq_n_s32(0);
    sv = vdotq_s32(sv, vld1q_s8(g), vld1q_s8(a));
    return vaddvq_s32(sv);
#elif defined(Q4_USE_AVX2)
    __m128i g8 = _mm_loadu_si128((const __m128i *)g);
    __m128i a8 = _mm_loadu_si128((const __m128i *)a);
    __m256i g16 = _mm256_cvtepi8_epi16(g8);
    __m256i a16 = _mm256_cvtepi8_epi16(a8);
    __m256i p = _mm256_madd_epi16(g16, a16);
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
#else
    return q4_dot8_i8(g, a) + q4_dot8_i8(g + 8u, a + 8u);
#endif
}

#if defined(Q4_USE_NEON)
typedef int8x16_t q4_lane_w_t;
typedef int32x4_t q4_lane_t;
Q4_DOT4_TARGET static inline q4_lane_w_t q4_lane_wload(const int8_t *g) { return vld1q_s8(g); }
Q4_DOT4_TARGET static inline q4_lane_w_t q4_lane_wscale(q4_lane_w_t w, int32_t s) {
    return vmulq_s8(w, vdupq_n_s8((int8_t)s));
}
Q4_DOT4_TARGET static inline q4_lane_t q4_lane_zero(void) { return vdupq_n_s32(0); }
Q4_DOT4_TARGET static inline q4_lane_t q4_lane_dot_acc(q4_lane_t acc, q4_lane_w_t gw, const int8_t *a) {
    return vdotq_s32(acc, gw, vld1q_s8(a));
}
Q4_DOT4_TARGET static inline int32_t q4_lane_sum(q4_lane_t v) { return vaddvq_s32(v); }
#elif defined(Q4_USE_AVX2)
typedef __m256i q4_lane_w_t;
typedef __m256i q4_lane_t;
Q4_DOT4_TARGET static inline q4_lane_w_t q4_lane_wload(const int8_t *g) {
    return _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)g));
}
Q4_DOT4_TARGET static inline q4_lane_w_t q4_lane_wscale(q4_lane_w_t w, int32_t s) {
    return _mm256_mullo_epi16(w, _mm256_set1_epi16((short)s));
}
Q4_DOT4_TARGET static inline q4_lane_t q4_lane_zero(void) { return _mm256_setzero_si256(); }
Q4_DOT4_TARGET static inline q4_lane_t q4_lane_dot_acc(q4_lane_t acc, q4_lane_w_t gw, const int8_t *a) {
    __m256i a16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)a));
    return _mm256_add_epi32(acc, _mm256_madd_epi16(gw, a16));
}
Q4_DOT4_TARGET static inline q4_lane_w_t q4_lane_waddoff(q4_lane_w_t w, int32_t lo, int32_t hi) {
    __m256i off = _mm256_set_m128i(_mm_set1_epi16((short)hi), _mm_set1_epi16((short)lo));
    return _mm256_add_epi16(w, off);
}
Q4_DOT4_TARGET static inline int32_t q4_lane_sum(q4_lane_t v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}
#else
typedef struct { const int8_t *g; int32_t s; } q4_lane_w_t;
typedef int32_t q4_lane_t;
Q4_DOT4_TARGET static inline q4_lane_w_t q4_lane_wload(const int8_t *g) { q4_lane_w_t w = {g, 1}; return w; }
Q4_DOT4_TARGET static inline q4_lane_w_t q4_lane_wscale(q4_lane_w_t w, int32_t s) { w.s *= s; return w; }
Q4_DOT4_TARGET static inline q4_lane_t q4_lane_zero(void) { return 0; }
Q4_DOT4_TARGET static inline q4_lane_t q4_lane_dot_acc(q4_lane_t acc, q4_lane_w_t gw, const int8_t *a) {
    return acc + gw.s * (q4_dot8_i8(gw.g, a) + q4_dot8_i8(gw.g + 8u, a + 8u));
}
Q4_DOT4_TARGET static inline int32_t q4_lane_sum(q4_lane_t v) { return v; }
#endif

#if defined(Q4_USE_NEON)
typedef int8x16_t q4_xs_w_t;
typedef int32x4_t q4_xs_lane_t;
Q4_DOT4_TARGET static inline q4_xs_w_t q4_xs_wload(const int8_t *g) { return vld1q_s8(g); }
Q4_DOT4_TARGET static inline q4_xs_w_t q4_xs_wprep(q4_xs_w_t w, int32_t odd) { (void)odd; return w; }
Q4_DOT4_TARGET static inline q4_xs_lane_t q4_xs_zero(void) { return vdupq_n_s32(0); }
Q4_DOT4_TARGET static inline q4_xs_lane_t q4_xs_dot_acc(q4_xs_lane_t acc, q4_xs_w_t w, const int8_t *a, int32_t odd) {
    int32x4_t d = vdotq_s32(vdupq_n_s32(0), w, vld1q_s8(a));
    return vaddq_s32(acc, vmulq_n_s32(d, odd));
}
Q4_DOT4_TARGET static inline int32_t q4_xs_sum(q4_xs_lane_t v) { return vaddvq_s32(v); }
#elif defined(Q4_USE_AVX2)
typedef q4_lane_w_t q4_xs_w_t;
typedef q4_lane_t q4_xs_lane_t;
Q4_DOT4_TARGET static inline q4_xs_w_t q4_xs_wload(const int8_t *g) { return q4_lane_wload(g); }
Q4_DOT4_TARGET static inline q4_xs_w_t q4_xs_wprep(q4_xs_w_t w, int32_t odd) { return q4_lane_wscale(w, odd); }
Q4_DOT4_TARGET static inline q4_xs_lane_t q4_xs_zero(void) { return q4_lane_zero(); }
Q4_DOT4_TARGET static inline q4_xs_lane_t q4_xs_dot_acc(q4_xs_lane_t acc, q4_xs_w_t w, const int8_t *a, int32_t odd) {
    (void)odd;
    return q4_lane_dot_acc(acc, w, a);
}
Q4_DOT4_TARGET static inline int32_t q4_xs_sum(q4_xs_lane_t v) { return q4_lane_sum(v); }
#else
typedef const int8_t *q4_xs_w_t;
typedef int32_t q4_xs_lane_t;
Q4_DOT4_TARGET static inline q4_xs_w_t q4_xs_wload(const int8_t *g) { return g; }
Q4_DOT4_TARGET static inline q4_xs_w_t q4_xs_wprep(q4_xs_w_t w, int32_t odd) { (void)odd; return w; }
Q4_DOT4_TARGET static inline q4_xs_lane_t q4_xs_zero(void) { return 0; }
Q4_DOT4_TARGET static inline q4_xs_lane_t q4_xs_dot_acc(q4_xs_lane_t acc, q4_xs_w_t w, const int8_t *a, int32_t odd) {
    return acc + odd * (q4_dot8_i8(w, a) + q4_dot8_i8(w + 8u, a + 8u));
}
Q4_DOT4_TARGET static inline int32_t q4_xs_sum(q4_xs_lane_t v) { return v; }
#endif

Q4_DOT4_TARGET static inline int32_t q4_dec_sum32(const int8_t *g, const int8_t *a) {
#if defined(Q4_USE_NEON)
    int32x4_t sv = vdupq_n_s32(0);
    sv = vdotq_s32(sv, vld1q_s8(g), vld1q_s8(a));
    sv = vdotq_s32(sv, vld1q_s8(g + 16u), vld1q_s8(a + 16u));
    return vaddvq_s32(sv);
#elif defined(Q4_USE_AVX2)
    __m128i g8 = _mm_loadu_si128((const __m128i *)g);
    __m128i a8 = _mm_loadu_si128((const __m128i *)a);
    __m256i g16 = _mm256_cvtepi8_epi16(g8);
    __m256i a16 = _mm256_cvtepi8_epi16(a8);
    __m256i p = _mm256_madd_epi16(g16, a16);
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
    g8 = _mm_loadu_si128((const __m128i *)(g + 16u));
    a8 = _mm_loadu_si128((const __m128i *)(a + 16u));
    g16 = _mm256_cvtepi8_epi16(g8);
    a16 = _mm256_cvtepi8_epi16(a8);
    p = _mm256_madd_epi16(g16, a16);
    s = _mm_add_epi32(s, _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1)));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
#else
    return q4_dot8_i8(g, a) + q4_dot8_i8(g + 8u, a + 8u) + q4_dot8_i8(g + 16u, a + 16u) + q4_dot8_i8(g + 24u, a + 24u);
#endif
}

Q4_DOT4_TARGET static void q4_dec_dot4(const Q4DecodedRow *dr, const int8_t *q8a[4],
                                       const float *qda[4], const int16_t *bsa[4],
                                       const int16_t **q8sum, float out[4]) {
    int op = dr->op;
    uint64_t blocks = dr->blocks;
    double sumf[4] = {0.0, 0.0, 0.0, 0.0};
    if (op == Q4_OP_IQ1S) {
        for (uint64_t bi = 0; bi < blocks; ++bi) {
            int32_t sumi[4] = {0, 0, 0, 0};
            int32_t sumi1[4] = {0, 0, 0, 0};
            for (uint32_t ib = 0; ib < 8u; ++ib) {
                uint64_t off = bi * 256u + ib * 32u;
                const int8_t *g = dr->w + off;
                int32_t lsum[4];
                for (int t = 0; t < 4; ++t) lsum[t] = q4_dec_sum32(g, q8a[t] + off);
                uint32_t k = (uint32_t)(bi * 8u + ib);
                int32_t ls = dr->s0[k];
                int32_t delta = dr->s1[k];
                int32_t bsv[4];
                for (int t = 0; t < 4; ++t) bsv[t] = (int32_t)bsa[t][bi * 16u + 2u * ib] + (int32_t)bsa[t][bi * 16u + 2u * ib + 1u];
                for (int t = 0; t < 4; ++t) {
                    sumi[t] += ls * lsum[t];
                    sumi1[t] += ls * delta * bsv[t];
                }
            }
            for (int t = 0; t < 4; ++t) {
                float bracket = (float)sumi[t] + 0.125f * (float)sumi1[t];
                sumf[t] += (double)dr->d[bi] * (double)qda[t][bi] * (double)bracket;
            }
        }
    } else if (op == Q4_OP_IQ1M) {
        int vec = q4_iq1m_vec_enabled();
        int iacc = q4_iq1m_intacc_enabled();
        for (uint64_t bi = 0; bi < blocks; ++bi) {
            if (iacc) {
                int32_t acc[4] = {0, 0, 0, 0};
                for (uint32_t ib = 0; ib < 8u; ++ib) {
                    uint64_t off = bi * 256u + ib * 32u;
                    const int8_t *g = dr->w + off;
                    uint32_t k = (uint32_t)(bi * 8u + ib);
                    uint64_t si = (uint64_t)k * 12u;
                    int pat01 = dr->dpat[k] & 3;
                    int pat23 = (dr->dpat[k] >> 2) & 3;
                    int32_t o0 = (int32_t)dr->odd0[k], o1 = (int32_t)dr->odd1[k];
                    for (int t = 0; t < 4; ++t) {
                        int32_t v01 = q4_dec_sum16(g, q8a[t] + off);
                        int32_t v23 = q4_dec_sum16(g + 16u, q8a[t] + off + 16u);
                        int32_t c01 = (int32_t)q8sum[t][si + 4u + (uint64_t)pat01];
                        int32_t c23 = (int32_t)q8sum[t][si + 8u + (uint64_t)pat23];
                        acc[t] += o0 * (8 * v01 + c01) + o1 * (8 * v23 + c23);
                    }
                }
                double dsc = (double)dr->d[bi] * 0.125;
                for (int t = 0; t < 4; ++t) sumf[t] += (dsc * (double)acc[t]) * (double)qda[t][bi];
                continue;
            }
            double bsum[4] = {0.0, 0.0, 0.0, 0.0};
#if defined(Q4_USE_NEON)
            if (vec) {
                float64x2_t bs01 = vdupq_n_f64(0.0), bs23 = vdupq_n_f64(0.0);
                for (uint32_t ib = 0; ib < 8u; ++ib) {
                    uint64_t off = bi * 256u + ib * 32u;
                    const int8_t *g = dr->w + off;
                    uint32_t k = (uint32_t)(bi * 8u + ib);
                    uint64_t si = (bi * 8u + ib) * 12u;
                    int pat01 = dr->dpat[k] & 3;
                    int pat23 = (dr->dpat[k] >> 2) & 3;
                    int8x16_t g01 = vld1q_s8(g), g23 = vld1q_s8(g + 16u);
                    float64x2_t p0v = vdupq_n_f64(dr->p0[k]);
                    float64x2_t p1v = vdupq_n_f64(dr->p1[k]);
                    float64x2_t c125 = vdupq_n_f64(0.125);
                    for (int t = 0; t < 4; t += 2) {
                        int32x4_t s0a = vdupq_n_s32(0), s0b = vdupq_n_s32(0), s1a = vdupq_n_s32(0), s1b = vdupq_n_s32(0);
                        s0a = vdotq_s32(s0a, g01, vld1q_s8(q8a[t] + off));
                        s0b = vdotq_s32(s0b, g23, vld1q_s8(q8a[t] + off + 16u));
                        s1a = vdotq_s32(s1a, g01, vld1q_s8(q8a[t + 1] + off));
                        s1b = vdotq_s32(s1b, g23, vld1q_s8(q8a[t + 1] + off + 16u));
                        int32x4_t p0a = vpaddq_s32(s0a, s1a), p0b = vpaddq_s32(s0b, s1b);
                        float64x2_t v01d = vcvtq_f64_s64(vmovl_s32(vget_low_s32(vpaddq_s32(p0a, p0a))));
                        float64x2_t v23d = vcvtq_f64_s64(vmovl_s32(vget_low_s32(vpaddq_s32(p0b, p0b))));
                        int32x2_t c01i = vdup_n_s32(0), c23i = vdup_n_s32(0);
                        c01i = vset_lane_s32((int32_t)q8sum[t][si + 4u + (uint64_t)pat01], c01i, 0);
                        c01i = vset_lane_s32((int32_t)q8sum[t + 1][si + 4u + (uint64_t)pat01], c01i, 1);
                        c23i = vset_lane_s32((int32_t)q8sum[t][si + 8u + (uint64_t)pat23], c23i, 0);
                        c23i = vset_lane_s32((int32_t)q8sum[t + 1][si + 8u + (uint64_t)pat23], c23i, 1);
                        float64x2_t c01d = vcvtq_f64_s64(vmovl_s32(c01i));
                        float64x2_t c23d = vcvtq_f64_s64(vmovl_s32(c23i));
                        float64x2_t t1 = vfmaq_f64(v01d, c01d, c125);
                        float64x2_t t2 = vfmaq_f64(v23d, c23d, c125);
                        float64x2_t bsp = (t == 0) ? bs01 : bs23;
                        bsp = vfmaq_f64(bsp, p0v, t1);
                        bsp = vfmaq_f64(bsp, p1v, t2);
                        if (t == 0) bs01 = bsp; else bs23 = bsp;
                    }
                }
                double t01[2], t23[2];
                vst1q_f64(t01, bs01); vst1q_f64(t23, bs23);
                bsum[0] = t01[0]; bsum[1] = t01[1]; bsum[2] = t23[0]; bsum[3] = t23[1];
            } else
#elif defined(Q4_USE_AVX2)
            if (vec) {
                __m256d bsv = _mm256_setzero_pd();
                for (uint32_t ib = 0; ib < 8u; ++ib) {
                    uint64_t off = bi * 256u + ib * 32u;
                    const int8_t *g = dr->w + off;
                    uint32_t k = (uint32_t)(bi * 8u + ib);
                    uint64_t si = (bi * 8u + ib) * 12u;
                    int pat01 = dr->dpat[k] & 3;
                    int pat23 = (dr->dpat[k] >> 2) & 3;
                    int32_t v01[4], v23[4], c01[4], c23[4];
                    for (int t = 0; t < 4; ++t) {
                        v01[t] = q4_dec_sum16(g, q8a[t] + off);
                        v23[t] = q4_dec_sum16(g + 16u, q8a[t] + off + 16u);
                        c01[t] = (int32_t)q8sum[t][si + 4u + (uint64_t)pat01];
                        c23[t] = (int32_t)q8sum[t][si + 8u + (uint64_t)pat23];
                    }
                    __m256d v01d = _mm256_cvtepi32_pd(_mm_setr_epi32(v01[0], v01[1], v01[2], v01[3]));
                    __m256d v23d = _mm256_cvtepi32_pd(_mm_setr_epi32(v23[0], v23[1], v23[2], v23[3]));
                    __m256d c01d = _mm256_cvtepi32_pd(_mm_setr_epi32(c01[0], c01[1], c01[2], c01[3]));
                    __m256d c23d = _mm256_cvtepi32_pd(_mm_setr_epi32(c23[0], c23[1], c23[2], c23[3]));
                    __m256d c125 = _mm256_set1_pd(0.125);
                    __m256d t1 = _mm256_fmadd_pd(c01d, c125, v01d);
                    __m256d t2 = _mm256_fmadd_pd(c23d, c125, v23d);
                    bsv = _mm256_fmadd_pd(_mm256_set1_pd(dr->p0[k]), t1, bsv);
                    bsv = _mm256_fmadd_pd(_mm256_set1_pd(dr->p1[k]), t2, bsv);
                }
                _mm256_storeu_pd(bsum, bsv);
            } else
#endif
            {
                for (uint32_t ib = 0; ib < 8u; ++ib) {
                    uint64_t off = bi * 256u + ib * 32u;
                    const int8_t *g = dr->w + off;
                    uint32_t k = (uint32_t)(bi * 8u + ib);
                    uint64_t si = (bi * 8u + ib) * 12u;
                    int pat01 = dr->dpat[k] & 3;
                    int pat23 = (dr->dpat[k] >> 2) & 3;
#if defined(Q4_USE_NEON)
                    int8x16_t g01 = vld1q_s8(g), g23 = vld1q_s8(g + 16u);
                    for (int t = 0; t < 4; ++t) {
                        int8x16_t a01 = vld1q_s8(q8a[t] + off), a23 = vld1q_s8(q8a[t] + off + 16u);
                        int32_t v01 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), g01, a01));
                        int32_t v23 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), g23, a23));
                        int32_t c01 = (int32_t)q8sum[t][si + 4u + (uint64_t)pat01];
                        int32_t c23 = (int32_t)q8sum[t][si + 8u + (uint64_t)pat23];
                        bsum[t] += dr->p0[k] * ((double)v01 + (double)c01 * 0.125);
                        bsum[t] += dr->p1[k] * ((double)v23 + (double)c23 * 0.125);
                    }
#else
                    for (int t = 0; t < 4; ++t) {
                        int32_t v01 = q4_dec_sum16(g, q8a[t] + off);
                        int32_t v23 = q4_dec_sum16(g + 16u, q8a[t] + off + 16u);
                        int32_t q0 = (int32_t)q8sum[t][si + 0u], q1 = (int32_t)q8sum[t][si + 1u];
                        int32_t q2 = (int32_t)q8sum[t][si + 2u], q3 = (int32_t)q8sum[t][si + 3u];
                        bsum[t] += dr->p0[k] * ((double)v01 + ((double)dr->ds[k * 4u + 0u] * 0.125 * (double)q0 +
                                                             (double)dr->ds[k * 4u + 1u] * 0.125 * (double)q1));
                        bsum[t] += dr->p1[k] * ((double)v23 + ((double)dr->ds[k * 4u + 2u] * 0.125 * (double)q2 +
                                                             (double)dr->ds[k * 4u + 3u] * 0.125 * (double)q3));
                    }
#endif
                }
            }
            for (int t = 0; t < 4; ++t) sumf[t] += bsum[t] * (double)qda[t][bi];
        }
    } else if (op == Q4_OP_IQ2XXS) {
        for (uint64_t bi = 0; bi < blocks; ++bi) {
            int32_t bsum[4] = {0, 0, 0, 0};
            for (uint32_t ib = 0; ib < 8u; ++ib) {
                uint64_t off = bi * 256u + ib * 32u;
                const int8_t *g = dr->w + off;
                uint32_t k = (uint32_t)(bi * 8u + ib);
                int32_t sumi[4];
                for (int t = 0; t < 4; ++t) sumi[t] = q4_dec_sum32(g, q8a[t] + off);
                int32_t ls = dr->s0[k];
                for (int t = 0; t < 4; ++t) bsum[t] += sumi[t] * ls;
            }
            for (int t = 0; t < 4; ++t) sumf[t] += (double)dr->d[bi] * (double)qda[t][bi] * (double)(float)bsum[t];
        }
    } else if (op == Q4_OP_IQ2XS) {
        int vec = q4_iq2xs_vec_enabled();
        int iacc = q4_iq2xs_intacc_enabled();
        int xlane = q4_iq2xs_lane_enabled();
        for (uint64_t bi = 0; bi < blocks; ++bi) {
            if (xlane) {
                q4_xs_lane_t al[4];
                for (int t = 0; t < 4; ++t) al[t] = q4_xs_zero();
                for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
                    uint64_t off = bi * 256u + ib32 * 32u;
                    uint32_t k = (uint32_t)(bi * 8u + ib32);
                    int32_t o0 = (int32_t)dr->odd0[k], o1 = (int32_t)dr->odd1[k];
                    q4_xs_w_t w01 = q4_xs_wprep(q4_xs_wload(dr->w + off), o0);
                    q4_xs_w_t w23 = q4_xs_wprep(q4_xs_wload(dr->w + off + 16u), o1);
                    for (int t = 0; t < 4; ++t) {
                        const int8_t *aq = q8a[t] + off;
                        al[t] = q4_xs_dot_acc(al[t], w01, aq, o0);
                        al[t] = q4_xs_dot_acc(al[t], w23, aq + 16u, o1);
                    }
                }
                double dsc = (double)dr->d[bi] * 0.125;
                for (int t = 0; t < 4; ++t) {
                    int32_t acc = q4_xs_sum(al[t]);
                    sumf[t] += (dsc * (double)acc) * (double)qda[t][bi];
                }
                continue;
            }
            if (iacc) {
                int32_t acc[4] = {0, 0, 0, 0};
                for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
                    uint64_t off = bi * 256u + ib32 * 32u;
                    const int8_t *g = dr->w + off;
                    uint32_t k = (uint32_t)(bi * 8u + ib32);
                    int32_t o0 = (int32_t)dr->odd0[k], o1 = (int32_t)dr->odd1[k];
                    for (int t = 0; t < 4; ++t) {
                        int32_t v01 = q4_dec_sum16(g, q8a[t] + off);
                        int32_t v23 = q4_dec_sum16(g + 16u, q8a[t] + off + 16u);
                        acc[t] += o0 * v01 + o1 * v23;
                    }
                }
                double dsc = (double)dr->d[bi] * 0.125;
                for (int t = 0; t < 4; ++t) sumf[t] += (dsc * (double)acc[t]) * (double)qda[t][bi];
                continue;
            }
            double bsum[4] = {0.0, 0.0, 0.0, 0.0};
#if defined(Q4_USE_NEON)
            if (vec) {
                float64x2_t bs01 = vdupq_n_f64(0.0), bs23 = vdupq_n_f64(0.0);
                for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
                    uint64_t off = bi * 256u + ib32 * 32u;
                    const int8_t *g = dr->w + off;
                    uint32_t k = (uint32_t)(bi * 8u + ib32);
                    float64x2_t p0v = vdupq_n_f64(dr->p0[k]);
                    float64x2_t p1v = vdupq_n_f64(dr->p1[k]);
                    int8x16_t g01 = vld1q_s8(g), g23 = vld1q_s8(g + 16u);
                    int32x4_t s0a = vdupq_n_s32(0), s0b = vdupq_n_s32(0), s1a = vdupq_n_s32(0), s1b = vdupq_n_s32(0);
                    s0a = vdotq_s32(s0a, g01, vld1q_s8(q8a[0] + off));
                    s0b = vdotq_s32(s0b, g23, vld1q_s8(q8a[0] + off + 16u));
                    s1a = vdotq_s32(s1a, g01, vld1q_s8(q8a[1] + off));
                    s1b = vdotq_s32(s1b, g23, vld1q_s8(q8a[1] + off + 16u));
                    int32x4_t p0a = vpaddq_s32(s0a, s1a), p0b = vpaddq_s32(s0b, s1b);
                    float64x2_t v01d = vcvtq_f64_s64(vmovl_s32(vget_low_s32(vpaddq_s32(p0a, p0a))));
                    float64x2_t v23d = vcvtq_f64_s64(vmovl_s32(vget_low_s32(vpaddq_s32(p0b, p0b))));
                    float64x2_t t01 = vfmaq_f64(vmulq_f64(p0v, v01d), p1v, v23d);
                    bs01 = vaddq_f64(bs01, t01);
                    int32x4_t s2a = vdupq_n_s32(0), s2b = vdupq_n_s32(0), s3a = vdupq_n_s32(0), s3b = vdupq_n_s32(0);
                    s2a = vdotq_s32(s2a, g01, vld1q_s8(q8a[2] + off));
                    s2b = vdotq_s32(s2b, g23, vld1q_s8(q8a[2] + off + 16u));
                    s3a = vdotq_s32(s3a, g01, vld1q_s8(q8a[3] + off));
                    s3b = vdotq_s32(s3b, g23, vld1q_s8(q8a[3] + off + 16u));
                    int32x4_t p2a = vpaddq_s32(s2a, s3a), p2b = vpaddq_s32(s2b, s3b);
                    float64x2_t v01d2 = vcvtq_f64_s64(vmovl_s32(vget_low_s32(vpaddq_s32(p2a, p2a))));
                    float64x2_t v23d2 = vcvtq_f64_s64(vmovl_s32(vget_low_s32(vpaddq_s32(p2b, p2b))));
                    float64x2_t t23 = vfmaq_f64(vmulq_f64(p0v, v01d2), p1v, v23d2);
                    bs23 = vaddq_f64(bs23, t23);
                }
                double t01[2], t23[2];
                vst1q_f64(t01, bs01); vst1q_f64(t23, bs23);
                bsum[0] = t01[0]; bsum[1] = t01[1]; bsum[2] = t23[0]; bsum[3] = t23[1];
            } else
#elif defined(Q4_USE_AVX2)
            if (vec) {
                __m256d bsv = _mm256_setzero_pd();
                for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
                    uint64_t off = bi * 256u + ib32 * 32u;
                    const int8_t *g = dr->w + off;
                    uint32_t k = (uint32_t)(bi * 8u + ib32);
                    int32_t v01[4], v23[4];
                    for (int t = 0; t < 4; ++t) {
                        v01[t] = q4_dec_sum16(g, q8a[t] + off);
                        v23[t] = q4_dec_sum16(g + 16u, q8a[t] + off + 16u);
                    }
                    __m128i iv01 = _mm_setr_epi32(v01[0], v01[1], v01[2], v01[3]);
                    __m128i iv23 = _mm_setr_epi32(v23[0], v23[1], v23[2], v23[3]);
                    __m256d v01d = _mm256_cvtepi32_pd(iv01);
                    __m256d v23d = _mm256_cvtepi32_pd(iv23);
                    __m256d p0v = _mm256_set1_pd(dr->p0[k]);
                    __m256d p1v = _mm256_set1_pd(dr->p1[k]);
                    __m256d term = _mm256_fmadd_pd(p1v, v23d, _mm256_mul_pd(p0v, v01d));
                    bsv = _mm256_add_pd(bsv, term);
                }
                _mm256_storeu_pd(bsum, bsv);
            } else
#endif
            {
                int batch = q4_iq2xs_batch_enabled();
                for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
                    uint64_t off = bi * 256u + ib32 * 32u;
                    const int8_t *g = dr->w + off;
                    uint32_t k = (uint32_t)(bi * 8u + ib32);
                    if (batch) {
                        int32_t v01[4], v23[4];
                        double d01[4], d23[4];
                        for (int t = 0; t < 4; ++t) {
                            v01[t] = q4_dec_sum16(g, q8a[t] + off);
                            v23[t] = q4_dec_sum16(g + 16u, q8a[t] + off + 16u);
                        }
                        for (int t = 0; t < 4; ++t) {
                            d01[t] = (double)v01[t];
                            d23[t] = (double)v23[t];
                        }
                        double p0 = dr->p0[k], p1 = dr->p1[k];
                        for (int t = 0; t < 4; ++t) bsum[t] += p0 * d01[t] + p1 * d23[t];
                    } else {
                        for (int t = 0; t < 4; ++t) {
                            int32_t v01 = q4_dec_sum16(g, q8a[t] + off);
                            int32_t v23 = q4_dec_sum16(g + 16u, q8a[t] + off + 16u);
                            bsum[t] += dr->p0[k] * (double)v01 + dr->p1[k] * (double)v23;
                        }
                    }
                }
            }
            for (int t = 0; t < 4; ++t) sumf[t] += bsum[t] * (double)qda[t][bi];
        }
    }
    if (op == Q4_OP_IQ2XXS) {
        for (int t = 0; t < 4; ++t) out[t] = 0.125f * (float)sumf[t];
    } else {
        for (int t = 0; t < 4; ++t) out[t] = (float)sumf[t];
    }
}

Q4_DOT4_TARGET static float q4_dec_dot1(const Q4DecodedRow *dr, const int8_t *q8, const float *qd,
                                       const int16_t *bs, const int16_t *q8sum) {
    int op = dr->op;
    uint64_t blocks = dr->blocks;
    double sumf = 0.0;
    if (op == Q4_OP_IQ1S) {
        (void)q8sum;
        for (uint64_t bi = 0; bi < blocks; ++bi) {
            int32_t sumi = 0, sumi1 = 0;
            for (uint32_t ib = 0; ib < 8u; ++ib) {
                uint64_t off = bi * 256u + ib * 32u;
                int32_t lsum = q4_dec_sum32(dr->w + off, q8 + off);
                uint32_t k = (uint32_t)(bi * 8u + ib);
                int32_t ls = dr->s0[k];
                int32_t delta = dr->s1[k];
                int32_t bsv = (int32_t)bs[bi * 16u + 2u * ib] + (int32_t)bs[bi * 16u + 2u * ib + 1u];
                sumi += ls * lsum;
                sumi1 += ls * delta * bsv;
            }
            float bracket = (float)sumi + 0.125f * (float)sumi1;
            sumf += (double)dr->d[bi] * (double)qd[bi] * (double)bracket;
        }
        return (float)sumf;
    } else if (op == Q4_OP_IQ1M) {
        (void)bs;
        int iacc = q4_iq1m_intacc_enabled();
        for (uint64_t bi = 0; bi < blocks; ++bi) {
            if (iacc) {
                int32_t acc = 0;
                for (uint32_t ib = 0; ib < 8u; ++ib) {
                    uint64_t off = bi * 256u + ib * 32u;
                    uint32_t k = (uint32_t)(bi * 8u + ib);
                    uint64_t si = (uint64_t)k * 12u;
                    int pat01 = dr->dpat[k] & 3;
                    int pat23 = (dr->dpat[k] >> 2) & 3;
                    int32_t o0 = (int32_t)dr->odd0[k], o1 = (int32_t)dr->odd1[k];
                    int32_t v01 = q4_dec_sum16(dr->w + off, q8 + off);
                    int32_t v23 = q4_dec_sum16(dr->w + off + 16u, q8 + off + 16u);
                    int32_t c01 = (int32_t)q8sum[si + 4u + (uint64_t)pat01];
                    int32_t c23 = (int32_t)q8sum[si + 8u + (uint64_t)pat23];
                    acc += o0 * (8 * v01 + c01) + o1 * (8 * v23 + c23);
                }
                double dsc = (double)dr->d[bi] * 0.125;
                sumf += (dsc * (double)acc) * (double)qd[bi];
                continue;
            }
            double bsum = 0.0;
            for (uint32_t ib = 0; ib < 8u; ++ib) {
                uint64_t off = bi * 256u + ib * 32u;
                uint32_t k = (uint32_t)(bi * 8u + ib);
                uint64_t si = (uint64_t)k * 12u;
                for (uint32_t l = 0; l < 4u; ++l) {
                    int32_t lsum = q4_dot8_i8(dr->w + off + l * 8u, q8 + off + l * 8u);
                    int32_t bsv = (int32_t)q8sum[si + l];
                    double dl = (l < 2u) ? dr->p0[k] : dr->p1[k];
                    bsum += dl * ((double)lsum + (double)dr->ds[k * 4u + l] * 0.125 * (double)bsv);
                }
            }
            sumf += bsum * (double)qd[bi];
        }
        return (float)sumf;
    } else if (op == Q4_OP_IQ2XS) {
        (void)bs; (void)q8sum;
        int iacc = q4_iq2xs_intacc_enabled();
        int xlane = q4_iq2xs_lane_enabled();
        for (uint64_t bi = 0; bi < blocks; ++bi) {
            if (xlane) {
                q4_xs_lane_t al = q4_xs_zero();
                for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
                    uint64_t off = bi * 256u + ib32 * 32u;
                    uint32_t k = (uint32_t)(bi * 8u + ib32);
                    int32_t o0 = (int32_t)dr->odd0[k], o1 = (int32_t)dr->odd1[k];
                    q4_xs_w_t w01 = q4_xs_wprep(q4_xs_wload(dr->w + off), o0);
                    q4_xs_w_t w23 = q4_xs_wprep(q4_xs_wload(dr->w + off + 16u), o1);
                    al = q4_xs_dot_acc(al, w01, q8 + off, o0);
                    al = q4_xs_dot_acc(al, w23, q8 + off + 16u, o1);
                }
                double dsc = (double)dr->d[bi] * 0.125;
                int32_t acc = q4_xs_sum(al);
                sumf += (dsc * (double)acc) * (double)qd[bi];
                continue;
            }
            if (iacc) {
                int32_t acc = 0;
                for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
                    uint64_t off = bi * 256u + ib32 * 32u;
                    const int8_t *g = dr->w + off;
                    uint32_t k = (uint32_t)(bi * 8u + ib32);
                    int32_t o0 = (int32_t)dr->odd0[k], o1 = (int32_t)dr->odd1[k];
                    int32_t v01 = q4_dec_sum16(g, q8 + off);
                    int32_t v23 = q4_dec_sum16(g + 16u, q8 + off + 16u);
                    acc += o0 * v01 + o1 * v23;
                }
                double dsc = (double)dr->d[bi] * 0.125;
                sumf += (dsc * (double)acc) * (double)qd[bi];
                continue;
            }
            double bsum = 0.0;
            for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
                uint64_t off = bi * 256u + ib32 * 32u;
                const int8_t *g = dr->w + off;
                uint32_t k = (uint32_t)(bi * 8u + ib32);
                int32_t v01 = q4_dec_sum16(g, q8 + off);
                int32_t v23 = q4_dec_sum16(g + 16u, q8 + off + 16u);
                bsum += dr->p0[k] * (double)v01 + dr->p1[k] * (double)v23;
            }
            sumf += bsum * (double)qd[bi];
        }
        return (float)sumf;
    } else if (op == Q4_OP_IQ2XXS) {
        (void)bs; (void)q8sum;
        for (uint64_t bi = 0; bi < blocks; ++bi) {
            int32_t bsum = 0;
            for (uint32_t ib = 0; ib < 8u; ++ib) {
                uint64_t off = bi * 256u + ib * 32u;
                int32_t sumi = q4_dec_sum32(dr->w + off, q8 + off);
                int32_t ls = dr->s0[(uint32_t)(bi * 8u + ib)];
                bsum += sumi * ls;
            }
            sumf += (double)dr->d[bi] * (double)qd[bi] * (double)(float)bsum;
        }
        return 0.125f * (float)sumf;
    }
    return 0.0f;
}

Q4_DOT4_TARGET static void q4_dec_dot8(const Q4DecodedRow *dr, const int8_t *q8a[8],
                                       const float *qda[8], const int16_t *bsa[8],
                                       const int16_t **q8sum, float out[8]) {
    int op = dr->op;
    uint64_t blocks = dr->blocks;
    double sumf[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (op == Q4_OP_IQ1S) {
        for (uint64_t bi = 0; bi < blocks; ++bi) {
            int32_t sumi[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int32_t sumi1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (uint32_t ib = 0; ib < 8u; ++ib) {
                uint64_t off = bi * 256u + ib * 32u;
                const int8_t *g = dr->w + off;
                int32_t lsum[8];
                for (int t = 0; t < 8; ++t) lsum[t] = q4_dec_sum32(g, q8a[t] + off);
                uint32_t k = (uint32_t)(bi * 8u + ib);
                int32_t ls = dr->s0[k];
                int32_t delta = dr->s1[k];
                int32_t bsv[8];
                for (int t = 0; t < 8; ++t) bsv[t] = (int32_t)bsa[t][bi * 16u + 2u * ib] + (int32_t)bsa[t][bi * 16u + 2u * ib + 1u];
                for (int t = 0; t < 8; ++t) {
                    sumi[t] += ls * lsum[t];
                    sumi1[t] += ls * delta * bsv[t];
                }
            }
            for (int t = 0; t < 8; ++t) {
                float bracket = (float)sumi[t] + 0.125f * (float)sumi1[t];
                sumf[t] += (double)dr->d[bi] * (double)qda[t][bi] * (double)bracket;
            }
        }
    } else if (op == Q4_OP_IQ1M) {
        for (uint64_t bi = 0; bi < blocks; ++bi) {
            double bsum[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (uint32_t ib = 0; ib < 8u; ++ib) {
                uint64_t off = bi * 256u + ib * 32u;
                const int8_t *g = dr->w + off;
                uint32_t k = (uint32_t)(bi * 8u + ib);
                uint64_t si = (bi * 8u + ib) * 12u;
                int pat01 = dr->dpat[k] & 3;
                int pat23 = (dr->dpat[k] >> 2) & 3;
#if defined(Q4_USE_NEON)
                int8x16_t g01 = vld1q_s8(g), g23 = vld1q_s8(g + 16u);
                for (int t = 0; t < 8; ++t) {
                    int8x16_t a01 = vld1q_s8(q8a[t] + off), a23 = vld1q_s8(q8a[t] + off + 16u);
                    int32_t v01 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), g01, a01));
                    int32_t v23 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), g23, a23));
                    int32_t c01 = (int32_t)q8sum[t][si + 4u + (uint64_t)pat01];
                    int32_t c23 = (int32_t)q8sum[t][si + 8u + (uint64_t)pat23];
                    bsum[t] += dr->p0[k] * ((double)v01 + (double)c01 * 0.125);
                    bsum[t] += dr->p1[k] * ((double)v23 + (double)c23 * 0.125);
                }
#else
                for (int t = 0; t < 8; ++t) {
                    int32_t v01 = q4_dec_sum16(g, q8a[t] + off);
                    int32_t v23 = q4_dec_sum16(g + 16u, q8a[t] + off + 16u);
                    int32_t q0 = (int32_t)q8sum[t][si + 0u], q1 = (int32_t)q8sum[t][si + 1u];
                    int32_t q2 = (int32_t)q8sum[t][si + 2u], q3 = (int32_t)q8sum[t][si + 3u];
                    bsum[t] += dr->p0[k] * ((double)v01 + ((double)dr->ds[k * 4u + 0u] * 0.125 * (double)q0 +
                                                         (double)dr->ds[k * 4u + 1u] * 0.125 * (double)q1));
                    bsum[t] += dr->p1[k] * ((double)v23 + ((double)dr->ds[k * 4u + 2u] * 0.125 * (double)q2 +
                                                         (double)dr->ds[k * 4u + 3u] * 0.125 * (double)q3));
                }
#endif
            }
            for (int t = 0; t < 8; ++t) sumf[t] += bsum[t] * (double)qda[t][bi];
        }
    } else if (op == Q4_OP_IQ2XXS) {
        for (uint64_t bi = 0; bi < blocks; ++bi) {
            int32_t bsum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (uint32_t ib = 0; ib < 8u; ++ib) {
                uint64_t off = bi * 256u + ib * 32u;
                const int8_t *g = dr->w + off;
                uint32_t k = (uint32_t)(bi * 8u + ib);
                int32_t sumi[8];
                for (int t = 0; t < 8; ++t) sumi[t] = q4_dec_sum32(g, q8a[t] + off);
                int32_t ls = dr->s0[k];
                for (int t = 0; t < 8; ++t) bsum[t] += sumi[t] * ls;
            }
            for (int t = 0; t < 8; ++t) sumf[t] += (double)dr->d[bi] * (double)qda[t][bi] * (double)(float)bsum[t];
        }
    } else if (op == Q4_OP_IQ2XS) {
        for (uint64_t bi = 0; bi < blocks; ++bi) {
            double bsum[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
                uint64_t off = bi * 256u + ib32 * 32u;
                const int8_t *g = dr->w + off;
                uint32_t k = (uint32_t)(bi * 8u + ib32);
                for (int t = 0; t < 8; ++t) {
                    int32_t v01 = q4_dec_sum16(g, q8a[t] + off);
                    int32_t v23 = q4_dec_sum16(g + 16u, q8a[t] + off + 16u);
                    bsum[t] += dr->p0[k] * (double)v01 + dr->p1[k] * (double)v23;
                }
            }
            for (int t = 0; t < 8; ++t) sumf[t] += bsum[t] * (double)qda[t][bi];
        }
    }
    if (op == Q4_OP_IQ2XXS) {
        for (int t = 0; t < 8; ++t) out[t] = 0.125f * (float)sumf[t];
    } else {
        for (int t = 0; t < 8; ++t) out[t] = (float)sumf[t];
    }
}

Q4_DOT4_TARGET static void q4_dec_dot4_iq1m_gu(const Q4DecodedRow *gd, const Q4DecodedRow *ud,
                                                const int8_t *q8a[4], const float *qda[4],
                                                const int16_t **q8sum, float gout[4], float uout[4], int lane) {
    uint64_t blocks = gd->blocks;
    double gsumf[4] = {0.0, 0.0, 0.0, 0.0};
    double usumf[4] = {0.0, 0.0, 0.0, 0.0};
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        int32_t ga[4] = {0, 0, 0, 0};
        int32_t ua[4] = {0, 0, 0, 0};
        if (lane) {
            int corr = q4_iq1m_corr_enabled();
            q4_lane_t gl[4], ul[4];
            for (int t = 0; t < 4; ++t) { gl[t] = q4_lane_zero(); ul[t] = q4_lane_zero(); }
            if (corr) {
#if defined(Q4_USE_AVX2)
                for (uint32_t ib = 0; ib < 8u; ++ib) {
                    uint64_t off = bi * 256u + ib * 32u;
                    uint32_t k = (uint32_t)(bi * 8u + ib);
                    int32_t go0 = (int32_t)gd->odd0[k], go1 = (int32_t)gd->odd1[k];
                    int32_t uo0 = (int32_t)ud->odd0[k], uo1 = (int32_t)ud->odd1[k];
                    const int8_t *gcf = gd->ccoef + (uint64_t)k * 4u;
                    const int8_t *ucf = ud->ccoef + (uint64_t)k * 4u;
                    q4_lane_w_t gw01 = q4_lane_waddoff(q4_lane_wscale(q4_lane_wload(gd->w + off), go0 * 8), gcf[0], gcf[1]);
                    q4_lane_w_t gw23 = q4_lane_waddoff(q4_lane_wscale(q4_lane_wload(gd->w + off + 16u), go1 * 8), gcf[2], gcf[3]);
                    q4_lane_w_t uw01 = q4_lane_waddoff(q4_lane_wscale(q4_lane_wload(ud->w + off), uo0 * 8), ucf[0], ucf[1]);
                    q4_lane_w_t uw23 = q4_lane_waddoff(q4_lane_wscale(q4_lane_wload(ud->w + off + 16u), uo1 * 8), ucf[2], ucf[3]);
                    for (int t = 0; t < 4; ++t) {
                        const int8_t *aq = q8a[t] + off;
                        gl[t] = q4_lane_dot_acc(gl[t], gw01, aq);
                        gl[t] = q4_lane_dot_acc(gl[t], gw23, aq + 16u);
                        ul[t] = q4_lane_dot_acc(ul[t], uw01, aq);
                        ul[t] = q4_lane_dot_acc(ul[t], uw23, aq + 16u);
                    }
                }
                for (int t = 0; t < 4; ++t) {
                    ga[t] = q4_lane_sum(gl[t]);
                    ua[t] = q4_lane_sum(ul[t]);
                }
#else
                int32_t gc[4] = {0, 0, 0, 0}, uc[4] = {0, 0, 0, 0};
                for (uint32_t ib = 0; ib < 8u; ++ib) {
                    uint64_t off = bi * 256u + ib * 32u;
                    uint32_t k = (uint32_t)(bi * 8u + ib);
                    uint64_t si = (uint64_t)k * 12u;
                    int32_t go0 = (int32_t)gd->odd0[k], go1 = (int32_t)gd->odd1[k];
                    int32_t uo0 = (int32_t)ud->odd0[k], uo1 = (int32_t)ud->odd1[k];
                    const int8_t *gcf = gd->ccoef + (uint64_t)k * 4u;
                    const int8_t *ucf = ud->ccoef + (uint64_t)k * 4u;
                    q4_lane_w_t gw01 = q4_lane_wscale(q4_lane_wload(gd->w + off), go0 * 8);
                    q4_lane_w_t gw23 = q4_lane_wscale(q4_lane_wload(gd->w + off + 16u), go1 * 8);
                    q4_lane_w_t uw01 = q4_lane_wscale(q4_lane_wload(ud->w + off), uo0 * 8);
                    q4_lane_w_t uw23 = q4_lane_wscale(q4_lane_wload(ud->w + off + 16u), uo1 * 8);
                    for (int t = 0; t < 4; ++t) {
                        const int8_t *aq = q8a[t] + off;
                        const int16_t *qs = q8sum[t] + si;
                        gl[t] = q4_lane_dot_acc(gl[t], gw01, aq);
                        gl[t] = q4_lane_dot_acc(gl[t], gw23, aq + 16u);
                        ul[t] = q4_lane_dot_acc(ul[t], uw01, aq);
                        ul[t] = q4_lane_dot_acc(ul[t], uw23, aq + 16u);
                        int32_t s0 = (int32_t)qs[0], s1 = (int32_t)qs[1];
                        int32_t s2 = (int32_t)qs[2], s3 = (int32_t)qs[3];
                        gc[t] += gcf[0] * s0 + gcf[1] * s1 + gcf[2] * s2 + gcf[3] * s3;
                        uc[t] += ucf[0] * s0 + ucf[1] * s1 + ucf[2] * s2 + ucf[3] * s3;
                    }
                }
                for (int t = 0; t < 4; ++t) {
                    ga[t] = q4_lane_sum(gl[t]) + gc[t];
                    ua[t] = q4_lane_sum(ul[t]) + uc[t];
                }
#endif
            } else {
                int32_t gc[4] = {0, 0, 0, 0}, uc[4] = {0, 0, 0, 0};
                for (uint32_t ib = 0; ib < 8u; ++ib) {
                    uint64_t off = bi * 256u + ib * 32u;
                    const int8_t *gw = gd->w + off;
                    const int8_t *uw = ud->w + off;
                    uint32_t k = (uint32_t)(bi * 8u + ib);
                    uint64_t si = (uint64_t)k * 12u;
                    int gp01 = gd->dpat[k] & 3, gp23 = (gd->dpat[k] >> 2) & 3;
                    int up01 = ud->dpat[k] & 3, up23 = (ud->dpat[k] >> 2) & 3;
                    int32_t go0 = (int32_t)gd->odd0[k], go1 = (int32_t)gd->odd1[k];
                    int32_t uo0 = (int32_t)ud->odd0[k], uo1 = (int32_t)ud->odd1[k];
                    q4_lane_w_t gw01 = q4_lane_wscale(q4_lane_wload(gw), go0);
                    q4_lane_w_t gw23 = q4_lane_wscale(q4_lane_wload(gw + 16u), go1);
                    q4_lane_w_t uw01 = q4_lane_wscale(q4_lane_wload(uw), uo0);
                    q4_lane_w_t uw23 = q4_lane_wscale(q4_lane_wload(uw + 16u), uo1);
                    for (int t = 0; t < 4; ++t) {
                        const int8_t *aq = q8a[t] + off;
                        const int16_t *qs = q8sum[t] + si;
                        int32_t gc01 = (int32_t)qs[4 + gp01], gc23 = (int32_t)qs[8 + gp23];
                        int32_t uc01 = (int32_t)qs[4 + up01], uc23 = (int32_t)qs[8 + up23];
                        gl[t] = q4_lane_dot_acc(gl[t], gw01, aq);
                        gl[t] = q4_lane_dot_acc(gl[t], gw23, aq + 16u);
                        ul[t] = q4_lane_dot_acc(ul[t], uw01, aq);
                        ul[t] = q4_lane_dot_acc(ul[t], uw23, aq + 16u);
                        gc[t] += go0 * gc01 + go1 * gc23;
                        uc[t] += uo0 * uc01 + uo1 * uc23;
                    }
                }
                for (int t = 0; t < 4; ++t) {
                    ga[t] = 8 * q4_lane_sum(gl[t]) + gc[t];
                    ua[t] = 8 * q4_lane_sum(ul[t]) + uc[t];
                }
            }
        } else {
            for (uint32_t ib = 0; ib < 8u; ++ib) {
                uint64_t off = bi * 256u + ib * 32u;
                const int8_t *gw = gd->w + off;
                const int8_t *uw = ud->w + off;
                uint32_t k = (uint32_t)(bi * 8u + ib);
                uint64_t si = (uint64_t)k * 12u;
                int gp01 = gd->dpat[k] & 3, gp23 = (gd->dpat[k] >> 2) & 3;
                int up01 = ud->dpat[k] & 3, up23 = (ud->dpat[k] >> 2) & 3;
                int32_t go0 = (int32_t)gd->odd0[k], go1 = (int32_t)gd->odd1[k];
                int32_t uo0 = (int32_t)ud->odd0[k], uo1 = (int32_t)ud->odd1[k];
                for (int t = 0; t < 4; ++t) {
                    const int8_t *aq = q8a[t] + off;
                    const int16_t *qs = q8sum[t] + si;
                    int32_t gc01 = (int32_t)qs[4 + gp01], gc23 = (int32_t)qs[8 + gp23];
                    int32_t uc01 = (int32_t)qs[4 + up01], uc23 = (int32_t)qs[8 + up23];
                    int32_t gv01 = q4_dec_sum16(gw, aq);
                    int32_t gv23 = q4_dec_sum16(gw + 16u, aq + 16u);
                    int32_t uv01 = q4_dec_sum16(uw, aq);
                    int32_t uv23 = q4_dec_sum16(uw + 16u, aq + 16u);
                    ga[t] += go0 * (8 * gv01 + gc01) + go1 * (8 * gv23 + gc23);
                    ua[t] += uo0 * (8 * uv01 + uc01) + uo1 * (8 * uv23 + uc23);
                }
            }
        }
        double gdsc = (double)gd->d[bi] * 0.125;
        double udsc = (double)ud->d[bi] * 0.125;
        for (int t = 0; t < 4; ++t) {
            double qv = (double)qda[t][bi];
            gsumf[t] += (gdsc * (double)ga[t]) * qv;
            usumf[t] += (udsc * (double)ua[t]) * qv;
        }
    }
    for (int t = 0; t < 4; ++t) { gout[t] = (float)gsumf[t]; uout[t] = (float)usumf[t]; }
}

Q4_DOT4_TARGET static void q4_dec_dot1_iq1m_gu(const Q4DecodedRow *gd, const Q4DecodedRow *ud,
                                                const int8_t *q8, const float *qd,
                                                const int16_t *q8sum, float *gout, float *uout, int lane) {
    uint64_t blocks = gd->blocks;
    double gsumf = 0.0, usumf = 0.0;
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        int32_t ga = 0, ua = 0;
        if (lane) {
            int corr = q4_iq1m_corr_enabled();
            q4_lane_t gl = q4_lane_zero(), ul = q4_lane_zero();
            if (corr) {
#if defined(Q4_USE_AVX2)
                for (uint32_t ib = 0; ib < 8u; ++ib) {
                    uint64_t off = bi * 256u + ib * 32u;
                    uint32_t k = (uint32_t)(bi * 8u + ib);
                    int32_t go0 = (int32_t)gd->odd0[k], go1 = (int32_t)gd->odd1[k];
                    int32_t uo0 = (int32_t)ud->odd0[k], uo1 = (int32_t)ud->odd1[k];
                    const int8_t *gcf = gd->ccoef + (uint64_t)k * 4u;
                    const int8_t *ucf = ud->ccoef + (uint64_t)k * 4u;
                    q4_lane_w_t gw01 = q4_lane_waddoff(q4_lane_wscale(q4_lane_wload(gd->w + off), go0 * 8), gcf[0], gcf[1]);
                    q4_lane_w_t gw23 = q4_lane_waddoff(q4_lane_wscale(q4_lane_wload(gd->w + off + 16u), go1 * 8), gcf[2], gcf[3]);
                    q4_lane_w_t uw01 = q4_lane_waddoff(q4_lane_wscale(q4_lane_wload(ud->w + off), uo0 * 8), ucf[0], ucf[1]);
                    q4_lane_w_t uw23 = q4_lane_waddoff(q4_lane_wscale(q4_lane_wload(ud->w + off + 16u), uo1 * 8), ucf[2], ucf[3]);
                    const int8_t *aq = q8 + off;
                    gl = q4_lane_dot_acc(gl, gw01, aq);
                    gl = q4_lane_dot_acc(gl, gw23, aq + 16u);
                    ul = q4_lane_dot_acc(ul, uw01, aq);
                    ul = q4_lane_dot_acc(ul, uw23, aq + 16u);
                }
                ga = q4_lane_sum(gl);
                ua = q4_lane_sum(ul);
#else
                int32_t gc = 0, uc = 0;
                for (uint32_t ib = 0; ib < 8u; ++ib) {
                    uint64_t off = bi * 256u + ib * 32u;
                    uint32_t k = (uint32_t)(bi * 8u + ib);
                    uint64_t si = (uint64_t)k * 12u;
                    int32_t go0 = (int32_t)gd->odd0[k], go1 = (int32_t)gd->odd1[k];
                    int32_t uo0 = (int32_t)ud->odd0[k], uo1 = (int32_t)ud->odd1[k];
                    const int8_t *gcf = gd->ccoef + (uint64_t)k * 4u;
                    const int8_t *ucf = ud->ccoef + (uint64_t)k * 4u;
                    q4_lane_w_t gw01 = q4_lane_wscale(q4_lane_wload(gd->w + off), go0 * 8);
                    q4_lane_w_t gw23 = q4_lane_wscale(q4_lane_wload(gd->w + off + 16u), go1 * 8);
                    q4_lane_w_t uw01 = q4_lane_wscale(q4_lane_wload(ud->w + off), uo0 * 8);
                    q4_lane_w_t uw23 = q4_lane_wscale(q4_lane_wload(ud->w + off + 16u), uo1 * 8);
                    const int8_t *aq = q8 + off;
                    gl = q4_lane_dot_acc(gl, gw01, aq);
                    gl = q4_lane_dot_acc(gl, gw23, aq + 16u);
                    ul = q4_lane_dot_acc(ul, uw01, aq);
                    ul = q4_lane_dot_acc(ul, uw23, aq + 16u);
                    int32_t s0 = (int32_t)q8sum[si + 0u], s1 = (int32_t)q8sum[si + 1u];
                    int32_t s2 = (int32_t)q8sum[si + 2u], s3 = (int32_t)q8sum[si + 3u];
                    gc += gcf[0] * s0 + gcf[1] * s1 + gcf[2] * s2 + gcf[3] * s3;
                    uc += ucf[0] * s0 + ucf[1] * s1 + ucf[2] * s2 + ucf[3] * s3;
                }
                ga = q4_lane_sum(gl) + gc;
                ua = q4_lane_sum(ul) + uc;
#endif
            } else {
                int32_t gc = 0, uc = 0;
                for (uint32_t ib = 0; ib < 8u; ++ib) {
                    uint64_t off = bi * 256u + ib * 32u;
                    uint32_t k = (uint32_t)(bi * 8u + ib);
                    uint64_t si = (uint64_t)k * 12u;
                    const int8_t *aq = q8 + off;
                    int gp01 = gd->dpat[k] & 3, gp23 = (gd->dpat[k] >> 2) & 3;
                    int up01 = ud->dpat[k] & 3, up23 = (ud->dpat[k] >> 2) & 3;
                    int32_t go0 = (int32_t)gd->odd0[k], go1 = (int32_t)gd->odd1[k];
                    int32_t uo0 = (int32_t)ud->odd0[k], uo1 = (int32_t)ud->odd1[k];
                    q4_lane_w_t gw01 = q4_lane_wscale(q4_lane_wload(gd->w + off), go0);
                    q4_lane_w_t gw23 = q4_lane_wscale(q4_lane_wload(gd->w + off + 16u), go1);
                    q4_lane_w_t uw01 = q4_lane_wscale(q4_lane_wload(ud->w + off), uo0);
                    q4_lane_w_t uw23 = q4_lane_wscale(q4_lane_wload(ud->w + off + 16u), uo1);
                    int32_t gc01 = (int32_t)q8sum[si + 4u + (uint64_t)gp01];
                    int32_t gc23 = (int32_t)q8sum[si + 8u + (uint64_t)gp23];
                    int32_t uc01 = (int32_t)q8sum[si + 4u + (uint64_t)up01];
                    int32_t uc23 = (int32_t)q8sum[si + 8u + (uint64_t)up23];
                    gl = q4_lane_dot_acc(gl, gw01, aq);
                    gl = q4_lane_dot_acc(gl, gw23, aq + 16u);
                    ul = q4_lane_dot_acc(ul, uw01, aq);
                    ul = q4_lane_dot_acc(ul, uw23, aq + 16u);
                    gc += go0 * gc01 + go1 * gc23;
                    uc += uo0 * uc01 + uo1 * uc23;
                }
                ga = 8 * q4_lane_sum(gl) + gc;
                ua = 8 * q4_lane_sum(ul) + uc;
            }
        } else {
            for (uint32_t ib = 0; ib < 8u; ++ib) {
                uint64_t off = bi * 256u + ib * 32u;
                uint32_t k = (uint32_t)(bi * 8u + ib);
                uint64_t si = (uint64_t)k * 12u;
                const int8_t *aq = q8 + off;
                int gp01 = gd->dpat[k] & 3, gp23 = (gd->dpat[k] >> 2) & 3;
                int up01 = ud->dpat[k] & 3, up23 = (ud->dpat[k] >> 2) & 3;
                int32_t go0 = (int32_t)gd->odd0[k], go1 = (int32_t)gd->odd1[k];
                int32_t uo0 = (int32_t)ud->odd0[k], uo1 = (int32_t)ud->odd1[k];
                int32_t gc01 = (int32_t)q8sum[si + 4u + (uint64_t)gp01];
                int32_t gc23 = (int32_t)q8sum[si + 8u + (uint64_t)gp23];
                int32_t uc01 = (int32_t)q8sum[si + 4u + (uint64_t)up01];
                int32_t uc23 = (int32_t)q8sum[si + 8u + (uint64_t)up23];
                int32_t gv01 = q4_dec_sum16(gd->w + off, aq);
                int32_t gv23 = q4_dec_sum16(gd->w + off + 16u, aq + 16u);
                int32_t uv01 = q4_dec_sum16(ud->w + off, aq);
                int32_t uv23 = q4_dec_sum16(ud->w + off + 16u, aq + 16u);
                ga += go0 * (8 * gv01 + gc01) + go1 * (8 * gv23 + gc23);
                ua += uo0 * (8 * uv01 + uc01) + uo1 * (8 * uv23 + uc23);
            }
        }
        double gdsc = (double)gd->d[bi] * 0.125;
        double udsc = (double)ud->d[bi] * 0.125;
        gsumf += (gdsc * (double)ga) * (double)qd[bi];
        usumf += (udsc * (double)ua) * (double)qd[bi];
    }
    *gout = (float)gsumf;
    *uout = (float)usumf;
}

typedef struct {
    int op;
    const uint8_t *w;
    uint64_t gate_base, up_base;
    uint64_t stride, rb;
    uint64_t cnt;
    const int8_t **q8p;
    const float **qdp;
    const int16_t **bsp;
    const int16_t **ssp;
    float *gh;
    float *uh;
} Q4MoeGateCtx;

static void q4_moe_gate_row(void *vc, uint64_t r) {
    Q4MoeGateCtx *c = (Q4MoeGateCtx *)vc;
    uint64_t goff = c->gate_base + r * c->rb;
    uint64_t uoff = c->up_base + r * c->rb;
    int row_once = q4_row_decode_once_enabled() && q4_sdot_enabled() && !q4_moe_dot8_enabled() &&
                   (c->op == Q4_OP_IQ1S || c->op == Q4_OP_IQ1M || c->op == Q4_OP_IQ2XXS);
    int gufuse = row_once && c->op == Q4_OP_IQ1M && c->ssp &&
                 q4_iq1m_intacc_enabled() && q4_iq1m_gufuse_enabled();
    Q4DecodedRow gdr, udr;
    if (row_once) {
        q4_row_decode(&gdr, c->op, c->w, goff, 2048u);
        q4_row_decode(&udr, c->op, c->w, uoff, 2048u);
    }
    uint64_t base0 = 0;
    if (q4_moe_dot8_enabled()) {
        for (; base0 + 8u <= c->cnt; base0 += 8u) {
            const int8_t *q8s[8];
            const float *qds[8];
            const int16_t *bss[8];
            for (int t = 0; t < 8; ++t) {
                q8s[t] = c->q8p[base0 + (uint64_t)t];
                qds[t] = c->qdp[base0 + (uint64_t)t];
                bss[t] = c->bsp[base0 + (uint64_t)t];
            }
            float g[8], u[8];
            if (c->op == Q4_OP_IQ1S) {
                q4_dot8_iq1s(c->w, goff, 2048u, q8s, qds, bss, g);
                q4_dot8_iq1s(c->w, uoff, 2048u, q8s, qds, bss, u);
            } else if (c->op == Q4_OP_IQ1M) {
                q4_dot8_iq1m(c->w, goff, 2048u, q8s, qds, bss, g);
                q4_dot8_iq1m(c->w, uoff, 2048u, q8s, qds, bss, u);
            } else {
                q4_dot8_iq2xxs(c->w, goff, 2048u, q8s, qds, bss, g);
                q4_dot8_iq2xxs(c->w, uoff, 2048u, q8s, qds, bss, u);
            }
            for (uint64_t t = 0; t < 8u; ++t) {
                c->gh[(base0 + t) * 512u + r] = g[t];
                c->uh[(base0 + t) * 512u + r] = u[t];
            }
        }
    }
    if (row_once && q4_moe_dec_dot8_enabled()) {
        for (; base0 + 8u <= c->cnt; base0 += 8u) {
            const int8_t *q8s[8];
            const float *qds[8];
            const int16_t *bss[8];
            for (int t = 0; t < 8; ++t) {
                q8s[t] = c->q8p[base0 + (uint64_t)t];
                qds[t] = c->qdp[base0 + (uint64_t)t];
                bss[t] = c->bsp[base0 + (uint64_t)t];
            }
            float g[8], u[8];
            const int16_t *sss[8] = {NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL};
            if (c->ssp) for (int t = 0; t < 8; ++t) sss[t] = c->ssp[base0 + (uint64_t)t];
            q4_dec_dot8(&gdr, q8s, qds, bss, sss, g);
            q4_dec_dot8(&udr, q8s, qds, bss, sss, u);
            for (uint64_t t = 0; t < 8u; ++t) {
                c->gh[(base0 + t) * 512u + r] = g[t];
                c->uh[(base0 + t) * 512u + r] = u[t];
            }
        }
    }
    for (; base0 + 4u <= c->cnt; base0 += 4u) {
        const int8_t *q8s[4];
        const float *qds[4];
        const int16_t *bss[4];
        for (int t = 0; t < 4; ++t) {
            q8s[t] = c->q8p[base0 + (uint64_t)t];
            qds[t] = c->qdp[base0 + (uint64_t)t];
            bss[t] = c->bsp[base0 + (uint64_t)t];
        }
        float g[4], u[4];
        const int16_t *sss[4] = {NULL, NULL, NULL, NULL};
        if (c->ssp) for (int t = 0; t < 4; ++t) sss[t] = c->ssp[base0 + (uint64_t)t];
        if (gufuse) {
            q4_dec_dot4_iq1m_gu(&gdr, &udr, q8s, qds, sss, g, u, q4_iq1m_lane_enabled());
        } else if (row_once) {
            q4_dec_dot4(&gdr, q8s, qds, bss, sss, g);
            q4_dec_dot4(&udr, q8s, qds, bss, sss, u);
        } else if (c->op == Q4_OP_IQ1S) {
            if (q4_iq1s_wide_enabled()) {
                q4_dot4_iq1s_wide(c->w, goff, 2048u, q8s, qds, bss, g);
                q4_dot4_iq1s_wide(c->w, uoff, 2048u, q8s, qds, bss, u);
            } else {
                q4_dot4_iq1s(c->w, goff, 2048u, q8s, qds, bss, g);
                q4_dot4_iq1s(c->w, uoff, 2048u, q8s, qds, bss, u);
            }
        } else if (c->op == Q4_OP_IQ1M) {
            if (c->ssp) {
                const int16_t **qs = c->ssp + base0;
                if (q4_iq1m_f32_enabled()) {
                    q4_dot4_iq1m_f32_sum(c->w, goff, 2048u, q8s, qds, bss, qs, g);
                    q4_dot4_iq1m_f32_sum(c->w, uoff, 2048u, q8s, qds, bss, qs, u);
                } else {
                    q4_dot4_iq1m_sum(c->w, goff, 2048u, q8s, qds, bss, qs, g);
                    q4_dot4_iq1m_sum(c->w, uoff, 2048u, q8s, qds, bss, qs, u);
                }
            } else if (q4_iq1m_f32_enabled()) {
                q4_dot4_iq1m_f32(c->w, goff, 2048u, q8s, qds, bss, g);
                q4_dot4_iq1m_f32(c->w, uoff, 2048u, q8s, qds, bss, u);
            } else {
                q4_dot4_iq1m(c->w, goff, 2048u, q8s, qds, bss, g);
                q4_dot4_iq1m(c->w, uoff, 2048u, q8s, qds, bss, u);
            }
        } else {
            if (q4_iq2xxs_wide_enabled()) {
                q4_dot4_iq2xxs_wide(c->w, goff, 2048u, q8s, qds, bss, g);
                q4_dot4_iq2xxs_wide(c->w, uoff, 2048u, q8s, qds, bss, u);
            } else {
                q4_dot4_iq2xxs(c->w, goff, 2048u, q8s, qds, bss, g);
                q4_dot4_iq2xxs(c->w, uoff, 2048u, q8s, qds, bss, u);
            }
        }
        for (uint64_t t = 0; t < 4u; ++t) {
            c->gh[(base0 + t) * 512u + r] = g[t];
            c->uh[(base0 + t) * 512u + r] = u[t];
        }
    }
    for (; base0 < c->cnt; ++base0) {
        const int8_t *q8 = c->q8p[base0];
        const float *qd = c->qdp[base0];
        const int16_t *bs = c->bsp[base0];
        float g, u;
        if (gufuse && q4_dec_rem_enabled()) {
            q4_dec_dot1_iq1m_gu(&gdr, &udr, q8, qd, c->ssp[base0], &g, &u, q4_iq1m_lane_enabled());
        } else if (row_once && q4_dec_rem_enabled()) {
            const int16_t *ss = c->ssp ? c->ssp[base0] : NULL;
            g = q4_dec_dot1(&gdr, q8, qd, bs, ss);
            u = q4_dec_dot1(&udr, q8, qd, bs, ss);
        } else if (c->op == Q4_OP_IQ1S) {
            g = q4_dot_iq1s_q8_row(c->w, goff, 2048u, q8, qd, bs);
            u = q4_dot_iq1s_q8_row(c->w, uoff, 2048u, q8, qd, bs);
        } else if (c->op == Q4_OP_IQ1M) {
            if (c->ssp) {
                g = q4_dot_iq1m_q8_row_sum(c->w, goff, 2048u, q8, qd, c->ssp[base0]);
                u = q4_dot_iq1m_q8_row_sum(c->w, uoff, 2048u, q8, qd, c->ssp[base0]);
            } else {
                g = q4_dot_iq1m_q8_row(c->w, goff, 2048u, q8, qd, bs);
                u = q4_dot_iq1m_q8_row(c->w, uoff, 2048u, q8, qd, bs);
            }
        } else {
            g = q4_dot_iq2xxs_q8_row(c->w, goff, 2048u, q8, qd, bs);
            u = q4_dot_iq2xxs_q8_row(c->w, uoff, 2048u, q8, qd, bs);
        }
        c->gh[base0 * 512u + r] = g;
        c->uh[base0 * 512u + r] = u;
    }
}

typedef struct {
    int op;
    const uint8_t *w;
    uint64_t down_base, stride, rb;
    uint64_t cnt;
    const int8_t **q8p;
    const float **qdp;
    const int16_t **bsp;
    const int16_t **ssp;
    const float *wl;
    const uint16_t *tok;
    float *out;
} Q4MoeDownCtx;

static void q4_moe_down_row(void *vc, uint64_t r) {
    Q4MoeDownCtx *c = (Q4MoeDownCtx *)vc;
    uint64_t roff = c->down_base + r * c->rb;
    int row_once = q4_row_decode_once_enabled() && q4_sdot_enabled() && !q4_moe_dot8_enabled() &&
                   (c->op == Q4_OP_IQ2XXS || c->op == Q4_OP_IQ2XS);
    Q4DecodedRow ddr;
    if (row_once) q4_row_decode(&ddr, c->op, c->w, roff, 512u);
    uint64_t base0 = 0;
    if (q4_moe_dot8_enabled()) {
        for (; base0 + 8u <= c->cnt; base0 += 8u) {
            const int8_t *q8s[8];
            const float *qds[8];
            const int16_t *bss[8];
            for (int t = 0; t < 8; ++t) {
                q8s[t] = c->q8p[base0 + (uint64_t)t];
                qds[t] = c->qdp[base0 + (uint64_t)t];
                bss[t] = c->bsp[base0 + (uint64_t)t];
            }
            float v[8];
            if (c->op == Q4_OP_IQ2XXS) q4_dot8_iq2xxs(c->w, roff, 512u, q8s, qds, bss, v);
            else q4_dot8_iq2xs(c->w, roff, 512u, q8s, qds, bss, v);
            for (uint64_t t = 0; t < 8u; ++t) {
                uint64_t idx = base0 + t;
                c->out[(uint64_t)c->tok[idx] * 2048u + r] += c->wl[idx] * v[t];
            }
        }
    }
    if (row_once && q4_moe_dec_dot8_enabled()) {
        for (; base0 + 8u <= c->cnt; base0 += 8u) {
            const int8_t *q8s[8];
            const float *qds[8];
            const int16_t *bss[8];
            for (int t = 0; t < 8; ++t) {
                q8s[t] = c->q8p[base0 + (uint64_t)t];
                qds[t] = c->qdp[base0 + (uint64_t)t];
                bss[t] = c->bsp[base0 + (uint64_t)t];
            }
            float v[8];
            const int16_t *sss[8] = {NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL};
            if (c->ssp) for (int t = 0; t < 8; ++t) sss[t] = c->ssp[base0 + (uint64_t)t];
            q4_dec_dot8(&ddr, q8s, qds, bss, sss, v);
            for (uint64_t t = 0; t < 8u; ++t) {
                uint64_t idx = base0 + t;
                c->out[(uint64_t)c->tok[idx] * 2048u + r] += c->wl[idx] * v[t];
            }
        }
    }
    for (; base0 + 4u <= c->cnt; base0 += 4u) {
        const int8_t *q8s[4];
        const float *qds[4];
        const int16_t *bss[4];
        for (int t = 0; t < 4; ++t) {
            q8s[t] = c->q8p[base0 + (uint64_t)t];
            qds[t] = c->qdp[base0 + (uint64_t)t];
            bss[t] = c->bsp[base0 + (uint64_t)t];
        }
        float v[4];
        const int16_t *sss[4] = {NULL, NULL, NULL, NULL};
        if (c->ssp) for (int t = 0; t < 4; ++t) sss[t] = c->ssp[base0 + (uint64_t)t];
        if (row_once) {
            q4_dec_dot4(&ddr, q8s, qds, bss, sss, v);
        } else if (c->op == Q4_OP_IQ2XXS) {
            if (q4_iq2xxs_wide_enabled()) q4_dot4_iq2xxs_wide(c->w, roff, 512u, q8s, qds, bss, v);
            else q4_dot4_iq2xxs(c->w, roff, 512u, q8s, qds, bss, v);
        }
        else if (q4_iq2xs_f32_enabled()) q4_dot4_iq2xs_f32(c->w, roff, 512u, q8s, qds, bss, v);
        else q4_dot4_iq2xs(c->w, roff, 512u, q8s, qds, bss, v);
        for (uint64_t t = 0; t < 4u; ++t) {
            uint64_t idx = base0 + t;
            c->out[(uint64_t)c->tok[idx] * 2048u + r] += c->wl[idx] * v[t];
        }
    }
    for (; base0 < c->cnt; ++base0) {
        float v;
        if (row_once && q4_dec_rem_enabled()) v = q4_dec_dot1(&ddr, c->q8p[base0], c->qdp[base0], c->bsp[base0], NULL);
        else if (c->op == Q4_OP_IQ2XXS) v = q4_dot_iq2xxs_q8_row(c->w, roff, 512u, c->q8p[base0], c->qdp[base0], c->bsp[base0]);
        else v = q4_dot_iq2xs_q8_row(c->w, roff, 512u, c->q8p[base0], c->qdp[base0], c->bsp[base0]);
        c->out[(uint64_t)c->tok[base0] * 2048u + r] += c->wl[base0] * v;
    }
}

static __thread float *q4_tile_buf = NULL;
static __thread size_t q4_tile_buf_cap = 0;

static void q4_moe_down_tile(void *vc, uint64_t tb) {
    Q4MoeDownCtx *c = (Q4MoeDownCtx *)vc;
    int T = q4_down_tile_width();
    uint64_t r0 = tb * (uint64_t)T;
    uint64_t r1 = r0 + (uint64_t)T;
    if (r1 > 2048u) r1 = 2048u;
    uint64_t kk_n = r1 - r0;
    size_t need = (size_t)c->cnt * (size_t)T;
    if (q4_tile_buf_cap < need) {
        free(q4_tile_buf);
        q4_tile_buf = (float *)malloc(need * sizeof(float));
        q4_tile_buf_cap = q4_tile_buf ? need : 0;
        if (!q4_tile_buf) return;
    }
    float *buf = q4_tile_buf;
    int row_once = q4_row_decode_once_enabled() && q4_sdot_enabled() && !q4_moe_dot8_enabled() &&
                   (c->op == Q4_OP_IQ2XXS || c->op == Q4_OP_IQ2XS);
    for (uint64_t kk = 0; kk < kk_n; ++kk) {
        uint64_t r = r0 + kk;
        uint64_t roff = c->down_base + r * c->rb;
        Q4DecodedRow ddr;
        if (row_once) q4_row_decode(&ddr, c->op, c->w, roff, 512u);
        uint64_t base0 = 0;
        if (q4_moe_dot8_enabled()) {
            for (; base0 + 8u <= c->cnt; base0 += 8u) {
                const int8_t *q8s[8]; const float *qds[8]; const int16_t *bss[8];
                for (int t = 0; t < 8; ++t) {
                    q8s[t] = c->q8p[base0 + (uint64_t)t]; qds[t] = c->qdp[base0 + (uint64_t)t]; bss[t] = c->bsp[base0 + (uint64_t)t];
                }
                float v[8];
                if (c->op == Q4_OP_IQ2XXS) q4_dot8_iq2xxs(c->w, roff, 512u, q8s, qds, bss, v);
                else q4_dot8_iq2xs(c->w, roff, 512u, q8s, qds, bss, v);
                for (uint64_t t = 0; t < 8u; ++t) buf[(base0 + t) * (uint64_t)T + kk] = v[t];
            }
        }
        if (row_once && q4_moe_dec_dot8_enabled()) {
            for (; base0 + 8u <= c->cnt; base0 += 8u) {
                const int8_t *q8s[8]; const float *qds[8]; const int16_t *bss[8];
                for (int t = 0; t < 8; ++t) {
                    q8s[t] = c->q8p[base0 + (uint64_t)t]; qds[t] = c->qdp[base0 + (uint64_t)t]; bss[t] = c->bsp[base0 + (uint64_t)t];
                }
                float v[8];
                const int16_t *sss[8] = {NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL};
                if (c->ssp) for (int t = 0; t < 8; ++t) sss[t] = c->ssp[base0 + (uint64_t)t];
                q4_dec_dot8(&ddr, q8s, qds, bss, sss, v);
                for (uint64_t t = 0; t < 8u; ++t) buf[(base0 + t) * (uint64_t)T + kk] = v[t];
            }
        }
        for (; base0 + 4u <= c->cnt; base0 += 4u) {
            const int8_t *q8s[4]; const float *qds[4]; const int16_t *bss[4];
            for (int t = 0; t < 4; ++t) {
                q8s[t] = c->q8p[base0 + (uint64_t)t]; qds[t] = c->qdp[base0 + (uint64_t)t]; bss[t] = c->bsp[base0 + (uint64_t)t];
            }
            float v[4];
            const int16_t *sss[4] = {NULL, NULL, NULL, NULL};
            if (c->ssp) for (int t = 0; t < 4; ++t) sss[t] = c->ssp[base0 + (uint64_t)t];
            if (row_once) q4_dec_dot4(&ddr, q8s, qds, bss, sss, v);
            else if (c->op == Q4_OP_IQ2XXS) {
                if (q4_iq2xxs_wide_enabled()) q4_dot4_iq2xxs_wide(c->w, roff, 512u, q8s, qds, bss, v);
                else q4_dot4_iq2xxs(c->w, roff, 512u, q8s, qds, bss, v);
            } else if (q4_iq2xs_f32_enabled()) q4_dot4_iq2xs_f32(c->w, roff, 512u, q8s, qds, bss, v);
            else q4_dot4_iq2xs(c->w, roff, 512u, q8s, qds, bss, v);
            for (uint64_t t = 0; t < 4u; ++t) buf[(base0 + t) * (uint64_t)T + kk] = v[t];
        }
        for (; base0 < c->cnt; ++base0) {
            float v;
            if (row_once && q4_dec_rem_enabled()) v = q4_dec_dot1(&ddr, c->q8p[base0], c->qdp[base0], c->bsp[base0], NULL);
            else if (c->op == Q4_OP_IQ2XXS) v = q4_dot_iq2xxs_q8_row(c->w, roff, 512u, c->q8p[base0], c->qdp[base0], c->bsp[base0]);
            else v = q4_dot_iq2xs_q8_row(c->w, roff, 512u, c->q8p[base0], c->qdp[base0], c->bsp[base0]);
            buf[base0 * (uint64_t)T + kk] = v;
        }
    }
    for (uint64_t t = 0; t < c->cnt; ++t) {
        float wl = c->wl[t];
        float *o = c->out + (uint64_t)c->tok[t] * 2048u + r0;
        const float *s = buf + t * (uint64_t)T;
        for (uint64_t kk = 0; kk < kk_n; ++kk) o[kk] += wl * s[kk];
    }
}

static int q4_moe_hq_par_enabled(void) {
    static int mode = -1;
    if (mode < 0) { const char *e = getenv("Q4_MOE_HQ_PAR"); mode = (e && e[0] == '0') ? 0 : 1; }
    return mode;
}

typedef struct {
    int down_op;
    const float *gh;
    const float *uh;
    int8_t *hq8;
    float *hqd;
    int16_t *hbs;
    const int8_t **hq8p;
    const float **hqdp;
    const int16_t **hbsp;
    int16_t *hsum;
    const int16_t **hsp;
} Q4MoeHQuantCtx;

static void q4_moe_hquant_row(void *vc, uint64_t i) {
    Q4MoeHQuantCtx *c = (Q4MoeHQuantCtx *)vc;
    float hid[512];
    const float *gp = c->gh + i * 512u;
    const float *up = c->uh + i * 512u;
    for (uint64_t r = 0; r < 512u; ++r) {
        float gv = gp[r];
        hid[r] = (gv / (1.0f + expf(-gv))) * up[r];
    }
    q4_c_quant_q8_k(hid, 512u, c->hq8 + i * 512u, c->hqd + i * 2u, c->hbs + i * 32u);
    c->hq8p[i] = c->hq8 + i * 512u;
    c->hqdp[i] = c->hqd + i * 2u;
    c->hbsp[i] = c->hbs + i * 32u;
    if (c->hsum) { q4_iq1m_sum8_fill(c->hq8 + i * 512u, 512u, c->hsum + i * 192u); c->hsp[i] = c->hsum + i * 192u; }
}

extern int q4_gpu_moe_groups(const uint8_t *w, size_t wlen,
    uint64_t w_gate, uint64_t w_up, uint64_t w_down,
    uint64_t gate_stride, uint64_t down_stride,
    int gate_sel, int down_sel,
    const int8_t *q8all, const float *qdall, const int16_t *bsall,
    const uint16_t *etok, const float *ew, const uint64_t *eoff,
    uint64_t B, uint64_t threshold, float *out);
extern int q4_accel_moe_enabled_for_layer(uint64_t il, uint64_t B);
extern int q4_accel_moe_hot_index(uint64_t e);
extern int q4_accel_moe_hot_count(void);
extern int q4_accel_moe_gate_up(const float *x, uint64_t B, float *out);

static uint64_t g_moe_stat_new = 0;
static uint64_t g_moe_stat_experts = 0;
static uint64_t g_moe_stat_bytes = 0;
static uint64_t g_moe_stat_ns = 0;
static uint64_t g_moe_quant_ns = 0;
static uint64_t g_moe_group_ns = 0;
static uint64_t g_moe_gather_ns = 0;
static uint64_t g_moe_hquant_ns = 0;
static uint64_t g_moe_gate_ns = 0;
static uint64_t g_moe_down_ns = 0;
static uint64_t g_moe_spin_gate_ns = 0;
static uint64_t g_moe_spin_down_ns = 0;
static uint64_t g_moe_gate_bar = 0;
static uint64_t g_moe_down_bar = 0;
static uint64_t g_moe_gt_ns[4], g_moe_dt_ns[4];
static uint64_t g_moe_gt_tok[4], g_moe_dt_tok[4];
static uint64_t g_moe_gt_calls[4], g_moe_dt_calls[4];
static int q4_moe_op_idx(int op) {
    return op == Q4_OP_IQ1S ? 0 : (op == Q4_OP_IQ1M ? 1 : (op == Q4_OP_IQ2XXS ? 2 : 3));
}
void q4_moe_pref_stats_reset(void) {
    g_moe_stat_new = 0; g_moe_stat_experts = 0; g_moe_stat_bytes = 0; g_moe_stat_ns = 0;
    g_moe_quant_ns = 0; g_moe_group_ns = 0; g_moe_gather_ns = 0; g_moe_hquant_ns = 0;
    g_moe_gate_ns = 0; g_moe_down_ns = 0; g_moe_spin_gate_ns = 0; g_moe_spin_down_ns = 0;
    g_moe_gate_bar = 0; g_moe_down_bar = 0;
    memset(g_moe_gt_ns, 0, sizeof g_moe_gt_ns);
    memset(g_moe_dt_ns, 0, sizeof g_moe_dt_ns);
    memset(g_moe_gt_tok, 0, sizeof g_moe_gt_tok);
    memset(g_moe_dt_tok, 0, sizeof g_moe_dt_tok);
    memset(g_moe_gt_calls, 0, sizeof g_moe_gt_calls);
    memset(g_moe_dt_calls, 0, sizeof g_moe_dt_calls);
}
void q4_moe_pref_stats_print(void) {
    double bpt = g_moe_stat_new ? (double)g_moe_stat_bytes / (double)g_moe_stat_new : 0.0;
    double ms = (double)g_moe_stat_ns / 1e6;
    double floor_ms = (double)g_moe_stat_bytes / 7.9e6;
    double bpt_mb = bpt / 1e6;
    fprintf(stderr, "prefill_moe_profile: new=%llu experts=%llu bytes=%llu bytes_per_tok=%.1f (%.3f MB) moe_ms=%.1f floor_ms_at_7.9GBps=%.1f floor_ms_per_tok=%.3f\n",
            (unsigned long long)g_moe_stat_new, (unsigned long long)g_moe_stat_experts,
            (unsigned long long)g_moe_stat_bytes, bpt, bpt_mb, ms, floor_ms,
            g_moe_stat_new ? floor_ms / (double)g_moe_stat_new : 0.0);
    fprintf(stderr, "prefill_moe_detail: route_quant_ms=%.1f group_ms=%.1f gather_ms=%.1f hquant_ms=%.1f gateup_ms=%.1f down_ms=%.1f gate_spin_ms=%.1f down_spin_ms=%.1f flags=%llu/%llu\n",
            (double)g_moe_quant_ns / 1e6, (double)g_moe_group_ns / 1e6,
            (double)g_moe_gather_ns / 1e6, (double)g_moe_hquant_ns / 1e6,
            (double)g_moe_gate_ns / 1e6, (double)g_moe_down_ns / 1e6,
            (double)g_moe_spin_gate_ns / 1e6, (double)g_moe_spin_down_ns / 1e6,
            (unsigned long long)g_moe_gate_bar, (unsigned long long)g_moe_down_bar);
    fprintf(stderr, "prefill_moe_types: IQ1S gate_ms=%.1f gmac=%.1f gmac_s=%.2f | IQ1M gate_ms=%.1f gmac=%.1f gmac_s=%.2f | IQ2XXS gate_ms=%.1f gmac=%.1f gmac_s=%.2f down_ms=%.1f gmac=%.1f gmac_s=%.2f | IQ2XS down_ms=%.1f gmac=%.1f gmac_s=%.2f | tot_ms=%.1f tot_gmac=%.1f tot_gmac_s=%.2f\n",
            (double)g_moe_gt_ns[0] / 1e6, (double)g_moe_gt_tok[0] * 2.0 * 512.0 * 2048.0 / 1e9,
            g_moe_gt_ns[0] ? (double)g_moe_gt_tok[0] * 2.0 * 512.0 * 2048.0 / (double)g_moe_gt_ns[0] : 0.0,
            (double)g_moe_gt_ns[1] / 1e6, (double)g_moe_gt_tok[1] * 2.0 * 512.0 * 2048.0 / 1e9,
            g_moe_gt_ns[1] ? (double)g_moe_gt_tok[1] * 2.0 * 512.0 * 2048.0 / (double)g_moe_gt_ns[1] : 0.0,
            (double)g_moe_gt_ns[2] / 1e6, (double)g_moe_gt_tok[2] * 2.0 * 512.0 * 2048.0 / 1e9,
            g_moe_gt_ns[2] ? (double)g_moe_gt_tok[2] * 2.0 * 512.0 * 2048.0 / (double)g_moe_gt_ns[2] : 0.0,
            (double)g_moe_dt_ns[2] / 1e6, (double)g_moe_dt_tok[2] * 2048.0 * 512.0 / 1e9,
            g_moe_dt_ns[2] ? (double)g_moe_dt_tok[2] * 2048.0 * 512.0 / (double)g_moe_dt_ns[2] : 0.0,
            (double)g_moe_dt_ns[3] / 1e6, (double)g_moe_dt_tok[3] * 2048.0 * 512.0 / 1e9,
            g_moe_dt_ns[3] ? (double)g_moe_dt_tok[3] * 2048.0 * 512.0 / (double)g_moe_dt_ns[3] : 0.0,
            ((double)g_moe_gt_ns[0]+g_moe_gt_ns[1]+g_moe_gt_ns[2]+g_moe_dt_ns[2]+g_moe_dt_ns[3]) / 1e6,
            ((double)g_moe_gt_tok[0]+g_moe_gt_tok[1]+g_moe_gt_tok[2]) * 2.0 * 512.0 * 2048.0 / 1e9 +
            ((double)g_moe_dt_tok[2]+g_moe_dt_tok[3]) * 2048.0 * 512.0 / 1e9,
            ((double)g_moe_gt_ns[0]+g_moe_gt_ns[1]+g_moe_gt_ns[2]+g_moe_dt_ns[2]+g_moe_dt_ns[3]) ?
            (((double)g_moe_gt_tok[0]+g_moe_gt_tok[1]+g_moe_gt_tok[2]) * 2.0 * 512.0 * 2048.0 +
             ((double)g_moe_dt_tok[2]+g_moe_dt_tok[3]) * 2048.0 * 512.0) /
            ((double)g_moe_gt_ns[0]+g_moe_gt_ns[1]+g_moe_gt_ns[2]+g_moe_dt_ns[2]+g_moe_dt_ns[3]) : 0.0);
    fflush(stderr);
    q4_moe_pref_stats_reset();
}

typedef struct {
    const uint8_t *w;
    uint64_t w_gate, w_up, w_down, gate_stride, down_stride;
    const uint64_t *elist;
    uint64_t ng;
    uint8_t *buf[2];
    uint64_t bufsz;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int ready[2];
    int free_slot[2];
    int stop;
} Q4MoeReader;

static void *q4_moe_reader_main(void *arg) {
    Q4MoeReader *r = (Q4MoeReader *)arg;
    for (uint64_t i = 0; i < r->ng; ++i) {
        int sl = (int)(i & 1u);
        pthread_mutex_lock(&r->mu);
        while (!r->free_slot[sl] && !r->stop) pthread_cond_wait(&r->cv, &r->mu);
        int stop = r->stop;
        r->free_slot[sl] = 0;
        pthread_mutex_unlock(&r->mu);
        if (stop) break;
        uint64_t e = r->elist[i];
        uint8_t *b = r->buf[sl];
        memcpy(b, r->w + r->w_gate + e * r->gate_stride, r->gate_stride);
        memcpy(b + r->gate_stride, r->w + r->w_up + e * r->gate_stride, r->gate_stride);
        memcpy(b + 2u * r->gate_stride, r->w + r->w_down + e * r->down_stride, r->down_stride);
        pthread_mutex_lock(&r->mu);
        r->ready[sl] = 1;
        pthread_cond_signal(&r->cv);
        pthread_mutex_unlock(&r->mu);
    }
    return NULL;
}

void q4_prefill_moe_layer(uint64_t B, uint64_t il, const uint8_t *w, size_t wlen,
                          uint64_t w_ginp, uint64_t w_sginp,
                          uint64_t w_gate, uint64_t w_up, uint64_t w_down,
                          const float *x, size_t xlen, const float *shx, size_t shxlen,
                          float *out, size_t outlen) {
    (void)wlen; (void)xlen; (void)shxlen; (void)outlen;
    if (B == 0u) return;
    uint64_t t_moe0 = q4_now_ns();
    int8_t *q8all = (int8_t *)malloc(B * 2048u);
    float *qdall = (float *)malloc(B * 8u * sizeof(float));
    int16_t *bsall = (int16_t *)malloc(B * 128u * sizeof(int16_t));
    uint16_t *ids_all = (uint16_t *)malloc(B * 8u * sizeof(uint16_t));
    float *wn_all = (float *)malloc(B * 8u * sizeof(float));
    float logits[256];
    for (uint64_t t = 0; t < B; ++t) {
        const float *xt = x + t * 2048u;
        q4_matvec_f32(w, 0u, w_ginp, 256u, 2048u, xt, 2048u, logits, 256u);
        float mx = logits[0];
        for (uint64_t e = 0; e < 256u; ++e) if (logits[e] > mx) mx = logits[e];
        float probs[256];
        float psum = 0.0f;
        for (uint64_t e = 0; e < 256u; ++e) {
            float ev = expf(logits[e] - mx);
            probs[e] = ev;
            psum += ev;
        }
        for (uint64_t e = 0; e < 256u; ++e) probs[e] = probs[e] / psum;
        uint32_t used[256];
        memset(used, 0, sizeof used);
        uint16_t ids[8];
        for (uint64_t k = 0; k < 8u; ++k) {
            uint64_t best = 0;
            float bestv = -1.0f;
            for (uint64_t e = 0; e < 256u; ++e) {
                if (used[e] == 0u && probs[e] > bestv) { bestv = probs[e]; best = e; }
            }
            used[best] = 1u;
            ids[k] = (uint16_t)best;
        }
        float wsum = 0.0f;
        float wsel[8];
        for (uint64_t k = 0; k < 8u; ++k) { wsel[k] = probs[ids[k]]; wsum += wsel[k]; }
        float wclamp = wsum < 6.103515625e-5f ? 6.103515625e-5f : wsum;
        for (uint64_t k = 0; k < 8u; ++k) {
            ids_all[t * 8u + k] = ids[k];
            wn_all[t * 8u + k] = wsel[k] / wclamp;
        }
        q4_c_quant_q8_k(xt, 2048u, q8all + t * 2048u, qdall + t * 8u, bsall + t * 128u);
        const float *wsg = (const float *)(w + w_sginp);
        float dot = 0.0f;
        for (uint64_t i = 0; i < 2048u; ++i) dot += wsg[i] * xt[i];
        float ssig = 1.0f / (1.0f + expf(-dot));
        const float *sht = shx + t * 2048u;
        float *ot = out + t * 2048u;
        for (uint64_t i = 0; i < 2048u; ++i) ot[i] = sht[i] * ssig;
    }
    uint64_t t_quant_end = q4_now_ns();
    g_moe_quant_ns += t_quant_end - t_moe0;
    uint64_t total = B * 8u;
    uint16_t *etok = (uint16_t *)malloc(total * sizeof(uint16_t));
    float *ew = (float *)malloc(total * sizeof(float));
    uint64_t eoff[257];
    memset(eoff, 0, sizeof eoff);
    for (uint64_t i = 0; i < total; ++i) eoff[ids_all[i] + 1u]++;
    for (uint64_t e = 0; e < 256u; ++e) eoff[e + 1u] += eoff[e];
    uint64_t epos[256];
    memset(epos, 0, sizeof epos);
    for (uint64_t t = 0; t < B; ++t) {
        for (uint64_t k = 0; k < 8u; ++k) {
            uint64_t e = ids_all[t * 8u + k];
            uint64_t idx = eoff[e] + epos[e]++;
            etok[idx] = (uint16_t)t;
            ew[idx] = wn_all[t * 8u + k];
        }
    }
    {
        const char *rs = getenv("Q4_MOE_ROUTE_STATS");
        if (rs && *rs) {
            uint64_t distinct = 0;
            for (uint64_t e = 0; e < 256u; ++e)
                if (eoff[e + 1u] > eoff[e]) distinct++;
            fprintf(stderr, "moe_route: layer=%llu B=%llu pairs=%llu distinct=%llu toks_per_hit=%.3f\n",
                    (unsigned long long)il, (unsigned long long)B, (unsigned long long)total,
                    (unsigned long long)distinct, distinct ? (double)total / (double)distinct : 0.0);
        }
    }
    int gate_op = (il < 24u) ? Q4_OP_IQ1S : ((il < 32u) ? Q4_OP_IQ1M : Q4_OP_IQ2XXS);
    int down_op = (il < 32u) ? Q4_OP_IQ2XXS : Q4_OP_IQ2XS;
    int16_t *gsumall = NULL;
    if (gate_op == Q4_OP_IQ1M) {
        gsumall = (int16_t *)malloc(B * 8u * 8u * 12u * sizeof(int16_t));
        for (uint64_t t = 0; t < B; ++t)
            q4_iq1m_sum8_fill(q8all + t * 2048u, 2048u, gsumall + t * 768u);
    }
    uint64_t gate_stride = (il < 24u) ? 204800u : ((il < 32u) ? 229376u : 270336u);
    uint64_t gate_rb = (il < 24u) ? 400u : ((il < 32u) ? 448u : 528u);
    uint64_t down_stride = (il < 32u) ? 270336u : 303104u;
    uint64_t down_rb = (il < 32u) ? 132u : 148u;
    uint64_t gpu_thr = 2048u;
    {
        const char *ev = getenv("Q4_MOE_GPU_MIN");
        if (ev && *ev) gpu_thr = strtoull(ev, NULL, 10);
    }
    int gpu_done = 0;
    if (gpu_thr > 0u) {
        int gs = il < 24u ? 0 : (il < 32u ? 1 : 2);
        int ds = il < 32u ? 0 : 1;
        gpu_done = q4_gpu_moe_groups(w, wlen, w_gate, w_up, w_down, gate_stride, down_stride,
                                     gs, ds, q8all, qdall, bsall, etok, ew, eoff, B, gpu_thr, out);
    }
    uint64_t elist[256];
    uint64_t ng = 0;
    uint64_t layer_bytes = 0;
    for (uint64_t e = 0; e < 256u; ++e) {
        uint64_t cnt = eoff[e + 1u] - eoff[e];
        if (cnt == 0u) continue;
        if (gpu_done && cnt >= gpu_thr) continue;
        elist[ng++] = e;
        layer_bytes += 2u * gate_stride + down_stride;
    }
    // Diagnostic dump of all-layer routing and inputs (opt-in, no effect when unset).
    {
        const char *da = getenv("Q4_MOE_DUMP_ALL");
        if (da && *da) {
            char path[768];
            snprintf(path, sizeof(path), "%s/blk%02llu.x", da, (unsigned long long)il);
            FILE *af = fopen(path, "wb");
            if (af) { fwrite(x, sizeof(float), (size_t)(B * 2048u), af); fclose(af); }
            snprintf(path, sizeof(path), "%s/blk%02llu.ids", da, (unsigned long long)il);
            af = fopen(path, "wb");
            if (af) { fwrite(ids_all, sizeof(uint16_t), (size_t)(B * 8u), af); fclose(af); }
            snprintf(path, sizeof(path), "%s/blk%02llu.w", da, (unsigned long long)il);
            af = fopen(path, "wb");
            if (af) { fwrite(wn_all, sizeof(float), (size_t)(B * 8u), af); fclose(af); }
        }
    }
    // Diagnostic dump of real layer input and top-8 routing for offline tests.
    {
        const char *dp = getenv("Q4_MOE_DUMP_PREFIX");
        const char *dl = getenv("Q4_MOE_DUMP_LAYER");
        if (dp && *dp && dl && *dl && (uint64_t)atoi(dl) == il) {
            char path[768];
            snprintf(path, sizeof(path), "%s.x", dp);
            FILE *df = fopen(path, "wb");
            if (df) { fwrite(x, sizeof(float), (size_t)(B * 2048u), df); fclose(df); }
            snprintf(path, sizeof(path), "%s.ids", dp);
            df = fopen(path, "wb");
            if (df) { fwrite(ids_all, sizeof(uint16_t), (size_t)(B * 8u), df); fclose(df); }
            snprintf(path, sizeof(path), "%s.w", dp);
            df = fopen(path, "wb");
            if (df) { fwrite(wn_all, sizeof(float), (size_t)(B * 8u), df); fclose(df); }
            fprintf(stderr, "moe_dump: layer=%llu B=%llu prefix=%s\n", (unsigned long long)il, (unsigned long long)B, dp);
        }
    }
    uint64_t t_layer_log0 = q4_now_ns();
    int moe_npu_on = q4_accel_moe_enabled_for_layer(il, B);
    float *moe_npu = NULL;
    int moe_K = 0;
    if (moe_npu_on) {
        moe_K = q4_accel_moe_hot_count();
        size_t need = (size_t)B * (size_t)(moe_K > 0 ? moe_K : 1) * 1024u;
        moe_npu = (float *)calloc(need, sizeof(float));
        if (!moe_npu || moe_K <= 0 || q4_accel_moe_gate_up(x, B, moe_npu) != 0) {
            fprintf(stderr, "moe_npu: unavailable or failed; CPU fallback for layer=%llu\n", (unsigned long long)il);
            free(moe_npu); moe_npu = NULL; moe_npu_on = 0;
        }
    }
    uint64_t t_group_end = q4_now_ns();
    g_moe_group_ns += t_group_end - t_quant_end;
    int pref_on = 0;
    {
        const char *ev = getenv("Q4_MOE_PREFETCH");
        if (ev && ev[0] == '1') pref_on = 1;
    }
    Q4MoeReader rd;
    pthread_t rd_tid;
    int reader_started = 0;
    if (pref_on && ng > 1u) {
        memset(&rd, 0, sizeof rd);
        rd.w = w; rd.w_gate = w_gate; rd.w_up = w_up; rd.w_down = w_down;
        rd.gate_stride = gate_stride; rd.down_stride = down_stride;
        rd.elist = elist; rd.ng = ng;
        rd.bufsz = 2u * gate_stride + down_stride;
        rd.buf[0] = (uint8_t *)malloc(rd.bufsz);
        rd.buf[1] = (uint8_t *)malloc(rd.bufsz);
        pthread_mutex_init(&rd.mu, NULL);
        pthread_cond_init(&rd.cv, NULL);
        rd.free_slot[0] = 1; rd.free_slot[1] = 1;
        if (rd.buf[0] && rd.buf[1] && pthread_create(&rd_tid, NULL, q4_moe_reader_main, &rd) == 0) {
            reader_started = 1;
        }
    }
    uint64_t t_expert0 = q4_now_ns();
    if (q4_chunk_prof_enabled()) q4_chunk_prof_add(7u, t_expert0 - t_moe0);
    for (uint64_t gi = 0; gi < ng; ++gi) {
        uint64_t e = elist[gi];
        uint64_t cnt = eoff[e + 1u] - eoff[e];
        const uint16_t *toks = etok + eoff[e];
        const float *weights = ew + eoff[e];
        const uint8_t *wuse = w;
        uint64_t gb = w_gate + e * gate_stride;
        uint64_t ub = w_up + e * gate_stride;
        uint64_t db = w_down + e * down_stride;
        int sl = (int)(gi & 1u);
        if (reader_started) {
            pthread_mutex_lock(&rd.mu);
            while (!rd.ready[sl]) pthread_cond_wait(&rd.cv, &rd.mu);
            rd.ready[sl] = 0;
            pthread_mutex_unlock(&rd.mu);
            wuse = rd.buf[sl];
            gb = 0; ub = gate_stride; db = 2u * gate_stride;
        }
        uint64_t t_g0 = q4_now_ns();
        const int8_t **q8p = (const int8_t **)malloc(cnt * sizeof(void *));
        const float **qdp = (const float **)malloc(cnt * sizeof(void *));
        const int16_t **bsp = (const int16_t **)malloc(cnt * sizeof(void *));
        const int16_t **ssp = gsumall ? (const int16_t **)malloc(cnt * sizeof(void *)) : NULL;
        float *gh = (float *)malloc(cnt * 512u * sizeof(float));
        float *uh = (float *)malloc(cnt * 512u * sizeof(float));
        for (uint64_t i = 0; i < cnt; ++i) {
            uint64_t tok = toks[i];
            q8p[i] = q8all + tok * 2048u;
            qdp[i] = qdall + tok * 8u;
            bsp[i] = bsall + tok * 128u;
            if (ssp) ssp[i] = gsumall + tok * 768u;
        }
        uint64_t t_g1 = q4_now_ns();
        g_moe_gather_ns += t_g1 - t_g0;
        int hotj = moe_npu_on ? q4_accel_moe_hot_index(e) : -1;
        Q4MoeGateCtx gc;
        gc.op = gate_op; gc.w = wuse;
        gc.gate_base = gb;
        gc.up_base = ub;
        gc.stride = gate_stride; gc.rb = gate_rb;
        gc.cnt = cnt; gc.q8p = q8p; gc.qdp = qdp; gc.bsp = bsp; gc.ssp = ssp;
        gc.gh = gh; gc.uh = uh;
        uint64_t t_pg0 = q4_now_ns();
        uint64_t t_sg0 = q4_pool_spin_ns();
        uint64_t t_bg0 = q4_pool_barriers();
        if (hotj >= 0) {
            for (uint64_t i = 0; i < cnt; ++i) {
                uint64_t tok = toks[i];
                const float *src = moe_npu + (tok * (uint64_t)moe_K + (uint64_t)hotj) * 1024u;
                memcpy(gh + i * 512u, src, 512u * sizeof(float));
                memcpy(uh + i * 512u, src + 512u, 512u * sizeof(float));
            }
            g_moe_gate_ns += q4_now_ns() - t_pg0;
        } else {
            q4_parallel_rows_min_dyn(q4_moe_gate_row, &gc, 512u, 8u);
            g_moe_gate_ns += q4_now_ns() - t_pg0;
            { int oi = q4_moe_op_idx(gate_op); g_moe_gt_ns[oi] += q4_now_ns() - t_pg0; g_moe_gt_tok[oi] += cnt; g_moe_gt_calls[oi]++; }
            g_moe_spin_gate_ns += q4_pool_spin_ns() - t_sg0;
            g_moe_gate_bar += q4_pool_barriers() - t_bg0;
        }
        uint64_t t_hq0 = q4_now_ns();
        int8_t *hq8 = (int8_t *)malloc(cnt * 512u);
        float *hqd = (float *)malloc(cnt * 2u * sizeof(float));
        int16_t *hbs = (int16_t *)malloc(cnt * 32u * sizeof(int16_t));
        const int8_t **hq8p = (const int8_t **)malloc(cnt * sizeof(void *));
        const float **hqdp = (const float **)malloc(cnt * sizeof(void *));
        const int16_t **hbsp = (const int16_t **)malloc(cnt * sizeof(void *));
        int16_t *hsum = (down_op == Q4_OP_IQ1M) ? (int16_t *)malloc(cnt * 2u * 8u * 12u * sizeof(int16_t)) : NULL;
        const int16_t **hsp = hsum ? (const int16_t **)malloc(cnt * sizeof(void *)) : NULL;
        if (q4_moe_hq_par_enabled()) {
            Q4MoeHQuantCtx hc;
            hc.down_op = down_op; hc.gh = gh; hc.uh = uh;
            hc.hq8 = hq8; hc.hqd = hqd; hc.hbs = hbs;
            hc.hq8p = hq8p; hc.hqdp = hqdp; hc.hbsp = hbsp;
            hc.hsum = hsum; hc.hsp = hsp;
            q4_parallel_rows_min_dyn(q4_moe_hquant_row, &hc, cnt, 16u);
        } else {
            for (uint64_t i = 0; i < cnt; ++i) {
                float hid[512];
                const float *gp = gh + i * 512u;
                const float *up = uh + i * 512u;
                for (uint64_t r = 0; r < 512u; ++r) {
                    float gv = gp[r];
                    hid[r] = (gv / (1.0f + expf(-gv))) * up[r];
                }
                q4_c_quant_q8_k(hid, 512u, hq8 + i * 512u, hqd + i * 2u, hbs + i * 32u);
                hq8p[i] = hq8 + i * 512u;
                hqdp[i] = hqd + i * 2u;
                hbsp[i] = hbs + i * 32u;
                if (hsum) { q4_iq1m_sum8_fill(hq8 + i * 512u, 512u, hsum + i * 192u); hsp[i] = hsum + i * 192u; }
            }
        }
        uint64_t t_hq1 = q4_now_ns();
        g_moe_hquant_ns += t_hq1 - t_hq0;
        Q4MoeDownCtx dc;
        dc.op = down_op; dc.w = wuse;
        dc.down_base = db;
        dc.stride = down_stride; dc.rb = down_rb;
        dc.cnt = cnt; dc.q8p = hq8p; dc.qdp = hqdp; dc.bsp = hbsp; dc.ssp = hsp;
        dc.wl = weights; dc.tok = toks; dc.out = out;
        uint64_t t_pd0 = q4_now_ns();
        uint64_t t_sd0 = q4_pool_spin_ns();
        uint64_t t_bd0 = q4_pool_barriers();
        int dtw = q4_down_tile_width();
        if (dtw > 0) q4_parallel_rows_min_dyn(q4_moe_down_tile, &dc, (2048u + (uint64_t)dtw - 1u) / (uint64_t)dtw, 8u);
        else q4_parallel_rows_min_dyn(q4_moe_down_row, &dc, 2048u, 8u);
        g_moe_down_ns += q4_now_ns() - t_pd0;
        { int oi = q4_moe_op_idx(down_op); g_moe_dt_ns[oi] += q4_now_ns() - t_pd0; g_moe_dt_tok[oi] += cnt; g_moe_dt_calls[oi]++; }
        g_moe_spin_down_ns += q4_pool_spin_ns() - t_sd0;
        g_moe_down_bar += q4_pool_barriers() - t_bd0;
        uint64_t t_f0 = q4_now_ns();
        free(hq8); free(hqd); free(hbs); free(hq8p); free(hqdp); free(hbsp);
        free(hsum); free(hsp);
        free(q8p); free(qdp); free(bsp); free(ssp); free(gh); free(uh);
        g_moe_gather_ns += q4_now_ns() - t_f0;
        if (reader_started) {
            pthread_mutex_lock(&rd.mu);
            rd.free_slot[sl] = 1;
            pthread_cond_signal(&rd.cv);
            pthread_mutex_unlock(&rd.mu);
        }
    }
    {
        uint64_t t_expert1 = q4_now_ns();
        if (q4_chunk_prof_enabled()) q4_chunk_prof_add(6u, t_expert1 - t_expert0);
        const char *mt = getenv("Q4_MOE_TIMING");
        if (mt && mt[0] == '1') {
            double ems = (double)(t_expert1 - t_expert0) / 1e6;
            fprintf(stderr, "[moe_t] blk %llu ms=%.1f\n", (unsigned long long)il, ems);
            fflush(stderr);
        }
    }
    if (reader_started) {
        pthread_mutex_lock(&rd.mu);
        rd.stop = 1;
        rd.free_slot[0] = 1; rd.free_slot[1] = 1;
        pthread_cond_broadcast(&rd.cv);
        pthread_mutex_unlock(&rd.mu);
        pthread_join(rd_tid, NULL);
        pthread_mutex_destroy(&rd.mu);
        pthread_cond_destroy(&rd.cv);
        free(rd.buf[0]); free(rd.buf[1]);
    }
    if (il == 0u) g_moe_stat_new += B;
    g_moe_stat_experts += ng;
    g_moe_stat_bytes += layer_bytes;
    g_moe_stat_ns += q4_now_ns() - t_moe0;
    {
        const char *ll = getenv("Q4_MOE_LAYER_LOG");
        if (ll && *ll && (uint64_t)atoi(ll) == il) {
            double lms = (double)(q4_now_ns() - t_layer_log0) / 1e6;
            double tms = (double)(q4_now_ns() - t_moe0) / 1e6;
            fprintf(stderr, "moe_layer_log: layer=%llu B=%llu npu=%d ms=%.3f total_ms=%.3f bytes=%llu\n",
                    (unsigned long long)il, (unsigned long long)B, moe_npu_on, lms, tms, (unsigned long long)layer_bytes);
        }
    }
    free(moe_npu);
    free(etok); free(ew); free(ids_all); free(wn_all);
    free(gsumall);
    free(q8all); free(qdall); free(bsall);
}
