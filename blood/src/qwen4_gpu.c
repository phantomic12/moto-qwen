// Qwen4 dense matvec / batched matmul on the Adreno 740 GPU through OpenCL.
// Loads libOpenCL.so with dlopen (no link dependency), caches USE_HOST_PTR
// weight buffers over the mmap'd GGUF slice, runs the tuned kernels from
// tools/gpu-gemv/kernels.cl, and falls back to the CPU kernels on any failure.
// Q4_ACCEL=gpu enables the GPU path; off/default stays CPU.  Q4_ACCEL_VERIFY=1
// compares the first GPU call per shape with the CPU result and disables the
// GPU path on a mismatch.
#if defined(_WIN32)
#include "qwen4_win_compat.h"
#endif
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "q4_math.h"
#include <time.h>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

#include "qwen4_gpu_kernels_tb.inc"
#include "qwen4_gpu_exact_kernels.inc"
#include "qwen4_gpu_experts.inc"
#include "qwen4_grids.inc"
#define Q4_GPU_NTV 3
static const int Q4_GPU_TB_VALS[Q4_GPU_NTV] = {1, 4, 8};

typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint64_t cl_bitfield;
typedef intptr_t cl_context_properties;
typedef void *cl_platform_id, *cl_device_id, *cl_context, *cl_command_queue,
            *cl_mem, *cl_program, *cl_kernel;
typedef void (*cl_callback)(cl_int, void *);

typedef struct {
    void *h;
    cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
    cl_int (*GetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id *, cl_uint *);
    cl_context (*CreateContext)(const cl_context_properties *, cl_uint, const cl_device_id *,
                                void (*)(const char *, const void *, size_t, void *), void *, cl_int *);
    cl_command_queue (*CreateCommandQueue)(cl_context, cl_device_id, cl_bitfield, cl_int *);
    cl_program (*CreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
    cl_int (*BuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *, cl_callback, void *);
    cl_int (*GetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *);
    cl_kernel (*CreateKernel)(cl_program, const char *, cl_int *);
    cl_int (*SetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
    cl_mem (*CreateBuffer)(cl_context, cl_bitfield, size_t, void *, cl_int *);
    cl_int (*EnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void *, cl_uint, void *, void *);
    cl_int (*EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void *, cl_uint, void *, void *);
    cl_int (*EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *,
                                   const size_t *, cl_uint, void *, void *);
    cl_int (*Finish)(cl_command_queue);
    cl_int (*ReleaseMemObject)(cl_mem);
    cl_int (*ReleaseKernel)(cl_kernel);
    cl_int (*ReleaseProgram)(cl_program);
    cl_int (*ReleaseCommandQueue)(cl_command_queue);
    cl_int (*ReleaseContext)(cl_context);
} cl_api;

#define CL_SUCCESS 0
#define CL_DEVICE_TYPE_GPU 0x00000004u
#define CL_MEM_READ_ONLY (1u << 2)
#define CL_MEM_READ_WRITE 1u
#define CL_MEM_USE_HOST_PTR (1u << 3)
#define CL_MEM_COPY_HOST_PTR (1u << 5)
#define CL_PROGRAM_BUILD_LOG 0x1183
#define CL_TRUE 1

#define T_Q8_0 8u
#define T_Q4_K 12u
#define T_Q5_K 13u
#define T_Q6_K 14u
#define T_IQ3_XXS 18u
#define T_IQ3_S 21u
#define T_IQ2_S 22u
#define T_IQ4_XS 23u
#define T_BF16 30u

extern void q4_matvec_any_q8(const uint8_t *w, size_t wlen, uint64_t abs_off,
                             uint64_t rows, uint64_t cols, uint32_t type,
                             const int8_t *q8, size_t q8len,
                             const float *qd, size_t qdlen,
                             const int16_t *bs, size_t bslen,
                             float *y, size_t ylen);

extern void q4_matvec_q4k_q8(const uint8_t *w, size_t wlen, uint64_t abs_off,
                             uint64_t rows, uint64_t cols,
                             const int8_t *q8, size_t q8len,
                             const float *qd, size_t qdlen,
                             const int16_t *bs, size_t bslen,
                             float *y, size_t ylen);
extern void q4_matvec_batch_q5k_q8_fast(const uint8_t *w, size_t wlen, uint64_t abs_off,
                             uint64_t rows, uint64_t cols, const int8_t *q8_all,
                             const float *qd_all, const int16_t *bs_all, uint64_t nt, float *y);
extern void q4_matvec_q5k_q8(const uint8_t *w, size_t wlen, uint64_t abs_off,
                             uint64_t rows, uint64_t cols,
                             const int8_t *q8, size_t q8len,
                             const float *qd, size_t qdlen,
                             const int16_t *bs, size_t bslen,
                             float *y, size_t ylen);
extern void q4_matvec_q8_0_q8(const uint8_t *w, size_t wlen, uint64_t abs_off,
                              uint64_t rows, uint64_t cols,
                              const int8_t *q8, size_t q8len,
                              const float *qd, size_t qdlen,
                              float *y, size_t ylen);
extern void q4_matvec_batch_q4k_q8(const uint8_t *w, size_t wlen, uint64_t abs_off,
                             uint64_t rows, uint64_t cols, const int8_t *q8_all,
                             const float *qd_all, const int16_t *bs_all,
                             uint64_t nt, float *y);
extern void q4_matvec_batch_q5k_q8(const uint8_t *w, size_t wlen, uint64_t abs_off,
                             uint64_t rows, uint64_t cols, const int8_t *q8_all,
                             const float *qd_all, const int16_t *bs_all,
                             uint64_t nt, float *y);
extern void q4_matvec_batch_q8_0_q8(const uint8_t *w, size_t wlen, uint64_t abs_off,
                             uint64_t rows, uint64_t cols, const int8_t *q8_all,
                             const float *qd_all, uint64_t nt, float *y);
extern void q4_matvec_batch_q4k_q8_qkv_fast(const uint8_t *w, size_t wlen, uint64_t abs_off,
                             uint64_t rows, uint64_t cols, const int8_t *q8_all,
                             const float *qd_all, const int16_t *bs_all,
                             uint64_t nt, float *y);
extern void q4_matvec_batch_q4k_q8_fast(const uint8_t *w, size_t wlen, uint64_t abs_off,
                             uint64_t rows, uint64_t cols, const int8_t *q8_all,
                             const float *qd_all, const int16_t *bs_all,
                             uint64_t nt, float *y);
extern void q4_matvec_batch_q8_0_q8_fast(const uint8_t *w, size_t wlen, uint64_t abs_off,
                             uint64_t rows, uint64_t cols, const int8_t *q8_all,
                             const float *qd_all, uint64_t nt, float *y);
extern void q4_parallel_rows_force(void (*fn)(void *, uint64_t), void *ctx, uint64_t rows);
extern void q4_matvec_batch_bf16(const uint8_t *w, size_t wlen, uint64_t abs_off,
                             uint64_t rows, uint64_t cols, const uint16_t *x_all,
                             uint64_t nt, float *y);
extern void q4_matvec_bf16(const uint8_t *w, size_t wlen, uint64_t abs_off,
                           uint64_t rows, uint64_t cols,
                           const uint16_t *x, size_t xlen,
                           float *y, size_t ylen);
extern void q4_expert_gate_up_iq1s_q8(const uint8_t *w, size_t wlen,
    const uint64_t *gate_offs, size_t gate_len, const uint64_t *up_offs, size_t up_len,
    uint64_t rows, uint64_t cols, const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
    const int16_t *bs, size_t bslen, float *g, size_t glen, float *u, size_t ulen);
extern void q4_expert_gate_up_iq1m_q8(const uint8_t *w, size_t wlen,
    const uint64_t *gate_offs, size_t gate_len, const uint64_t *up_offs, size_t up_len,
    uint64_t rows, uint64_t cols, const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
    const int16_t *bs, size_t bslen, float *g, size_t glen, float *u, size_t ulen);
extern void q4_expert_gate_up_iq2xxs_q8(const uint8_t *w, size_t wlen,
    const uint64_t *gate_offs, size_t gate_len, const uint64_t *up_offs, size_t up_len,
    uint64_t rows, uint64_t cols, const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
    const int16_t *bs, size_t bslen, float *g, size_t glen, float *u, size_t ulen);
extern void q4_expert_down_iq2xxs_q8(const uint8_t *w, size_t wlen,
    const uint64_t *offs, size_t offs_len, const int8_t *q8, size_t q8len,
    const float *qd, size_t qdlen, const int16_t *bs, size_t bslen,
    uint64_t rows, uint64_t cols, float *down, size_t downlen);
extern void q4_expert_down_iq2xs_q8(const uint8_t *w, size_t wlen,
    const uint64_t *offs, size_t offs_len, const int8_t *q8, size_t q8len,
    const float *qd, size_t qdlen, const int16_t *bs, size_t bslen,
    uint64_t rows, uint64_t cols, float *down, size_t downlen);

#define Q4_EX_CACHE_MAX 2048
typedef struct {
    uint64_t abs_off;
    uint32_t bytes;
    size_t cap;
    uint64_t last_use;
    cl_mem mem;
    int valid;
} ExCacheEntry;

typedef struct {
    uint64_t abs_off;
    uint64_t bytes;
    uint32_t type, rows, cols;
    uint64_t last_use;
    cl_mem mem;
} WCacheEntry;

typedef struct {
    int state; // 0 uninit, 1 ready, -1 failed/disabled
    cl_api cl;
    cl_context ctx;
    cl_command_queue q;
    cl_command_queue q2;
    cl_device_id dev;
    cl_program prog[Q4_GPU_NTV];
    cl_kernel k_q4k[Q4_GPU_NTV], k_q5k[Q4_GPU_NTV], k_q80[Q4_GPU_NTV], k_bf16[Q4_GPU_NTV];
    cl_program prog_exact;
    cl_kernel k_q4k_exact;
    cl_program prog_exp;
    cl_kernel k_ex_gu_iq1s, k_ex_gu_iq1m, k_ex_gu_iq2xxs, k_ex_down_iq2xxs, k_ex_down_iq2xs, k_ex_swiglu;
    cl_kernel k_ex_gg_iq1s, k_ex_gg_iq1m, k_ex_gg_iq2xxs, k_ex_gs_wiglu, k_ex_gd_iq2xxs, k_ex_gd_iq2xs;
    cl_kernel k_ex_gg4_iq1s, k_ex_gg4_iq2xxs, k_ex_gd4_iq2xxs, k_ex_gd4_iq2xs;
    cl_kernel k_ex_g42_iq1s, k_ex_g42_iq1m, k_ex_g42_iq2xxs, k_ex_gd42_iq2xxs, k_ex_gd42_iq2xs;
    cl_mem grid_iq1s, grid_iq2xxs, grid_iq2xs, sign8;
    cl_mem ex_aq, ex_qd, ex_bs, ex_g, ex_u, ex_qh, ex_qdh, ex_bsh, ex_down;
    size_t ex_aq_sz, ex_qd_sz, ex_bs_sz, ex_g_sz, ex_u_sz, ex_qh_sz, ex_qdh_sz, ex_bsh_sz, ex_down_sz;
    ExCacheEntry ex_cache[Q4_EX_CACHE_MAX];
    int ex_count;
    cl_mem ex_tmp[24];
    size_t ex_tmp_cap[24];
    int ex_tmp_next, ex_slots;
    uint64_t ex_bytes, ex_max_bytes, ex_use_clock;
    uint64_t ex_hits, ex_misses, ex_evictions, ex_calls, ex_read_bytes;
    int ex_persist_ready, ex_persist_stop;
    double ex_init_ns;
    double ex_ns;
    double ex_ns_sel[3][2];
    uint64_t ex_calls_sel[3][2];
    int tb_force, lws_force, lws_dim_force;
    cl_mem in_aq, in_qd, in_bs, in_x16, out_buf;
    size_t in_aq_sz, in_qd_sz, in_bs_sz, in_x16_sz, out_sz;
    int8_t *h_aq;
    size_t h_aq_sz;
    float *h_qd;
    size_t h_qd_sz;
    int16_t *h_bs;
    size_t h_bs_sz;
    uint16_t *h_x16;
    size_t h_x16_sz;
    WCacheEntry *cache;
    int cache_count, cache_cap;
    uint64_t cache_bytes, cache_max_bytes;
    uint64_t use_clock;
    uint64_t calls, sync_calls;
    uint64_t wcache_hits, wcache_misses, wcache_evictions;
    uint64_t traffic_bytes;
    double gpu_ns;
    uint64_t type_calls[4], type_bytes[4];
    double type_ns[4];
    double cpu_ns, quant_ns;
    uint32_t skip_mask;
    int verify;
    int disabled;
    int exit_installed;
} GpuState;

static GpuState g_gpu;
static uint64_t g_gemm_total = 0, g_gemm_gpu = 0, g_gemm_cpu = 0;
static uint64_t g_blocking_readbacks = 0, g_pipe_async_calls = 0, g_pipe_sync_calls = 0;
static uint64_t g_qkv_gpu_calls = 0;
static double g_qkv_gpu_prep_ns = 0.0, g_qkv_gpu_quant_ns = 0.0, g_qkv_gpu_up_ns = 0.0,
              g_qkv_gpu_kernel_ns = 0.0, g_qkv_gpu_down_ns = 0.0;
static uint64_t g_qkv_gpu_upbytes = 0, g_qkv_gpu_downbytes = 0;
uint64_t q4_gpu_cache_entries(void) { return (uint64_t)g_gpu.cache_count; }
uint64_t q4_gpu_cache_bytes(void) { return g_gpu.cache_bytes; }
uint64_t q4_gpu_cache_hits(void) { return g_gpu.wcache_hits; }
uint64_t q4_gpu_cache_misses(void) { return g_gpu.wcache_misses; }
uint64_t q4_gpu_cache_evictions(void) { return g_gpu.wcache_evictions; }
uint64_t q4_gpu_gemm_total(void) { return g_gemm_total; }
uint64_t q4_gpu_gemm_gpu_count(void) { return g_gemm_gpu; }
uint64_t q4_gpu_gemm_cpu_count(void) { return g_gemm_cpu; }
uint64_t q4_gpu_prof_ns(void) { return (uint64_t)g_gpu.gpu_ns; }
uint64_t q4_gpu_prof_bytes(void) { return g_gpu.traffic_bytes; }
typedef struct {
    uint32_t type;
    uint64_t rows, cols, calls, bytes;
    double quant_ns, launch_ns, read_ns;
} GpuShapeStat;
static GpuShapeStat g_shape[64];
static int g_shape_n = 0;
void q4_gpu_shape_prof_reset(void) {
    memset(g_shape, 0, sizeof g_shape);
    g_shape_n = 0;
}
static void q4_gpu_shape_add(uint32_t type, uint64_t rows, uint64_t cols, uint64_t bytes,
                             double quant_ns, double launch_ns, double read_ns) {
    for (int i = 0; i < g_shape_n; ++i) {
        if (g_shape[i].type == type && g_shape[i].rows == rows && g_shape[i].cols == cols) {
            g_shape[i].calls++; g_shape[i].bytes += bytes;
            g_shape[i].quant_ns += quant_ns; g_shape[i].launch_ns += launch_ns;
            g_shape[i].read_ns += read_ns;
            return;
        }
    }
    if (g_shape_n < 64) {
        GpuShapeStat *st = &g_shape[g_shape_n++];
        st->type = type; st->rows = rows; st->cols = cols; st->calls = 1; st->bytes = bytes;
        st->quant_ns = quant_ns; st->launch_ns = launch_ns; st->read_ns = read_ns;
    }
}
void q4_gpu_shape_prof_print(void) {
    for (int i = 0; i < g_shape_n; ++i) {
        GpuShapeStat *st = &g_shape[i];
        double tot = st->quant_ns + st->launch_ns + st->read_ns;
        double gb = st->bytes / 1e9;
        double gbs = tot > 0.0 ? (double)st->bytes / tot : 0.0;
        fprintf(stderr, "gpu_shape: type=%u rows=%llu cols=%llu calls=%llu logical_gb=%.2f total_ms=%.1f quant_ms=%.1f launch_ms=%.1f read_ms=%.1f gbs=%.2f\n",
                (unsigned)st->type, (unsigned long long)st->rows, (unsigned long long)st->cols,
                (unsigned long long)st->calls, gb, tot / 1e6, st->quant_ns / 1e6,
                st->launch_ns / 1e6, st->read_ns / 1e6, gbs);
    }
    fflush(stderr);
}

static long gpu_memavail_kb(void);

static double gpu_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

extern uint64_t q4_chunk_prof_enabled(void);
extern uint64_t q4_pool_ns(void);
extern uint64_t q4_pool_spin_ns(void);
static int g_pref_kind = 0;
typedef struct {
    int used, kind, path;
    uint32_t type;
    uint64_t rows, cols, calls, tokens, bytes, total_ns, quant_ns, pool_ns, spin_ns;
} PrefKernelStat;
static PrefKernelStat g_pref[64];
static int g_pref_n = 0;
void q4_gpu_pref_prof_reset(void) {
    memset(g_pref, 0, sizeof g_pref);
    g_pref_n = 0;
}
static int pref_classify(int kind, uint32_t type, uint64_t rows, uint64_t cols) {
    if (kind) return kind;
    if ((type == T_Q4_K || type == T_Q5_K) &&
        ((rows == 512u && cols == 2048u) || (rows == 2048u && cols == 512u))) return 2;
    return 0;
}
static void pref_add(int kind, uint32_t type, uint64_t rows, uint64_t cols, int path,
                     uint64_t B, double total_ns, uint64_t quant_ns, uint64_t pool_ns,
                     uint64_t spin_ns, uint64_t bytes) {
    if (!q4_chunk_prof_enabled()) return;
    if (kind < 1 || kind > 5) return;
    if (type != T_Q4_K && type != T_Q5_K && type != T_Q8_0 && type != T_BF16) return;
    for (int i = 0; i < g_pref_n; ++i) {
        PrefKernelStat *s = &g_pref[i];
        if (s->kind == kind && s->type == type && s->rows == rows && s->cols == cols && s->path == path) {
            s->calls++; s->tokens += B; s->bytes += bytes;
            s->total_ns += (uint64_t)total_ns; s->quant_ns += quant_ns;
            s->pool_ns += pool_ns; s->spin_ns += spin_ns;
            return;
        }
    }
    if (g_pref_n < 64) {
        PrefKernelStat *s = &g_pref[g_pref_n++];
        s->used = 1; s->kind = kind; s->path = path; s->type = type;
        s->rows = rows; s->cols = cols; s->calls = 1; s->tokens = B; s->bytes = bytes;
        s->total_ns = (uint64_t)total_ns; s->quant_ns = quant_ns;
        s->pool_ns = pool_ns; s->spin_ns = spin_ns;
    }
}
void q4_gpu_pref_prof_print(void) {
    static const char *kn[] = {"?", "qkv", "dense_ffn", "attn_oproj", "hc", "ple"};
    static const char *pn[] = {"fallback", "batched", "hcfast"};
    for (int i = 0; i < g_pref_n; ++i) {
        PrefKernelStat *s = &g_pref[i];
        const char *ty = s->type == T_Q4_K ? "Q4_K" : s->type == T_Q5_K ? "Q5_K" : s->type == T_Q8_0 ? "Q8_0" : "BF16";
        double macs = (double)s->rows * (double)s->cols * (double)s->tokens;
        double tot_s = (double)s->total_ns / 1e9;
        double comp_s = (double)(s->total_ns > s->quant_ns ? s->total_ns - s->quant_ns : 0u) / 1e9;
        double gm_s = tot_s > 0.0 ? macs / tot_s / 1e9 : 0.0;
        double gf_s = 2.0 * gm_s;
        double comp_gf = comp_s > 0.0 ? 2.0 * macs / comp_s / 1e9 : 0.0;
        fprintf(stderr, "q4_kernel_prof: kind=%s path=%s type=%s rows=%llu cols=%llu calls=%llu tokens=%llu bytes_read=%llu macs=%.0f total_ms=%.3f quant_ms=%.3f pool_ms=%.3f spin_ms=%.3f compute_ms=%.3f gmac_s=%.3f gflops=%.3f compute_gflops=%.3f\n",
                kn[s->kind], pn[s->path], ty,
                (unsigned long long)s->rows, (unsigned long long)s->cols,
                (unsigned long long)s->calls, (unsigned long long)s->tokens,
                (unsigned long long)s->bytes, macs,
                tot_s * 1e3, (double)s->quant_ns / 1e6,
                (double)s->pool_ns / 1e6, (double)s->spin_ns / 1e6,
                comp_s * 1e3, gm_s, gf_s, comp_gf);
    }
    fflush(stderr);
}
static int gpu_lws_pad_enabled(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("Q4_GPU_LWS_PAD");
        mode = (e && e[0] == '0') ? 0 : 1;
    }
    return mode;
}
static int gpu_env_is(const char *name, const char *val) {
    const char *e = getenv(name);
    return e && strcmp(e, val) == 0;
}
static uint64_t gpu_rss_kb(void) {
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    uint64_t v = 0;
    if (!f) return 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            sscanf(line + 6, " %llu", (unsigned long long *)&v);
            break;
        }
    }
    fclose(f);
    return v;
}
static uint64_t gpu_mem_avail_kb(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    char line[256];
    uint64_t v = 0;
    if (!f) return 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            sscanf(line + 13, " %llu", (unsigned long long *)&v);
            break;
        }
    }
    fclose(f);
    return v;
}
static void gpu_report(void) {
    if (g_qkv_gpu_calls > 0)
        fprintf(stderr, "qkv_gpu_exact_summary: calls=%llu kernel_ms=%.3f prep_ms=%.3f quant_ms=%.3f up_ms=%.3f down_ms=%.3f up_mb=%.2f down_mb=%.2f\n",
                (unsigned long long)g_qkv_gpu_calls, g_qkv_gpu_kernel_ns / 1e6,
                g_qkv_gpu_prep_ns / 1e6, g_qkv_gpu_quant_ns / 1e6,
                g_qkv_gpu_up_ns / 1e6, g_qkv_gpu_down_ns / 1e6,
                (double)g_qkv_gpu_upbytes / (1024.0 * 1024.0),
                (double)g_qkv_gpu_downbytes / (1024.0 * 1024.0));
    if (g_gpu.calls > 0 || g_gpu.cache_count > 0 || g_gpu.disabled || g_gpu.cpu_ns > 0.0) {
        double ms = g_gpu.gpu_ns / 1e6;
        double gbs = g_gpu.gpu_ns > 0.0 ? (double)g_gpu.traffic_bytes / g_gpu.gpu_ns : 0.0;
        fprintf(stderr, "q4_gpu: calls=%llu syncs=%llu gpu_ms=%.3f avg_ms=%.3f traffic_mb=%.1f gbs=%.2f cache=%d entries=%.1fMB disabled=%d rss_kb=%llu memavail_kb=%llu\n",
                (unsigned long long)g_gpu.calls, (unsigned long long)g_gpu.sync_calls, ms,
                g_gpu.calls ? ms / (double)g_gpu.calls : 0.0,
                (double)g_gpu.traffic_bytes / (1024.0 * 1024.0), gbs,
                g_gpu.cache_count, (double)g_gpu.cache_bytes / (1024.0 * 1024.0),
                g_gpu.disabled, (unsigned long long)gpu_rss_kb(),
                (unsigned long long)gpu_mem_avail_kb());
        fprintf(stderr, "q4_gpu:   cpu_fallback_ms=%.3f quant_ms=%.3f\n", g_gpu.cpu_ns / 1e6, g_gpu.quant_ns / 1e6);
        if (g_gpu.ex_calls > 0 || g_gpu.ex_count > 0 || g_gpu.ex_persist_stop) {
            uint64_t ex_tot = g_gpu.ex_hits + g_gpu.ex_misses;
            double ex_rate = ex_tot ? (double)g_gpu.ex_hits * 100.0 / (double)ex_tot : 0.0;
            if (g_gpu.ex_count > 0 || g_gpu.ex_persist_ready || g_gpu.ex_persist_stop)
                fprintf(stderr, "q4_gpu: expert persistent bufs=%d bytes_mb=%.1f init_ms=%.1f ready=%d\n", g_gpu.ex_count, (double)g_gpu.ex_bytes / (1024.0 * 1024.0), g_gpu.ex_init_ns / 1e6, g_gpu.ex_persist_ready);
            fprintf(stderr, "q4_gpu: expert cap_mb=%.0f entries=%d bytes_mb=%.1f hits=%llu misses=%llu hit_rate=%.2f%% evictions=%llu layers=%llu read_mb=%.1f gpu_ms=%.3f avg_ms=%.3f\n",
                    (double)g_gpu.ex_max_bytes / (1024.0 * 1024.0), g_gpu.ex_count,
                    (double)g_gpu.ex_bytes / (1024.0 * 1024.0),
                    (unsigned long long)g_gpu.ex_hits, (unsigned long long)g_gpu.ex_misses, ex_rate,
                    (unsigned long long)g_gpu.ex_evictions, (unsigned long long)g_gpu.ex_calls,
                    (double)g_gpu.ex_read_bytes / (1024.0 * 1024.0), g_gpu.ex_ns / 1e6,
                    g_gpu.ex_calls ? g_gpu.ex_ns / 1e6 / (double)g_gpu.ex_calls : 0.0);
            for (int gs = 0; gs < 3; ++gs)
                for (int ds = 0; ds < 2; ++ds)
                    if (g_gpu.ex_calls_sel[gs][ds])
                        fprintf(stderr, "q4_gpu:   expert gate_sel=%d down_sel=%d layers=%llu gpu_ms=%.3f avg_ms=%.3f\n",
                                gs, ds, (unsigned long long)g_gpu.ex_calls_sel[gs][ds],
                                g_gpu.ex_ns_sel[gs][ds] / 1e6,
                                g_gpu.ex_ns_sel[gs][ds] / 1e6 / (double)g_gpu.ex_calls_sel[gs][ds]);
        }
        const char *tn[4] = {"Q4_K", "Q5_K", "Q8_0", "BF16"};
        for (int ti = 0; ti < 4; ++ti) {
            if (g_gpu.type_calls[ti])
                fprintf(stderr, "q4_gpu:   %s calls=%llu ms=%.3f gbs=%.2f\n", tn[ti],
                        (unsigned long long)g_gpu.type_calls[ti], g_gpu.type_ns[ti] / 1e6,
                        g_gpu.type_ns[ti] > 0.0 ? (double)g_gpu.type_bytes[ti] / g_gpu.type_ns[ti] : 0.0);
        }
    }
}

static int gpu_load_cl(void) {
    const char *libs[] = {"libOpenCL.so", "/vendor/lib64/libOpenCL.so", "/system/lib64/libOpenCL.so", NULL};
    for (int i = 0; libs[i] && !g_gpu.cl.h; ++i) g_gpu.cl.h = dlopen(libs[i], RTLD_NOW);
    if (!g_gpu.cl.h) {
        fprintf(stderr, "q4_gpu: dlopen libOpenCL failed: %s\n", dlerror());
        return -1;
    }
#define LOAD(name, sym) do { *(void **)(&g_gpu.cl.name) = dlsym(g_gpu.cl.h, sym); } while (0)
    LOAD(GetPlatformIDs, "clGetPlatformIDs");
    LOAD(GetDeviceIDs, "clGetDeviceIDs");
    LOAD(CreateContext, "clCreateContext");
    LOAD(CreateCommandQueue, "clCreateCommandQueue");
    LOAD(CreateProgramWithSource, "clCreateProgramWithSource");
    LOAD(BuildProgram, "clBuildProgram");
    LOAD(GetProgramBuildInfo, "clGetProgramBuildInfo");
    LOAD(CreateKernel, "clCreateKernel");
    LOAD(SetKernelArg, "clSetKernelArg");
    LOAD(CreateBuffer, "clCreateBuffer");
    LOAD(EnqueueWriteBuffer, "clEnqueueWriteBuffer");
    LOAD(EnqueueReadBuffer, "clEnqueueReadBuffer");
    LOAD(EnqueueNDRangeKernel, "clEnqueueNDRangeKernel");
    LOAD(Finish, "clFinish");
    LOAD(ReleaseMemObject, "clReleaseMemObject");
    LOAD(ReleaseKernel, "clReleaseKernel");
    LOAD(ReleaseProgram, "clReleaseProgram");
    LOAD(ReleaseCommandQueue, "clReleaseCommandQueue");
    LOAD(ReleaseContext, "clReleaseContext");
#undef LOAD
    if (!g_gpu.cl.GetPlatformIDs || !g_gpu.cl.GetDeviceIDs || !g_gpu.cl.CreateContext ||
        !g_gpu.cl.CreateCommandQueue || !g_gpu.cl.CreateProgramWithSource || !g_gpu.cl.BuildProgram ||
        !g_gpu.cl.CreateKernel || !g_gpu.cl.SetKernelArg || !g_gpu.cl.CreateBuffer ||
        !g_gpu.cl.EnqueueWriteBuffer || !g_gpu.cl.EnqueueReadBuffer ||
        !g_gpu.cl.EnqueueNDRangeKernel || !g_gpu.cl.Finish) {
        fprintf(stderr, "q4_gpu: missing OpenCL symbols\n");
        return -1;
    }
    return 0;
}

static int gpu_ensure_buf(cl_mem *buf, size_t *cap, size_t need, cl_bitfield flags, void *host) {
    if (need <= *cap && *buf) return 0;
    if (*buf) { g_gpu.cl.ReleaseMemObject(*buf); *buf = NULL; *cap = 0; }
    cl_int err = 0;
    size_t sz = need < 4096 ? 4096 : need;
    *buf = g_gpu.cl.CreateBuffer(g_gpu.ctx, flags, sz, host, &err);
    if (err != CL_SUCCESS || !*buf) {
        fprintf(stderr, "q4_gpu: CreateBuffer size=%zu err=%d flags=0x%x\n", sz, (int)err, (unsigned)flags);
        return -1;
    }
    *cap = sz;
    return 0;
}

static int gpu_init(void) {
    if (g_gpu.state != 0) return g_gpu.state == 1 ? 0 : -1;
    g_gpu.verify = gpu_env_is("Q4_ACCEL_VERIFY", "1");
    const char *cm = getenv("Q4_GPU_CACHE_MB");
    long mb = cm && *cm ? atol(cm) : 1408;
    if (mb < 8) mb = 8;
    g_gpu.cache_max_bytes = (uint64_t)mb * 1024u * 1024u;
    const char *ce = getenv("Q4_GPU_CACHE_ENTRIES");
    int cap = ce && *ce ? atoi(ce) : 1024;
    if (cap < 8) cap = 8;
    if (cap > 4096) cap = 4096;
    g_gpu.cache_cap = cap;
    if (gpu_load_cl() != 0) { g_gpu.state = -1; return -1; }
    cl_uint np = 0;
    if (g_gpu.cl.GetPlatformIDs(0, NULL, &np) != CL_SUCCESS || np == 0) {
        fprintf(stderr, "q4_gpu: no OpenCL platform\n");
        g_gpu.state = -1;
        return -1;
    }
    cl_platform_id plat = NULL;
    if (g_gpu.cl.GetPlatformIDs(1, &plat, NULL) != CL_SUCCESS || !plat) {
        fprintf(stderr, "q4_gpu: GetPlatformIDs failed\n");
        g_gpu.state = -1;
        return -1;
    }
    cl_uint nd = 0;
    if (g_gpu.cl.GetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &g_gpu.dev, &nd) != CL_SUCCESS || nd == 0) {
        fprintf(stderr, "q4_gpu: no GPU device\n");
        g_gpu.state = -1;
        return -1;
    }
    cl_int err = 0;
    g_gpu.ctx = g_gpu.cl.CreateContext(NULL, 1, &g_gpu.dev, NULL, NULL, &err);
    if (err != CL_SUCCESS || !g_gpu.ctx) {
        fprintf(stderr, "q4_gpu: CreateContext err=%d\n", (int)err);
        g_gpu.state = -1;
        return -1;
    }
    g_gpu.q = g_gpu.cl.CreateCommandQueue(g_gpu.ctx, g_gpu.dev, 0, &err);
    if (err != CL_SUCCESS || !g_gpu.q) {
        fprintf(stderr, "q4_gpu: CreateCommandQueue err=%d\n", (int)err);
        g_gpu.state = -1;
        return -1;
    }
    g_gpu.q2 = g_gpu.cl.CreateCommandQueue(g_gpu.ctx, g_gpu.dev, 0, &err);
    if (err != CL_SUCCESS || !g_gpu.q2) { g_gpu.q2 = g_gpu.q; err = CL_SUCCESS; }
    double tb0 = gpu_now_ns();
    for (int vi = 0; vi < Q4_GPU_NTV; ++vi) {
        char prefix[64];
        snprintf(prefix, sizeof(prefix), "#define TB %d\n", Q4_GPU_TB_VALS[vi]);
        size_t plen = strlen(prefix), slen = strlen(KERNEL_SRC);
        char *src = (char *)malloc(plen + slen + 1);
        if (!src) { g_gpu.state = -1; return -1; }
        memcpy(src, prefix, plen);
        memcpy(src + plen, KERNEL_SRC, slen + 1);
        const char *psrc = src;
        size_t psz = plen + slen;
        g_gpu.prog[vi] = g_gpu.cl.CreateProgramWithSource(g_gpu.ctx, 1, &psrc, &psz, &err);
        if (err != CL_SUCCESS || !g_gpu.prog[vi]) {
            fprintf(stderr, "q4_gpu: CreateProgramWithSource TB=%d err=%d\n", Q4_GPU_TB_VALS[vi], (int)err);
            free(src);
            g_gpu.state = -1;
            return -1;
        }
        err = g_gpu.cl.BuildProgram(g_gpu.prog[vi], 1, &g_gpu.dev, "", NULL, NULL);
        if (err != CL_SUCCESS) {
            char log[16384];
            size_t lsz = 0;
            memset(log, 0, sizeof(log));
            g_gpu.cl.GetProgramBuildInfo(g_gpu.prog[vi], g_gpu.dev, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, &lsz);
            fprintf(stderr, "q4_gpu: BuildProgram TB=%d err=%d log:\n%s\n", Q4_GPU_TB_VALS[vi], (int)err, log);
            free(src);
            g_gpu.state = -1;
            return -1;
        }
        free(src);
        g_gpu.k_q4k[vi] = g_gpu.cl.CreateKernel(g_gpu.prog[vi], "gemm_q4k", &err);
        if (err == CL_SUCCESS) g_gpu.k_q5k[vi] = g_gpu.cl.CreateKernel(g_gpu.prog[vi], "gemm_q5k", &err);
        if (err == CL_SUCCESS) g_gpu.k_q80[vi] = g_gpu.cl.CreateKernel(g_gpu.prog[vi], "gemm_q80", &err);
        if (err == CL_SUCCESS) g_gpu.k_bf16[vi] = g_gpu.cl.CreateKernel(g_gpu.prog[vi], "gemm_bf16", &err);
        if (err != CL_SUCCESS) {
            fprintf(stderr, "q4_gpu: CreateKernel TB=%d err=%d\n", Q4_GPU_TB_VALS[vi], (int)err);
            g_gpu.state = -1;
            return -1;
        }
    }
    {
        const char *eprefix = "#define TB 4\n";
        size_t plen = strlen(eprefix), slen = strlen(EXACT_KERNEL_SRC);
        char *src = (char *)malloc(plen + slen + 1);
        if (!src) { g_gpu.state = -1; return -1; }
        memcpy(src, eprefix, plen);
        memcpy(src + plen, EXACT_KERNEL_SRC, slen + 1);
        const char *psrc = src;
        size_t psz = plen + slen;
        g_gpu.prog_exact = g_gpu.cl.CreateProgramWithSource(g_gpu.ctx, 1, &psrc, &psz, &err);
        if (err == CL_SUCCESS && g_gpu.prog_exact)
            err = g_gpu.cl.BuildProgram(g_gpu.prog_exact, 1, &g_gpu.dev, "", NULL, NULL);
        if (err != CL_SUCCESS) {
            char log[16384];
            size_t lsz = 0;
            memset(log, 0, sizeof(log));
            if (g_gpu.prog_exact)
                g_gpu.cl.GetProgramBuildInfo(g_gpu.prog_exact, g_gpu.dev, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, &lsz);
            fprintf(stderr, "q4_gpu: exact BuildProgram err=%d log:\n%s\n", (int)err, log);
            free(src);
            g_gpu.state = -1;
            return -1;
        }
        free(src);
        g_gpu.k_q4k_exact = g_gpu.cl.CreateKernel(g_gpu.prog_exact, "gemm_q4k_exact", &err);
        if (err != CL_SUCCESS || !g_gpu.k_q4k_exact) {
            fprintf(stderr, "q4_gpu: exact CreateKernel err=%d\n", (int)err);
            g_gpu.state = -1;
            return -1;
        }
    }
    {
        const char *esrc = EXPERT_SRC;
        size_t esz = strlen(EXPERT_SRC);
        g_gpu.prog_exp = g_gpu.cl.CreateProgramWithSource(g_gpu.ctx, 1, &esrc, &esz, &err);
        if (err == CL_SUCCESS && g_gpu.prog_exp)
            err = g_gpu.cl.BuildProgram(g_gpu.prog_exp, 1, &g_gpu.dev, "", NULL, NULL);
        if (err != CL_SUCCESS) {
            char log[16384];
            size_t lsz = 0;
            memset(log, 0, sizeof(log));
            if (g_gpu.prog_exp)
                g_gpu.cl.GetProgramBuildInfo(g_gpu.prog_exp, g_gpu.dev, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, &lsz);
            fprintf(stderr, "q4_gpu: expert BuildProgram err=%d log:\n%s\n", (int)err, log);
            g_gpu.state = -1;
            return -1;
        }
        g_gpu.k_ex_gu_iq1s = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_gate_up_iq1s", &err);
        if (err == CL_SUCCESS) g_gpu.k_ex_gu_iq1m = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_gate_up_iq1m", &err);
        if (err == CL_SUCCESS) g_gpu.k_ex_gu_iq2xxs = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_gate_up_iq2xxs", &err);
        if (err == CL_SUCCESS) g_gpu.k_ex_down_iq2xxs = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_down_iq2xxs", &err);
        if (err == CL_SUCCESS) g_gpu.k_ex_down_iq2xs = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_down_iq2xs", &err);
        if (err == CL_SUCCESS) g_gpu.k_ex_swiglu = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_swiglu_q8k", &err);
        if (err == CL_SUCCESS) g_gpu.k_ex_gg_iq1s = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_group_gate_up_iq1s", &err);
        if (err == CL_SUCCESS) g_gpu.k_ex_gg_iq1m = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_group_gate_up_iq1m", &err);
        if (err == CL_SUCCESS) g_gpu.k_ex_gg_iq2xxs = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_group_gate_up_iq2xxs", &err);
        if (err == CL_SUCCESS) g_gpu.k_ex_gs_wiglu = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_group_swiglu_q8k", &err);
        if (err == CL_SUCCESS) g_gpu.k_ex_gd_iq2xxs = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_group_down_iq2xxs", &err);
        if (err == CL_SUCCESS) g_gpu.k_ex_gd_iq2xs = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_group_down_iq2xs", &err);
        if (err == CL_SUCCESS) g_gpu.k_ex_gg4_iq1s = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_group4_gate_up_iq1s", &err);
        if (err == CL_SUCCESS) g_gpu.k_ex_gg4_iq2xxs = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_group4_gate_up_iq2xxs", &err);
        if (err == CL_SUCCESS) g_gpu.k_ex_gd4_iq2xxs = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_group4_down_iq2xxs", &err);
        if (err == CL_SUCCESS) g_gpu.k_ex_gd4_iq2xs = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_group4_down_iq2xs", &err);
        if (err == CL_SUCCESS) g_gpu.k_ex_g42_iq1s = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_g4v2_gate_up_iq1s", &err);
        if (err == CL_SUCCESS) g_gpu.k_ex_g42_iq1m = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_g4v2_gate_up_iq1m", &err);
        if (err == CL_SUCCESS) g_gpu.k_ex_g42_iq2xxs = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_g4v2_gate_up_iq2xxs", &err);
        if (err == CL_SUCCESS) g_gpu.k_ex_gd42_iq2xxs = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_g4v2_down_iq2xxs", &err);
        if (err == CL_SUCCESS) g_gpu.k_ex_gd42_iq2xs = g_gpu.cl.CreateKernel(g_gpu.prog_exp, "expert_g4v2_down_iq2xs", &err);
        if (err != CL_SUCCESS) {
            fprintf(stderr, "q4_gpu: expert CreateKernel err=%d\n", (int)err);
            g_gpu.state = -1;
            return -1;
        }
        cl_int e2 = 0;
        g_gpu.grid_iq1s = g_gpu.cl.CreateBuffer(g_gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                                sizeof(Q4_IQ1S_GRID), (void *)Q4_IQ1S_GRID, &e2);
        if (e2 == CL_SUCCESS) g_gpu.grid_iq2xxs = g_gpu.cl.CreateBuffer(g_gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                                sizeof(Q4_IQ2XXS_GRID), (void *)Q4_IQ2XXS_GRID, &e2);
        if (e2 == CL_SUCCESS) g_gpu.grid_iq2xs = g_gpu.cl.CreateBuffer(g_gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                                sizeof(Q4_IQ2XS_GRID), (void *)Q4_IQ2XS_GRID, &e2);
        if (e2 == CL_SUCCESS) g_gpu.sign8 = g_gpu.cl.CreateBuffer(g_gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                                sizeof(Q4_SIGN8), (void *)Q4_SIGN8, &e2);
        if (e2 != CL_SUCCESS) {
            fprintf(stderr, "q4_gpu: expert grid buffer err=%d\n", (int)e2);
            g_gpu.state = -1;
            return -1;
        }
    }
    double tb1 = gpu_now_ns();
    {
        const char *e = getenv("Q4_GPU_EXPERT_CACHE_MB");
        long exmb = e && *e ? atol(e) : 64;
        if (exmb < 0) exmb = 0;
        if (exmb > 2048) exmb = 2048;
        g_gpu.ex_max_bytes = (uint64_t)exmb * 1024u * 1024u;
        e = getenv("Q4_GPU_TB");
        g_gpu.tb_force = e && *e ? atoi(e) : 0;
        e = getenv("Q4_GPU_LWS");
        g_gpu.lws_force = e && *e ? atoi(e) : 0;
        e = getenv("Q4_GPU_LWDIM");
        g_gpu.lws_dim_force = e && *e ? atoi(e) : -1;
        e = getenv("Q4_GPU_SKIP_MASK");
        g_gpu.skip_mask = e && *e ? (uint32_t)strtoul(e, NULL, 0) : 0u;
    }
    g_gpu.cache = (WCacheEntry *)calloc((size_t)g_gpu.cache_cap, sizeof(WCacheEntry));
    if (!g_gpu.cache) { g_gpu.state = -1; return -1; }
    if (!g_gpu.exit_installed) {
        atexit(gpu_report);
        g_gpu.exit_installed = 1;
    }
    g_gpu.state = 1;
    fprintf(stderr, "q4_gpu: ready build_ms=%.1f cache_max_mb=%ld verify=%d tb_force=%d lws_force=%d lws_dim=%d\n",
            (tb1 - tb0) / 1e6, mb, g_gpu.verify, g_gpu.tb_force, g_gpu.lws_force, g_gpu.lws_dim_force);
    return 0;
}

void q4_gpu_warmup(void) {
    if (!gpu_env_is("Q4_ACCEL", "gpu")) return;
    if (g_gpu.state == 0) (void)gpu_init();
}

static uint32_t gpu_blocks(uint32_t type, uint64_t cols) {
    if (type == T_Q4_K || type == T_Q5_K || type == T_Q6_K || type == T_IQ3_XXS ||
        type == T_IQ3_S || type == T_IQ2_S || type == T_IQ4_XS) return (uint32_t)(cols / 256u);
    if (type == T_Q8_0) return (uint32_t)(cols / 32u);
    if (type == T_BF16 || type == 0u) return (uint32_t)cols;
    return (uint32_t)(cols / 256u);
}
static size_t gpu_row_bytes(uint32_t type, uint64_t cols) {
    if (type == T_Q4_K) return (size_t)(cols / 256u) * 144u;
    if (type == T_Q5_K) return (size_t)(cols / 256u) * 176u;
    if (type == T_Q6_K) return (size_t)(cols / 256u) * 210u;
    if (type == T_IQ3_XXS) return (size_t)(cols / 256u) * 98u;
    if (type == T_IQ3_S) return (size_t)(cols / 256u) * 110u;
    if (type == T_IQ2_S) return (size_t)(cols / 256u) * 82u;
    if (type == T_IQ4_XS) return (size_t)(cols / 256u) * 136u;
    if (type == T_Q8_0) return (size_t)(cols / 32u) * 34u;
    if (type == 0u) return (size_t)cols * 4u;
    return (size_t)cols * 2u;
}
static int gpu_supported(uint32_t type) {
    return type == T_Q4_K || type == T_Q5_K || type == T_Q8_0 || type == T_BF16;
}
static float f32_to_f16_f32(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xffu) - 127;
    uint32_t mant = u & 0x7fffffu;
    uint32_t h;
    if (((u >> 23) & 0xffu) == 0xffu) {
        h = sign | 0x7c00u | (mant ? (uint32_t)((mant >> 13) | 1u) : 0u);
    } else if (exp > 15) {
        h = sign | 0x7c00u;
    } else if (exp < -14) {
        if (exp < -24) h = sign;
        else {
            uint32_t m = mant | 0x800000u;
            uint32_t shift = (uint32_t)(-exp - 14 + 13);
            uint32_t half = 1u << (shift - 1);
            uint32_t r = m >> shift;
            uint32_t rem = m & ((1u << shift) - 1u);
            if (rem > half || (rem == half && (r & 1u))) r++;
            h = sign | r;
        }
    } else {
        uint32_t m = mant + 0xfffu + ((mant >> 13) & 1u);
        uint32_t e = (uint32_t)(exp + 15);
        if (m & 0x800000u) { e++; m &= 0x7fffffu; }
        if (e >= 31) h = sign | 0x7c00u;
        else h = sign | (e << 10) | ((m >> 13) & 0x3ffu);
    }
    uint32_t hs = (uint32_t)(h & 0x8000u) << 16;
    uint32_t he = (h >> 10) & 0x1fu;
    uint32_t hm = h & 0x3ffu;
    uint32_t out;
    if (he == 0) {
        if (hm == 0) out = hs;
        else {
            int e = -14;
            while ((hm & 0x400u) == 0) { hm <<= 1; e--; }
            hm &= 0x3ffu;
            out = hs | ((uint32_t)(e + 127) << 23) | (hm << 13);
        }
    } else if (he == 31) {
        out = hs | 0x7f800000u | (hm << 13);
    } else {
        out = hs | ((he + 127 - 15) << 23) | (hm << 13);
    }
    float r;
    memcpy(&r, &out, 4);
    return r;
}
static void gpu_quant_q8k(const float *x, uint64_t cols, int8_t *q8, float *qd, int16_t *bs) {
    uint64_t blocks = cols / 256u;
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const float *xb = x + bi * 256u;
        float amax = 0.0f, maxv = 0.0f;
        for (int j = 0; j < 256; ++j) {
            float a = fabsf(xb[j]);
            if (a > amax) { amax = a; maxv = xb[j]; }
        }
        int8_t *qb = q8 + bi * 256u;
        int16_t *bb = bs + bi * 16u;
        if (amax == 0.0f) {
            qd[bi] = 0.0f;
            memset(qb, 0, 256);
            memset(bb, 0, 16 * sizeof(int16_t));
            continue;
        }
        float iscale = -127.0f / maxv;
        for (int j = 0; j < 256; ++j) {
            float fval = iscale * xb[j];
            float val = fval + 12582912.0f;
            uint32_t bits;
            memcpy(&bits, &val, 4);
            int32_t v = (int32_t)(bits & 0x007fffffu) - 0x00400000;
            if (v > 127) v = 127;
            qb[j] = (int8_t)v;
        }
        for (int g = 0; g < 16; ++g) {
            int32_t s = 0;
            for (int j = 0; j < 16; ++j) s += (int32_t)qb[g * 16 + j];
            bb[g] = (int16_t)s;
        }
        qd[bi] = 1.0f / iscale;
    }
}
static void gpu_quant_q80(const float *x, uint64_t cols, int8_t *q8, float *qd) {
    uint64_t blocks = cols / 32u;
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const float *xb = x + bi * 32u;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = amax != 0.0f ? 127.0f / amax : 0.0f;
        qd[bi] = f32_to_f16_f32(d);
        for (int j = 0; j < 32; ++j) {
            float v = xb[j] * id;
            float av = fabsf(v);
            int32_t ti = (int32_t)av;
            float frac = av - (float)ti;
            int32_t mag = frac > 0.5f ? ti + 1 : frac < 0.5f ? ti : ((ti & 1) == 0 ? ti : ti + 1);
            int32_t q = v < 0.0f ? -mag : mag;
            q8[bi * 32u + (uint64_t)j] = (int8_t)q;
        }
    }
}

// ---------------------------------------------------------------------------
// Test-only block-32 W8 dense weight path (Q4_DENSE_W8=1 absmax scale,
// Q4_DENSE_W8=2 least-squares dequant scale correction).  Decodes each source
// GGUF row to float, re-quantises independent 32-weight blocks to symmetric
// int8 with an fp16 scale (GGUF Q8_0 layout), then runs the real CPU Q8_0
// batch kernel on the generated buffer.  Default (env unset) is untouched.
// ---------------------------------------------------------------------------
static int q4_dense_w8_mode(void) {
    const char *e = getenv("Q4_DENSE_W8");
    if (!e || !*e || e[0] == '0') return 0;
    if (e[0] == '2') return 2;
    return 1;
}
static uint16_t w8_f32_to_f16_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xffu) - 127;
    uint32_t mant = u & 0x7fffffu;
    uint32_t h;
    if (((u >> 23) & 0xffu) == 0xffu) {
        h = sign | 0x7c00u | (mant ? (uint32_t)((mant >> 13) | 1u) : 0u);
    } else if (exp > 15) {
        h = sign | 0x7c00u;
    } else if (exp < -14) {
        if (exp < -24) h = sign;
        else {
            uint32_t m = mant | 0x800000u;
            uint32_t shift = (uint32_t)(-exp - 14 + 13);
            uint32_t half = 1u << (shift - 1);
            uint32_t r = m >> shift;
            uint32_t rem = m & ((1u << shift) - 1u);
            if (rem > half || (rem == half && (r & 1u))) r++;
            h = sign | r;
        }
    } else {
        uint32_t m = mant + 0xfffu + ((mant >> 13) & 1u);
        uint32_t e = (uint32_t)(exp + 15);
        if (m & 0x800000u) { e++; m &= 0x7fffffu; }
        if (e >= 31) h = sign | 0x7c00u;
        else h = sign | (e << 10) | ((m >> 13) & 0x3ffu);
    }
    return (uint16_t)h;
}
static float w8_f16_bits_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 31u;
    uint32_t mant = h & 1023u;
    if (exp == 0u) {
        if (mant == 0u) { float f; uint32_t u = sign; memcpy(&f, &u, 4); return f; }
        while ((mant & 1024u) == 0u) { mant <<= 1; exp--; }
        exp++;
        mant &= 1023u;
    } else if (exp == 31u) {
        uint32_t u = sign | 0x7f800000u | (mant << 13);
        float f; memcpy(&f, &u, 4); return f;
    }
    uint32_t u = sign | ((exp + 112u) << 23) | (mant << 13);
    float f; memcpy(&f, &u, 4);
    return f;
}
static void w8_scale_min(const uint8_t *blk, uint32_t j, int32_t *sc, int32_t *mn) {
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
typedef struct {
    const uint8_t *w;
    uint64_t abs_off, rows, cols, src_rb;
    uint32_t type;
    int mode;
    uint8_t *out;
    double *row_err, *row_norm;
} W8ConvCtx;
static void w8_conv_row(void *vc, uint64_t r) {
    W8ConvCtx *c = (W8ConvCtx *)vc;
    const uint8_t *row = c->w + c->abs_off + r * c->src_rb;
    uint64_t cols = c->cols;
    float vals[4096];
    if (c->type == T_Q4_K) {
        for (uint64_t bi = 0; bi < cols / 256u; ++bi) {
            const uint8_t *blk = row + bi * 144u;
            float d = w8_f16_bits_to_f32((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
            float dmin = w8_f16_bits_to_f32((uint16_t)(blk[2] | ((uint16_t)blk[3] << 8)));
            int32_t sc[8], mn[8];
            for (uint32_t j = 0; j < 8u; ++j) w8_scale_min(blk, j, &sc[j], &mn[j]);
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint8_t *qs = blk + 16u + 32u * j;
                float *v0 = vals + bi * 256u + 64u * j;
                float *v1 = v0 + 32u;
                for (uint32_t p = 0; p < 32u; ++p) {
                    v0[p] = d * (float)sc[2u * j] * (float)(qs[p] & 15u) - dmin * (float)mn[2u * j];
                    v1[p] = d * (float)sc[2u * j + 1u] * (float)(qs[p] >> 4) - dmin * (float)mn[2u * j + 1u];
                }
            }
        }
    } else if (c->type == T_Q5_K) {
        for (uint64_t bi = 0; bi < cols / 256u; ++bi) {
            const uint8_t *blk = row + bi * 176u;
            float d = w8_f16_bits_to_f32((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
            float dmin = w8_f16_bits_to_f32((uint16_t)(blk[2] | ((uint16_t)blk[3] << 8)));
            int32_t sc[8], mn[8];
            for (uint32_t j = 0; j < 8u; ++j) w8_scale_min(blk, j, &sc[j], &mn[j]);
            const uint8_t *qh = blk + 16u;
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint8_t *qs = blk + 48u + 32u * j;
                uint8_t hb0 = (uint8_t)(1u << (2u * j));
                uint8_t hb1 = (uint8_t)(1u << (2u * j + 1u));
                float *v0 = vals + bi * 256u + 64u * j;
                float *v1 = v0 + 32u;
                for (uint32_t p = 0; p < 32u; ++p) {
                    int32_t lo = (int32_t)(qs[p] & 15u) + ((qh[p] & hb0) ? 16 : 0);
                    int32_t hi = (int32_t)(qs[p] >> 4) + ((qh[p] & hb1) ? 16 : 0);
                    v0[p] = d * (float)sc[2u * j] * (float)lo - dmin * (float)mn[2u * j];
                    v1[p] = d * (float)sc[2u * j + 1u] * (float)hi - dmin * (float)mn[2u * j + 1u];
                }
            }
        }
    } else if (c->type == T_Q8_0) {
        for (uint64_t bi = 0; bi < cols / 32u; ++bi) {
            const uint8_t *blk = row + bi * 34u;
            float d = w8_f16_bits_to_f32((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
            for (uint32_t p = 0; p < 32u; ++p) vals[bi * 32u + p] = d * (float)(int8_t)blk[2u + p];
        }
    } else {
        for (uint64_t i = 0; i < cols; ++i) vals[i] = 0.0f;
    }
    uint8_t *dst = c->out + r * (cols / 32u) * 34u;
    double err = 0.0, norm = 0.0;
    for (uint64_t bi = 0; bi < cols / 32u; ++bi) {
        float *v = vals + bi * 32u;
        float amax = 0.0f;
        for (uint32_t p = 0; p < 32u; ++p) {
            float a = fabsf(v[p]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = amax != 0.0f ? 127.0f / amax : 0.0f;
        int32_t q[32];
        for (uint32_t p = 0; p < 32u; ++p) {
            float x = v[p] * id;
            float ax = fabsf(x);
            int32_t ti = (int32_t)ax;
            float frac = ax - (float)ti;
            int32_t mag = frac > 0.5f ? ti + 1 : frac < 0.5f ? ti : ((ti & 1) == 0 ? ti : ti + 1);
            int32_t qi = x < 0.0f ? -mag : mag;
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            q[p] = qi;
        }
        if (c->mode == 2 && amax != 0.0f) {
            double num = 0.0, den = 0.0;
            for (uint32_t p = 0; p < 32u; ++p) {
                num += (double)v[p] * (double)q[p];
                den += (double)q[p] * (double)q[p];
            }
            if (den > 0.0) d = (float)(num / den);
        }
        uint16_t db = w8_f32_to_f16_bits(d);
        float dq = w8_f16_bits_to_f32(db);
        uint8_t *blk = dst + bi * 34u;
        blk[0] = (uint8_t)(db & 0xffu);
        blk[1] = (uint8_t)(db >> 8);
        for (uint32_t p = 0; p < 32u; ++p) {
            blk[2u + p] = (uint8_t)(int8_t)q[p];
            double e = (double)v[p] - (double)dq * (double)q[p];
            err += e * e;
            norm += (double)v[p] * (double)v[p];
        }
    }
    c->row_err[r] = err;
    c->row_norm[r] = norm;
}
static int gpu_batched_cpu(uint32_t type, const uint8_t *w, size_t wlen,
                           uint64_t abs_off, uint64_t rows, uint64_t cols,
                           const float *x, uint64_t B, float *y, int hc_fast);
static int q4_dense_w8_gemm(const uint8_t *w, size_t wlen, uint64_t abs_off,
                            uint64_t rows, uint64_t cols, uint32_t type,
                            const float *x, size_t xlen, uint64_t B,
                            float *y, size_t ylen) {
    if (B == 0 || rows == 0 || cols == 0 || ylen < rows * B || xlen < cols * B) return -1;
    if (type != T_Q4_K && type != T_Q5_K && type != T_Q8_0) return -1;
    if ((cols % 32u) != 0u) return -1;
    size_t src_rb = gpu_row_bytes(type, cols);
    if (abs_off + rows * src_rb > wlen) return -1;
    size_t dst_rb = (size_t)(cols / 32u) * 34u;
    uint8_t *buf = (uint8_t *)malloc((size_t)rows * dst_rb);
    double *errs = (double *)malloc((size_t)rows * sizeof(double));
    double *norms = (double *)malloc((size_t)rows * sizeof(double));
    if (!buf || !errs || !norms) { free(buf); free(errs); free(norms); return -1; }
    W8ConvCtx c;
    c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols; c.src_rb = src_rb;
    c.type = type; c.mode = q4_dense_w8_mode(); c.out = buf; c.row_err = errs; c.row_norm = norms;
    double t0 = gpu_now_ns();
    q4_parallel_rows_force(w8_conv_row, &c, rows);
    double t1 = gpu_now_ns();
    static int print_count = 0;
    if (print_count < 12) {
        double se = 0.0, sn = 0.0;
        for (uint64_t r = 0; r < rows; ++r) { se += errs[r]; sn += norms[r]; }
        double rel = sn > 0.0 ? sqrt(se / sn) : 0.0;
        fprintf(stderr, "q4_dense_w8: mode=%d type=%u shape=%llux%llu rel_l2=%.6g conv_ms=%.2f\n",
                c.mode, (unsigned)type, (unsigned long long)rows, (unsigned long long)cols,
                rel, (t1 - t0) / 1e6);
        print_count++;
    }
    free(errs); free(norms);
    int rc = gpu_batched_cpu(T_Q8_0, buf, (size_t)rows * dst_rb, 0, rows, cols, x, B, y, 1);
    double t2 = gpu_now_ns();
    if (print_count <= 12) {
        static int gemm_count = 0;
        if (gemm_count < 6) {
            fprintf(stderr, "q4_dense_w8: gemm shape=%llux%llu B=%llu ms=%.2f\n",
                    (unsigned long long)rows, (unsigned long long)cols,
                    (unsigned long long)B, (t2 - t1) / 1e6);
            gemm_count++;
        }
    }
    free(buf);
    return rc;
}

static void gpu_quant_bf16(const float *x, uint64_t n, uint16_t *out) {
    for (uint64_t i = 0; i < n; ++i) {
        uint32_t u;
        memcpy(&u, &x[i], 4);
        uint32_t mag = u & 0x7fffffffu;
        uint32_t bits = mag > 0x7f800000u ? ((u >> 16) | 64u)
                                          : ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        out[i] = (uint16_t)bits;
    }
}
static void gpu_ensure_host(void) {
    // Host staging buffers are grown by callers; kept here for symmetry.
}
static int gpu_cpu_fallback_inner(uint32_t type, const uint8_t *w, size_t wlen,
                            uint64_t abs_off, uint64_t rows, uint64_t cols,
                            const float *x, uint64_t B, float *y,
                            uint64_t *quant_ns_out, uint64_t *matvec_ns_out) {
    uint64_t quant_ns = 0u, matvec_ns = 0u;
    uint64_t blocks = gpu_blocks(type, cols);
    int need_q8k = type != T_BF16 && type != T_Q8_0;
    int8_t *aq = (int8_t *)malloc((size_t)cols);
    float *qd = (float *)malloc((size_t)blocks * sizeof(float));
    int16_t *bs = need_q8k ? (int16_t *)malloc((size_t)blocks * 16u * sizeof(int16_t)) : NULL;
    uint16_t *x16 = type == T_BF16 ? (uint16_t *)malloc((size_t)cols * sizeof(uint16_t)) : NULL;
    if (!aq || !qd || (need_q8k && !bs) || (type == T_BF16 && !x16)) {
        free(aq); free(qd); free(bs); free(x16);
        return -1;
    }
    for (uint64_t t = 0; t < B; ++t) {
        const float *xt = x + t * cols;
        float *yt = y + t * rows;
        double tq0 = gpu_now_ns();
        if (type == T_BF16) {
            gpu_quant_bf16(xt, cols, x16);
        } else if (type == T_Q8_0) {
            gpu_quant_q80(xt, cols, aq, qd);
        } else {
            gpu_quant_q8k(xt, cols, aq, qd, bs);
        }
        double tq1 = gpu_now_ns();
        quant_ns += (uint64_t)(tq1 - tq0);
        double tm0 = gpu_now_ns();
        if (type == T_BF16) {
            q4_matvec_bf16(w, wlen, abs_off, rows, cols, x16, (size_t)cols, yt, (size_t)rows);
        } else if (type == T_Q8_0) {
            q4_matvec_q8_0_q8(w, wlen, abs_off, rows, cols, aq, (size_t)cols, qd, (size_t)blocks, yt, (size_t)rows);
        } else if (type == T_Q4_K) {
            q4_matvec_q4k_q8(w, wlen, abs_off, rows, cols, aq, (size_t)cols, qd, (size_t)blocks, bs, (size_t)blocks * 16u, yt, (size_t)rows);
        } else if (type == T_Q5_K) {
            q4_matvec_q5k_q8(w, wlen, abs_off, rows, cols, aq, (size_t)cols, qd, (size_t)blocks, bs, (size_t)blocks * 16u, yt, (size_t)rows);
        } else {
            q4_matvec_any_q8(w, wlen, abs_off, rows, cols, type, aq, (size_t)cols, qd, (size_t)blocks, bs, (size_t)blocks * 16u, yt, (size_t)rows);
        }
        double tm1 = gpu_now_ns();
        matvec_ns += (uint64_t)(tm1 - tm0);
    }
    free(aq); free(qd); free(bs); free(x16);
    if (quant_ns_out) *quant_ns_out = quant_ns;
    if (matvec_ns_out) *matvec_ns_out = matvec_ns;
    return 0;
}
static int gpu_cpu_fallback(uint32_t type, const uint8_t *w, size_t wlen,
                            uint64_t abs_off, uint64_t rows, uint64_t cols,
                            const float *x, uint64_t B, float *y) {
    uint64_t p0 = q4_pool_ns(), s0 = q4_pool_spin_ns();
    uint64_t quant_ns = 0u, matvec_ns = 0u;
    double t0 = gpu_now_ns();
    int r = gpu_cpu_fallback_inner(type, w, wlen, abs_off, rows, cols, x, B, y,
                                   &quant_ns, &matvec_ns);
    double t1 = gpu_now_ns();
    uint64_t p1 = q4_pool_ns(), s1 = q4_pool_spin_ns();
    g_gpu.cpu_ns += t1 - t0;
    int kind = pref_classify(g_pref_kind, type, rows, cols);
    if (kind && (type == T_Q4_K || type == T_Q5_K || type == T_Q8_0 || type == T_BF16)) {
        uint64_t bytes = (uint64_t)gpu_row_bytes(type, cols) * rows * B;
        pref_add(kind, type, rows, cols, 0, B, t1 - t0, quant_ns, p1 - p0, s1 - s0, bytes);
    }
    return r;
}

static cl_mem gpu_weight_buffer(const uint8_t *w, size_t wlen, uint64_t abs_off,
                                uint32_t type, uint32_t rows, uint64_t cols, uint64_t bytes, int *err_out, int *temp_out) {
    *err_out = 0;
    *temp_out = 0;
    for (int i = 0; i < g_gpu.cache_count; ++i) {
        WCacheEntry *e = &g_gpu.cache[i];
        if (e->abs_off == abs_off && e->type == type && e->rows == rows && e->cols == (uint32_t)cols) {
            e->last_use = ++g_gpu.use_clock;
            g_gpu.wcache_hits++;
            return e->mem;
        }
    }
    g_gpu.wcache_misses++;
    if (abs_off > (uint64_t)wlen || bytes > (uint64_t)wlen - abs_off) { *err_out = -1; return NULL; }
    if (bytes > g_gpu.cache_max_bytes) {
        // Do not cache a single oversized tensor; create a temporary buffer.
        cl_int err = 0;
        cl_mem mem = g_gpu.cl.CreateBuffer(g_gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR,
                                           (size_t)bytes, (void *)(w + abs_off), &err);
        if (err != CL_SUCCESS) { *err_out = (int)err; return NULL; }
        *temp_out = 1;
        return mem;
    }
    while (g_gpu.cache_bytes + bytes > g_gpu.cache_max_bytes && g_gpu.cache_count > 0) {
        int old = 0;
        for (int i = 1; i < g_gpu.cache_count; ++i)
            if (g_gpu.cache[i].last_use < g_gpu.cache[old].last_use) old = i;
        WCacheEntry *e = &g_gpu.cache[old];
        g_gpu.cl.ReleaseMemObject(e->mem);
        g_gpu.cache_bytes -= e->bytes;
        g_gpu.wcache_evictions++;
        g_gpu.cache[old] = g_gpu.cache[g_gpu.cache_count - 1];
        g_gpu.cache_count--;
    }
    if (g_gpu.cache_count >= g_gpu.cache_cap) {
        int old = 0;
        for (int i = 1; i < g_gpu.cache_count; ++i)
            if (g_gpu.cache[i].last_use < g_gpu.cache[old].last_use) old = i;
        WCacheEntry *e = &g_gpu.cache[old];
        g_gpu.cl.ReleaseMemObject(e->mem);
        g_gpu.cache_bytes -= e->bytes;
        g_gpu.wcache_evictions++;
        g_gpu.cache[old] = g_gpu.cache[g_gpu.cache_count - 1];
        g_gpu.cache_count--;
    }
    cl_int err = 0;
    cl_mem mem = g_gpu.cl.CreateBuffer(g_gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR,
                                       (size_t)bytes, (void *)(w + abs_off), &err);
    if (err != CL_SUCCESS || !mem) {
        fprintf(stderr, "q4_gpu: weight CreateBuffer off=%llu bytes=%llu err=%d\n",
                (unsigned long long)abs_off, (unsigned long long)bytes, (int)err);
        *err_out = (int)err;
        return NULL;
    }
    WCacheEntry *e = &g_gpu.cache[g_gpu.cache_count++];
    e->abs_off = abs_off;
    e->bytes = bytes;
    e->type = type;
    e->rows = rows;
    e->cols = (uint32_t)cols;
    e->last_use = ++g_gpu.use_clock;
    e->mem = mem;
    g_gpu.cache_bytes += bytes;
    return mem;
}

static void gpu_verify_compare(const float *y_gpu, const float *y_cpu, uint64_t n,
                               const char *tag, int *mismatch) {
    double maxabs = 0.0, sqe = 0.0, sqr = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        double d = (double)y_gpu[i] - (double)y_cpu[i];
        if (fabs(d) > maxabs) maxabs = fabs(d);
        sqe += d * d;
        sqr += (double)y_cpu[i] * (double)y_cpu[i];
    }
    double rms_rel = sqrt(sqe / (sqr + 1e-30));
    double thresh = (strcmp(tag, "BF16") == 0) ? 1e-3 : 1e-4;
    *mismatch = rms_rel > thresh;
    fprintf(stderr, "[accel verify] gpu %s n=%llu maxabs=%.3g rms_rel=%.3g %s\n",
            tag, (unsigned long long)n, maxabs, rms_rel, *mismatch ? "MISMATCH" : "PASS");
}

void q4_gpu_gemm_f32(const uint8_t *w, size_t wlen, uint64_t abs_off,
                     uint64_t rows, uint64_t cols, uint32_t type,
                     const float *x, size_t xlen, uint64_t B,
                     float *y, size_t ylen) {
    if (B == 0 || rows == 0 || cols == 0 || ylen < rows * B || xlen < cols * B) return;
    g_gemm_total++;
    {
        uint32_t bit = type == T_Q4_K ? 1u : type == T_Q5_K ? 2u : type == T_Q8_0 ? 4u : 8u;
        if (!gpu_env_is("Q4_ACCEL", "gpu") || g_gpu.disabled || !gpu_supported(type) ||
            (g_gpu.skip_mask & bit)) {
            g_gemm_cpu++;
            if (gpu_cpu_fallback(type, w, wlen, abs_off, rows, cols, x, B, y) != 0)
                for (size_t i = 0; i < ylen; ++i) y[i] = 0.0f;
            return;
        }
    }
    if (g_gpu.state == 0 && gpu_init() != 0) {
        g_gemm_cpu++;
        if (gpu_cpu_fallback(type, w, wlen, abs_off, rows, cols, x, B, y) != 0)
            for (size_t i = 0; i < ylen; ++i) y[i] = 0.0f;
        return;
    }
    if (g_gpu.state != 1) {
        g_gemm_cpu++;
        if (gpu_cpu_fallback(type, w, wlen, abs_off, rows, cols, x, B, y) != 0)
            for (size_t i = 0; i < ylen; ++i) y[i] = 0.0f;
        return;
    }
    size_t rb = gpu_row_bytes(type, cols);
    uint64_t bytes = (uint64_t)rb * rows;
    int werr = 0, wtemp = 0;
    cl_mem wb = gpu_weight_buffer(w, wlen, abs_off, type, (uint32_t)rows, cols, bytes, &werr, &wtemp);
    if (!wb) {
        g_gemm_cpu++;
        if (gpu_cpu_fallback(type, w, wlen, abs_off, rows, cols, x, B, y) != 0)
            for (size_t i = 0; i < ylen; ++i) y[i] = 0.0f;
        return;
    }
    uint64_t blocks = gpu_blocks(type, cols);
    size_t aq_need = (size_t)B * (size_t)cols;
    size_t qd_need = (size_t)B * (size_t)blocks * sizeof(float);
    size_t bs_need = (type == T_Q4_K || type == T_Q5_K) ? (size_t)B * (size_t)blocks * 16u * sizeof(int16_t) : 0;
    size_t x16_need = type == T_BF16 ? (size_t)B * (size_t)cols * sizeof(uint16_t) : 0;
    size_t y_need = (size_t)B * (size_t)rows * sizeof(float);
    if (g_gpu.h_aq_sz < aq_need) {
        int8_t *p = (int8_t *)realloc(g_gpu.h_aq, aq_need);
        if (!p) goto cpu_fallback;
        g_gpu.h_aq = p; g_gpu.h_aq_sz = aq_need;
    }
    if (g_gpu.h_qd_sz < qd_need) {
        float *p = (float *)realloc(g_gpu.h_qd, qd_need);
        if (!p) goto cpu_fallback;
        g_gpu.h_qd = p; g_gpu.h_qd_sz = qd_need;
    }
    if (bs_need && g_gpu.h_bs_sz < bs_need) {
        int16_t *p = (int16_t *)realloc(g_gpu.h_bs, bs_need);
        if (!p) goto cpu_fallback;
        g_gpu.h_bs = p; g_gpu.h_bs_sz = bs_need;
    }
    if (x16_need && g_gpu.h_x16_sz < x16_need) {
        uint16_t *p = (uint16_t *)realloc(g_gpu.h_x16, x16_need);
        if (!p) goto cpu_fallback;
        g_gpu.h_x16 = p; g_gpu.h_x16_sz = x16_need;
    }
    double tq0 = gpu_now_ns();
    for (uint64_t t = 0; t < B; ++t) {
        const float *xt = x + t * cols;
        if (type == T_BF16) {
            gpu_quant_bf16(xt, cols, g_gpu.h_x16 + t * cols);
        } else if (type == T_Q8_0) {
            gpu_quant_q80(xt, cols, g_gpu.h_aq + t * cols, g_gpu.h_qd + t * blocks);
        } else {
            gpu_quant_q8k(xt, cols, g_gpu.h_aq + t * cols, g_gpu.h_qd + t * blocks,
                          g_gpu.h_bs + t * blocks * 16u);
        }
    }
    double tq1 = gpu_now_ns();
    g_gpu.quant_ns += tq1 - tq0;
    if (type != T_BF16) {
        if (gpu_ensure_buf(&g_gpu.in_aq, &g_gpu.in_aq_sz, aq_need, CL_MEM_READ_WRITE, NULL) != 0) goto cpu_fallback;
        if (gpu_ensure_buf(&g_gpu.in_qd, &g_gpu.in_qd_sz, qd_need, CL_MEM_READ_WRITE, NULL) != 0) goto cpu_fallback;
        if (bs_need && gpu_ensure_buf(&g_gpu.in_bs, &g_gpu.in_bs_sz, bs_need, CL_MEM_READ_WRITE, NULL) != 0) goto cpu_fallback;
    }
    if (x16_need && gpu_ensure_buf(&g_gpu.in_x16, &g_gpu.in_x16_sz, x16_need, CL_MEM_READ_WRITE, NULL) != 0) goto cpu_fallback;
    if (gpu_ensure_buf(&g_gpu.out_buf, &g_gpu.out_sz, y_need, CL_MEM_READ_WRITE, NULL) != 0) goto cpu_fallback;

    int vi;
    if (g_gpu.tb_force == 1) vi = 0;
    else if (g_gpu.tb_force == 4) vi = 1;
    else if (g_gpu.tb_force == 8) vi = 2;
    else if (B <= 1u) vi = 0;
    else vi = 1;
    int tbv = Q4_GPU_TB_VALS[vi];
    cl_kernel k = type == T_Q4_K ? g_gpu.k_q4k[vi] : type == T_Q5_K ? g_gpu.k_q5k[vi]
                 : type == T_Q8_0 ? g_gpu.k_q80[vi] : g_gpu.k_bf16[vi];
    double t0 = gpu_now_ns();
    cl_int err = CL_SUCCESS;
    if (type == T_BF16) {
        err = g_gpu.cl.EnqueueWriteBuffer(g_gpu.q, g_gpu.in_x16, CL_TRUE, 0, x16_need, g_gpu.h_x16, 0, NULL, NULL);
        int rows_i = (int)rows, cols_i = (int)cols, B_i = (int)B;
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 0, sizeof(cl_mem), &wb);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 1, sizeof(cl_mem), &g_gpu.in_x16);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 2, sizeof(cl_mem), &g_gpu.out_buf);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 3, sizeof(int), &rows_i);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 4, sizeof(int), &cols_i);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 5, sizeof(int), &B_i);
    } else {
        err = g_gpu.cl.EnqueueWriteBuffer(g_gpu.q, g_gpu.in_aq, CL_TRUE, 0, aq_need, g_gpu.h_aq, 0, NULL, NULL);
        if (err == CL_SUCCESS)
            err = g_gpu.cl.EnqueueWriteBuffer(g_gpu.q, g_gpu.in_qd, CL_TRUE, 0, qd_need, g_gpu.h_qd, 0, NULL, NULL);
        if (err == CL_SUCCESS && bs_need)
            err = g_gpu.cl.EnqueueWriteBuffer(g_gpu.q, g_gpu.in_bs, CL_TRUE, 0, bs_need, g_gpu.h_bs, 0, NULL, NULL);
        if (type == T_Q8_0) {
            int rows_i = (int)rows, cols_i = (int)cols, B_i = (int)B;
            if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 0, sizeof(cl_mem), &wb);
            if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 1, sizeof(cl_mem), &g_gpu.in_aq);
            if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 2, sizeof(cl_mem), &g_gpu.in_qd);
            if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 3, sizeof(cl_mem), &g_gpu.out_buf);
            if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 4, sizeof(int), &rows_i);
            if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 5, sizeof(int), &cols_i);
            if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 6, sizeof(int), &B_i);
        } else {
            int rows_i = (int)rows, cols_i = (int)cols, B_i = (int)B;
            if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 0, sizeof(cl_mem), &wb);
            if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 1, sizeof(cl_mem), &g_gpu.in_aq);
            if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 2, sizeof(cl_mem), &g_gpu.in_qd);
            if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 3, sizeof(cl_mem), &g_gpu.in_bs);
            if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 4, sizeof(cl_mem), &g_gpu.out_buf);
            if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 5, sizeof(int), &rows_i);
            if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 6, sizeof(int), &cols_i);
            if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 7, sizeof(int), &B_i);
        }
    }
    if (err == CL_SUCCESS) {
        size_t ntb = (size_t)((B + (uint64_t)tbv - 1u) / (uint64_t)tbv);
        size_t g[2] = {(size_t)rows, ntb};
        size_t l[2] = {1, 1};
        size_t *lp = NULL;
        int lws = g_gpu.lws_force;
        if (lws <= 0) lws = 64;
        if (lws > 0) {
            int dim = g_gpu.lws_dim_force;
            if (dim == 0) {
                if ((size_t)rows % (size_t)lws == 0) { l[0] = (size_t)lws; l[1] = 1; lp = l; }
            } else if (dim == 1) {
                if (ntb % (size_t)lws == 0) { l[0] = 1; l[1] = (size_t)lws; lp = l; }
            } else {
                if ((size_t)rows % (size_t)lws == 0) { l[0] = (size_t)lws; l[1] = 1; lp = l; }
                else if (ntb % (size_t)lws == 0) { l[0] = 1; l[1] = (size_t)lws; lp = l; }
            }
            if (!lp && lws > 0 && gpu_lws_pad_enabled()) {
                l[0] = (size_t)lws; l[1] = 1; lp = l;
                g[0] = ((size_t)rows + (size_t)lws - 1u) / (size_t)lws * (size_t)lws;
            }
        }
        err = g_gpu.cl.EnqueueNDRangeKernel(g_gpu.q, k, 2, NULL, g, lp, 0, NULL, NULL);
    }
    double tmid = gpu_now_ns();
    if (err == CL_SUCCESS)
        err = g_gpu.cl.EnqueueReadBuffer(g_gpu.q, g_gpu.out_buf, CL_TRUE, 0, y_need, y, 0, NULL, NULL);
    if (wtemp) g_gpu.cl.ReleaseMemObject(wb);
    g_blocking_readbacks++;
    double t1 = gpu_now_ns();
    if (err != CL_SUCCESS) {
        fprintf(stderr, "q4_gpu: enqueue/read failed err=%d type=%u rows=%llu cols=%llu B=%llu; CPU fallback\n",
                (int)err, type, (unsigned long long)rows, (unsigned long long)cols, (unsigned long long)B);
        goto cpu_fallback;
    }
    g_gemm_gpu++;
    g_gpu.calls++;
    g_gpu.traffic_bytes += bytes * B;
    g_gpu.gpu_ns += (t1 - t0);
    q4_gpu_shape_add(type, rows, cols, bytes * B, tq1 - tq0, tmid - t0, t1 - tmid);
    {
        int ti = type == T_Q4_K ? 0 : type == T_Q5_K ? 1 : type == T_Q8_0 ? 2 : 3;
        g_gpu.type_calls[ti]++;
        g_gpu.type_bytes[ti] += bytes * B;
        g_gpu.type_ns[ti] += (t1 - t0);
    }
    if (g_gpu.verify) {
        float *ref = (float *)malloc((size_t)rows * (size_t)B * sizeof(float));
        if (ref) {
            if (gpu_cpu_fallback(type, w, wlen, abs_off, rows, cols, x, B, ref) == 0) {
                int mismatch = 0;
                const char *tag = type == T_Q4_K ? "Q4_K" : type == T_Q5_K ? "Q5_K" : type == T_Q8_0 ? "Q8_0" : "BF16";
                gpu_verify_compare(y, ref, rows * B, tag, &mismatch);
                if (mismatch) {
                    memcpy(y, ref, (size_t)rows * (size_t)B * sizeof(float));
                    g_gpu.disabled = 1;
                    fprintf(stderr, "q4_gpu: verification mismatch; CPU fallback enabled\n");
                }
            }
            free(ref);
        }
    }
    return;
cpu_fallback:
    g_gemm_cpu++;
    if (gpu_cpu_fallback(type, w, wlen, abs_off, rows, cols, x, B, y) != 0)
        for (size_t i = 0; i < ylen; ++i) y[i] = 0.0f;
}

static int q4_prefill_batched_qkv_enabled(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("Q4_PREFILL_BATCHED_QKV");
        mode = (e && e[0] == '0') ? 0 : 1;
    }
    return mode;
}

static uint64_t q4_prefill_batched_block(void) {
    static uint64_t block = 0;
    if (block == 0) {
        const char *e = getenv("Q4_PREFILL_BATCHED_BLOCK");
        if (!e || !*e) e = getenv("Q4_PREFILL_BATCHED_QKV_BLOCK");
        long v = (e && *e) ? strtol(e, NULL, 10) : 128;
        if (v < 1) v = 1;
        if (v > 256) v = 256;
        block = (uint64_t)v;
    }
    return block;
}

typedef struct {
    uint32_t type;
    const float *x;
    uint64_t cols, blocks, t0;
    int8_t *aq;
    float *qd;
    int16_t *bs;
    uint16_t *x16;
} GpuHcQuantCtx;
static void gpu_hc_quant_token_row(void *vc, uint64_t t) {
    GpuHcQuantCtx *q = (GpuHcQuantCtx *)vc;
    const float *xt = q->x + (q->t0 + t) * q->cols;
    if (q->type == T_BF16)
        gpu_quant_bf16(xt, q->cols, q->x16 + t * q->cols);
    else if (q->type == T_Q8_0)
        gpu_quant_q80(xt, q->cols, q->aq + t * q->cols, q->qd + t * q->blocks);
    else
        gpu_quant_q8k(xt, q->cols, q->aq + t * q->cols, q->qd + t * q->blocks, q->bs + t * q->blocks * 16u);
}
static int gpu_batched_cpu(uint32_t type, const uint8_t *w, size_t wlen,
                           uint64_t abs_off, uint64_t rows, uint64_t cols,
                           const float *x, uint64_t B, float *y, int hc_fast) {
    double tb0 = gpu_now_ns();
    uint64_t quant_ns = 0u, pool_ns = 0u, spin_ns = 0u, nblk = 0u;
    uint64_t blocks = gpu_blocks(type, cols);
    uint64_t blk = q4_prefill_batched_block();
    int8_t *aq = type == T_BF16 ? NULL : (int8_t *)malloc((size_t)blk * (size_t)cols);
    float *qd = type == T_BF16 ? NULL : (float *)malloc((size_t)blk * (size_t)blocks * sizeof(float));
    int16_t *bs = (type == T_Q4_K || type == T_Q5_K)
                ? (int16_t *)malloc((size_t)blk * (size_t)blocks * 16u * sizeof(int16_t)) : NULL;
    uint16_t *x16 = type == T_BF16 ? (uint16_t *)malloc((size_t)blk * (size_t)cols * sizeof(uint16_t)) : NULL;
    if ((type != T_BF16 && (!aq || !qd)) || ((type == T_Q4_K || type == T_Q5_K) && !bs) ||
        (type == T_BF16 && !x16)) {
        free(aq); free(qd); free(bs); free(x16);
        return -1;
    }
    for (uint64_t t0 = 0; t0 < B; t0 += blk) {
        uint64_t nt = B - t0;
        if (nt > blk) nt = blk;
        nblk++;
        double tq0 = gpu_now_ns();
        if (hc_fast) {
            GpuHcQuantCtx qc;
            qc.type = type; qc.x = x; qc.cols = cols; qc.blocks = blocks; qc.t0 = t0;
            qc.aq = aq; qc.qd = qd; qc.bs = bs; qc.x16 = x16;
            q4_parallel_rows_force(gpu_hc_quant_token_row, &qc, nt);
        } else {
            for (uint64_t t = 0; t < nt; ++t) {
                const float *xt = x + (t0 + t) * cols;
                if (type == T_BF16)
                    gpu_quant_bf16(xt, cols, x16 + t * cols);
                else if (type == T_Q8_0)
                    gpu_quant_q80(xt, cols, aq + t * cols, qd + t * blocks);
                else
                    gpu_quant_q8k(xt, cols, aq + t * cols, qd + t * blocks, bs + t * blocks * 16u);
            }
        }
        double tq1 = gpu_now_ns();
        quant_ns += (uint64_t)(tq1 - tq0);
        float *yt = y + t0 * rows;
        uint64_t p0 = q4_pool_ns(), s0 = q4_pool_spin_ns();
        int qkv_fast = (hc_fast == 3);
        if (type == T_Q4_K) {
            if (qkv_fast)
                q4_matvec_batch_q4k_q8_qkv_fast(w, wlen, abs_off, rows, cols, aq, qd, bs, nt, yt);
            else if (hc_fast == 1)
                q4_matvec_batch_q4k_q8_fast(w, wlen, abs_off, rows, cols, aq, qd, bs, nt, yt);
            else
                q4_matvec_batch_q4k_q8(w, wlen, abs_off, rows, cols, aq, qd, bs, nt, yt);
        } else if (type == T_Q5_K) {
            if (hc_fast == 2 || (qkv_fast && rows != 8192u))
                q4_matvec_batch_q5k_q8_fast(w, wlen, abs_off, rows, cols, aq, qd, bs, nt, yt);
            else
                q4_matvec_batch_q5k_q8(w, wlen, abs_off, rows, cols, aq, qd, bs, nt, yt);
        } else if (type == T_Q8_0) {
            if (hc_fast == 1 || qkv_fast)
                q4_matvec_batch_q8_0_q8_fast(w, wlen, abs_off, rows, cols, aq, qd, nt, yt);
            else
                q4_matvec_batch_q8_0_q8(w, wlen, abs_off, rows, cols, aq, qd, nt, yt);
        } else
            q4_matvec_batch_bf16(w, wlen, abs_off, rows, cols, x16, nt, yt);
        pool_ns += q4_pool_ns() - p0;
        spin_ns += q4_pool_spin_ns() - s0;
    }
    free(aq); free(qd); free(bs); free(x16);
    double tb1 = gpu_now_ns();
    int kind = pref_classify(g_pref_kind, type, rows, cols);
    if (kind && (type == T_Q4_K || type == T_Q5_K || type == T_Q8_0 || type == T_BF16)) {
        uint64_t bytes = (uint64_t)gpu_row_bytes(type, cols) * rows * nblk;
        pref_add(kind, type, rows, cols, (hc_fast == 3) ? 1 : (hc_fast ? 2 : 1), B, tb1 - tb0,
                 quant_ns, pool_ns, spin_ns, bytes);
    }
    return 0;
}

static void gpu_batched_gemm_f32_ex(const uint8_t *w, size_t wlen, uint64_t abs_off,
                                 uint64_t rows, uint64_t cols, uint32_t type,
                                 const float *x, size_t xlen, uint64_t B,
                                 float *y, size_t ylen, int hc_fast) {
    if (B == 0 || rows == 0 || cols == 0 || ylen < rows * B || xlen < cols * B) return;
    if (type != T_Q4_K && type != T_Q5_K && type != T_Q8_0 && type != T_BF16) {
        q4_gpu_gemm_f32(w, wlen, abs_off, rows, cols, type, x, xlen, B, y, ylen);
        return;
    }
    uint32_t bit = type == T_Q4_K ? 1u : type == T_Q5_K ? 2u : type == T_Q8_0 ? 4u : 8u;
    if (gpu_env_is("Q4_ACCEL", "gpu") && !g_gpu.disabled && gpu_supported(type) &&
        !(g_gpu.skip_mask & bit)) {
        q4_gpu_gemm_f32(w, wlen, abs_off, rows, cols, type, x, xlen, B, y, ylen);
        return;
    }
    g_gemm_total++;
    g_gemm_cpu++;
    double t0 = gpu_now_ns();
    int rc = gpu_batched_cpu(type, w, wlen, abs_off, rows, cols, x, B, y, hc_fast);
    g_gpu.cpu_ns += gpu_now_ns() - t0;
    if (rc != 0) {
        if (gpu_cpu_fallback(type, w, wlen, abs_off, rows, cols, x, B, y) != 0)
            for (size_t i = 0; i < ylen; ++i) y[i] = 0.0f;
    }
}

static void gpu_batched_gemm_f32(const uint8_t *w, size_t wlen, uint64_t abs_off,
                                 uint64_t rows, uint64_t cols, uint32_t type,
                                 const float *x, size_t xlen, uint64_t B,
                                 float *y, size_t ylen) {
    gpu_batched_gemm_f32_ex(w, wlen, abs_off, rows, cols, type, x, xlen, B, y, ylen, 0);
}

static int q4_prefill_batched_env_on(const char *name) {
    const char *e = getenv(name);
    return (e && e[0] == '0') ? 0 : 1;
}

static int q4_prefill_qkv_fast_enabled(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("Q4_PREFILL_QKV_FAST");
        mode = (e && e[0] == '0') ? 0 : 1;
    }
    return mode;
}

static int q4_prefill_qkv_gpu_enabled(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("Q4_PREFILL_QKV_GPU");
        mode = (e && e[0] == '1') ? 1 : 0;
    }
    return mode;
}

static int q4_gpu_q4k_exact_gemm(const uint8_t *w, size_t wlen, uint64_t abs_off,
                                 uint64_t rows, uint64_t cols,
                                 const float *x, uint64_t B,
                                 float *y, size_t ylen) {
    if (B == 0 || rows == 0 || cols == 0 || ylen < rows * B) return 0;
    if (g_gpu.state == 0) {
        double ti0 = gpu_now_ns();
        (void)gpu_init();
        g_qkv_gpu_prep_ns += gpu_now_ns() - ti0;
    }
    if (g_gpu.state != 1 || !g_gpu.k_q4k_exact) return 0;
    uint64_t blocks = cols / 256u;
    size_t rb = gpu_row_bytes(T_Q4_K, cols);
    uint64_t bytes = (uint64_t)rb * rows;
    int werr = 0, wtemp = 0;
    uint64_t hits0 = g_gpu.wcache_hits, miss0 = g_gpu.wcache_misses;
    double tp0 = gpu_now_ns();
    cl_mem wb = gpu_weight_buffer(w, wlen, abs_off, T_Q4_K, (uint32_t)rows, cols, bytes, &werr, &wtemp);
    double tp1 = gpu_now_ns();
    g_qkv_gpu_prep_ns += tp1 - tp0;
    if (!wb) return 0;
    size_t aq_need = (size_t)B * (size_t)cols;
    size_t qd_need = (size_t)B * (size_t)blocks * sizeof(float);
    size_t bs_need = (size_t)B * (size_t)blocks * 16u * sizeof(int16_t);
    size_t y_need = (size_t)B * (size_t)rows * sizeof(float);
    if (g_gpu.h_aq_sz < aq_need) {
        int8_t *p = (int8_t *)realloc(g_gpu.h_aq, aq_need);
        if (!p) return 0;
        g_gpu.h_aq = p; g_gpu.h_aq_sz = aq_need;
    }
    if (g_gpu.h_qd_sz < qd_need) {
        float *p = (float *)realloc(g_gpu.h_qd, qd_need);
        if (!p) return 0;
        g_gpu.h_qd = p; g_gpu.h_qd_sz = qd_need;
    }
    if (g_gpu.h_bs_sz < bs_need) {
        int16_t *p = (int16_t *)realloc(g_gpu.h_bs, bs_need);
        if (!p) return 0;
        g_gpu.h_bs = p; g_gpu.h_bs_sz = bs_need;
    }
    double tq0 = gpu_now_ns();
    GpuHcQuantCtx qc;
    qc.type = T_Q4_K; qc.x = x; qc.cols = cols; qc.blocks = blocks; qc.t0 = 0;
    qc.aq = g_gpu.h_aq; qc.qd = g_gpu.h_qd; qc.bs = g_gpu.h_bs; qc.x16 = NULL;
    q4_parallel_rows_force(gpu_hc_quant_token_row, &qc, B);
    double tq1 = gpu_now_ns();
    g_qkv_gpu_quant_ns += tq1 - tq0;
    if (gpu_ensure_buf(&g_gpu.in_aq, &g_gpu.in_aq_sz, aq_need, CL_MEM_READ_WRITE, NULL) != 0 ||
        gpu_ensure_buf(&g_gpu.in_qd, &g_gpu.in_qd_sz, qd_need, CL_MEM_READ_WRITE, NULL) != 0 ||
        gpu_ensure_buf(&g_gpu.in_bs, &g_gpu.in_bs_sz, bs_need, CL_MEM_READ_WRITE, NULL) != 0 ||
        gpu_ensure_buf(&g_gpu.out_buf, &g_gpu.out_sz, y_need, CL_MEM_READ_WRITE, NULL) != 0) {
        if (wtemp) g_gpu.cl.ReleaseMemObject(wb);
        return 0;
    }
    double tu0 = gpu_now_ns();
    cl_int err = g_gpu.cl.EnqueueWriteBuffer(g_gpu.q, g_gpu.in_aq, CL_TRUE, 0, aq_need, g_gpu.h_aq, 0, NULL, NULL);
    if (err == CL_SUCCESS)
        err = g_gpu.cl.EnqueueWriteBuffer(g_gpu.q, g_gpu.in_qd, CL_TRUE, 0, qd_need, g_gpu.h_qd, 0, NULL, NULL);
    if (err == CL_SUCCESS)
        err = g_gpu.cl.EnqueueWriteBuffer(g_gpu.q, g_gpu.in_bs, CL_TRUE, 0, bs_need, g_gpu.h_bs, 0, NULL, NULL);
    double tu1 = gpu_now_ns();
    g_qkv_gpu_up_ns += tu1 - tu0;
    g_qkv_gpu_upbytes += (uint64_t)(aq_need + qd_need + bs_need);
    if (err != CL_SUCCESS) {
        if (wtemp) g_gpu.cl.ReleaseMemObject(wb);
        return 0;
    }
    int rows_i = (int)rows, cols_i = (int)cols, B_i = (int)B;
    const char *oe = getenv("Q4_PREFILL_QKV_GPU_OLD");
    int old_k = (oe && oe[0] == '1') ? 1 : 0;
    cl_kernel qk = old_k ? g_gpu.k_q4k[1] : g_gpu.k_q4k_exact;
    if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(qk, 0, sizeof(cl_mem), &wb);
    if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(qk, 1, sizeof(cl_mem), &g_gpu.in_aq);
    if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(qk, 2, sizeof(cl_mem), &g_gpu.in_qd);
    if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(qk, 3, sizeof(cl_mem), &g_gpu.in_bs);
    if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(qk, 4, sizeof(cl_mem), &g_gpu.out_buf);
    if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(qk, 5, sizeof(int), &rows_i);
    if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(qk, 6, sizeof(int), &cols_i);
    if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(qk, 7, sizeof(int), &B_i);
    size_t ntb = (size_t)((B + 3u) / 4u);
    size_t gsz[2] = {(size_t)rows, ntb};
    size_t lsz[2] = {64, 1};
    size_t *lp = ((size_t)rows % 64u == 0u) ? lsz : NULL;
    double tk0 = gpu_now_ns();
    if (err == CL_SUCCESS)
        err = g_gpu.cl.EnqueueNDRangeKernel(g_gpu.q, qk, 2, NULL, gsz, lp, 0, NULL, NULL);
    if (err == CL_SUCCESS) err = g_gpu.cl.Finish(g_gpu.q);
    double tk1 = gpu_now_ns();
    if (err != CL_SUCCESS) {
        fprintf(stderr, "qkv_gpu_exact: kernel failed err=%d; CPU fallback\n", (int)err);
        if (wtemp) g_gpu.cl.ReleaseMemObject(wb);
        return 0;
    }
    double td0 = gpu_now_ns();
    err = g_gpu.cl.EnqueueReadBuffer(g_gpu.q, g_gpu.out_buf, CL_TRUE, 0, y_need, y, 0, NULL, NULL);
    double td1 = gpu_now_ns();
    g_qkv_gpu_down_ns += td1 - td0;
    g_qkv_gpu_downbytes += (uint64_t)y_need;
    if (wtemp) g_gpu.cl.ReleaseMemObject(wb);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "qkv_gpu_exact: read failed err=%d; CPU fallback\n", (int)err);
        return 0;
    }
    g_qkv_gpu_kernel_ns += tk1 - tk0;
    g_qkv_gpu_calls++;
    fprintf(stderr, "qkv_gpu_exact: call=%llu kernel_ms=%.3f prep_ms=%.3f quant_ms=%.3f up_ms=%.3f down_ms=%.3f wh=%llu wm=%llu wtemp=%d old=%d\n",
            (unsigned long long)g_qkv_gpu_calls, (tk1 - tk0) / 1e6, (tp1 - tp0) / 1e6,
            (tq1 - tq0) / 1e6, (tu1 - tu0) / 1e6, (td1 - td0) / 1e6,
            (unsigned long long)(g_gpu.wcache_hits - hits0),
            (unsigned long long)(g_gpu.wcache_misses - miss0), wtemp, old_k);
    return 1;
}

void q4_gpu_gemm_qkv_f32(const uint8_t *w, size_t wlen, uint64_t abs_off,
                         uint64_t rows, uint64_t cols, uint32_t type,
                         const float *x, size_t xlen, uint64_t B,
                         float *y, size_t ylen) {
    if (q4_prefill_qkv_gpu_enabled() && type == T_Q4_K && rows == 12288u && cols == 2048u && B > 0) {
        if (q4_gpu_q4k_exact_gemm(w, wlen, abs_off, rows, cols, x, B, y, ylen))
            return;
    }
    if (q4_dense_w8_mode() && q4_dense_w8_gemm(w, wlen, abs_off, rows, cols, type, x, xlen, B, y, ylen) == 0)
        return;
    int old_kind = g_pref_kind;
    g_pref_kind = 1;
    if (!q4_prefill_batched_qkv_enabled()) {
        q4_gpu_gemm_f32(w, wlen, abs_off, rows, cols, type, x, xlen, B, y, ylen);
        g_pref_kind = old_kind;
        return;
    }
    if (q4_prefill_qkv_fast_enabled())
        gpu_batched_gemm_f32_ex(w, wlen, abs_off, rows, cols, type, x, xlen, B, y, ylen, 3);
    else
        gpu_batched_gemm_f32(w, wlen, abs_off, rows, cols, type, x, xlen, B, y, ylen);
    g_pref_kind = old_kind;
}

static int q4_prefill_batched_hc_enabled(void) {
    static int mode = -1;
    if (mode < 0) mode = q4_prefill_batched_env_on("Q4_PREFILL_BATCHED_HC");
    return mode;
}
static int q4_prefill_hc_fast_enabled(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("Q4_PREFILL_HC_FAST");
        mode = (e && e[0] == '0') ? 0 : 1;
    }
    return mode;
}
static int q4_prefill_batched_ple_enabled(void) {
    static int mode = -1;
    if (mode < 0) mode = q4_prefill_batched_env_on("Q4_PREFILL_BATCHED_PLE");
    return mode;
}
static int q4_prefill_batched_attn_enabled(void) {
    static int mode = -1;
    if (mode < 0) mode = q4_prefill_batched_env_on("Q4_PREFILL_BATCHED_ATTN");
    return mode;
}

void q4_gpu_gemm_hc_f32(const uint8_t *w, size_t wlen, uint64_t abs_off,
                        uint64_t rows, uint64_t cols, uint32_t type,
                        const float *x, size_t xlen, uint64_t B,
                        float *y, size_t ylen) {
    if (!q4_prefill_batched_hc_enabled()) {
        q4_gpu_gemm_f32(w, wlen, abs_off, rows, cols, type, x, xlen, B, y, ylen);
        return;
    }
    int old_kind = g_pref_kind;
    g_pref_kind = 4;
    gpu_batched_gemm_f32_ex(w, wlen, abs_off, rows, cols, type, x, xlen, B, y, ylen,
                            q4_prefill_hc_fast_enabled());
    g_pref_kind = old_kind;
}

void q4_gpu_gemm_ple_f32(const uint8_t *w, size_t wlen, uint64_t abs_off,
                         uint64_t rows, uint64_t cols, uint32_t type,
                         const float *x, size_t xlen, uint64_t B,
                         float *y, size_t ylen) {
    if (!q4_prefill_batched_ple_enabled()) {
        q4_gpu_gemm_f32(w, wlen, abs_off, rows, cols, type, x, xlen, B, y, ylen);
        return;
    }
    int old_kind = g_pref_kind;
    g_pref_kind = 5;
    gpu_batched_gemm_f32(w, wlen, abs_off, rows, cols, type, x, xlen, B, y, ylen);
    g_pref_kind = old_kind;
}

static int q4_prefill_ffn_fast_enabled(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("Q4_PREFILL_FFN_FAST");
        mode = (e && e[0] == '0') ? 0 : 1;
    }
    return mode;
}

void q4_gpu_gemm_ffn_f32(const uint8_t *w, size_t wlen, uint64_t abs_off,
                         uint64_t rows, uint64_t cols, uint32_t type,
                         const float *x, size_t xlen, uint64_t B,
                         float *y, size_t ylen) {
    if (q4_dense_w8_mode() && q4_dense_w8_gemm(w, wlen, abs_off, rows, cols, type, x, xlen, B, y, ylen) == 0)
        return;
    if (!q4_prefill_ffn_fast_enabled()) {
        q4_gpu_gemm_f32(w, wlen, abs_off, rows, cols, type, x, xlen, B, y, ylen);
        return;
    }
    int old_kind = g_pref_kind;
    g_pref_kind = 2;
    gpu_batched_gemm_f32_ex(w, wlen, abs_off, rows, cols, type, x, xlen, B, y, ylen, 2);
    g_pref_kind = old_kind;
}

static int q4_prefill_attn_quant_par_enabled(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("Q4_PREFILL_ATTN_QUANT_PAR");
        mode = (e && e[0] == '0') ? 0 : 1;
    }
    return mode;
}

void q4_gpu_gemm_attn_f32(const uint8_t *w, size_t wlen, uint64_t abs_off,
                          uint64_t rows, uint64_t cols, uint32_t type,
                          const float *x, size_t xlen, uint64_t B,
                          float *y, size_t ylen) {
    int old_kind = g_pref_kind;
    g_pref_kind = 3;
    if (!q4_prefill_batched_attn_enabled()) {
        q4_gpu_gemm_f32(w, wlen, abs_off, rows, cols, type, x, xlen, B, y, ylen);
        g_pref_kind = old_kind;
        return;
    }
    if (q4_prefill_attn_quant_par_enabled())
        gpu_batched_gemm_f32_ex(w, wlen, abs_off, rows, cols, type, x, xlen, B, y, ylen, 4);
    else
        gpu_batched_gemm_f32(w, wlen, abs_off, rows, cols, type, x, xlen, B, y, ylen);
    g_pref_kind = old_kind;
}

/* ---- Async decode dispatch ------------------------------------------------
 * Decode matvecs for the big shapes are queued into per-slot buffers without
 * clFinish per call.  q4_gpu_decode_sync() does one clFinish for all queued
 * calls, then reads each output back.  Small shapes and BF16 stay CPU, and
 * Q4_ACCEL=off keeps the exact CPU fallback path. */
#define Q4_GPU_ASYNC_SLOTS 8
typedef struct {
    int used;
    uint32_t type;
    uint64_t abs_off, rows, cols, bytes;
    const uint8_t *w;
    size_t wlen;
    const float *x;
    size_t xlen;
    float *y;
    size_t ylen;
    cl_mem aq, qd, bs, out;
    size_t aq_sz, qd_sz, bs_sz, out_sz;
    int8_t *h_aq;
    size_t h_aq_sz;
    float *h_qd;
    size_t h_qd_sz;
    int16_t *h_bs;
    size_t h_bs_sz;
    double t0;
} AsyncSlot;
static AsyncSlot g_as[Q4_GPU_ASYNC_SLOTS];
static int g_async_blocked = 0;

static long gpu_memavail_kb(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemAvailable: %ld kB", &kb) == 1) break;
    }
    fclose(f);
    return kb;
}

void q4_gpu_decode_sync(void);

static int gpu_async_enqueue(const uint8_t *w, size_t wlen, uint64_t abs_off,
                             uint64_t rows, uint64_t cols, uint32_t type,
                             const float *x, size_t xlen, float *y, size_t ylen) {
    if (ylen < rows || xlen < cols) return 0;
    if (type != T_Q4_K && type != T_Q5_K && type != T_Q8_0) return 0;
    if (!gpu_env_is("Q4_ACCEL", "gpu") || !gpu_env_is("Q4_GPU_ASYNC", "1")) return 0;
    if (g_async_blocked) return 0;
    {
        long avail = gpu_memavail_kb();
        if (avail >= 0 && avail < 2600000) {
            g_async_blocked = 1;
            fprintf(stderr, "q4_gpu: async dense blocked, MemAvailable=%ld kB < 2600000 kB; CPU fallback\n", avail);
            return 0;
        }
    }
    uint32_t bit = type == T_Q4_K ? 1u : type == T_Q5_K ? 2u : 4u;
    if (g_gpu.skip_mask & bit) return 0;
    const char *at = getenv("Q4_GPU_ASYNC_TYPES");
    uint32_t allow = at && *at ? (uint32_t)strtoul(at, NULL, 0) : 7u;
    if (!(allow & bit)) return 0;
    if (g_gpu.disabled) return 0;
    if (g_gpu.state == 0 && gpu_init() != 0) return 0;
    if (g_gpu.state != 1) return 0;
    int si = -1;
    for (int i = 0; i < Q4_GPU_ASYNC_SLOTS; ++i) {
        if (!g_as[i].used) { si = i; break; }
    }
    if (si < 0) { q4_gpu_decode_sync(); si = 0; }
    AsyncSlot *s = &g_as[si];
    size_t rb = gpu_row_bytes(type, cols);
    uint64_t bytes = (uint64_t)rb * rows;
    int werr = 0, wtemp = 0;
    cl_mem wb = gpu_weight_buffer(w, wlen, abs_off, type, (uint32_t)rows, cols, bytes, &werr, &wtemp);
    if (!wb) return 0;
    uint64_t blocks = gpu_blocks(type, cols);
    size_t aq_need = (size_t)cols;
    size_t qd_need = (size_t)blocks * sizeof(float);
    size_t bs_need = (type == T_Q8_0) ? 0 : (size_t)blocks * 16u * sizeof(int16_t);
    size_t out_need = (size_t)rows * sizeof(float);
    if (s->h_aq_sz < aq_need) {
        int8_t *p = (int8_t *)realloc(s->h_aq, aq_need);
        if (!p) return 0;
        s->h_aq = p; s->h_aq_sz = aq_need;
    }
    if (s->h_qd_sz < qd_need) {
        float *p = (float *)realloc(s->h_qd, qd_need);
        if (!p) return 0;
        s->h_qd = p; s->h_qd_sz = qd_need;
    }
    if (bs_need && s->h_bs_sz < bs_need) {
        int16_t *p = (int16_t *)realloc(s->h_bs, bs_need);
        if (!p) return 0;
        s->h_bs = p; s->h_bs_sz = bs_need;
    }
    double tq0 = gpu_now_ns();
    if (type == T_Q8_0) gpu_quant_q80(x, cols, s->h_aq, s->h_qd);
    else gpu_quant_q8k(x, cols, s->h_aq, s->h_qd, s->h_bs);
    g_gpu.quant_ns += gpu_now_ns() - tq0;
    if (gpu_ensure_buf(&s->aq, &s->aq_sz, aq_need, CL_MEM_READ_WRITE, NULL) != 0) return 0;
    if (gpu_ensure_buf(&s->qd, &s->qd_sz, qd_need, CL_MEM_READ_WRITE, NULL) != 0) return 0;
    if (bs_need && gpu_ensure_buf(&s->bs, &s->bs_sz, bs_need, CL_MEM_READ_WRITE, NULL) != 0) return 0;
    if (gpu_ensure_buf(&s->out, &s->out_sz, out_need, CL_MEM_READ_WRITE, NULL) != 0) return 0;
    cl_int err = CL_SUCCESS;
    int rows_i = (int)rows, cols_i = (int)cols, B_i = 1;
    cl_kernel k = type == T_Q4_K ? g_gpu.k_q4k[0] : type == T_Q5_K ? g_gpu.k_q5k[0] : g_gpu.k_q80[0];
    double t0 = gpu_now_ns();
    err = g_gpu.cl.EnqueueWriteBuffer(g_gpu.q, s->aq, 0, 0, aq_need, s->h_aq, 0, NULL, NULL);
    if (err == CL_SUCCESS)
        err = g_gpu.cl.EnqueueWriteBuffer(g_gpu.q, s->qd, 0, 0, qd_need, s->h_qd, 0, NULL, NULL);
    if (err == CL_SUCCESS && bs_need)
        err = g_gpu.cl.EnqueueWriteBuffer(g_gpu.q, s->bs, 0, 0, bs_need, s->h_bs, 0, NULL, NULL);
    if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 0, sizeof(cl_mem), &wb);
    if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 1, sizeof(cl_mem), &s->aq);
    if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 2, sizeof(cl_mem), &s->qd);
    int arg = 3;
    if (type != T_Q8_0) {
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, arg++, sizeof(cl_mem), &s->bs);
    }
    if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, arg++, sizeof(cl_mem), &s->out);
    if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, arg++, sizeof(int), &rows_i);
    if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, arg++, sizeof(int), &cols_i);
    if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, arg++, sizeof(int), &B_i);
    if (err == CL_SUCCESS) {
        size_t g[2] = {(size_t)rows, 1};
        size_t l[2] = {64, 1};
        size_t *lp = ((size_t)rows % 64u == 0u) ? l : NULL;
        err = g_gpu.cl.EnqueueNDRangeKernel(g_gpu.q, k, 2, NULL, g, lp, 0, NULL, NULL);
    }
    if (err != CL_SUCCESS) {
        fprintf(stderr, "q4_gpu: async enqueue failed err=%d type=%u rows=%llu cols=%llu; CPU fallback\n",
                (int)err, type, (unsigned long long)rows, (unsigned long long)cols);
        return 0;
    }
    if (wtemp) g_gpu.cl.ReleaseMemObject(wb);
    s->used = 1;
    s->type = type;
    s->abs_off = abs_off; s->rows = rows; s->cols = cols; s->bytes = bytes;
    s->w = w; s->wlen = wlen; s->x = x; s->xlen = xlen; s->y = y; s->ylen = ylen;
    s->t0 = t0;
    return 1;
}

void q4_gpu_decode_f32(const uint8_t *w, size_t wlen, uint64_t abs_off,
                       uint64_t rows, uint64_t cols, uint32_t type,
                       const float *x, size_t xlen, float *y, size_t ylen) {
    if (gpu_async_enqueue(w, wlen, abs_off, rows, cols, type, x, xlen, y, ylen)) return;
    if (gpu_cpu_fallback(type, w, wlen, abs_off, rows, cols, x, 1u, y) != 0)
        for (size_t j = 0; j < rows; ++j) y[j] = 0.0f;
}

void q4_gpu_decode_sync(void) {
    int any = 0;
    double t0 = 0.0;
    uint64_t total_bytes = 0;
    for (int i = 0; i < Q4_GPU_ASYNC_SLOTS; ++i) {
        if (g_as[i].used) {
            if (!any || g_as[i].t0 < t0) t0 = g_as[i].t0;
            total_bytes += g_as[i].bytes;
            any = 1;
        }
    }
    if (!any) return;
    cl_int err = g_gpu.cl.Finish(g_gpu.q);
    uint64_t tb[4] = {0, 0, 0, 0};
    for (int i = 0; i < Q4_GPU_ASYNC_SLOTS; ++i) {
        AsyncSlot *s = &g_as[i];
        if (!s->used) continue;
        if (err == CL_SUCCESS)
            err = g_gpu.cl.EnqueueReadBuffer(g_gpu.q, s->out, 1, 0, (size_t)s->rows * sizeof(float), s->y, 0, NULL, NULL);
        if (err != CL_SUCCESS) {
            if (gpu_cpu_fallback(s->type, s->w, s->wlen, s->abs_off, s->rows, s->cols, s->x, 1u, s->y) != 0)
                for (size_t j = 0; j < s->rows; ++j) s->y[j] = 0.0f;
        } else {
            g_gpu.calls++;
            g_gpu.traffic_bytes += s->bytes;
            int ti = s->type == T_Q4_K ? 0 : s->type == T_Q5_K ? 1 : 2;
            g_gpu.type_calls[ti]++;
            g_gpu.type_bytes[ti] += s->bytes;
            tb[ti] += s->bytes;
        }
        s->used = 0;
    }
    double wall = gpu_now_ns() - t0;
    g_gpu.gpu_ns += wall;
    g_gpu.sync_calls++;
    if (total_bytes > 0) {
        for (int ti = 0; ti < 4; ++ti) {
            if (tb[ti] > 0)
                g_gpu.type_ns[ti] += wall * (double)tb[ti] / (double)total_bytes;
        }
    }
}

/* ---- GPU routed experts (IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS) ----------------------
 * One call handles all 8 selected experts of a layer: gate_up kernel,
 * SwiGLU+q8_K kernel and down kernel are queued back-to-back and finish once.
 * Only the selected expert weight slices are mapped; Q4_GPU_EXPERT_CACHE_MB
 * bounds the resident LRU cache (0 keeps no expert weights resident). */
static cl_mem gpu_expert_lookup(uint64_t base, uint64_t bytes) {
    for (int i = 0; i < Q4_EX_CACHE_MAX; ++i) {
        ExCacheEntry *e = &g_gpu.ex_cache[i];
        if (e->valid && e->abs_off == base && e->bytes == bytes) {
            g_gpu.ex_hits++;
            e->last_use = ++g_gpu.ex_use_clock;
            return e->mem;
        }
    }
    return NULL;
}

static cl_mem gpu_expert_create(const uint8_t *w, size_t wlen, uint64_t base, uint64_t bytes) {
    if (g_gpu.ex_persist_stop) return NULL;
    if (base > (uint64_t)wlen || bytes > (uint64_t)wlen - base) return NULL;
    long avail = gpu_memavail_kb();
    if (avail >= 0 && avail < 2300000) {
        g_gpu.ex_persist_stop = 1;
        fprintf(stderr, "q4_gpu: persistent expert init stopped before base=%llu bytes=%llu, MemAvailable=%ld kB < 2300000 kB\n",
                (unsigned long long)base, (unsigned long long)bytes, avail);
        return NULL;
    }
    int slot = -1;
    for (int i = 0; i < Q4_EX_CACHE_MAX; ++i) {
        if (!g_gpu.ex_cache[i].valid) { slot = i; break; }
    }
    if (slot < 0) { g_gpu.ex_persist_stop = 1; return NULL; }
    double t0 = gpu_now_ns();
    cl_int err = 0;
    cl_mem mem = g_gpu.cl.CreateBuffer(g_gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR,
                                       (size_t)bytes, (void *)(w + base), &err);
    g_gpu.ex_init_ns += gpu_now_ns() - t0;
    if (err != CL_SUCCESS || !mem) {
        g_gpu.ex_persist_stop = 1;
        fprintf(stderr, "q4_gpu: persistent expert CreateBuffer failed base=%llu bytes=%llu err=%d\n",
                (unsigned long long)base, (unsigned long long)bytes, (int)err);
        return NULL;
    }
    avail = gpu_memavail_kb();
    if (avail >= 0 && avail < 2000000) {
        g_gpu.cl.ReleaseMemObject(mem);
        g_gpu.ex_persist_stop = 1;
        fprintf(stderr, "q4_gpu: persistent expert init stopped after base=%llu bytes=%llu, MemAvailable=%ld kB < 2000000 kB\n",
                (unsigned long long)base, (unsigned long long)bytes, avail);
        return NULL;
    }
    ExCacheEntry *e = &g_gpu.ex_cache[slot];
    e->abs_off = base;
    e->bytes = (uint32_t)bytes;
    e->cap = (size_t)bytes;
    e->last_use = ++g_gpu.ex_use_clock;
    e->mem = mem;
    e->valid = 1;
    g_gpu.ex_count++;
    g_gpu.ex_bytes += bytes;
    g_gpu.ex_misses++;
    return mem;
}

void q4_gpu_experts_init(const uint8_t *w, size_t wlen,
                         const uint64_t *gate_bases, size_t gate_bases_len,
                         const uint64_t *gate_bytes, size_t gate_bytes_len,
                         const uint64_t *up_bases, size_t up_bases_len,
                         const uint64_t *up_bytes, size_t up_bytes_len,
                         const uint64_t *down_bases, size_t down_bases_len,
                         const uint64_t *down_bytes, size_t down_bytes_len,
                         size_t nlayers) {
    (void)gate_bases_len; (void)gate_bytes_len; (void)up_bases_len;
    (void)up_bytes_len; (void)down_bases_len; (void)down_bytes_len;
    if (!gpu_env_is("Q4_ACCEL", "gpu")) return;
    if (g_gpu.state == 0) (void)gpu_init();
    if (g_gpu.state != 1) return;
    if (g_gpu.ex_count > 0) return;
    double t0 = gpu_now_ns();
    size_t want = nlayers * 3u;
    for (size_t i = 0; i < nlayers; ++i) {
        if (!gpu_expert_create(w, wlen, gate_bases[i], gate_bytes[i])) break;
        if (!gpu_expert_create(w, wlen, up_bases[i], up_bytes[i])) break;
        if (!gpu_expert_create(w, wlen, down_bases[i], down_bytes[i])) break;
    }
    double dt = gpu_now_ns() - t0;
    g_gpu.ex_persist_ready = ((size_t)g_gpu.ex_count == want && !g_gpu.ex_persist_stop) ? 1 : (g_gpu.ex_count > 0 && gpu_env_is("Q4_GPU_EXPERT_PARTIAL", "1")) ? 1 : 0;
    if (!g_gpu.ex_persist_ready) {
        for (int i = 0; i < Q4_EX_CACHE_MAX; ++i) {
            ExCacheEntry *e = &g_gpu.ex_cache[i];
            if (e->valid && e->mem) {
                g_gpu.cl.ReleaseMemObject(e->mem);
                e->valid = 0; e->mem = NULL; e->cap = 0;
            }
        }
        g_gpu.ex_count = 0;
        g_gpu.ex_bytes = 0;
        fprintf(stderr, "q4_gpu: persistent expert init incomplete; released buffers, CPU experts\n");
    }
    fprintf(stderr, "q4_gpu: expert persistent init layers=%zu want_bufs=%zu bufs=%d bytes_mb=%.1f init_ms=%.1f ready=%d memavail_kb=%ld\n",
            nlayers, want, g_gpu.ex_count, (double)g_gpu.ex_bytes / (1024.0 * 1024.0),
            dt / 1e6, g_gpu.ex_persist_ready, gpu_memavail_kb());
}

static void gpu_experts_cpu(int gate_sel, int down_sel, const uint8_t *w, size_t wlen,
                            const uint64_t *gate_offs, const uint64_t *up_offs,
                            const uint64_t *down_offs, const int8_t *q8, const float *qd,
                            const int16_t *bs, float *down_out) {
    float *g = (float *)calloc(8u * 512u, sizeof(float));
    float *u = (float *)calloc(8u * 512u, sizeof(float));
    int8_t *qh = (int8_t *)calloc(8u * 512u, 1);
    float *qdh = (float *)calloc(8u * 2u, sizeof(float));
    int16_t *bsh = (int16_t *)calloc(8u * 32u, sizeof(int16_t));
    if (!g || !u || !qh || !qdh || !bsh) goto done;
    if (gate_sel == 0)
        q4_expert_gate_up_iq1s_q8(w, wlen, gate_offs, 8, up_offs, 8, 512, 2048,
                                  q8, 2048, qd, 8, bs, 128, g, 4096, u, 4096);
    else if (gate_sel == 1)
        q4_expert_gate_up_iq1m_q8(w, wlen, gate_offs, 8, up_offs, 8, 512, 2048,
                                  q8, 2048, qd, 8, bs, 128, g, 4096, u, 4096);
    else
        q4_expert_gate_up_iq2xxs_q8(w, wlen, gate_offs, 8, up_offs, 8, 512, 2048,
                                    q8, 2048, qd, 8, bs, 128, g, 4096, u, 4096);
    for (int k = 0; k < 8; ++k) {
        float hid[512];
        for (int i = 0; i < 512; ++i) {
            float gv = g[k * 512 + i];
            hid[i] = gv / (1.0f + q4_expf(-gv)) * u[k * 512 + i];
        }
        gpu_quant_q8k(hid, 512, qh + k * 512, qdh + k * 2, bsh + k * 32);
    }
    if (down_sel == 0)
        q4_expert_down_iq2xxs_q8(w, wlen, down_offs, 8, qh, 4096, qdh, 16, bsh, 256,
                                 2048, 512, down_out, 16384);
    else
        q4_expert_down_iq2xs_q8(w, wlen, down_offs, 8, qh, 4096, qdh, 16, bsh, 256,
                                2048, 512, down_out, 16384);
done:
    free(g); free(u); free(qh); free(qdh); free(bsh);
}

static void gpu_expert_verify_buf(const char *what, const float *a, const float *b, uint64_t n) {
    double maxabs = 0.0, sqe = 0.0, sqr = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        double d = (double)a[i] - (double)b[i];
        if (fabs(d) > maxabs) maxabs = fabs(d);
        sqe += d * d;
        sqr += (double)b[i] * (double)b[i];
    }
    double rms_rel = sqrt(sqe / (sqr + 1e-30));
    fprintf(stderr, "[expert verify] %s n=%llu maxabs=%.6g rms_rel=%.6g %s\n",
            what, (unsigned long long)n, maxabs, rms_rel,
            maxabs <= 1e-6 ? "PASS(1e-6)" : "OVER");
}

static void gpu_experts_run(int gate_sel, int down_sel, const uint8_t *w, size_t wlen,
                            const uint64_t *gate_offs, const uint64_t *up_offs,
                            const uint64_t *down_offs,
                            uint64_t gate_base, uint64_t gate_bytes,
                            uint64_t up_base, uint64_t up_bytes,
                            uint64_t down_base, uint64_t down_bytes,
                            const int8_t *q8, const float *qd,
                            const int16_t *bs, float *down_out) {
    if (!gpu_env_is("Q4_ACCEL", "gpu") || g_gpu.disabled || !g_gpu.ex_persist_ready) {
        gpu_experts_cpu(gate_sel, down_sel, w, wlen, gate_offs, up_offs, down_offs, q8, qd, bs, down_out);
        return;
    }
    uint32_t goff[8], uoff[8], doff[8];
    int ok = 1;
    for (int k = 0; k < 8; ++k) {
        if (gate_offs[k] < gate_base || gate_offs[k] - gate_base >= gate_bytes ||
            up_offs[k] < up_base || up_offs[k] - up_base >= up_bytes ||
            down_offs[k] < down_base || down_offs[k] - down_base >= down_bytes) { ok = 0; break; }
        goff[k] = (uint32_t)(gate_offs[k] - gate_base);
        uoff[k] = (uint32_t)(up_offs[k] - up_base);
        doff[k] = (uint32_t)(down_offs[k] - down_base);
    }
    cl_mem gbuf = ok ? gpu_expert_lookup(gate_base, gate_bytes) : NULL;
    cl_mem ubuf = ok ? gpu_expert_lookup(up_base, up_bytes) : NULL;
    cl_mem dbuf = ok ? gpu_expert_lookup(down_base, down_bytes) : NULL;
    if (!gbuf || !ubuf || !dbuf) {
        gpu_experts_cpu(gate_sel, down_sel, w, wlen, gate_offs, up_offs, down_offs, q8, qd, bs, down_out);
        return;
    }
    cl_int err = CL_SUCCESS;
    const size_t aq_need = 2048, qd_need = 8 * sizeof(float), bs_need = 8 * 16 * sizeof(int16_t);
    const size_t g_need = 8 * 512 * sizeof(float), qh_need = 8 * 512;
    const size_t qdh_need = 8 * 2 * sizeof(float), bsh_need = 8 * 32 * sizeof(int16_t);
    const size_t down_need = 8 * 2048 * sizeof(float);
    if (gpu_ensure_buf(&g_gpu.ex_aq, &g_gpu.ex_aq_sz, aq_need, CL_MEM_READ_WRITE, NULL) != 0) ok = 0;
    if (gpu_ensure_buf(&g_gpu.ex_qd, &g_gpu.ex_qd_sz, qd_need, CL_MEM_READ_WRITE, NULL) != 0) ok = 0;
    if (gpu_ensure_buf(&g_gpu.ex_bs, &g_gpu.ex_bs_sz, bs_need, CL_MEM_READ_WRITE, NULL) != 0) ok = 0;
    if (gpu_ensure_buf(&g_gpu.ex_g, &g_gpu.ex_g_sz, g_need, CL_MEM_READ_WRITE, NULL) != 0) ok = 0;
    if (gpu_ensure_buf(&g_gpu.ex_u, &g_gpu.ex_u_sz, g_need, CL_MEM_READ_WRITE, NULL) != 0) ok = 0;
    if (gpu_ensure_buf(&g_gpu.ex_qh, &g_gpu.ex_qh_sz, qh_need, CL_MEM_READ_WRITE, NULL) != 0) ok = 0;
    if (gpu_ensure_buf(&g_gpu.ex_qdh, &g_gpu.ex_qdh_sz, qdh_need, CL_MEM_READ_WRITE, NULL) != 0) ok = 0;
    if (gpu_ensure_buf(&g_gpu.ex_bsh, &g_gpu.ex_bsh_sz, bsh_need, CL_MEM_READ_WRITE, NULL) != 0) ok = 0;
    if (gpu_ensure_buf(&g_gpu.ex_down, &g_gpu.ex_down_sz, down_need, CL_MEM_READ_WRITE, NULL) != 0) ok = 0;
    double t0 = gpu_now_ns();
    if (ok) {
        err = g_gpu.cl.EnqueueWriteBuffer(g_gpu.q, g_gpu.ex_aq, 0, 0, aq_need, q8, 0, NULL, NULL);
        if (err == CL_SUCCESS) err = g_gpu.cl.EnqueueWriteBuffer(g_gpu.q, g_gpu.ex_qd, 0, 0, qd_need, qd, 0, NULL, NULL);
        if (err == CL_SUCCESS) err = g_gpu.cl.EnqueueWriteBuffer(g_gpu.q, g_gpu.ex_bs, 0, 0, bs_need, bs, 0, NULL, NULL);
    }
    cl_kernel kgu = gate_sel == 0 ? g_gpu.k_ex_gu_iq1s : gate_sel == 1 ? g_gpu.k_ex_gu_iq1m : g_gpu.k_ex_gu_iq2xxs;
    int rows_i = 512, cols_i = 2048, d_rows_i = 2048, d_cols_i = 512;
    if (ok && err == CL_SUCCESS) {
        err = g_gpu.cl.SetKernelArg(kgu, 0, sizeof(cl_mem), &gbuf);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kgu, 1, sizeof(cl_mem), &ubuf);
        for (int k = 0; k < 8; ++k) {
            if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kgu, (cl_uint)(2 + k), sizeof(cl_uint), &goff[k]);
            if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kgu, (cl_uint)(10 + k), sizeof(cl_uint), &uoff[k]);
            if (err != CL_SUCCESS) break;
        }
        int a = 18;
        cl_mem grid = gate_sel == 2 ? g_gpu.grid_iq2xxs : g_gpu.grid_iq1s;
        cl_mem sign8 = g_gpu.sign8;
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kgu, a++, sizeof(cl_mem), &g_gpu.ex_aq);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kgu, a++, sizeof(cl_mem), &g_gpu.ex_qd);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kgu, a++, sizeof(cl_mem), &g_gpu.ex_bs);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kgu, a++, sizeof(cl_mem), &g_gpu.ex_g);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kgu, a++, sizeof(cl_mem), &g_gpu.ex_u);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kgu, a++, sizeof(cl_mem), &grid);
        if (gate_sel == 2 && err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kgu, a++, sizeof(cl_mem), &sign8);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kgu, a++, sizeof(int), &rows_i);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kgu, a++, sizeof(int), &cols_i);
    }
    int lws = 64;
    {
        const char *lws_e = getenv("Q4_GPU_EXPERT_LWS");
        if (lws_e && *lws_e) lws = atoi(lws_e);
        if (lws != 32 && lws != 64 && lws != 128 && lws != 256) lws = 64;
    }
    if (ok && err == CL_SUCCESS) {
        size_t gsz[2] = {512, 8}, lsz[2] = {(size_t)lws, 1};
        err = g_gpu.cl.EnqueueNDRangeKernel(g_gpu.q, kgu, 2, NULL, gsz, lsz, 0, NULL, NULL);
    }
    if (ok && err == CL_SUCCESS) {
        cl_kernel ks = g_gpu.k_ex_swiglu;
        err = g_gpu.cl.SetKernelArg(ks, 0, sizeof(cl_mem), &g_gpu.ex_g);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(ks, 1, sizeof(cl_mem), &g_gpu.ex_u);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(ks, 2, sizeof(cl_mem), &g_gpu.ex_qh);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(ks, 3, sizeof(cl_mem), &g_gpu.ex_qdh);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(ks, 4, sizeof(cl_mem), &g_gpu.ex_bsh);
        if (err == CL_SUCCESS) {
            size_t ssz[2] = {256, 8}, slsz[2] = {256, 1};
            err = g_gpu.cl.EnqueueNDRangeKernel(g_gpu.q, ks, 2, NULL, ssz, slsz, 0, NULL, NULL);
        }
    }
    if (ok && err == CL_SUCCESS) {
        cl_kernel kd = down_sel == 0 ? g_gpu.k_ex_down_iq2xxs : g_gpu.k_ex_down_iq2xs;
        err = g_gpu.cl.SetKernelArg(kd, 0, sizeof(cl_mem), &dbuf);
        for (int k = 0; k < 8; ++k) {
            if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kd, (cl_uint)(1 + k), sizeof(cl_uint), &doff[k]);
            if (err != CL_SUCCESS) break;
        }
        cl_mem dgrid = down_sel == 0 ? g_gpu.grid_iq2xxs : g_gpu.grid_iq2xs;
        cl_mem sign8 = g_gpu.sign8;
        int a = 9;
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kd, a++, sizeof(cl_mem), &g_gpu.ex_qh);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kd, a++, sizeof(cl_mem), &g_gpu.ex_qdh);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kd, a++, sizeof(cl_mem), &g_gpu.ex_bsh);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kd, a++, sizeof(cl_mem), &g_gpu.ex_down);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kd, a++, sizeof(cl_mem), &dgrid);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kd, a++, sizeof(cl_mem), &sign8);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kd, a++, sizeof(int), &d_rows_i);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kd, a++, sizeof(int), &d_cols_i);
        if (err == CL_SUCCESS) {
            size_t dsz[2] = {2048, 8}, dlsz[2] = {(size_t)lws, 1};
            err = g_gpu.cl.EnqueueNDRangeKernel(g_gpu.q, kd, 2, NULL, dsz, dlsz, 0, NULL, NULL);
        }
    }
    if (ok && err == CL_SUCCESS) err = g_gpu.cl.Finish(g_gpu.q);
    if (ok && err == CL_SUCCESS)
        err = g_gpu.cl.EnqueueReadBuffer(g_gpu.q, g_gpu.ex_down, CL_TRUE, 0, down_need, down_out, 0, NULL, NULL);
    double t1 = gpu_now_ns();
    if (!ok || err != CL_SUCCESS) {
        fprintf(stderr, "q4_gpu: expert batch failed err=%d gate_sel=%d down_sel=%d; CPU fallback\n",
                (int)err, gate_sel, down_sel);
        gpu_experts_cpu(gate_sel, down_sel, w, wlen, gate_offs, up_offs, down_offs, q8, qd, bs, down_out);
        return;
    }
    g_gpu.ex_calls++;
    g_gpu.sync_calls++;
    g_gpu.calls++;
    g_gpu.ex_ns += t1 - t0;
    g_gpu.ex_ns_sel[gate_sel][down_sel] += t1 - t0;
    g_gpu.ex_calls_sel[gate_sel][down_sel]++;
    uint64_t readb = 8ull * 204800ull * 2ull + 8ull * 270336ull;
    g_gpu.ex_read_bytes += readb;
    g_gpu.traffic_bytes += readb;
    if (gpu_env_is("Q4_GPU_EXPERT_VERIFY", "1")) {
        static int verified[3][2];
        if (!verified[gate_sel][down_sel]) {
            verified[gate_sel][down_sel] = 1;
            float *gg = (float *)malloc(g_need), *gu = (float *)malloc(g_need);
            float *rg = (float *)malloc(g_need), *ru = (float *)malloc(g_need);
            if (gg && gu && rg && ru &&
                g_gpu.cl.EnqueueReadBuffer(g_gpu.q, g_gpu.ex_g, CL_TRUE, 0, g_need, gg, 0, NULL, NULL) == CL_SUCCESS &&
                g_gpu.cl.EnqueueReadBuffer(g_gpu.q, g_gpu.ex_u, CL_TRUE, 0, g_need, gu, 0, NULL, NULL) == CL_SUCCESS) {
                if (gate_sel == 0)
                    q4_expert_gate_up_iq1s_q8(w, wlen, gate_offs, 8, up_offs, 8, 512, 2048,
                                              q8, 2048, qd, 8, bs, 128, rg, 4096, ru, 4096);
                else if (gate_sel == 1)
                    q4_expert_gate_up_iq1m_q8(w, wlen, gate_offs, 8, up_offs, 8, 512, 2048,
                                              q8, 2048, qd, 8, bs, 128, rg, 4096, ru, 4096);
                else
                    q4_expert_gate_up_iq2xxs_q8(w, wlen, gate_offs, 8, up_offs, 8, 512, 2048,
                                                q8, 2048, qd, 8, bs, 128, rg, 4096, ru, 4096);
                gpu_expert_verify_buf("gate", gg, rg, 4096);
                gpu_expert_verify_buf("up", gu, ru, 4096);
            }
            free(gg); free(gu); free(rg); free(ru);
            int8_t *hq = (int8_t *)malloc(qh_need);
            float *hqd = (float *)malloc(qdh_need);
            int16_t *hbs = (int16_t *)malloc(bsh_need);
            float *rd = (float *)malloc(down_need);
            if (hq && hqd && hbs && rd &&
                g_gpu.cl.EnqueueReadBuffer(g_gpu.q, g_gpu.ex_qh, CL_TRUE, 0, qh_need, hq, 0, NULL, NULL) == CL_SUCCESS &&
                g_gpu.cl.EnqueueReadBuffer(g_gpu.q, g_gpu.ex_qdh, CL_TRUE, 0, qdh_need, hqd, 0, NULL, NULL) == CL_SUCCESS &&
                g_gpu.cl.EnqueueReadBuffer(g_gpu.q, g_gpu.ex_bsh, CL_TRUE, 0, bsh_need, hbs, 0, NULL, NULL) == CL_SUCCESS) {
                if (down_sel == 0)
                    q4_expert_down_iq2xxs_q8(w, wlen, down_offs, 8, hq, 4096, hqd, 16, hbs, 256,
                                             2048, 512, rd, 16384);
                else
                    q4_expert_down_iq2xs_q8(w, wlen, down_offs, 8, hq, 4096, hqd, 16, hbs, 256,
                                            2048, 512, rd, 16384);
                gpu_expert_verify_buf("down", down_out, rd, 16384);
            }
            free(hq); free(hqd); free(hbs); free(rd);
        }
    }
}

#define Q4_EXPERT_WRAPPER(name, GS, DS) \
void name(const uint8_t *w, size_t wlen, \
          const uint64_t *gate_offs, size_t gate_len, \
          const uint64_t *up_offs, size_t up_len, \
          const uint64_t *down_offs, size_t down_len, \
          uint64_t gate_base, uint64_t gate_bytes, \
          uint64_t up_base, uint64_t up_bytes, \
          uint64_t down_base, uint64_t down_bytes, \
          const int8_t *q8, size_t q8len, const float *qd, size_t qdlen, \
          const int16_t *bs, size_t bslen, \
          uint64_t rows, uint64_t cols, uint64_t d_rows, uint64_t d_cols, \
          float *down, size_t downlen) { \
    (void)rows; (void)cols; (void)d_rows; (void)d_cols; \
    (void)gate_len; (void)up_len; (void)down_len; (void)q8len; (void)qdlen; (void)bslen; (void)downlen; \
    gpu_experts_run(GS, DS, w, wlen, gate_offs, up_offs, down_offs, \
                    gate_base, gate_bytes, up_base, up_bytes, down_base, down_bytes, \
                    q8, qd, bs, down); \
}
Q4_EXPERT_WRAPPER(q4_gpu_experts_iq1s_iq2xxs, 0, 0)
Q4_EXPERT_WRAPPER(q4_gpu_experts_iq1m_iq2xxs, 1, 0)
Q4_EXPERT_WRAPPER(q4_gpu_experts_iq2xxs_iq2xxs, 2, 0)
Q4_EXPERT_WRAPPER(q4_gpu_experts_iq2xxs_iq2xs, 2, 1)



/* ---- Pipelined prefill GEMMs -------------------------------------------
 * Independent GEMMs are queued on two command queues with per-slot buffers.
 * Each async call quantizes, enqueues writes, kernel and a non-blocking read,
 * and returns.  q4_gpu_pipe_sync() waits once for all queued work. */
#define Q4_GPU_PIPE_SLOTS 8
typedef struct {
    int used;
    uint32_t type;
    uint64_t abs_off, rows, cols, bytes;
    cl_mem aq, qd, bs, x16, out;
    size_t aq_sz, qd_sz, bs_sz, x16_sz, out_sz;
    int8_t *h_aq; size_t h_aq_sz;
    float *h_qd; size_t h_qd_sz;
    int16_t *h_bs; size_t h_bs_sz;
    uint16_t *h_x16; size_t h_x16_sz;
    float *y; size_t y_need;
    double t0;
    int fail;
} PipeSlot;
static PipeSlot g_pipe[Q4_GPU_PIPE_SLOTS];
static uint64_t g_pipe_calls = 0;

uint64_t q4_gpu_blocking_readbacks(void) { return g_blocking_readbacks; }
uint64_t q4_gpu_pipe_async_count(void) { return g_pipe_async_calls; }
uint64_t q4_gpu_pipe_sync_count(void) { return g_pipe_sync_calls; }

static void gpu_pipe_sync_internal(void) {
    int any = 0;
    for (int i = 0; i < Q4_GPU_PIPE_SLOTS; ++i) if (g_pipe[i].used) { any = 1; break; }
    if (!any) return;
    if (g_gpu.cl.Finish) {
        g_gpu.cl.Finish(g_gpu.q);
        if (g_gpu.q2 && g_gpu.q2 != g_gpu.q) g_gpu.cl.Finish(g_gpu.q2);
    }
    double now = gpu_now_ns();
    for (int i = 0; i < Q4_GPU_PIPE_SLOTS; ++i) {
        PipeSlot *s = &g_pipe[i];
        if (!s->used) continue;
        if (s->fail) {
            /* caller must not rely on y; blood treats failure as fatal only in tests */
        } else {
            g_gemm_gpu++;
            g_gpu.calls++;
            g_gpu.traffic_bytes += s->bytes;
            double dt = now - s->t0;
            g_gpu.gpu_ns += dt;
            int ti = s->type == T_Q4_K ? 0 : s->type == T_Q5_K ? 1 : s->type == T_Q8_0 ? 2 : 3;
            g_gpu.type_calls[ti]++;
            g_gpu.type_bytes[ti] += s->bytes;
            g_gpu.type_ns[ti] += dt;
        }
        s->used = 0;
    }
    g_pipe_sync_calls++;
}

uint64_t q4_gpu_pipe_sync(void) {
    gpu_pipe_sync_internal();
    return 0u;
}

uint64_t q4_gpu_gemm_async(const uint8_t *w, size_t wlen, uint64_t abs_off,
                           uint64_t rows, uint64_t cols, uint32_t type,
                           const float *x, size_t xlen, uint64_t B,
                           float *y, size_t ylen) {
    if (!gpu_env_is("Q4_GPU_PIPE", "1")) {
        q4_gpu_gemm_f32(w, wlen, abs_off, rows, cols, type, x, xlen, B, y, ylen);
        return 0u;
    }
    if (B == 0 || rows == 0 || cols == 0 || ylen < rows * B || xlen < cols * B) {
        return q4_gpu_gemm_f32(w, wlen, abs_off, rows, cols, type, x, xlen, B, y, ylen), 0u;
    }
    if (!gpu_env_is("Q4_ACCEL", "gpu") || g_gpu.disabled || !gpu_supported(type)) return 0u;
    if (g_gpu.state == 0 && gpu_init() != 0) return 0u;
    if (g_gpu.state != 1) return 0u;
    int si = -1;
    for (int i = 0; i < Q4_GPU_PIPE_SLOTS; ++i)
        if (!g_pipe[i].used) { si = i; break; }
    if (si < 0) { gpu_pipe_sync_internal(); si = 0; }
    PipeSlot *s = &g_pipe[si];
    size_t rb = gpu_row_bytes(type, cols);
    uint64_t bytes = (uint64_t)rb * rows;
    int werr = 0, wtemp = 0;
    cl_mem wb = gpu_weight_buffer(w, wlen, abs_off, type, (uint32_t)rows, cols, bytes, &werr, &wtemp);
    if (!wb) return 0u;
    uint64_t blocks = gpu_blocks(type, cols);
    size_t aq_need = (size_t)B * (size_t)cols;
    size_t qd_need = (size_t)B * (size_t)blocks * sizeof(float);
    size_t bs_need = (type == T_Q4_K || type == T_Q5_K || type == T_Q8_0) ? (size_t)B * (size_t)blocks * 16u * sizeof(int16_t) : 0;
    if (type == T_Q8_0) bs_need = 0;
    size_t x16_need = type == T_BF16 ? (size_t)B * (size_t)cols * sizeof(uint16_t) : 0;
    size_t y_need = (size_t)B * (size_t)rows * sizeof(float);
    int ok = 1;
    if (gpu_ensure_buf(&s->aq, &s->aq_sz, aq_need ? aq_need : 1, CL_MEM_READ_WRITE, NULL) != 0) ok = 0;
    if (gpu_ensure_buf(&s->qd, &s->qd_sz, qd_need ? qd_need : 1, CL_MEM_READ_WRITE, NULL) != 0) ok = 0;
    if (bs_need && gpu_ensure_buf(&s->bs, &s->bs_sz, bs_need, CL_MEM_READ_WRITE, NULL) != 0) ok = 0;
    if (x16_need && gpu_ensure_buf(&s->x16, &s->x16_sz, x16_need, CL_MEM_READ_WRITE, NULL) != 0) ok = 0;
    if (gpu_ensure_buf(&s->out, &s->out_sz, y_need, CL_MEM_READ_WRITE, NULL) != 0) ok = 0;
    if (aq_need && s->h_aq_sz < aq_need) { int8_t *p=(int8_t*)realloc(s->h_aq,aq_need); if(!p) ok=0; else {s->h_aq=p;s->h_aq_sz=aq_need;} }
    if (qd_need && s->h_qd_sz < qd_need) { float *p=(float*)realloc(s->h_qd,qd_need); if(!p) ok=0; else {s->h_qd=p;s->h_qd_sz=qd_need;} }
    if (bs_need && s->h_bs_sz < bs_need) { int16_t *p=(int16_t*)realloc(s->h_bs,bs_need); if(!p) ok=0; else {s->h_bs=p;s->h_bs_sz=bs_need;} }
    if (x16_need && s->h_x16_sz < x16_need) { uint16_t *p=(uint16_t*)realloc(s->h_x16,x16_need); if(!p) ok=0; else {s->h_x16=p;s->h_x16_sz=x16_need;} }
    if (!ok) return 0u;
    double tq0 = gpu_now_ns();
    for (uint64_t t = 0; t < B; ++t) {
        const float *xt = x + t * cols;
        if (type == T_BF16) gpu_quant_bf16(xt, cols, s->h_x16 + t * cols);
        else if (type == T_Q8_0) gpu_quant_q80(xt, cols, s->h_aq + t * cols, s->h_qd + t * blocks);
        else gpu_quant_q8k(xt, cols, s->h_aq + t * cols, s->h_qd + t * blocks, s->h_bs + t * blocks * 16u);
    }
    g_gpu.quant_ns += gpu_now_ns() - tq0;
    cl_command_queue q = ((g_pipe_calls & 1u) && g_gpu.q2) ? g_gpu.q2 : g_gpu.q;
    int vi;
    if (g_gpu.tb_force == 1) vi = 0; else if (g_gpu.tb_force == 4) vi = 1;
    else if (g_gpu.tb_force == 8) vi = 2; else if (B <= 1u) vi = 0; else vi = 1;
    int tbv = Q4_GPU_TB_VALS[vi];
    cl_kernel k = type == T_Q4_K ? g_gpu.k_q4k[vi] : type == T_Q5_K ? g_gpu.k_q5k[vi]
                 : type == T_Q8_0 ? g_gpu.k_q80[vi] : g_gpu.k_bf16[vi];
    cl_int err = CL_SUCCESS;
    int rows_i = (int)rows, cols_i = (int)cols, B_i = (int)B;
    double t0 = gpu_now_ns();
    if (type == T_BF16) {
        err = g_gpu.cl.EnqueueWriteBuffer(q, s->x16, 0, 0, x16_need, s->h_x16, 0, NULL, NULL);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 0, sizeof(cl_mem), &wb);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 1, sizeof(cl_mem), &s->x16);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 2, sizeof(cl_mem), &s->out);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 3, sizeof(int), &rows_i);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 4, sizeof(int), &cols_i);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, 5, sizeof(int), &B_i);
    } else {
        err = g_gpu.cl.EnqueueWriteBuffer(q, s->aq, 0, 0, aq_need, s->h_aq, 0, NULL, NULL);
        if (err == CL_SUCCESS) err = g_gpu.cl.EnqueueWriteBuffer(q, s->qd, 0, 0, qd_need, s->h_qd, 0, NULL, NULL);
        if (err == CL_SUCCESS && bs_need) err = g_gpu.cl.EnqueueWriteBuffer(q, s->bs, 0, 0, bs_need, s->h_bs, 0, NULL, NULL);
        int arg = 0;
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, arg++, sizeof(cl_mem), &wb);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, arg++, sizeof(cl_mem), &s->aq);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, arg++, sizeof(cl_mem), &s->qd);
        if (type != T_Q8_0) { if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, arg++, sizeof(cl_mem), &s->bs); }
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, arg++, sizeof(cl_mem), &s->out);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, arg++, sizeof(int), &rows_i);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, arg++, sizeof(int), &cols_i);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(k, arg++, sizeof(int), &B_i);
    }
    if (err == CL_SUCCESS) {
        size_t ntb = (size_t)((B + (uint64_t)tbv - 1u) / (uint64_t)tbv);
        size_t g[2] = {(size_t)rows, ntb};
        size_t l[2] = {1, 1}; size_t *lp = NULL;
        int lws = g_gpu.lws_force > 0 ? g_gpu.lws_force : 64;
        int dim = g_gpu.lws_dim_force;
        if (dim == 0) { if ((size_t)rows % (size_t)lws == 0) { l[0]=(size_t)lws; lp=l; } }
        else if (dim == 1) { if (ntb % (size_t)lws == 0) { l[1]=(size_t)lws; lp=l; } }
        else { if ((size_t)rows % (size_t)lws == 0) { l[0]=(size_t)lws; lp=l; }
               else if (ntb % (size_t)lws == 0) { l[1]=(size_t)lws; lp=l; } }
        err = g_gpu.cl.EnqueueNDRangeKernel(q, k, 2, NULL, g, lp, 0, NULL, NULL);
    }
    if (err == CL_SUCCESS)
        err = g_gpu.cl.EnqueueReadBuffer(q, s->out, 0, 0, y_need, y, 0, NULL, NULL);
    if (wtemp) g_gpu.cl.ReleaseMemObject(wb);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "q4_gpu: async gemm enqueue failed err=%d type=%u rows=%llu cols=%llu B=%llu; sync fallback\n",
                (int)err, type, (unsigned long long)rows, (unsigned long long)cols, (unsigned long long)B);
        return q4_gpu_gemm_f32(w, wlen, abs_off, rows, cols, type, x, xlen, B, y, ylen), 0u;
    }
    s->used = 1; s->fail = 0; s->type = type; s->abs_off = abs_off;
    s->rows = rows; s->cols = cols; s->bytes = bytes;
    s->y = y; s->y_need = y_need; s->t0 = t0;
    g_pipe_calls++;
    g_pipe_async_calls++;
    return 1u;
}

/* Score a batch of final hidden states against target token ids.
 * Q5_K uses the CPU batch kernel over the whole token chunk and row bands,
 * so each 176-byte Q5_K block is decoded once for up to 256 tokens.  Other
 * types keep the batched GPU/cpu fallback in chunks of 8. */
extern void q4_chunk_prof_add(uint64_t slot, uint64_t ns);
extern uint64_t q4_chunk_prof_enabled(void);

static double q4_prefill_ppl_score_q5k(uint64_t B, const float *x,
                                       const uint8_t *w, size_t wlen,
                                       uint64_t abs_off, uint64_t rows,
                                       uint64_t cols, const uint32_t *targets,
                                       uint64_t cp_on, uint64_t *lm_ns_out,
                                       uint64_t *sm_ns_out) {
    const uint64_t blocks = cols / 256u;
    const uint64_t rb = blocks * 176u;
    const uint64_t band = 8192u;
    const uint64_t tmax = 256u;
    int8_t *aq = (int8_t *)malloc((size_t)tmax * (size_t)cols);
    float *qd = (float *)malloc((size_t)tmax * (size_t)blocks * sizeof(float));
    int16_t *bs = (int16_t *)malloc((size_t)tmax * (size_t)blocks * 16u * sizeof(int16_t));
    float *ybuf = (float *)malloc((size_t)band * (size_t)tmax * sizeof(float));
    float *mx = (float *)malloc((size_t)tmax * sizeof(float));
    double *se = (double *)malloc((size_t)tmax * sizeof(double));
    float *tlog = (float *)malloc((size_t)tmax * sizeof(float));
    if (!aq || !qd || !bs || !ybuf || !mx || !se || !tlog) {
        free(aq); free(qd); free(bs); free(ybuf); free(mx); free(se); free(tlog);
        return 0.0;
    }
    double sum = 0.0;
    for (uint64_t base = 0; base < B; base += tmax) {
        uint64_t tc = B - base < tmax ? B - base : tmax;
        for (uint64_t t = 0; t < tc; ++t) {
            gpu_quant_q8k(x + (base + t) * cols, cols,
                          aq + t * cols, qd + t * blocks, bs + t * blocks * 16u);
        }
        for (uint64_t t = 0; t < tc; ++t) {
            mx[t] = 0.0f;
            se[t] = 0.0;
            tlog[t] = 0.0f;
        }
        for (uint64_t r0 = 0; r0 < rows; r0 += band) {
            uint64_t k = rows - r0 < band ? rows - r0 : band;
            double tg0 = cp_on ? gpu_now_ns() : 0.0;
            q4_matvec_batch_q5k_q8_fast(w, wlen, abs_off + r0 * rb, k, cols,
                                        aq, qd, bs, tc, ybuf);
            double tg1 = cp_on ? gpu_now_ns() : 0.0;
            if (cp_on) *lm_ns_out += (uint64_t)(tg1 - tg0);
            double ts0 = cp_on ? gpu_now_ns() : 0.0;
            for (uint64_t t = 0; t < tc; ++t) {
                const float *lg = ybuf + t * k;
                float bmx = lg[0];
                for (uint64_t r = 1; r < k; ++r) if (lg[r] > bmx) bmx = lg[r];
                double bse = 0.0;
                for (uint64_t r = 0; r < k; ++r)
                    bse += q4_exp_d((double)lg[r] - (double)bmx);
                if (r0 == 0u) {
                    mx[t] = bmx;
                    se[t] = bse;
                } else if ((double)bmx > (double)mx[t]) {
                    se[t] = se[t] * q4_exp_d((double)mx[t] - (double)bmx) + bse;
                    mx[t] = bmx;
                } else {
                    se[t] += bse * q4_exp_d((double)bmx - (double)mx[t]);
                }
                uint32_t tgt = targets[base + t];
                if ((uint64_t)tgt >= r0 && (uint64_t)tgt < r0 + k)
                    tlog[t] = lg[(uint64_t)tgt - r0];
            }
            double ts1 = cp_on ? gpu_now_ns() : 0.0;
            if (cp_on) *sm_ns_out += (uint64_t)(ts1 - ts0);
        }
        for (uint64_t t = 0; t < tc; ++t) {
            uint32_t tgt = targets[base + t];
            double tl = (uint64_t)tgt < rows ? (double)tlog[t] : (double)mx[t];
            sum += (double)mx[t] + q4_log_d(se[t]) - tl;
        }
    }
    free(aq); free(qd); free(bs); free(ybuf); free(mx); free(se); free(tlog);
    return sum;
}

double q4_prefill_ppl_score(uint64_t B, const float *x, size_t xlen,
                            const uint8_t *w, size_t wlen, uint64_t abs_off,
                            uint64_t rows, uint64_t cols, uint32_t type,
                            const uint32_t *targets, size_t targets_len) {
    if (B == 0 || cols == 0 || rows == 0 || targets_len < B) return 0.0;
    if (xlen < B * cols) return 0.0;
    uint64_t cp_on = q4_chunk_prof_enabled();
    uint64_t lm_ns = 0u, sm_ns = 0u;
    double sum = 0.0;
    if (type == T_Q5_K && cols >= 256u && (cols & 255u) == 0u) {
        sum = q4_prefill_ppl_score_q5k(B, x, w, wlen, abs_off, rows, cols,
                                       targets, cp_on, &lm_ns, &sm_ns);
    } else {
        float *ybuf = (float *)malloc((size_t)rows * 8u * sizeof(float));
        if (!ybuf) return 0.0;
        for (uint64_t base = 0; base < B; base += 8u) {
            uint64_t k = B - base < 8u ? B - base : 8u;
            double tg0 = cp_on ? gpu_now_ns() : 0.0;
            q4_gpu_gemm_f32(w, wlen, abs_off, rows, cols, type,
                            x + base * cols, (size_t)(k * cols), k,
                            ybuf, (size_t)(k * rows));
            double tg1 = cp_on ? gpu_now_ns() : 0.0;
            if (cp_on) lm_ns += (uint64_t)(tg1 - tg0);
            double ts0 = cp_on ? gpu_now_ns() : 0.0;
            for (uint64_t j = 0; j < k; ++j) {
                const float *lg = ybuf + j * rows;
                float mx = lg[0];
                for (uint64_t v = 1; v < rows; ++v) if (lg[v] > mx) mx = lg[v];
                double se = 0.0;
                for (uint64_t v = 0; v < rows; ++v) se += q4_exp_d((double)lg[v] - (double)mx);
                uint32_t tgt = targets[base + j];
                double nll = (double)mx + q4_log_d(se) - (double)(tgt < rows ? lg[tgt] : mx);
                sum += nll;
            }
            double ts1 = cp_on ? gpu_now_ns() : 0.0;
            if (cp_on) sm_ns += (uint64_t)(ts1 - ts0);
        }
        free(ybuf);
    }
    if (cp_on) {
        q4_chunk_prof_add(15u, lm_ns);
        q4_chunk_prof_add(16u, sm_ns);
    }
    return sum;
}

/* ---- Grouped-token MoE prefill on the GPU ------------------------------- */
static cl_mem gpu_mk_copy(const void *src, size_t bytes) {
    cl_int err = CL_SUCCESS;
    cl_mem m = g_gpu.cl.CreateBuffer(g_gpu.ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                    bytes ? bytes : 1, (void *)src, &err);
    return err == CL_SUCCESS ? m : NULL;
}
static cl_mem gpu_mk_buf(size_t bytes) {
    cl_int err = CL_SUCCESS;
    cl_mem m = g_gpu.cl.CreateBuffer(g_gpu.ctx, CL_MEM_READ_WRITE, bytes ? bytes : 1, NULL, &err);
    return err == CL_SUCCESS ? m : NULL;
}

int q4_gpu_moe_groups(const uint8_t *w, size_t wlen,
                      uint64_t w_gate, uint64_t w_up, uint64_t w_down,
                      uint64_t gate_stride, uint64_t down_stride,
                      int gate_sel, int down_sel,
                      const int8_t *q8all, const float *qdall, const int16_t *bsall,
                      const uint16_t *etok, const float *ew, const uint64_t *eoff,
                      uint64_t B, uint64_t threshold, float *out) {
    if (!gpu_env_is("Q4_ACCEL", "gpu") || g_gpu.disabled) return 0;
    if (g_gpu.state == 0) (void)gpu_init();
    if (g_gpu.state != 1 || !g_gpu.k_ex_gd42_iq2xxs) return 0;
    if (threshold < 1) threshold = 1;
    uint64_t gbytes = 256ull * gate_stride;
    uint64_t dbytes = 256ull * down_stride;
    if (w_gate + gbytes > wlen || w_up + gbytes > wlen || w_down + dbytes > wlen) return 0;
    uint64_t capch = B * 8u + 256u;
    uint32_t *cgo = (uint32_t *)malloc((size_t)capch * sizeof(uint32_t));
    uint32_t *cuo = (uint32_t *)malloc((size_t)capch * sizeof(uint32_t));
    uint32_t *cdo = (uint32_t *)malloc((size_t)capch * sizeof(uint32_t));
    uint32_t *cpos = (uint32_t *)malloc((size_t)capch * sizeof(uint32_t));
    uint32_t *cn = (uint32_t *)malloc((size_t)capch * sizeof(uint32_t));
    uint32_t *ctok = (uint32_t *)malloc((size_t)capch * 4u * sizeof(uint32_t));
    int ngroups = 0, nch = 0;
    uint64_t tbig = 0;
    for (int e = 0; e < 256; ++e) {
        uint64_t cnt = eoff[e + 1u] - eoff[e];
        if (cnt < threshold) continue;
        if (cnt > 65535u) { ngroups = 0; break; }
        ngroups++;
        for (uint64_t ch = 0; ch * 4u < cnt; ++ch) {
            uint64_t p0 = tbig + ch * 4u;
            uint64_t rem = cnt - ch * 4u;
            uint32_t n = (uint32_t)(rem < 4u ? rem : 4u);
            cgo[nch] = (uint32_t)((uint64_t)e * gate_stride);
            cuo[nch] = cgo[nch];
            cdo[nch] = (uint32_t)((uint64_t)e * down_stride);
            cpos[nch] = (uint32_t)p0;
            cn[nch] = n;
            for (uint32_t t = 0; t < 4u; ++t)
                ctok[nch * 4u + t] = etok[eoff[e] + ch * 4u + (t < n ? t : n - 1u)];
            nch++;
        }
        tbig += cnt;
    }
    if (ngroups == 0 || nch == 0 || tbig == 0 || tbig > 0x7fffffffULL) {
        free(cgo); free(cuo); free(cdo); free(cpos); free(cn); free(ctok);
        return 0;
    }
    double t0 = gpu_now_ns();
    cl_mem wg = gpu_mk_copy(w + w_gate, (size_t)gbytes);
    cl_mem wu = gpu_mk_copy(w + w_up, (size_t)gbytes);
    cl_mem wd = gpu_mk_copy(w + w_down, (size_t)dbytes);
    cl_mem bgo = gpu_mk_copy(cgo, (size_t)nch * 4u);
    cl_mem buo = gpu_mk_copy(cuo, (size_t)nch * 4u);
    cl_mem bdo = gpu_mk_copy(cdo, (size_t)nch * 4u);
    cl_mem bpos = gpu_mk_copy(cpos, (size_t)nch * 4u);
    cl_mem bcn = gpu_mk_copy(cn, (size_t)nch * 4u);
    cl_mem btok = gpu_mk_copy(ctok, (size_t)nch * 4u * 4u);
    cl_mem baq = gpu_mk_copy(q8all, (size_t)B * 2048u);
    cl_mem bqd = gpu_mk_copy(qdall, (size_t)B * 8u * sizeof(float));
    cl_mem bbs = gpu_mk_copy(bsall, (size_t)B * 128u * sizeof(int16_t));
    cl_mem bg = gpu_mk_buf((size_t)tbig * 512u * sizeof(float));
    cl_mem bu = gpu_mk_buf((size_t)tbig * 512u * sizeof(float));
    cl_mem bhq = gpu_mk_buf((size_t)tbig * 512u);
    cl_mem bhqd = gpu_mk_buf((size_t)tbig * 2u * sizeof(float));
    cl_mem bhbs = gpu_mk_buf((size_t)tbig * 32u * sizeof(int16_t));
    cl_mem by = gpu_mk_buf((size_t)tbig * 2048u * sizeof(float));
    cl_mem grid = gate_sel == 2 ? g_gpu.grid_iq2xxs : g_gpu.grid_iq1s;
    cl_mem dgrid = down_sel == 0 ? g_gpu.grid_iq2xxs : g_gpu.grid_iq2xs;
    cl_mem sign8 = g_gpu.sign8;
    float *hy = (float *)malloc((size_t)tbig * 2048u * sizeof(float));
    cl_int err = CL_SUCCESS;
    int ok = wg && wu && wd && bgo && buo && bdo && bpos && bcn && btok && baq && bqd && bbs
             && bg && bu && bhq && bhqd && bhbs && by && hy;
    if (ok) {
        cl_kernel kg = gate_sel == 0 ? g_gpu.k_ex_g42_iq1s : gate_sel == 1 ? g_gpu.k_ex_g42_iq1m : g_gpu.k_ex_g42_iq2xxs;
        cl_uint a = 0;
        err = g_gpu.cl.SetKernelArg(kg, a++, sizeof(cl_mem), &wg);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kg, a++, sizeof(cl_mem), &wu);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kg, a++, sizeof(cl_mem), &bgo);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kg, a++, sizeof(cl_mem), &buo);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kg, a++, sizeof(cl_mem), &btok);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kg, a++, sizeof(cl_mem), &bcn);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kg, a++, sizeof(cl_mem), &bpos);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kg, a++, sizeof(cl_mem), &baq);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kg, a++, sizeof(cl_mem), &bqd);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kg, a++, sizeof(cl_mem), &bbs);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kg, a++, sizeof(cl_mem), &bg);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kg, a++, sizeof(cl_mem), &bu);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kg, a++, sizeof(cl_mem), &grid);
        if (gate_sel == 2 && err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kg, a++, sizeof(cl_mem), &sign8);
        if (err == CL_SUCCESS) {
            size_t gs[2] = {512u, (size_t)nch}, ls[2] = {64u, 1u};
            err = g_gpu.cl.EnqueueNDRangeKernel(g_gpu.q, kg, 2, NULL, gs, ls, 0, NULL, NULL);
        }
    }
    if (ok && err == CL_SUCCESS) {
        cl_kernel ks = g_gpu.k_ex_gs_wiglu;
        cl_int nt = (cl_int)tbig;
        err = g_gpu.cl.SetKernelArg(ks, 0, sizeof(cl_mem), &bg);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(ks, 1, sizeof(cl_mem), &bu);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(ks, 2, sizeof(cl_mem), &bhq);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(ks, 3, sizeof(cl_mem), &bhqd);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(ks, 4, sizeof(cl_mem), &bhbs);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(ks, 5, sizeof(cl_int), &nt);
        if (err == CL_SUCCESS) {
            size_t ss[2] = {256u, (size_t)tbig}, sl[2] = {256u, 1u};
            err = g_gpu.cl.EnqueueNDRangeKernel(g_gpu.q, ks, 2, NULL, ss, sl, 0, NULL, NULL);
        }
    }
    if (ok && err == CL_SUCCESS) {
        cl_kernel kd = down_sel == 0 ? g_gpu.k_ex_gd42_iq2xxs : g_gpu.k_ex_gd42_iq2xs;
        cl_uint a = 0;
        err = g_gpu.cl.SetKernelArg(kd, a++, sizeof(cl_mem), &wd);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kd, a++, sizeof(cl_mem), &bdo);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kd, a++, sizeof(cl_mem), &bcn);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kd, a++, sizeof(cl_mem), &bpos);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kd, a++, sizeof(cl_mem), &bhq);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kd, a++, sizeof(cl_mem), &bhqd);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kd, a++, sizeof(cl_mem), &bhbs);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kd, a++, sizeof(cl_mem), &by);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kd, a++, sizeof(cl_mem), &dgrid);
        if (err == CL_SUCCESS) err = g_gpu.cl.SetKernelArg(kd, a++, sizeof(cl_mem), &sign8);
        if (err == CL_SUCCESS) {
            size_t ds[2] = {2048u, (size_t)nch}, dl[2] = {64u, 1u};
            err = g_gpu.cl.EnqueueNDRangeKernel(g_gpu.q, kd, 2, NULL, ds, dl, 0, NULL, NULL);
        }
    }
    if (ok && err == CL_SUCCESS)
        err = g_gpu.cl.EnqueueReadBuffer(g_gpu.q, by, CL_TRUE, 0, (size_t)tbig * 2048u * sizeof(float), hy, 0, NULL, NULL);
    if (ok && err == CL_SUCCESS) {
        uint64_t p = 0;
        for (int e = 0; e < 256; ++e) {
            uint64_t cnt = eoff[e + 1u] - eoff[e];
            if (cnt < threshold) continue;
            for (uint64_t i = 0; i < cnt; ++i) {
                uint64_t tok = etok[eoff[e] + i];
                float wt = ew[eoff[e] + i];
                float *o = out + tok * 2048u;
                const float *yy = hy + p * 2048u;
                for (uint64_t r = 0; r < 2048u; ++r) o[r] += wt * yy[r];
                p++;
            }
        }
    } else {
        ok = 0;
    }
    {
        cl_mem arr[19] = {wg,wu,wd,bgo,buo,bdo,bpos,bcn,btok,baq,bqd,bbs,bg,bu,bhq,bhqd,bhbs,by,NULL};
        for (int i = 0; i < 18; ++i) if (arr[i]) g_gpu.cl.ReleaseMemObject(arr[i]);
    }
    if (ok) {
        static int logged = 0;
        double dt = gpu_now_ns() - t0;
        if (!logged && getenv("Q4_MOE_GPU_LOG")) {
            fprintf(stderr, "q4_gpu_moe_groups: groups=%d tokens=%llu chunks=%d thr=%llu ms=%.1f\n",
                    ngroups, (unsigned long long)tbig, nch, (unsigned long long)threshold, dt / 1e6);
            logged = 1;
        }
    } else {
        fprintf(stderr, "q4_gpu_moe_groups: failed err=%d groups=%d tokens=%llu chunks=%d; CPU fallback\n",
                (int)err, ngroups, (unsigned long long)tbig, nch);
    }
    free(hy); free(cgo); free(cuo); free(cdo); free(cpos); free(cn); free(ctok);
    return ok;
}

void q4_gpu_pipe_release(void) {
    gpu_pipe_sync_internal();
    for (int i = 0; i < Q4_GPU_PIPE_SLOTS; ++i) {
        PipeSlot *s = &g_pipe[i];
        cl_mem arr[5] = {s->aq, s->qd, s->bs, s->x16, s->out};
        for (int j = 0; j < 5; ++j) if (arr[j]) g_gpu.cl.ReleaseMemObject(arr[j]);
        free(s->h_aq); free(s->h_qd); free(s->h_bs); free(s->h_x16);
        memset(s, 0, sizeof(*s));
    }
}

void q4_gpu_cache_release(void) {
    if (g_gpu.state != 1) return;
    for (int i = 0; i < g_gpu.cache_count; ++i) {
        WCacheEntry *e = &g_gpu.cache[i];
        if (e->mem) g_gpu.cl.ReleaseMemObject(e->mem);
        e->mem = NULL;
    }
    g_gpu.cache_count = 0;
    g_gpu.cache_bytes = 0;
}
