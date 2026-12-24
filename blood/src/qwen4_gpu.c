// Qwen4 dense matvec / batched matmul on the Adreno 740 GPU through OpenCL.
// Loads libOpenCL.so with dlopen (no link dependency), caches USE_HOST_PTR
// weight buffers over the mmap'd GGUF slice, runs the tuned kernels from
// tools/gpu-gemv/kernels.cl, and falls back to the CPU kernels on any failure.
// Q4_ACCEL=gpu enables the GPU path; off/default stays CPU.  Q4_ACCEL_VERIFY=1
// compares the first GPU call per shape with the CPU result and disables the
// GPU path on a mismatch.
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <dlfcn.h>

#include "qwen4_gpu_kernels_tb.inc"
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
#define T_BF16 30u

extern void q4_matvec_q4k_q8(const uint8_t *w, size_t wlen, uint64_t abs_off,
                             uint64_t rows, uint64_t cols,
                             const int8_t *q8, size_t q8len,
                             const float *qd, size_t qdlen,
                             const int16_t *bs, size_t bslen,
                             float *y, size_t ylen);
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
extern void q4_matvec_bf16(const uint8_t *w, size_t wlen, uint64_t abs_off,
                           uint64_t rows, uint64_t cols,
                           const uint16_t *x, size_t xlen,
                           float *y, size_t ylen);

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
    cl_device_id dev;
    cl_program prog[Q4_GPU_NTV];
    cl_kernel k_q4k[Q4_GPU_NTV], k_q5k[Q4_GPU_NTV], k_q80[Q4_GPU_NTV], k_bf16[Q4_GPU_NTV];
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

static double gpu_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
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
    long mb = cm && *cm ? atol(cm) : 1024;
    if (mb < 8) mb = 8;
    g_gpu.cache_max_bytes = (uint64_t)mb * 1024u * 1024u;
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
    double tb1 = gpu_now_ns();
    {
        const char *e = getenv("Q4_GPU_TB");
        g_gpu.tb_force = e && *e ? atoi(e) : 0;
        e = getenv("Q4_GPU_LWS");
        g_gpu.lws_force = e && *e ? atoi(e) : 0;
        e = getenv("Q4_GPU_LWDIM");
        g_gpu.lws_dim_force = e && *e ? atoi(e) : -1;
        e = getenv("Q4_GPU_SKIP_MASK");
        g_gpu.skip_mask = e && *e ? (uint32_t)strtoul(e, NULL, 0) : 0u;
    }
    g_gpu.cache_cap = 128;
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
    if (type == T_Q4_K || type == T_Q5_K) return (uint32_t)(cols / 256u);
    if (type == T_Q8_0) return (uint32_t)(cols / 32u);
    return (uint32_t)(cols / 2u);
}
static size_t gpu_row_bytes(uint32_t type, uint64_t cols) {
    if (type == T_Q4_K) return (size_t)(cols / 256u) * 144u;
    if (type == T_Q5_K) return (size_t)(cols / 256u) * 176u;
    if (type == T_Q8_0) return (size_t)(cols / 32u) * 34u;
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
                            const float *x, uint64_t B, float *y) {
    uint64_t blocks = gpu_blocks(type, cols);
    int8_t *aq = (int8_t *)malloc((size_t)cols);
    float *qd = (float *)malloc((size_t)blocks * sizeof(float));
    int16_t *bs = type == T_Q4_K || type == T_Q5_K ? (int16_t *)malloc((size_t)blocks * 16u * sizeof(int16_t)) : NULL;
    uint16_t *x16 = type == T_BF16 ? (uint16_t *)malloc((size_t)cols * sizeof(uint16_t)) : NULL;
    if (!aq || !qd || ((type == T_Q4_K || type == T_Q5_K) && !bs) || (type == T_BF16 && !x16)) {
        free(aq); free(qd); free(bs); free(x16);
        return -1;
    }
    for (uint64_t t = 0; t < B; ++t) {
        const float *xt = x + t * cols;
        float *yt = y + t * rows;
        if (type == T_BF16) {
            gpu_quant_bf16(xt, cols, x16);
            q4_matvec_bf16(w, wlen, abs_off, rows, cols, x16, (size_t)cols, yt, (size_t)rows);
        } else if (type == T_Q8_0) {
            gpu_quant_q80(xt, cols, aq, qd);
            q4_matvec_q8_0_q8(w, wlen, abs_off, rows, cols, aq, (size_t)cols, qd, (size_t)blocks, yt, (size_t)rows);
        } else {
            gpu_quant_q8k(xt, cols, aq, qd, bs);
            if (type == T_Q4_K)
                q4_matvec_q4k_q8(w, wlen, abs_off, rows, cols, aq, (size_t)cols, qd, (size_t)blocks, bs, (size_t)blocks * 16u, yt, (size_t)rows);
            else
                q4_matvec_q5k_q8(w, wlen, abs_off, rows, cols, aq, (size_t)cols, qd, (size_t)blocks, bs, (size_t)blocks * 16u, yt, (size_t)rows);
        }
    }
    free(aq); free(qd); free(bs); free(x16);
    return 0;
}
static int gpu_cpu_fallback(uint32_t type, const uint8_t *w, size_t wlen,
                            uint64_t abs_off, uint64_t rows, uint64_t cols,
                            const float *x, uint64_t B, float *y) {
    double t0 = gpu_now_ns();
    int r = gpu_cpu_fallback_inner(type, w, wlen, abs_off, rows, cols, x, B, y);
    g_gpu.cpu_ns += gpu_now_ns() - t0;
    return r;
}

static cl_mem gpu_weight_buffer(const uint8_t *w, size_t wlen, uint64_t abs_off,
                                uint32_t type, uint32_t rows, uint64_t cols, uint64_t bytes, int *err_out) {
    *err_out = 0;
    for (int i = 0; i < g_gpu.cache_count; ++i) {
        WCacheEntry *e = &g_gpu.cache[i];
        if (e->abs_off == abs_off && e->type == type && e->rows == rows && e->cols == (uint32_t)cols) {
            e->last_use = ++g_gpu.use_clock;
            return e->mem;
        }
    }
    if (abs_off > (uint64_t)wlen || bytes > (uint64_t)wlen - abs_off) { *err_out = -1; return NULL; }
    if (bytes > g_gpu.cache_max_bytes) {
        // Do not cache a single oversized tensor; create a temporary buffer.
        cl_int err = 0;
        cl_mem mem = g_gpu.cl.CreateBuffer(g_gpu.ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR,
                                           (size_t)bytes, (void *)(w + abs_off), &err);
        if (err != CL_SUCCESS) { *err_out = (int)err; return NULL; }
        return mem;
    }
    while (g_gpu.cache_bytes + bytes > g_gpu.cache_max_bytes && g_gpu.cache_count > 0) {
        int old = 0;
        for (int i = 1; i < g_gpu.cache_count; ++i)
            if (g_gpu.cache[i].last_use < g_gpu.cache[old].last_use) old = i;
        WCacheEntry *e = &g_gpu.cache[old];
        g_gpu.cl.ReleaseMemObject(e->mem);
        g_gpu.cache_bytes -= e->bytes;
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
    {
        uint32_t bit = type == T_Q4_K ? 1u : type == T_Q5_K ? 2u : type == T_Q8_0 ? 4u : 8u;
        if (!gpu_env_is("Q4_ACCEL", "gpu") || g_gpu.disabled || !gpu_supported(type) ||
            (type == T_Q8_0 && B >= 256u) || (g_gpu.skip_mask & bit)) {
            if (gpu_cpu_fallback(type, w, wlen, abs_off, rows, cols, x, B, y) != 0)
                for (size_t i = 0; i < ylen; ++i) y[i] = 0.0f;
            return;
        }
    }
    if (g_gpu.state == 0 && gpu_init() != 0) {
        if (gpu_cpu_fallback(type, w, wlen, abs_off, rows, cols, x, B, y) != 0)
            for (size_t i = 0; i < ylen; ++i) y[i] = 0.0f;
        return;
    }
    if (g_gpu.state != 1) {
        if (gpu_cpu_fallback(type, w, wlen, abs_off, rows, cols, x, B, y) != 0)
            for (size_t i = 0; i < ylen; ++i) y[i] = 0.0f;
        return;
    }
    size_t rb = gpu_row_bytes(type, cols);
    uint64_t bytes = (uint64_t)rb * rows;
    int werr = 0;
    cl_mem wb = gpu_weight_buffer(w, wlen, abs_off, type, (uint32_t)rows, cols, bytes, &werr);
    if (!wb) {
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
    g_gpu.quant_ns += gpu_now_ns() - tq0;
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
        }
        err = g_gpu.cl.EnqueueNDRangeKernel(g_gpu.q, k, 2, NULL, g, lp, 0, NULL, NULL);
    }
    if (err == CL_SUCCESS)
        err = g_gpu.cl.EnqueueReadBuffer(g_gpu.q, g_gpu.out_buf, CL_TRUE, 0, y_need, y, 0, NULL, NULL);
    double t1 = gpu_now_ns();
    if (err != CL_SUCCESS) {
        fprintf(stderr, "q4_gpu: enqueue/read failed err=%d type=%u rows=%llu cols=%llu B=%llu; CPU fallback\n",
                (int)err, type, (unsigned long long)rows, (unsigned long long)cols, (unsigned long long)B);
        goto cpu_fallback;
    }
    g_gpu.calls++;
    g_gpu.traffic_bytes += bytes * B;
    g_gpu.gpu_ns += (t1 - t0);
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
    if (gpu_cpu_fallback(type, w, wlen, abs_off, rows, cols, x, B, y) != 0)
        for (size_t i = 0; i < ylen; ++i) y[i] = 0.0f;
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

void q4_gpu_decode_sync(void);

static int gpu_async_enqueue(const uint8_t *w, size_t wlen, uint64_t abs_off,
                             uint64_t rows, uint64_t cols, uint32_t type,
                             const float *x, size_t xlen, float *y, size_t ylen) {
    if (ylen < rows || xlen < cols) return 0;
    if (type != T_Q4_K && type != T_Q5_K && type != T_Q8_0) return 0;
    if (!gpu_env_is("Q4_ACCEL", "gpu") || !gpu_env_is("Q4_GPU_ASYNC", "1")) return 0;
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
    int werr = 0;
    cl_mem wb = gpu_weight_buffer(w, wlen, abs_off, type, (uint32_t)rows, cols, bytes, &werr);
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
