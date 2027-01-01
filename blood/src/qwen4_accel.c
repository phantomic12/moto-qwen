#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#if defined(_WIN32)
#include "qwen4_win_compat.h"
#endif
// Qwen4 dense output-head acceleration through QNN HTP (Hexagon NPU).
// CPU matvec remains the default; Q4_ACCEL=npu enables the NPU context binary.
// Q4_ACCEL_VERIFY=1 runs the CPU q8_K matvec too and prints parity.
//
// The QNN ABI is used through dlopen and fixed offsets from QAIRT 2.53.0.261127
// so Blood does not need the SDK headers (or an external include path) to build.
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if !defined(_WIN32)
#include <dlfcn.h>
#include <unistd.h>
#include <fcntl.h>
#include <pthread.h>
#endif
#include <math.h>
#include <sys/stat.h>

// Existing CPU kernel from qwen4_simd.c; used as fallback and verify reference.
extern void q4_matvec_q4k_q8(const uint8_t *w, size_t wlen, uint64_t abs_off,
                             uint64_t rows, uint64_t cols,
                             const int8_t *q8, size_t q8len,
                             const float *qd, size_t qdlen,
                             const int16_t *bs, size_t bslen,
                             float *y, size_t ylen);
extern void q4_gpu_gemm_f32(const uint8_t *w, size_t wlen, uint64_t abs_off,
                            uint64_t rows, uint64_t cols, uint32_t type,
                            const float *x, size_t xlen, uint64_t B,
                            float *y, size_t ylen);
extern void q4_gpu_warmup(void);

// Offsets from include/QNN headers, QAIRT 2.53.0.261127 (see tools/npu/qnn_abi.txt).
#define Q4_QNN_IFACE_OFF_backendCreate            48
#define Q4_QNN_IFACE_OFF_deviceCreate             360
#define Q4_QNN_IFACE_OFF_contextCreateFromBinary  144
#define Q4_QNN_IFACE_OFF_graphRetrieve            200
#define Q4_QNN_IFACE_OFF_graphExecute             208
#define Q4_QNN_IFACE_OFF_contextFree              152

#define Q4_QNN_SYSIFACE_OFF_systemContextCreate           32
#define Q4_QNN_SYSIFACE_OFF_systemContextGetBinaryInfo    40

#define Q4_QNN_TENSOR_SIZE        144
#define Q4_QNN_TENSOR_OFF_VERSION 0
#define Q4_QNN_TV2_OFF_type       24
#define Q4_QNN_TV2_OFF_dataType   32
#define Q4_QNN_TV2_OFF_QUANT_ENC  44
#define Q4_QNN_TV2_OFF_QUANT_SCALE 48
#define Q4_QNN_TV2_OFF_QUANT_OFFSET 52
#define Q4_QNN_TV2_OFF_rank       80
#define Q4_QNN_TV2_OFF_dimensions 88
#define Q4_QNN_TV2_OFF_memType    96
#define Q4_QNN_TV2_OFF_BUF_DATA   104
#define Q4_QNN_TV2_OFF_BUF_SIZE   112

#define Q4_QNN_BININFO_OFF_VERSION 0
#define Q4_QNN_BININFO_V1_OFF_numGraphs 120
#define Q4_QNN_BININFO_V1_OFF_graphs    128
#define Q4_QNN_BININFO_V2_OFF_numGraphs 120
#define Q4_QNN_BININFO_V2_OFF_graphs    128
#define Q4_QNN_BININFO_V3_OFF_numGraphs 96
#define Q4_QNN_BININFO_V3_OFF_graphs    104

#define Q4_QNN_GRAPHINFO_V1_OFF_NAME     8
#define Q4_QNN_GRAPHINFO_V1_OFF_NUM_IN   16
#define Q4_QNN_GRAPHINFO_V1_OFF_INPUTS   24
#define Q4_QNN_GRAPHINFO_V1_OFF_NUM_OUT  32
#define Q4_QNN_GRAPHINFO_V1_OFF_OUTPUTS  40

#define Q4_QNN_DATATYPE_UFIXED_POINT_16 0x0416u
#define Q4_QNN_TENSOR_TYPE_APP_WRITE 0u
#define Q4_QNN_TENSOR_TYPE_APP_READ  1u
#define Q4_QNN_TENSORMEMTYPE_RAW     0u
#define Q4_QNN_QUANT_ENCODING_SCALE_OFFSET 0u
#define Q4_QNN_TENSOR_VERSION_2 2u

typedef uint64_t (*qnn_backend_create_fn)(void *, const void *, void **);
typedef uint64_t (*qnn_device_create_fn)(void *, const void *, void **);
typedef uint64_t (*qnn_ctx_from_bin_fn)(void *, void *, const void *, const void *,
                                        uint64_t, void **, void *);
typedef uint64_t (*qnn_graph_retrieve_fn)(void *, const char *, void **);
typedef uint64_t (*qnn_graph_execute_fn)(void *, const void *, uint32_t, void *,
                                         uint32_t, void *, void *);
typedef uint64_t (*qnn_sys_ctx_create_fn)(void **);
typedef uint64_t (*qnn_sys_binary_info_fn)(void *, void *, uint64_t, const void **, uint64_t *);

typedef struct {
    int state; // 0 uninit, 1 ready, -1 failed
    void *lib_htp;
    void *lib_sys;
    void *backend_create;
    void *device_create;
    void *context_from_bin;
    void *graph_retrieve;
    void *graph_execute;
    void *sys_ctx_create;
    void *sys_binary_info;
    void *sysctx;
    void *backend;
    void *device;
    void *context;
    void *graph;
    uint8_t *bin;
    size_t bin_size;
    uint64_t in_t[Q4_QNN_TENSOR_SIZE / 8];
    uint64_t out_t[Q4_QNN_TENSOR_SIZE / 8];
    void *in_buf;
    void *out_buf;
    size_t n_in;
    size_t n_out;
    size_t in_bytes;
    size_t out_bytes;
    float in_scale;
    int32_t in_off;
    float out_scale;
    int32_t out_off;
    int verify;
    uint64_t calls;
    double exec_ns;
} AccelState;

static AccelState g_acc;
static int g_exit_installed = 0;

static double accel_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
static int env_is(const char *name, const char *val) {
    const char *e = getenv(name);
    return e && strcmp(e, val) == 0;
}
static uint64_t accel_rss_kb(void) {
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
static void *load_ptr(const void *base, size_t off) {
    void *p = NULL;
    memcpy(&p, (const uint8_t *)base + off, sizeof(p));
    return p;
}
static uint32_t rd_u32(const void *base, size_t off) {
    uint32_t v = 0;
    memcpy(&v, (const uint8_t *)base + off, sizeof(v));
    return v;
}
static uint64_t rd_u64(const void *base, size_t off) {
    uint64_t v = 0;
    memcpy(&v, (const uint8_t *)base + off, sizeof(v));
    return v;
}
static float rd_f32(const void *base, size_t off) {
    float v = 0.0f;
    memcpy(&v, (const uint8_t *)base + off, sizeof(v));
    return v;
}
static int32_t rd_i32(const void *base, size_t off) {
    int32_t v = 0;
    memcpy(&v, (const uint8_t *)base + off, sizeof(v));
    return v;
}
static void wr_u32(void *base, size_t off, uint32_t v) {
    memcpy((uint8_t *)base + off, &v, sizeof(v));
}
static void wr_ptr(void *base, size_t off, void *p) {
    memcpy((uint8_t *)base + off, &p, sizeof(p));
}
static size_t tensor_elems(const void *t) {
    size_t n = 1;
    uint32_t rank = rd_u32(t, Q4_QNN_TV2_OFF_rank);
    const uint32_t *dims = NULL;
    memcpy(&dims, (const uint8_t *)t + Q4_QNN_TV2_OFF_dimensions, sizeof(dims));
    if (!dims) return 0;
    for (uint32_t i = 0; i < rank; ++i) n *= (size_t)dims[i];
    return n;
}
static uint8_t *accel_read_file(const char *path, size_t *out_size) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0) { fclose(f); return NULL; }
    uint8_t *b = (uint8_t *)malloc((size_t)n);
    if (!b) { fclose(f); return NULL; }
    if (fread(b, 1, (size_t)n, f) != (size_t)n) { free(b); fclose(f); return NULL; }
    fclose(f);
    *out_size = (size_t)n;
    return b;
}
static void accel_report(void) {
    if (g_acc.state == 1 && g_acc.calls > 0) {
        double ms = g_acc.exec_ns / 1e6;
        fprintf(stderr, "q4_accel: calls=%llu total_ms=%.3f avg_ms=%.3f state=ready\n",
                (unsigned long long)g_acc.calls, ms, ms / (double)g_acc.calls);
    } else if (g_acc.state == -1) {
        fprintf(stderr, "q4_accel: state=failed\n");
    }
}
static int accel_init(void) {
    const char *dir = getenv("Q4_ACCEL_NPU_DIR");
    if (!dir || !*dir) dir = "/data/local/tmp/qnn-poc";
    const char *bin_path = getenv("Q4_ACCEL_BIN");
    char default_bin[512];
    if (!bin_path || !*bin_path) {
        snprintf(default_bin, sizeof(default_bin), "%s/ctx/head_w8a16r.bin", dir);
        bin_path = default_bin;
    }
    char libdir[512], dspdir[512], syslib[560], htplib[560], dsp_env[1024];
    const char *e = getenv("Q4_ACCEL_LIBDIR");
    snprintf(libdir, sizeof(libdir), "%s", (e && *e) ? e : "");
    if (!libdir[0]) snprintf(libdir, sizeof(libdir), "%s/lib", dir);
    e = getenv("Q4_ACCEL_DSPDIR");
    snprintf(dspdir, sizeof(dspdir), "%s", (e && *e) ? e : "");
    if (!dspdir[0]) snprintf(dspdir, sizeof(dspdir), "%s/dsp", dir);
    e = getenv("ADSP_LIBRARY_PATH");
    if (e && strstr(e, dspdir)) snprintf(dsp_env, sizeof(dsp_env), "%s", e);
    else if (e && *e) snprintf(dsp_env, sizeof(dsp_env), "%s:%s", dspdir, e);
    else snprintf(dsp_env, sizeof(dsp_env), "%s", dspdir);
    setenv("ADSP_LIBRARY_PATH", dsp_env, 1);
    snprintf(htplib, sizeof(htplib), "%s/libQnnHtp.so", libdir);
    snprintf(syslib, sizeof(syslib), "%s/libQnnSystem.so", libdir);

    g_acc.lib_htp = dlopen(htplib, RTLD_NOW | RTLD_LOCAL);
    if (!g_acc.lib_htp) {
        fprintf(stderr, "q4_accel: dlopen %s failed: %s\n", htplib, dlerror());
        return -1;
    }
    typedef uint64_t (*get_providers_fn)(const void ***, uint32_t *);
    get_providers_fn get_prov = (get_providers_fn)dlsym(g_acc.lib_htp, "QnnInterface_getProviders");
    if (!get_prov) { fprintf(stderr, "q4_accel: dlsym providers failed\n"); return -1; }
    const void **provs = NULL;
    uint32_t nprov = 0;
    if (get_prov(&provs, &nprov) != 0 || !provs || nprov == 0 || !provs[0]) {
        fprintf(stderr, "q4_accel: QnnInterface_getProviders failed\n");
        return -1;
    }
    g_acc.backend_create = load_ptr(provs[0], Q4_QNN_IFACE_OFF_backendCreate);
    g_acc.device_create = load_ptr(provs[0], Q4_QNN_IFACE_OFF_deviceCreate);
    g_acc.context_from_bin = load_ptr(provs[0], Q4_QNN_IFACE_OFF_contextCreateFromBinary);
    g_acc.graph_retrieve = load_ptr(provs[0], Q4_QNN_IFACE_OFF_graphRetrieve);
    g_acc.graph_execute = load_ptr(provs[0], Q4_QNN_IFACE_OFF_graphExecute);
    if (!g_acc.backend_create || !g_acc.device_create || !g_acc.context_from_bin ||
        !g_acc.graph_retrieve || !g_acc.graph_execute) {
        fprintf(stderr, "q4_accel: missing QNN interface function pointer\n");
        return -1;
    }

    g_acc.lib_sys = dlopen(syslib, RTLD_NOW | RTLD_LOCAL);
    if (!g_acc.lib_sys) {
        fprintf(stderr, "q4_accel: dlopen %s failed: %s\n", syslib, dlerror());
        return -1;
    }
    get_providers_fn get_sys = (get_providers_fn)dlsym(g_acc.lib_sys, "QnnSystemInterface_getProviders");
    if (!get_sys) { fprintf(stderr, "q4_accel: dlsym system providers failed\n"); return -1; }
    const void **sprovs = NULL;
    uint32_t nsprov = 0;
    if (get_sys(&sprovs, &nsprov) != 0 || !sprovs || nsprov == 0 || !sprovs[0]) {
        fprintf(stderr, "q4_accel: QnnSystemInterface_getProviders failed\n");
        return -1;
    }
    g_acc.sys_ctx_create = load_ptr(sprovs[0], Q4_QNN_SYSIFACE_OFF_systemContextCreate);
    g_acc.sys_binary_info = load_ptr(sprovs[0], Q4_QNN_SYSIFACE_OFF_systemContextGetBinaryInfo);
    if (!g_acc.sys_ctx_create || !g_acc.sys_binary_info) {
        fprintf(stderr, "q4_accel: missing QNN system function pointer\n");
        return -1;
    }

    g_acc.bin = accel_read_file(bin_path, &g_acc.bin_size);
    if (!g_acc.bin) {
        fprintf(stderr, "q4_accel: cannot read context binary %s\n", bin_path);
        return -1;
    }
    qnn_sys_ctx_create_fn sys_create = (qnn_sys_ctx_create_fn)g_acc.sys_ctx_create;
    qnn_sys_binary_info_fn sys_info = (qnn_sys_binary_info_fn)g_acc.sys_binary_info;
    if (sys_create(&g_acc.sysctx) != 0 || !g_acc.sysctx) {
        fprintf(stderr, "q4_accel: systemContextCreate failed\n");
        return -1;
    }
    const void *info = NULL;
    uint64_t info_size = 0;
    if (sys_info(g_acc.sysctx, g_acc.bin, (uint64_t)g_acc.bin_size, &info, &info_size) != 0 || !info) {
        fprintf(stderr, "q4_accel: systemContextGetBinaryInfo failed\n");
        return -1;
    }
    uint32_t info_ver = rd_u32(info, Q4_QNN_BININFO_OFF_VERSION);
    size_t off_num_graphs, off_graphs;
    if (info_ver == 1u) {
        off_num_graphs = Q4_QNN_BININFO_V1_OFF_numGraphs;
        off_graphs = Q4_QNN_BININFO_V1_OFF_graphs;
    } else if (info_ver == 2u) {
        off_num_graphs = Q4_QNN_BININFO_V2_OFF_numGraphs;
        off_graphs = Q4_QNN_BININFO_V2_OFF_graphs;
    } else {
        off_num_graphs = Q4_QNN_BININFO_V3_OFF_numGraphs;
        off_graphs = Q4_QNN_BININFO_V3_OFF_graphs;
    }
    uint32_t ngraphs = rd_u32(info, off_num_graphs);
    const uint8_t *ginfo = NULL;
    memcpy(&ginfo, (const uint8_t *)info + off_graphs, sizeof(ginfo));
    if (ngraphs < 1u || !ginfo) {
        fprintf(stderr, "q4_accel: context binary has no graphs\n");
        return -1;
    }
    const char *graph_name = NULL;
    memcpy(&graph_name, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_NAME, sizeof(graph_name));
    uint32_t num_in = rd_u32(ginfo, Q4_QNN_GRAPHINFO_V1_OFF_NUM_IN);
    uint32_t num_out = rd_u32(ginfo, Q4_QNN_GRAPHINFO_V1_OFF_NUM_OUT);
    const uint8_t *in_meta = NULL;
    const uint8_t *out_meta = NULL;
    memcpy(&in_meta, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_INPUTS, sizeof(in_meta));
    memcpy(&out_meta, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_OUTPUTS, sizeof(out_meta));
    if (num_in < 1u || num_out < 1u || !in_meta || !out_meta || !graph_name) {
        fprintf(stderr, "q4_accel: bad graph metadata\n");
        return -1;
    }
    memcpy(g_acc.in_t, in_meta, Q4_QNN_TENSOR_SIZE);
    memcpy(g_acc.out_t, out_meta, Q4_QNN_TENSOR_SIZE);
    if (rd_u32(g_acc.in_t, Q4_QNN_TENSOR_OFF_VERSION) != Q4_QNN_TENSOR_VERSION_2 ||
        rd_u32(g_acc.out_t, Q4_QNN_TENSOR_OFF_VERSION) != Q4_QNN_TENSOR_VERSION_2 ||
        rd_u32(g_acc.in_t, Q4_QNN_TV2_OFF_dataType) != Q4_QNN_DATATYPE_UFIXED_POINT_16 ||
        rd_u32(g_acc.out_t, Q4_QNN_TV2_OFF_dataType) != Q4_QNN_DATATYPE_UFIXED_POINT_16 ||
        rd_u32(g_acc.in_t, Q4_QNN_TV2_OFF_QUANT_ENC) != Q4_QNN_QUANT_ENCODING_SCALE_OFFSET ||
        rd_u32(g_acc.out_t, Q4_QNN_TV2_OFF_QUANT_ENC) != Q4_QNN_QUANT_ENCODING_SCALE_OFFSET) {
        fprintf(stderr, "q4_accel: unsupported tensor metadata (expected UFIXED16 scale-offset)\n");
        return -1;
    }
    g_acc.n_in = tensor_elems(g_acc.in_t);
    g_acc.n_out = tensor_elems(g_acc.out_t);
    g_acc.in_bytes = g_acc.n_in * 2u;
    g_acc.out_bytes = g_acc.n_out * 2u;
    g_acc.in_scale = rd_f32(g_acc.in_t, Q4_QNN_TV2_OFF_QUANT_SCALE);
    g_acc.in_off = rd_i32(g_acc.in_t, Q4_QNN_TV2_OFF_QUANT_OFFSET);
    g_acc.out_scale = rd_f32(g_acc.out_t, Q4_QNN_TV2_OFF_QUANT_SCALE);
    g_acc.out_off = rd_i32(g_acc.out_t, Q4_QNN_TV2_OFF_QUANT_OFFSET);
    g_acc.in_buf = calloc(1, g_acc.in_bytes);
    g_acc.out_buf = calloc(1, g_acc.out_bytes);
    if (!g_acc.in_buf || !g_acc.out_buf) {
        fprintf(stderr, "q4_accel: calloc io failed\n");
        return -1;
    }
    qnn_backend_create_fn backend_create = (qnn_backend_create_fn)g_acc.backend_create;
    qnn_device_create_fn device_create = (qnn_device_create_fn)g_acc.device_create;
    qnn_ctx_from_bin_fn ctx_from_bin = (qnn_ctx_from_bin_fn)g_acc.context_from_bin;
    qnn_graph_retrieve_fn graph_retrieve = (qnn_graph_retrieve_fn)g_acc.graph_retrieve;
    if (backend_create(NULL, NULL, &g_acc.backend) != 0) {
        fprintf(stderr, "q4_accel: backendCreate failed\n");
        return -1;
    }
    if (device_create(NULL, NULL, &g_acc.device) != 0) {
        fprintf(stderr, "q4_accel: deviceCreate failed\n");
        return -1;
    }
    if (ctx_from_bin(g_acc.backend, g_acc.device, NULL, g_acc.bin,
                     (uint64_t)g_acc.bin_size, &g_acc.context, NULL) != 0) {
        fprintf(stderr, "q4_accel: contextCreateFromBinary failed\n");
        return -1;
    }
    if (graph_retrieve(g_acc.context, graph_name, &g_acc.graph) != 0) {
        fprintf(stderr, "q4_accel: graphRetrieve failed for %s\n", graph_name);
        return -1;
    }
    // Context creation has consumed the binary; release the 500 MB copy so the
    // model page cache is not pushed out on the 7.13 GiB phone.
    free(g_acc.bin);
    g_acc.bin = NULL;
    g_acc.bin_size = 0;
    wr_u32(g_acc.in_t, Q4_QNN_TV2_OFF_type, Q4_QNN_TENSOR_TYPE_APP_WRITE);
    wr_u32(g_acc.in_t, Q4_QNN_TV2_OFF_memType, Q4_QNN_TENSORMEMTYPE_RAW);
    wr_ptr(g_acc.in_t, Q4_QNN_TV2_OFF_BUF_DATA, g_acc.in_buf);
    wr_u32(g_acc.in_t, Q4_QNN_TV2_OFF_BUF_SIZE, (uint32_t)g_acc.in_bytes);
    wr_u32(g_acc.out_t, Q4_QNN_TV2_OFF_type, Q4_QNN_TENSOR_TYPE_APP_READ);
    wr_u32(g_acc.out_t, Q4_QNN_TV2_OFF_memType, Q4_QNN_TENSORMEMTYPE_RAW);
    wr_ptr(g_acc.out_t, Q4_QNN_TV2_OFF_BUF_DATA, g_acc.out_buf);
    wr_u32(g_acc.out_t, Q4_QNN_TV2_OFF_BUF_SIZE, (uint32_t)g_acc.out_bytes);
    g_acc.verify = env_is("Q4_ACCEL_VERIFY", "1");
    g_acc.state = 1;
    fprintf(stderr, "q4_accel: ready bin=%s graph=%s in=%zu out=%zu in_scale=%.9g in_off=%d out_scale=%.9g out_off=%d verify=%d rss_kb=%llu\n",
            bin_path, graph_name, g_acc.n_in, g_acc.n_out,
            g_acc.in_scale, g_acc.in_off, g_acc.out_scale, g_acc.out_off, g_acc.verify,
            (unsigned long long)accel_rss_kb());
    return 0;
}

static void print_top5(const char *tag, const float *v, size_t n) {
    size_t ids[5];
    float vals[5];
    for (int k = 0; k < 5; ++k) {
        size_t best = 0;
        float bv = -1e30f;
        for (size_t i = 0; i < n; ++i) {
            int used = 0;
            for (int j = 0; j < k; ++j) if (ids[j] == i) { used = 1; break; }
            if (!used && v[i] > bv) { bv = v[i]; best = i; }
        }
        ids[k] = best;
        vals[k] = bv;
    }
    fprintf(stderr, "[accel verify] %s top5:", tag);
    for (int k = 0; k < 5; ++k) {
        fprintf(stderr, " %zu:%.4f", ids[k], vals[k]);
    }
    fprintf(stderr, "\n");
}
static void verify_against_cpu(const float *y, size_t n, uint64_t rows, uint64_t cols,
                               const uint8_t *w, size_t wlen, uint64_t abs_off,
                               const int8_t *q8, size_t q8len,
                               const float *qd, size_t qdlen,
                               const int16_t *bs, size_t bslen) {
    if (!g_acc.verify || n != (size_t)rows) return;
    float *ref = (float *)malloc(n * sizeof(float));
    if (!ref) return;
    double tc0 = accel_now_ns();
    q4_matvec_q4k_q8(w, wlen, abs_off, rows, cols, q8, q8len, qd, qdlen, bs, bslen, ref, n);
    double tc1 = accel_now_ns();
    fprintf(stderr, "[accel verify] cpu_head_ms=%.3f\n", (tc1 - tc0) / 1e6);
    double maxabs = 0.0, sqe = 0.0, sqr = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    size_t ref_am = 0, npu_am = 0;
    for (size_t i = 0; i < n; ++i) {
        double e = (double)y[i] - (double)ref[i];
        double ae = e < 0 ? -e : e;
        if (ae > maxabs) maxabs = ae;
        sqe += e * e;
        sqr += (double)ref[i] * (double)ref[i];
        dot += (double)y[i] * (double)ref[i];
        n1 += (double)y[i] * (double)y[i];
        n2 += (double)ref[i] * (double)ref[i];
        if (ref[i] > ref[ref_am]) ref_am = i;
        if (y[i] > y[npu_am]) npu_am = i;
    }
    double rms_rel = __builtin_sqrt(sqe / (sqr + 1e-30));
    double cos = dot / (__builtin_sqrt(n1 * n2) + 1e-30);
    fprintf(stderr, "[accel verify] n=%zu maxabs=%.6f rms_rel=%.6f cos=%.8f cpu_argmax=%zu npu_argmax=%zu match=%d\n",
            n, maxabs, rms_rel, cos, ref_am, npu_am, ref_am == npu_am ? 1 : 0);
    print_top5("cpu", ref, n);
    print_top5("npu", y, n);
    free(ref);
}

void q4_accel_warmup(void) {
    if (env_is("Q4_ACCEL", "gpu")) { q4_gpu_warmup(); return; }
    if (!env_is("Q4_ACCEL", "npu")) return;
    if (!g_exit_installed) {
        atexit(accel_report);
        g_exit_installed = 1;
    }
    if (g_acc.state == 0 && accel_init() != 0) g_acc.state = -1;
    if (g_acc.state != 1) return;
    uint16_t *iq = (uint16_t *)g_acc.in_buf;
    for (size_t i = 0; i < g_acc.n_in; ++i) {
        long r = -(long)g_acc.in_off;
        if (r < 0) r = 0;
        if (r > 65535) r = 65535;
        iq[i] = (uint16_t)r;
    }
    qnn_graph_execute_fn graph_execute = (qnn_graph_execute_fn)g_acc.graph_execute;
    double t0 = accel_now_ns();
    uint64_t rc = graph_execute(g_acc.graph, g_acc.in_t, 1u, g_acc.out_t, 1u, NULL, NULL);
    double t1 = accel_now_ns();
    if (rc != 0) {
        fprintf(stderr, "q4_accel: warmup graphExecute failed rc=0x%x\n", (unsigned)rc);
        g_acc.state = -1;
    } else {
        fprintf(stderr, "q4_accel: warmup_graph_ms=%.3f\n", (t1 - t0) / 1e6);
    }
}

void q4_accel_head(const float *x, size_t xlen, float *y, size_t ylen,
                   const uint8_t *w, size_t wlen, uint64_t abs_off,
                   uint64_t rows, uint64_t cols,
                   const int8_t *q8, size_t q8len,
                   const float *qd, size_t qdlen,
                   const int16_t *bs, size_t bslen) {
    const char *dump_x = getenv("Q4_ACCEL_DUMP_X");
    if (dump_x && *dump_x) {
        static unsigned dump_idx = 0;
        char dp[768];
        snprintf(dp, sizeof(dp), "%s.%u", dump_x, dump_idx++);
        FILE *df = fopen(dp, "wb");
        if (df) {
            fwrite(x, sizeof(float), xlen, df);
            fclose(df);
        }
    }
    if (env_is("Q4_ACCEL", "gpu") && ylen >= rows && xlen >= cols) {
        q4_gpu_gemm_f32(w, wlen, abs_off, rows, cols, 12u, x, xlen, 1u, y, ylen);
        return;
    }
    if (!env_is("Q4_ACCEL", "npu") || ylen < rows) {
        q4_matvec_q4k_q8(w, wlen, abs_off, rows, cols, q8, q8len, qd, qdlen, bs, bslen, y, ylen);
        return;
    }
    if (!g_exit_installed) {
        atexit(accel_report);
        g_exit_installed = 1;
    }
    if (g_acc.state == 0) {
        if (accel_init() != 0) g_acc.state = -1;
    }
    if (g_acc.state != 1 || g_acc.n_in != xlen || g_acc.n_out != (size_t)rows) {
        if (g_acc.state == 1) {
            fprintf(stderr, "q4_accel: shape mismatch xlen=%zu n_in=%zu rows=%llu n_out=%zu; CPU fallback\n",
                    xlen, g_acc.n_in, (unsigned long long)rows, g_acc.n_out);
            g_acc.state = -1;
        }
        q4_matvec_q4k_q8(w, wlen, abs_off, rows, cols, q8, q8len, qd, qdlen, bs, bslen, y, ylen);
        return;
    }
    uint16_t *iq = (uint16_t *)g_acc.in_buf;
    for (size_t i = 0; i < g_acc.n_in; ++i) {
        double q = (double)x[i] / (double)g_acc.in_scale - (double)g_acc.in_off;
        long r = (long)(q >= 0.0 ? q + 0.5 : q - 0.5);
        if (r < 0) r = 0;
        if (r > 65535) r = 65535;
        iq[i] = (uint16_t)r;
    }
    qnn_graph_execute_fn graph_execute = (qnn_graph_execute_fn)g_acc.graph_execute;
    double t0 = accel_now_ns();
    uint64_t rc = graph_execute(g_acc.graph, g_acc.in_t, 1u, g_acc.out_t, 1u, NULL, NULL);
    double t1 = accel_now_ns();
    if (rc != 0) {
        fprintf(stderr, "q4_accel: graphExecute failed rc=0x%x; CPU fallback\n", (unsigned)rc);
        g_acc.state = -1;
        q4_matvec_q4k_q8(w, wlen, abs_off, rows, cols, q8, q8len, qd, qdlen, bs, bslen, y, ylen);
    } else {
        g_acc.calls++;
        g_acc.exec_ns += (t1 - t0);
        uint16_t *oq = (uint16_t *)g_acc.out_buf;
        for (size_t i = 0; i < g_acc.n_out; ++i) {
            y[i] = ((float)oq[i] + (float)g_acc.out_off) * g_acc.out_scale;
        }
        const char *pf = getenv("Q4_ACCEL_PREFILTER");
        if (pf && *pf && w && q8 && rows == g_acc.n_out && cols > 0) {
            int topn = atoi(pf);
            if (topn > 256) topn = 256;
            if (topn > 0) {
                int best_i[256];
                float best_v[256];
                int have = 0;
                float min_v = -1e30f;
                for (size_t i = 0; i < (size_t)rows; ++i) {
                    float v = y[i];
                    if (have < topn) {
                        best_i[have] = (int)i;
                        best_v[have] = v;
                        have++;
                        if (have == topn) {
                            min_v = best_v[0];
                            for (int k = 1; k < topn; ++k) if (best_v[k] < min_v) min_v = best_v[k];
                        }
                    } else if (v > min_v) {
                        int mi = 0;
                        for (int k = 1; k < topn; ++k) if (best_v[k] < best_v[mi]) mi = k;
                        best_i[mi] = (int)i;
                        best_v[mi] = v;
                        min_v = best_v[(mi + 1) % topn];
                        for (int k = 0; k < topn; ++k) if (best_v[k] < min_v) min_v = best_v[k];
                    }
                }
                uint64_t rb = (cols / 256u) * 144u;
                for (int k = 0; k < have; ++k) {
                    uint64_t idx = (uint64_t)best_i[k];
                    float exact = 0.0f;
                    q4_matvec_q4k_q8(w, wlen, abs_off + idx * rb, 1u, cols,
                                     q8, q8len, qd, qdlen, bs, bslen, &exact, 1u);
                    y[idx] = exact;
                }
            }
        }
        if (g_acc.verify) {
            verify_against_cpu(y, g_acc.n_out, rows, cols, w, wlen, abs_off,
                               q8, q8len, qd, qdlen, bs, bslen);
        }
    }
}

// ---------------------------------------------------------------------------
// Routed-expert gate/up hot-subset runner for prefill (opt-in, test path).
// Enabled only with Q4_ACCEL_MOE=1. The graph is x[B,2048] x W[2048,K*1024]
// where each hot expert occupies 1024 output columns: gate[512] then up[512].
// ---------------------------------------------------------------------------
typedef struct {
    int state;
    int layer;
    int hot[64];
    int hot_count;
    int parsed;
    void *lib_htp;
    void *lib_sys;
    void *backend_create;
    void *device_create;
    void *context_from_bin;
    void *graph_retrieve;
    void *graph_execute;
    void *sys_ctx_create;
    void *sys_binary_info;
    void *sysctx;
    void *backend;
    void *device;
    void *context;
    void *graph;
    uint8_t *bin;
    size_t bin_size;
    uint64_t in_t[Q4_QNN_TENSOR_SIZE / 8];
    uint64_t out_t[Q4_QNN_TENSOR_SIZE / 8];
    void *in_buf;
    void *out_buf;
    size_t n_in;
    size_t n_out;
    size_t in_bytes;
    size_t out_bytes;
    size_t bg;
    size_t k;
    float in_scale;
    int32_t in_off;
    float out_scale;
    int32_t out_off;
    uint64_t calls;
    double exec_ns;
    size_t chunk_elems;
    int verbose;
} MoeState;
static MoeState g_moe;
static int g_moe_exit_installed = 0;

static void moe_parse_config(void) {
    if (g_moe.parsed) return;
    g_moe.parsed = 1;
    g_moe.layer = 11;
    const char *lv = getenv("Q4_ACCEL_MOE_LAYER");
    if (lv && *lv) g_moe.layer = atoi(lv);
    g_moe.hot_count = 0;
    const char *ev = getenv("Q4_ACCEL_MOE_EXPERTS");
    if (!ev || !*ev) ev = "203,160,136,219,174,105,54,209";
    const char *p = ev;
    while (*p && g_moe.hot_count < 64) {
        while (*p == ',' || *p == ' ') ++p;
        if (!*p) break;
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        if (v >= 0 && v < 256) g_moe.hot[g_moe.hot_count++] = (int)v;
        p = end;
    }
    g_moe.verbose = env_is("Q4_ACCEL_MOE_VERBOSE", "1");
}

int q4_accel_moe_hot_count(void) {
    moe_parse_config();
    return g_moe.hot_count;
}
int q4_accel_moe_hot_index(uint64_t e) {
    moe_parse_config();
    for (int i = 0; i < g_moe.hot_count; ++i) if ((uint64_t)g_moe.hot[i] == e) return i;
    return -1;
}
int q4_accel_moe_enabled_for_layer(uint64_t il, uint64_t B) {
    (void)B;
    if (!env_is("Q4_ACCEL_MOE", "1")) return 0;
    moe_parse_config();
    return (int)il == g_moe.layer && g_moe.hot_count > 0;
}

static void moe_report(void) {
    if (g_moe.state == 1 && g_moe.calls > 0) {
        double ms = g_moe.exec_ns / 1e6;
        fprintf(stderr, "q4_accel_moe: calls=%llu total_ms=%.3f avg_ms=%.3f bg=%zu k=%zu state=ready\n",
                (unsigned long long)g_moe.calls, ms, ms / (double)g_moe.calls,
                g_moe.bg, g_moe.k);
    } else if (g_moe.state == -1) {
        fprintf(stderr, "q4_accel_moe: state=failed\n");
    }
}

static int moe_init(void) {
    moe_parse_config();
    const char *dir = getenv("Q4_ACCEL_NPU_DIR");
    if (!dir || !*dir) dir = "/data/local/tmp/qnn-poc";
    const char *bin_path = getenv("Q4_ACCEL_MOE_BIN");
    char default_bin[512];
    if (!bin_path || !*bin_path) {
        snprintf(default_bin, sizeof(default_bin), "%s/ctx/moe_l%d_w8a16.bin", dir, g_moe.layer);
        bin_path = default_bin;
    }
    char libdir[512], dspdir[512], syslib[560], htplib[560], dsp_env[1024];
    const char *e = getenv("Q4_ACCEL_LIBDIR");
    snprintf(libdir, sizeof(libdir), "%s", (e && *e) ? e : "");
    if (!libdir[0]) snprintf(libdir, sizeof(libdir), "%s/lib", dir);
    e = getenv("Q4_ACCEL_DSPDIR");
    snprintf(dspdir, sizeof(dspdir), "%s", (e && *e) ? e : "");
    if (!dspdir[0]) snprintf(dspdir, sizeof(dspdir), "%s/dsp", dir);
    e = getenv("ADSP_LIBRARY_PATH");
    if (e && strstr(e, dspdir)) snprintf(dsp_env, sizeof(dsp_env), "%s", e);
    else if (e && *e) snprintf(dsp_env, sizeof(dsp_env), "%s:%s", dspdir, e);
    else snprintf(dsp_env, sizeof(dsp_env), "%s", dspdir);
    setenv("ADSP_LIBRARY_PATH", dsp_env, 1);
    snprintf(htplib, sizeof(htplib), "%s/libQnnHtp.so", libdir);
    snprintf(syslib, sizeof(syslib), "%s/libQnnSystem.so", libdir);
    g_moe.lib_htp = dlopen(htplib, RTLD_NOW | RTLD_LOCAL);
    if (!g_moe.lib_htp) { fprintf(stderr, "q4_accel_moe: dlopen %s failed: %s\n", htplib, dlerror()); return -1; }
    typedef uint64_t (*get_providers_fn)(const void ***, uint32_t *);
    get_providers_fn get_prov = (get_providers_fn)dlsym(g_moe.lib_htp, "QnnInterface_getProviders");
    if (!get_prov) { fprintf(stderr, "q4_accel_moe: dlsym providers failed\n"); return -1; }
    const void **provs = NULL; uint32_t nprov = 0;
    if (get_prov(&provs, &nprov) != 0 || !provs || nprov == 0 || !provs[0]) {
        fprintf(stderr, "q4_accel_moe: QnnInterface_getProviders failed\n"); return -1;
    }
    g_moe.backend_create = load_ptr(provs[0], Q4_QNN_IFACE_OFF_backendCreate);
    g_moe.device_create = load_ptr(provs[0], Q4_QNN_IFACE_OFF_deviceCreate);
    g_moe.context_from_bin = load_ptr(provs[0], Q4_QNN_IFACE_OFF_contextCreateFromBinary);
    g_moe.graph_retrieve = load_ptr(provs[0], Q4_QNN_IFACE_OFF_graphRetrieve);
    g_moe.graph_execute = load_ptr(provs[0], Q4_QNN_IFACE_OFF_graphExecute);
    if (!g_moe.backend_create || !g_moe.device_create || !g_moe.context_from_bin ||
        !g_moe.graph_retrieve || !g_moe.graph_execute) {
        fprintf(stderr, "q4_accel_moe: missing QNN interface function pointer\n"); return -1;
    }
    g_moe.lib_sys = dlopen(syslib, RTLD_NOW | RTLD_LOCAL);
    if (!g_moe.lib_sys) { fprintf(stderr, "q4_accel_moe: dlopen %s failed: %s\n", syslib, dlerror()); return -1; }
    get_providers_fn get_sys = (get_providers_fn)dlsym(g_moe.lib_sys, "QnnSystemInterface_getProviders");
    if (!get_sys) { fprintf(stderr, "q4_accel_moe: dlsym system providers failed\n"); return -1; }
    const void **sprovs = NULL; uint32_t nsprov = 0;
    if (get_sys(&sprovs, &nsprov) != 0 || !sprovs || nsprov == 0 || !sprovs[0]) {
        fprintf(stderr, "q4_accel_moe: QnnSystemInterface_getProviders failed\n"); return -1;
    }
    g_moe.sys_ctx_create = load_ptr(sprovs[0], Q4_QNN_SYSIFACE_OFF_systemContextCreate);
    g_moe.sys_binary_info = load_ptr(sprovs[0], Q4_QNN_SYSIFACE_OFF_systemContextGetBinaryInfo);
    if (!g_moe.sys_ctx_create || !g_moe.sys_binary_info) { fprintf(stderr, "q4_accel_moe: missing QNN system function pointer\n"); return -1; }
    g_moe.bin = accel_read_file(bin_path, &g_moe.bin_size);
    if (!g_moe.bin) { fprintf(stderr, "q4_accel_moe: cannot read context binary %s\n", bin_path); return -1; }
    qnn_sys_ctx_create_fn sys_create = (qnn_sys_ctx_create_fn)g_moe.sys_ctx_create;
    qnn_sys_binary_info_fn sys_info = (qnn_sys_binary_info_fn)g_moe.sys_binary_info;
    if (sys_create(&g_moe.sysctx) != 0 || !g_moe.sysctx) { fprintf(stderr, "q4_accel_moe: systemContextCreate failed\n"); return -1; }
    const void *info = NULL; uint64_t info_size = 0;
    if (sys_info(g_moe.sysctx, g_moe.bin, (uint64_t)g_moe.bin_size, &info, &info_size) != 0 || !info) {
        fprintf(stderr, "q4_accel_moe: systemContextGetBinaryInfo failed\n"); return -1;
    }
    uint32_t info_ver = rd_u32(info, Q4_QNN_BININFO_OFF_VERSION);
    size_t off_num_graphs, off_graphs;
    if (info_ver == 1u) { off_num_graphs = Q4_QNN_BININFO_V1_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V1_OFF_graphs; }
    else if (info_ver == 2u) { off_num_graphs = Q4_QNN_BININFO_V2_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V2_OFF_graphs; }
    else { off_num_graphs = Q4_QNN_BININFO_V3_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V3_OFF_graphs; }
    uint32_t ngraphs = rd_u32(info, off_num_graphs);
    const uint8_t *ginfo = NULL;
    memcpy(&ginfo, (const uint8_t *)info + off_graphs, sizeof(ginfo));
    if (ngraphs < 1u || !ginfo) { fprintf(stderr, "q4_accel_moe: context binary has no graphs\n"); return -1; }
    const char *graph_name = NULL;
    memcpy(&graph_name, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_NAME, sizeof(graph_name));
    uint32_t num_in = rd_u32(ginfo, Q4_QNN_GRAPHINFO_V1_OFF_NUM_IN);
    uint32_t num_out = rd_u32(ginfo, Q4_QNN_GRAPHINFO_V1_OFF_NUM_OUT);
    const uint8_t *in_meta = NULL; const uint8_t *out_meta = NULL;
    memcpy(&in_meta, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_INPUTS, sizeof(in_meta));
    memcpy(&out_meta, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_OUTPUTS, sizeof(out_meta));
    if (num_in < 1u || num_out < 1u || !in_meta || !out_meta || !graph_name) {
        fprintf(stderr, "q4_accel_moe: bad graph metadata\n"); return -1;
    }
    memcpy(g_moe.in_t, in_meta, Q4_QNN_TENSOR_SIZE);
    memcpy(g_moe.out_t, out_meta, Q4_QNN_TENSOR_SIZE);
    if (rd_u32(g_moe.in_t, Q4_QNN_TENSOR_OFF_VERSION) != Q4_QNN_TENSOR_VERSION_2 ||
        rd_u32(g_moe.out_t, Q4_QNN_TENSOR_OFF_VERSION) != Q4_QNN_TENSOR_VERSION_2 ||
        rd_u32(g_moe.in_t, Q4_QNN_TV2_OFF_dataType) != Q4_QNN_DATATYPE_UFIXED_POINT_16 ||
        rd_u32(g_moe.out_t, Q4_QNN_TV2_OFF_dataType) != Q4_QNN_DATATYPE_UFIXED_POINT_16 ||
        rd_u32(g_moe.in_t, Q4_QNN_TV2_OFF_QUANT_ENC) != Q4_QNN_QUANT_ENCODING_SCALE_OFFSET ||
        rd_u32(g_moe.out_t, Q4_QNN_TV2_OFF_QUANT_ENC) != Q4_QNN_QUANT_ENCODING_SCALE_OFFSET) {
        fprintf(stderr, "q4_accel_moe: unsupported tensor metadata\n"); return -1;
    }
    g_moe.n_in = tensor_elems(g_moe.in_t);
    g_moe.n_out = tensor_elems(g_moe.out_t);
    g_moe.in_bytes = g_moe.n_in * 2u;
    g_moe.out_bytes = g_moe.n_out * 2u;
    g_moe.in_scale = rd_f32(g_moe.in_t, Q4_QNN_TV2_OFF_QUANT_SCALE);
    g_moe.in_off = rd_i32(g_moe.in_t, Q4_QNN_TV2_OFF_QUANT_OFFSET);
    g_moe.out_scale = rd_f32(g_moe.out_t, Q4_QNN_TV2_OFF_QUANT_SCALE);
    g_moe.out_off = rd_i32(g_moe.out_t, Q4_QNN_TV2_OFF_QUANT_OFFSET);
    g_moe.bg = g_moe.n_in / 2048u;
    g_moe.k = g_moe.n_out / (g_moe.bg * 1024u);
    if (g_moe.bg < 1u || g_moe.k != (size_t)g_moe.hot_count || g_moe.k * g_moe.bg * 1024u != g_moe.n_out) {
        fprintf(stderr, "q4_accel_moe: shape mismatch n_in=%zu n_out=%zu bg=%zu k=%zu hot=%d\n",
                g_moe.n_in, g_moe.n_out, g_moe.bg, g_moe.k, g_moe.hot_count);
        return -1;
    }
    g_moe.in_buf = calloc(1, g_moe.in_bytes);
    g_moe.out_buf = calloc(1, g_moe.out_bytes);
    if (!g_moe.in_buf || !g_moe.out_buf) { fprintf(stderr, "q4_accel_moe: calloc io failed\n"); return -1; }
    qnn_backend_create_fn backend_create = (qnn_backend_create_fn)g_moe.backend_create;
    qnn_device_create_fn device_create = (qnn_device_create_fn)g_moe.device_create;
    qnn_ctx_from_bin_fn ctx_from_bin = (qnn_ctx_from_bin_fn)g_moe.context_from_bin;
    qnn_graph_retrieve_fn graph_retrieve = (qnn_graph_retrieve_fn)g_moe.graph_retrieve;
    if (backend_create(NULL, NULL, &g_moe.backend) != 0 || device_create(NULL, NULL, &g_moe.device) != 0 ||
        ctx_from_bin(g_moe.backend, g_moe.device, NULL, g_moe.bin, (uint64_t)g_moe.bin_size, &g_moe.context, NULL) != 0 ||
        graph_retrieve(g_moe.context, graph_name, &g_moe.graph) != 0) {
        fprintf(stderr, "q4_accel_moe: context/graph init failed bin=%s graph=%s\n", bin_path, graph_name);
        return -1;
    }
    free(g_moe.bin); g_moe.bin = NULL; g_moe.bin_size = 0;
    wr_u32(g_moe.in_t, Q4_QNN_TV2_OFF_type, Q4_QNN_TENSOR_TYPE_APP_WRITE);
    wr_u32(g_moe.in_t, Q4_QNN_TV2_OFF_memType, Q4_QNN_TENSORMEMTYPE_RAW);
    wr_ptr(g_moe.in_t, Q4_QNN_TV2_OFF_BUF_DATA, g_moe.in_buf);
    wr_u32(g_moe.in_t, Q4_QNN_TV2_OFF_BUF_SIZE, (uint32_t)g_moe.in_bytes);
    wr_u32(g_moe.out_t, Q4_QNN_TV2_OFF_type, Q4_QNN_TENSOR_TYPE_APP_READ);
    wr_u32(g_moe.out_t, Q4_QNN_TV2_OFF_memType, Q4_QNN_TENSORMEMTYPE_RAW);
    wr_ptr(g_moe.out_t, Q4_QNN_TV2_OFF_BUF_DATA, g_moe.out_buf);
    wr_u32(g_moe.out_t, Q4_QNN_TV2_OFF_BUF_SIZE, (uint32_t)g_moe.out_bytes);
    g_moe.state = 1;
    fprintf(stderr, "q4_accel_moe: ready bin=%s graph=%s bg=%zu k=%zu in=%zu out=%zu in_scale=%.9g in_off=%d out_scale=%.9g out_off=%d layer=%d\n",
            bin_path, graph_name, g_moe.bg, g_moe.k, g_moe.n_in, g_moe.n_out,
            g_moe.in_scale, g_moe.in_off, g_moe.out_scale, g_moe.out_off, g_moe.layer);
    return 0;
}

int q4_accel_moe_gate_up(const float *x, uint64_t B, float *out) {
    if (!env_is("Q4_ACCEL_MOE", "1")) return -1;
    if (!g_moe_exit_installed) { atexit(moe_report); g_moe_exit_installed = 1; }
    if (g_moe.state == 0) { if (moe_init() != 0) g_moe.state = -1; }
    if (g_moe.state != 1 || !x || !out) return -1;
    qnn_graph_execute_fn graph_execute = (qnn_graph_execute_fn)g_moe.graph_execute;
    uint64_t total = 0;
    for (uint64_t b0 = 0; b0 < B; b0 += (uint64_t)g_moe.bg) {
        uint64_t n = B - b0; if (n > g_moe.bg) n = g_moe.bg;
        uint16_t *iq = (uint16_t *)g_moe.in_buf;
        memset(iq, 0, g_moe.in_bytes);
        for (uint64_t t = 0; t < n; ++t) {
            const float *xt = x + (b0 + t) * 2048u;
            uint16_t *iqo = iq + t * 2048u;
            for (size_t i = 0; i < 2048u; ++i) {
                double q = (double)xt[i] / (double)g_moe.in_scale - (double)g_moe.in_off;
                long r = (long)(q >= 0.0 ? q + 0.5 : q - 0.5);
                if (r < 0) r = 0; if (r > 65535) r = 65535;
                iqo[i] = (uint16_t)r;
            }
        }
        double t0 = accel_now_ns();
        uint64_t rc = graph_execute(g_moe.graph, g_moe.in_t, 1u, g_moe.out_t, 1u, NULL, NULL);
        double t1 = accel_now_ns();
        if (rc != 0) { fprintf(stderr, "q4_accel_moe: graphExecute failed rc=0x%x\n", (unsigned)rc); g_moe.state = -1; return -1; }
        g_moe.calls++; g_moe.exec_ns += (t1 - t0);
        total += (uint64_t)(t1 - t0);
        if (g_moe.verbose) {
            fprintf(stderr, "q4_accel_moe: chunk B=%llu graph_ms=%.3f\n",
                    (unsigned long long)n, (t1 - t0) / 1e6);
        }
        const uint16_t *oq = (const uint16_t *)g_moe.out_buf;
        size_t cols = g_moe.k * 1024u;
        for (uint64_t t = 0; t < n; ++t) {
            float *yo = out + (b0 + t) * cols;
            const uint16_t *oqo = oq + t * cols;
            for (size_t i = 0; i < cols; ++i) yo[i] = ((float)oqo[i] + (float)g_moe.out_off) * g_moe.out_scale;
        }
    }
    (void)total;
    return 0;
}
// ---------------------------------------------------------------------------
// All routed MoE blocks on the NPU: CPU does routing, NPU runs gate+up+down
// for the selected experts from one prebuilt W8 dense file per block streamed
// into an external weights buffer. Enabled with Q4_MOE_NPU=1 (default off).
// One shared context per block (loaded twice for two weights buffers in
// flight); experts are copied into the weights buffer by a worker thread while
// the NPU executes the previous expert, and output accumulate runs on a
// second worker thread.
// ---------------------------------------------------------------------------
#define MOE40_CTX_DIR_DEFAULT "/data/local/tmp/qnn-expert/ctx/moe40"
#define MOE40_DATA_DIR_DEFAULT "/data/local/tmp/qnn-expert/data"
#define MOE_DENSE_HDR 4096u
#define MOE_DENSE_P_OFF 8u
#define MOE_DENSE_OFFS_OFF 16u
#define MOE_D 2048u
#define MOE_TOPK 8u

#define MOE_QNN_IFACE_OFF_memRegister        320
#define MOE_QNN_IFACE_OFF_contextGetProperty 544
#define MOE_QNN_IFACE_OFF_contextFinalize    568

#define MOE_QNN_MEM_TYPE_CUSTOM     2u
#define MOE_QNN_HTP_MEM_WEIGHTS     2u
#define MOE_QNN_CFG_DEFER_GRAPH     9u
#define MOE_QNN_PROP_OPTION_CUSTOM  0u
#define MOE_QNN_HTP_PROP_WEIGHTS    3u

typedef uint64_t (*moe_ctx_props_fn)(void *, void **);
typedef uint64_t (*moe_ctx_finalize_fn)(void *, void **);
typedef uint64_t (*moe_mem_register_fn)(void *, const void *, uint32_t, void **);
typedef uint64_t (*moe_ctx_free_fn)(void *, void **);
typedef void *(*moe_rpcmem_alloc_fn)(int, uint32_t, int);
typedef int (*moe_rpcmem_to_fd_fn)(void *);
typedef void (*moe_rpcmem_free_fn)(void *);

typedef struct {
    int state; // 0 uninit, 1 ready, -1 failed
    void *lib_htp, *lib_sys, *lib_rpc;
    void *backend_create, *device_create, *context_from_bin, *context_free;
    void *graph_retrieve, *graph_execute;
    void *mem_register, *context_get_property, *context_finalize;
    void *sys_ctx_create, *sys_binary_info;
    void *sysctx, *backend, *device;
    moe_rpcmem_alloc_fn rpcmem_alloc;
    moe_rpcmem_to_fd_fn rpcmem_to_fd;
    moe_rpcmem_free_fn rpcmem_free;
    int verbose;
    uint16_t *qx;
    uint64_t qx_cap, qx_B, qx_il;
    float qx_in_scale;
    int32_t qx_in_off;
    int qx_active;
    float blk_in_scale[40];
    int32_t blk_in_off[40];
    int blk_io_ready[40];
} MoeStream;
static MoeStream g_ms;

static int moe_stream_enabled(void) {
    const char *e = getenv("Q4_MOE_NPU");
    if (!e || !*e) return 1; // default on after ring4 pooled gate pass
    return strcmp(e, "0") != 0;
}

static int moe_stream_init(void) {
    if (g_ms.state != 0) return g_ms.state == 1 ? 0 : -1;
    g_ms.verbose = 1;
    const char *vp = getenv("Q4_MOE_NPU_VERBOSE");
    if (vp && vp[0] == '0') g_ms.verbose = 0;
    const char *npudir = getenv("Q4_ACCEL_NPU_DIR");
    if (!npudir || !*npudir) npudir = "/data/local/tmp/qnn-poc";
    {
        char dspdir[512], dsp_env[1024], libdir[512], lib_env[1024];
        const char *e = getenv("Q4_ACCEL_DSPDIR");
        if (e && *e) snprintf(dspdir, sizeof(dspdir), "%s", e);
        else snprintf(dspdir, sizeof(dspdir), "%s/dsp", npudir);
        e = getenv("ADSP_LIBRARY_PATH");
        if (e && *e) snprintf(dsp_env, sizeof(dsp_env), "%s:%s", dspdir, e);
        else snprintf(dsp_env, sizeof(dsp_env), "%s", dspdir);
        setenv("ADSP_LIBRARY_PATH", dsp_env, 1);
        e = getenv("Q4_ACCEL_LIBDIR");
        if (e && *e) snprintf(libdir, sizeof(libdir), "%s", e);
        else snprintf(libdir, sizeof(libdir), "%s/lib", npudir);
        e = getenv("LD_LIBRARY_PATH");
        if (e && *e) snprintf(lib_env, sizeof(lib_env), "%s:%s", libdir, e);
        else snprintf(lib_env, sizeof(lib_env), "%s", libdir);
        setenv("LD_LIBRARY_PATH", lib_env, 1);
    }
    char htplib[512], syslib[512], rpclib[512], default_rpc[512];
    snprintf(htplib, sizeof(htplib), "%s/lib/libQnnHtp.so", npudir);
    snprintf(syslib, sizeof(syslib), "%s/lib/libQnnSystem.so", npudir);
    snprintf(default_rpc, sizeof(default_rpc), "%s/lib/libcdsprpc.so", npudir);
    g_ms.lib_htp = dlopen(htplib, RTLD_NOW | RTLD_LOCAL);
    if (!g_ms.lib_htp) { fprintf(stderr, "moe_npu_stream: dlopen %s failed: %s\n", htplib, dlerror()); goto fail; }
    typedef uint64_t (*get_providers_fn)(const void ***, uint32_t *);
    get_providers_fn get_prov = (get_providers_fn)dlsym(g_ms.lib_htp, "QnnInterface_getProviders");
    const void **provs = NULL; uint32_t nprov = 0;
    if (!get_prov || get_prov(&provs, &nprov) != 0 || !provs || nprov == 0 || !provs[0]) {
        fprintf(stderr, "moe_npu_stream: QnnInterface_getProviders failed\n"); goto fail;
    }
    g_ms.backend_create = load_ptr(provs[0], Q4_QNN_IFACE_OFF_backendCreate);
    g_ms.device_create = load_ptr(provs[0], Q4_QNN_IFACE_OFF_deviceCreate);
    g_ms.context_from_bin = load_ptr(provs[0], Q4_QNN_IFACE_OFF_contextCreateFromBinary);
    g_ms.context_free = load_ptr(provs[0], Q4_QNN_IFACE_OFF_contextFree);
    g_ms.graph_retrieve = load_ptr(provs[0], Q4_QNN_IFACE_OFF_graphRetrieve);
    g_ms.graph_execute = load_ptr(provs[0], Q4_QNN_IFACE_OFF_graphExecute);
    g_ms.mem_register = load_ptr(provs[0], MOE_QNN_IFACE_OFF_memRegister);
    g_ms.context_get_property = load_ptr(provs[0], MOE_QNN_IFACE_OFF_contextGetProperty);
    g_ms.context_finalize = load_ptr(provs[0], MOE_QNN_IFACE_OFF_contextFinalize);
    if (!g_ms.backend_create || !g_ms.device_create || !g_ms.context_from_bin ||
        !g_ms.context_free || !g_ms.graph_retrieve || !g_ms.graph_execute ||
        !g_ms.mem_register || !g_ms.context_get_property || !g_ms.context_finalize) {
        fprintf(stderr, "moe_npu_stream: missing QNN interface function pointer\n"); goto fail;
    }
    g_ms.lib_sys = dlopen(syslib, RTLD_NOW | RTLD_LOCAL);
    if (!g_ms.lib_sys) { fprintf(stderr, "moe_npu_stream: dlopen %s failed: %s\n", syslib, dlerror()); goto fail; }
    get_providers_fn get_sys = (get_providers_fn)dlsym(g_ms.lib_sys, "QnnSystemInterface_getProviders");
    const void **sprovs = NULL; uint32_t nsprov = 0;
    if (!get_sys || get_sys(&sprovs, &nsprov) != 0 || !sprovs || nsprov == 0 || !sprovs[0]) {
        fprintf(stderr, "moe_npu_stream: QnnSystemInterface_getProviders failed\n"); goto fail;
    }
    g_ms.sys_ctx_create = load_ptr(sprovs[0], Q4_QNN_SYSIFACE_OFF_systemContextCreate);
    g_ms.sys_binary_info = load_ptr(sprovs[0], Q4_QNN_SYSIFACE_OFF_systemContextGetBinaryInfo);
    if (!g_ms.sys_ctx_create || !g_ms.sys_binary_info) {
        fprintf(stderr, "moe_npu_stream: missing QNN system function pointer\n"); goto fail;
    }
    g_ms.lib_rpc = dlopen(default_rpc, RTLD_NOW | RTLD_LOCAL);
    if (!g_ms.lib_rpc) g_ms.lib_rpc = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!g_ms.lib_rpc) { fprintf(stderr, "moe_npu_stream: dlopen libcdsprpc.so failed: %s\n", dlerror()); goto fail; }
    g_ms.rpcmem_alloc = (moe_rpcmem_alloc_fn)dlsym(g_ms.lib_rpc, "rpcmem_alloc");
    g_ms.rpcmem_to_fd = (moe_rpcmem_to_fd_fn)dlsym(g_ms.lib_rpc, "rpcmem_to_fd");
    g_ms.rpcmem_free = (moe_rpcmem_free_fn)dlsym(g_ms.lib_rpc, "rpcmem_free");
    if (!g_ms.rpcmem_alloc || !g_ms.rpcmem_to_fd || !g_ms.rpcmem_free) {
        fprintf(stderr, "moe_npu_stream: missing rpcmem symbols\n"); goto fail;
    }
    qnn_sys_ctx_create_fn sys_create = (qnn_sys_ctx_create_fn)g_ms.sys_ctx_create;
    qnn_backend_create_fn backend_create = (qnn_backend_create_fn)g_ms.backend_create;
    qnn_device_create_fn device_create = (qnn_device_create_fn)g_ms.device_create;
    if (sys_create(&g_ms.sysctx) != 0 || !g_ms.sysctx) {
        fprintf(stderr, "moe_npu_stream: systemContextCreate failed\n"); goto fail;
    }
    if (backend_create(NULL, NULL, &g_ms.backend) != 0 || !g_ms.backend) {
        fprintf(stderr, "moe_npu_stream: backendCreate failed\n"); goto fail;
    }
    if (device_create(NULL, NULL, &g_ms.device) != 0 || !g_ms.device) {
        fprintf(stderr, "moe_npu_stream: deviceCreate failed\n"); goto fail;
    }
    g_ms.state = 1;
    return 0;
fail:
    g_ms.state = -1;
    return -1;
}

typedef struct {
    void *ctx, *graph, *wm, *wptr;
    uint64_t wsize;
    uint64_t in_t[Q4_QNN_TENSOR_SIZE / 8];
    uint64_t out_t[Q4_QNN_TENSOR_SIZE / 8];
    uint32_t dims_in[8], dims_out[8];
    size_t n_in, n_out, bg;
    float in_scale, out_scale;
    int32_t in_off, out_off;
} MoeCtx;

static void moe_ctx_free(MoeCtx *c) {
    if (c->ctx) {
        moe_ctx_free_fn cf = (moe_ctx_free_fn)g_ms.context_free;
        cf(c->ctx, NULL);
    }
    if (c->wptr && g_ms.rpcmem_free) g_ms.rpcmem_free(c->wptr);
    memset(c, 0, sizeof(*c));
}

static int moe_ctx_peek_io(uint64_t il, float *scale, int32_t *off) {
    if (il < 40u && g_ms.blk_io_ready[il]) {
        *scale = g_ms.blk_in_scale[il];
        *off = g_ms.blk_in_off[il];
        return 0;
    }
    char path[640];
    const char *dir = getenv("Q4_MOE_NPU_CTX_DIR");
    if (!dir || !*dir) dir = MOE40_CTX_DIR_DEFAULT;
    snprintf(path, sizeof(path), "%s/blk%llu.htp.bin", dir, (unsigned long long)il);
    size_t bsz = 0;
    uint8_t *bin = accel_read_file(path, &bsz);
    if (!bin) return -1;
    const void *info = NULL; uint64_t info_size = 0;
    qnn_sys_binary_info_fn sys_info = (qnn_sys_binary_info_fn)g_ms.sys_binary_info;
    int rc = -1;
    if (sys_info(g_ms.sysctx, bin, (uint64_t)bsz, &info, &info_size) != 0 || !info) goto done;
    uint32_t info_ver = rd_u32(info, Q4_QNN_BININFO_OFF_VERSION);
    size_t off_num_graphs, off_graphs;
    if (info_ver == 1u) { off_num_graphs = Q4_QNN_BININFO_V1_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V1_OFF_graphs; }
    else if (info_ver == 2u) { off_num_graphs = Q4_QNN_BININFO_V2_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V2_OFF_graphs; }
    else { off_num_graphs = Q4_QNN_BININFO_V3_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V3_OFF_graphs; }
    if (rd_u32(info, off_num_graphs) < 1u) goto done;
    const uint8_t *ginfo = NULL;
    memcpy(&ginfo, (const uint8_t *)info + off_graphs, sizeof(ginfo));
    if (!ginfo || rd_u32(ginfo, Q4_QNN_GRAPHINFO_V1_OFF_NUM_IN) < 1u) goto done;
    const uint8_t *in_meta = NULL;
    memcpy(&in_meta, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_INPUTS, sizeof(in_meta));
    if (!in_meta) goto done;
    uint64_t in_t[Q4_QNN_TENSOR_SIZE / 8];
    memcpy(in_t, in_meta, Q4_QNN_TENSOR_SIZE);
    if (rd_u32(in_t, Q4_QNN_TENSOR_OFF_VERSION) != Q4_QNN_TENSOR_VERSION_2 ||
        rd_u32(in_t, Q4_QNN_TV2_OFF_dataType) != Q4_QNN_DATATYPE_UFIXED_POINT_16 ||
        rd_u32(in_t, Q4_QNN_TV2_OFF_QUANT_ENC) != Q4_QNN_QUANT_ENCODING_SCALE_OFFSET) goto done;
    *scale = rd_f32(in_t, Q4_QNN_TV2_OFF_QUANT_SCALE);
    *off = rd_i32(in_t, Q4_QNN_TV2_OFF_QUANT_OFFSET);
    if (il < 40u) {
        g_ms.blk_in_scale[il] = *scale;
        g_ms.blk_in_off[il] = *off;
        g_ms.blk_io_ready[il] = 1;
    }
    rc = 0;
done:
    free(bin);
    return rc;
}

int q4_accel_moe_stream_prepare(uint64_t il, uint64_t B, uint64_t cols) {
    if (!moe_stream_enabled() || il >= 40u || cols != MOE_D || B == 0u || B > 65535u) return 0;
    if (g_ms.state == 0) {
        if (moe_stream_init() != 0) return 0;
    }
    if (g_ms.state != 1) return 0;
    float scale = 0.0f;
    int32_t off = 0;
    if (moe_ctx_peek_io(il, &scale, &off) != 0 || scale == 0.0f) return 0;
    if (!g_ms.qx || g_ms.qx_cap < B) {
        uint16_t *nq = (uint16_t *)realloc(g_ms.qx, (size_t)B * MOE_D * sizeof(uint16_t));
        if (!nq) return 0;
        g_ms.qx = nq;
        g_ms.qx_cap = B;
    }
    g_ms.qx_B = B;
    g_ms.qx_il = il;
    g_ms.qx_in_scale = scale;
    g_ms.qx_in_off = off;
    g_ms.qx_active = 1;
    return 1;
}

void q4_accel_moe_stream_quant_row(uint64_t t, const float *row) {
    if (!g_ms.qx_active || !row || !g_ms.qx || t >= g_ms.qx_B) return;
    uint16_t *qt = g_ms.qx + t * MOE_D;
    for (size_t i = 0; i < MOE_D; ++i) {
        double q = (double)row[i] / (double)g_ms.qx_in_scale - (double)g_ms.qx_in_off;
        long r = (long)(q >= 0.0 ? q + 0.5 : q - 0.5);
        if (r < 0) r = 0;
        if (r > 65535) r = 65535;
        qt[i] = (uint16_t)r;
    }
}

static int moe_ctx_load(MoeCtx *c, uint64_t il) {
    memset(c, 0, sizeof(*c));
    char path[640];
    const char *dir = getenv("Q4_MOE_NPU_CTX_DIR");
    if (!dir || !*dir) dir = MOE40_CTX_DIR_DEFAULT;
    snprintf(path, sizeof(path), "%s/blk%llu.htp.bin", dir, (unsigned long long)il);
    size_t bsz = 0;
    uint8_t *bin = accel_read_file(path, &bsz);
    if (!bin) { fprintf(stderr, "moe_npu_stream: cannot read context %s\n", path); return -1; }
    const void *info = NULL; uint64_t info_size = 0;
    qnn_sys_binary_info_fn sys_info = (qnn_sys_binary_info_fn)g_ms.sys_binary_info;
    if (sys_info(g_ms.sysctx, bin, (uint64_t)bsz, &info, &info_size) != 0 || !info) {
        fprintf(stderr, "moe_npu_stream: getBinaryInfo failed %s\n", path); goto fail;
    }
    uint32_t info_ver = rd_u32(info, Q4_QNN_BININFO_OFF_VERSION);
    size_t off_num_graphs, off_graphs;
    if (info_ver == 1u) { off_num_graphs = Q4_QNN_BININFO_V1_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V1_OFF_graphs; }
    else if (info_ver == 2u) { off_num_graphs = Q4_QNN_BININFO_V2_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V2_OFF_graphs; }
    else { off_num_graphs = Q4_QNN_BININFO_V3_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V3_OFF_graphs; }
    uint32_t ngraphs = rd_u32(info, off_num_graphs);
    const uint8_t *ginfo = NULL;
    memcpy(&ginfo, (const uint8_t *)info + off_graphs, sizeof(ginfo));
    if (ngraphs < 1u || !ginfo) { fprintf(stderr, "moe_npu_stream: no graphs %s\n", path); goto fail; }
    const char *graph_name = NULL;
    memcpy(&graph_name, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_NAME, sizeof(graph_name));
    uint32_t num_in = rd_u32(ginfo, Q4_QNN_GRAPHINFO_V1_OFF_NUM_IN);
    uint32_t num_out = rd_u32(ginfo, Q4_QNN_GRAPHINFO_V1_OFF_NUM_OUT);
    const uint8_t *in_meta = NULL; const uint8_t *out_meta = NULL;
    memcpy(&in_meta, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_INPUTS, sizeof(in_meta));
    memcpy(&out_meta, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_OUTPUTS, sizeof(out_meta));
    if (num_in < 1u || num_out < 1u || !in_meta || !out_meta || !graph_name) {
        fprintf(stderr, "moe_npu_stream: bad graph metadata %s\n", path); goto fail;
    }
    char gname[256];
    snprintf(gname, sizeof(gname), "%s", graph_name);
    memcpy(c->in_t, in_meta, Q4_QNN_TENSOR_SIZE);
    memcpy(c->out_t, out_meta, Q4_QNN_TENSOR_SIZE);
    if (rd_u32(c->in_t, Q4_QNN_TENSOR_OFF_VERSION) != Q4_QNN_TENSOR_VERSION_2 ||
        rd_u32(c->out_t, Q4_QNN_TENSOR_OFF_VERSION) != Q4_QNN_TENSOR_VERSION_2 ||
        rd_u32(c->in_t, Q4_QNN_TV2_OFF_dataType) != Q4_QNN_DATATYPE_UFIXED_POINT_16 ||
        rd_u32(c->out_t, Q4_QNN_TV2_OFF_dataType) != Q4_QNN_DATATYPE_UFIXED_POINT_16 ||
        rd_u32(c->in_t, Q4_QNN_TV2_OFF_QUANT_ENC) != Q4_QNN_QUANT_ENCODING_SCALE_OFFSET ||
        rd_u32(c->out_t, Q4_QNN_TV2_OFF_QUANT_ENC) != Q4_QNN_QUANT_ENCODING_SCALE_OFFSET) {
        fprintf(stderr, "moe_npu_stream: unsupported tensor metadata %s\n", path); goto fail;
    }
    c->n_in = tensor_elems(c->in_t);
    c->n_out = tensor_elems(c->out_t);
    if (c->n_in != c->n_out || c->n_in == 0u || c->n_in % MOE_D != 0u) {
        fprintf(stderr, "moe_npu_stream: bad shape n_in=%zu n_out=%zu %s\n", c->n_in, c->n_out, path); goto fail;
    }
    c->bg = c->n_in / MOE_D;
    c->in_scale = rd_f32(c->in_t, Q4_QNN_TV2_OFF_QUANT_SCALE);
    c->in_off = rd_i32(c->in_t, Q4_QNN_TV2_OFF_QUANT_OFFSET);
    c->out_scale = rd_f32(c->out_t, Q4_QNN_TV2_OFF_QUANT_SCALE);
    c->out_off = rd_i32(c->out_t, Q4_QNN_TV2_OFF_QUANT_OFFSET);
    // Keep local copies of the dimensions arrays: the metadata pointers point
    // into the context binary buffer, which is freed after context creation.
    uint32_t *dip = NULL, *dop = NULL;
    memcpy(&dip, (const uint8_t *)c->in_t + Q4_QNN_TV2_OFF_dimensions, sizeof(dip));
    memcpy(&dop, (const uint8_t *)c->out_t + Q4_QNN_TV2_OFF_dimensions, sizeof(dop));
    uint32_t rin = rd_u32(c->in_t, Q4_QNN_TV2_OFF_rank);
    uint32_t rout = rd_u32(c->out_t, Q4_QNN_TV2_OFF_rank);
    if (rin > 8u) rin = 8u;
    if (rout > 8u) rout = 8u;
    if (dip) memcpy(c->dims_in, dip, rin * sizeof(uint32_t));
    if (dop) memcpy(c->dims_out, dop, rout * sizeof(uint32_t));
    wr_ptr(c->in_t, Q4_QNN_TV2_OFF_dimensions, c->dims_in);
    wr_ptr(c->out_t, Q4_QNN_TV2_OFF_dimensions, c->dims_out);

    uint8_t cfg[16];
    memset(cfg, 0, sizeof(cfg));
    wr_u32(cfg, 0, MOE_QNN_CFG_DEFER_GRAPH);
    wr_u32(cfg, 8, 1u);
    const void *cfgs[2] = { cfg, NULL };
    qnn_ctx_from_bin_fn ctx_from_bin = (qnn_ctx_from_bin_fn)g_ms.context_from_bin;
    if (ctx_from_bin(g_ms.backend, g_ms.device, cfgs, bin, (uint64_t)bsz, &c->ctx, NULL) != 0 || !c->ctx) {
        fprintf(stderr, "moe_npu_stream: contextCreateFromBinary failed %s\n", path); goto fail;
    }
    uint8_t cprop[16], wprop[16];
    memset(cprop, 0, sizeof(cprop));
    memset(wprop, 0, sizeof(wprop));
    wr_u32(cprop, 0, MOE_QNN_PROP_OPTION_CUSTOM);
    wr_ptr(cprop, 8, wprop);
    wr_u32(wprop, 0, MOE_QNN_HTP_PROP_WEIGHTS);
    void *cprops[2] = { cprop, NULL };
    moe_ctx_props_fn getprop = (moe_ctx_props_fn)g_ms.context_get_property;
    if (getprop(c->ctx, cprops) != 0) {
        fprintf(stderr, "moe_npu_stream: contextGetProperty failed %s\n", path); goto fail;
    }
    c->wsize = rd_u64(wprop, 8);
    if (c->wsize < 1048576u) {
        fprintf(stderr, "moe_npu_stream: bad weights buffer size %llu %s\n",
                (unsigned long long)c->wsize, path); goto fail;
    }
    c->wptr = g_ms.rpcmem_alloc(25, 1, (int)c->wsize);
    int wfd = c->wptr ? g_ms.rpcmem_to_fd(c->wptr) : -1;
    if (!c->wptr || wfd < 0) {
        fprintf(stderr, "moe_npu_stream: rpcmem alloc failed size=%llu %s\n",
                (unsigned long long)c->wsize, path); goto fail;
    }
    uint8_t md[48], hd[32];
    memset(md, 0, sizeof(md));
    memset(hd, 0, sizeof(hd));
    wr_u32(hd, 0, MOE_QNN_HTP_MEM_WEIGHTS);
    memcpy(hd + 8, &c->wsize, sizeof(c->wsize));
    wr_u32(hd, 16, (uint32_t)wfd);
    wr_u32(md, 28, MOE_QNN_MEM_TYPE_CUSTOM);
    wr_ptr(md, 32, hd);
    moe_mem_register_fn reg = (moe_mem_register_fn)g_ms.mem_register;
    if (reg(c->ctx, md, 1u, &c->wm) != 0) {
        fprintf(stderr, "moe_npu_stream: memRegister failed %s\n", path); goto fail;
    }
    moe_ctx_finalize_fn fin = (moe_ctx_finalize_fn)g_ms.context_finalize;
    if (fin(c->ctx, NULL) != 0) {
        fprintf(stderr, "moe_npu_stream: contextFinalize failed %s\n", path); goto fail;
    }
    qnn_graph_retrieve_fn graph_retrieve = (qnn_graph_retrieve_fn)g_ms.graph_retrieve;
    if (graph_retrieve(c->ctx, gname, &c->graph) != 0 || !c->graph) {
        fprintf(stderr, "moe_npu_stream: graphRetrieve failed %s graph=%s\n", path, gname); goto fail;
    }
    memset(c->wptr, 0, (size_t)c->wsize);
    free(bin);
    return 0;
fail:
    free(bin);
    moe_ctx_free(c);
    return -1;
}

typedef struct {
    int eidx;       // selected-expert index (0..nexp-1)
    int slot;       // weights buffer/context slot holding this expert
    int is_first, is_last;
    int ntok;
    const uint16_t *toks;
    const float *wg;
} MoePass;

#define MOE_QDEPTH 4
#define MOE_READ_CHUNK 3207168ULL
#define MOE_QBUF_STRIDE 3211264ULL

#define MOE_READERS 2
#define MOE_RING_MAX 8
#define MOE_RING_DEFAULT 4

typedef struct {
    int fd;
    uint64_t P;
    uint64_t offs[256];
    char dpath[640];
    int eorder[256];
    int all_order[256];
    int route_idx[256];
    int rslot[256];
    int nall, half;
    int nexp, npass;
    MoePass *passes;
    MoeCtx *ctx[2];
    const uint16_t *qx;
    uint16_t *iq[2];
    uint16_t *oq[2];
    float *acc;
    uint64_t B;
    size_t bg;
    float out_scale;
    int32_t out_off;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int ring_depth;
    // Four readers, one per lane q = expert_index % 4 of the offset-sorted
    // routed list. Each reader owns a private ring of ring_depth payload
    // buffers; lready is seq+1 per private slot; lcons counts copy-consumed
    // payloads per lane. Two copy workers own ctx[0] and ctx[1] and consume
    // even and odd expert indices, so contexts alternate on every expert.
    uint8_t *lqbuf[MOE_READERS * 2];
    uint64_t lshift[MOE_READERS * 2][MOE_RING_MAX];
    int lready[MOE_READERS * 2][MOE_RING_MAX];
    int lcons[MOE_READERS * 2];
    int readers_active;
    int qdone;
    // Each copy worker writes into ctx[s].wptr only when ctx_state[s] is
    // FREE, then marks it READY. The main thread marks BUSY when the first
    // pass executes; graphExecute clears FREE after the last pass.
    int ctx_state[2];      // 0 FREE, 1 READY, 2 BUSY
    int ctx_ready_ridx[2]; // route index + 1 of payload in ctx[s]
    int copy_done[2];
    int acc_free[2];
    int acc_ready[2];  // k+1 when oq[s] holds pass k
    int stop, err;
    double acc_ms, pread_ms, memcpy_ms;
    double rd_start[MOE_READERS * 2], rd_end[MOE_READERS * 2];
    double rd_qwait_ms, copy_wait_rd_ms, copy_wait_ctx_ms;
    double wait_copy_ms, wait_exec_ms, submit_ms;
    pthread_t exec_th;
    int exec_post, exec_done, exec_rc, exec_s, exec_slot, exec_k, exec_last, exec_stop;
    MoeCtx *exec_ctx;
    uint16_t *exec_iq, *exec_oq;
    double exec_ms_acc;
    uint64_t exec_calls;
} MoeRun;

typedef struct {
    MoeRun *o;
    int slot;
} MoeCopyArg;

typedef struct {
    MoeRun *o;
    int reader;
} MoeReaderArg;

// Reader q owns lane q = expert_index % 4 of the offset-sorted routed list.
// It waits only for its own private ring slot (backpressure from the copy
// workers), preads O_DIRECT into that slot, and signals ready. Four readers
// keep four reads in flight in aggregate sequential order, matching the
// readbench, and copy/execute never hold its locks.
static void *moe_reader_main(void *arg) {
    MoeReaderArg *ra = (MoeReaderArg *)arg;
    MoeRun *o = ra->o;
    int q = ra->reader;
    int odirect = 1;
    int fd = open(o->dpath, O_RDONLY | O_DIRECT);
    if (fd < 0) { odirect = 0; fd = open(o->dpath, O_RDONLY); }
    if (fd < 0) {
        pthread_mutex_lock(&o->mu);
        o->err = 1;
        o->stop = 1;
        pthread_cond_broadcast(&o->cv);
        pthread_mutex_unlock(&o->mu);
        return NULL;
    }
#if defined(__linux__)
    posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    double qwait_ns = 0.0, pread_ns = 0.0;
    pthread_mutex_lock(&o->mu);
    double tstart = accel_now_ns();
    if (o->rd_start[q] == 0.0 || tstart < o->rd_start[q]) o->rd_start[q] = tstart;
    pthread_mutex_unlock(&o->mu);
    int ne = o->nexp;
    int nseq = ne > q ? ((ne - 1 - q) / (MOE_READERS * 2) + 1) : 0;
    for (int seq = 0; seq < nseq; ++seq) {
        pthread_mutex_lock(&o->mu);
        double w0 = accel_now_ns();
        while (seq - o->lcons[q] >= o->ring_depth && !o->stop && !o->err)
            pthread_cond_wait(&o->cv, &o->mu);
        qwait_ns += accel_now_ns() - w0;
        if (o->stop || o->err) {
            pthread_mutex_unlock(&o->mu);
            break;
        }
        pthread_mutex_unlock(&o->mu);
        int m = q + (MOE_READERS * 2) * seq;
        int e = o->eorder[m];
        uint64_t off = o->offs[e];
        int ri = seq % o->ring_depth;
        uint8_t *dst = o->lqbuf[q] + (size_t)ri * (size_t)MOE_QBUF_STRIDE;
        double a = accel_now_ns();
        off_t pos = (off_t)(MOE_DENSE_HDR + off);
        size_t shift = 0, rdlen = (size_t)o->P;
        off_t rpos = pos;
        if (odirect) {
            rpos = pos & ~(off_t)4095;
            shift = (size_t)(pos - rpos);
            rdlen = (shift + (size_t)o->P + 4095u) & ~(size_t)4095u;
        }
        size_t done = 0;
        if (odirect) {
            ssize_t got = pread(fd, dst, rdlen, rpos);
            if (got > 0) done = (size_t)got;
        } else {
            while (done < (size_t)o->P) {
                ssize_t got = pread(fd, dst + done, (size_t)o->P - done, pos + (off_t)done);
                if (got <= 0) break;
                done += (size_t)got;
            }
            shift = 0;
            rdlen = (size_t)o->P;
        }
        pread_ns += accel_now_ns() - a;
        if (done != rdlen) {
            fprintf(stderr, "moe_npu_stream: dense read failed blk expert=%d off=%llu done=%zu P=%llu\n",
                    e, (unsigned long long)off, done, (unsigned long long)o->P);
            pthread_mutex_lock(&o->mu);
            o->err = 1;
            o->stop = 1;
            pthread_cond_broadcast(&o->cv);
            pthread_mutex_unlock(&o->mu);
            break;
        }
        pthread_mutex_lock(&o->mu);
        o->lshift[q][ri] = (uint64_t)shift;
        o->lready[q][ri] = seq + 1;
        pthread_cond_broadcast(&o->cv);
        pthread_mutex_unlock(&o->mu);
    }
    pthread_mutex_lock(&o->mu);
    o->rd_qwait_ms += qwait_ns / 1e6;
    o->pread_ms += pread_ns / 1e6;
    double tend = accel_now_ns();
    if (tend > o->rd_end[q]) o->rd_end[q] = tend;
    o->readers_active--;
    if (o->readers_active <= 0) o->qdone = 1;
    pthread_cond_broadcast(&o->cv);
    pthread_mutex_unlock(&o->mu);
    close(fd);
    return NULL;
}

// One copy worker per context. Worker s consumes routed expert indices
// eidx = s, s+2, ... from the offset-sorted list. Expert eidx lives in lane
// q = eidx % 4 at sequence seq = eidx / 4 of that lane's private ring. The
// worker waits for the payload and for ctx[s] FREE, copies into ctx[s].wptr,
// frees the reader slot, and marks ctx[s] READY. Contexts therefore alternate
// on every expert, and copying for one context overlaps execute on the other.
static void *moe_copy_main(void *arg) {
    MoeCopyArg *ca = (MoeCopyArg *)arg;
    MoeRun *o = ca->o;
    int s = ca->slot;
    double wait_rd_ns = 0.0, wait_ctx_ns = 0.0, mc_ns = 0.0;
    for (int eidx = s; eidx < o->nexp; eidx += 2) {
        int q = eidx % (MOE_READERS * 2);
        int seq = eidx / (MOE_READERS * 2);
        int ri = seq % o->ring_depth;
        pthread_mutex_lock(&o->mu);
        double w0 = accel_now_ns();
        while (o->lready[q][ri] != seq + 1 && !o->stop && !o->err)
            pthread_cond_wait(&o->cv, &o->mu);
        wait_rd_ns += accel_now_ns() - w0;
        if (o->stop || o->err) {
            pthread_mutex_unlock(&o->mu);
            break;
        }
        w0 = accel_now_ns();
        while (o->ctx_state[s] != 0 && !o->stop && !o->err)
            pthread_cond_wait(&o->cv, &o->mu);
        wait_ctx_ns += accel_now_ns() - w0;
        if (o->stop || o->err) {
            pthread_mutex_unlock(&o->mu);
            break;
        }
        uint64_t shift = o->lshift[q][ri];
        pthread_mutex_unlock(&o->mu);
        double c0 = accel_now_ns();
        memcpy(o->ctx[s]->wptr, o->lqbuf[q] + (size_t)ri * (size_t)MOE_QBUF_STRIDE + (size_t)shift, (size_t)o->P);
        mc_ns += accel_now_ns() - c0;
        pthread_mutex_lock(&o->mu);
        o->lcons[q]++;
        o->lready[q][ri] = 0;
        o->ctx_ready_ridx[s] = eidx + 1;
        o->ctx_state[s] = 1;
        o->copy_done[s] = eidx + 1;
        pthread_cond_broadcast(&o->cv);
        pthread_mutex_unlock(&o->mu);
    }
    pthread_mutex_lock(&o->mu);
    o->copy_wait_rd_ms += wait_rd_ns / 1e6;
    o->copy_wait_ctx_ms += wait_ctx_ns / 1e6;
    o->memcpy_ms += mc_ns / 1e6;
    pthread_cond_broadcast(&o->cv);
    pthread_mutex_unlock(&o->mu);
    return NULL;
}

static void *moe_exec_main(void *arg) {
    MoeRun *o = (MoeRun *)arg;
    qnn_graph_execute_fn graph_execute = (qnn_graph_execute_fn)g_ms.graph_execute;
    for (;;) {
        pthread_mutex_lock(&o->mu);
        while (!o->exec_post && !o->exec_stop)
            pthread_cond_wait(&o->cv, &o->mu);
        if (o->exec_stop && !o->exec_post) {
            pthread_mutex_unlock(&o->mu);
            break;
        }
        MoeCtx *c = o->exec_ctx;
        uint16_t *ib = o->exec_iq;
        uint16_t *ob = o->exec_oq;
        int es = o->exec_s;
        int eslot = o->exec_slot;
        int ek = o->exec_k;
        int elast = o->exec_last;
        o->exec_post = 0;
        pthread_mutex_unlock(&o->mu);
        wr_u32(c->in_t, Q4_QNN_TV2_OFF_type, Q4_QNN_TENSOR_TYPE_APP_WRITE);
        wr_u32(c->in_t, Q4_QNN_TV2_OFF_memType, Q4_QNN_TENSORMEMTYPE_RAW);
        wr_ptr(c->in_t, Q4_QNN_TV2_OFF_BUF_DATA, ib);
        wr_u32(c->in_t, Q4_QNN_TV2_OFF_BUF_SIZE, (uint32_t)(o->bg * MOE_D * 2u));
        wr_u32(c->out_t, Q4_QNN_TV2_OFF_type, Q4_QNN_TENSOR_TYPE_APP_READ);
        wr_u32(c->out_t, Q4_QNN_TV2_OFF_memType, Q4_QNN_TENSORMEMTYPE_RAW);
        wr_ptr(c->out_t, Q4_QNN_TV2_OFF_BUF_DATA, ob);
        wr_u32(c->out_t, Q4_QNN_TV2_OFF_BUF_SIZE, (uint32_t)(o->bg * MOE_D * 2u));
        double e0 = accel_now_ns();
        uint64_t rc = graph_execute(c->graph, c->in_t, 1u, c->out_t, 1u, NULL, NULL);
        double e1 = accel_now_ns();
        pthread_mutex_lock(&o->mu);
        if (rc == 0) {
            o->exec_ms_acc += (e1 - e0) / 1e6;
            o->exec_calls++;
            o->acc_ready[es] = ek + 1;
            if (elast) o->ctx_state[eslot] = 0; // FREE for the next copy
        } else {
            o->exec_rc = (int)rc;
            o->err = 1;
            o->stop = 1;
        }
        o->exec_done = 1;
        pthread_cond_broadcast(&o->cv);
        pthread_mutex_unlock(&o->mu);
    }
    return NULL;
}

static void *moe_acc_main(void *arg) {
    MoeRun *o = (MoeRun *)arg;
    for (int k = 0; k < o->npass; ++k) {
        int s = k & 1;
        pthread_mutex_lock(&o->mu);
        while (o->acc_ready[s] != k + 1 && !o->stop && !o->err)
            pthread_cond_wait(&o->cv, &o->mu);
        if (o->stop || o->err || o->acc_ready[s] != k + 1) {
            pthread_mutex_unlock(&o->mu);
            break;
        }
        pthread_mutex_unlock(&o->mu);
        double a = accel_now_ns();
        const MoePass *p = &o->passes[k];
        const uint16_t *yq = o->oq[s];
        for (int ss = 0; ss < p->ntok; ++ss) {
            uint64_t t = p->toks[ss];
            float g = p->wg[ss];
            float *ot = o->acc + t * MOE_D;
            const uint16_t *yr = yq + (size_t)ss * MOE_D;
            for (size_t i = 0; i < MOE_D; ++i)
                ot[i] += g * (((float)yr[i] + (float)o->out_off) * o->out_scale);
        }
        double b = accel_now_ns();
        pthread_mutex_lock(&o->mu);
        o->acc_ms += (b - a) / 1e6;
        o->acc_ready[s] = 0;
        o->acc_free[s] = 1;
        pthread_cond_broadcast(&o->cv);
        pthread_mutex_unlock(&o->mu);
    }
    return NULL;
}

static int moe_stream_block(uint64_t il, const float *x, uint64_t B,
                            const uint16_t *ids, const float *gw, float *out) {
    double t0 = accel_now_ns();
    char path[640];
    const char *ddir = getenv("Q4_MOE_NPU_DATA_DIR");
    if (!ddir || !*ddir) ddir = MOE40_DATA_DIR_DEFAULT;
    snprintf(path, sizeof(path), "%s/l11_blk%llu_dense.bin", ddir, (unsigned long long)il);
    int fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "moe_npu_stream: cannot open %s\n", path); return -1; }
    uint8_t hdr[MOE_DENSE_HDR];
    if (pread(fd, hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr) || memcmp(hdr, "DENSE1", 6) != 0) {
        fprintf(stderr, "moe_npu_stream: not a DENSE1 file %s\n", path);
        close(fd);
        return -1;
    }
    uint64_t P = 0;
    memcpy(&P, hdr + MOE_DENSE_P_OFF, sizeof(P));
    uint64_t offs[256];
    memcpy(offs, hdr + MOE_DENSE_OFFS_OFF, sizeof(offs));
    off_t fsize = lseek(fd, 0, SEEK_END);
    if (P == 0 || fsize < (off_t)MOE_DENSE_HDR || (uint64_t)fsize < (uint64_t)MOE_DENSE_HDR + P) {
        fprintf(stderr, "moe_npu_stream: bad dense header P=%llu size=%lld %s\n",
                (unsigned long long)P, (long long)fsize, path);
        close(fd);
        return -1;
    }

    uint64_t eoff[257];
    memset(eoff, 0, sizeof(eoff));
    for (uint64_t i = 0; i < B * MOE_TOPK; ++i) eoff[ids[i] + 1u]++;
    for (uint64_t e = 0; e < 256u; ++e) eoff[e + 1u] += eoff[e];
    int eorder[256];
    int selcnt = 0;
    for (uint64_t e = 0; e < 256u; ++e) {
        if (eoff[e + 1u] == eoff[e]) continue;
        if (offs[e] == ~(uint64_t)0 || offs[e] > (uint64_t)fsize ||
            P > (uint64_t)fsize - MOE_DENSE_HDR - offs[e]) {
            fprintf(stderr, "moe_npu_stream: blk=%llu routed expert=%llu missing from dense file; CPU fallback\n",
                    (unsigned long long)il, (unsigned long long)e);
            close(fd);
            return -1;
        }
        selcnt++;
    }
    // Sort all payloads present in the dense file by offset. The routed
    // experts keep that offset order as the single execution list; four
    // readers take lanes q = index % 4 so their aggregate reads are sequential
    // like the readbench, and contexts alternate on index % 2.
    int all_order[256];
    int nall = 0;
    for (uint64_t e = 0; e < 256u; ++e) {
        if (offs[e] != ~(uint64_t)0 && offs[e] <= (uint64_t)fsize &&
            P <= (uint64_t)fsize - MOE_DENSE_HDR - offs[e])
            all_order[nall++] = (int)e;
    }
    for (int i = 1; i < nall; ++i) {
        int v = all_order[i];
        uint64_t vo = offs[v];
        int j = i - 1;
        while (j >= 0 && offs[all_order[j]] > vo) { all_order[j + 1] = all_order[j]; j--; }
        all_order[j + 1] = v;
    }
    int nexp = 0;
    for (int i = 0; i < nall; ++i) {
        int e = all_order[i];
        if (eoff[(uint64_t)e + 1u] == eoff[(uint64_t)e]) continue;
        eorder[nexp++] = e;
    }
    int route_idx[256];
    int rslot[256];
    for (int i = 0; i < 256; ++i) route_idx[i] = -1;
    for (int i = 0; i < nexp; ++i) {
        route_idx[eorder[i]] = i;
        rslot[i] = i & 1;
    }
    (void)selcnt;
    if (nexp == 0) {
        fprintf(stderr, "moe_npu_stream: blk=%llu no routed experts; CPU fallback\n", (unsigned long long)il);
        close(fd);
        return -1;
    }

    double s0 = accel_now_ns();
    MoeCtx ctx[2];
    memset(ctx, 0, sizeof(ctx));
    if (moe_ctx_load(&ctx[0], il) != 0 || moe_ctx_load(&ctx[1], il) != 0) {
        fprintf(stderr, "moe_npu_stream: blk=%llu context init failed; CPU fallback\n", (unsigned long long)il);
        moe_ctx_free(&ctx[0]);
        moe_ctx_free(&ctx[1]);
        close(fd);
        return -1;
    }
    double setup_ms = (accel_now_ns() - s0) / 1e6;
    size_t bg = ctx[0].bg;
    if (ctx[1].bg != bg || ctx[0].n_in != ctx[1].n_in ||
        ctx[0].wsize < P || ctx[1].wsize < P) {
        fprintf(stderr, "moe_npu_stream: blk=%llu context shape/buffer mismatch; CPU fallback\n",
                (unsigned long long)il);
        moe_ctx_free(&ctx[0]);
        moe_ctx_free(&ctx[1]);
        close(fd);
        return -1;
    }

    uint16_t *etok = (uint16_t *)malloc((size_t)(B * MOE_TOPK) * sizeof(uint16_t));
    float *ew = (float *)malloc((size_t)(B * MOE_TOPK) * sizeof(float));
    int qx_owned = 0;
    uint16_t *qx = NULL;
    if (g_ms.qx_active && g_ms.qx && g_ms.qx_il == il && g_ms.qx_B == B) {
        qx = g_ms.qx;
    } else {
        qx = (uint16_t *)malloc((size_t)B * MOE_D * sizeof(uint16_t));
        qx_owned = 1;
    }
    uint16_t *iq[2] = { (uint16_t *)malloc(bg * MOE_D * sizeof(uint16_t)),
                        (uint16_t *)malloc(bg * MOE_D * sizeof(uint16_t)) };
    uint16_t *oq[2] = { (uint16_t *)malloc(bg * MOE_D * sizeof(uint16_t)),
                        (uint16_t *)malloc(bg * MOE_D * sizeof(uint16_t)) };
    float *acc = (float *)calloc((size_t)B * MOE_D, sizeof(float));
    MoePass *passes = NULL;
    if (!etok || !ew || !qx || !iq[0] || !iq[1] || !oq[0] || !oq[1] || !acc) {
        fprintf(stderr, "moe_npu_stream: alloc failed blk=%llu\n", (unsigned long long)il);
        goto fail_early;
    }
    {
        uint64_t epos[256];
        memset(epos, 0, sizeof(epos));
        for (uint64_t t = 0; t < B; ++t) {
            for (uint64_t k = 0; k < MOE_TOPK; ++k) {
                uint64_t e = ids[t * MOE_TOPK + k];
                uint64_t idx = eoff[e] + epos[e]++;
                etok[idx] = (uint16_t)t;
                ew[idx] = gw[t * MOE_TOPK + k];
            }
        }
    }
    if (qx_owned) {
        float in_scale = ctx[0].in_scale;
        int32_t in_off = ctx[0].in_off;
        for (uint64_t t = 0; t < B; ++t) {
            const float *xt = x + t * MOE_D;
            uint16_t *qt = qx + t * MOE_D;
            for (size_t i = 0; i < MOE_D; ++i) {
                double q = (double)xt[i] / (double)in_scale - (double)in_off;
                long r = (long)(q >= 0.0 ? q + 0.5 : q - 0.5);
                if (r < 0) r = 0;
                if (r > 65535) r = 65535;
                qt[i] = (uint16_t)r;
            }
        }
    }
    size_t cap = 0;
    for (int idx = 0; idx < nexp; ++idx) {
        uint64_t e = (uint64_t)eorder[idx];
        uint64_t cnt = eoff[e + 1u] - eoff[e];
        cap += (size_t)((cnt + bg - 1u) / bg);
    }
    passes = (MoePass *)calloc(cap ? cap : 1, sizeof(MoePass));
    if (!passes) {
        fprintf(stderr, "moe_npu_stream: alloc passes failed blk=%llu\n", (unsigned long long)il);
        goto fail_early;
    }
    int npass = 0;
    for (int idx = 0; idx < nexp; ++idx) {
        uint64_t e = (uint64_t)eorder[idx];
        uint64_t cnt = eoff[e + 1u] - eoff[e];
        uint64_t np = (cnt + bg - 1u) / bg;
        for (uint64_t p = 0; p < np; ++p) {
            MoePass *ps = &passes[npass++];
            ps->eidx = idx;
            ps->slot = idx & 1;
            ps->is_first = (p == 0);
            ps->is_last = (p + 1 == np);
            uint64_t left = cnt - p * bg;
            ps->ntok = (int)(left < bg ? left : bg);
            ps->toks = etok + eoff[e] + p * bg;
            ps->wg = ew + eoff[e] + p * bg;
        }
    }

    int ring_depth = MOE_RING_DEFAULT;
    {
        const char *re = getenv("Q4_MOE_RING");
        if (re && *re) {
            int v = atoi(re);
            if (v >= 2 && v <= MOE_RING_MAX) ring_depth = v;
        }
    }
    MoeRun o;
    memset(&o, 0, sizeof(o));
    o.fd = fd;
    o.P = P;
    snprintf(o.dpath, sizeof(o.dpath), "%s", path);
    memcpy(o.offs, offs, sizeof(offs));
    memcpy(o.eorder, eorder, sizeof(eorder));
    memcpy(o.all_order, all_order, sizeof(all_order));
    memcpy(o.route_idx, route_idx, sizeof(route_idx));
    memcpy(o.rslot, rslot, sizeof(rslot));
    o.nall = nall;
    o.half = 0;
    o.nexp = nexp;
    o.npass = npass;
    o.passes = passes;
    o.ctx[0] = &ctx[0];
    o.ctx[1] = &ctx[1];
    o.qx = qx;
    o.iq[0] = iq[0]; o.iq[1] = iq[1];
    o.oq[0] = oq[0];
    o.oq[1] = oq[1];
    o.acc = acc;
    o.B = B;
    o.bg = bg;
    o.out_scale = ctx[0].out_scale;
    o.out_off = ctx[0].out_off;
    o.ring_depth = ring_depth;
    pthread_mutex_init(&o.mu, NULL);
    pthread_cond_init(&o.cv, NULL);
    o.acc_free[0] = o.acc_free[1] = 1;
    o.readers_active = MOE_READERS * 2;
    o.qdone = 0;
    for (int q = 0; q < MOE_READERS * 2; ++q) {
        if (posix_memalign((void **)&o.lqbuf[q], 4096, (size_t)ring_depth * (size_t)MOE_QBUF_STRIDE) != 0)
            o.lqbuf[q] = NULL;
        if (!o.lqbuf[q]) {
            fprintf(stderr, "moe_npu_stream: queue alloc failed blk=%llu\n", (unsigned long long)il);
            goto fail_early;
        }
    }

    pthread_t tr[MOE_READERS * 2], tc[2], ta;
    MoeReaderArg ra[MOE_READERS * 2];
    MoeCopyArg ca[2];
    int ncreated[MOE_READERS * 2];
    int nc_created[2] = {0, 0};
    memset(ncreated, 0, sizeof(ncreated));
    int tc_ok = 1;
    for (int q = 0; q < MOE_READERS * 2; ++q) {
        ra[q].o = &o; ra[q].reader = q;
        if (pthread_create(&tr[q], NULL, moe_reader_main, &ra[q]) != 0) {
            tc_ok = 0;
            break;
        }
        ncreated[q] = 1;
    }
    if (tc_ok) {
        for (int s = 0; s < 2; ++s) {
            ca[s].o = &o; ca[s].slot = s;
            if (pthread_create(&tc[s], NULL, moe_copy_main, &ca[s]) != 0) {
                tc_ok = 0;
                break;
            }
            nc_created[s] = 1;
        }
    }
    int ta_ok = tc_ok && (pthread_create(&ta, NULL, moe_acc_main, &o) == 0);
    double wait_copy_ms = 0.0, wait_acc_ms = 0.0, wait_exec_ms = 0.0, prep_ms = 0.0, submit_ms = 0.0;
    if (!ta_ok) {
        fprintf(stderr, "moe_npu_stream: worker thread create failed blk=%llu\n", (unsigned long long)il);
        pthread_mutex_lock(&o.mu);
        o.err = 1;
        o.stop = 1;
        pthread_cond_broadcast(&o.cv);
        pthread_mutex_unlock(&o.mu);
    } else {
        qnn_graph_execute_fn graph_execute = (qnn_graph_execute_fn)g_ms.graph_execute;
        for (int k = 0; k < npass; ++k) {
            const MoePass *ps = &passes[k];
            int es = ps->slot;
            int s = k & 1;
            if (o.err || o.stop) break;
            double p0 = accel_now_ns();
            memset(iq[s], 0, bg * MOE_D * sizeof(uint16_t));
            for (int ss = 0; ss < ps->ntok; ++ss) {
                uint64_t t = ps->toks[ss];
                memcpy(iq[s] + (size_t)ss * MOE_D, qx + t * MOE_D, MOE_D * sizeof(uint16_t));
            }
            prep_ms += (accel_now_ns() - p0) / 1e6;
            pthread_mutex_lock(&o.mu);
            if (!o.err) {
                double w0 = accel_now_ns();
                while (!o.acc_free[s] && !o.err && !o.stop)
                    pthread_cond_wait(&o.cv, &o.mu);
                wait_acc_ms += (accel_now_ns() - w0) / 1e6;
                if (o.acc_free[s]) o.acc_free[s] = 0;
                else o.err = 1;
            }
            if (!o.err && ps->is_first) {
                double w0 = accel_now_ns();
                while (!(o.ctx_state[es] == 1 && o.ctx_ready_ridx[es] == ps->eidx + 1) &&
                       !o.err && !o.stop)
                    pthread_cond_wait(&o.cv, &o.mu);
                wait_copy_ms += (accel_now_ns() - w0) / 1e6;
                if (!(o.ctx_state[es] == 1 && o.ctx_ready_ridx[es] == ps->eidx + 1)) {
                    o.err = 1;
                    o.stop = 1;
                }
            }
            if (!o.err && !o.stop) {
                double sub0 = accel_now_ns();
                MoeCtx *c = &ctx[es];
                wr_u32(c->in_t, Q4_QNN_TV2_OFF_type, Q4_QNN_TENSOR_TYPE_APP_WRITE);
                wr_u32(c->in_t, Q4_QNN_TV2_OFF_memType, Q4_QNN_TENSORMEMTYPE_RAW);
                wr_ptr(c->in_t, Q4_QNN_TV2_OFF_BUF_DATA, iq[s]);
                wr_u32(c->in_t, Q4_QNN_TV2_OFF_BUF_SIZE, (uint32_t)(bg * MOE_D * 2u));
                wr_u32(c->out_t, Q4_QNN_TV2_OFF_type, Q4_QNN_TENSOR_TYPE_APP_READ);
                wr_u32(c->out_t, Q4_QNN_TV2_OFF_memType, Q4_QNN_TENSORMEMTYPE_RAW);
                wr_ptr(c->out_t, Q4_QNN_TV2_OFF_BUF_DATA, oq[s]);
                wr_u32(c->out_t, Q4_QNN_TV2_OFF_BUF_SIZE, (uint32_t)(bg * MOE_D * 2u));
                if (ps->is_first) o.ctx_state[es] = 2; // BUSY until last pass ends
                submit_ms += (accel_now_ns() - sub0) / 1e6;
                pthread_mutex_unlock(&o.mu);
                double e0 = accel_now_ns();
                uint64_t rc = graph_execute(c->graph, c->in_t, 1u, c->out_t, 1u, NULL, NULL);
                double e1 = accel_now_ns();
                o.exec_ms_acc += (e1 - e0) / 1e6;
                o.exec_calls++;
                pthread_mutex_lock(&o.mu);
                if (rc == 0) {
                    o.acc_ready[s] = k + 1;
                    if (ps->is_last) o.ctx_state[es] = 0; // FREE
                } else {
                    fprintf(stderr, "moe_npu_stream: graphExecute failed rc=0x%x\n", (unsigned)rc);
                    o.err = 1;
                    o.stop = 1;
                }
                pthread_cond_broadcast(&o.cv);
                pthread_mutex_unlock(&o.mu);
            } else {
                o.err = 1; o.stop = 1;
                pthread_cond_broadcast(&o.cv);
                pthread_mutex_unlock(&o.mu);
            }
            if (o.err) break;
        }
    }
    pthread_mutex_lock(&o.mu);
    o.stop = 1;
    o.exec_stop = 1;
    pthread_cond_broadcast(&o.cv);
    pthread_mutex_unlock(&o.mu);
    if (ta_ok) pthread_join(ta, NULL);
    for (int s = 0; s < 2; ++s)
        if (nc_created[s]) pthread_join(tc[s], NULL);
    for (int q = 0; q < MOE_READERS * 2; ++q)
        if (ncreated[q]) pthread_join(tr[q], NULL);
    pthread_mutex_destroy(&o.mu);
    pthread_cond_destroy(&o.cv);
    if (o.err) {
        fprintf(stderr, "moe_npu_stream: blk=%llu failed; CPU fallback\n", (unsigned long long)il);
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        goto fail_early;
    }
    for (uint64_t i = 0; i < B * MOE_D; ++i) out[i] += acc[i];
    if (g_ms.verbose) {
        double total_ms = (accel_now_ns() - t0) / 1e6;
        double min_start = 0.0, max_end = 0.0;
        for (int q = 0; q < MOE_READERS * 2; ++q) {
            if (o.rd_start[q] == 0.0 || o.rd_end[q] == 0.0) continue;
            if (min_start == 0.0 || o.rd_start[q] < min_start) min_start = o.rd_start[q];
            if (o.rd_end[q] > max_end) max_end = o.rd_end[q];
        }
        double span_ms = (max_end > min_start) ? (max_end - min_start) / 1e6 : 0.0;
        double d0_ms = (o.rd_end[0] - o.rd_start[0]) / 1e6;
        double d1_ms = (o.rd_end[1] - o.rd_start[1]) / 1e6;
        fprintf(stderr, "moe_npu_stream: blk=%llu B=%llu experts=%d passes=%d bg=%zu total_ms=%.1f setup_ms=%.1f wait_copy_ms=%.1f wait_acc_ms=%.1f exec_ms=%.1f copy_ms=0.0 pread_ms=%.1f memcpy_ms=%.1f rd_span_ms=%.1f d0_ms=%.1f d1_ms=%.1f prep_ms=%.1f acc_ms=%.1f calls=%llu rss_kb=%llu ring=%d rd_qwait_ms=%.1f copy_wait_rd_ms=%.1f copy_wait_ctx_ms=%.1f wait_exec_ms=%.1f submit_ms=%.1f readers=%d\n",
                (unsigned long long)il, (unsigned long long)B, nexp, npass, bg,
                total_ms, setup_ms, wait_copy_ms, wait_acc_ms, o.exec_ms_acc,
                o.pread_ms, o.memcpy_ms, span_ms, d0_ms, d1_ms, prep_ms, o.acc_ms,
                (unsigned long long)o.exec_calls, (unsigned long long)accel_rss_kb(),
                ring_depth, o.rd_qwait_ms, o.copy_wait_rd_ms, o.copy_wait_ctx_ms,
                wait_exec_ms, submit_ms, MOE_READERS * 2);
        fflush(stderr);
    }
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    for (int q = 0; q < MOE_READERS * 2; ++q) free(o.lqbuf[q]);
    free(passes);
    free(acc); free(oq[0]); free(oq[1]); free(iq[0]); free(iq[1]); free(ew); free(etok);
    if (qx_owned) free(qx);
    moe_ctx_free(&ctx[0]);
    moe_ctx_free(&ctx[1]);
    close(fd);
    return 0;

fail_early:
    free(passes);
    free(acc); free(oq[0]); free(oq[1]); free(iq[0]); free(iq[1]); free(ew); free(etok);
    if (qx_owned) free(qx);
    moe_ctx_free(&ctx[0]);
    moe_ctx_free(&ctx[1]);
    close(fd);
    return -1;
}

int q4_accel_moe_stream(uint64_t il, const float *x, uint64_t B,
                        const uint16_t *ids, const float *gw, float *out) {
    if (!moe_stream_enabled()) { g_ms.qx_active = 0; return -1; }
    if (il >= 40u || !x || !ids || !gw || !out) { g_ms.qx_active = 0; return -1; }
    if (B == 0u || B > 65535u) { g_ms.qx_active = 0; return -1; }
    if (g_ms.state == 0) {
        if (moe_stream_init() != 0) { g_ms.qx_active = 0; return -1; }
    }
    if (g_ms.state != 1) { g_ms.qx_active = 0; return -1; }
    int rc = moe_stream_block(il, x, B, ids, gw, out);
    g_ms.qx_active = 0;
    return rc;
}

// ---------------------------------------------------------------------------
// QKV dense matmul NPU hook (default on; Q4_QKV_NPU=0 disables).
// One embedded context per hook, loaded on demand for the current layer and
// the previous layer context freed before the next load. This keeps one HTP
// session and one context resident while running every recurrent layer
// (il % 4 != 3) with fast embedded-weight execution. Q4_QKV_NPU_LAYER=<L>
// keeps single-layer mode.
// ---------------------------------------------------------------------------
#define Q4_MAX_NPU_LAYERS 64
typedef struct {
    int ready;
    float in_scale, out_scale;
    int32_t in_off, out_off;
} LayerIO;

static int npu_load_layer_meta(const char *prefix, LayerIO *io) {
    const char *mp = getenv("Q4_NPU_META_FILE");
    if (!mp || !*mp) mp = "/data/local/tmp/npu-dense/blob_meta.log";
    FILE *f = fopen(mp, "r");
    if (!f) return -1;
    char line[1024];
    size_t plen = strlen(prefix);
    while (fgets(line, sizeof(line), f)) {
        char *g = strstr(line, "graph=");
        if (!g) continue;
        g += 6;
        char name[256]; int ni = 0;
        while (*g && *g != ' ' && *g != '\t' && *g != '\n' && ni < 255) name[ni++] = *g++;
        name[ni] = 0;
        if (strncmp(name, prefix, plen) != 0) continue;
        char *end = NULL;
        unsigned long L = strtoul(name + plen, &end, 10);
        if (L >= Q4_MAX_NPU_LAYERS) continue;
        LayerIO *e = &io[L];
        e->ready = 1;
        char *p = line;
        while (*p) {
            while (*p == ' ' || *p == '\t' || *p == '\n') p++;
            if (!*p) break;
            char *t = p;
            while (*p && *p != ' ' && *p != '\t' && *p != '\n') p++;
            if (*p) *p++ = 0;
            if (strncmp(t, "in_scale=", 9) == 0) e->in_scale = strtof(t + 9, NULL);
            else if (strncmp(t, "in_off=", 7) == 0) e->in_off = (int32_t)strtol(t + 7, NULL, 10);
            else if (strncmp(t, "out_scale=", 10) == 0) e->out_scale = strtof(t + 10, NULL);
            else if (strncmp(t, "out_off=", 8) == 0) e->out_off = (int32_t)strtol(t + 8, NULL, 10);
        }
    }
    fclose(f);
    return 0;
}

typedef struct DenseNpuCfg DenseNpuCfg;
typedef struct {
    int valid;
    uint64_t il;
    void *context, *graph;
    uint64_t in_t[Q4_QNN_TENSOR_SIZE / 8];
    uint64_t out_t[Q4_QNN_TENSOR_SIZE / 8];
    uint32_t dims_in[8], dims_out[8];
    size_t n_in, n_out, in_bytes, out_bytes;
    float in_scale, out_scale;
    int32_t in_off, out_off;
    double load_ms;
} QkvCtxData;

typedef struct {
    int state; // 0 uninit, 1 ready, -1 failed
    int enabled;
    uint64_t layer;
    int all_layers;
    int active_layer;
    int loaded_layer;
    QkvCtxData pref;
    pthread_t pref_thread;
    int pref_started;
    uint64_t pref_il;
    uint64_t loads;
    double load_ms_total;
    int verbose;
    void *lib_htp;
    void *lib_sys;
    void *lib_rpc;
    void *backend_create;
    void *device_create;
    void *context_from_bin;
    void *graph_retrieve;
    void *graph_execute;
    void *context_free;
    void *sys_ctx_create;
    void *sys_binary_info;
    void *mem_register;
    void *context_get_property;
    void *context_finalize;
    moe_rpcmem_alloc_fn rpcmem_alloc;
    moe_rpcmem_to_fd_fn rpcmem_to_fd;
    moe_rpcmem_free_fn rpcmem_free;
    void *sysctx;
    void *backend;
    void *device;
    void *context;
    void *graph;
    void *wm;
    void *wptr;
    uint64_t wsize;
    uint64_t in_t[Q4_QNN_TENSOR_SIZE / 8];
    uint64_t out_t[Q4_QNN_TENSOR_SIZE / 8];
    uint32_t dims_in[8], dims_out[8];
    void *in_buf;
    void *out_buf;
    size_t n_in, n_out;
    size_t in_bytes, out_bytes;
    uint64_t bctx;
    float in_scale;
    int32_t in_off;
    float out_scale;
    int32_t out_off;
    pthread_t thread;
    int launched;
    int rc;
    double npu_t0, npu_t1;
    double launch_t0, wait_t1;
    double quant_t0, quant_t1, join_t, dequant_t1;
    double totals_npu_ms, totals_cpu_ms, totals_overlap_ms, totals_wait_ms;
    double totals_quant_ms, totals_dequant_ms, totals_wall_ms;
    double upload_ms_total, upload_t0;
    uint64_t uploads;
    int hc_quant_active;
    int hc_prefilled;
    uint64_t hc_quant_B;
    double hc_quant_t0, hc_quant_t1;
    uint64_t hc_quant_row_ns;
    uint64_t calls;
    int exit_installed;
    LayerIO io[Q4_MAX_NPU_LAYERS];
} QkvNpuState;
static QkvNpuState g_qkv;

static void qkv_npu_report(void) {
    if (g_qkv.state == 1 && g_qkv.calls > 0) {
        fprintf(stderr, "qkv_npu_report: calls=%llu contexts=1 loads=%llu load_ms=%.1f total_npu_ms=%.3f total_cpu_ms=%.3f total_overlap_ms=%.3f total_wait_ms=%.3f total_quant_ms=%.3f total_dequant_ms=%.3f total_wall_ms=%.3f\n",
                (unsigned long long)g_qkv.calls, (unsigned long long)g_qkv.loads, g_qkv.load_ms_total,
                g_qkv.totals_npu_ms, g_qkv.totals_cpu_ms, g_qkv.totals_overlap_ms, g_qkv.totals_wait_ms,
                g_qkv.totals_quant_ms, g_qkv.totals_dequant_ms, g_qkv.totals_wall_ms);
    }
}

static void qkv_npu_ensure_env(void) {
    if (g_qkv.enabled) return;
    const char *e = getenv("Q4_QKV_NPU");
    g_qkv.enabled = (!e || strcmp(e, "1") == 0);
    const char *ls = getenv("Q4_QKV_NPU_LAYER");
    if (ls && *ls) { g_qkv.all_layers = 0; g_qkv.layer = strtoull(ls, NULL, 10); }
    else { g_qkv.all_layers = 1; g_qkv.layer = 0; }
    const char *vp = getenv("Q4_QKV_NPU_VERBOSE");
    g_qkv.verbose = !vp || strcmp(vp, "0") != 0;
}

static int qkv_npu_init_lib(void) {
    if (g_qkv.state == 1) return 0;
    if (g_qkv.state < 0) return -1;
    const char *npudir = getenv("Q4_ACCEL_NPU_DIR");
    if (!npudir || !*npudir) npudir = "/data/local/tmp/qnn-poc";
    char libdir[512], dspdir[512], syslib[560], htplib[560], rpclib[560], dsp_env[1024];
    const char *e = getenv("Q4_ACCEL_LIBDIR");
    if (e && *e) snprintf(libdir, sizeof(libdir), "%s", e);
    else snprintf(libdir, sizeof(libdir), "%s/lib", npudir);
    e = getenv("Q4_ACCEL_DSPDIR");
    if (e && *e) snprintf(dspdir, sizeof(dspdir), "%s", e);
    else snprintf(dspdir, sizeof(dspdir), "%s/dsp", npudir);
    e = getenv("ADSP_LIBRARY_PATH");
    if (e && strstr(e, dspdir)) snprintf(dsp_env, sizeof(dsp_env), "%s", e);
    else if (e && *e) snprintf(dsp_env, sizeof(dsp_env), "%s:%s", dspdir, e);
    else snprintf(dsp_env, sizeof(dsp_env), "%s", dspdir);
    setenv("ADSP_LIBRARY_PATH", dsp_env, 1);
    snprintf(htplib, sizeof(htplib), "%s/libQnnHtp.so", libdir);
    snprintf(syslib, sizeof(syslib), "%s/libQnnSystem.so", libdir);
    snprintf(rpclib, sizeof(rpclib), "%s/libcdsprpc.so", libdir);
    g_qkv.lib_htp = dlopen(htplib, RTLD_NOW | RTLD_LOCAL);
    if (!g_qkv.lib_htp) { fprintf(stderr, "qkv_npu: dlopen %s failed: %s\n", htplib, dlerror()); return -1; }
    typedef uint64_t (*get_providers_fn)(const void ***, uint32_t *);
    get_providers_fn get_prov = (get_providers_fn)dlsym(g_qkv.lib_htp, "QnnInterface_getProviders");
    if (!get_prov) { fprintf(stderr, "qkv_npu: dlsym providers failed\n"); return -1; }
    const void **provs = NULL; uint32_t nprov = 0;
    if (get_prov(&provs, &nprov) != 0 || !provs || nprov == 0 || !provs[0]) {
        fprintf(stderr, "qkv_npu: QnnInterface_getProviders failed\n"); return -1;
    }
    g_qkv.backend_create = load_ptr(provs[0], Q4_QNN_IFACE_OFF_backendCreate);
    g_qkv.device_create = load_ptr(provs[0], Q4_QNN_IFACE_OFF_deviceCreate);
    g_qkv.context_from_bin = load_ptr(provs[0], Q4_QNN_IFACE_OFF_contextCreateFromBinary);
    g_qkv.graph_retrieve = load_ptr(provs[0], Q4_QNN_IFACE_OFF_graphRetrieve);
    g_qkv.graph_execute = load_ptr(provs[0], Q4_QNN_IFACE_OFF_graphExecute);
    g_qkv.context_free = load_ptr(provs[0], Q4_QNN_IFACE_OFF_contextFree);
    g_qkv.mem_register = load_ptr(provs[0], MOE_QNN_IFACE_OFF_memRegister);
    g_qkv.context_get_property = load_ptr(provs[0], MOE_QNN_IFACE_OFF_contextGetProperty);
    g_qkv.context_finalize = load_ptr(provs[0], MOE_QNN_IFACE_OFF_contextFinalize);
    if (!g_qkv.backend_create || !g_qkv.device_create || !g_qkv.context_from_bin ||
        !g_qkv.graph_retrieve || !g_qkv.graph_execute || !g_qkv.mem_register ||
        !g_qkv.context_get_property || !g_qkv.context_finalize) {
        fprintf(stderr, "qkv_npu: missing QNN interface function pointer\n"); return -1;
    }
    g_qkv.lib_sys = dlopen(syslib, RTLD_NOW | RTLD_LOCAL);
    if (!g_qkv.lib_sys) { fprintf(stderr, "qkv_npu: dlopen %s failed: %s\n", syslib, dlerror()); return -1; }
    get_providers_fn get_sys = (get_providers_fn)dlsym(g_qkv.lib_sys, "QnnSystemInterface_getProviders");
    if (!get_sys) { fprintf(stderr, "qkv_npu: dlsym system providers failed\n"); return -1; }
    const void **sprovs = NULL; uint32_t nsprov = 0;
    if (get_sys(&sprovs, &nsprov) != 0 || !sprovs || nsprov == 0 || !sprovs[0]) {
        fprintf(stderr, "qkv_npu: QnnSystemInterface_getProviders failed\n"); return -1;
    }
    g_qkv.sys_ctx_create = load_ptr(sprovs[0], Q4_QNN_SYSIFACE_OFF_systemContextCreate);
    g_qkv.sys_binary_info = load_ptr(sprovs[0], Q4_QNN_SYSIFACE_OFF_systemContextGetBinaryInfo);
    if (!g_qkv.sys_ctx_create || !g_qkv.sys_binary_info) {
        fprintf(stderr, "qkv_npu: missing QNN system function pointer\n"); return -1;
    }
    g_qkv.lib_rpc = dlopen(rpclib, RTLD_NOW | RTLD_LOCAL);
    if (!g_qkv.lib_rpc) g_qkv.lib_rpc = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!g_qkv.lib_rpc) { fprintf(stderr, "qkv_npu: dlopen libcdsprpc failed: %s\n", dlerror()); return -1; }
    g_qkv.rpcmem_alloc = (moe_rpcmem_alloc_fn)dlsym(g_qkv.lib_rpc, "rpcmem_alloc");
    g_qkv.rpcmem_to_fd = (moe_rpcmem_to_fd_fn)dlsym(g_qkv.lib_rpc, "rpcmem_to_fd");
    g_qkv.rpcmem_free = (moe_rpcmem_free_fn)dlsym(g_qkv.lib_rpc, "rpcmem_free");
    if (!g_qkv.rpcmem_alloc || !g_qkv.rpcmem_to_fd || !g_qkv.rpcmem_free) {
        fprintf(stderr, "qkv_npu: missing rpcmem symbols\n"); return -1;
    }
    qnn_sys_ctx_create_fn sys_create = (qnn_sys_ctx_create_fn)g_qkv.sys_ctx_create;
    if (sys_create(&g_qkv.sysctx) != 0 || !g_qkv.sysctx) {
        fprintf(stderr, "qkv_npu: systemContextCreate failed\n"); return -1;
    }
    qnn_backend_create_fn backend_create = (qnn_backend_create_fn)g_qkv.backend_create;
    qnn_device_create_fn device_create = (qnn_device_create_fn)g_qkv.device_create;
    uint64_t rc_b = backend_create(NULL, NULL, &g_qkv.backend);
    uint64_t rc_d = device_create(NULL, NULL, &g_qkv.device);
    if (rc_b != 0 || rc_d != 0) {
        fprintf(stderr, "qkv_npu: backend/device create failed rc_b=0x%llx rc_d=0x%llx\n",
                (unsigned long long)rc_b, (unsigned long long)rc_d);
        return -1;
    }
    if (!g_qkv.exit_installed) { atexit(qkv_npu_report); g_qkv.exit_installed = 1; }
    g_qkv.state = 1;
    return 0;
}

static int npu_sync_env(void) {
    const char *e = getenv("Q4_NPU_SYNC");
    return e && (strcmp(e, "1") == 0 || strcmp(e, "2") == 0);
}

static int npu_free_first_env(void) {
    const char *e = getenv("Q4_NPU_SYNC");
    return e && strcmp(e, "2") == 0;
}

static void qkv_npu_select(uint64_t il) {
    g_qkv.active_layer = (int)il;
    wr_u32(g_qkv.in_t, Q4_QNN_TV2_OFF_type, Q4_QNN_TENSOR_TYPE_APP_WRITE);
    wr_u32(g_qkv.in_t, Q4_QNN_TV2_OFF_memType, Q4_QNN_TENSORMEMTYPE_RAW);
    wr_ptr(g_qkv.in_t, Q4_QNN_TV2_OFF_BUF_DATA, g_qkv.in_buf);
    wr_u32(g_qkv.in_t, Q4_QNN_TV2_OFF_BUF_SIZE, (uint32_t)g_qkv.in_bytes);
    wr_u32(g_qkv.out_t, Q4_QNN_TV2_OFF_type, Q4_QNN_TENSOR_TYPE_APP_READ);
    wr_u32(g_qkv.out_t, Q4_QNN_TV2_OFF_memType, Q4_QNN_TENSORMEMTYPE_RAW);
    wr_ptr(g_qkv.out_t, Q4_QNN_TV2_OFF_BUF_DATA, g_qkv.out_buf);
    wr_u32(g_qkv.out_t, Q4_QNN_TV2_OFF_BUF_SIZE, (uint32_t)g_qkv.out_bytes);
}

static void qkv_ctx_free(QkvCtxData *d) {
    if (d->context && g_qkv.context_free) ((moe_ctx_free_fn)g_qkv.context_free)(d->context, NULL);
    d->context = NULL; d->graph = NULL; d->valid = 0;
}

static int qkv_load_ctx_data(uint64_t il, QkvCtxData *d) {
    memset(d, 0, sizeof(*d));
    d->il = il;
    double t0 = accel_now_ns();
    char path[640];
    const char *bp = getenv("Q4_QKV_NPU_BIN");
    if (bp && *bp && (!g_qkv.all_layers || il == g_qkv.layer)) {
        snprintf(path, sizeof(path), "%s", bp);
    } else {
        const char *dir = getenv("Q4_NPU_CTX_DIR");
        if (!dir || !*dir) dir = "/data/local/tmp/npu-dense/ctx";
        snprintf(path, sizeof(path), "%s/qkv_l%llu_b1024_a16.htp.bin", dir, (unsigned long long)il);
    }
    size_t bsz = 0;
    uint8_t *bin = accel_read_file(path, &bsz);
    if (!bin) { fprintf(stderr, "qkv_npu: cannot read context binary %s\n", path); return -1; }
    qnn_sys_binary_info_fn sys_info = (qnn_sys_binary_info_fn)g_qkv.sys_binary_info;
    const void *info = NULL; uint64_t info_size = 0;
    if (sys_info(g_qkv.sysctx, bin, (uint64_t)bsz, &info, &info_size) != 0 || !info) {
        fprintf(stderr, "qkv_npu: systemContextGetBinaryInfo failed %s\n", path); free(bin); return -1;
    }
    uint32_t info_ver = rd_u32(info, Q4_QNN_BININFO_OFF_VERSION);
    size_t off_num_graphs, off_graphs;
    if (info_ver == 1u) { off_num_graphs = Q4_QNN_BININFO_V1_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V1_OFF_graphs; }
    else if (info_ver == 2u) { off_num_graphs = Q4_QNN_BININFO_V2_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V2_OFF_graphs; }
    else { off_num_graphs = Q4_QNN_BININFO_V3_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V3_OFF_graphs; }
    uint32_t ngraphs = rd_u32(info, off_num_graphs);
    const uint8_t *ginfo = NULL;
    memcpy(&ginfo, (const uint8_t *)info + off_graphs, sizeof(ginfo));
    if (ngraphs < 1u || !ginfo) { fprintf(stderr, "qkv_npu: binary has no graphs %s\n", path); free(bin); return -1; }
    const char *graph_name = NULL;
    memcpy(&graph_name, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_NAME, sizeof(graph_name));
    uint32_t num_in = rd_u32(ginfo, Q4_QNN_GRAPHINFO_V1_OFF_NUM_IN);
    uint32_t num_out = rd_u32(ginfo, Q4_QNN_GRAPHINFO_V1_OFF_NUM_OUT);
    const uint8_t *in_meta = NULL; const uint8_t *out_meta = NULL;
    memcpy(&in_meta, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_INPUTS, sizeof(in_meta));
    memcpy(&out_meta, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_OUTPUTS, sizeof(out_meta));
    if (num_in < 1u || num_out < 1u || !in_meta || !out_meta || !graph_name) {
        fprintf(stderr, "qkv_npu: bad graph metadata %s\n", path); free(bin); return -1;
    }
    memcpy(d->in_t, in_meta, Q4_QNN_TENSOR_SIZE);
    memcpy(d->out_t, out_meta, Q4_QNN_TENSOR_SIZE);
    if (rd_u32(d->in_t, Q4_QNN_TENSOR_OFF_VERSION) != Q4_QNN_TENSOR_VERSION_2 ||
        rd_u32(d->out_t, Q4_QNN_TENSOR_OFF_VERSION) != Q4_QNN_TENSOR_VERSION_2 ||
        rd_u32(d->in_t, Q4_QNN_TV2_OFF_dataType) != Q4_QNN_DATATYPE_UFIXED_POINT_16 ||
        rd_u32(d->out_t, Q4_QNN_TV2_OFF_dataType) != Q4_QNN_DATATYPE_UFIXED_POINT_16 ||
        rd_u32(d->in_t, Q4_QNN_TV2_OFF_QUANT_ENC) != Q4_QNN_QUANT_ENCODING_SCALE_OFFSET ||
        rd_u32(d->out_t, Q4_QNN_TV2_OFF_QUANT_ENC) != Q4_QNN_QUANT_ENCODING_SCALE_OFFSET) {
        fprintf(stderr, "qkv_npu: unsupported tensor metadata %s\n", path); free(bin); return -1;
    }
    uint32_t *dip = NULL, *dop = NULL;
    memcpy(&dip, (const uint8_t *)d->in_t + Q4_QNN_TV2_OFF_dimensions, sizeof(dip));
    memcpy(&dop, (const uint8_t *)d->out_t + Q4_QNN_TV2_OFF_dimensions, sizeof(dop));
    uint32_t rin = rd_u32(d->in_t, Q4_QNN_TV2_OFF_rank);
    uint32_t rout = rd_u32(d->out_t, Q4_QNN_TV2_OFF_rank);
    if (rin > 8u) rin = 8u;
    if (rout > 8u) rout = 8u;
    if (dip) memcpy(d->dims_in, dip, rin * sizeof(uint32_t));
    if (dop) memcpy(d->dims_out, dop, rout * sizeof(uint32_t));
    wr_ptr(d->in_t, Q4_QNN_TV2_OFF_dimensions, d->dims_in);
    wr_ptr(d->out_t, Q4_QNN_TV2_OFF_dimensions, d->dims_out);
    d->n_in = tensor_elems(d->in_t);
    d->n_out = tensor_elems(d->out_t);
    if (d->n_in != 1024u * 2048u || d->n_out != 1024u * 12288u) {
        fprintf(stderr, "qkv_npu: expected B=1024 graph got in=%zu out=%zu\n", d->n_in, d->n_out);
        free(bin); return -1;
    }
    d->in_bytes = d->n_in * 2u;
    d->out_bytes = d->n_out * 2u;
    d->in_scale = rd_f32(d->in_t, Q4_QNN_TV2_OFF_QUANT_SCALE);
    d->in_off = rd_i32(d->in_t, Q4_QNN_TV2_OFF_QUANT_OFFSET);
    d->out_scale = rd_f32(d->out_t, Q4_QNN_TV2_OFF_QUANT_SCALE);
    d->out_off = rd_i32(d->out_t, Q4_QNN_TV2_OFF_QUANT_OFFSET);
    qnn_ctx_from_bin_fn ctx_from_bin = (qnn_ctx_from_bin_fn)g_qkv.context_from_bin;
    uint64_t rc_c = ctx_from_bin(g_qkv.backend, g_qkv.device, NULL, bin, (uint64_t)bsz, &d->context, NULL);
    if (rc_c != 0 || !d->context) {
        fprintf(stderr, "qkv_npu: contextCreateFromBinary failed 0x%llx %s\n", (unsigned long long)rc_c, path);
        free(bin); d->context = NULL; return -1;
    }
    qnn_graph_retrieve_fn graph_retrieve = (qnn_graph_retrieve_fn)g_qkv.graph_retrieve;
    uint64_t rc_g = graph_retrieve(d->context, graph_name, &d->graph);
    free(bin);
    if (rc_g != 0 || !d->graph) { fprintf(stderr, "qkv_npu: graphRetrieve failed 0x%llx %s\n", (unsigned long long)rc_g, path); qkv_ctx_free(d); return -1; }
    d->valid = 1;
    d->load_ms = (accel_now_ns() - t0) / 1e6;
    if (g_qkv.verbose) {
        fprintf(stderr, "qkv_npu: loaded il=%llu bin=%s graph=%s in_scale=%.9g out_scale=%.9g load_ms=%.1f\n",
                (unsigned long long)il, path, graph_name, d->in_scale, d->out_scale, d->load_ms);
    }
    return 0;
}

static void qkv_adopt(QkvCtxData *d) {
    if (g_qkv.context && g_qkv.context_free) ((moe_ctx_free_fn)g_qkv.context_free)(g_qkv.context, NULL);
    g_qkv.context = d->context;
    g_qkv.graph = d->graph;
    memcpy(g_qkv.in_t, d->in_t, sizeof(g_qkv.in_t));
    memcpy(g_qkv.out_t, d->out_t, sizeof(g_qkv.out_t));
    memcpy(g_qkv.dims_in, d->dims_in, sizeof(g_qkv.dims_in));
    memcpy(g_qkv.dims_out, d->dims_out, sizeof(g_qkv.dims_out));
    wr_ptr(g_qkv.in_t, Q4_QNN_TV2_OFF_dimensions, g_qkv.dims_in);
    wr_ptr(g_qkv.out_t, Q4_QNN_TV2_OFF_dimensions, g_qkv.dims_out);
    g_qkv.n_in = d->n_in; g_qkv.n_out = d->n_out;
    g_qkv.in_bytes = d->in_bytes; g_qkv.out_bytes = d->out_bytes;
    g_qkv.in_scale = d->in_scale; g_qkv.out_scale = d->out_scale;
    g_qkv.in_off = d->in_off; g_qkv.out_off = d->out_off;
    g_qkv.bctx = 1024u;
    if (!g_qkv.in_buf) {
        g_qkv.in_buf = calloc(1, g_qkv.in_bytes);
        g_qkv.out_buf = calloc(1, g_qkv.out_bytes);
    }
    g_qkv.loaded_layer = (int)d->il;
    g_qkv.loads++;
    g_qkv.load_ms_total += d->load_ms;
    d->context = NULL; d->graph = NULL; d->valid = 0;
}

static void *qkv_prefetch_worker(void *arg) {
    (void)arg;
    QkvCtxData d;
    if (qkv_load_ctx_data(g_qkv.pref_il, &d) == 0) {
        g_qkv.pref = d;
    } else {
        g_qkv.pref.valid = 0;
    }
    return NULL;
}

static int qkv_npu_load_layer(uint64_t il) {
    if (g_qkv.loaded_layer == (int)il && g_qkv.context) return 0;
    if (npu_free_first_env() && g_qkv.context) {
        if (g_qkv.context_free) ((moe_ctx_free_fn)g_qkv.context_free)(g_qkv.context, NULL);
        g_qkv.context = NULL; g_qkv.graph = NULL; g_qkv.loaded_layer = -1;
    }
    if (g_qkv.pref_started) {
        pthread_join(g_qkv.pref_thread, NULL);
        g_qkv.pref_started = 0;
        if (g_qkv.pref.valid && g_qkv.pref.il == il) {
            qkv_adopt(&g_qkv.pref);
            return 0;
        }
        if (g_qkv.pref.valid) qkv_ctx_free(&g_qkv.pref);
        memset(&g_qkv.pref, 0, sizeof(g_qkv.pref));
    }
    QkvCtxData d;
    if (qkv_load_ctx_data(il, &d) != 0) return -1;
    qkv_adopt(&d);
    return 0;
}

static void qkv_prefetch_later(uint64_t il) {
    if (npu_sync_env()) return;
    if (!g_qkv.all_layers || g_qkv.pref_started) return;
    if (il >= 40u) return;
    uint64_t next = (il % 4u == 2u) ? il + 2u : il + 1u;
    if (next >= 40u || (next % 4u) == 3u) return;
    g_qkv.pref_il = next;
    memset(&g_qkv.pref, 0, sizeof(g_qkv.pref));
    if (pthread_create(&g_qkv.pref_thread, NULL, qkv_prefetch_worker, NULL) == 0) g_qkv.pref_started = 1;
}

static int qkv_npu_layer_ok(uint64_t il) {
    if (il >= 40u) return 0;
    if (!g_qkv.all_layers) return il == g_qkv.layer;
    return (il % 4u) != 3u;
}

int q4_qkv_npu_hc_prepare(uint64_t il, uint64_t B, uint64_t cols) {
    qkv_npu_ensure_env();
    if (!g_qkv.enabled || !qkv_npu_layer_ok(il)) return 0;
    if (B == 0u || B > 1024u || cols != 2048u) return 0;
    if (qkv_npu_init_lib() != 0) { g_qkv.state = -1; return 0; }
    if (qkv_npu_load_layer(il) != 0) return 0;
    qkv_npu_select(il);
    if (B > g_qkv.bctx) return 0;
    uint16_t *iq = (uint16_t *)g_qkv.in_buf;
    if (iq && B < g_qkv.bctx) memset(iq + B * cols, 0, (size_t)(g_qkv.bctx - B) * cols * 2u);
    g_qkv.hc_quant_active = 1;
    g_qkv.hc_prefilled = 0;
    g_qkv.hc_quant_B = B;
    g_qkv.hc_quant_t0 = accel_now_ns();
    g_qkv.hc_quant_row_ns = 0;
    return 1;
}
void q4_qkv_npu_hc_quant_row(uint64_t t, const float *row) {
    if (!g_qkv.hc_quant_active || !row || !g_qkv.in_buf) return;
    if (t >= g_qkv.hc_quant_B) return;
    double t0 = accel_now_ns();
    uint16_t *qo = (uint16_t *)g_qkv.in_buf + t * 2048u;
    for (uint64_t i = 0; i < 2048u; ++i) {
        double q = (double)row[i] / (double)g_qkv.in_scale - (double)g_qkv.in_off;
        long r = lround(q);
        if (r < 0) r = 0;
        if (r > 65535) r = 65535;
        qo[i] = (uint16_t)r;
    }
    uint64_t dt = (uint64_t)(accel_now_ns() - t0);
    __atomic_fetch_add(&g_qkv.hc_quant_row_ns, dt, __ATOMIC_RELAXED);
}
void q4_qkv_npu_hc_done(void) {
    if (!g_qkv.hc_quant_active) return;
    g_qkv.hc_quant_active = 0;
    g_qkv.hc_prefilled = 1;
    g_qkv.hc_quant_t1 = accel_now_ns();
}
const uint16_t *q4_qkv_npu_out_i16_data(void) { return (const uint16_t *)g_qkv.out_buf; }
float q4_qkv_npu_out_i16_scale(void) { return g_qkv.out_scale; }
int32_t q4_qkv_npu_out_i16_off(void) { return g_qkv.out_off; }
static void *qkv_npu_worker(void *arg) {
    (void)arg;
    qnn_graph_execute_fn graph_execute = (qnn_graph_execute_fn)g_qkv.graph_execute;
    g_qkv.npu_t0 = accel_now_ns();
    uint64_t rc = graph_execute(g_qkv.graph, g_qkv.in_t, 1u, g_qkv.out_t, 1u, NULL, NULL);
    g_qkv.npu_t1 = accel_now_ns();
    g_qkv.rc = rc == 0 ? 0 : 1;
    return NULL;
}
int q4_qkv_npu_start(uint64_t il, const float *x, size_t xlen, uint64_t B, uint64_t cols) {
    (void)xlen;
    qkv_npu_ensure_env();
    if (!g_qkv.enabled) return 0;
    const char *dump = getenv("Q4_QKV_DUMP_X");
    if (dump && *dump && (g_qkv.all_layers || il == g_qkv.layer)) {
        FILE *df = fopen(dump, "wb");
        if (df) { fwrite(x, sizeof(float), (size_t)(B * cols), df); fclose(df); }
    }
    if (!qkv_npu_layer_ok(il)) return 0;
    if (!x || B == 0u || B > 1024u || cols != 2048u) return 0;
    if (qkv_npu_init_lib() != 0) { g_qkv.state = -1; return 0; }
    if (qkv_npu_load_layer(il) != 0) return 0;
    qkv_npu_select(il);
    if (B > g_qkv.bctx) return 0;
    g_qkv.quant_t0 = accel_now_ns();
    if (!(g_qkv.hc_prefilled && g_qkv.hc_quant_B == B && g_qkv.active_layer == (int)il)) {
        uint16_t *iq = (uint16_t *)g_qkv.in_buf;
        if (B < g_qkv.bctx) memset(iq, 0, g_qkv.in_bytes);
        for (uint64_t t = 0; t < B; ++t) {
            const float *xt = x + t * cols;
            uint16_t *qo = iq + t * cols;
            for (uint64_t i = 0; i < cols; ++i) {
                double q = (double)xt[i] / (double)g_qkv.in_scale - (double)g_qkv.in_off;
                long r = lround(q);
                if (r < 0) r = 0;
                if (r > 65535) r = 65535;
                qo[i] = (uint16_t)r;
            }
        }
    }
    g_qkv.hc_prefilled = 0;
    g_qkv.launched = 0;
    g_qkv.rc = 1;
    g_qkv.quant_t1 = accel_now_ns();
    g_qkv.launch_t0 = g_qkv.quant_t1;
    if (pthread_create(&g_qkv.thread, NULL, qkv_npu_worker, NULL) != 0) {
        fprintf(stderr, "qkv_npu: pthread_create failed; CPU fallback\n");
        return 0;
    }
    g_qkv.launched = 1;
    return 1;
}
int q4_qkv_npu_wait(uint64_t il, float *y, size_t ylen, uint64_t B, uint64_t rows, uint64_t cpu0, uint64_t cpu1) {
    (void)ylen;
    if (!g_qkv.launched) return 0;
    pthread_join(g_qkv.thread, NULL);
    g_qkv.launched = 0;
    g_qkv.wait_t1 = accel_now_ns();
    g_qkv.join_t = g_qkv.wait_t1;
    if (g_qkv.rc != 0) {
        fprintf(stderr, "qkv_npu: graphExecute failed il=%llu rc; CPU fallback\n", (unsigned long long)il);
        return 0;
    }
    (void)y;
    if (rows != 12288u || B > g_qkv.bctx) return 0;
    g_qkv.dequant_t1 = g_qkv.join_t;
    double npu_ns = g_qkv.npu_t1 - g_qkv.npu_t0;
    double cpu_ns = (double)cpu1 - (double)cpu0;
    double o0 = (double)cpu0 > g_qkv.npu_t0 ? (double)cpu0 : g_qkv.npu_t0;
    double o1 = (double)cpu1 < g_qkv.npu_t1 ? (double)cpu1 : g_qkv.npu_t1;
    double overlap_ns = o1 > o0 ? o1 - o0 : 0.0;
    double wait_ns = g_qkv.wait_t1 - g_qkv.launch_t0;
    double quant_ns = g_qkv.quant_t1 - g_qkv.quant_t0;
    double dequant_ns = g_qkv.dequant_t1 - g_qkv.join_t;
    double wall_ns = g_qkv.dequant_t1 - g_qkv.quant_t0;
    g_qkv.calls++;
    g_qkv.totals_npu_ms += npu_ns / 1e6;
    g_qkv.totals_cpu_ms += cpu_ns / 1e6;
    g_qkv.totals_overlap_ms += overlap_ns / 1e6;
    g_qkv.totals_wait_ms += wait_ns / 1e6;
    g_qkv.totals_quant_ms += quant_ns / 1e6;
    g_qkv.totals_dequant_ms += dequant_ns / 1e6;
    g_qkv.totals_wall_ms += wall_ns / 1e6;
    if (g_qkv.verbose) {
        double hc_gate_ms = g_qkv.hc_quant_t1 > g_qkv.hc_quant_t0 ? (g_qkv.hc_quant_t1 - g_qkv.hc_quant_t0) / 1e6 : 0.0;
        fprintf(stderr, "qkv_npu: il=%llu B=%llu npu_ms=%.3f cpu_work_ms=%.3f overlap_ms=%.3f block_ms=%.3f quant_ms=%.3f dequant_ms=%.3f wall_ms=%.3f hc_gate_wall_ms=%.3f hc_quant_work_ms=%.3f\n",
                (unsigned long long)il, (unsigned long long)B, npu_ns / 1e6, cpu_ns / 1e6,
                overlap_ns / 1e6, wait_ns / 1e6, quant_ns / 1e6, dequant_ns / 1e6, wall_ns / 1e6,
                hc_gate_ms, g_qkv.hc_quant_row_ns / 1e6);
    }
    qkv_prefetch_later(il);
    return 1;
}

// ---------------------------------------------------------------------------
// Attention-output and shared-FFN NPU hooks (default on; Q4_ATTN_NPU=0 /
// Q4_FFN_NPU=0 disable them). One base context binary per hook with an
// external HTP weights buffer; per-layer prepared weight blobs and io scales
// are uploaded before each layer. Attention output runs on the 30 recurrent
// layers (il % 4 != 3); shared FFN runs on all 40 layers.
// Q4_*_NPU_LAYER=<L> keeps the old single-layer mode.
// ---------------------------------------------------------------------------
typedef struct {
    int valid;
    uint64_t il;
    void *context, *graph;
    uint64_t in_t[Q4_QNN_TENSOR_SIZE / 8];
    uint64_t out_t[Q4_QNN_TENSOR_SIZE / 8];
    uint32_t dims_in[8], dims_out[8];
    size_t n_in, n_out, in_bytes, out_bytes;
    float in_scale, out_scale;
    int32_t in_off, out_off;
    double load_ms;
} DenseCtxData;

typedef struct {
    int state, enabled, verbose;
    uint64_t layer;
    int all_layers;
    int active_layer;
    int loaded_layer;
    DenseCtxData pref;
    pthread_t pref_thread;
    int pref_started;
    uint64_t pref_il;
    const DenseNpuCfg *pref_cfg;
    uint64_t loads;
    double load_ms_total;
    void *lib_htp, *lib_sys, *lib_rpc;
    void *backend_create, *device_create, *context_from_bin, *graph_retrieve, *graph_execute, *context_free;
    void *sys_ctx_create, *sys_binary_info;
    void *mem_register, *context_get_property, *context_finalize;
    moe_rpcmem_alloc_fn rpcmem_alloc;
    moe_rpcmem_to_fd_fn rpcmem_to_fd;
    moe_rpcmem_free_fn rpcmem_free;
    void *sysctx, *backend, *device, *context, *graph;
    void *wm;
    void *wptr;
    uint64_t wsize;
    uint64_t in_t[Q4_QNN_TENSOR_SIZE / 8];
    uint64_t out_t[Q4_QNN_TENSOR_SIZE / 8];
    uint32_t dims_in[8], dims_out[8];
    void *in_buf, *out_buf;
    size_t n_in, n_out, in_bytes, out_bytes, in_cols, out_rows;
    uint64_t bctx;
    float in_scale, out_scale;
    int32_t in_off, out_off;
    pthread_t thread;
    int launched, rc, prefilling;
    uint64_t prefill_B, quant_row_ns;
    double npu_t0, npu_t1, launch_t0, wait_t1, cpu_start_ns, join_t;
    double totals_npu_ms, totals_cpu_ms, totals_overlap_ms, totals_wait_ms, totals_wall_ms;
    double upload_ms_total;
    uint64_t uploads, calls;
    int exit_installed;
    LayerIO io[Q4_MAX_NPU_LAYERS];
} DenseNpuState;

struct DenseNpuCfg {
    const char *tag, *env, *bin_env, *bin_def, *layer_env, *dump_env, *ctx_prefix, *blob_prefix, *blob_dir_env;
    size_t in_cols, out_rows;
    int default_off;
};

static DenseNpuState g_attn;
static DenseNpuState g_ffn;
static DenseNpuState g_hc_ad, g_hc_au, g_hc_fd, g_hc_fu;
static const DenseNpuCfg g_attn_cfg = {
    "attn_npu", "Q4_ATTN_NPU", "Q4_ATTN_NPU_BIN",
    "/data/local/tmp/npu-dense/ctx/attn_out_tree_l0_b1024_a16.htp.bin", "Q4_ATTN_NPU_LAYER",
    "Q4_ATTN_NPU_DUMP", "attn_out_tree_l", "attn_l", "Q4_ATTN_NPU_BLOB_DIR", 4096u, 2048u
};
static const DenseNpuCfg g_ffn_cfg = {
    "ffn_npu", "Q4_FFN_NPU", "Q4_FFN_NPU_BIN",
    "/data/local/tmp/npu-dense/ctx/ffn_shx_tree_l0_b1024_a16.htp.bin", "Q4_FFN_NPU_LAYER",
    "Q4_FFN_NPU_DUMP", "ffn_shx_tree_l", "ffn_l", "Q4_FFN_NPU_BLOB_DIR", 2048u, 2048u, 0
};
static const DenseNpuCfg g_hc_ad_cfg = {
    "hc_attn_down_npu", "Q4_HC_NPU_DOWN", "", "", "Q4_HC_NPU_LAYER",
    "Q4_HC_NPU_DOWN_DUMP", "hc_attn_down_l", "hc_ad_l", "Q4_HC_NPU_BLOB_DIR", 8192u, 260u, 1
};
static const DenseNpuCfg g_hc_au_cfg = {
    "hc_attn_up_npu", "Q4_HC_NPU_UP", "", "", "Q4_HC_NPU_LAYER",
    "Q4_HC_NPU_UP_DUMP", "hc_attn_up_l", "hc_au_l", "Q4_HC_NPU_BLOB_DIR", 256u, 8192u, 1
};
static const DenseNpuCfg g_hc_fd_cfg = {
    "hc_ffn_down_npu", "Q4_HC_NPU_DOWN", "", "", "Q4_HC_NPU_LAYER",
    "Q4_HC_NPU_DOWN_DUMP", "hc_ffn_down_l", "hc_fd_l", "Q4_HC_NPU_BLOB_DIR", 8192u, 260u, 1
};
static const DenseNpuCfg g_hc_fu_cfg = {
    "hc_ffn_up_npu", "Q4_HC_NPU_UP", "", "", "Q4_HC_NPU_LAYER",
    "Q4_HC_NPU_UP_DUMP", "hc_ffn_up_l", "hc_fu_l", "Q4_HC_NPU_BLOB_DIR", 256u, 8192u, 1
};

static void dense_npu_report_one(DenseNpuState *s, const DenseNpuCfg *cfg) {
    if (s->state == 1 && s->calls > 0) {
        fprintf(stderr, "%s_report: calls=%llu contexts=1 loads=%llu load_ms=%.1f total_npu_ms=%.3f total_cpu_ms=%.3f total_overlap_ms=%.3f total_wait_ms=%.3f total_quant_ms=0.000 total_dequant_ms=0.000 total_wall_ms=%.3f\n",
                cfg->tag, (unsigned long long)s->calls, (unsigned long long)s->loads, s->load_ms_total,
                s->totals_npu_ms, s->totals_cpu_ms,
                s->totals_overlap_ms, s->totals_wait_ms, s->totals_wall_ms);
    }
}
static void attn_npu_report(void) { dense_npu_report_one(&g_attn, &g_attn_cfg); }
static void ffn_npu_report(void) { dense_npu_report_one(&g_ffn, &g_ffn_cfg); }

static int dense_npu_ensure(DenseNpuState *s, const DenseNpuCfg *cfg) {
    if (!s->enabled) {
        const char *e = getenv(cfg->env);
        if (e && *e) s->enabled = (strcmp(e, "0") != 0);
        else s->enabled = cfg->default_off ? 0 : 1;
        const char *ls = getenv(cfg->layer_env);
        const char *be = getenv(cfg->bin_env);
        if (ls && *ls) { s->all_layers = 0; s->layer = strtoull(ls, NULL, 10); }
        else if (be && *be) { s->all_layers = 0; s->layer = 0; }
        else { s->all_layers = 1; s->layer = 0; }
        char vn[64];
        snprintf(vn, sizeof(vn), "%s_VERBOSE", cfg->env);
        const char *vp = getenv(vn);
        s->verbose = vp ? (strcmp(vp, "0") != 0) : !cfg->default_off;
        s->in_cols = cfg->in_cols;
        s->out_rows = cfg->out_rows;
    }
    return s->enabled;
}

static int dense_npu_init_lib(DenseNpuState *s, const DenseNpuCfg *cfg) {
    if (s->state == 1) return 0;
    if (s->state < 0) return -1;
    const char *npudir = getenv("Q4_ACCEL_NPU_DIR");
    if (!npudir || !*npudir) npudir = "/data/local/tmp/qnn-poc";
    char libdir[512], dspdir[512], syslib[560], htplib[560], rpclib[560], dsp_env[1024];
    const char *e = getenv("Q4_ACCEL_LIBDIR");
    if (e && *e) snprintf(libdir, sizeof(libdir), "%s", e);
    else snprintf(libdir, sizeof(libdir), "%s/lib", npudir);
    e = getenv("Q4_ACCEL_DSPDIR");
    if (e && *e) snprintf(dspdir, sizeof(dspdir), "%s", e);
    else snprintf(dspdir, sizeof(dspdir), "%s/dsp", npudir);
    e = getenv("ADSP_LIBRARY_PATH");
    if (e && strstr(e, dspdir)) snprintf(dsp_env, sizeof(dsp_env), "%s", e);
    else if (e && *e) snprintf(dsp_env, sizeof(dsp_env), "%s:%s", dspdir, e);
    else snprintf(dsp_env, sizeof(dsp_env), "%s", dspdir);
    setenv("ADSP_LIBRARY_PATH", dsp_env, 1);
    snprintf(htplib, sizeof(htplib), "%s/libQnnHtp.so", libdir);
    snprintf(syslib, sizeof(syslib), "%s/libQnnSystem.so", libdir);
    snprintf(rpclib, sizeof(rpclib), "%s/libcdsprpc.so", libdir);
    s->lib_htp = dlopen(htplib, RTLD_NOW | RTLD_LOCAL);
    if (!s->lib_htp) { fprintf(stderr, "%s: dlopen %s failed: %s\n", cfg->tag, htplib, dlerror()); return -1; }
    typedef uint64_t (*get_providers_fn)(const void ***, uint32_t *);
    get_providers_fn get_prov = (get_providers_fn)dlsym(s->lib_htp, "QnnInterface_getProviders");
    if (!get_prov) { fprintf(stderr, "%s: dlsym providers failed\n", cfg->tag); return -1; }
    const void **provs = NULL; uint32_t nprov = 0;
    if (get_prov(&provs, &nprov) != 0 || !provs || nprov == 0 || !provs[0]) {
        fprintf(stderr, "%s: QnnInterface_getProviders failed\n", cfg->tag); return -1;
    }
    s->backend_create = load_ptr(provs[0], Q4_QNN_IFACE_OFF_backendCreate);
    s->device_create = load_ptr(provs[0], Q4_QNN_IFACE_OFF_deviceCreate);
    s->context_from_bin = load_ptr(provs[0], Q4_QNN_IFACE_OFF_contextCreateFromBinary);
    s->graph_retrieve = load_ptr(provs[0], Q4_QNN_IFACE_OFF_graphRetrieve);
    s->graph_execute = load_ptr(provs[0], Q4_QNN_IFACE_OFF_graphExecute);
    s->context_free = load_ptr(provs[0], Q4_QNN_IFACE_OFF_contextFree);
    s->mem_register = load_ptr(provs[0], MOE_QNN_IFACE_OFF_memRegister);
    s->context_get_property = load_ptr(provs[0], MOE_QNN_IFACE_OFF_contextGetProperty);
    s->context_finalize = load_ptr(provs[0], MOE_QNN_IFACE_OFF_contextFinalize);
    if (!s->backend_create || !s->device_create || !s->context_from_bin ||
        !s->graph_retrieve || !s->graph_execute || !s->mem_register ||
        !s->context_get_property || !s->context_finalize) {
        fprintf(stderr, "%s: missing QNN interface function pointer\n", cfg->tag); return -1;
    }
    s->lib_sys = dlopen(syslib, RTLD_NOW | RTLD_LOCAL);
    if (!s->lib_sys) { fprintf(stderr, "%s: dlopen %s failed: %s\n", cfg->tag, syslib, dlerror()); return -1; }
    get_providers_fn get_sys = (get_providers_fn)dlsym(s->lib_sys, "QnnSystemInterface_getProviders");
    if (!get_sys) { fprintf(stderr, "%s: dlsym system providers failed\n", cfg->tag); return -1; }
    const void **sprovs = NULL; uint32_t nsprov = 0;
    if (get_sys(&sprovs, &nsprov) != 0 || !sprovs || nsprov == 0 || !sprovs[0]) {
        fprintf(stderr, "%s: QnnSystemInterface_getProviders failed\n", cfg->tag); return -1;
    }
    s->sys_ctx_create = load_ptr(sprovs[0], Q4_QNN_SYSIFACE_OFF_systemContextCreate);
    s->sys_binary_info = load_ptr(sprovs[0], Q4_QNN_SYSIFACE_OFF_systemContextGetBinaryInfo);
    if (!s->sys_ctx_create || !s->sys_binary_info) {
        fprintf(stderr, "%s: missing QNN system function pointer\n", cfg->tag); return -1;
    }
    s->lib_rpc = dlopen(rpclib, RTLD_NOW | RTLD_LOCAL);
    if (!s->lib_rpc) s->lib_rpc = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!s->lib_rpc) { fprintf(stderr, "%s: dlopen libcdsprpc failed: %s\n", cfg->tag, dlerror()); return -1; }
    s->rpcmem_alloc = (moe_rpcmem_alloc_fn)dlsym(s->lib_rpc, "rpcmem_alloc");
    s->rpcmem_to_fd = (moe_rpcmem_to_fd_fn)dlsym(s->lib_rpc, "rpcmem_to_fd");
    s->rpcmem_free = (moe_rpcmem_free_fn)dlsym(s->lib_rpc, "rpcmem_free");
    if (!s->rpcmem_alloc || !s->rpcmem_to_fd || !s->rpcmem_free) {
        fprintf(stderr, "%s: missing rpcmem symbols\n", cfg->tag); return -1;
    }
    qnn_sys_ctx_create_fn sys_create = (qnn_sys_ctx_create_fn)s->sys_ctx_create;
    if (sys_create(&s->sysctx) != 0 || !s->sysctx) {
        fprintf(stderr, "%s: systemContextCreate failed\n", cfg->tag); return -1;
    }
    qnn_backend_create_fn backend_create = (qnn_backend_create_fn)s->backend_create;
    qnn_device_create_fn device_create = (qnn_device_create_fn)s->device_create;
    uint64_t rc_b = backend_create(NULL, NULL, &s->backend);
    uint64_t rc_d = device_create(NULL, NULL, &s->device);
    if (rc_b != 0 || rc_d != 0) {
        fprintf(stderr, "%s: backend/device create failed rc_b=0x%llx rc_d=0x%llx\n",
                cfg->tag, (unsigned long long)rc_b, (unsigned long long)rc_d);
        return -1;
    }
    if (!s->exit_installed) {
        atexit(s == &g_attn ? attn_npu_report : ffn_npu_report);
        s->exit_installed = 1;
    }
    s->state = 1;
    return 0;
}

static int dense_npu_layer_ok(DenseNpuState *s, const DenseNpuCfg *cfg, uint64_t il) {
    if (il >= 40u) return 0;
    if (!s->all_layers) return il == s->layer;
    if (cfg == &g_attn_cfg && (il % 4u) == 3u) return 0;
    return 1;
}

static void dense_npu_select(DenseNpuState *s, uint64_t il) {
    s->active_layer = (int)il;
    wr_u32(s->in_t, Q4_QNN_TV2_OFF_type, Q4_QNN_TENSOR_TYPE_APP_WRITE);
    wr_u32(s->in_t, Q4_QNN_TV2_OFF_memType, Q4_QNN_TENSORMEMTYPE_RAW);
    wr_ptr(s->in_t, Q4_QNN_TV2_OFF_BUF_DATA, s->in_buf);
    wr_u32(s->in_t, Q4_QNN_TV2_OFF_BUF_SIZE, (uint32_t)s->in_bytes);
    wr_u32(s->out_t, Q4_QNN_TV2_OFF_type, Q4_QNN_TENSOR_TYPE_APP_READ);
    wr_u32(s->out_t, Q4_QNN_TV2_OFF_memType, Q4_QNN_TENSORMEMTYPE_RAW);
    wr_ptr(s->out_t, Q4_QNN_TV2_OFF_BUF_DATA, s->out_buf);
    wr_u32(s->out_t, Q4_QNN_TV2_OFF_BUF_SIZE, (uint32_t)s->out_bytes);
}

static void dense_ctx_free(DenseNpuState *s, DenseCtxData *d) {
    if (d->context && s->context_free) ((moe_ctx_free_fn)s->context_free)(d->context, NULL);
    d->context = NULL; d->graph = NULL; d->valid = 0;
}

static int dense_load_ctx_data(DenseNpuState *s, const DenseNpuCfg *cfg, uint64_t il, DenseCtxData *d) {
    memset(d, 0, sizeof(*d));
    d->il = il;
    double t0 = accel_now_ns();
    char path[640];
    const char *bp = getenv(cfg->bin_env);
    if (bp && *bp && (!s->all_layers || il == s->layer)) {
        snprintf(path, sizeof(path), "%s", bp);
    } else {
        const char *dir = getenv("Q4_NPU_CTX_DIR");
        if (!dir || !*dir) dir = "/data/local/tmp/npu-dense/ctx";
        snprintf(path, sizeof(path), "%s/%s%llu_b1024_a16.htp.bin", dir, cfg->ctx_prefix, (unsigned long long)il);
    }
    size_t bsz = 0;
    uint8_t *bin = accel_read_file(path, &bsz);
    if (!bin) { fprintf(stderr, "%s: cannot read context binary %s\n", cfg->tag, path); return -1; }
    qnn_sys_binary_info_fn sys_info = (qnn_sys_binary_info_fn)s->sys_binary_info;
    const void *info = NULL; uint64_t info_size = 0;
    if (sys_info(s->sysctx, bin, (uint64_t)bsz, &info, &info_size) != 0 || !info) {
        fprintf(stderr, "%s: systemContextGetBinaryInfo failed %s\n", cfg->tag, path); free(bin); return -1;
    }
    uint32_t info_ver = rd_u32(info, Q4_QNN_BININFO_OFF_VERSION);
    size_t off_num_graphs, off_graphs;
    if (info_ver == 1u) { off_num_graphs = Q4_QNN_BININFO_V1_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V1_OFF_graphs; }
    else if (info_ver == 2u) { off_num_graphs = Q4_QNN_BININFO_V2_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V2_OFF_graphs; }
    else { off_num_graphs = Q4_QNN_BININFO_V3_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V3_OFF_graphs; }
    uint32_t ngraphs = rd_u32(info, off_num_graphs);
    const uint8_t *ginfo = NULL;
    memcpy(&ginfo, (const uint8_t *)info + off_graphs, sizeof(ginfo));
    if (ngraphs < 1u || !ginfo) { fprintf(stderr, "%s: binary has no graphs %s\n", cfg->tag, path); free(bin); return -1; }
    const char *graph_name = NULL;
    memcpy(&graph_name, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_NAME, sizeof(graph_name));
    uint32_t num_in = rd_u32(ginfo, Q4_QNN_GRAPHINFO_V1_OFF_NUM_IN);
    uint32_t num_out = rd_u32(ginfo, Q4_QNN_GRAPHINFO_V1_OFF_NUM_OUT);
    const uint8_t *in_meta = NULL; const uint8_t *out_meta = NULL;
    memcpy(&in_meta, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_INPUTS, sizeof(in_meta));
    memcpy(&out_meta, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_OUTPUTS, sizeof(out_meta));
    if (num_in < 1u || num_out < 1u || !in_meta || !out_meta || !graph_name) {
        fprintf(stderr, "%s: bad graph metadata %s\n", cfg->tag, path); free(bin); return -1;
    }
    memcpy(d->in_t, in_meta, Q4_QNN_TENSOR_SIZE);
    memcpy(d->out_t, out_meta, Q4_QNN_TENSOR_SIZE);
    if (rd_u32(d->in_t, Q4_QNN_TENSOR_OFF_VERSION) != Q4_QNN_TENSOR_VERSION_2 ||
        rd_u32(d->out_t, Q4_QNN_TENSOR_OFF_VERSION) != Q4_QNN_TENSOR_VERSION_2 ||
        rd_u32(d->in_t, Q4_QNN_TV2_OFF_dataType) != Q4_QNN_DATATYPE_UFIXED_POINT_16 ||
        rd_u32(d->out_t, Q4_QNN_TV2_OFF_dataType) != Q4_QNN_DATATYPE_UFIXED_POINT_16 ||
        rd_u32(d->in_t, Q4_QNN_TV2_OFF_QUANT_ENC) != Q4_QNN_QUANT_ENCODING_SCALE_OFFSET ||
        rd_u32(d->out_t, Q4_QNN_TV2_OFF_QUANT_ENC) != Q4_QNN_QUANT_ENCODING_SCALE_OFFSET) {
        fprintf(stderr, "%s: unsupported tensor metadata %s\n", cfg->tag, path); free(bin); return -1;
    }
    uint32_t *dip = NULL, *dop = NULL;
    memcpy(&dip, (const uint8_t *)d->in_t + Q4_QNN_TV2_OFF_dimensions, sizeof(dip));
    memcpy(&dop, (const uint8_t *)d->out_t + Q4_QNN_TV2_OFF_dimensions, sizeof(dop));
    uint32_t rin = rd_u32(d->in_t, Q4_QNN_TV2_OFF_rank);
    uint32_t rout = rd_u32(d->out_t, Q4_QNN_TV2_OFF_rank);
    if (rin > 8u) rin = 8u;
    if (rout > 8u) rout = 8u;
    if (dip) memcpy(d->dims_in, dip, rin * sizeof(uint32_t));
    if (dop) memcpy(d->dims_out, dop, rout * sizeof(uint32_t));
    wr_ptr(d->in_t, Q4_QNN_TV2_OFF_dimensions, d->dims_in);
    wr_ptr(d->out_t, Q4_QNN_TV2_OFF_dimensions, d->dims_out);
    d->n_in = tensor_elems(d->in_t);
    d->n_out = tensor_elems(d->out_t);
    if (d->n_in % cfg->in_cols != 0u || d->n_out % cfg->out_rows != 0u ||
        d->n_in / cfg->in_cols != 1024u || d->n_out / cfg->out_rows != 1024u) {
        fprintf(stderr, "%s: expected B=1024 graph got in=%zu out=%zu (expected B*%zu -> B*%zu)\n",
                cfg->tag, d->n_in, d->n_out, cfg->in_cols, cfg->out_rows);
        free(bin); return -1;
    }
    d->in_bytes = d->n_in * 2u;
    d->out_bytes = d->n_out * 2u;
    d->in_scale = rd_f32(d->in_t, Q4_QNN_TV2_OFF_QUANT_SCALE);
    d->in_off = rd_i32(d->in_t, Q4_QNN_TV2_OFF_QUANT_OFFSET);
    d->out_scale = rd_f32(d->out_t, Q4_QNN_TV2_OFF_QUANT_SCALE);
    d->out_off = rd_i32(d->out_t, Q4_QNN_TV2_OFF_QUANT_OFFSET);
    qnn_ctx_from_bin_fn ctx_from_bin = (qnn_ctx_from_bin_fn)s->context_from_bin;
    uint64_t rc_c = ctx_from_bin(s->backend, s->device, NULL, bin, (uint64_t)bsz, &d->context, NULL);
    if (rc_c != 0 || !d->context) {
        fprintf(stderr, "%s: contextCreateFromBinary failed 0x%llx %s\n", cfg->tag, (unsigned long long)rc_c, path);
        free(bin); d->context = NULL; return -1;
    }
    qnn_graph_retrieve_fn graph_retrieve = (qnn_graph_retrieve_fn)s->graph_retrieve;
    uint64_t rc_g = graph_retrieve(d->context, graph_name, &d->graph);
    free(bin);
    if (rc_g != 0 || !d->graph) { fprintf(stderr, "%s: graphRetrieve failed 0x%llx %s\n", cfg->tag, (unsigned long long)rc_g, path); dense_ctx_free(s, d); return -1; }
    d->valid = 1;
    d->load_ms = (accel_now_ns() - t0) / 1e6;
    if (s->verbose) {
        fprintf(stderr, "%s: loaded il=%llu bin=%s graph=%s in_scale=%.9g out_scale=%.9g load_ms=%.1f\n",
                cfg->tag, (unsigned long long)il, path, graph_name, d->in_scale, d->out_scale, d->load_ms);
    }
    return 0;
}

static void dense_adopt(DenseNpuState *s, DenseCtxData *d) {
    if (s->context && s->context_free) ((moe_ctx_free_fn)s->context_free)(s->context, NULL);
    s->context = d->context;
    s->graph = d->graph;
    memcpy(s->in_t, d->in_t, sizeof(s->in_t));
    memcpy(s->out_t, d->out_t, sizeof(s->out_t));
    memcpy(s->dims_in, d->dims_in, sizeof(s->dims_in));
    memcpy(s->dims_out, d->dims_out, sizeof(s->dims_out));
    wr_ptr(s->in_t, Q4_QNN_TV2_OFF_dimensions, s->dims_in);
    wr_ptr(s->out_t, Q4_QNN_TV2_OFF_dimensions, s->dims_out);
    s->n_in = d->n_in; s->n_out = d->n_out;
    s->in_bytes = d->in_bytes; s->out_bytes = d->out_bytes;
    s->in_scale = d->in_scale; s->out_scale = d->out_scale;
    s->in_off = d->in_off; s->out_off = d->out_off;
    s->bctx = 1024u;
    if (!s->in_buf) {
        s->in_buf = calloc(1, s->in_bytes);
        s->out_buf = calloc(1, s->out_bytes);
    }
    s->loaded_layer = (int)d->il;
    s->loads++;
    s->load_ms_total += d->load_ms;
    d->context = NULL; d->graph = NULL; d->valid = 0;
}

static void *dense_prefetch_worker(void *arg) {
    DenseNpuState *s = (DenseNpuState *)arg;
    DenseCtxData d;
    if (dense_load_ctx_data(s, s->pref_cfg, s->pref_il, &d) == 0) {
        s->pref = d;
    } else {
        s->pref.valid = 0;
    }
    return NULL;
}

static int dense_npu_load_layer(DenseNpuState *s, const DenseNpuCfg *cfg, uint64_t il) {
    if (s->loaded_layer == (int)il && s->context) return 0;
    if (npu_free_first_env() && s->context) {
        if (s->context_free) ((moe_ctx_free_fn)s->context_free)(s->context, NULL);
        s->context = NULL; s->graph = NULL; s->loaded_layer = -1;
    }
    if (s->pref_started) {
        pthread_join(s->pref_thread, NULL);
        s->pref_started = 0;
        if (s->pref.valid && s->pref.il == il) {
            dense_adopt(s, &s->pref);
            return 0;
        }
        if (s->pref.valid) dense_ctx_free(s, &s->pref);
        memset(&s->pref, 0, sizeof(s->pref));
    }
    DenseCtxData d;
    if (dense_load_ctx_data(s, cfg, il, &d) != 0) return -1;
    dense_adopt(s, &d);
    return 0;
}

static void dense_prefetch_later(DenseNpuState *s, const DenseNpuCfg *cfg, uint64_t il) {
    if (npu_sync_env()) return;
    if (!s->all_layers || s->pref_started) return;
    if (il >= 40u) return;
    uint64_t next;
    if (cfg == &g_attn_cfg) {
        next = (il % 4u == 2u) ? il + 2u : il + 1u;
        if (next >= 40u || (next % 4u) == 3u) return;
    } else {
        next = il + 1u;
        if (next >= 40u) return;
    }
    s->pref_cfg = cfg;
    s->pref_il = next;
    memset(&s->pref, 0, sizeof(s->pref));
    if (pthread_create(&s->pref_thread, NULL, dense_prefetch_worker, s) == 0) s->pref_started = 1;
}

static int dense_npu_prepare(DenseNpuState *s, const DenseNpuCfg *cfg, uint64_t il, uint64_t B, uint64_t cols) {
    if (!dense_npu_ensure(s, cfg) || !dense_npu_layer_ok(s, cfg, il) || B == 0u || B > 1024u || cols != cfg->in_cols) return 0;
    if (dense_npu_init_lib(s, cfg) != 0) { s->state = -1; return 0; }
    if (dense_npu_load_layer(s, cfg, il) != 0) return 0;
    dense_npu_select(s, il);
    if (B > s->bctx) return 0;
    uint16_t *iq = (uint16_t *)s->in_buf;
    if (iq && B < s->bctx) memset(iq + B * cfg->in_cols, 0, (size_t)(s->bctx - B) * cfg->in_cols * 2u);
    s->prefilling = 1;
    s->prefill_B = B;
    s->quant_row_ns = 0;
    return 1;
}
static void dense_npu_quant_range(DenseNpuState *s, const DenseNpuCfg *cfg, uint64_t t, uint64_t col0, const float *v, uint64_t n) {
    if (!s->prefilling || !v || !s->in_buf || t >= s->prefill_B || col0 + n > cfg->in_cols) return;
    uint16_t *qo = (uint16_t *)s->in_buf + t * cfg->in_cols + col0;
    for (uint64_t i = 0; i < n; ++i) {
        double q = (double)v[i] / (double)s->in_scale - (double)s->in_off;
        long r = lround(q);
        if (r < 0) r = 0;
        if (r > 65535) r = 65535;
        qo[i] = (uint16_t)r;
    }
}
static void dense_npu_quant_row(DenseNpuState *s, const DenseNpuCfg *cfg, uint64_t t, const float *row) {
    if (!s->prefilling || !row || t >= s->prefill_B) return;
    uint64_t t0 = accel_now_ns();
    dense_npu_quant_range(s, cfg, t, 0u, row, cfg->in_cols);
    __atomic_fetch_add(&s->quant_row_ns, (uint64_t)(accel_now_ns() - t0), __ATOMIC_RELAXED);
}
static void dense_npu_done(DenseNpuState *s) { if (s->prefilling) s->prefilling = 0; }

static void *dense_npu_worker(void *arg) {
    DenseNpuState *s = (DenseNpuState *)arg;
    qnn_graph_execute_fn graph_execute = (qnn_graph_execute_fn)s->graph_execute;
    s->npu_t0 = accel_now_ns();
    uint64_t rc = graph_execute(s->graph, s->in_t, 1u, s->out_t, 1u, NULL, NULL);
    s->npu_t1 = accel_now_ns();
    s->rc = rc == 0 ? 0 : 1;
    return NULL;
}
static int dense_npu_start(DenseNpuState *s, const DenseNpuCfg *cfg, uint64_t il, uint64_t B, uint64_t cols) {
    if (!dense_npu_ensure(s, cfg) || !dense_npu_layer_ok(s, cfg, il) || B == 0u || B > 1024u || cols != cfg->in_cols) return 0;
    if (dense_npu_init_lib(s, cfg) != 0) { s->state = -1; return 0; }
    if (dense_npu_load_layer(s, cfg, il) != 0) return 0;
    dense_npu_select(s, il);
    if (B > s->bctx) return 0;
    s->launched = 0;
    s->rc = 1;
    s->launch_t0 = accel_now_ns();
    s->cpu_start_ns = s->launch_t0;
    if (pthread_create(&s->thread, NULL, dense_npu_worker, s) != 0) {
        fprintf(stderr, "%s: pthread_create failed; CPU fallback\n", cfg->tag);
        return 0;
    }
    s->launched = 1;
    return 1;
}
static void dense_npu_maybe_dump(DenseNpuState *s, const DenseNpuCfg *cfg, uint64_t B) {
    const char *dp = getenv(cfg->dump_env);
    if (!dp || !*dp || !s->out_buf) return;
    FILE *f = fopen(dp, "wb");
    if (!f) return;
    const uint16_t *raw = (const uint16_t *)s->out_buf;
    uint64_t total = B * cfg->out_rows;
    for (uint64_t i = 0; i < total; ++i) {
        float v = ((float)raw[i] + (float)s->out_off) * s->out_scale;
        fwrite(&v, sizeof(float), 1u, f);
    }
    fclose(f);
}
static int dense_npu_wait(DenseNpuState *s, const DenseNpuCfg *cfg, uint64_t il, uint64_t B, uint64_t rows, uint64_t cpu0, uint64_t cpu1) {
    if (!s->launched) return 0;
    pthread_join(s->thread, NULL);
    s->launched = 0;
    s->wait_t1 = accel_now_ns();
    s->join_t = s->wait_t1;
    if (s->rc != 0) {
        fprintf(stderr, "%s: graphExecute failed il=%llu rc; CPU fallback\n", cfg->tag, (unsigned long long)il);
        return 0;
    }
    if (rows != cfg->out_rows || B > s->bctx) return 0;
    double npu_ns = s->npu_t1 - s->npu_t0;
    double cpu_ns = (double)cpu1 - (double)cpu0;
    if (cpu_ns < 0.0) cpu_ns = 0.0;
    double o0 = (double)cpu0 > s->npu_t0 ? (double)cpu0 : s->npu_t0;
    double o1 = (double)cpu1 < s->npu_t1 ? (double)cpu1 : s->npu_t1;
    double overlap_ns = o1 > o0 ? o1 - o0 : 0.0;
    double wall_ns = s->wait_t1 - s->launch_t0;
    s->calls++;
    s->totals_npu_ms += npu_ns / 1e6;
    s->totals_cpu_ms += cpu_ns / 1e6;
    s->totals_overlap_ms += overlap_ns / 1e6;
    s->totals_wait_ms += wall_ns / 1e6;
    s->totals_wall_ms += wall_ns / 1e6;
    if (s->verbose) {
        fprintf(stderr, "%s: il=%llu B=%llu npu_ms=%.3f cpu_work_ms=%.3f overlap_ms=%.3f block_ms=%.3f critical_without_overlap_ms=%.3f quant_ms=0.000 dequant_ms=0.000 wall_ms=%.3f\n",
                cfg->tag, (unsigned long long)il, (unsigned long long)B, npu_ns / 1e6, cpu_ns / 1e6,
                overlap_ns / 1e6, wall_ns / 1e6, (npu_ns + cpu_ns - overlap_ns) / 1e6, wall_ns / 1e6);
    }
    dense_npu_maybe_dump(s, cfg, B);
    dense_prefetch_later(s, cfg, il);
    return 1;
}

// HC low-rank projection hooks. Down: x[B,8192] -> y[B,260]. Up: x[B,256] -> y[B,8192].
// Both are opt-in (Q4_HC_NPU_DOWN=1 / Q4_HC_NPU_UP=1); CPU path stays default.
static int hc_npu_run(DenseNpuState *s, const DenseNpuCfg *cfg, uint64_t il, uint64_t B,
                      const float *x, size_t xlen, float *y, size_t ylen) {
    (void)xlen; (void)ylen;
    if (!x || !y || B == 0u || B > 1024u) return 0;
    if (!dense_npu_prepare(s, cfg, il, B, cfg->in_cols)) return 0;
    for (uint64_t t = 0; t < B; ++t)
        dense_npu_quant_range(s, cfg, t, 0u, x + t * cfg->in_cols, cfg->in_cols);
    dense_npu_done(s);
    if (!dense_npu_start(s, cfg, il, B, cfg->in_cols)) return 0;
    if (!dense_npu_wait(s, cfg, il, B, cfg->out_rows, 0u, 1u)) return 0;
    const uint16_t *raw = (const uint16_t *)s->out_buf;
    uint64_t total = B * cfg->out_rows;
    for (uint64_t i = 0; i < total; ++i)
        y[i] = ((float)raw[i] + (float)s->out_off) * s->out_scale;
    return 1;
}
int q4_hc_npu_down(uint64_t is_ffn, uint64_t il, uint64_t B, const float *x, size_t xlen, float *y, size_t ylen) {
    DenseNpuState *s = is_ffn ? &g_hc_fd : &g_hc_ad;
    const DenseNpuCfg *cfg = is_ffn ? &g_hc_fd_cfg : &g_hc_ad_cfg;
    return hc_npu_run(s, cfg, il, B, x, xlen, y, ylen);
}
int q4_hc_npu_up(uint64_t is_ffn, uint64_t il, uint64_t B, const float *x, size_t xlen, float *y, size_t ylen) {
    DenseNpuState *s = is_ffn ? &g_hc_fu : &g_hc_au;
    const DenseNpuCfg *cfg = is_ffn ? &g_hc_fu_cfg : &g_hc_au_cfg;
    return hc_npu_run(s, cfg, il, B, x, xlen, y, ylen);
}

// Attention output hook exports.
int q4_attn_npu_prepare(uint64_t il, uint64_t B, uint64_t cols) {
    return dense_npu_prepare(&g_attn, &g_attn_cfg, il, B, cols);
}
void q4_attn_npu_quant_cols(uint64_t t, uint64_t col0, const float *v, uint64_t n) {
    dense_npu_quant_range(&g_attn, &g_attn_cfg, t, col0, v, n);
}
void q4_attn_npu_quant_row(uint64_t t, const float *row) {
    dense_npu_quant_row(&g_attn, &g_attn_cfg, t, row);
}
void q4_attn_npu_done(void) { dense_npu_done(&g_attn); }
int q4_attn_npu_start(uint64_t il, uint64_t B, uint64_t cols) {
    return dense_npu_start(&g_attn, &g_attn_cfg, il, B, cols);
}
int q4_attn_npu_wait(uint64_t il, uint64_t B, uint64_t rows, uint64_t cpu0, uint64_t cpu1) {
    return dense_npu_wait(&g_attn, &g_attn_cfg, il, B, rows, cpu0, cpu1);
}
const uint16_t *q4_attn_npu_out_i16_data(void) { return (const uint16_t *)g_attn.out_buf; }
float q4_attn_npu_out_i16_scale(void) { return g_attn.out_scale; }
int32_t q4_attn_npu_out_i16_off(void) { return g_attn.out_off; }

// Shared-FFN hook exports.
int q4_ffn_npu_prepare(uint64_t il, uint64_t B, uint64_t cols) {
    return dense_npu_prepare(&g_ffn, &g_ffn_cfg, il, B, cols);
}
void q4_ffn_npu_quant_row(uint64_t t, const float *row) {
    dense_npu_quant_row(&g_ffn, &g_ffn_cfg, t, row);
}
void q4_ffn_npu_done(void) { dense_npu_done(&g_ffn); }
int q4_ffn_npu_start(uint64_t il, uint64_t B, uint64_t cols) {
    return dense_npu_start(&g_ffn, &g_ffn_cfg, il, B, cols);
}
int q4_ffn_npu_pending(uint64_t il) {
    return g_ffn.launched && il == (uint64_t)g_ffn.active_layer ? 1 : 0;
}
void q4_ffn_npu_route_cpu_begin(void) {
    if (g_ffn.launched) g_ffn.cpu_start_ns = accel_now_ns();
}
int q4_ffn_npu_route_wait(uint64_t il, uint64_t B) {
    uint64_t cpu1 = accel_now_ns();
    uint64_t cpu0 = (uint64_t)g_ffn.cpu_start_ns;
    return dense_npu_wait(&g_ffn, &g_ffn_cfg, il, B, g_ffn_cfg.out_rows, cpu0, cpu1);
}
const uint16_t *q4_ffn_npu_out_i16_data(void) { return (const uint16_t *)g_ffn.out_buf; }
float q4_ffn_npu_out_i16_scale(void) { return g_ffn.out_scale; }
int32_t q4_ffn_npu_out_i16_off(void) { return g_ffn.out_off; }
// ---------------------------------------------------------------------------
// Fused B=1024 full-attention graph (Q,K,V -> attention output before gate).
// Opt-in with Q4_FULL_ATTN_NPU=1. One context binary serves all 10 layers.
// Input buffers use QNN's ONNX-converted layout: Q [1024,256,16],
// K/V [1024,256,2]. Output buffer is [1024,16,256].
// ---------------------------------------------------------------------------
#define FA_CTX_DEFAULT "/data/local/tmp/attn_b1024/attn_b1024.htp.bin"
typedef struct {
    int state; // 0 uninit, 1 ready, -1 failed
    int verbose;
    void *lib_htp, *lib_sys;
    void *backend_create, *device_create, *context_from_bin;
    void *graph_retrieve, *graph_execute;
    void *sys_ctx_create, *sys_binary_info;
    void *sysctx, *backend, *device, *context, *graph;
    void *bin; size_t bin_size;
    uint64_t in_t[3][Q4_QNN_TENSOR_SIZE / 8];
    uint64_t out_t[Q4_QNN_TENSOR_SIZE / 8];
    uint16_t *in_buf[3], *out_buf;
    size_t in_n[3], out_n;
    float in_scale[3]; int32_t in_off[3];
    float out_scale; int32_t out_off;
    uint64_t calls;
    double prep_ns, exec_ns, out_ns;
} FullAttnNpu;
static FullAttnNpu g_fa;

static int fa_init(void) {
    if (g_fa.state != 0) return g_fa.state == 1 ? 0 : -1;
    const char *vp = getenv("Q4_FULL_ATTN_NPU_VERBOSE");
    g_fa.verbose = !(vp && vp[0] == '0');
    const char *npudir = getenv("Q4_ACCEL_NPU_DIR");
    if (!npudir || !*npudir) npudir = "/data/local/tmp/qnn-poc";
    char libdir[512], dspdir[512], dsp_env[1024], lib_env[1024], htplib[560], syslib[560];
    const char *e = getenv("Q4_ACCEL_DSPDIR");
    if (e && *e) snprintf(dspdir, sizeof(dspdir), "%s", e);
    else snprintf(dspdir, sizeof(dspdir), "%s/dsp", npudir);
    e = getenv("ADSP_LIBRARY_PATH");
    if (e && *e) snprintf(dsp_env, sizeof(dsp_env), "%s:%s", dspdir, e);
    else snprintf(dsp_env, sizeof(dsp_env), "%s", dspdir);
    setenv("ADSP_LIBRARY_PATH", dsp_env, 1);
    e = getenv("Q4_ACCEL_LIBDIR");
    if (e && *e) snprintf(libdir, sizeof(libdir), "%s", e);
    else snprintf(libdir, sizeof(libdir), "%s/lib", npudir);
    e = getenv("LD_LIBRARY_PATH");
    if (e && *e) snprintf(lib_env, sizeof(lib_env), "%s:%s", libdir, e);
    else snprintf(lib_env, sizeof(lib_env), "%s", libdir);
    setenv("LD_LIBRARY_PATH", lib_env, 1);
    snprintf(htplib, sizeof(htplib), "%s/libQnnHtp.so", libdir);
    snprintf(syslib, sizeof(syslib), "%s/libQnnSystem.so", libdir);
    g_fa.lib_htp = dlopen(htplib, RTLD_NOW | RTLD_LOCAL);
    if (!g_fa.lib_htp) { fprintf(stderr, "fullattn_npu: dlopen %s failed: %s\n", htplib, dlerror()); goto fail; }
    typedef uint64_t (*fa_get_prov_fn)(const void ***, uint32_t *);
    fa_get_prov_fn gp = (fa_get_prov_fn)dlsym(g_fa.lib_htp, "QnnInterface_getProviders");
    const void **provs = NULL; uint32_t np = 0;
    if (!gp || gp(&provs, &np) != 0 || !provs || np == 0 || !provs[0]) {
        fprintf(stderr, "fullattn_npu: QnnInterface_getProviders failed\n"); goto fail;
    }
    g_fa.backend_create = load_ptr(provs[0], Q4_QNN_IFACE_OFF_backendCreate);
    g_fa.device_create = load_ptr(provs[0], Q4_QNN_IFACE_OFF_deviceCreate);
    g_fa.context_from_bin = load_ptr(provs[0], Q4_QNN_IFACE_OFF_contextCreateFromBinary);
    g_fa.graph_retrieve = load_ptr(provs[0], Q4_QNN_IFACE_OFF_graphRetrieve);
    g_fa.graph_execute = load_ptr(provs[0], Q4_QNN_IFACE_OFF_graphExecute);
    g_fa.lib_sys = dlopen(syslib, RTLD_NOW | RTLD_LOCAL);
    if (!g_fa.lib_sys) { fprintf(stderr, "fullattn_npu: dlopen %s failed: %s\n", syslib, dlerror()); goto fail; }
    fa_get_prov_fn gs = (fa_get_prov_fn)dlsym(g_fa.lib_sys, "QnnSystemInterface_getProviders");
    const void **sprovs = NULL; uint32_t nsp = 0;
    if (!gs || gs(&sprovs, &nsp) != 0 || !sprovs || nsp == 0 || !sprovs[0]) {
        fprintf(stderr, "fullattn_npu: QnnSystemInterface_getProviders failed\n"); goto fail;
    }
    g_fa.sys_ctx_create = load_ptr(sprovs[0], Q4_QNN_SYSIFACE_OFF_systemContextCreate);
    g_fa.sys_binary_info = load_ptr(sprovs[0], Q4_QNN_SYSIFACE_OFF_systemContextGetBinaryInfo);
    if (!g_fa.backend_create || !g_fa.device_create || !g_fa.context_from_bin ||
        !g_fa.graph_retrieve || !g_fa.graph_execute || !g_fa.sys_ctx_create || !g_fa.sys_binary_info) {
        fprintf(stderr, "fullattn_npu: missing QNN function pointer\n"); goto fail;
    }
    const char *ctx_path = getenv("Q4_FULL_ATTN_NPU_CTX");
    if (!ctx_path || !*ctx_path) ctx_path = FA_CTX_DEFAULT;
    g_fa.bin = accel_read_file(ctx_path, &g_fa.bin_size);
    if (!g_fa.bin) { fprintf(stderr, "fullattn_npu: cannot read context %s\n", ctx_path); goto fail; }
    qnn_sys_ctx_create_fn sys_create = (qnn_sys_ctx_create_fn)g_fa.sys_ctx_create;
    qnn_sys_binary_info_fn sys_info = (qnn_sys_binary_info_fn)g_fa.sys_binary_info;
    if (sys_create(&g_fa.sysctx) != 0 || !g_fa.sysctx) {
        fprintf(stderr, "fullattn_npu: systemContextCreate failed\n"); goto fail;
    }
    const void *info = NULL; uint64_t isz = 0;
    if (sys_info(g_fa.sysctx, g_fa.bin, (uint64_t)g_fa.bin_size, &info, &isz) != 0 || !info) {
        fprintf(stderr, "fullattn_npu: systemContextGetBinaryInfo failed\n"); goto fail;
    }
    uint32_t iver = rd_u32(info, Q4_QNN_BININFO_OFF_VERSION);
    size_t off_ng, off_graphs;
    if (iver == 1u) { off_ng = Q4_QNN_BININFO_V1_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V1_OFF_graphs; }
    else if (iver == 2u) { off_ng = Q4_QNN_BININFO_V2_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V2_OFF_graphs; }
    else { off_ng = Q4_QNN_BININFO_V3_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V3_OFF_graphs; }
    uint32_t ng = rd_u32(info, off_ng);
    const uint8_t *ginfo = NULL;
    memcpy(&ginfo, (const uint8_t *)info + off_graphs, sizeof(ginfo));
    if (ng < 1u || !ginfo) { fprintf(stderr, "fullattn_npu: no graph\n"); goto fail; }
    const char *gname = NULL;
    memcpy(&gname, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_NAME, sizeof(gname));
    uint32_t nin = rd_u32(ginfo, Q4_QNN_GRAPHINFO_V1_OFF_NUM_IN);
    uint32_t nout = rd_u32(ginfo, Q4_QNN_GRAPHINFO_V1_OFF_NUM_OUT);
    const uint8_t *in_meta = NULL, *out_meta = NULL;
    memcpy(&in_meta, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_INPUTS, sizeof(in_meta));
    memcpy(&out_meta, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_OUTPUTS, sizeof(out_meta));
    if (!gname || nin != 3u || nout != 1u || !in_meta || !out_meta) {
        fprintf(stderr, "fullattn_npu: bad graph metadata nin=%u nout=%u\n", nin, nout); goto fail;
    }
    const size_t want_n[3] = { 1024u * 256u * 16u, 1024u * 256u * 2u, 1024u * 256u * 2u };
    for (uint32_t i = 0; i < 3u; ++i) {
        memcpy(g_fa.in_t[i], in_meta + (size_t)i * Q4_QNN_TENSOR_SIZE, Q4_QNN_TENSOR_SIZE);
        if (rd_u32(g_fa.in_t[i], Q4_QNN_TENSOR_OFF_VERSION) != Q4_QNN_TENSOR_VERSION_2 ||
            rd_u32(g_fa.in_t[i], Q4_QNN_TV2_OFF_dataType) != Q4_QNN_DATATYPE_UFIXED_POINT_16 ||
            rd_u32(g_fa.in_t[i], Q4_QNN_TV2_OFF_QUANT_ENC) != Q4_QNN_QUANT_ENCODING_SCALE_OFFSET) {
            fprintf(stderr, "fullattn_npu: bad input tensor %u metadata\n", i); goto fail;
        }
        g_fa.in_n[i] = tensor_elems(g_fa.in_t[i]);
        if (g_fa.in_n[i] != want_n[i]) {
            fprintf(stderr, "fullattn_npu: bad input %u elems=%zu want=%zu\n", i, g_fa.in_n[i], want_n[i]); goto fail;
        }
        g_fa.in_scale[i] = rd_f32(g_fa.in_t[i], Q4_QNN_TV2_OFF_QUANT_SCALE);
        g_fa.in_off[i] = rd_i32(g_fa.in_t[i], Q4_QNN_TV2_OFF_QUANT_OFFSET);
        g_fa.in_buf[i] = (uint16_t *)calloc(g_fa.in_n[i], 2u);
        if (!g_fa.in_buf[i]) { fprintf(stderr, "fullattn_npu: input alloc failed\n"); goto fail; }
        wr_u32(g_fa.in_t[i], Q4_QNN_TV2_OFF_type, Q4_QNN_TENSOR_TYPE_APP_WRITE);
        wr_u32(g_fa.in_t[i], Q4_QNN_TV2_OFF_memType, Q4_QNN_TENSORMEMTYPE_RAW);
        wr_ptr(g_fa.in_t[i], Q4_QNN_TV2_OFF_BUF_DATA, g_fa.in_buf[i]);
        wr_u32(g_fa.in_t[i], Q4_QNN_TV2_OFF_BUF_SIZE, (uint32_t)(g_fa.in_n[i] * 2u));
    }
    memcpy(g_fa.out_t, out_meta, Q4_QNN_TENSOR_SIZE);
    if (rd_u32(g_fa.out_t, Q4_QNN_TENSOR_OFF_VERSION) != Q4_QNN_TENSOR_VERSION_2 ||
        rd_u32(g_fa.out_t, Q4_QNN_TV2_OFF_dataType) != Q4_QNN_DATATYPE_UFIXED_POINT_16 ||
        rd_u32(g_fa.out_t, Q4_QNN_TV2_OFF_QUANT_ENC) != Q4_QNN_QUANT_ENCODING_SCALE_OFFSET) {
        fprintf(stderr, "fullattn_npu: bad output tensor metadata\n"); goto fail;
    }
    g_fa.out_n = tensor_elems(g_fa.out_t);
    if (g_fa.out_n != want_n[0]) { fprintf(stderr, "fullattn_npu: bad output elems=%zu\n", g_fa.out_n); goto fail; }
    g_fa.out_scale = rd_f32(g_fa.out_t, Q4_QNN_TV2_OFF_QUANT_SCALE);
    g_fa.out_off = rd_i32(g_fa.out_t, Q4_QNN_TV2_OFF_QUANT_OFFSET);
    g_fa.out_buf = (uint16_t *)calloc(g_fa.out_n, 2u);
    if (!g_fa.out_buf) { fprintf(stderr, "fullattn_npu: output alloc failed\n"); goto fail; }
    wr_u32(g_fa.out_t, Q4_QNN_TV2_OFF_type, Q4_QNN_TENSOR_TYPE_APP_READ);
    wr_u32(g_fa.out_t, Q4_QNN_TV2_OFF_memType, Q4_QNN_TENSORMEMTYPE_RAW);
    wr_ptr(g_fa.out_t, Q4_QNN_TV2_OFF_BUF_DATA, g_fa.out_buf);
    wr_u32(g_fa.out_t, Q4_QNN_TV2_OFF_BUF_SIZE, (uint32_t)(g_fa.out_n * 2u));
    qnn_backend_create_fn bc = (qnn_backend_create_fn)g_fa.backend_create;
    qnn_device_create_fn dc = (qnn_device_create_fn)g_fa.device_create;
    qnn_ctx_from_bin_fn cf = (qnn_ctx_from_bin_fn)g_fa.context_from_bin;
    qnn_graph_retrieve_fn gr = (qnn_graph_retrieve_fn)g_fa.graph_retrieve;
    if (bc(NULL, NULL, &g_fa.backend) != 0) { fprintf(stderr, "fullattn_npu: backendCreate failed\n"); goto fail; }
    if (dc(NULL, NULL, &g_fa.device) != 0) { fprintf(stderr, "fullattn_npu: deviceCreate failed\n"); goto fail; }
    if (cf(g_fa.backend, g_fa.device, NULL, g_fa.bin, g_fa.bin_size, &g_fa.context, NULL) != 0) {
        fprintf(stderr, "fullattn_npu: contextCreateFromBinary failed\n"); goto fail;
    }
    if (gr(g_fa.context, gname, &g_fa.graph) != 0 || !g_fa.graph) {
        fprintf(stderr, "fullattn_npu: graphRetrieve failed graph=%s\n", gname); goto fail;
    }
    fprintf(stderr, "fullattn_npu: ready graph=%s Qscale=%.9g Kscale=%.9g Vscale=%.9g Oscale=%.9g\n",
            gname, g_fa.in_scale[0], g_fa.in_scale[1], g_fa.in_scale[2], g_fa.out_scale);
    g_fa.state = 1;
    return 0;
fail:
    g_fa.state = -1;
    return -1;
}

static inline uint16_t fa_quant(float x, float scale, int32_t off) {
    float q = x / scale - (float)off;
    long v = (long)(q >= 0.0f ? q + 0.5f : q - 0.5f);
    if (v < 0) v = 0;
    if (v > 65535) v = 65535;
    return (uint16_t)v;
}

// Q: [B,16,256], K/V: [B,2,256], O: [B,16,256] (normal row-major layouts).
int q4_fullattn_npu_run(const float *Q, const float *K, const float *V, float *O, uint64_t B) {
    if (!Q || !K || !V || !O || B == 0u || B > 1024u) return -1;
    if (g_fa.state == 0 && fa_init() != 0) return -1;
    if (g_fa.state != 1) return -1;
    const size_t T = 1024u;
    double a = accel_now_ns();
    uint16_t *qb = g_fa.in_buf[0], *kb = g_fa.in_buf[1], *vb = g_fa.in_buf[2];
    const float qs = g_fa.in_scale[0], ks = g_fa.in_scale[1], vs = g_fa.in_scale[2];
    const int32_t qo = g_fa.in_off[0], ko = g_fa.in_off[1], vo = g_fa.in_off[2];
    const uint16_t qzq = (uint16_t)(-qo), qzk = (uint16_t)(-ko), qzv = (uint16_t)(-vo);
    for (uint64_t t = 0; t < B; ++t) {
        const float *qt = Q + t * 4096u;
        const float *kt = K + t * 512u;
        const float *vt = V + t * 512u;
        uint16_t *qrow = qb + (size_t)t * 4096u;
        uint16_t *krow = kb + (size_t)t * 512u;
        uint16_t *vrow = vb + (size_t)t * 512u;
        for (uint64_t h = 0; h < 16u; ++h) {
            const float *qh = qt + h * 256u;
            for (uint64_t d = 0; d < 256u; ++d)
                qrow[d * 16u + h] = fa_quant(qh[d], qs, qo);
        }
        for (uint64_t k = 0; k < 2u; ++k) {
            const float *kk = kt + k * 256u;
            const float *vv = vt + k * 256u;
            for (uint64_t d = 0; d < 256u; ++d) {
                krow[d * 2u + k] = fa_quant(kk[d], ks, ko);
                vrow[d * 2u + k] = fa_quant(vv[d], vs, vo);
            }
        }
    }
    for (uint64_t t = B; t < T; ++t) {
        uint16_t *qrow = qb + (size_t)t * 4096u;
        uint16_t *krow = kb + (size_t)t * 512u;
        uint16_t *vrow = vb + (size_t)t * 512u;
        for (size_t i = 0; i < 4096u; ++i) qrow[i] = qzq;
        for (size_t i = 0; i < 512u; ++i) { krow[i] = qzk; vrow[i] = qzv; }
    }
    double b = accel_now_ns();
    qnn_graph_execute_fn ge = (qnn_graph_execute_fn)g_fa.graph_execute;
    uint64_t rc = ge(g_fa.graph, (const void *)g_fa.in_t, 3u, (void *)g_fa.out_t, 1u, NULL, NULL);
    double c = accel_now_ns();
    if (rc != 0) {
        fprintf(stderr, "fullattn_npu: graphExecute failed rc=0x%x\n", (unsigned)rc);
        return -1;
    }
    const uint16_t *ob = g_fa.out_buf;
    const float os = g_fa.out_scale;
    const int32_t oo = g_fa.out_off;
    const uint64_t total = B * 4096u;
    for (uint64_t i = 0; i < total; ++i)
        O[i] = ((float)ob[i] + (float)oo) * os;
    double d = accel_now_ns();
    g_fa.calls++;
    g_fa.prep_ns += (b - a);
    g_fa.exec_ns += (c - b);
    g_fa.out_ns += (d - c);
    if (g_fa.verbose) {
        fprintf(stderr, "fullattn_npu: call=%llu B=%llu prep_ms=%.3f exec_ms=%.3f out_ms=%.3f total_ms=%.3f\n",
                (unsigned long long)g_fa.calls, (unsigned long long)B,
                (b - a) / 1e6, (c - b) / 1e6, (d - c) / 1e6, (d - a) / 1e6);
    }
    return 0;
}
