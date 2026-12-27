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
#include <dlfcn.h>
#include <unistd.h>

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
    if (e && *e) snprintf(dsp_env, sizeof(dsp_env), "%s:%s", dspdir, e);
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
    if (e && *e) snprintf(dsp_env, sizeof(dsp_env), "%s:%s", dspdir, e);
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
// One routed MoE block on the NPU: CPU does routing, NPU runs gate+up+down
// for the selected experts. Enabled with Q4_MOE_NPU_BLOCK=<layer>, currently
// only layer 11 with the prebuilt B64 W8 block contexts.
typedef struct {
    int state; // 0 uninit, 1 ready, -1 failed
    void *lib_htp, *lib_sys;
    void *backend_create, *device_create, *context_from_bin, *context_free;
    void *graph_retrieve, *graph_execute, *sys_ctx_create, *sys_binary_info;
    void *sysctx, *backend, *device;
    char graph_name[128];
    uint64_t in_t[Q4_QNN_TENSOR_SIZE / 8];
    uint64_t out_t[Q4_QNN_TENSOR_SIZE / 8];
    size_t n_in, n_out, bg;
    float in_scale, out_scale;
    int32_t in_off, out_off;
    uint16_t *iq;
    uint16_t *oq;
} BlkState;
static BlkState g_blk;

static int blk_qnn_init(void) {
    if (g_blk.state != 0) return g_blk.state == 1 ? 0 : -1;
    const char *npudir = getenv("Q4_ACCEL_NPU_DIR");
    if (!npudir || !*npudir) npudir = "/data/local/tmp/qnn-poc";
    char htplib[512], syslib[512];
    snprintf(htplib, sizeof(htplib), "%s/lib/libQnnHtp.so", npudir);
    snprintf(syslib, sizeof(syslib), "%s/lib/libQnnSystem.so", npudir);
    g_blk.lib_htp = dlopen(htplib, RTLD_NOW | RTLD_LOCAL);
    if (!g_blk.lib_htp) { fprintf(stderr, "moe_npu_block: dlopen %s failed: %s\n", htplib, dlerror()); g_blk.state = -1; return -1; }
    typedef uint64_t (*get_providers_fn)(const void ***, uint32_t *);
    get_providers_fn get_prov = (get_providers_fn)dlsym(g_blk.lib_htp, "QnnInterface_getProviders");
    const void **provs = NULL; uint32_t nprov = 0;
    if (!get_prov || get_prov(&provs, &nprov) != 0 || !provs || nprov == 0 || !provs[0]) { g_blk.state = -1; return -1; }
    g_blk.backend_create = load_ptr(provs[0], Q4_QNN_IFACE_OFF_backendCreate);
    g_blk.device_create = load_ptr(provs[0], Q4_QNN_IFACE_OFF_deviceCreate);
    g_blk.context_from_bin = load_ptr(provs[0], Q4_QNN_IFACE_OFF_contextCreateFromBinary);
    g_blk.context_free = load_ptr(provs[0], Q4_QNN_IFACE_OFF_contextFree);
    g_blk.graph_retrieve = load_ptr(provs[0], Q4_QNN_IFACE_OFF_graphRetrieve);
    g_blk.graph_execute = load_ptr(provs[0], Q4_QNN_IFACE_OFF_graphExecute);
    if (!g_blk.backend_create || !g_blk.device_create || !g_blk.context_from_bin ||
        !g_blk.context_free || !g_blk.graph_retrieve || !g_blk.graph_execute) { g_blk.state = -1; return -1; }
    g_blk.lib_sys = dlopen(syslib, RTLD_NOW | RTLD_LOCAL);
    if (!g_blk.lib_sys) { g_blk.state = -1; return -1; }
    get_providers_fn get_sys = (get_providers_fn)dlsym(g_blk.lib_sys, "QnnSystemInterface_getProviders");
    const void **sprovs = NULL; uint32_t nsprov = 0;
    if (!get_sys || get_sys(&sprovs, &nsprov) != 0 || !sprovs || nsprov == 0 || !sprovs[0]) { g_blk.state = -1; return -1; }
    g_blk.sys_ctx_create = load_ptr(sprovs[0], Q4_QNN_SYSIFACE_OFF_systemContextCreate);
    g_blk.sys_binary_info = load_ptr(sprovs[0], Q4_QNN_SYSIFACE_OFF_systemContextGetBinaryInfo);
    qnn_sys_ctx_create_fn sys_create = (qnn_sys_ctx_create_fn)g_blk.sys_ctx_create;
    qnn_backend_create_fn backend_create = (qnn_backend_create_fn)g_blk.backend_create;
    qnn_device_create_fn device_create = (qnn_device_create_fn)g_blk.device_create;
    if (sys_create(&g_blk.sysctx) != 0 || backend_create(NULL, NULL, &g_blk.backend) != 0 ||
        device_create(NULL, NULL, &g_blk.device) != 0) { g_blk.state = -1; return -1; }
    g_blk.state = 1;
    return 0;
}

static void blk_ctx_path(char *buf, size_t cap, uint64_t e) {
    const char *dir = getenv("Q4_MOE_NPU_CTX_DIR");
    if (!dir || !*dir) dir = "/data/local/tmp/qnn-expert/ctx/l11_blk11_b64_fix";
    snprintf(buf, cap, "%s/real_blk11_e%llu_b64.htp.bin", dir, (unsigned long long)e);
}

int q4_accel_block_moe(uint64_t il, const float *x, uint64_t B,
                       const uint16_t *ids, const float *gw, float *out) {
    const char *be = getenv("Q4_MOE_NPU_BLOCK");
    if (!be || !*be || (uint64_t)atoi(be) != il) return -1;
    if (il != 11u) { fprintf(stderr, "moe_npu_block: only layer 11 is built\n"); return -1; }
    if (blk_qnn_init() != 0) { fprintf(stderr, "moe_npu_block: QNN init failed; CPU fallback\n"); return -1; }
    double t0 = accel_now_ns();
    // Metadata/scales come from the first block context binary.
    char path[640];
    blk_ctx_path(path, sizeof path, 0);
    size_t bsz = 0;
    uint8_t *bin = accel_read_file(path, &bsz);
    if (!bin) { fprintf(stderr, "moe_npu_block: cannot read %s\n", path); return -1; }
    const void *info = NULL; uint64_t info_size = 0;
    qnn_sys_binary_info_fn sys_info = (qnn_sys_binary_info_fn)g_blk.sys_binary_info;
    if (sys_info(g_blk.sysctx, bin, (uint64_t)bsz, &info, &info_size) != 0 || !info) {
        fprintf(stderr, "moe_npu_block: getBinaryInfo failed\n"); free(bin); return -1;
    }
    uint32_t info_ver = rd_u32(info, Q4_QNN_BININFO_OFF_VERSION);
    size_t off_num_graphs, off_graphs;
    if (info_ver == 1u) { off_num_graphs = Q4_QNN_BININFO_V1_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V1_OFF_graphs; }
    else if (info_ver == 2u) { off_num_graphs = Q4_QNN_BININFO_V2_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V2_OFF_graphs; }
    else { off_num_graphs = Q4_QNN_BININFO_V3_OFF_numGraphs; off_graphs = Q4_QNN_BININFO_V3_OFF_graphs; }
    uint32_t ngraphs = rd_u32(info, off_num_graphs);
    const uint8_t *ginfo = NULL;
    memcpy(&ginfo, (const uint8_t *)info + off_graphs, sizeof(ginfo));
    if (ngraphs < 1u || !ginfo) { fprintf(stderr, "moe_npu_block: no graphs\n"); free(bin); return -1; }
    const char *graph_name = NULL;
    memcpy(&graph_name, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_NAME, sizeof(graph_name));
    if (!graph_name) { free(bin); return -1; }
    snprintf(g_blk.graph_name, sizeof g_blk.graph_name, "%s", graph_name);
    const uint8_t *in_meta = NULL; const uint8_t *out_meta = NULL;
    memcpy(&in_meta, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_INPUTS, sizeof(in_meta));
    memcpy(&out_meta, ginfo + Q4_QNN_GRAPHINFO_V1_OFF_OUTPUTS, sizeof(out_meta));
    if (!in_meta || !out_meta) { free(bin); return -1; }
    memcpy(g_blk.in_t, in_meta, Q4_QNN_TENSOR_SIZE);
    memcpy(g_blk.out_t, out_meta, Q4_QNN_TENSOR_SIZE);
    g_blk.n_in = tensor_elems(g_blk.in_t);
    g_blk.n_out = tensor_elems(g_blk.out_t);
    if (g_blk.n_in != g_blk.n_out || g_blk.n_in % 2048u != 0u) { free(bin); return -1; }
    g_blk.bg = g_blk.n_in / 2048u;
    g_blk.in_scale = rd_f32(g_blk.in_t, Q4_QNN_TV2_OFF_QUANT_SCALE);
    g_blk.in_off = rd_i32(g_blk.in_t, Q4_QNN_TV2_OFF_QUANT_OFFSET);
    g_blk.out_scale = rd_f32(g_blk.out_t, Q4_QNN_TV2_OFF_QUANT_SCALE);
    g_blk.out_off = rd_i32(g_blk.out_t, Q4_QNN_TV2_OFF_QUANT_OFFSET);
    free(bin);
    const size_t bg = g_blk.bg;
    g_blk.iq = (uint16_t *)calloc(g_blk.n_in, sizeof(uint16_t));
    g_blk.oq = (uint16_t *)calloc(g_blk.n_out, sizeof(uint16_t));
    uint16_t *qx = (uint16_t *)malloc((size_t)B * 2048u * sizeof(uint16_t));
    uint16_t *etok = (uint16_t *)malloc((size_t)B * 8u * sizeof(uint16_t));
    float *ew = (float *)malloc((size_t)B * 8u * sizeof(float));
    float *acc = (float *)calloc((size_t)B * 2048u, sizeof(float));
    if (!g_blk.iq || !g_blk.oq || !qx || !etok || !ew || !acc) {
        fprintf(stderr, "moe_npu_block: alloc failed\n");
        free(g_blk.iq); free(g_blk.oq); free(qx); free(etok); free(ew); free(acc); g_blk.iq = g_blk.oq = NULL; return -1;
    }
    // Pre-quantize all B input rows once with the shared block activation scale.
    for (uint64_t t = 0; t < B; ++t) {
        const float *xt = x + t * 2048u;
        uint16_t *qt = qx + t * 2048u;
        for (size_t i = 0; i < 2048u; ++i) {
            double q = (double)xt[i] / (double)g_blk.in_scale - (double)g_blk.in_off;
            long r = (long)(q >= 0.0 ? q + 0.5 : q - 0.5);
            if (r < 0) r = 0; if (r > 65535) r = 65535;
            qt[i] = (uint16_t)r;
        }
    }
    uint64_t eoff[257]; memset(eoff, 0, sizeof eoff);
    for (uint64_t i = 0; i < B * 8u; ++i) eoff[ids[i] + 1u]++;
    for (uint64_t e = 0; e < 256u; ++e) eoff[e + 1u] += eoff[e];
    uint64_t epos[256]; memset(epos, 0, sizeof epos);
    for (uint64_t t = 0; t < B; ++t) {
        for (uint64_t k = 0; k < 8u; ++k) {
            uint64_t e = ids[t * 8u + k];
            uint64_t idx = eoff[e] + epos[e]++;
            etok[idx] = (uint16_t)t;
            ew[idx] = gw[t * 8u + k];
        }
    }
    // Preflight: every selected expert must have a context file.
    uint64_t distinct = 0;
    for (uint64_t e = 0; e < 256u; ++e) {
        if (eoff[e + 1u] == eoff[e]) continue;
        blk_ctx_path(path, sizeof path, e);
        if (access(path, R_OK) != 0) {
            fprintf(stderr, "moe_npu_block: missing %s; CPU fallback\n", path);
            free(g_blk.iq); free(g_blk.oq); free(qx); free(etok); free(ew); free(acc); g_blk.iq = g_blk.oq = NULL;
            return -1;
        }
        distinct++;
    }
    wr_u32(g_blk.in_t, Q4_QNN_TV2_OFF_type, Q4_QNN_TENSOR_TYPE_APP_WRITE);
    wr_u32(g_blk.in_t, Q4_QNN_TV2_OFF_memType, Q4_QNN_TENSORMEMTYPE_RAW);
    wr_ptr(g_blk.in_t, Q4_QNN_TV2_OFF_BUF_DATA, g_blk.iq);
    wr_u32(g_blk.in_t, Q4_QNN_TV2_OFF_BUF_SIZE, (uint32_t)(g_blk.n_in * 2u));
    wr_u32(g_blk.out_t, Q4_QNN_TV2_OFF_type, Q4_QNN_TENSOR_TYPE_APP_READ);
    wr_u32(g_blk.out_t, Q4_QNN_TV2_OFF_memType, Q4_QNN_TENSORMEMTYPE_RAW);
    wr_ptr(g_blk.out_t, Q4_QNN_TV2_OFF_BUF_DATA, g_blk.oq);
    wr_u32(g_blk.out_t, Q4_QNN_TV2_OFF_BUF_SIZE, (uint32_t)(g_blk.n_out * 2u));
    qnn_ctx_from_bin_fn ctx_from_bin = (qnn_ctx_from_bin_fn)g_blk.context_from_bin;
    void (*ctx_free)(void *, void *) = (void (*)(void *, void *))g_blk.context_free;
    qnn_graph_retrieve_fn graph_retrieve = (qnn_graph_retrieve_fn)g_blk.graph_retrieve;
    qnn_graph_execute_fn graph_execute = (qnn_graph_execute_fn)g_blk.graph_execute;
    double ctx_ms = 0.0, exec_ms = 0.0;
    uint64_t passes = 0;
    for (uint64_t e = 0; e < 256u; ++e) {
        uint64_t cnt = eoff[e + 1u] - eoff[e];
        if (!cnt) continue;
        blk_ctx_path(path, sizeof path, e);
        size_t n = 0;
        uint8_t *cb = accel_read_file(path, &n);
        if (!cb) { fprintf(stderr, "moe_npu_block: read fail %s\n", path); goto fail; }
        double a0 = accel_now_ns();
        void *ctx = NULL, *graph = NULL;
        char gname[128];
        snprintf(gname, sizeof gname, "real_blk11_e%llu_b64", (unsigned long long)e);
        if (ctx_from_bin(g_blk.backend, g_blk.device, NULL, cb, (uint64_t)n, &ctx, NULL) != 0 || !ctx ||
            graph_retrieve(ctx, gname, &graph) != 0 || !graph) {
            fprintf(stderr, "moe_npu_block: context create failed e=%llu\n", (unsigned long long)e);
            if (ctx) ctx_free(ctx, NULL);
            free(cb); goto fail;
        }
        free(cb);
        ctx_ms += (accel_now_ns() - a0) / 1e6;
        const uint16_t *toks = etok + eoff[e];
        const float *wg = ew + eoff[e];
        uint64_t np = (cnt + bg - 1u) / bg;
        for (uint64_t p = 0; p < np; ++p) {
            memset(g_blk.iq, 0, g_blk.n_in * 2u);
            uint64_t base = p * bg;
            uint64_t lim = cnt - base; if (lim > bg) lim = bg;
            for (uint64_t ss = 0; ss < lim; ++ss) {
                uint64_t t = toks[base + ss];
                memcpy(g_blk.iq + ss * 2048u, qx + t * 2048u, 2048u * sizeof(uint16_t));
            }
            double e0 = accel_now_ns();
            uint64_t rc = graph_execute(graph, g_blk.in_t, 1u, g_blk.out_t, 1u, NULL, NULL);
            double e1 = accel_now_ns();
            if (rc != 0) {
                fprintf(stderr, "moe_npu_block: graphExecute failed rc=0x%x e=%llu\n", (unsigned)rc, (unsigned long long)e);
                ctx_free(ctx, NULL); goto fail;
            }
            exec_ms += (e1 - e0) / 1e6;
            passes++;
            for (uint64_t ss = 0; ss < lim; ++ss) {
                uint64_t t = toks[base + ss];
                float g = wg[base + ss];
                float *ot = acc + t * 2048u;
                const uint16_t *yq = g_blk.oq + ss * 2048u;
                for (size_t i = 0; i < 2048u; ++i)
                    ot[i] += g * (((float)yq[i] + (float)g_blk.out_off) * g_blk.out_scale);
            }
        }
        ctx_free(ctx, NULL);
    }
    for (uint64_t i = 0; i < B * 2048u; ++i) out[i] += acc[i];
    {
        const char *vp = getenv("Q4_MOE_NPU_BLOCK_VERBOSE");
        if (!vp || vp[0] != '0') {
            double ms = (accel_now_ns() - t0) / 1e6;
            fprintf(stderr, "moe_npu_block: layer=%llu B=%llu experts=%llu passes=%llu bg=%zu total_ms=%.1f ctx_ms=%.1f exec_ms=%.1f\n",
                    (unsigned long long)il, (unsigned long long)B, (unsigned long long)distinct,
                    (unsigned long long)passes, bg, ms, ctx_ms, exec_ms);
        }
    }
    free(g_blk.iq); free(g_blk.oq); free(qx); free(etok); free(ew); free(acc);
    g_blk.iq = g_blk.oq = NULL;
    return 0;
fail:
    free(g_blk.iq); free(g_blk.oq); free(qx); free(etok); free(ew); free(acc);
    g_blk.iq = g_blk.oq = NULL;
    return -1;
}
