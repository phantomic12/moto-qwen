/* Standalone QNN HTP probe for dense QKV / shared-FFN shapes.
 *
 * usage:
 *   qnn_dense_probe exec <ctx.bin> <x.f32> <B> <layers> <macs_per_token> <iters> [out.f32]
 *       Runs the one-layer graph <ctx.bin> iters times for batch B.  Prints
 *       per-call median/mean/min, one-layer GMAC/s and the time for <layers>
 *       calls (the dense section of one chunk).
 *   qnn_dense_probe move <ctx.bin> <reps>
 *       Creates the context <reps> times with DEFER_GRAPH_INIT, asks QNN for the
 *       weights buffer size, allocates the rpcmem DMA buffer, registers it as
 *       QNN_HTP_MEM_WEIGHTS_BUFFER and times contextFinalize (copy of weights
 *       into the NPU weights buffer).  Sums the copy time for <reps> layers.
 *   qnn_dense_probe ufs <file> <bytes> [trials]
 *       Drops the page cache for the range with posix_fadvise(DONTNEED), then
 *       streams <bytes> with 4 MiB pread calls and prints GB/s for each trial.
 *   qnn_dense_probe overlap <ctx.bin> <x.f32> <B> <npu_iters> <target_ms>
 *       Runs a 4-thread CPU norm dummy (18 rows x 8192 floats, RMS norm +
 *       scale) sized to target_ms by itself: CPU alone, NPU alone (<npu_iters>
 *       graph calls), and both started together.  Prints all three wall times.
 *
 * Input x.f32 is quantized with the graph input scale/offset; output is
 * dequantized only if an out path is given (not needed for timing).
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdarg.h>
#include <pthread.h>

#include "QnnInterface.h"
#include "QnnTypes.h"
#include "QnnContext.h"
#include "QnnGraph.h"
#include "QnnBackend.h"
#include "QnnDevice.h"
#include "QnnMem.h"
#include "HTP/QnnHtpContext.h"
#include "HTP/QnnHtpMem.h"
#include "System/QnnSystemInterface.h"
#include "System/QnnSystemContext.h"

#ifndef RPCMEM_HEAP_ID_SYSTEM
#define RPCMEM_HEAP_ID_SYSTEM 25
#endif
#ifndef RPCMEM_DEFAULT_FLAGS
#define RPCMEM_DEFAULT_FLAGS 1
#endif

typedef Qnn_ErrorHandle_t (*get_providers_fn)(const QnnInterface_t ***, uint32_t *);
typedef Qnn_ErrorHandle_t (*get_sys_providers_fn)(const QnnSystemInterface_t ***, uint32_t *);
typedef void *(*rpcmem_alloc_fn)(int, uint32_t, int);
typedef int (*rpcmem_to_fd_fn)(void *);
typedef void (*rpcmem_free_fn)(void *);

static void qnn_log_cb(const char *fmt, QnnLog_Level_t level, uint64_t timestamp, va_list args) {
    (void)level; (void)timestamp;
    vfprintf(stderr, fmt, args);
}
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

typedef struct {
    QNN_INTERFACE_VER_TYPE qnn;
    QNN_SYSTEM_INTERFACE_VER_TYPE qsys;
    Qnn_BackendHandle_t backend;
    Qnn_DeviceHandle_t device;
} qnn_env_t;

static void *read_file(const char *path, long *n_out);
static int qnn_open(qnn_env_t *e, void **htp_out, void **sys_out) {
    void *htp = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
    if (!htp) { printf("[error] dlopen HTP: %s\n", dlerror()); return 1; }
    get_providers_fn gp = (get_providers_fn)dlsym(htp, "QnnInterface_getProviders");
    const QnnInterface_t **provs = NULL; uint32_t np = 0;
    if (!gp || gp(&provs, &np) != QNN_SUCCESS || !provs || !np) { printf("[error] getProviders\n"); return 1; }
    e->qnn = provs[0]->QNN_INTERFACE_VER_NAME;
    void *syslib = dlopen("libQnnSystem.so", RTLD_NOW | RTLD_LOCAL);
    if (!syslib) { printf("[error] dlopen System: %s\n", dlerror()); return 1; }
    get_sys_providers_fn gs = (get_sys_providers_fn)dlsym(syslib, "QnnSystemInterface_getProviders");
    const QnnSystemInterface_t **sp = NULL; uint32_t nsp = 0;
    if (!gs || gs(&sp, &nsp) != QNN_SUCCESS || !sp || !nsp) { printf("[error] getSysProviders\n"); return 1; }
    e->qsys = sp[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
    Qnn_LogHandle_t logger = NULL;
    if (getenv("QNN_LOG") && e->qnn.logCreate) {
        e->qnn.logCreate(qnn_log_cb, QNN_LOG_LEVEL_VERBOSE, &logger);
    }
    if (e->qnn.backendCreate(logger, NULL, &e->backend) != QNN_SUCCESS) { printf("[error] backendCreate\n"); return 1; }
    const char *opp = getenv("QNN_OP_PKG");
    if (opp && opp[0]) {
        const char *iface = getenv("QNN_OP_PKG_IFACE");
        if (!iface || !iface[0]) iface = "bloodInterfaceProvider";
        const char *tgt = getenv("QNN_OP_PKG_TARGET");
        if (!tgt || !tgt[0]) tgt = "HTP";
        Qnn_ErrorHandle_t rc;
        if (getenv("QNN_OP_PKG_BIN") && e->qnn.backendRegisterOpPackageFromBinary) {
            long bn = 0;
            void *bb = read_file(opp, &bn);
            if (!bb || bn <= 0) { printf("[error] read op pkg\n"); return 1; }
            rc = e->qnn.backendRegisterOpPackageFromBinary(e->backend, bb, (uint64_t)bn, iface, tgt);
            printf("[oppkg] bin=%s bytes=%ld iface=%s target=%s rc=0x%lx\n", opp, bn, iface, tgt, (unsigned long)rc);
        } else {
            rc = e->qnn.backendRegisterOpPackage(e->backend, opp, iface, tgt);
            printf("[oppkg] path=%s iface=%s target=%s rc=0x%lx\n", opp, iface, tgt, (unsigned long)rc);
        }
        if (rc != QNN_SUCCESS) return 1;
    }
    if (e->qnn.deviceCreate(NULL, NULL, &e->device) != QNN_SUCCESS) { printf("[error] deviceCreate\n"); return 1; }
    *htp_out = htp; *sys_out = syslib;
    return 0;
}
static void qnn_close(qnn_env_t *e) {
    if (e->device) e->qnn.deviceFree(e->device);
    if (e->backend) e->qnn.backendFree(e->backend);
}
static void *read_file(const char *path, long *n_out) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    void *buf = malloc((size_t)n);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) { perror(path); fclose(f); free(buf); return NULL; }
    fclose(f); *n_out = n; return buf;
}
typedef struct { char name[256]; size_t n_in, n_out; Qnn_Tensor_t in_t, out_t; } graph_info_t;
static int get_graph_info(qnn_env_t *e, void *bin, size_t n, graph_info_t *g) {
    QnnSystemContext_Handle_t sc = NULL;
    if (e->qsys.systemContextCreate(&sc) != QNN_SUCCESS) return 1;
    const QnnSystemContext_BinaryInfo_t *info = NULL;
    Qnn_ContextBinarySize_t isz = 0;
    if (e->qsys.systemContextGetBinaryInfo(sc, bin, n, &info, &isz) != QNN_SUCCESS || !info) return 1;
    const QnnSystemContext_GraphInfo_t *gi = NULL; uint32_t ng = 0;
    if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) {
        ng = info->contextBinaryInfoV1.numGraphs; gi = info->contextBinaryInfoV1.graphs;
    } else if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
        ng = info->contextBinaryInfoV2.numGraphs; gi = info->contextBinaryInfoV2.graphs;
    } else {
        ng = info->contextBinaryInfoV3.numGraphs; gi = info->contextBinaryInfoV3.graphs;
    }
    if (ng < 1 || !gi) return 1;
    snprintf(g->name, sizeof(g->name), "%s", gi->graphInfoV1.graphName);
    g->in_t = gi->graphInfoV1.graphInputs[0];
    g->out_t = gi->graphInfoV1.graphOutputs[0];
    g->n_in = 1; g->n_out = 1;
    for (uint32_t i = 0; i < g->in_t.v2.rank; ++i) g->n_in *= (size_t)g->in_t.v2.dimensions[i];
    for (uint32_t i = 0; i < g->out_t.v2.rank; ++i) g->n_out *= (size_t)g->out_t.v2.dimensions[i];
    return 0;
}

static int cmd_exec(const char *ctx_path, const char *x_path, uint64_t B, uint64_t layers, double macs_per_token, int iters, const char *out_path) {
    qnn_env_t e; void *htp = NULL, *sys = NULL;
    if (qnn_open(&e, &htp, &sys)) return 1;
    long n = 0; void *bin = read_file(ctx_path, &n);
    if (!bin) return 1;
    graph_info_t gi;
    if (get_graph_info(&e, bin, (size_t)n, &gi)) { printf("[error] graph info\n"); return 1; }
    printf("[ctx] %s bytes=%ld graph=%s in_elems=%zu out_elems=%zu\n", ctx_path, n, gi.name, gi.n_in, gi.n_out);
    if (gi.n_in != B * 2048ull) { printf("[error] input elems %zu != B*2048 %llu\n", gi.n_in, (unsigned long long)(B * 2048)); return 1; }
    float in_scale = gi.in_t.v2.quantizeParams.scaleOffsetEncoding.scale;
    int32_t in_off = gi.in_t.v2.quantizeParams.scaleOffsetEncoding.offset;
    float out_scale = gi.out_t.v2.quantizeParams.scaleOffsetEncoding.scale;
    int32_t out_off = gi.out_t.v2.quantizeParams.scaleOffsetEncoding.offset;

    double t0 = now_ms();
    Qnn_ContextHandle_t ctx = NULL;
    if (e.qnn.contextCreateFromBinary(e.backend, e.device, NULL, bin, (size_t)n, &ctx, NULL) != QNN_SUCCESS) {
        printf("[error] contextCreateFromBinary\n"); return 1;
    }
    Qnn_GraphHandle_t graph = NULL;
    if (e.qnn.graphRetrieve(ctx, gi.name, &graph) != QNN_SUCCESS) { printf("[error] graphRetrieve\n"); return 1; }
    double t1 = now_ms();
    free(bin); bin = NULL;

    size_t in_bytes = gi.n_in * 2, out_bytes = gi.n_out * 2;
    void *in_buf = calloc(1, in_bytes);
    void *out_buf = calloc(1, out_bytes);
    float *x = (float *)calloc(gi.n_in, sizeof(float));
    if (!in_buf || !out_buf || !x) { printf("[error] alloc\n"); return 1; }
    FILE *xf = fopen(x_path, "rb");
    if (!xf || fread(x, sizeof(float), gi.n_in, xf) != gi.n_in) { perror(x_path); return 1; }
    fclose(xf);
    for (size_t i = 0; i < gi.n_in; ++i) {
        double q = (double)x[i] / (double)in_scale - (double)in_off;
        long r = lround(q);
        if (r < 0) r = 0;
        if (r > 65535) r = 65535;
        if (gi.in_t.v2.dataType == QNN_DATATYPE_UFIXED_POINT_8) { ((uint8_t *)in_buf)[i] = (uint8_t)r; if (r > 255) ((uint8_t *)in_buf)[i] = 255; }
        else ((uint16_t *)in_buf)[i] = (uint16_t)r;
    }
    gi.in_t.v2.type = QNN_TENSOR_TYPE_APP_WRITE;
    gi.in_t.v2.memType = QNN_TENSORMEMTYPE_RAW;
    gi.in_t.v2.clientBuf.data = in_buf;
    gi.in_t.v2.clientBuf.dataSize = (uint32_t)in_bytes;
    gi.out_t.v2.type = QNN_TENSOR_TYPE_APP_READ;
    gi.out_t.v2.memType = QNN_TENSORMEMTYPE_RAW;
    gi.out_t.v2.clientBuf.data = out_buf;
    gi.out_t.v2.clientBuf.dataSize = (uint32_t)out_bytes;
    Qnn_Tensor_t inputs[1] = { gi.in_t }, outputs[1] = { gi.out_t };

    double a = now_ms();
    Qnn_ErrorHandle_t rc = e.qnn.graphExecute(graph, inputs, 1, outputs, 1, NULL, NULL);
    double b = now_ms();
    if (rc != QNN_SUCCESS) { printf("[error] first graphExecute rc=0x%lx\n", (unsigned long)rc); return 1; }
    double *times = malloc(sizeof(double) * (size_t)iters);
    for (int i = 0; i < iters; ++i) {
        double s0 = now_ms();
        rc = e.qnn.graphExecute(graph, inputs, 1, outputs, 1, NULL, NULL);
        double s1 = now_ms();
        if (rc != QNN_SUCCESS) { printf("[error] graphExecute loop rc=0x%lx\n", (unsigned long)rc); return 1; }
        times[i] = s1 - s0;
    }
    qsort(times, (size_t)iters, sizeof(double), cmp_double);
    double sum = 0.0; for (int i = 0; i < iters; ++i) sum += times[i];
    double mean = sum / iters, med = times[iters / 2];
    double macs_layer = (double)B * macs_per_token;
    double gmac_s = macs_layer / (med * 1e6);
    printf("[exec] B=%llu layers=%llu iters=%d ctx_init_ms=%.3f first_cold_ms=%.3f "
           "call_ms min=%.3f med=%.3f mean=%.3f max=%.3f layer_gmac_s=%.3f "
           "layers_total_ms=%.3f layers_gmac_s=%.3f out_scale=%.9g out_off=%d\n",
           (unsigned long long)B, (unsigned long long)layers, iters, t1 - t0, b - a,
           times[0], med, mean, times[iters - 1], gmac_s,
           med * (double)layers, gmac_s,
           out_scale, out_off);
    if (out_path && out_path[0]) {
        uint16_t *uq = (uint16_t *)out_buf;
        float *y = (float *)calloc(gi.n_out, sizeof(float));
        for (size_t i = 0; i < gi.n_out; ++i) y[i] = ((float)uq[i] + (float)out_off) * out_scale;
        FILE *of = fopen(out_path, "wb");
        if (of) { fwrite(y, sizeof(float), gi.n_out, of); fclose(of); }
        free(y);
    }
    free(times); free(x); free(in_buf); free(out_buf);
    e.qnn.contextFree(ctx, NULL);
    qnn_close(&e); dlclose(htp); dlclose(sys);
    return 0;
}

static int cmd_move(const char *ctx_path, int reps) {
    qnn_env_t e; void *htp = NULL, *sys = NULL;
    if (qnn_open(&e, &htp, &sys)) return 1;
    long n = 0; void *bin = read_file(ctx_path, &n);
    if (!bin) return 1;
    void *cdsp = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    rpcmem_alloc_fn rpcmem_alloc = cdsp ? (rpcmem_alloc_fn)dlsym(cdsp, "rpcmem_alloc") : NULL;
    rpcmem_to_fd_fn rpcmem_to_fd = cdsp ? (rpcmem_to_fd_fn)dlsym(cdsp, "rpcmem_to_fd") : NULL;
    rpcmem_free_fn rpcmem_free = cdsp ? (rpcmem_free_fn)dlsym(cdsp, "rpcmem_free") : NULL;
    if (!rpcmem_alloc || !rpcmem_to_fd || !rpcmem_free) { printf("[error] libcdsprpc symbols\n"); return 1; }

    double *fin_times = malloc(sizeof(double) * (size_t)reps);
    double *create_times = malloc(sizeof(double) * (size_t)reps);
    uint64_t wsize = 0; int ok = 0;
    for (int r = 0; r < reps; ++r) {
        Qnn_ContextHandle_t ctx = NULL;
        QnnContext_Config_t cfg = QNN_CONTEXT_CONFIG_INIT;
        cfg.option = QNN_CONTEXT_CONFIG_OPTION_DEFER_GRAPH_INIT;
        cfg.isGraphInitDeferred = 1;
        const QnnContext_Config_t *cfgs[] = { &cfg, NULL };
        double t0 = now_ms();
        if (e.qnn.contextCreateFromBinary(e.backend, e.device, cfgs, bin, (size_t)n, &ctx, NULL) != QNN_SUCCESS) {
            printf("[error] defer context create rep=%d\n", r); break;
        }
        double t1 = now_ms();
        QnnContext_Property_t cprop = QNN_CONTEXT_PROPERTY_INIT;
        cprop.option = QNN_CONTEXT_PROPERTY_OPTION_CUSTOM;
        QnnContext_Property_t *cprops[] = { &cprop, NULL };
        QnnHtpContext_CustomProperty_t wprop = QNN_HTP_CONTEXT_CUSTOM_PROPERTY_INIT;
        wprop.option = QNN_HTP_CONTEXT_GET_PROP_WEIGHTS_BUFFER_SIZE;
        cprop.customProperty = &wprop;
        if (e.qnn.contextGetProperty(ctx, cprops) != QNN_SUCCESS) { printf("[error] get weights size\n"); break; }
        wsize = wprop.weightsBufferSize;
        void *wptr = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)wsize);
        if (!wptr) { printf("[error] rpcmem_alloc %llu\n", (unsigned long long)wsize); break; }
        int wfd = rpcmem_to_fd(wptr);
        Qnn_MemDescriptor_t md = QNN_MEM_DESCRIPTOR_INIT;
        md.memType = QNN_MEM_TYPE_CUSTOM;
        QnnMemHtp_Descriptor_t hd;
        memset(&hd, 0, sizeof(hd));
        hd.type = QNN_HTP_MEM_WEIGHTS_BUFFER;
        hd.size = wsize;
        hd.weightsBufferConfig.fd = wfd;
        hd.weightsBufferConfig.offset = 0;
        md.customInfo = &hd;
        Qnn_MemHandle_t wmem = NULL;
        if (e.qnn.memRegister(ctx, &md, 1u, &wmem) != QNN_SUCCESS) { printf("[error] memRegister\n"); break; }
        double t2 = now_ms();
        Qnn_ErrorHandle_t rc = e.qnn.contextFinalize(ctx, NULL);
        double t3 = now_ms();
        if (rc != QNN_SUCCESS) { printf("[error] contextFinalize rc=0x%lx\n", (unsigned long)rc); break; }
        create_times[r] = t1 - t0;
        fin_times[r] = t3 - t2;
        ok++;
        e.qnn.contextFree(ctx, NULL);
        // free the DMA buffer after context is gone
        rpcmem_free(wptr);
    }
    if (ok > 0) {
        double sum_c = 0, sum_f = 0, min_f = fin_times[0], max_f = fin_times[0];
        for (int i = 0; i < ok; ++i) {
            sum_c += create_times[i]; sum_f += fin_times[i];
            if (fin_times[i] < min_f) min_f = fin_times[i];
            if (fin_times[i] > max_f) max_f = fin_times[i];
        }
        printf("[move] ctx=%s bytes=%ld reps=%d weights_buf_bytes=%llu reps_total_MB=%.3f "
               "defer_create_ms_total=%.3f finalize_ms_total=%.3f finalize_ms_med=%.3f "
               "finalize_MBps=%.3f finalize_GBps=%.3f\n",
               ctx_path, n, ok, (unsigned long long)wsize,
               (double)wsize * ok / 1e6, sum_c, sum_f, sum_f / ok,
               (double)wsize * ok / (sum_f * 1000.0),
               (double)wsize * ok / (sum_f * 1e6));
    }
    free(fin_times); free(create_times); free(bin);
    qnn_close(&e); dlclose(htp); dlclose(sys); if (cdsp) dlclose(cdsp);
    return ok > 0 ? 0 : 1;
}

#define OV_ROWS 18
#define OV_COLS 8192
#define OV_THREADS 4
static float *g_ov_x, *g_ov_s;
static volatile double g_ov_sink;
typedef struct { int tid; long reps; double ms; } ov_cpu_t;
static void *ov_cpu_worker(void *arg) {
    ov_cpu_t *c = (ov_cpu_t *)arg;
    double t0 = now_ms();
    double sink = 0.0;
    for (long r = 0; r < c->reps; ++r) {
        for (int row = c->tid; row < OV_ROWS; row += OV_THREADS) {
            const float *x = g_ov_x + (size_t)row * OV_COLS;
            double ss = 0.0;
            for (int i = 0; i < OV_COLS; ++i) ss += (double)x[i] * (double)x[i];
            float inv = 1.0f / (sqrtf((float)(ss / OV_COLS)) + 1e-6f);
            double acc = 0.0;
            for (int i = 0; i < OV_COLS; ++i) acc += (double)(x[i] * inv * g_ov_s[i]);
            sink += acc;
        }
    }
    double t1 = now_ms();
    g_ov_sink += sink;
    c->ms = t1 - t0;
    return NULL;
}
static void ov_cpu_run(long reps, double *wall_ms, double *worker_ms) {
    pthread_t th[OV_THREADS];
    ov_cpu_t c[OV_THREADS];
    double t0 = now_ms();
    for (int i = 0; i < OV_THREADS; ++i) {
        c[i].tid = i; c[i].reps = reps; c[i].ms = 0.0;
        pthread_create(&th[i], NULL, ov_cpu_worker, &c[i]);
    }
    double last = 0.0;
    for (int i = 0; i < OV_THREADS; ++i) {
        pthread_join(th[i], NULL);
        if (c[i].ms > last) last = c[i].ms;
    }
    *wall_ms = now_ms() - t0;
    *worker_ms = last;
}
typedef struct {
    qnn_env_t *e;
    Qnn_GraphHandle_t graph;
    Qnn_Tensor_t *in_t, *out_t;
    int iters;
    double ms;
    int rc;
} ov_npu_t;
static void *ov_npu_worker(void *arg) {
    ov_npu_t *n = (ov_npu_t *)arg;
    Qnn_Tensor_t inputs[1] = { *n->in_t }, outputs[1] = { *n->out_t };
    double t0 = now_ms();
    Qnn_ErrorHandle_t rc = QNN_SUCCESS;
    for (int i = 0; i < n->iters; ++i) {
        rc = n->e->qnn.graphExecute(n->graph, inputs, 1, outputs, 1, NULL, NULL);
        if (rc != QNN_SUCCESS) break;
    }
    n->ms = now_ms() - t0;
    n->rc = (int)rc;
    return NULL;
}
static int cmd_overlap(const char *ctx_path, const char *x_path, uint64_t B, int npu_iters, double target_ms) {
    qnn_env_t e; void *htp = NULL, *sys = NULL;
    if (qnn_open(&e, &htp, &sys)) return 1;
    long n = 0; void *bin = read_file(ctx_path, &n);
    if (!bin) return 1;
    graph_info_t gi;
    if (get_graph_info(&e, bin, (size_t)n, &gi)) { printf("[error] graph info\n"); return 1; }
    printf("[overlap-ctx] %s bytes=%ld graph=%s in_elems=%zu out_elems=%zu\n", ctx_path, n, gi.name, gi.n_in, gi.n_out);
    if (gi.n_in != B * 2048ull) { printf("[error] input elems %zu != B*2048 %llu\n", gi.n_in, (unsigned long long)(B * 2048)); return 1; }
    float in_scale = gi.in_t.v2.quantizeParams.scaleOffsetEncoding.scale;
    int32_t in_off = gi.in_t.v2.quantizeParams.scaleOffsetEncoding.offset;
    Qnn_ContextHandle_t ctx = NULL;
    if (e.qnn.contextCreateFromBinary(e.backend, e.device, NULL, bin, (size_t)n, &ctx, NULL) != QNN_SUCCESS) {
        printf("[error] contextCreateFromBinary\n"); return 1;
    }
    Qnn_GraphHandle_t graph = NULL;
    if (e.qnn.graphRetrieve(ctx, gi.name, &graph) != QNN_SUCCESS) { printf("[error] graphRetrieve\n"); return 1; }
    free(bin); bin = NULL;

    size_t in_bytes = gi.n_in * 2, out_bytes = gi.n_out * 2;
    void *in_buf = calloc(1, in_bytes), *out_buf = calloc(1, out_bytes);
    float *x = (float *)calloc(gi.n_in, sizeof(float));
    if (!in_buf || !out_buf || !x) { printf("[error] alloc\n"); return 1; }
    FILE *xf = fopen(x_path, "rb");
    if (!xf || fread(x, sizeof(float), gi.n_in, xf) != gi.n_in) { perror(x_path); return 1; }
    fclose(xf);
    for (size_t i = 0; i < gi.n_in; ++i) {
        double q = (double)x[i] / (double)in_scale - (double)in_off;
        long r = lround(q);
        if (r < 0) r = 0; if (r > 65535) r = 65535;
        if (gi.in_t.v2.dataType == QNN_DATATYPE_UFIXED_POINT_8) { ((uint8_t *)in_buf)[i] = (uint8_t)r; if (r > 255) ((uint8_t *)in_buf)[i] = 255; }
        else ((uint16_t *)in_buf)[i] = (uint16_t)r;
    }
    gi.in_t.v2.type = QNN_TENSOR_TYPE_APP_WRITE;
    gi.in_t.v2.memType = QNN_TENSORMEMTYPE_RAW;
    gi.in_t.v2.clientBuf.data = in_buf;
    gi.in_t.v2.clientBuf.dataSize = (uint32_t)in_bytes;
    gi.out_t.v2.type = QNN_TENSOR_TYPE_APP_READ;
    gi.out_t.v2.memType = QNN_TENSORMEMTYPE_RAW;
    gi.out_t.v2.clientBuf.data = out_buf;
    gi.out_t.v2.clientBuf.dataSize = (uint32_t)out_bytes;
    Qnn_Tensor_t inputs[1] = { gi.in_t }, outputs[1] = { gi.out_t };
    if (e.qnn.graphExecute(graph, inputs, 1, outputs, 1, NULL, NULL) != QNN_SUCCESS) {
        printf("[error] warm graphExecute\n"); return 1;
    }

    g_ov_x = (float *)malloc(sizeof(float) * OV_ROWS * OV_COLS);
    g_ov_s = (float *)malloc(sizeof(float) * OV_COLS);
    if (!g_ov_x || !g_ov_s) { printf("[error] ov alloc\n"); return 1; }
    for (int i = 0; i < OV_ROWS * OV_COLS; ++i) g_ov_x[i] = (float)(((i * 2654435761u) % 1000u) - 500) / 500.0f;
    for (int i = 0; i < OV_COLS; ++i) g_ov_s[i] = 0.5f + (float)(i % 17) * 0.01f;

    long cal_reps = 2000;
    double cal_ms = 0, cal_worker = 0;
    ov_cpu_run(cal_reps, &cal_ms, &cal_worker);
    long cpu_reps = (long)llround((double)cal_reps * target_ms / (cal_ms > 0.001 ? cal_ms : 0.001));
    if (cpu_reps < 1) cpu_reps = 1;
    printf("[overlap-cal] cpu_shape=%dx%d threads=%d cal_reps=%ld cal_ms=%.3f target_ms=%.0f reps=%ld\n",
           OV_ROWS, OV_COLS, OV_THREADS, cal_reps, cal_ms, target_ms, cpu_reps);

    double cpu_wall = 0, cpu_worker = 0;
    ov_cpu_run(cpu_reps, &cpu_wall, &cpu_worker);

    ov_npu_t npu = { &e, graph, &gi.in_t, &gi.out_t, npu_iters, 0.0, 0 };
    pthread_t nth;
    double t0 = now_ms();
    pthread_create(&nth, NULL, ov_npu_worker, &npu);
    pthread_join(nth, NULL);
    double npu_wall = now_ms() - t0;
    if (npu.rc != 0) { printf("[error] npu worker rc=0x%x\n", npu.rc); return 1; }

    pthread_t cth[OV_THREADS];
    ov_cpu_t cc[OV_THREADS];
    ov_npu_t npu2 = { &e, graph, &gi.in_t, &gi.out_t, npu_iters, 0.0, 0 };
    double b0 = now_ms();
    for (int i = 0; i < OV_THREADS; ++i) {
        cc[i].tid = i; cc[i].reps = cpu_reps; cc[i].ms = 0.0;
        pthread_create(&cth[i], NULL, ov_cpu_worker, &cc[i]);
    }
    pthread_t nth2;
    pthread_create(&nth2, NULL, ov_npu_worker, &npu2);
    double cpu_last = 0.0;
    for (int i = 0; i < OV_THREADS; ++i) { pthread_join(cth[i], NULL); if (cc[i].ms > cpu_last) cpu_last = cc[i].ms; }
    pthread_join(nth2, NULL);
    double both_wall = now_ms() - b0;
    if (npu2.rc != 0) { printf("[error] npu both rc=0x%x\n", npu2.rc); return 1; }
    double macs = (double)B * 25165824.0 * (double)npu_iters;
    printf("[overlap] cpu_alone_ms=%.3f npu_alone_ms=%.3f both_ms=%.3f "
           "cpu_worker_last_ms=%.3f npu_both_ms=%.3f cpu_reps=%ld npu_iters=%d "
           "npu_gmac_s_alone=%.3f npu_gmac_s_both=%.3f overlap_gain_ms=%.3f\n",
           cpu_wall, npu_wall, both_wall, cpu_last, npu2.ms, cpu_reps, npu_iters,
           macs / (npu_wall * 1e6), macs / (npu2.ms * 1e6),
           cpu_wall + npu_wall - both_wall);
    printf("[overlap-sink] %.6f\n", g_ov_sink);
    free(g_ov_x); free(g_ov_s); free(x); free(in_buf); free(out_buf);
    e.qnn.contextFree(ctx, NULL);
    qnn_close(&e); dlclose(htp); dlclose(sys);
    return 0;
}

static int cmd_ufs(const char *path, uint64_t bytes, int trials) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return 1; }
    const size_t chunk = 4u * 1024 * 1024;
    void *buf = malloc(chunk);
    if (!buf) return 1;
    printf("[ufs] file=%s bytes=%llu chunk=%zu trials=%d\n", path, (unsigned long long)bytes, chunk, trials);
    for (int t = 0; t < trials; ++t) {
        posix_fadvise(fd, 0, (off_t)bytes, POSIX_FADV_DONTNEED);
        double t0 = now_ms();
        uint64_t done = 0;
        while (done < bytes) {
            size_t want = (size_t)((bytes - done) < chunk ? (bytes - done) : chunk);
            ssize_t got = pread(fd, buf, want, (off_t)done);
            if (got <= 0) { printf("[error] pread at %llu\n", (unsigned long long)done); break; }
            done += (uint64_t)got;
        }
        double t1 = now_ms();
        double ms = t1 - t0;
        printf("[ufs] trial=%d bytes=%llu ms=%.3f GB_s=%.3f MB_s=%.1f\n", t, (unsigned long long)done, ms,
               (double)done / (ms * 1e6), (double)done / (ms * 1e3));
    }
    free(buf); close(fd);
    return 0;
}

int main(int argc, char **argv) {
    setbuf(stdout, NULL); setbuf(stderr, NULL);
    if (argc < 2) {
        fprintf(stderr, "usage: %s exec <ctx.bin> <x.f32> <B> <layers> <macs_per_token> <iters> [out.f32]\n"
                        "       %s move <ctx.bin> <reps>\n"
                        "       %s ufs <file> <bytes> [trials]\n"
                        "       %s overlap <ctx.bin> <x.f32> <B> <npu_iters> <target_ms>\n", argv[0], argv[0], argv[0], argv[0]);
        return 2;
    }
    if (!strcmp(argv[1], "exec") && argc >= 8) {
        return cmd_exec(argv[2], argv[3], strtoull(argv[4], NULL, 10), strtoull(argv[5], NULL, 10),
                        strtod(argv[6], NULL), atoi(argv[7]), argc > 8 ? argv[8] : NULL);
    }
    if (!strcmp(argv[1], "move") && argc >= 4) {
        return cmd_move(argv[2], atoi(argv[3]));
    }
    if (!strcmp(argv[1], "ufs") && argc >= 4) {
        return cmd_ufs(argv[2], strtoull(argv[3], NULL, 10), argc > 4 ? atoi(argv[4]) : 3);
    }
    if (!strcmp(argv[1], "overlap") && argc >= 7) {
        return cmd_overlap(argv[2], argv[3], strtoull(argv[4], NULL, 10), atoi(argv[5]), strtod(argv[6], NULL));
    }
    fprintf(stderr, "bad arguments\n");
    return 2;
}
