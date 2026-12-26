/* Measure per-expert context load/finalize/refill/execute cost on HTP.
 * usage: qnn_expert_stream <ctx.bin> <x.f32> <B> <weights_raw.bin> <iters>
 *                          <out_plain.f32> <out_ext.f32> [ctx2.bin] [out2.f32] [out_swap.f32]
 *
 * Run in one process, freeing each context before creating the next:
 *  1 plain context: contextCreateFromBinary, graphRetrieve, execute
 *  2 external weights buffer context: DEFER create, getProperty, rpcmem_alloc,
 *    memRegister(QNN_HTP_MEM_WEIGHTS_BUFFER), contextFinalize (QNN copies the
 *    graph weights into the DMA buffer), graphRetrieve, execute.  The prepared
 *    buffer is saved to a local copy.
 *  3 raw copy speed: mmap weights_raw.bin -> memcpy into the rpcmem buffer.
 *  4 refill tests on the prepared external-weights graph: zero the buffer,
 *    execute; restore the saved prepared buffer, execute; copy the raw file
 *    bytes in, execute.  Compare each output with the original.
 *  5 fresh copy: free the context and create+finalize a new external-weights
 *    context from the same binary; compare timing and output.
 *  6 optional ctx2.bin: a second expert graph of the same shape.  Finalize it,
 *    save its prepared weights buffer, then write that buffer into the first
 *    graph's buffer and execute (cross-expert refill test).
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>
#include <time.h>
#include <dlfcn.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>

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

typedef Qnn_ErrorHandle_t (*get_providers_fn)(const QnnInterface_t***, uint32_t*);
typedef Qnn_ErrorHandle_t (*get_sys_providers_fn)(const QnnSystemInterface_t***, uint32_t*);
typedef void* (*rpcmem_alloc_fn)(int, uint32_t, int);
typedef int (*rpcmem_to_fd_fn)(void*);
typedef void (*rpcmem_free_fn)(void*);

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double med_of(double *t, int n) {
    qsort(t, (size_t)n, sizeof(double), cmp_double);
    return t[n / 2];
}
static uint64_t mem_available_kb(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    char line[256]; uint64_t v = 0;
    if (!f) return 0;
    while (fgets(line, sizeof(line), f))
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            sscanf(line + 13, " %llu", (unsigned long long *)&v); break;
        }
    fclose(f); return v;
}
static uint64_t vm_kb(const char *key) {
    FILE *f = fopen("/proc/self/status", "r");
    char line[256]; uint64_t v = 0;
    if (!f) return 0;
    while (fgets(line, sizeof(line), f))
        if (strncmp(line, key, strlen(key)) == 0) {
            sscanf(line + strlen(key), " %llu", (unsigned long long *)&v); break;
        }
    fclose(f); return v;
}
static void memline(const char *tag) {
    printf("[mem] %-22s VmRSS=%llu kB VmHWM=%llu kB MemAvailable=%llu kB\n", tag,
           (unsigned long long)vm_kb("VmRSS:"), (unsigned long long)vm_kb("VmHWM:"),
           (unsigned long long)mem_available_kb());
}

typedef struct {
    Qnn_ContextHandle_t ctx;
    Qnn_GraphHandle_t graph;
    Qnn_Tensor_t in_t, out_t;
    char graph_name[256];
    void *bin;
    long bin_size;
    void *in_buf;
    void *out_buf;
    void *wptr;
    Qnn_MemHandle_t wmem;
    uint64_t wsize;
    uint32_t in_dims[4], out_dims[4];
} Run;

static QNN_INTERFACE_VER_TYPE g_qnn;
static QNN_SYSTEM_INTERFACE_VER_TYPE g_qsys;
static Qnn_BackendHandle_t g_backend;
static Qnn_DeviceHandle_t g_device;
static rpcmem_alloc_fn g_alloc;
static rpcmem_to_fd_fn g_tofd;
static rpcmem_free_fn g_free;
static size_t g_n_in, g_n_out;

static void *read_file(const char *path, long *out_n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    void *b = malloc((size_t)n);
    if (!b || fread(b, 1, (size_t)n, f) != (size_t)n) { perror("read"); fclose(f); return NULL; }
    fclose(f);
    if (out_n) *out_n = n;
    return b;
}

static int setup_meta(Run *r, const char *ctx_path) {
    long n = 0;
    r->bin = read_file(ctx_path, &n);
    if (!r->bin) return -1;
    r->bin_size = n;
    QnnSystemContext_Handle_t sysctx = NULL;
    g_qsys.systemContextCreate(&sysctx);
    const QnnSystemContext_BinaryInfo_t *info = NULL;
    Qnn_ContextBinarySize_t info_size = 0;
    if (g_qsys.systemContextGetBinaryInfo(sysctx, r->bin, (size_t)n, &info, &info_size) != QNN_SUCCESS) {
        printf("[error] getBinaryInfo %s\n", ctx_path); return -1;
    }
    const QnnSystemContext_GraphInfo_t *ginfo = NULL;
    uint32_t ng = 0;
    if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) {
        ng = info->contextBinaryInfoV1.numGraphs; ginfo = info->contextBinaryInfoV1.graphs;
    } else if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
        ng = info->contextBinaryInfoV2.numGraphs; ginfo = info->contextBinaryInfoV2.graphs;
    } else {
        ng = info->contextBinaryInfoV3.numGraphs; ginfo = info->contextBinaryInfoV3.graphs;
    }
    if (!ng) { printf("[error] no graphs\n"); return -1; }
    snprintf(r->graph_name, sizeof(r->graph_name), "%s", ginfo->graphInfoV1.graphName);
    r->in_t = ginfo->graphInfoV1.graphInputs[0];
    r->out_t = ginfo->graphInfoV1.graphOutputs[0];
    g_n_in = 1; g_n_out = 1;
    for (uint32_t i = 0; i < r->in_t.v2.rank; ++i) {
        r->in_dims[i] = r->in_t.v2.dimensions[i];
        g_n_in *= (size_t)r->in_t.v2.dimensions[i];
    }
    for (uint32_t i = 0; i < r->out_t.v2.rank; ++i) {
        r->out_dims[i] = r->out_t.v2.dimensions[i];
        g_n_out *= (size_t)r->out_t.v2.dimensions[i];
    }
    /* Copy the tensor dimensions so sysctx can be freed. */
    r->in_t.v2.dimensions = r->in_dims;
    r->out_t.v2.dimensions = r->out_dims;
    g_qsys.systemContextFree(sysctx);
    return 0;
}

static int prep_io(Run *r, const void *in_quant, size_t in_bytes, size_t out_bytes) {
    r->in_buf = malloc(in_bytes);
    r->out_buf = calloc(1, out_bytes);
    if (!r->in_buf || !r->out_buf) return -1;
    memcpy(r->in_buf, in_quant, in_bytes);
    r->in_t.v2.type = QNN_TENSOR_TYPE_APP_WRITE;
    r->in_t.v2.memType = QNN_TENSORMEMTYPE_RAW;
    r->in_t.v2.clientBuf.data = r->in_buf;
    r->in_t.v2.clientBuf.dataSize = (uint32_t)in_bytes;
    r->out_t.v2.type = QNN_TENSOR_TYPE_APP_READ;
    r->out_t.v2.memType = QNN_TENSORMEMTYPE_RAW;
    r->out_t.v2.clientBuf.data = r->out_buf;
    r->out_t.v2.clientBuf.dataSize = (uint32_t)out_bytes;
    return 0;
}

static Qnn_ErrorHandle_t exec(Run *r) {
    return g_qnn.graphExecute(r->graph, &r->in_t, 1, &r->out_t, 1, NULL, NULL);
}

static int create_plain(Run *r, double *create_ms, double *retr_ms) {
    double a = now_ms();
    if (g_qnn.contextCreateFromBinary(g_backend, g_device, NULL, r->bin, (size_t)r->bin_size,
                                      &r->ctx, NULL) != QNN_SUCCESS) {
        printf("[error] plain contextCreateFromBinary\n"); return -1;
    }
    double b = now_ms();
    if (g_qnn.graphRetrieve(r->ctx, r->graph_name, &r->graph) != QNN_SUCCESS) {
        printf("[error] plain graphRetrieve\n"); return -1;
    }
    double c = now_ms();
    *create_ms = b - a; *retr_ms = c - b;
    return 0;
}

static int create_ext(Run *r, double *defer_ms, double *prop_ms, double *fin_ms,
                      double *retr_ms, int do_alloc) {
    QnnContext_Config_t cfg = QNN_CONTEXT_CONFIG_INIT;
    cfg.option = QNN_CONTEXT_CONFIG_OPTION_DEFER_GRAPH_INIT;
    cfg.isGraphInitDeferred = 1;
    const QnnContext_Config_t *cfgs[] = { &cfg, NULL };
    double a = now_ms();
    if (g_qnn.contextCreateFromBinary(g_backend, g_device, cfgs, r->bin, (size_t)r->bin_size,
                                      &r->ctx, NULL) != QNN_SUCCESS) {
        printf("[error] defer contextCreateFromBinary\n"); return -1;
    }
    double b = now_ms();
    QnnContext_Property_t cprop = QNN_CONTEXT_PROPERTY_INIT;
    cprop.option = QNN_CONTEXT_PROPERTY_OPTION_CUSTOM;
    QnnContext_Property_t *cprops[] = { &cprop, NULL };
    QnnHtpContext_CustomProperty_t wprop = QNN_HTP_CONTEXT_CUSTOM_PROPERTY_INIT;
    wprop.option = QNN_HTP_CONTEXT_GET_PROP_WEIGHTS_BUFFER_SIZE;
    cprop.customProperty = &wprop;
    if (g_qnn.contextGetProperty(r->ctx, cprops) != QNN_SUCCESS) {
        printf("[error] getProperty\n"); return -1;
    }
    r->wsize = wprop.weightsBufferSize;
    void *wptr = g_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)r->wsize);
    int wfd = g_tofd(wptr);
    Qnn_MemDescriptor_t md = QNN_MEM_DESCRIPTOR_INIT;
    md.memType = QNN_MEM_TYPE_CUSTOM;
    QnnMemHtp_Descriptor_t hd; memset(&hd, 0, sizeof(hd));
    hd.type = QNN_HTP_MEM_WEIGHTS_BUFFER; hd.size = r->wsize;
    hd.weightsBufferConfig.fd = wfd; hd.weightsBufferConfig.offset = 0;
    md.customInfo = &hd;
    if (g_qnn.memRegister(r->ctx, &md, 1u, &r->wmem) != QNN_SUCCESS) {
        printf("[error] memRegister\n"); return -1;
    }
    r->wptr = wptr;
    double c = now_ms();
    double d = now_ms();
    if (g_qnn.contextFinalize(r->ctx, NULL) != QNN_SUCCESS) {
        printf("[error] contextFinalize\n"); return -1;
    }
    double e = now_ms();
    if (g_qnn.graphRetrieve(r->ctx, r->graph_name, &r->graph) != QNN_SUCCESS) {
        printf("[error] ext graphRetrieve\n"); return -1;
    }
    double f = now_ms();
    *defer_ms = b - a; (void)do_alloc;
    *prop_ms = c - b; *fin_ms = e - d; *retr_ms = f - e;
    return 0;
}

static void free_run(Run *r) {
    if (r->ctx) { g_qnn.contextFree(r->ctx, NULL); r->ctx = NULL; }
    if (r->wptr) { g_free(r->wptr); r->wptr = NULL; }
    free(r->in_buf); free(r->out_buf); free(r->bin);
    r->in_buf = r->out_buf = r->bin = NULL;
}

static double raw_maxdiff(const void *a, const void *b, size_t n) {
    const uint16_t *x = a, *y = b;
    double m = 0;
    for (size_t i = 0; i < n; ++i) {
        double d = fabs((double)x[i] - (double)y[i]);
        if (d > m) m = d;
    }
    return m;
}

static void save_f32(const char *path, const Run *r) {
    if (!path) return;
    float out_scale = r->out_t.v2.quantizeParams.scaleOffsetEncoding.scale;
    int32_t out_off = r->out_t.v2.quantizeParams.scaleOffsetEncoding.offset;
    uint16_t *oq = (uint16_t *)r->out_buf;
    float *y = malloc(g_n_out * sizeof(float));
    for (size_t i = 0; i < g_n_out; ++i) y[i] = ((float)oq[i] + (float)out_off) * out_scale;
    FILE *f = fopen(path, "wb");
    if (f) { fwrite(y, sizeof(float), g_n_out, f); fclose(f); }
    free(y);
}

int main(int argc, char **argv) {
    if (argc < 8) {
        fprintf(stderr, "usage: %s ctx.bin x.f32 B weights_raw.bin iters out_plain.f32 out_ext.f32 "
                        "[ctx2.bin out2.f32 out_swap.f32]\n", argv[0]);
        return 2;
    }
    const char *ctx_path = argv[1], *x_path = argv[2], *raw_path = argv[4];
    int iters = atoi(argv[5]);
    const char *out_plain = argv[6], *out_ext = argv[7];
    const char *ctx2_path = argc > 8 ? argv[8] : NULL;
    const char *out2 = argc > 9 ? argv[9] : NULL;
    const char *out_swap = argc > 10 ? argv[10] : NULL;
    memline("start");

    void *htp = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
    if (!htp) { printf("[error] dlopen HTP: %s\n", dlerror()); return 1; }
    get_providers_fn get_prov = (get_providers_fn)dlsym(htp, "QnnInterface_getProviders");
    const QnnInterface_t **provs = NULL; uint32_t nprov = 0;
    if (!get_prov || get_prov(&provs, &nprov) != QNN_SUCCESS || !provs || nprov == 0) {
        printf("[error] getProviders\n"); return 1;
    }
    g_qnn = provs[0]->QNN_INTERFACE_VER_NAME;

    void *syslib = dlopen("libQnnSystem.so", RTLD_NOW | RTLD_LOCAL);
    get_sys_providers_fn get_sys = (get_sys_providers_fn)dlsym(syslib, "QnnSystemInterface_getProviders");
    const QnnSystemInterface_t **sprovs = NULL; uint32_t nsprov = 0;
    if (!get_sys || get_sys(&sprovs, &nsprov) != QNN_SUCCESS || !sprovs || nsprov == 0) {
        printf("[error] getSysProviders\n"); return 1;
    }
    g_qsys = sprovs[0]->QNN_SYSTEM_INTERFACE_VER_NAME;

    void *cdsp = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!cdsp) { printf("[error] dlopen cdsp\n"); return 1; }
    g_alloc = (rpcmem_alloc_fn)dlsym(cdsp, "rpcmem_alloc");
    g_tofd = (rpcmem_to_fd_fn)dlsym(cdsp, "rpcmem_to_fd");
    g_free = (rpcmem_free_fn)dlsym(cdsp, "rpcmem_free");

    if (g_qnn.backendCreate(NULL, NULL, &g_backend) != QNN_SUCCESS) { printf("[error] backend\n"); return 1; }
    if (g_qnn.deviceCreate(NULL, NULL, &g_device) != QNN_SUCCESS) { printf("[error] device\n"); return 1; }

    Run r; memset(&r, 0, sizeof(r));
    if (setup_meta(&r, ctx_path) != 0) return 1;
    size_t in_bytes = g_n_in * 2, out_bytes = g_n_out * 2;

    /* quantize x once */
    float *x = read_file(x_path, NULL);
    if (!x) return 1;
    float in_scale = r.in_t.v2.quantizeParams.scaleOffsetEncoding.scale;
    int32_t in_off = r.in_t.v2.quantizeParams.scaleOffsetEncoding.offset;
    uint16_t *iq = malloc(in_bytes);
    for (size_t i = 0; i < g_n_in; ++i) {
        long q = lround((double)x[i] / (double)in_scale - (double)in_off);
        if (q < 0) q = 0; if (q > 65535) q = 65535;
        iq[i] = (uint16_t)q;
    }
    free(x);

    /* --- 1. plain embedded context --- */
    if (prep_io(&r, iq, in_bytes, out_bytes) != 0) return 1;
    double cr = 0, rt = 0;
    if (create_plain(&r, &cr, &rt) != 0) return 1;
    double f0 = now_ms();
    Qnn_ErrorHandle_t erc = exec(&r);
    double f1 = now_ms();
    double *tp = malloc(sizeof(double) * (size_t)iters);
    for (int i = 0; i < iters; ++i) {
        double a = now_ms(); exec(&r); double b = now_ms(); tp[i] = b - a;
    }
    printf("[plain] create_ms=%.3f retrieve_ms=%.3f first_exec_ms=%.3f exec_median_ms=%.3f rc=0x%lx iters=%d\n",
           cr, rt, f1 - f0, med_of(tp, iters), (unsigned long)erc, iters);
    memline("after plain exec");
    void *plain_out = malloc(out_bytes);
    memcpy(plain_out, r.out_buf, out_bytes);
    save_f32(out_plain, &r);
    free_run(&r);
    printf("[plain] freed\n");

    /* --- 2. external weights buffer context --- */
    memset(&r, 0, sizeof(r));
    if (setup_meta(&r, ctx_path) != 0) return 1;
    if (prep_io(&r, iq, in_bytes, out_bytes) != 0) return 1;
    double dm = 0, pm = 0, fm = 0, rm = 0;
    if (create_ext(&r, &dm, &pm, &fm, &rm, 1) != 0) return 1;
    printf("[ext] defer_create_ms=%.3f prop_alloc_reg_ms=%.3f finalize_ms=%.3f retrieve_ms=%.3f "
           "weights_buffer=%llu\n", dm, pm, fm, rm, (unsigned long long)r.wsize);
    memline("after finalize");
    f0 = now_ms(); erc = exec(&r); f1 = now_ms();
    double *te = malloc(sizeof(double) * (size_t)iters);
    for (int i = 0; i < iters; ++i) {
        double a = now_ms(); exec(&r); double b = now_ms(); te[i] = b - a;
    }
    printf("[ext] first_exec_ms=%.3f exec_median_ms=%.3f rc=0x%lx\n",
           f1 - f0, med_of(te, iters), (unsigned long)erc);
    printf("[check] plain_vs_ext maxdiff_quant=%.3f byte_equal=%d\n",
           raw_maxdiff(plain_out, r.out_buf, g_n_out),
           memcmp(plain_out, r.out_buf, out_bytes) == 0);
    save_f32(out_ext, &r);
    void *ext_out = malloc(out_bytes);
    memcpy(ext_out, r.out_buf, out_bytes);
    void *prepared = malloc((size_t)r.wsize);
    memcpy(prepared, r.wptr, (size_t)r.wsize);
    memline("after ext exec");

    /* --- 3. raw copy: mapped file -> rpcmem weights buffer --- */
    int rfd = open(raw_path, O_RDONLY);
    if (rfd < 0) { perror(raw_path); return 1; }
    off_t rsize = lseek(rfd, 0, SEEK_END);
    void *rmap = mmap(NULL, (size_t)rsize, PROT_READ, MAP_PRIVATE, rfd, 0);
    size_t copy_bytes = (size_t)rsize < (size_t)r.wsize ? (size_t)rsize : (size_t)r.wsize;
    double c0 = now_ms();
    memcpy(r.wptr, rmap, copy_bytes);
    double c1 = now_ms();
    double *tc = malloc(sizeof(double) * (size_t)iters);
    for (int i = 0; i < iters; ++i) {
        double a = now_ms(); memcpy(r.wptr, rmap, copy_bytes); double b = now_ms(); tc[i] = b - a;
    }
    double mc = med_of(tc, iters);
    printf("[copy] raw_bytes=%zu first_ms=%.3f median_ms=%.3f eff_GBps=%.3f prepared_bytes=%llu\n",
           copy_bytes, c1 - c0, mc, (double)copy_bytes / (mc * 1e6),
           (unsigned long long)r.wsize);
    /* prepared blob copy speed too */
    double *tb = malloc(sizeof(double) * (size_t)iters);
    for (int i = 0; i < iters; ++i) {
        double a = now_ms(); memcpy(r.wptr, prepared, (size_t)r.wsize); double b = now_ms(); tb[i] = b - a;
    }
    double mb = med_of(tb, iters);
    printf("[copy] prepared_blob_bytes=%llu median_ms=%.3f eff_GBps=%.3f\n",
           (unsigned long long)r.wsize, mb, (double)r.wsize / (mb * 1e6));
    memline("after copy tests");

    /* --- 4. refill tests on the prepared external-weights graph --- */
    memset(r.wptr, 0, (size_t)r.wsize);
    Qnn_ErrorHandle_t zrc = exec(&r);
    printf("[refill] zero_buffer rc=0x%lx maxdiff=%.3f\n", (unsigned long)zrc,
           raw_maxdiff(ext_out, r.out_buf, g_n_out));
    memcpy(r.wptr, prepared, (size_t)r.wsize);
    Qnn_ErrorHandle_t prc = exec(&r);
    printf("[refill] restore_prepared rc=0x%lx maxdiff=%.3f byte_equal=%d\n",
           (unsigned long)prc, raw_maxdiff(ext_out, r.out_buf, g_n_out),
           memcmp(ext_out, r.out_buf, out_bytes) == 0);
    memline("after refill");

    /* --- 6. optional second expert graph: swap its prepared buffer in --- */
    if (ctx2_path) {
        void *orig_prepared = malloc((size_t)r.wsize);
        memcpy(orig_prepared, r.wptr, (size_t)r.wsize);
        Run r2; memset(&r2, 0, sizeof(r2));
        /* reuse the same output/input buffers by creating ext ctx for r2 */
        if (setup_meta(&r2, ctx2_path) != 0) return 1;
        if (prep_io(&r2, iq, in_bytes, out_bytes) != 0) return 1;
        double d2m = 0, p2m = 0, f2m = 0, r2m = 0;
        if (create_ext(&r2, &d2m, &p2m, &f2m, &r2m, 1) != 0) return 1;
        Qnn_ErrorHandle_t e2 = exec(&r2);
        printf("[expert2] finalize_ms=%.3f exec_rc=0x%lx wsize=%llu\n", f2m,
               (unsigned long)e2, (unsigned long long)r2.wsize);
        void *out2bytes = malloc(out_bytes);
        memcpy(out2bytes, r2.out_buf, out_bytes);
        save_f32(out2, &r2);
        void *prep2 = malloc((size_t)r2.wsize);
        memcpy(prep2, r2.wptr, (size_t)r2.wsize);
        free_run(&r2);
        if (r.wsize != r2.wsize) {
            printf("[swap] size mismatch %llu vs %llu\n", (unsigned long long)r.wsize,
                   (unsigned long long)r2.wsize);
        } else {
            memcpy(r.wptr, prep2, (size_t)r.wsize);
            Qnn_ErrorHandle_t src = exec(&r);
            printf("[swap] expert2_blob_in_expert1_graph rc=0x%lx maxdiff_vs_expert2=%.3f "
                   "byte_equal=%d maxdiff_vs_expert1=%.3f\n", (unsigned long)src,
                   raw_maxdiff(out2bytes, r.out_buf, g_n_out),
                   memcmp(out2bytes, r.out_buf, out_bytes) == 0,
                   raw_maxdiff(ext_out, r.out_buf, g_n_out));
            save_f32(out_swap, &r);
            memcpy(r.wptr, orig_prepared, (size_t)r.wsize);
            Qnn_ErrorHandle_t back = exec(&r);
            printf("[swap] restore_expert1_blob rc=0x%lx byte_equal_expert1=%d\n", (unsigned long)back,
                   memcmp(ext_out, r.out_buf, out_bytes) == 0);
        }
        free(out2bytes); free(prep2); free(orig_prepared);
    }

    if (r.wptr) {
        memcpy(r.wptr, rmap, copy_bytes);
        Qnn_ErrorHandle_t rrc = exec(&r);
        printf("[refill] raw_file_bytes rc=0x%lx maxdiff=%.3f\n", (unsigned long)rrc,
               raw_maxdiff(ext_out, r.out_buf, g_n_out));
        memline("after raw refill");
    }

    memline("end");
    return 0;
}
