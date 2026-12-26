/* Run every graph in a QNN HTP context binary (multi-shape expert test).
 * usage: qnn_multi <ctx.bin> <data_prefix> <iters> <ext 0|1> <out_prefix>
 * For each graph: derive B from input dims (elems/2048), read
 * <data_prefix>_b<B>_x.f32, quantize to UFIXED16, time execute, write
 * <out_prefix>_b<B>.f32 and <out_prefix>_xq_b<B>.f32.
 * ext=1: create with DEFER_GRAPH_INIT, query/register QNN_HTP_MEM_WEIGHTS_BUFFER
 * and finalize; reports the weights buffer size.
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
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double med_of(double *t, int n) { qsort(t, (size_t)n, sizeof(double), cmp_double); return t[n / 2]; }
static uint64_t mem_available_kb(void) {
    FILE *f = fopen("/proc/meminfo", "r"); char line[256]; uint64_t v = 0;
    if (!f) return 0;
    while (fgets(line, sizeof(line), f))
        if (strncmp(line, "MemAvailable:", 13) == 0) { sscanf(line + 13, " %llu", (unsigned long long *)&v); break; }
    fclose(f); return v;
}
static uint64_t vm_kb(const char *key) {
    FILE *f = fopen("/proc/self/status", "r"); char line[256]; uint64_t v = 0;
    if (!f) return 0;
    while (fgets(line, sizeof(line), f))
        if (strncmp(line, key, strlen(key)) == 0) { sscanf(line + strlen(key), " %llu", (unsigned long long *)&v); break; }
    fclose(f); return v;
}
static void memline(const char *tag) {
    printf("[mem] %-22s VmRSS=%llu kB VmHWM=%llu kB MemAvailable=%llu kB\n", tag,
           (unsigned long long)vm_kb("VmRSS:"), (unsigned long long)vm_kb("VmHWM:"),
           (unsigned long long)mem_available_kb());
}
static size_t nelem(const Qnn_Tensor_t *t) {
    size_t n = 1;
    for (uint32_t i = 0; i < t->v2.rank; ++i) n *= (size_t)t->v2.dimensions[i];
    return n;
}

int main(int argc, char **argv) {
    if (argc != 6 && argc != 7) {
        fprintf(stderr, "usage: %s ctx.bin data_prefix iters ext out_prefix [ext_rounds]\n", argv[0]);
        return 2;
    }
    const char *ctx_path = argv[1], *prefix = argv[2], *out_prefix = argv[5];
    int iters = atoi(argv[3]);
    int ext = atoi(argv[4]);
    memline("start");

    void *htp = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
    if (!htp) { printf("[error] HTP dlopen\n"); return 1; }
    get_providers_fn gp = (get_providers_fn)dlsym(htp, "QnnInterface_getProviders");
    const QnnInterface_t **provs = NULL; uint32_t np = 0;
    if (!gp || gp(&provs, &np) != QNN_SUCCESS || !provs || !np) { printf("[error] getProviders\n"); return 1; }
    QNN_INTERFACE_VER_TYPE qnn = provs[0]->QNN_INTERFACE_VER_NAME;

    void *syslib = dlopen("libQnnSystem.so", RTLD_NOW | RTLD_LOCAL);
    get_sys_providers_fn gs = (get_sys_providers_fn)dlsym(syslib, "QnnSystemInterface_getProviders");
    const QnnSystemInterface_t **sp = NULL; uint32_t nsp = 0;
    if (!gs || gs(&sp, &nsp) != QNN_SUCCESS || !sp || !nsp) { printf("[error] getSysProviders\n"); return 1; }
    QNN_SYSTEM_INTERFACE_VER_TYPE qsys = sp[0]->QNN_SYSTEM_INTERFACE_VER_NAME;

    FILE *f = fopen(ctx_path, "rb");
    if (!f) { perror(ctx_path); return 1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    void *bin = malloc((size_t)n);
    if (!bin || fread(bin, 1, (size_t)n, f) != (size_t)n) { perror("ctx"); return 1; }
    fclose(f);
    printf("[bin] path=%s size=%ld bytes (%.3f MiB)\n", ctx_path, n, (double)n / 1048576.0);

    QnnSystemContext_Handle_t sysctx = NULL;
    qsys.systemContextCreate(&sysctx);
    const QnnSystemContext_BinaryInfo_t *info = NULL;
    Qnn_ContextBinarySize_t isz = 0;
    if (qsys.systemContextGetBinaryInfo(sysctx, bin, (size_t)n, &info, &isz) != QNN_SUCCESS) {
        printf("[error] getBinaryInfo\n"); return 1;
    }
    const QnnSystemContext_GraphInfo_t *ginfo = NULL; uint32_t ng = 0;
    if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) {
        ng = info->contextBinaryInfoV1.numGraphs; ginfo = info->contextBinaryInfoV1.graphs;
    } else if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
        ng = info->contextBinaryInfoV2.numGraphs; ginfo = info->contextBinaryInfoV2.graphs;
    } else {
        ng = info->contextBinaryInfoV3.numGraphs; ginfo = info->contextBinaryInfoV3.graphs;
    }
    printf("[bin] graphs=%u\n", ng);

    Qnn_BackendHandle_t backend = NULL;
    qnn.backendCreate(NULL, NULL, &backend);
    Qnn_DeviceHandle_t device = NULL;
    qnn.deviceCreate(NULL, NULL, &device);

    Qnn_ContextHandle_t ctx = NULL;
    void *wptr = NULL; int wfd = -1; uint64_t wsize = 0; rpcmem_free_fn rfree = NULL;
    if (ext) {
        int rounds = (argc > 6) ? atoi(argv[6]) : 1;
        for (int r = 0; r < rounds; ++r) {
            QnnContext_Config_t cfg = QNN_CONTEXT_CONFIG_INIT;
            cfg.option = QNN_CONTEXT_CONFIG_OPTION_DEFER_GRAPH_INIT;
            cfg.isGraphInitDeferred = 1;
            const QnnContext_Config_t *cfgs[] = { &cfg, NULL };
            if (qnn.contextCreateFromBinary(backend, device, cfgs, bin, (size_t)n, &ctx, NULL) != QNN_SUCCESS) {
                printf("[error] defer create\n"); return 1;
            }
            QnnContext_Property_t cprop = QNN_CONTEXT_PROPERTY_INIT;
            cprop.option = QNN_CONTEXT_PROPERTY_OPTION_CUSTOM;
            QnnContext_Property_t *cprops[] = { &cprop, NULL };
            QnnHtpContext_CustomProperty_t wprop = QNN_HTP_CONTEXT_CUSTOM_PROPERTY_INIT;
            wprop.option = QNN_HTP_CONTEXT_GET_PROP_WEIGHTS_BUFFER_SIZE;
            cprop.customProperty = &wprop;
            if (qnn.contextGetProperty(ctx, cprops) != QNN_SUCCESS) { printf("[error] getProperty\n"); return 1; }
            wsize = wprop.weightsBufferSize;
            void *cdsp = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
            rpcmem_alloc_fn a = (rpcmem_alloc_fn)dlsym(cdsp, "rpcmem_alloc");
            rpcmem_to_fd_fn tf = (rpcmem_to_fd_fn)dlsym(cdsp, "rpcmem_to_fd");
            rfree = (rpcmem_free_fn)dlsym(cdsp, "rpcmem_free");
            wptr = a(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)wsize);
            wfd = tf(wptr);
            Qnn_MemDescriptor_t md = QNN_MEM_DESCRIPTOR_INIT;
            md.memType = QNN_MEM_TYPE_CUSTOM;
            QnnMemHtp_Descriptor_t hd; memset(&hd, 0, sizeof(hd));
            hd.type = QNN_HTP_MEM_WEIGHTS_BUFFER; hd.size = wsize;
            hd.weightsBufferConfig.fd = wfd; hd.weightsBufferConfig.offset = 0;
            md.customInfo = &hd;
            Qnn_MemHandle_t wm = NULL;
            if (qnn.memRegister(ctx, &md, 1u, &wm) != QNN_SUCCESS) { printf("[error] memRegister\n"); return 1; }
            double t0 = now_ms();
            if (qnn.contextFinalize(ctx, NULL) != QNN_SUCCESS) { printf("[error] finalize\n"); return 1; }
            double t1 = now_ms();
            printf("[ext] round=%d weights_buffer=%llu bytes (%.3f MiB) finalize_ms=%.3f\n",
                   r, (unsigned long long)wsize, (double)wsize / 1048576.0, t1 - t0);
            if (r + 1 < rounds) {
                qnn.contextFree(ctx, NULL); ctx = NULL;
                if (wptr && rfree) rfree(wptr);
                wptr = NULL;
            }
        }
        memline("after context");
    } else {
        double t0 = now_ms();
        if (qnn.contextCreateFromBinary(backend, device, NULL, bin, (size_t)n, &ctx, NULL) != QNN_SUCCESS) {
            printf("[error] create\n"); return 1;
        }
        double t1 = now_ms();
        printf("[plain] create_ms=%.3f\n", t1 - t0);
    }
    memline("after context");

    for (uint32_t g = 0; g < ng; ++g) {
        const char *gname = ginfo[g].graphInfoV1.graphName;
        Qnn_Tensor_t in_t = ginfo[g].graphInfoV1.graphInputs[0];
        Qnn_Tensor_t out_t = ginfo[g].graphInfoV1.graphOutputs[0];
        size_t n_in = nelem(&in_t), n_out = nelem(&out_t);
        size_t B = n_in / 2048;
        char xpath[512], opath[512], qpath[512];
        snprintf(xpath, sizeof(xpath), "%s_b%zu_x.f32", prefix, B);
        snprintf(opath, sizeof(opath), "%s_b%zu.f32", out_prefix, B);
        snprintf(qpath, sizeof(qpath), "%s_xq_b%zu.f32", out_prefix, B);
        float in_scale = in_t.v2.quantizeParams.scaleOffsetEncoding.scale;
        int32_t in_off = in_t.v2.quantizeParams.scaleOffsetEncoding.offset;
        float out_scale = out_t.v2.quantizeParams.scaleOffsetEncoding.scale;
        int32_t out_off = out_t.v2.quantizeParams.scaleOffsetEncoding.offset;
        float *x = malloc(n_in * sizeof(float));
        FILE *xf = fopen(xpath, "rb");
        if (!xf || fread(x, sizeof(float), n_in, xf) != n_in) {
            printf("[error] read %s\n", xpath); return 1;
        }
        fclose(xf);
        uint16_t *iq = malloc(n_in * 2);
        float *xq = malloc(n_in * sizeof(float));
        for (size_t i = 0; i < n_in; ++i) {
            long q = lround((double)x[i] / (double)in_scale - (double)in_off);
            if (q < 0) q = 0; if (q > 65535) q = 65535;
            iq[i] = (uint16_t)q;
            xq[i] = ((float)q + (float)in_off) * in_scale;
        }
        free(x);
        void *out = calloc(1, n_out * 2);
        Qnn_GraphHandle_t graph = NULL;
        if (qnn.graphRetrieve(ctx, gname, &graph) != QNN_SUCCESS) {
            printf("[error] graphRetrieve %s\n", gname); return 1;
        }
        in_t.v2.type = QNN_TENSOR_TYPE_APP_WRITE; in_t.v2.memType = QNN_TENSORMEMTYPE_RAW;
        in_t.v2.clientBuf.data = iq; in_t.v2.clientBuf.dataSize = (uint32_t)(n_in * 2);
        out_t.v2.type = QNN_TENSOR_TYPE_APP_READ; out_t.v2.memType = QNN_TENSORMEMTYPE_RAW;
        out_t.v2.clientBuf.data = out; out_t.v2.clientBuf.dataSize = (uint32_t)(n_out * 2);
        double c0 = now_ms();
        Qnn_ErrorHandle_t rc = qnn.graphExecute(graph, &in_t, 1, &out_t, 1, NULL, NULL);
        double c1 = now_ms();
        if (rc != QNN_SUCCESS) { printf("[error] exec %s rc=0x%lx\n", gname, (unsigned long)rc); return 1; }
        double *t = malloc(sizeof(double) * (size_t)iters);
        for (int i = 0; i < iters; ++i) {
            double a = now_ms();
            qnn.graphExecute(graph, &in_t, 1, &out_t, 1, NULL, NULL);
            double b = now_ms();
            t[i] = b - a;
        }
        double med = med_of(t, iters);
        double macs = 3.0 * (double)B * 512.0 * 2048.0;
        printf("[graph] name=%s B=%zu in_scale=%.9g in_off=%d out_scale=%.9g out_off=%d "
               "first_ms=%.3f median_ms=%.3f per_token_us=%.2f gmac_s=%.3f\n",
               gname, B, in_scale, in_off, out_scale, out_off, c1 - c0, med,
               med * 1000.0 / (double)B, macs / (med * 1e6));
        uint16_t *oq = (uint16_t *)out;
        float *y = malloc(n_out * sizeof(float));
        for (size_t i = 0; i < n_out; ++i) y[i] = ((float)oq[i] + (float)out_off) * out_scale;
        FILE *of = fopen(opath, "wb");
        if (of) { fwrite(y, sizeof(float), n_out, of); fclose(of); }
        of = fopen(qpath, "wb");
        if (of) { fwrite(xq, sizeof(float), n_in, of); fclose(of); }
        free(y); free(xq); free(iq); free(out); free(t);
    }
    memline("after all graphs");
    qnn.contextFree(ctx, NULL);
    if (device) qnn.deviceFree(device);
    qnn.backendFree(backend);
    if (sysctx) qsys.systemContextFree(sysctx);
    if (wptr && rfree) rfree(wptr);
    free(bin);
    return 0;
}
