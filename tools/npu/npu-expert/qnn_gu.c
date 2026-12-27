/* Time one QNN HTP gate+up graph [B,2048] -> [B,1024].
 * usage: qnn_gu <ctx.bin> <x.f32> <B> <iters> [out.f32]
 * Prints setup time, per-call median/min/mean execute time, host quant/dequant
 * time and GMAC/s (gate+up = B * 2 * 512 * 2048 MACs).
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <dlfcn.h>

#include "QnnInterface.h"
#include "QnnTypes.h"
#include "QnnContext.h"
#include "QnnGraph.h"
#include "QnnBackend.h"
#include "QnnDevice.h"
#include "System/QnnSystemInterface.h"
#include "System/QnnSystemContext.h"

typedef Qnn_ErrorHandle_t (*get_providers_fn)(const QnnInterface_t***, uint32_t*);
typedef Qnn_ErrorHandle_t (*get_sys_providers_fn)(const QnnSystemInterface_t***, uint32_t*);

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    setbuf(stdout, NULL); setbuf(stderr, NULL);
    if (argc < 5) {
        fprintf(stderr, "usage: %s ctx.bin x.f32 B iters [out.f32]\n", argv[0]);
        return 2;
    }
    const char *ctx_path = argv[1], *x_path = argv[2];
    uint64_t B = strtoull(argv[3], NULL, 10);
    int iters = atoi(argv[4]);
    const char *out_path = argc > 5 ? argv[5] : NULL;

    void *htp = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
    if (!htp) { printf("[error] dlopen HTP: %s\n", dlerror()); return 1; }
    get_providers_fn gp = (get_providers_fn)dlsym(htp, "QnnInterface_getProviders");
    const QnnInterface_t **provs = NULL; uint32_t np = 0;
    if (!gp || gp(&provs, &np) != QNN_SUCCESS || !provs || !np) {
        printf("[error] getProviders\n"); return 1;
    }
    QNN_INTERFACE_VER_TYPE qnn = provs[0]->QNN_INTERFACE_VER_NAME;
    void *syslib = dlopen("libQnnSystem.so", RTLD_NOW | RTLD_LOCAL);
    get_sys_providers_fn gs = (get_sys_providers_fn)dlsym(syslib, "QnnSystemInterface_getProviders");
    const QnnSystemInterface_t **sp = NULL; uint32_t nsp = 0;
    if (!gs || gs(&sp, &nsp) != QNN_SUCCESS || !sp || !nsp) {
        printf("[error] getSysProviders\n"); return 1;
    }
    QNN_SYSTEM_INTERFACE_VER_TYPE qsys = sp[0]->QNN_SYSTEM_INTERFACE_VER_NAME;

    FILE *f = fopen(ctx_path, "rb");
    if (!f) { perror(ctx_path); return 1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    void *bin = malloc((size_t)n);
    if (!bin || fread(bin, 1, (size_t)n, f) != (size_t)n) { perror("ctx"); return 1; }
    fclose(f);

    QnnSystemContext_Handle_t sysctx = NULL;
    qsys.systemContextCreate(&sysctx);
    const QnnSystemContext_BinaryInfo_t *info = NULL;
    Qnn_ContextBinarySize_t isz = 0;
    if (qsys.systemContextGetBinaryInfo(sysctx, bin, (size_t)n, &info, &isz) != QNN_SUCCESS) {
        printf("[error] getBinaryInfo\n"); return 1;
    }
    const QnnSystemContext_GraphInfo_t *gi = NULL; uint32_t ng = 0;
    if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) {
        ng = info->contextBinaryInfoV1.numGraphs; gi = info->contextBinaryInfoV1.graphs;
    } else if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
        ng = info->contextBinaryInfoV2.numGraphs; gi = info->contextBinaryInfoV2.graphs;
    } else {
        ng = info->contextBinaryInfoV3.numGraphs; gi = info->contextBinaryInfoV3.graphs;
    }
    if (ng < 1 || !gi) { printf("[error] no graphs\n"); return 1; }
    char gname[256]; snprintf(gname, sizeof(gname), "%s", gi->graphInfoV1.graphName);
    Qnn_Tensor_t in_t = gi->graphInfoV1.graphInputs[0];
    Qnn_Tensor_t out_t = gi->graphInfoV1.graphOutputs[0];
    size_t n_in = 1, n_out = 1;
    for (uint32_t i = 0; i < in_t.v2.rank; ++i) n_in *= (size_t)in_t.v2.dimensions[i];
    for (uint32_t i = 0; i < out_t.v2.rank; ++i) n_out *= (size_t)out_t.v2.dimensions[i];
    if (n_in != B * 2048 || n_out != B * 1024) {
        printf("[error] shape in=%zu out=%zu expected %llu/%llu\n", n_in, n_out,
               (unsigned long long)(B * 2048), (unsigned long long)(B * 1024));
        return 1;
    }
    float in_scale = in_t.v2.quantizeParams.scaleOffsetEncoding.scale;
    int32_t in_off = in_t.v2.quantizeParams.scaleOffsetEncoding.offset;
    float out_scale = out_t.v2.quantizeParams.scaleOffsetEncoding.scale;
    int32_t out_off = out_t.v2.quantizeParams.scaleOffsetEncoding.offset;

    Qnn_BackendHandle_t backend = NULL; Qnn_DeviceHandle_t device = NULL;
    qnn.backendCreate(NULL, NULL, &backend);
    qnn.deviceCreate(NULL, NULL, &device);

    double t0 = now_ms();
    Qnn_ContextHandle_t ctx = NULL;
    if (qnn.contextCreateFromBinary(backend, device, NULL, bin, (size_t)n, &ctx, NULL) != QNN_SUCCESS) {
        printf("[error] contextCreateFromBinary\n"); return 1;
    }
    Qnn_GraphHandle_t graph = NULL;
    if (qnn.graphRetrieve(ctx, gname, &graph) != QNN_SUCCESS) {
        printf("[error] graphRetrieve\n"); return 1;
    }
    double t1 = now_ms();

    size_t in_bytes = (size_t)B * 2048u * sizeof(uint16_t);
    size_t out_bytes = (size_t)B * 1024u * sizeof(uint16_t);
    uint16_t *iq = calloc(1, in_bytes);
    uint16_t *oq = calloc(1, out_bytes);
    float *x = malloc((size_t)B * 2048u * sizeof(float));
    float *y = malloc((size_t)B * 1024u * sizeof(float));
    FILE *xf = fopen(x_path, "rb");
    if (!xf || fread(x, sizeof(float), (size_t)B * 2048u, xf) != (size_t)B * 2048u) {
        perror(x_path); return 1;
    }
    fclose(xf);

    in_t.v2.type = QNN_TENSOR_TYPE_APP_WRITE;
    in_t.v2.memType = QNN_TENSORMEMTYPE_RAW;
    in_t.v2.clientBuf.data = iq;
    in_t.v2.clientBuf.dataSize = (uint32_t)in_bytes;
    out_t.v2.type = QNN_TENSOR_TYPE_APP_READ;
    out_t.v2.memType = QNN_TENSORMEMTYPE_RAW;
    out_t.v2.clientBuf.data = oq;
    out_t.v2.clientBuf.dataSize = (uint32_t)out_bytes;
    Qnn_Tensor_t inputs[1] = { in_t };
    Qnn_Tensor_t outputs[1] = { out_t };

    double *times = malloc((size_t)iters * sizeof(double));
    double quant_ms = 0.0, dequant_ms = 0.0;
    for (int itn = 0; itn < iters; ++itn) {
        double h0 = now_ms();
        for (size_t i = 0; i < (size_t)B * 2048u; ++i) {
            double q = (double)x[i] / (double)in_scale - (double)in_off;
            long r = (long)(q >= 0.0 ? q + 0.5 : q - 0.5);
            if (r < 0) r = 0; if (r > 65535) r = 65535;
            iq[i] = (uint16_t)r;
        }
        double h1 = now_ms();
        double e0 = now_ms();
        uint64_t rc = qnn.graphExecute(graph, inputs, 1u, outputs, 1u, NULL, NULL);
        double e1 = now_ms();
        if (rc != 0) { printf("[error] graphExecute rc=0x%x\n", (unsigned)rc); return 1; }
        double q0 = now_ms();
        for (size_t i = 0; i < (size_t)B * 1024u; ++i)
            y[i] = ((float)oq[i] + (float)out_off) * out_scale;
        double q1 = now_ms();
        times[itn] = e1 - e0;
        if (itn > 0) { quant_ms += h1 - h0; dequant_ms += q1 - q0; }
    }
    double *sorted = malloc((size_t)iters * sizeof(double));
    memcpy(sorted, times, (size_t)iters * sizeof(double));
    qsort(sorted, (size_t)iters, sizeof(double), cmp_double);
    double sum = 0.0; for (int i = 0; i < iters; ++i) sum += times[i];
    double med = sorted[iters / 2], mn = sorted[0], mean = sum / iters;
    double first = times[0];
    if (iters > 1) {
        memcpy(sorted, times + 1, (size_t)(iters - 1) * sizeof(double));
        qsort(sorted, (size_t)(iters - 1), sizeof(double), cmp_double);
        med = sorted[(iters - 1) / 2];
        mn = sorted[0];
    }
    double macs = (double)B * 2.0 * 512.0 * 2048.0;
    printf("[gu] B=%llu graph=%s ctx=%ld init_ms=%.3f iters=%d "
           "first_ms=%.3f exec_ms min=%.3f med=%.3f mean=%.3f gmac_s_med=%.1f "
           "quant_ms=%.4f dequant_ms=%.4f out_scale=%.9g out_off=%d\n",
           (unsigned long long)B, gname, n, t1 - t0, iters, first,
           mn, med, mean, med > 0 ? macs / (med * 1e6) : 0.0,
           iters > 1 ? quant_ms / (iters - 1) : 0.0,
           iters > 1 ? dequant_ms / (iters - 1) : 0.0,
           out_scale, out_off);
    if (y && out_path) {
        FILE *of = fopen(out_path, "wb");
        if (of) { fwrite(y, sizeof(float), (size_t)B * 1024u, of); fclose(of); }
    }
    return 0;
}
