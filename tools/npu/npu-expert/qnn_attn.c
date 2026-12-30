/* Run the fused B=1024 full-attention QNN context standalone.
 * usage: qnn_attn <ctx.bin> <Q.f32> <K.f32> <V.f32> <out.f32> <iters>
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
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
static size_t nelem(const Qnn_Tensor_t *t) {
    size_t n = 1;
    for (uint32_t i = 0; i < t->v2.rank; ++i) n *= (size_t)t->v2.dimensions[i];
    return n;
}
static float *read_f32(const char *path, size_t n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    float *p = malloc(n * sizeof(float));
    if (!p || fread(p, sizeof(float), n, f) != n) { perror(path); free(p); return NULL; }
    fclose(f); return p;
}
int main(int argc, char **argv) {
    if (argc != 7) { fprintf(stderr, "usage: %s ctx Q K V out iters\n", argv[0]); return 2; }
    int iters = atoi(argv[6]);
    setbuf(stdout, NULL);
    void *htp = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
    get_providers_fn gp = (get_providers_fn)dlsym(htp, "QnnInterface_getProviders");
    const QnnInterface_t **provs = NULL; uint32_t np = 0;
    if (!htp || !gp || gp(&provs, &np) != QNN_SUCCESS || !np) { printf("[error] HTP\n"); return 1; }
    QNN_INTERFACE_VER_TYPE qnn = provs[0]->QNN_INTERFACE_VER_NAME;
    void *syslib = dlopen("libQnnSystem.so", RTLD_NOW | RTLD_LOCAL);
    get_sys_providers_fn gs = (get_sys_providers_fn)dlsym(syslib, "QnnSystemInterface_getProviders");
    const QnnSystemInterface_t **sp = NULL; uint32_t nsp = 0;
    if (!syslib || !gs || gs(&sp, &nsp) != QNN_SUCCESS || !nsp) { printf("[error] SYS\n"); return 1; }
    QNN_SYSTEM_INTERFACE_VER_TYPE qsys = sp[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    void *bin = malloc((size_t)n);
    if (!bin || fread(bin, 1, (size_t)n, f) != (size_t)n) return 1;
    fclose(f);
    QnnSystemContext_Handle_t sysctx = NULL;
    qsys.systemContextCreate(&sysctx);
    const QnnSystemContext_BinaryInfo_t *info = NULL; Qnn_ContextBinarySize_t isz = 0;
    if (qsys.systemContextGetBinaryInfo(sysctx, bin, (size_t)n, &info, &isz) != QNN_SUCCESS) { printf("[error] bininfo\n"); return 1; }
    const QnnSystemContext_GraphInfo_t *ginfo = NULL; uint32_t ng = 0;
    if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) { ng = info->contextBinaryInfoV1.numGraphs; ginfo = info->contextBinaryInfoV1.graphs; }
    else if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) { ng = info->contextBinaryInfoV2.numGraphs; ginfo = info->contextBinaryInfoV2.graphs; }
    else { ng = info->contextBinaryInfoV3.numGraphs; ginfo = info->contextBinaryInfoV3.graphs; }
    if (!ng) return 1;
    const QnnSystemContext_GraphInfo_t *g0 = &ginfo[0];
    const Qnn_Tensor_t *in_src = g0->graphInfoV1.graphInputs;
    const Qnn_Tensor_t *out_src = g0->graphInfoV1.graphOutputs;
    uint32_t nin = g0->graphInfoV1.numGraphInputs, nout = g0->graphInfoV1.numGraphOutputs;
    printf("[graph] name=%s inputs=%u outputs=%u gver=%u\n", g0->graphInfoV1.graphName, nin, nout, (unsigned)g0->version);
    if (nin != 3 || nout != 1) return 1;
    Qnn_BackendHandle_t backend = NULL; Qnn_DeviceHandle_t device = NULL; Qnn_ContextHandle_t ctx = NULL;
    Qnn_ErrorHandle_t rc = qnn.backendCreate(NULL, NULL, &backend);
    if (rc != QNN_SUCCESS) { printf("[error] backend rc=0x%lx\n", (unsigned long)rc); return 1; }
    rc = qnn.deviceCreate(NULL, NULL, &device);
    if (rc != QNN_SUCCESS) { printf("[error] device rc=0x%lx\n", (unsigned long)rc); return 1; }
    rc = qnn.contextCreateFromBinary(backend, device, NULL, bin, (size_t)n, &ctx, NULL);
    if (rc != QNN_SUCCESS) { printf("[error] create rc=0x%lx\n", (unsigned long)rc); return 1; }
    Qnn_GraphHandle_t graph = NULL;
    rc = qnn.graphRetrieve(ctx, g0->graphInfoV1.graphName, &graph);
    if (rc != QNN_SUCCESS) { printf("[error] graphRetrieve rc=0x%lx\n", (unsigned long)rc); return 1; }
    const char *names[3] = { "Q", "K", "V" };
    size_t want[3] = { 1024*16*256, 1024*2*256, 1024*2*256 };
    Qnn_Tensor_t in_t[3]; void *in_buf[3] = {0};
    for (uint32_t i = 0; i < 3; ++i) {
        int which = -1;
        printf("[in-meta] i=%u name=%s dtype=%u enc=%u rank=%u\n", i,
               in_src[i].v2.name ? in_src[i].v2.name : "?",
               (unsigned)in_src[i].v2.dataType,
               (unsigned)in_src[i].v2.quantizeParams.quantizationEncoding,
               in_src[i].v2.rank);
        for (int j = 0; j < 3; ++j)
            if (in_src[i].v2.name && strcmp(in_src[i].v2.name, names[j]) == 0) which = j;
        if (which < 0) { printf("[error] unknown input\n"); return 1; }
        in_t[which] = in_src[i];
        size_t nq = nelem(&in_t[which]);
        if (nq != want[which] || in_t[which].v2.dataType != QNN_DATATYPE_UFIXED_POINT_16) {
            printf("[error] input %s n=%zu dtype=%u\n", names[which], nq, (unsigned)in_t[which].v2.dataType); return 1;
        }
        float *x = read_f32(argv[2 + which], nq);
        if (!x) return 1;
        in_buf[which] = malloc(nq * 2);
        uint16_t *q = (uint16_t *)in_buf[which];
        double scale = in_t[which].v2.quantizeParams.scaleOffsetEncoding.scale;
        int32_t off = in_t[which].v2.quantizeParams.scaleOffsetEncoding.offset;
        for (size_t k = 0; k < nq; ++k) {
            long v = lround((double)x[k] / scale - (double)off);
            if (v < 0) v = 0;
            if (v > 65535) v = 65535;
            q[k] = (uint16_t)v;
        }
        free(x);
        in_t[which].v2.type = QNN_TENSOR_TYPE_APP_WRITE;
        in_t[which].v2.memType = QNN_TENSORMEMTYPE_RAW;
        in_t[which].v2.clientBuf.data = in_buf[which];
        in_t[which].v2.clientBuf.dataSize = (uint32_t)(nq * 2);
        printf("[in] %s n=%zu scale=%.9g off=%d\n", names[which], nq, scale, off);
    }
    Qnn_Tensor_t out_t = *out_src;
    size_t nout_el = nelem(&out_t);
    if (nout_el != 1024*16*256 || out_t.v2.dataType != QNN_DATATYPE_UFIXED_POINT_16) {
        printf("[error] output n=%zu dtype=%u\n", nout_el, (unsigned)out_t.v2.dataType); return 1;
    }
    uint16_t *oq = calloc(nout_el, 2);
    out_t.v2.type = QNN_TENSOR_TYPE_APP_READ;
    out_t.v2.memType = QNN_TENSORMEMTYPE_RAW;
    out_t.v2.clientBuf.data = oq;
    out_t.v2.clientBuf.dataSize = (uint32_t)(nout_el * 2);
    printf("[out] n=%zu scale=%.9g off=%d\n", nout_el,
           out_t.v2.quantizeParams.scaleOffsetEncoding.scale,
           out_t.v2.quantizeParams.scaleOffsetEncoding.offset);
    double t0 = now_ms();
    rc = qnn.graphExecute(graph, in_t, 3, &out_t, 1, NULL, NULL);
    double t1 = now_ms();
    printf("[run] rc=0x%lx first_ms=%.3f\n", (unsigned long)rc, t1 - t0);
    if (rc != QNN_SUCCESS) return 1;
    double exec = 0;
    for (int i = 0; i < iters; ++i) {
        double a = now_ms();
        rc = qnn.graphExecute(graph, in_t, 3, &out_t, 1, NULL, NULL);
        double b = now_ms();
        if (rc != QNN_SUCCESS) { printf("[error] iter rc=0x%lx\n", (unsigned long)rc); return 1; }
        exec += b - a;
    }
    printf("[run] iters=%d exec_ms=%.3f ms_per_call=%.3f\n", iters, exec, iters ? exec / iters : 0.0);
    float *out = malloc(nout_el * sizeof(float));
    double oscale = out_t.v2.quantizeParams.scaleOffsetEncoding.scale;
    int32_t ooff = out_t.v2.quantizeParams.scaleOffsetEncoding.offset;
    for (size_t k = 0; k < nout_el; ++k) out[k] = ((float)oq[k] + ooff) * oscale;
    FILE *of = fopen(argv[5], "wb");
    if (!of || fwrite(out, sizeof(float), nout_el, of) != nout_el) return 1;
    fclose(of);
    printf("[out] wrote %s\n", argv[5]);
    return 0;
}
