/* QNN HTP evaluator for the one-expert MLP context binary.
 * usage: qnn_expert <ctx.bin> <x.f32> <B> <iters> <ext_weights:0|1> [out.f32] [xq.f32]
 *
 * Mode ext_weights=0: normal QnnContext_createFromBinary (weights embedded).
 * Mode ext_weights=1: QnnContext_createFromBinary with DEFER_GRAPH_INIT, then
 *   query QNN_HTP_CONTEXT_GET_PROP_WEIGHTS_BUFFER_SIZE / alignment, allocate a
 *   DMA weights buffer through rpcmem_alloc, register it as
 *   QNN_HTP_MEM_WEIGHTS_BUFFER, finalize the context, free the context binary
 *   file buffer, then retrieve and execute the graph.
 *
 * Prints VmRSS / VmHWM / MemAvailable at each step, graph timing and GMAC/s.
 * Input is quantized to the graph's UFIXED16 scale/offset. The dequantized
 * input that the graph actually sees is written to xq.f32 so the CPU reference
 * uses identical inputs.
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
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static uint64_t status_kb(const char *key) {
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    uint64_t v = 0;
    if (!f) return 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, strlen(key)) == 0) {
            sscanf(line + strlen(key), " %llu", (unsigned long long *)&v);
            break;
        }
    }
    fclose(f);
    return v;
}
static uint64_t mem_available_kb(void) {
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
static void memline(const char *tag) {
    printf("[mem] %-22s VmRSS=%llu kB VmHWM=%llu kB MemAvailable=%llu kB\n", tag,
           (unsigned long long)status_kb("VmRSS:"),
           (unsigned long long)status_kb("VmHWM:"),
           (unsigned long long)mem_available_kb());
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s ctx.bin x.f32 B iters ext_weights [out.f32] [xq.f32]\n", argv[0]);
        return 2;
    }
    const char *ctx_path = argv[1];
    const char *x_path = argv[2];
    uint64_t B = strtoull(argv[3], NULL, 10);
    int iters = atoi(argv[4]);
    int ext = atoi(argv[5]);
    const char *out_path = argc > 6 ? argv[6] : NULL;
    const char *xq_path = argc > 7 ? argv[7] : NULL;

    memline("start");

    void *htp = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
    if (!htp) { printf("[error] dlopen libQnnHtp.so: %s\n", dlerror()); return 1; }
    get_providers_fn get_prov = (get_providers_fn)dlsym(htp, "QnnInterface_getProviders");
    const QnnInterface_t **provs = NULL;
    uint32_t nprov = 0;
    if (!get_prov || get_prov(&provs, &nprov) != QNN_SUCCESS || !provs || nprov == 0) {
        printf("[error] QnnInterface_getProviders failed\n");
        return 1;
    }
    QNN_INTERFACE_VER_TYPE qnn = provs[0]->QNN_INTERFACE_VER_NAME;

    void *syslib = dlopen("libQnnSystem.so", RTLD_NOW | RTLD_LOCAL);
    if (!syslib) { printf("[error] dlopen libQnnSystem.so: %s\n", dlerror()); return 1; }
    get_sys_providers_fn get_sys = (get_sys_providers_fn)dlsym(syslib, "QnnSystemInterface_getProviders");
    const QnnSystemInterface_t **sprovs = NULL;
    uint32_t nsprov = 0;
    if (!get_sys || get_sys(&sprovs, &nsprov) != QNN_SUCCESS || !sprovs || nsprov == 0) {
        printf("[error] QnnSystemInterface_getProviders failed\n");
        return 1;
    }
    QNN_SYSTEM_INTERFACE_VER_TYPE qsys = sprovs[0]->QNN_SYSTEM_INTERFACE_VER_NAME;

    FILE *f = fopen(ctx_path, "rb");
    if (!f) { perror(ctx_path); return 1; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0) { printf("[error] empty context binary\n"); return 1; }
    void *bin = malloc((size_t)n);
    if (!bin || fread(bin, 1, (size_t)n, f) != (size_t)n) { perror("read ctx"); return 1; }
    fclose(f);
    printf("[bin] path=%s size=%ld bytes (%.3f MiB)\n", ctx_path, n, (double)n / 1048576.0);

    QnnSystemContext_Handle_t sysctx = NULL;
    Qnn_ErrorHandle_t rc = qsys.systemContextCreate(&sysctx);
    if (rc != QNN_SUCCESS) { printf("[error] systemContextCreate rc=0x%x\n", rc); return 1; }
    const QnnSystemContext_BinaryInfo_t *info = NULL;
    Qnn_ContextBinarySize_t info_size = 0;
    rc = qsys.systemContextGetBinaryInfo(sysctx, bin, (size_t)n, &info, &info_size);
    if (rc != QNN_SUCCESS || !info) { printf("[error] getBinaryInfo rc=0x%x\n", rc); return 1; }
    const QnnSystemContext_GraphInfo_t *ginfo = NULL;
    uint32_t ngraphs = 0;
    if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) {
        ngraphs = info->contextBinaryInfoV1.numGraphs;
        ginfo = info->contextBinaryInfoV1.graphs;
    } else if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
        ngraphs = info->contextBinaryInfoV2.numGraphs;
        ginfo = info->contextBinaryInfoV2.graphs;
    } else {
        ngraphs = info->contextBinaryInfoV3.numGraphs;
        ginfo = info->contextBinaryInfoV3.graphs;
    }
    if (ngraphs < 1 || !ginfo) { printf("[error] no graphs\n"); return 1; }
    char graph_name[256];
    snprintf(graph_name, sizeof(graph_name), "%s", ginfo->graphInfoV1.graphName);
    Qnn_Tensor_t in_t = ginfo->graphInfoV1.graphInputs[0];
    Qnn_Tensor_t out_t = ginfo->graphInfoV1.graphOutputs[0];
    size_t n_in = 1, n_out = 1;
    if (in_t.version == QNN_TENSOR_VERSION_2) {
        for (uint32_t i = 0; i < in_t.v2.rank; ++i) n_in *= (size_t)in_t.v2.dimensions[i];
    }
    if (out_t.version == QNN_TENSOR_VERSION_2) {
        for (uint32_t i = 0; i < out_t.v2.rank; ++i) n_out *= (size_t)out_t.v2.dimensions[i];
    }
    if (n_in != B * 2048 || n_out != B * 2048) {
        printf("[error] tensor elems in=%zu out=%zu expected B*2048=%llu\n",
               n_in, n_out, (unsigned long long)(B * 2048));
        return 1;
    }
    if (in_t.version != QNN_TENSOR_VERSION_2 || out_t.version != QNN_TENSOR_VERSION_2 ||
        in_t.v2.dataType != QNN_DATATYPE_UFIXED_POINT_16 ||
        out_t.v2.dataType != QNN_DATATYPE_UFIXED_POINT_16) {
        printf("[error] expected v2 UFIXED_POINT_16 io tensors\n");
        return 1;
    }
    float in_scale = in_t.v2.quantizeParams.scaleOffsetEncoding.scale;
    int32_t in_off = in_t.v2.quantizeParams.scaleOffsetEncoding.offset;
    float out_scale = out_t.v2.quantizeParams.scaleOffsetEncoding.scale;
    int32_t out_off = out_t.v2.quantizeParams.scaleOffsetEncoding.offset;
    printf("[io] shape=%llu x 2048 in(scale=%.9g off=%d) out(scale=%.9g off=%d)\n",
           (unsigned long long)B, in_scale, in_off, out_scale, out_off);

    Qnn_BackendHandle_t backend = NULL;
    rc = qnn.backendCreate(NULL, NULL, &backend);
    if (rc != QNN_SUCCESS) { printf("[error] backendCreate rc=0x%x\n", rc); return 1; }
    Qnn_DeviceHandle_t device = NULL;
    rc = qnn.deviceCreate(NULL, NULL, &device);
    if (rc != QNN_SUCCESS) { printf("[error] deviceCreate rc=0x%x\n", rc); return 1; }

    Qnn_ContextHandle_t context = NULL;
    void *weights_ptr = NULL;
    int weights_fd = -1;
    uint64_t weights_size = 0;
    rpcmem_free_fn rpcmem_free = NULL;

    if (ext) {
        QnnContext_Config_t cfg = QNN_CONTEXT_CONFIG_INIT;
        cfg.option = QNN_CONTEXT_CONFIG_OPTION_DEFER_GRAPH_INIT;
        cfg.isGraphInitDeferred = 1;
        const QnnContext_Config_t *cfgs[] = { &cfg, NULL };
        rc = qnn.contextCreateFromBinary(backend, device, cfgs, bin, (size_t)n, &context, NULL);
        if (rc != QNN_SUCCESS) { printf("[error] contextCreateFromBinary(defer) rc=0x%x\n", rc); return 1; }
        memline("after ctx create");

        QnnContext_Property_t cprop = QNN_CONTEXT_PROPERTY_INIT;
        cprop.option = QNN_CONTEXT_PROPERTY_OPTION_CUSTOM;
        QnnContext_Property_t *cprops[] = { &cprop, NULL };
        QnnHtpContext_CustomProperty_t wprop = QNN_HTP_CONTEXT_CUSTOM_PROPERTY_INIT;
        wprop.option = QNN_HTP_CONTEXT_GET_PROP_WEIGHTS_BUFFER_SIZE;
        cprop.customProperty = &wprop;
        rc = qnn.contextGetProperty(context, cprops);
        if (rc != QNN_SUCCESS) { printf("[error] getProperty(weights size) rc=0x%x\n", rc); return 1; }
        weights_size = wprop.weightsBufferSize;
        QnnHtpContext_CustomProperty_t aprop = QNN_HTP_CONTEXT_CUSTOM_PROPERTY_INIT;
        aprop.option = QNN_HTP_CONTEXT_GET_PROP_BUFFER_START_ALIGNMENT;
        cprop.customProperty = &aprop;
        rc = qnn.contextGetProperty(context, cprops);
        if (rc != QNN_SUCCESS) { printf("[error] getProperty(alignment) rc=0x%x\n", rc); return 1; }
        printf("[ext] weights_buffer_size=%llu bytes (%.3f MiB) align=%llu\n",
               (unsigned long long)weights_size, (double)weights_size / 1048576.0,
               (unsigned long long)aprop.bufferStartAlignment);

        void *cdsp = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
        rpcmem_alloc_fn rpcmem_alloc = cdsp ? (rpcmem_alloc_fn)dlsym(cdsp, "rpcmem_alloc") : NULL;
        rpcmem_to_fd_fn rpcmem_to_fd = cdsp ? (rpcmem_to_fd_fn)dlsym(cdsp, "rpcmem_to_fd") : NULL;
        rpcmem_free = cdsp ? (rpcmem_free_fn)dlsym(cdsp, "rpcmem_free") : NULL;
        if (!rpcmem_alloc || !rpcmem_to_fd || !rpcmem_free) {
            printf("[error] libcdsprpc rpcmem symbols not found\n");
            return 1;
        }
        weights_ptr = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)weights_size);
        if (!weights_ptr) { printf("[error] rpcmem_alloc(%llu) failed\n", (unsigned long long)weights_size); return 1; }
        weights_fd = rpcmem_to_fd(weights_ptr);
        if (weights_fd < 0) { printf("[error] rpcmem_to_fd failed\n"); return 1; }

        Qnn_MemDescriptor_t md = QNN_MEM_DESCRIPTOR_INIT;
        md.memType = QNN_MEM_TYPE_CUSTOM;
        QnnMemHtp_Descriptor_t hd;
        memset(&hd, 0, sizeof(hd));
        hd.type = QNN_HTP_MEM_WEIGHTS_BUFFER;
        hd.size = weights_size;
        hd.weightsBufferConfig.fd = weights_fd;
        hd.weightsBufferConfig.offset = 0;
        md.customInfo = &hd;
        Qnn_MemHandle_t wmem = NULL;
        rc = qnn.memRegister(context, &md, 1u, &wmem);
        if (rc != QNN_SUCCESS) { printf("[error] memRegister(weights buffer) rc=0x%x\n", rc); return 1; }
        printf("[ext] memRegister ok fd=%d\n", weights_fd);

        rc = qnn.contextFinalize(context, NULL);
        if (rc != QNN_SUCCESS) { printf("[error] contextFinalize rc=0x%x\n", rc); return 1; }
        memline("after finalize");
        free(bin);
        bin = NULL;
        memline("after free binary");
    } else {
        rc = qnn.contextCreateFromBinary(backend, device, NULL, bin, (size_t)n, &context, NULL);
        if (rc != QNN_SUCCESS) { printf("[error] contextCreateFromBinary rc=0x%x\n", rc); return 1; }
        memline("after ctx create");
        free(bin);
        bin = NULL;
        memline("after free binary");
    }

    Qnn_GraphHandle_t graph = NULL;
    rc = qnn.graphRetrieve(context, graph_name, &graph);
    if (rc != QNN_SUCCESS) { printf("[error] graphRetrieve rc=0x%x\n", rc); return 1; }
    memline("after graphRetrieve");
    printf("[qnn] graph '%s' ready\n", graph_name);

    size_t in_bytes = n_in * 2, out_bytes = n_out * 2;
    void *in_buf = calloc(1, in_bytes);
    void *out_buf = calloc(1, out_bytes);
    float *x = (float *)calloc(n_in, sizeof(float));
    float *xq = (float *)calloc(n_in, sizeof(float));
    if (!in_buf || !out_buf || !x || !xq) { printf("[error] alloc failed\n"); return 1; }
    f = fopen(x_path, "rb");
    if (!f || fread(x, sizeof(float), n_in, f) != n_in) { perror(x_path); return 1; }
    fclose(f);
    uint16_t *iq = (uint16_t *)in_buf;
    for (size_t i = 0; i < n_in; ++i) {
        double q = (double)x[i] / (double)in_scale - (double)in_off;
        long r = lround(q);
        if (r < 0) r = 0;
        if (r > 65535) r = 65535;
        iq[i] = (uint16_t)r;
        xq[i] = ((float)r + (float)in_off) * in_scale;
    }
    if (xq_path) {
        f = fopen(xq_path, "wb");
        if (!f || fwrite(xq, sizeof(float), n_in, f) != n_in) { perror(xq_path); return 1; }
        fclose(f);
    }
    in_t.v2.type = QNN_TENSOR_TYPE_APP_WRITE;
    in_t.v2.memType = QNN_TENSORMEMTYPE_RAW;
    in_t.v2.clientBuf.data = in_buf;
    in_t.v2.clientBuf.dataSize = (uint32_t)in_bytes;
    out_t.v2.type = QNN_TENSOR_TYPE_APP_READ;
    out_t.v2.memType = QNN_TENSORMEMTYPE_RAW;
    out_t.v2.clientBuf.data = out_buf;
    out_t.v2.clientBuf.dataSize = (uint32_t)out_bytes;
    Qnn_Tensor_t inputs[1] = { in_t };
    Qnn_Tensor_t outputs[1] = { out_t };

    double t0 = now_ms();
    rc = qnn.graphExecute(graph, inputs, 1, outputs, 1, NULL, NULL);
    double t1 = now_ms();
    if (rc != QNN_SUCCESS) { printf("[error] graphExecute(first) rc=0x%x\n", rc); return 1; }
    printf("[exec] first_cold_ms=%.3f\n", t1 - t0);
    memline("after first execute");

    double *times = (double *)malloc(sizeof(double) * (size_t)(iters > 0 ? iters : 1));
    for (int i = 0; i < iters; ++i) {
        double a = now_ms();
        rc = qnn.graphExecute(graph, inputs, 1, outputs, 1, NULL, NULL);
        double b = now_ms();
        if (rc != QNN_SUCCESS) { printf("[error] graphExecute(loop) rc=0x%x\n", rc); return 1; }
        times[i] = b - a;
    }
    qsort(times, (size_t)iters, sizeof(double), cmp_double);
    double sum = 0.0;
    for (int i = 0; i < iters; ++i) sum += times[i];
    double mean = sum / iters;
    double med = times[iters / 2];
    double macs = 3.0 * (double)B * 512.0 * 2048.0;
    printf("[exec] B=%llu iters=%d mean_ms=%.3f median_ms=%.3f min_ms=%.3f max_ms=%.3f gmac_s=%.3f\n",
           (unsigned long long)B, iters, mean, med, times[0], times[iters - 1],
           macs / (med * 1e6));
    memline("after loop");

    uint16_t *oq = (uint16_t *)out_buf;
    float *y = (float *)calloc(n_out, sizeof(float));
    for (size_t i = 0; i < n_out; ++i) y[i] = ((float)oq[i] + (float)out_off) * out_scale;
    if (out_path) {
        f = fopen(out_path, "wb");
        if (!f || fwrite(y, sizeof(float), n_out, f) != n_out) { perror(out_path); return 1; }
        fclose(f);
    }
    printf("[out] first4=%.6f %.6f %.6f %.6f\n", y[0], y[1], y[2], y[3]);

    free(times); free(y); free(x); free(xq); free(in_buf); free(out_buf);
    qnn.contextFree(context, NULL);
    if (device) qnn.deviceFree(device);
    qnn.backendFree(backend);
    if (sysctx) qsys.systemContextFree(sysctx);
    if (weights_ptr && rpcmem_free) rpcmem_free(weights_ptr);
    free(bin);
    return 0;
}
