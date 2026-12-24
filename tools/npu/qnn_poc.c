/* Minimal QNN HTP context-binary test for the Qwen4 dense matvec experiment.
 * Usage: qnn_poc <context.bin> [iters] [input.raw] [ref_logits.f32]
 * Loads libQnnHtp.so and libQnnSystem.so with dlopen, creates an HTP device and
 * context from the serialized binary, runs the graph, and prints latency,
 * throughput, output/ref error and process memory. The Hexagon skeleton is
 * loaded by libQnnHtpV73Stub.so through ADSP_LIBRARY_PATH.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <dlfcn.h>
#include <unistd.h>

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
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static uint64_t read_mem_kb(const char *key) {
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
static size_t elem_count(const Qnn_Tensor_t *t) {
    size_t n = 1;
    const Qnn_Tensor_t *tt = t;
    if (tt->version == QNN_TENSOR_VERSION_2) {
        for (uint32_t i = 0; i < tt->v2.rank; ++i) n *= (size_t)tt->v2.dimensions[i];
    } else {
        for (uint32_t i = 0; i < tt->v1.rank; ++i) n *= (size_t)tt->v1.dimensions[i];
    }
    return n;
}
static const char *dtype_name(uint32_t dt) {
    switch (dt) {
        case QNN_DATATYPE_UFIXED_POINT_8: return "UFIXED8";
        case QNN_DATATYPE_UFIXED_POINT_16: return "UFIXED16";
        case QNN_DATATYPE_SFIXED_POINT_8: return "SFIXED8";
        case QNN_DATATYPE_SFIXED_POINT_16: return "SFIXED16";
        case QNN_DATATYPE_FLOAT_32: return "FLOAT32";
        case QNN_DATATYPE_FLOAT_16: return "FLOAT16";
        default: return "OTHER";
    }
}
static uint16_t *read_file(const char *path, size_t *out_size) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0) { fclose(f); return NULL; }
    uint16_t *buf = (uint16_t *)malloc((size_t)n);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *out_size = (size_t)n;
    return buf;
}
static void qtensor_info(const char *tag, const Qnn_Tensor_t *t) {
    if (t->version == QNN_TENSOR_VERSION_2) {
        const Qnn_TensorV2_t *v = &t->v2;
        const Qnn_QuantizeParams_t *q = &v->quantizeParams;
        printf("[%s] name=%s version=v2 type=%d dtype=%s(%u) rank=%u dims=",
               tag, v->name ? v->name : "?", (int)v->type, dtype_name(v->dataType), v->dataType, v->rank);
        for (uint32_t i = 0; i < v->rank; ++i) printf("%s%llu", i ? "x" : "", (unsigned long long)v->dimensions[i]);
        printf(" quantDef=%d enc=%d", (int)q->encodingDefinition, (int)q->quantizationEncoding);
        if (q->quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
            printf(" scale=%.12g offset=%d", q->scaleOffsetEncoding.scale, q->scaleOffsetEncoding.offset);
        }
        printf("\n");
    } else {
        printf("[%s] version=v1\n", tag);
    }
}

static int fail(const char *what, Qnn_ErrorHandle_t rc) {
    printf("[error] %s rc=0x%x\n", what, (unsigned)rc);
    return -1;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <context.bin> [iters] [input.raw] [ref_logits.f32]\n", argv[0]);
        return 2;
    }
    const char *ctx_path = argv[1];
    int iters = argc > 2 ? atoi(argv[2]) : 20;
    if (iters < 1) iters = 1;
    const char *input_path = argc > 3 ? argv[3] : NULL;
    const char *ref_path = argc > 4 ? argv[4] : NULL;

    uint64_t rss0 = read_mem_kb("VmRSS:");
    unsigned long long hwm0 = 0; (void)hwm0;
    printf("[mem] start VmRSS=%llu kB MemAvailable=%llu kB\n",
           (unsigned long long)rss0, (unsigned long long)mem_available_kb());

    void *htp = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
    if (!htp) { printf("[error] dlopen libQnnHtp.so: %s\n", dlerror()); return 1; }
    get_providers_fn get_prov = (get_providers_fn)dlsym(htp, "QnnInterface_getProviders");
    if (!get_prov) { printf("[error] dlsym QnnInterface_getProviders: %s\n", dlerror()); return 1; }
    const QnnInterface_t **provs = NULL;
    uint32_t nprov = 0;
    if (get_prov(&provs, &nprov) != QNN_SUCCESS || !provs || nprov == 0) {
        printf("[error] QnnInterface_getProviders failed\n");
        return 1;
    }
    QNN_INTERFACE_VER_TYPE qnn = provs[0]->QNN_INTERFACE_VER_NAME;
    printf("[qnn] backendId=%u provider=%s api=%u.%u\n", provs[0]->backendId,
           provs[0]->providerName ? provs[0]->providerName : "?",
           provs[0]->apiVersion.coreApiVersion.major, provs[0]->apiVersion.coreApiVersion.minor);

    void *syslib = dlopen("libQnnSystem.so", RTLD_NOW | RTLD_LOCAL);
    if (!syslib) { printf("[error] dlopen libQnnSystem.so: %s\n", dlerror()); return 1; }
    get_sys_providers_fn get_sys_prov =
        (get_sys_providers_fn)dlsym(syslib, "QnnSystemInterface_getProviders");
    if (!get_sys_prov) { printf("[error] dlsym QnnSystemInterface_getProviders: %s\n", dlerror()); return 1; }
    const QnnSystemInterface_t **sprovs = NULL;
    uint32_t nsprov = 0;
    if (get_sys_prov(&sprovs, &nsprov) != QNN_SUCCESS || !sprovs || nsprov == 0) {
        printf("[error] QnnSystemInterface_getProviders failed\n");
        return 1;
    }
    QNN_SYSTEM_INTERFACE_VER_TYPE qsys = sprovs[0]->QNN_SYSTEM_INTERFACE_VER_NAME;

    size_t bin_size = 0;
    uint16_t *bin = read_file(ctx_path, &bin_size);
    if (!bin) return 1;
    printf("[bin] path=%s size=%zu bytes\n", ctx_path, bin_size);

    QnnSystemContext_Handle_t sysctx = NULL;
    Qnn_ErrorHandle_t rc = qsys.systemContextCreate(&sysctx);
    if (rc != QNN_SUCCESS) return fail("systemContextCreate", rc);
    const QnnSystemContext_BinaryInfo_t *info = NULL;
    Qnn_ContextBinarySize_t info_size = 0;
    rc = qsys.systemContextGetBinaryInfo(sysctx, bin, bin_size, &info, &info_size);
    if (rc != QNN_SUCCESS || !info) return fail("systemContextGetBinaryInfo", rc);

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
    if (ngraphs < 1 || !ginfo) { printf("[error] no graphs in binary info\n"); return 1; }
    const char *graph_name = ginfo->graphInfoV1.graphName;
    printf("[bin] backendId=%u buildId=%s soc=%s graphs=%u graph[0]=%s inputs=%u outputs=%u\n",
           info->contextBinaryInfoV1.backendId,
           info->contextBinaryInfoV1.buildId ? info->contextBinaryInfoV1.buildId : "?",
           info->contextBinaryInfoV1.socVersion ? info->contextBinaryInfoV1.socVersion : "?",
           ngraphs, graph_name ? graph_name : "?",
           ginfo->graphInfoV1.numGraphInputs, ginfo->graphInfoV1.numGraphOutputs);
    if (ginfo->graphInfoV1.numGraphInputs < 1 || ginfo->graphInfoV1.numGraphOutputs < 1) {
        printf("[error] expected one input and one output\n");
        return 1;
    }
    qtensor_info("in-meta", &ginfo->graphInfoV1.graphInputs[0]);
    qtensor_info("out-meta", &ginfo->graphInfoV1.graphOutputs[0]);
    // Copy metadata tensors before freeing system context; dimensions pointers live in bin.
    Qnn_Tensor_t in_t = ginfo->graphInfoV1.graphInputs[0];
    Qnn_Tensor_t out_t = ginfo->graphInfoV1.graphOutputs[0];
    size_t n_in = elem_count(&in_t);
    size_t n_out = elem_count(&out_t);
    // Keep sysctx alive: graph name and tensor dimensions point into its metadata.

    Qnn_BackendHandle_t backend = NULL;
    rc = qnn.backendCreate(NULL, NULL, &backend);
    if (rc != QNN_SUCCESS) return fail("backendCreate", rc);
    Qnn_DeviceHandle_t device = NULL;
    rc = qnn.deviceCreate(NULL, NULL, &device);
    if (rc != QNN_SUCCESS) return fail("deviceCreate", rc);
    Qnn_ContextHandle_t context = NULL;
    rc = qnn.contextCreateFromBinary(backend, device, NULL, bin, bin_size, &context, NULL);
    if (rc != QNN_SUCCESS) return fail("contextCreateFromBinary", rc);
    Qnn_GraphHandle_t graph = NULL;
    rc = qnn.graphRetrieve(context, graph_name, &graph);
    if (rc != QNN_SUCCESS) return fail("graphRetrieve", rc);
    printf("[qnn] context and graph '%s' ready\n", graph_name);

    // Allocate client buffers: use input/output dtype byte width (uint16 expected here).
    size_t in_bytes = n_in * 2, out_bytes = n_out * 2;
    void *in_buf = calloc(1, in_bytes);
    void *out_buf = calloc(1, out_bytes);
    if (!in_buf || !out_buf) { printf("[error] calloc io buffers failed\n"); return 1; }

    if (in_t.version != QNN_TENSOR_VERSION_2 || out_t.version != QNN_TENSOR_VERSION_2) {
        printf("[error] expected Qnn_Tensor v2 metadata\n");
        return 1;
    }
    if (in_t.v2.dataType != QNN_DATATYPE_UFIXED_POINT_16 ||
        out_t.v2.dataType != QNN_DATATYPE_UFIXED_POINT_16) {
        printf("[error] expected UFIXED_POINT_16 input/output, got %u/%u\n",
               in_t.v2.dataType, out_t.v2.dataType);
        return 1;
    }
    if (in_t.v2.quantizeParams.quantizationEncoding != QNN_QUANTIZATION_ENCODING_SCALE_OFFSET ||
        out_t.v2.quantizeParams.quantizationEncoding != QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
        printf("[error] expected scale-offset encodings\n");
        return 1;
    }
    float in_scale = in_t.v2.quantizeParams.scaleOffsetEncoding.scale;
    int32_t in_off = in_t.v2.quantizeParams.scaleOffsetEncoding.offset;
    float out_scale = out_t.v2.quantizeParams.scaleOffsetEncoding.scale;
    int32_t out_off = out_t.v2.quantizeParams.scaleOffsetEncoding.offset;

    // Input floats: read raw f32 file (n_in floats) or make a deterministic vector.
    float *x = (float *)calloc(n_in, sizeof(float));
    if (input_path) {
        FILE *f = fopen(input_path, "rb");
        if (!f) { perror(input_path); return 1; }
        size_t got = fread(x, sizeof(float), n_in, f);
        fclose(f);
        if (got != n_in) { printf("[error] input read %zu != %zu floats\n", got, n_in); return 1; }
    } else {
        uint32_t s = 0x12345678u;
        for (size_t i = 0; i < n_in; ++i) {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            x[i] = ((float)(s & 0xffff) / 32768.0f) - 1.0f;
        }
    }
    uint16_t *iq = (uint16_t *)in_buf;
    for (size_t i = 0; i < n_in; ++i) {
        double q = (double)x[i] / (double)in_scale - (double)in_off;
        long r = lround(q);
        if (r < 0) r = 0;
        if (r > 65535) r = 65535;
        iq[i] = (uint16_t)r;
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
    if (rc != QNN_SUCCESS) return fail("graphExecute(first)", rc);
    printf("[exec] first_cold_ms=%.3f\n", t1 - t0);

    double *times = (double *)malloc(sizeof(double) * (size_t)iters);
    for (int i = 0; i < iters; ++i) {
        double a = now_ms();
        rc = qnn.graphExecute(graph, inputs, 1, outputs, 1, NULL, NULL);
        double b = now_ms();
        if (rc != QNN_SUCCESS) return fail("graphExecute(loop)", rc);
        times[i] = b - a;
    }
    qsort(times, (size_t)iters, sizeof(double), cmp_double);
    double sum = 0.0;
    for (int i = 0; i < iters; ++i) sum += times[i];
    double mean = sum / iters;
    double med = times[iters / 2];
    printf("[exec] iters=%d mean_ms=%.3f median_ms=%.3f min_ms=%.3f max_ms=%.3f throughput_tps=%.3f\n",
           iters, mean, med, times[0], times[iters - 1], 1000.0 / mean);

    // Dequantize output.
    uint16_t *oq = (uint16_t *)out_buf;
    float *y = (float *)calloc(n_out, sizeof(float));
    for (size_t i = 0; i < n_out; ++i) {
        y[i] = ((float)oq[i] + (float)out_off) * out_scale;
    }
    printf("[out] first4=%.6f %.6f %.6f %.6f\n", y[0], y[1], y[2], y[3]);

    if (ref_path) {
        size_t ref_bytes = 0;
        float *ref = (float *)read_file(ref_path, &ref_bytes);
        if (!ref) { printf("[error] could not read ref\n"); return 1; }
        if (ref_bytes != n_out * sizeof(float)) {
            printf("[error] ref bytes %zu != %zu\n", ref_bytes, n_out * sizeof(float));
            free(ref);
            return 1;
        }
        double maxabs = 0.0, sqe = 0.0, sqr = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (size_t i = 0; i < n_out; ++i) {
            double e = (double)y[i] - (double)ref[i];
            double ae = fabs(e);
            if (ae > maxabs) maxabs = ae;
            sqe += e * e;
            sqr += (double)ref[i] * (double)ref[i];
            dot += (double)y[i] * (double)ref[i];
            n1 += (double)y[i] * (double)y[i];
            n2 += (double)ref[i] * (double)ref[i];
        }
        double rms_rel = sqrt(sqe / (sqr + 1e-30));
        double cos = dot / (sqrt(n1 * n2) + 1e-30);
        // top1/top5 ids
        size_t best = 0;
        for (size_t i = 1; i < n_out; ++i) if (ref[i] > ref[best]) best = i;
        size_t best_y = 0;
        for (size_t i = 1; i < n_out; ++i) if (y[i] > y[best_y]) best_y = i;
        printf("[check] maxabs=%.6f rms_rel=%.6f cos=%.8f ref_argmax=%zu npu_argmax=%zu match=%d\n",
               maxabs, rms_rel, cos, best, best_y, best == best_y ? 1 : 0);
        printf("[ref] first4=%.6f %.6f %.6f %.6f\n", ref[0], ref[1], ref[2], ref[3]);
        free(ref);
    }

    printf("[mem] end VmRSS=%llu kB VmHWM=%llu kB MemAvailable=%llu kB\n",
           (unsigned long long)read_mem_kb("VmRSS:"),
           (unsigned long long)read_mem_kb("VmHWM:"),
           (unsigned long long)mem_available_kb());

    free(times);
    free(y);
    free(x);
    free(in_buf);
    free(out_buf);
    qnn.contextFree(context, NULL);
    if (device) qnn.deviceFree(device);
    qnn.backendFree(backend);
    if (sysctx) qsys.systemContextFree(sysctx);
    free(bin);
    return 0;
}
