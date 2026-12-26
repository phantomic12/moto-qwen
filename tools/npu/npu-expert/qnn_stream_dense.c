/* Streamed MoE expert layer, double-buffered layer file. run <ctx> <layer_file> <x> <ids> <w> <Btok> <Bshape> <out> */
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

typedef Qnn_ErrorHandle_t (*get_providers_fn)(const QnnInterface_t***, uint32_t*);
typedef Qnn_ErrorHandle_t (*get_sys_providers_fn)(const QnnSystemInterface_t***, uint32_t*);
typedef void* (*rpcmem_alloc_fn)(int, uint32_t, int);
typedef int (*rpcmem_to_fd_fn)(void*);
typedef void (*rpcmem_free_fn)(void*);

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
static uint64_t mem_available_kb(void) {
    FILE *f = fopen("/proc/meminfo", "r"); char line[256]; uint64_t v = 0;
    if (!f) return 0;
    while (fgets(line, sizeof(line), f))
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            sscanf(line + 13, " %llu", (unsigned long long *)&v); break;
        }
    fclose(f); return v;
}
static uint64_t vm_kb(const char *key) {
    FILE *f = fopen("/proc/self/status", "r"); char line[256]; uint64_t v = 0;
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
    int fd;
    char *buf[2];
    size_t chunk;
    int nchunk;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int ready[2], freeb[2];
    double read_ms;
    uint64_t bytes_read;
} Reader;
static void *reader_main(void *arg) {
    Reader *r = (Reader *)arg;
    for (int c = 0; c < r->nchunk; ++c) {
        int b = c & 1;
        pthread_mutex_lock(&r->mu);
        while (!r->freeb[b]) pthread_cond_wait(&r->cv, &r->mu);
        r->freeb[b] = 0;
        pthread_mutex_unlock(&r->mu);
        double a = now_ms();
        ssize_t total = 0;
        while ((size_t)total < r->chunk) {
            ssize_t got = read(r->fd, r->buf[b] + total, r->chunk - (size_t)total);
            if (got <= 0) break;
            total += got;
        }
        ssize_t actual = total;
        if (total < (ssize_t)r->chunk && total > 0 && c == r->nchunk - 1) {
            memset(r->buf[b] + total, 0, r->chunk - (size_t)total);
            total = (ssize_t)r->chunk;
        }
        double t = now_ms() - a;
        pthread_mutex_lock(&r->mu);
        r->ready[b] = (total == (ssize_t)r->chunk) ? 1 : -1;
        r->read_ms += t;
        r->bytes_read += (uint64_t)(actual > 0 ? actual : 0);
        pthread_cond_broadcast(&r->cv);
        pthread_mutex_unlock(&r->mu);
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s genblob|run ...\n", argv[0]); return 2; }
    int is_gen = strcmp(argv[1], "genblob") == 0;
    if (is_gen && argc != 4) { fprintf(stderr, "genblob <ctx> <blob>\n"); return 2; }
    if (!is_gen && argc != 9 && argc != 10) {
        fprintf(stderr, "run <ctx> <blobs> <x> <ids> <w> <Bshape> <out> [tokscale]\n"); return 2;
    }
    int tokscale = argc > 9 ? atoi(argv[9]) : 0;
    const char *ctx_path = argv[2];
    memline("start");

    void *htp = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
    if (!htp) { printf("[error] dlopen HTP\n"); return 1; }
    get_providers_fn gp = (get_providers_fn)dlsym(htp, "QnnInterface_getProviders");
    const QnnInterface_t **provs = NULL; uint32_t np = 0;
    if (!gp || gp(&provs, &np) != QNN_SUCCESS || !provs || !np) { printf("[error] getProviders\n"); return 1; }
    QNN_INTERFACE_VER_TYPE qnn = provs[0]->QNN_INTERFACE_VER_NAME;
    void *syslib = dlopen("libQnnSystem.so", RTLD_NOW | RTLD_LOCAL);
    get_sys_providers_fn gs = (get_sys_providers_fn)dlsym(syslib, "QnnSystemInterface_getProviders");
    const QnnSystemInterface_t **sp = NULL; uint32_t nsp = 0;
    if (!gs || gs(&sp, &nsp) != QNN_SUCCESS || !sp || !nsp) { printf("[error] getSysProviders\n"); return 1; }
    QNN_SYSTEM_INTERFACE_VER_TYPE qsys = sp[0]->QNN_SYSTEM_INTERFACE_VER_NAME;
    void *cdsp = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    rpcmem_alloc_fn ralloc = (rpcmem_alloc_fn)dlsym(cdsp, "rpcmem_alloc");
    rpcmem_to_fd_fn rtofd = (rpcmem_to_fd_fn)dlsym(cdsp, "rpcmem_to_fd");
    rpcmem_free_fn rfree = (rpcmem_free_fn)dlsym(cdsp, "rpcmem_free");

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
    const QnnSystemContext_GraphInfo_t *ginfo = NULL; uint32_t ng = 0;
    if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) {
        ng = info->contextBinaryInfoV1.numGraphs; ginfo = info->contextBinaryInfoV1.graphs;
    } else if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
        ng = info->contextBinaryInfoV2.numGraphs; ginfo = info->contextBinaryInfoV2.graphs;
    } else {
        ng = info->contextBinaryInfoV3.numGraphs; ginfo = info->contextBinaryInfoV3.graphs;
    }
    if (!ng) { printf("[error] no graphs\n"); return 1; }
    char gname[256];
    snprintf(gname, sizeof(gname), "%s", ginfo[0].graphInfoV1.graphName);
    Qnn_Tensor_t in_t = ginfo[0].graphInfoV1.graphInputs[0];
    Qnn_Tensor_t out_t = ginfo[0].graphInfoV1.graphOutputs[0];
    uint32_t in_dims[4], out_dims[4];
    size_t n_in = 1, n_out = 1;
    for (uint32_t i = 0; i < in_t.v2.rank; ++i) { in_dims[i] = in_t.v2.dimensions[i]; n_in *= in_dims[i]; }
    for (uint32_t i = 0; i < out_t.v2.rank; ++i) { out_dims[i] = out_t.v2.dimensions[i]; n_out *= out_dims[i]; }
    in_t.v2.dimensions = in_dims; out_t.v2.dimensions = out_dims;
    float in_scale = in_t.v2.quantizeParams.scaleOffsetEncoding.scale;
    int32_t in_off = in_t.v2.quantizeParams.scaleOffsetEncoding.offset;
    float out_scale = out_t.v2.quantizeParams.scaleOffsetEncoding.scale;
    int32_t out_off = out_t.v2.quantizeParams.scaleOffsetEncoding.offset;

    Qnn_BackendHandle_t backend = NULL;
    Qnn_DeviceHandle_t device = NULL;
    qnn.backendCreate(NULL, NULL, &backend);
    qnn.deviceCreate(NULL, NULL, &device);

    Qnn_ContextHandle_t ctx = NULL;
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
    uint64_t wsize = wprop.weightsBufferSize;
    void *wptr = ralloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)wsize);
    int wfd = rtofd(wptr);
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
    printf("[setup] graph=%s in=%zu out=%zu in_scale=%.9g in_off=%d out_scale=%.9g out_off=%d "
           "weights_buffer=%llu finalize_ms=%.3f\n", gname, n_in, n_out, in_scale, in_off,
           out_scale, out_off, (unsigned long long)wsize, t1 - t0);
    Qnn_GraphHandle_t graph = NULL;
    if (qnn.graphRetrieve(ctx, gname, &graph) != QNN_SUCCESS) { printf("[error] graphRetrieve\n"); return 1; }

    if (is_gen) {
        const char *blob_out = argv[3];
        FILE *bf = fopen(blob_out, "wb");
        if (!bf || fwrite(wptr, 1, (size_t)wsize, bf) != (size_t)wsize) { perror("blob"); return 1; }
        fclose(bf);
        printf("[genblob] wrote %s bytes=%llu\n", blob_out, (unsigned long long)wsize);
        memline("end");
        return 0;
    }

    const char *blobs_path = argv[3], *x_path = argv[4], *ids_path = argv[5],
               *w_path = argv[6], *out_path = argv[9];
    size_t Btokens = (size_t)atoi(argv[7]);
    size_t Bshape = (size_t)atoi(argv[8]);
    if (n_in != Bshape * 2048u || n_out != Bshape * 2048u) {
        printf("[error] shape mismatch graph B=%zu vs %zu\n", n_in / 2048u, Bshape); return 1;
    }
    const size_t B = Btokens, TOPK = 8, D = 2048;
    float *x = malloc(B * D * sizeof(float));
    uint16_t *ids = malloc(B * TOPK * sizeof(uint16_t));
    float *gw = malloc(B * TOPK * sizeof(float));
    float *out = calloc(B * D, sizeof(float));
    FILE *xf = fopen(x_path, "rb");
    if (!xf || fread(x, sizeof(float), B * D, xf) != B * D) { perror(x_path); return 1; }
    fclose(xf);
    xf = fopen(ids_path, "rb");
    if (!xf || fread(ids, sizeof(uint16_t), B * TOPK, xf) != B * TOPK) { perror(ids_path); return 1; }
    fclose(xf);
    xf = fopen(w_path, "rb");
    if (!xf || fread(gw, sizeof(float), B * TOPK, xf) != B * TOPK) { perror(w_path); return 1; }
    fclose(xf);

    /* expert-major grouping, same as engine: eoff[e]..eoff[e+1] pairs */
    uint64_t eoff[257]; memset(eoff, 0, sizeof(eoff));
    for (size_t i = 0; i < B * TOPK; ++i) eoff[ids[i] + 1u]++;
    for (size_t e = 0; e < 256; ++e) eoff[e + 1] += eoff[e];
    uint64_t epos[256]; memset(epos, 0, sizeof(epos));
    uint16_t *etok = malloc(B * TOPK * sizeof(uint16_t)); float *ew = malloc(B * TOPK * sizeof(float));
    for (size_t t = 0; t < B; ++t)
        for (size_t k = 0; k < TOPK; ++k) {
            uint16_t e = ids[t * TOPK + k];
            uint64_t idx = eoff[e] + epos[e]++;
            etok[idx] = (uint16_t)t; ew[idx] = gw[t * TOPK + k];
        }
    uint64_t distinct = 0, passes = 0, overflow = 0, maxcnt = 0;
    for (size_t e = 0; e < 256; ++e) {
        uint64_t cnt = eoff[e + 1] - eoff[e];
        if (!cnt) continue;
        distinct++;
        if (cnt > maxcnt) maxcnt = cnt;
        if (cnt > Bshape) overflow++;
        passes += (cnt + Bshape - 1) / Bshape;
    }
    printf("[routing] pairs=%zu distinct=%llu toks_per_hit=%.3f max_cnt=%llu Bshape=%zu "
           "passes=%llu overflow_experts=%llu\n", B * TOPK, (unsigned long long)distinct,
           (double)(B * TOPK) / (double)distinct, (unsigned long long)maxcnt, Bshape,
           (unsigned long long)passes, (unsigned long long)overflow);

    int bfd = open(blobs_path, O_RDONLY);
    if (bfd < 0) { perror(blobs_path); return 1; }
    posix_fadvise(bfd, 0, 0, POSIX_FADV_DONTNEED);
    unsigned char hdr[4096];
    if (pread(bfd, hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr) || memcmp(hdr, "DENSE1", 6) != 0) {
        printf("[error] not a dense layer file"); return 1;
    }
    uint64_t P = 0;
    memcpy(&P, hdr + 8, 8);
    size_t order[256]; int nexp = 0;
    for (size_t e = 0; e < 256; ++e) {
        uint64_t off = 0; memcpy(&off, hdr + 16 + 8 * e, 8);
        if (off != ~(uint64_t)0) order[nexp++] = e;
    }
    lseek(bfd, 4096, SEEK_SET);
    const size_t PERCHUNK = 32;
    const size_t CHUNK = PERCHUNK * (size_t)P;
    const size_t NCHUNK = (size_t)((nexp + (int)PERCHUNK - 1) / (int)PERCHUNK);
    printf("[dense] payload=%llu experts=%d chunks=%zu chunk_bytes=%zu",
           (unsigned long long)P, nexp, NCHUNK, CHUNK);
    memset(wptr, 0, (size_t)wsize);
    char *bufs[2] = { malloc(CHUNK), malloc(CHUNK) };
    if (!bufs[0] || !bufs[1]) { printf("[error] alloc chunks"); return 1; }
    uint16_t *iq = malloc(n_in * 2);
    uint16_t *oq = malloc(n_out * 2);
    if (!iq || !oq) { printf("[error] alloc"); return 1; }
    in_t.v2.type = QNN_TENSOR_TYPE_APP_WRITE; in_t.v2.memType = QNN_TENSORMEMTYPE_RAW;
    in_t.v2.clientBuf.data = iq; in_t.v2.clientBuf.dataSize = (uint32_t)(n_in * 2);
    out_t.v2.type = QNN_TENSOR_TYPE_APP_READ; out_t.v2.memType = QNN_TENSORMEMTYPE_RAW;
    out_t.v2.clientBuf.data = oq; out_t.v2.clientBuf.dataSize = (uint32_t)(n_out * 2);
    double read_ms = 0, copy_ms = 0, prep_ms = 0, exec_ms = 0, acc_ms = 0;
    uint64_t read_bytes = 0, calls = 0;
    double wsum[1024]; memset(wsum, 0, sizeof(wsum));
    Reader rd; memset(&rd, 0, sizeof(rd));
    rd.fd = bfd; rd.buf[0] = bufs[0]; rd.buf[1] = bufs[1]; rd.chunk = CHUNK; rd.nchunk = (int)NCHUNK;
    pthread_mutex_init(&rd.mu, NULL); pthread_cond_init(&rd.cv, NULL);
    rd.freeb[0] = rd.freeb[1] = 1;
    pthread_t thr;
    double wall0 = now_ms();
    pthread_create(&thr, NULL, reader_main, &rd);
    for (size_t c = 0; c < NCHUNK; ++c) {
        int bi = (int)(c & 1);
        char *cur = bufs[bi];
        pthread_mutex_lock(&rd.mu);
        while (!rd.ready[bi]) pthread_cond_wait(&rd.cv, &rd.mu);
        int ok = rd.ready[bi];
        pthread_mutex_unlock(&rd.mu);
        if (ok != 1) { printf("[error] read chunk %zu failed", c); return 1; }
        (void)0;
        size_t maxj = (c * PERCHUNK + PERCHUNK <= (size_t)nexp) ? PERCHUNK : (size_t)nexp - c * PERCHUNK;
        for (size_t j = 0; j < maxj; ++j) {
            size_t e = order[c * PERCHUNK + j];
            uint64_t cnt = eoff[e + 1] - eoff[e];
            if (!cnt) continue;
            size_t off_in_chunk = j * (size_t)P;
            double a = now_ms();
            memcpy(wptr, cur + off_in_chunk, (size_t)P);
            double b = now_ms(); copy_ms += b - a;
            const uint16_t *toks = etok + eoff[e];
            const float *wg = ew + eoff[e];
            for (uint64_t p = 0; p < (cnt + Bshape - 1) / Bshape; ++p) {
                double d0 = now_ms();
                memset(iq, 0, n_in * 2);
                for (size_t ss = 0; ss < Bshape; ++ss) {
                    uint64_t idx = p * Bshape + ss;
                    if (idx >= cnt) break;
                    uint16_t t = toks[idx];
                    const float *xt = x + (size_t)t * D;
                    for (size_t i = 0; i < D; ++i) {
                        long q = lround((double)xt[i] / (double)in_scale - (double)in_off);
                        if (q < 0) q = 0; if (q > 65535) q = 65535;
                        iq[ss * D + i] = (uint16_t)q;
                    }
                }
                double d1 = now_ms();
                Qnn_ErrorHandle_t rc = qnn.graphExecute(graph, &in_t, 1, &out_t, 1, NULL, NULL);
                double d2 = now_ms();
                if (rc != QNN_SUCCESS) { printf("[error] exec rc=0x%lx", (unsigned long)rc); return 1; }
                prep_ms += d1 - d0; exec_ms += d2 - d1; calls++;
                for (size_t ss = 0; ss < Bshape; ++ss) {
                    uint64_t idx = p * Bshape + ss;
                    if (idx >= cnt) break;
                    uint16_t t = toks[idx];
                    float g = wg[idx];
                    wsum[t] += g;
                    float *ot = out + (size_t)t * D;
                    const uint16_t *yq = oq + ss * D;
                    for (size_t i = 0; i < D; ++i) {
                        float y = ((float)yq[i] + (float)out_off) * out_scale;
                        ot[i] += g * y;
                    }
                }
                acc_ms += now_ms() - d2;
            }
        }
        pthread_mutex_lock(&rd.mu);
        rd.ready[bi] = 0; rd.freeb[bi] = 1;
        pthread_cond_broadcast(&rd.cv);
        pthread_mutex_unlock(&rd.mu);
    }
    pthread_join(thr, NULL);
    read_ms = rd.read_ms;
    read_bytes = rd.bytes_read;
    double wall1 = now_ms();
    {   int bad = 0; double worst = 0;
        for (size_t t = 0; t < B; ++t) {
            double want = 0; for (size_t k = 0; k < TOPK; ++k) want += gw[t * TOPK + k];
            double d = fabs(wsum[t] - want);
            if (d > 1e-6) bad++;
            if (d > worst) worst = d;
        }
        printf("[wsum] bad_tokens=%d worst_diff=%.6f\n", bad, worst);
    }
    printf("[layer] tokscale=%d distinct=%llu calls=%llu read_bytes=%llu read_MiB=%.1f read_ms=%.1f "
           "read_GB_s=%.3f copy_ms=%.1f prep_ms=%.1f exec_ms=%.1f call_ms=%.3f acc_ms=%.1f "
           "wall_ms=%.1f\n", tokscale, (unsigned long long)distinct, (unsigned long long)calls,
           (unsigned long long)read_bytes, (double)read_bytes / 1048576.0, read_ms,
           read_ms > 0 ? (double)read_bytes / (read_ms * 1e6) : 0.0,
           copy_ms, prep_ms, exec_ms, calls ? exec_ms / (double)calls : 0.0, acc_ms,
           wall1 - wall0);
    FILE *of = fopen(out_path, "wb");
    if (!of || fwrite(out, sizeof(float), B * D, of) != B * D) { perror(out_path); return 1; }
    fclose(of);
    printf("[layer] wrote %s (256x2048 floats)\n", out_path);
    memline("end");
    close(bfd);
    return 0;
}
