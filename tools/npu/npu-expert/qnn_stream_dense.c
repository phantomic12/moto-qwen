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

/* ---------- multi-block runall [--pipeline] <manifest> <Btok> <Bshape> ---------- */

typedef struct {
    Qnn_ContextHandle_t ctx;
    Qnn_GraphHandle_t graph;
    Qnn_MemHandle_t wm;
    void *wptr;
    uint64_t wsize;
    void *bin;
    QnnSystemContext_Handle_t sysctx;
    Qnn_Tensor_t in_t, out_t;
    uint32_t in_dims[4], out_dims[4];
    size_t n_in, n_out;
    float in_scale, out_scale;
    int32_t in_off, out_off;
    char gname[256];
} BContext;

static int load_bctx(BContext *bc, const QNN_INTERFACE_VER_TYPE *qnn,
                     const QNN_SYSTEM_INTERFACE_VER_TYPE *qsys,
                     Qnn_BackendHandle_t backend, Qnn_DeviceHandle_t device,
                     rpcmem_alloc_fn ralloc, rpcmem_to_fd_fn rtofd,
                     const char *ctx_path, size_t Bshape) {
    memset(bc, 0, sizeof(*bc));
    FILE *f = fopen(ctx_path, "rb");
    if (!f) { perror(ctx_path); return -1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    void *bin = malloc((size_t)n);
    if (!bin || fread(bin, 1, (size_t)n, f) != (size_t)n) { perror("ctx"); return -1; }
    fclose(f);
    bc->bin = bin;
    if (qsys->systemContextCreate(&bc->sysctx) != QNN_SUCCESS) { printf("[error] systemContextCreate\n"); return -1; }
    const QnnSystemContext_BinaryInfo_t *info = NULL;
    Qnn_ContextBinarySize_t isz = 0;
    if (qsys->systemContextGetBinaryInfo(bc->sysctx, bin, (size_t)n, &info, &isz) != QNN_SUCCESS) {
        printf("[error] getBinaryInfo\n"); return -1;
    }
    const QnnSystemContext_GraphInfo_t *ginfo = NULL; uint32_t ng = 0;
    if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) {
        ng = info->contextBinaryInfoV1.numGraphs; ginfo = info->contextBinaryInfoV1.graphs;
    } else if (info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
        ng = info->contextBinaryInfoV2.numGraphs; ginfo = info->contextBinaryInfoV2.graphs;
    } else {
        ng = info->contextBinaryInfoV3.numGraphs; ginfo = info->contextBinaryInfoV3.graphs;
    }
    if (!ng) { printf("[error] no graphs\n"); return -1; }
    snprintf(bc->gname, sizeof(bc->gname), "%s", ginfo[0].graphInfoV1.graphName);
    bc->in_t = ginfo[0].graphInfoV1.graphInputs[0];
    bc->out_t = ginfo[0].graphInfoV1.graphOutputs[0];
    bc->n_in = 1; bc->n_out = 1;
    for (uint32_t i = 0; i < bc->in_t.v2.rank; ++i) { bc->in_dims[i] = bc->in_t.v2.dimensions[i]; bc->n_in *= bc->in_dims[i]; }
    for (uint32_t i = 0; i < bc->out_t.v2.rank; ++i) { bc->out_dims[i] = bc->out_t.v2.dimensions[i]; bc->n_out *= bc->out_dims[i]; }
    bc->in_t.v2.dimensions = bc->in_dims; bc->out_t.v2.dimensions = bc->out_dims;
    bc->in_scale = bc->in_t.v2.quantizeParams.scaleOffsetEncoding.scale;
    bc->in_off = bc->in_t.v2.quantizeParams.scaleOffsetEncoding.offset;
    bc->out_scale = bc->out_t.v2.quantizeParams.scaleOffsetEncoding.scale;
    bc->out_off = bc->out_t.v2.quantizeParams.scaleOffsetEncoding.offset;
    if (bc->n_in != Bshape * 2048u || bc->n_out != Bshape * 2048u) {
        printf("[error] shape mismatch graph B=%zu vs %zu\n", bc->n_in / 2048u, Bshape); return -1;
    }
    QnnContext_Config_t cfg = QNN_CONTEXT_CONFIG_INIT;
    cfg.option = QNN_CONTEXT_CONFIG_OPTION_DEFER_GRAPH_INIT;
    cfg.isGraphInitDeferred = 1;
    const QnnContext_Config_t *cfgs[] = { &cfg, NULL };
    if (qnn->contextCreateFromBinary(backend, device, cfgs, bin, (size_t)n, &bc->ctx, NULL) != QNN_SUCCESS) {
        printf("[error] defer create\n"); return -1;
    }
    QnnContext_Property_t cprop = QNN_CONTEXT_PROPERTY_INIT;
    cprop.option = QNN_CONTEXT_PROPERTY_OPTION_CUSTOM;
    QnnContext_Property_t *cprops[] = { &cprop, NULL };
    QnnHtpContext_CustomProperty_t wprop = QNN_HTP_CONTEXT_CUSTOM_PROPERTY_INIT;
    wprop.option = QNN_HTP_CONTEXT_GET_PROP_WEIGHTS_BUFFER_SIZE;
    cprop.customProperty = &wprop;
    if (qnn->contextGetProperty(bc->ctx, cprops) != QNN_SUCCESS) { printf("[error] getProperty\n"); return -1; }
    bc->wsize = wprop.weightsBufferSize;
    bc->wptr = ralloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)bc->wsize);
    int wfd = rtofd(bc->wptr);
    Qnn_MemDescriptor_t md = QNN_MEM_DESCRIPTOR_INIT;
    md.memType = QNN_MEM_TYPE_CUSTOM;
    QnnMemHtp_Descriptor_t hd; memset(&hd, 0, sizeof(hd));
    hd.type = QNN_HTP_MEM_WEIGHTS_BUFFER; hd.size = bc->wsize;
    hd.weightsBufferConfig.fd = wfd; hd.weightsBufferConfig.offset = 0;
    md.customInfo = &hd;
    if (qnn->memRegister(bc->ctx, &md, 1u, &bc->wm) != QNN_SUCCESS) { printf("[error] memRegister\n"); return -1; }
    if (qnn->contextFinalize(bc->ctx, NULL) != QNN_SUCCESS) { printf("[error] finalize\n"); return -1; }
    if (qnn->graphRetrieve(bc->ctx, bc->gname, &bc->graph) != QNN_SUCCESS) { printf("[error] graphRetrieve\n"); return -1; }
    memset(bc->wptr, 0, (size_t)bc->wsize);
    return 0;
}

static void free_bctx(BContext *bc, const QNN_INTERFACE_VER_TYPE *qnn,
                      const QNN_SYSTEM_INTERFACE_VER_TYPE *qsys, rpcmem_free_fn rfree) {
    if (bc->ctx) qnn->contextFree(bc->ctx, NULL);
    if (bc->wptr && rfree) rfree(bc->wptr);
    if (bc->sysctx) qsys->systemContextFree(bc->sysctx);
    free(bc->bin);
    memset(bc, 0, sizeof(*bc));
}

typedef struct {
    int blk;
    char ctx_path[512], dense_path[512], x_path[512], ids_path[512], w_path[512], out_path[512];
    uint64_t P;
    int nexp;
    size_t order[256];
    size_t payload_bytes;
} Job;

static int read_job_header(Job *j) {
    int fd = open(j->dense_path, O_RDONLY);
    if (fd < 0) { perror(j->dense_path); return -1; }
    unsigned char hdr[4096];
    if (pread(fd, hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr) || memcmp(hdr, "DENSE1", 6) != 0) {
        printf("[error] not a dense layer file: %s\n", j->dense_path); close(fd); return -1;
    }
    uint64_t P = 0; memcpy(&P, hdr + 8, 8);
    j->P = P; j->nexp = 0;
    for (size_t e = 0; e < 256; ++e) {
        uint64_t off = 0; memcpy(&off, hdr + 16 + 8 * e, 8);
        if (off != ~(uint64_t)0) j->order[j->nexp++] = e;
    }
    j->payload_bytes = (size_t)P * (size_t)j->nexp;
    close(fd);
    return 0;
}

typedef struct {
    float *x; uint16_t *ids; float *gw; float *out;
    uint16_t *etok; float *ew;
    uint64_t eoff[257];
    uint16_t *iq; uint16_t *oq;
    uint64_t distinct, passes, overflow, maxcnt;
    size_t B, TOPK, D;
} JobRun;

static int prepare_jobrun(Job *j, JobRun *jr, size_t B, size_t Bshape) {
    const size_t TOPK = 8, D = 2048;
    memset(jr, 0, sizeof(*jr));
    jr->B = B; jr->TOPK = TOPK; jr->D = D;
    jr->x = malloc(B * D * sizeof(float));
    jr->ids = malloc(B * TOPK * sizeof(uint16_t));
    jr->gw = malloc(B * TOPK * sizeof(float));
    jr->out = calloc(B * D, sizeof(float));
    FILE *xf = fopen(j->x_path, "rb");
    if (!xf || fread(jr->x, sizeof(float), B * D, xf) != B * D) { perror(j->x_path); return -1; }
    fclose(xf);
    xf = fopen(j->ids_path, "rb");
    if (!xf || fread(jr->ids, sizeof(uint16_t), B * TOPK, xf) != B * TOPK) { perror(j->ids_path); return -1; }
    fclose(xf);
    xf = fopen(j->w_path, "rb");
    if (!xf || fread(jr->gw, sizeof(float), B * TOPK, xf) != B * TOPK) { perror(j->w_path); return -1; }
    fclose(xf);
    memset(jr->eoff, 0, sizeof(jr->eoff));
    for (size_t i = 0; i < B * TOPK; ++i) jr->eoff[jr->ids[i] + 1u]++;
    for (size_t e = 0; e < 256; ++e) jr->eoff[e + 1] += jr->eoff[e];
    uint64_t epos[256]; memset(epos, 0, sizeof(epos));
    jr->etok = malloc(B * TOPK * sizeof(uint16_t));
    jr->ew = malloc(B * TOPK * sizeof(float));
    for (size_t t = 0; t < B; ++t)
        for (size_t k = 0; k < TOPK; ++k) {
            uint16_t e = jr->ids[t * TOPK + k];
            uint64_t idx = jr->eoff[e] + epos[e]++;
            jr->etok[idx] = (uint16_t)t; jr->ew[idx] = jr->gw[t * TOPK + k];
        }
    jr->distinct = 0; jr->passes = 0; jr->overflow = 0; jr->maxcnt = 0;
    for (size_t e = 0; e < 256; ++e) {
        uint64_t cnt = jr->eoff[e + 1] - jr->eoff[e];
        if (!cnt) continue;
        jr->distinct++;
        if (cnt > jr->maxcnt) jr->maxcnt = cnt;
        if (cnt > Bshape) jr->overflow++;
        jr->passes += (cnt + Bshape - 1) / Bshape;
    }
    jr->iq = malloc(Bshape * D * 2);
    jr->oq = malloc(Bshape * D * 2);
    if (!jr->iq || !jr->oq) { printf("[error] alloc iq/oq\n"); return -1; }
    printf("[routing] blk=%d pairs=%zu distinct=%llu toks_per_hit=%.3f max_cnt=%llu Bshape=%zu passes=%llu overflow_experts=%llu\n",
           j->blk, B * TOPK, (unsigned long long)jr->distinct,
           (double)(B * TOPK) / (double)jr->distinct, (unsigned long long)jr->maxcnt, Bshape,
           (unsigned long long)jr->passes, (unsigned long long)jr->overflow);
    return 0;
}

static void free_jobrun(JobRun *jr) {
    free(jr->x); free(jr->ids); free(jr->gw); free(jr->out);
    free(jr->etok); free(jr->ew); free(jr->iq); free(jr->oq);
    memset(jr, 0, sizeof(*jr));
}

static int exec_prepared(Job *j, BContext *bc, const char *payload, JobRun *jr, size_t Bshape,
                         const QNN_INTERFACE_VER_TYPE *qnn,
                         double *copy_ms, double *prep_ms, double *exec_ms, double *acc_ms,
                         uint64_t *calls_out) {
    const size_t B = jr->B, TOPK = jr->TOPK, D = jr->D;
    double wsum[1024]; memset(wsum, 0, sizeof(wsum));
    double cm = 0, pm = 0, em = 0, am = 0; uint64_t calls = 0;
    bc->in_t.v2.type = QNN_TENSOR_TYPE_APP_WRITE; bc->in_t.v2.memType = QNN_TENSORMEMTYPE_RAW;
    bc->in_t.v2.clientBuf.data = jr->iq; bc->in_t.v2.clientBuf.dataSize = (uint32_t)(Bshape * D * 2);
    bc->out_t.v2.type = QNN_TENSOR_TYPE_APP_READ; bc->out_t.v2.memType = QNN_TENSORMEMTYPE_RAW;
    bc->out_t.v2.clientBuf.data = jr->oq; bc->out_t.v2.clientBuf.dataSize = (uint32_t)(Bshape * D * 2);
    (void)cm; (void)pm; (void)em; (void)am; (void)calls;
    for (int idx = 0; idx < j->nexp; ++idx) {
        size_t e = j->order[idx];
        uint64_t cnt = jr->eoff[e + 1] - jr->eoff[e];
        if (!cnt) continue;
        double a = now_ms();
        memcpy(bc->wptr, payload + (size_t)idx * (size_t)j->P, (size_t)j->P);
        double b = now_ms(); *copy_ms += b - a;
        const uint16_t *toks = jr->etok + jr->eoff[e];
        const float *wg = jr->ew + jr->eoff[e];
        for (uint64_t p = 0; p < (cnt + Bshape - 1) / Bshape; ++p) {
            double d0 = now_ms();
            memset(jr->iq, 0, Bshape * D * 2);
            for (size_t ss = 0; ss < Bshape; ++ss) {
                uint64_t ii = p * Bshape + ss;
                if (ii >= cnt) break;
                uint16_t t = toks[ii];
                const float *xt = jr->x + (size_t)t * D;
                for (size_t i = 0; i < D; ++i) {
                    long q = lround((double)xt[i] / (double)bc->in_scale - (double)bc->in_off);
                    if (q < 0) q = 0; if (q > 65535) q = 65535;
                    jr->iq[ss * D + i] = (uint16_t)q;
                }
            }
            double d1 = now_ms();
            Qnn_ErrorHandle_t rc = qnn->graphExecute(bc->graph, &bc->in_t, 1, &bc->out_t, 1, NULL, NULL);
            double d2 = now_ms();
            if (rc != QNN_SUCCESS) { printf("[error] exec rc=0x%lx", (unsigned long)rc); return -1; }
            *prep_ms += d1 - d0; *exec_ms += d2 - d1; *calls_out += 1;
            for (size_t ss = 0; ss < Bshape; ++ss) {
                uint64_t ii = p * Bshape + ss;
                if (ii >= cnt) break;
                uint16_t t = toks[ii];
                float g = wg[ii];
                wsum[t] += g;
                float *ot = jr->out + (size_t)t * D;
                const uint16_t *yq = jr->oq + ss * D;
                for (size_t i = 0; i < D; ++i) {
                    float y = ((float)yq[i] + (float)bc->out_off) * bc->out_scale;
                    ot[i] += g * y;
                }
            }
            *acc_ms += now_ms() - d2;
        }
    }
    (void)em; (void)am;
    int bad = 0; double worst = 0;
    for (size_t t = 0; t < B; ++t) {
        double want = 0; for (size_t k = 0; k < TOPK; ++k) want += jr->gw[t * TOPK + k];
        double d = fabs(wsum[t] - want);
        if (d > 1e-6) bad++;
        if (d > worst) worst = d;
    }
    printf("[wsum] blk=%d bad_tokens=%d worst_diff=%.6f\n", j->blk, bad, worst);
    FILE *of = fopen(j->out_path, "wb");
    if (!of || fwrite(jr->out, sizeof(float), B * D, of) != B * D) { perror(j->out_path); return -1; }
    fclose(of);
    return 0;
}

/* ---------- overlapped block execution (copy, prep, acc on worker threads) ---------- */

#define OV_NIQ 4
#define OV_NPREP 2

typedef struct {
    int eidx; int is_first, is_last; int ntok;
    const uint16_t *toks; const float *wg;
} OPass;

typedef struct {
    Job *j; JobRun *jr; BContext *bc[2]; char *payload;
    const QNN_INTERFACE_VER_TYPE *qnn;
    size_t Bshape, D;
    int nexp, npass; OPass *passes;
    uint16_t *iq[OV_NIQ], *oq[2];
    double *wsum;
    float in_scale, out_scale; int32_t in_off, out_off;
    double copy_ms, prep_ms, acc_ms;
    double wait_copy, wait_prep, wait_acc;
    pthread_mutex_t mu; pthread_cond_t cv;
    int copy_free[2], copy_ready[2];
    int prep_free[OV_NIQ], prep_ready[OV_NIQ], prep_next;
    int acc_free[2], acc_ready[2], acc_done;
} Overlap;

static void *ov_copy_main(void *arg) {
    Overlap *o = (Overlap *)arg;
    for (int idx = 0; idx < o->nexp; ++idx) {
        int s = idx & 1;
        pthread_mutex_lock(&o->mu);
        while (!o->copy_free[s]) pthread_cond_wait(&o->cv, &o->mu);
        o->copy_free[s] = 0;
        pthread_mutex_unlock(&o->mu);
        double a = now_ms();
        memcpy(o->bc[s]->wptr, o->payload + (size_t)idx * (size_t)o->j->P, (size_t)o->j->P);
        double b = now_ms();
        pthread_mutex_lock(&o->mu);
        o->copy_ms += b - a;
        o->copy_ready[s] = idx + 1;
        pthread_cond_broadcast(&o->cv);
        pthread_mutex_unlock(&o->mu);
    }
    return NULL;
}

static void *ov_prep_main(void *arg) {
    Overlap *o = (Overlap *)arg;
    JobRun *jr = o->jr;
    for (;;) {
        pthread_mutex_lock(&o->mu);
        while (o->prep_next < o->npass && !o->prep_free[o->prep_next % OV_NIQ])
            pthread_cond_wait(&o->cv, &o->mu);
        if (o->prep_next >= o->npass) { pthread_mutex_unlock(&o->mu); break; }
        int k = o->prep_next++;
        int s = k % OV_NIQ;
        o->prep_free[s] = 0;
        pthread_mutex_unlock(&o->mu);
        double a = now_ms();
        memset(o->iq[s], 0, o->Bshape * o->D * 2);
        OPass *p = &o->passes[k];
        for (int ss = 0; ss < p->ntok; ++ss) {
            uint16_t t = p->toks[ss];
            const float *xt = jr->x + (size_t)t * o->D;
            for (size_t i = 0; i < o->D; ++i) {
                long q = lround((double)xt[i] / (double)o->in_scale - (double)o->in_off);
                if (q < 0) q = 0; if (q > 65535) q = 65535;
                o->iq[s][ss * o->D + i] = (uint16_t)q;
            }
        }
        double b = now_ms();
        pthread_mutex_lock(&o->mu);
        o->prep_ms += b - a;
        o->prep_ready[s] = k + 1;
        pthread_cond_broadcast(&o->cv);
        pthread_mutex_unlock(&o->mu);
    }
    return NULL;
}

static void *ov_acc_main(void *arg) {
    Overlap *o = (Overlap *)arg;
    JobRun *jr = o->jr;
    for (int k = 0; k < o->npass; ++k) {
        int s = k & 1;
        pthread_mutex_lock(&o->mu);
        while (o->acc_ready[s] != k + 1) pthread_cond_wait(&o->cv, &o->mu);
        pthread_mutex_unlock(&o->mu);
        double a = now_ms();
        OPass *p = &o->passes[k];
        for (int ss = 0; ss < p->ntok; ++ss) {
            uint16_t t = p->toks[ss];
            float g = p->wg[ss];
            o->wsum[t] += g;
            float *ot = jr->out + (size_t)t * o->D;
            const uint16_t *yq = o->oq[s] + (size_t)ss * o->D;
            for (size_t i = 0; i < o->D; ++i) {
                float y = ((float)yq[i] + (float)o->out_off) * o->out_scale;
                ot[i] += g * y;
            }
        }
        double b = now_ms();
        pthread_mutex_lock(&o->mu);
        o->acc_ms += b - a;
        o->acc_free[s] = 1;
        o->acc_ready[s] = 0;
        pthread_cond_broadcast(&o->cv);
        pthread_mutex_unlock(&o->mu);
    }
    pthread_mutex_lock(&o->mu);
    o->acc_done = 1;
    pthread_cond_broadcast(&o->cv);
    pthread_mutex_unlock(&o->mu);
    return NULL;
}

static int exec_overlap_block(Job *j, BContext *bc0, BContext *bc1, char *payload, JobRun *jr,
                              size_t Bshape, const QNN_INTERFACE_VER_TYPE *qnn,
                              double *copy_ms, double *prep_ms, double *exec_ms, double *acc_ms,
                              uint64_t *calls_out) {
    const size_t B = jr->B, TOPK = jr->TOPK, D = jr->D;
    Overlap o; memset(&o, 0, sizeof(o));
    o.j = j; o.jr = jr; o.bc[0] = bc0; o.bc[1] = bc1; o.payload = payload; o.qnn = qnn;
    o.Bshape = Bshape; o.D = D; o.nexp = j->nexp;
    o.in_scale = bc0->in_scale; o.in_off = bc0->in_off;
    o.out_scale = bc0->out_scale; o.out_off = bc0->out_off;
    for (int z = 0; z < OV_NIQ; ++z) o.iq[z] = malloc(Bshape * D * 2);
    o.oq[0] = malloc(Bshape * D * 2); o.oq[1] = malloc(Bshape * D * 2);
    double wsum[1024]; memset(wsum, 0, sizeof(wsum)); o.wsum = wsum;
    for (int z = 0; z < OV_NIQ; ++z) if (!o.iq[z]) { printf("[error] alloc overlap buffers\n"); return -1; }
    if (!o.oq[0] || !o.oq[1]) { printf("[error] alloc overlap buffers\n"); return -1; }
    size_t cap = 0;
    for (int idx = 0; idx < j->nexp; ++idx) {
        size_t e = j->order[idx]; uint64_t cnt = jr->eoff[e + 1] - jr->eoff[e];
        if (!cnt) continue;
        cap += (size_t)((cnt + Bshape - 1) / Bshape);
    }
    o.passes = calloc(cap ? cap : 1, sizeof(OPass));
    if (!o.passes) { printf("[error] alloc passes\n"); return -1; }
    for (int idx = 0; idx < j->nexp; ++idx) {
        size_t e = j->order[idx]; uint64_t cnt = jr->eoff[e + 1] - jr->eoff[e];
        if (!cnt) continue;
        uint64_t np = (cnt + Bshape - 1) / Bshape;
        for (uint64_t p = 0; p < np; ++p) {
            OPass *ps = &o.passes[o.npass++];
            ps->eidx = idx; ps->is_first = (p == 0); ps->is_last = (p + 1 == np);
            uint64_t left = cnt - p * Bshape;
            ps->ntok = (int)(left < Bshape ? left : Bshape);
            ps->toks = jr->etok + jr->eoff[e] + p * Bshape;
            ps->wg = jr->ew + jr->eoff[e] + p * Bshape;
        }
    }
    pthread_mutex_init(&o.mu, NULL); pthread_cond_init(&o.cv, NULL);
    o.copy_free[0] = o.copy_free[1] = 1;
    for (int z = 0; z < OV_NIQ; ++z) o.prep_free[z] = 1;
    o.acc_free[0] = o.acc_free[1] = 1;
    pthread_t tc, tp[OV_NPREP], ta;
    pthread_create(&tc, NULL, ov_copy_main, &o);
    for (int z = 0; z < OV_NPREP; ++z) pthread_create(&tp[z], NULL, ov_prep_main, &o);
    pthread_create(&ta, NULL, ov_acc_main, &o);
    double em = 0; uint64_t calls = 0;
    int err = 0;
    for (int k = 0; k < o.npass && !err; ++k) {
        OPass *ps = &o.passes[k];
        int es = ps->eidx & 1, s = k & 1, ks = k % OV_NIQ;
        pthread_mutex_lock(&o.mu);
        if (ps->is_first) { double w0 = now_ms(); while (o.copy_ready[es] != ps->eidx + 1) pthread_cond_wait(&o.cv, &o.mu); o.wait_copy += now_ms() - w0; }
        { double w0 = now_ms(); while (o.prep_ready[ks] != k + 1) pthread_cond_wait(&o.cv, &o.mu); o.wait_prep += now_ms() - w0; }
        { double w0 = now_ms(); while (!o.acc_free[s]) pthread_cond_wait(&o.cv, &o.mu); o.wait_acc += now_ms() - w0; }
        o.acc_free[s] = 0;
        pthread_mutex_unlock(&o.mu);
        BContext *bc = o.bc[es];
        bc->in_t.v2.type = QNN_TENSOR_TYPE_APP_WRITE; bc->in_t.v2.memType = QNN_TENSORMEMTYPE_RAW;
        bc->in_t.v2.clientBuf.data = o.iq[ks]; bc->in_t.v2.clientBuf.dataSize = (uint32_t)(Bshape * D * 2);
        bc->out_t.v2.type = QNN_TENSOR_TYPE_APP_READ; bc->out_t.v2.memType = QNN_TENSORMEMTYPE_RAW;
        bc->out_t.v2.clientBuf.data = o.oq[s]; bc->out_t.v2.clientBuf.dataSize = (uint32_t)(Bshape * D * 2);
        double a = now_ms();
        Qnn_ErrorHandle_t rc = qnn->graphExecute(bc->graph, &bc->in_t, 1, &bc->out_t, 1, NULL, NULL);
        double b = now_ms();
        if (rc != QNN_SUCCESS) { printf("[error] overlap exec rc=0x%lx blk=%d pass=%d\n", (unsigned long)rc, j->blk, k); err = 1; break; }
        em += b - a; calls++;
        pthread_mutex_lock(&o.mu);
        o.acc_ready[s] = k + 1;
        o.prep_free[ks] = 1; o.prep_ready[ks] = 0;
        if (ps->is_last) { o.copy_free[es] = 1; o.copy_ready[es] = 0; }
        pthread_cond_broadcast(&o.cv);
        pthread_mutex_unlock(&o.mu);
    }
    if (err) { printf("[error] overlap block %d aborted\n", j->blk); return -1; }
    pthread_mutex_lock(&o.mu);
    while (!o.acc_done) pthread_cond_wait(&o.cv, &o.mu);
    pthread_mutex_unlock(&o.mu);
    pthread_join(tc, NULL); for (int z = 0; z < OV_NPREP; ++z) pthread_join(tp[z], NULL); pthread_join(ta, NULL);
    pthread_mutex_destroy(&o.mu); pthread_cond_destroy(&o.cv);
    *copy_ms = o.copy_ms; *prep_ms = o.prep_ms; *acc_ms = o.acc_ms; *exec_ms = em; *calls_out = calls;
    for (int z = 0; z < OV_NIQ; ++z) free(o.iq[z]);
    free(o.oq[0]); free(o.oq[1]); free(o.passes);
    if (err) return -1;
    int bad = 0; double worst = 0;
    for (size_t t = 0; t < B; ++t) {
        double want = 0; for (size_t kk = 0; kk < TOPK; ++kk) want += jr->gw[t * TOPK + kk];
        double d = fabs(wsum[t] - want);
        if (d > 1e-6) bad++;
        if (d > worst) worst = d;
    }
    printf("[ovwait] blk=%d wait_copy_ms=%.1f wait_prep_ms=%.1f wait_acc_ms=%.1f\n", j->blk, o.wait_copy, o.wait_prep, o.wait_acc);
    printf("[wsum] blk=%d bad_tokens=%d worst_diff=%.6f\n", j->blk, bad, worst);
    FILE *of = fopen(j->out_path, "wb");
    if (!of || fwrite(jr->out, sizeof(float), B * D, of) != B * D) { perror(j->out_path); return -1; }
    fclose(of);
    return 0;
}

typedef struct {
    Job *jobs; int njobs;
    char *buf[2]; size_t bufsz[2];
    pthread_mutex_t mu; pthread_cond_t cv;
    int ready[2]; int freeb[2]; int stop;
    double rd_ms[64]; uint64_t bytes[64]; double finish_ms[64];
} PipeRd;

static void *pipe_reader_main(void *arg) {
    PipeRd *r = (PipeRd *)arg;
    for (int i = 0; i < r->njobs; ++i) {
        int slot = i & 1;
        pthread_mutex_lock(&r->mu);
        while (!r->freeb[slot] && !r->stop) pthread_cond_wait(&r->cv, &r->mu);
        int stop = r->stop;
        r->freeb[slot] = 0;
        pthread_mutex_unlock(&r->mu);
        if (stop) break;
        Job *j = &r->jobs[i];
        int fd = open(j->dense_path, O_RDONLY);
        if (fd < 0) { perror(j->dense_path); pthread_mutex_lock(&r->mu); r->ready[slot] = -1; pthread_cond_broadcast(&r->cv); pthread_mutex_unlock(&r->mu); continue; }
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        double a = now_ms();
        size_t need = (size_t)j->payload_bytes, done = 0; int err = 0;
        while (done < need) {
            size_t want = need - done;
            if (want > 8u * 1024u * 1024u) want = 8u * 1024u * 1024u;
            ssize_t got = pread(fd, r->buf[slot] + done, want, (off_t)(4096u + done));
            if (got <= 0) { err = 1; break; }
            done += (size_t)got;
        }
        close(fd);
        double b = now_ms();
        pthread_mutex_lock(&r->mu);
        r->rd_ms[i] = b - a; r->bytes[i] = (uint64_t)done; r->finish_ms[i] = b;
        r->ready[slot] = err ? -1 : 1;
        pthread_cond_broadcast(&r->cv);
        pthread_mutex_unlock(&r->mu);
    }
    return NULL;
}

static int runall_main(int argc, char **argv) {
    int pipeline = 0, overlap = 0;
    const char *mpath = NULL; size_t Btokens = 0, Bshape = 0;
    for (int ai = 2; ai < argc; ++ai) {
        if (strcmp(argv[ai], "--pipeline") == 0) pipeline = 1;
        else if (strcmp(argv[ai], "--overlap") == 0) { pipeline = 1; overlap = 1; }
        else if (!mpath) mpath = argv[ai];
        else if (!Btokens) Btokens = (size_t)atoi(argv[ai]);
        else Bshape = (size_t)atoi(argv[ai]);
    }
    if (!mpath || !Btokens || !Bshape) {
        fprintf(stderr, "usage: %s runall [--pipeline] <manifest> <Btok> <Bshape>\nmanifest line: <blk> <ctx> <dense> <x> <ids> <w> <out>\n", argv[0]);
        return 2;
    }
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
    Qnn_BackendHandle_t backend = NULL; Qnn_DeviceHandle_t device = NULL;
    if (qnn.backendCreate(NULL, NULL, &backend) != QNN_SUCCESS || qnn.deviceCreate(NULL, NULL, &device) != QNN_SUCCESS) {
        printf("[error] backend/device create\n"); return 1;
    }
    Job jobs[64]; int njobs = 0;
    FILE *mf = fopen(mpath, "r");
    if (!mf) { perror(mpath); return 1; }
    char line[4096];
    while (fgets(line, sizeof(line), mf)) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        if (njobs >= 64) break;
        Job *j = &jobs[njobs]; memset(j, 0, sizeof(*j));
        if (sscanf(line, "%d %511s %511s %511s %511s %511s %511s", &j->blk, j->ctx_path, j->dense_path,
                   j->x_path, j->ids_path, j->w_path, j->out_path) != 7) {
            printf("[error] bad manifest line: %s", line); return 1;
        }
        if (read_job_header(j) != 0) return 1;
        njobs++;
    }
    fclose(mf);
    if (njobs == 0) { printf("[error] empty manifest\n"); return 1; }
    memline("runall start");
    double process_wall0 = now_ms();
    double sum_wall = 0, sum_read = 0, sum_exec = 0, sum_starved = 0, sum_copy = 0, sum_prep = 0, sum_acc = 0, sum_setup = 0;
    uint64_t sum_bytes = 0, sum_calls = 0;
    if (!pipeline) {
        size_t maxbuf = 0;
        for (int i = 0; i < njobs; ++i) if (jobs[i].payload_bytes > maxbuf) maxbuf = jobs[i].payload_bytes;
        char *buf = malloc(maxbuf);
        if (!buf) { printf("[error] alloc payload buffer\n"); return 1; }
        BContext bc;
        for (int i = 0; i < njobs; ++i) {
            Job *j = &jobs[i];
            double s0 = now_ms();
            if (load_bctx(&bc, &qnn, &qsys, backend, device, ralloc, rtofd, j->ctx_path, Bshape) != 0) return 1;
            JobRun jr;
            if (prepare_jobrun(j, &jr, Btokens, Bshape) != 0) return 1;
            double setup = now_ms() - s0; sum_setup += setup;
            double bs = now_ms();
            int fd = open(j->dense_path, O_RDONLY);
            if (fd < 0) { perror(j->dense_path); return 1; }
            posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            double r0 = now_ms(); size_t done = 0; int err = 0;
            while (done < j->payload_bytes) {
                size_t want = j->payload_bytes - done;
                if (want > 8u * 1024u * 1024u) want = 8u * 1024u * 1024u;
                ssize_t got = pread(fd, buf + done, want, (off_t)(4096u + done));
                if (got <= 0) { err = 1; break; }
                done += (size_t)got;
            }
            double r1 = now_ms(); close(fd);
            if (err) { printf("[error] read blk %d failed\n", j->blk); return 1; }
            double copy_ms = 0, prep_ms = 0, exec_ms = 0, acc_ms = 0; uint64_t calls = 0;
            if (exec_prepared(j, &bc, buf, &jr, Bshape, &qnn, &copy_ms, &prep_ms, &exec_ms, &acc_ms, &calls) != 0) return 1;
            double wall = now_ms() - bs;
            double read_ms = r1 - r0;
            printf("[block] blk=%d mode=serial wall_ms=%.1f read_ms=%.1f exec_ms=%.1f starved_ms=0.0 copy_ms=%.1f prep_ms=%.1f acc_ms=%.1f calls=%llu setup_ms=%.1f bytes=%llu\n",
                   j->blk, wall, read_ms, exec_ms, copy_ms, prep_ms, acc_ms, (unsigned long long)calls, setup, (unsigned long long)done);
            sum_wall += wall; sum_read += read_ms; sum_exec += exec_ms; sum_copy += copy_ms; sum_prep += prep_ms; sum_acc += acc_ms; sum_calls += calls; sum_bytes += done;
            free_jobrun(&jr);
            free_bctx(&bc, &qnn, &qsys, rfree);
        }
        free(buf);
        printf("[total] mode=serial blocks=%d wall_ms=%.1f read_ms=%.1f exec_ms=%.1f starved_ms=0.0 copy_ms=%.1f prep_ms=%.1f acc_ms=%.1f calls=%llu setup_ms=%.1f process_wall_ms=%.1f bytes=%llu\n",
               njobs, sum_wall, sum_read, sum_exec, sum_copy, sum_prep, sum_acc, (unsigned long long)sum_calls, sum_setup, now_ms() - process_wall0, (unsigned long long)sum_bytes);
        memline("end");
        return 0;
    }
    /* pipeline: double-buffered full-block payloads, reader thread uses pread; two contexts live */
    size_t maxbuf[2] = {0, 0};
    for (int i = 0; i < njobs; ++i) {
        int s = i & 1;
        if (jobs[i].payload_bytes > maxbuf[s]) maxbuf[s] = jobs[i].payload_bytes;
    }
    PipeRd rd; memset(&rd, 0, sizeof(rd));
    rd.jobs = jobs; rd.njobs = njobs;
    rd.buf[0] = malloc(maxbuf[0]); rd.buf[1] = malloc(maxbuf[1]);
    rd.bufsz[0] = maxbuf[0]; rd.bufsz[1] = maxbuf[1];
    if (!rd.buf[0] || !rd.buf[1]) { printf("[error] alloc payload buffers\n"); return 1; }
    pthread_mutex_init(&rd.mu, NULL); pthread_cond_init(&rd.cv, NULL);
    rd.freeb[0] = rd.freeb[1] = 1;
    printf("[pipe] blocks=%d payload_buf_bytes=%zu+%zu overlap=%d\n", njobs, maxbuf[0], maxbuf[1], overlap);
    BContext ctx[2][2]; memset(ctx, 0, sizeof(ctx));
    double s0 = now_ms();
    if (load_bctx(&ctx[0][0], &qnn, &qsys, backend, device, ralloc, rtofd, jobs[0].ctx_path, Bshape) != 0) return 1;
    if (overlap && load_bctx(&ctx[0][1], &qnn, &qsys, backend, device, ralloc, rtofd, jobs[0].ctx_path, Bshape) != 0) return 1;
    double init_setup = now_ms() - s0;
    pthread_t thr;
    pthread_create(&thr, NULL, pipe_reader_main, &rd);
    if (njobs > 1) {
        s0 = now_ms();
        if (load_bctx(&ctx[1][0], &qnn, &qsys, backend, device, ralloc, rtofd, jobs[1].ctx_path, Bshape) != 0) return 1;
        if (overlap && load_bctx(&ctx[1][1], &qnn, &qsys, backend, device, ralloc, rtofd, jobs[1].ctx_path, Bshape) != 0) return 1;
        init_setup += now_ms() - s0;
    }
    sum_setup = init_setup;
    for (int i = 0; i < njobs; ++i) {
        int slot = i & 1;
        Job *j = &jobs[i];
        double p0 = now_ms();
        JobRun jr;
        if (prepare_jobrun(j, &jr, Btokens, Bshape) != 0) return 1;
        double prep_setup = now_ms() - p0; sum_setup += prep_setup;
        double bs = now_ms();
        pthread_mutex_lock(&rd.mu);
        while (rd.ready[slot] == 0) pthread_cond_wait(&rd.cv, &rd.mu);
        int ok = rd.ready[slot];
        pthread_mutex_unlock(&rd.mu);
        double wait = now_ms() - bs;
        if (ok != 1) { printf("[error] read blk %d failed\n", j->blk); return 1; }
        double copy_ms = 0, prep_ms = 0, exec_ms = 0, acc_ms = 0; uint64_t calls = 0;
        if (overlap) {
            if (exec_overlap_block(j, &ctx[slot][0], &ctx[slot][1], rd.buf[slot], &jr, Bshape, &qnn, &copy_ms, &prep_ms, &exec_ms, &acc_ms, &calls) != 0) return 1;
        } else {
            if (exec_prepared(j, &ctx[slot][0], rd.buf[slot], &jr, Bshape, &qnn, &copy_ms, &prep_ms, &exec_ms, &acc_ms, &calls) != 0) return 1;
        }
        double wall = now_ms() - bs;
        double read_ms = rd.rd_ms[i]; uint64_t bytes = rd.bytes[i];
        printf("[block] blk=%d mode=pipe wall_ms=%.1f read_ms=%.1f exec_ms=%.1f starved_ms=%.1f copy_ms=%.1f prep_ms=%.1f acc_ms=%.1f calls=%llu setup_ms=%.1f bytes=%llu\n",
               j->blk, wall, read_ms, exec_ms, wait, copy_ms, prep_ms, acc_ms, (unsigned long long)calls, prep_setup, (unsigned long long)bytes);
        sum_wall += wall; sum_read += read_ms; sum_exec += exec_ms; sum_starved += wait; sum_copy += copy_ms; sum_prep += prep_ms; sum_acc += acc_ms; sum_calls += calls; sum_bytes += bytes;
        pthread_mutex_lock(&rd.mu);
        rd.ready[slot] = 0; rd.freeb[slot] = 1;
        pthread_cond_broadcast(&rd.cv);
        pthread_mutex_unlock(&rd.mu);
        free_jobrun(&jr);
        free_bctx(&ctx[slot][0], &qnn, &qsys, rfree);
        if (overlap) free_bctx(&ctx[slot][1], &qnn, &qsys, rfree);
        if (i + 2 < njobs) {
            s0 = now_ms();
            if (load_bctx(&ctx[slot][0], &qnn, &qsys, backend, device, ralloc, rtofd, jobs[i + 2].ctx_path, Bshape) != 0) return 1;
            if (overlap && load_bctx(&ctx[slot][1], &qnn, &qsys, backend, device, ralloc, rtofd, jobs[i + 2].ctx_path, Bshape) != 0) return 1;
            sum_setup += now_ms() - s0;
        }
    }
    pthread_mutex_lock(&rd.mu); rd.stop = 1; rd.freeb[0] = rd.freeb[1] = 1; pthread_cond_broadcast(&rd.cv); pthread_mutex_unlock(&rd.mu);
    pthread_join(thr, NULL);
    pthread_mutex_destroy(&rd.mu); pthread_cond_destroy(&rd.cv);
    free(rd.buf[0]); free(rd.buf[1]);
    printf("[total] mode=pipe blocks=%d wall_ms=%.1f read_ms=%.1f exec_ms=%.1f starved_ms=%.1f copy_ms=%.1f prep_ms=%.1f acc_ms=%.1f calls=%llu setup_ms=%.1f process_wall_ms=%.1f bytes=%llu\n",
           njobs, sum_wall, sum_read, sum_exec, sum_starved, sum_copy, sum_prep, sum_acc, (unsigned long long)sum_calls, sum_setup, now_ms() - process_wall0, (unsigned long long)sum_bytes);
    memline("end");
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s genblob|run|runall ...\n", argv[0]); return 2; }
    if (strcmp(argv[1], "runall") == 0) return runall_main(argc, argv);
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
