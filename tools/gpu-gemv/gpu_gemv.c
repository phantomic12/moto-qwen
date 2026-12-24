/* Adreno GPU dense matvec / batched matmul benchmark for Qwen4 (Blood shapes).
 * Runs on the phone against the real GGUF shard, checks results against the
 * Blood NEON CPU kernel (blood/src/qwen4_simd.c), and times both.
 * Usage: gpu_gemv <shard1.gguf> [max_copy_mb]
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/ioctl.h>
#include "cl_min.h"
#include "kernels_cl.h"

/* Blood CPU kernels (blood/src/qwen4_simd.c, compiled with NEON, Q4_THREADS=4). */
void q4_matvec_q4k_q8(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                      const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                      const int16_t *bs, size_t bslen, float *y, size_t ylen);
void q4_matvec_q5k_q8(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                      const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                      const int16_t *bs, size_t bslen, float *y, size_t ylen);
void q4_matvec_q8_0_q8(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                       const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                       float *y, size_t ylen);
void q4_matvec_bf16(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols,
                    const uint16_t *x, size_t xlen, float *y, size_t ylen);

#define DATA_OFF 11006560ULL
#define T_Q4K 0
#define T_Q5K 1
#define T_Q80 2
#define T_BF16 3

typedef struct {
    const char *label;
    int type;
    uint64_t rel_off;
    int rows, cols;
    int in_batch;
} Case;

static const Case CASES[] = {
    {"Q4_K output_head",             T_Q4K,  9168940544ULL, 248320, 2048, 0},
    {"Q4_K attn_qkv_gate(blk0)",     T_Q4K,  7834112512ULL,  12288, 2048, 1},
    {"Q4_K ssm_out(blk0)",           T_Q4K,  8258785792ULL,   4096, 2048, 1},
    {"Q5_K attn_q(blk11)",           T_Q5K,  8406831616ULL,   8192, 2048, 1},
    {"Q5_K ffn_gate_shexp(blk0)",    T_Q5K,  7748325888ULL,    512, 2048, 1},
    {"Q5_K ffn_down_shexp(blk0)",    T_Q5K,  7747604992ULL,   2048,  512, 1},
    {"Q8_0 hc_attn_down_inject(blk0)", T_Q80, 2105344ULL,      260, 8192, 1},
    {"Q8_0 ssm_beta_alpha(blk0)",    T_Q80,    6697088ULL,     64, 2048, 0},
    {"BF16 indexer.q_proj(blk11)",   T_BF16, 70235392ULL,      512, 2048, 1},
    {"BF16 indexer.k_proj(blk11)",   T_BF16, 69710592ULL,      128, 2048, 0},
};
#define NCASES ((int)(sizeof(CASES)/sizeof(CASES[0])))

static const char *type_name(int t) {
    return t == T_Q4K ? "Q4_K" : t == T_Q5K ? "Q5_K" : t == T_Q80 ? "Q8_0" : "BF16";
}
static int blocks_of(int type, int cols) {
    if (type == T_Q4K || type == T_Q5K) return cols / 256;
    if (type == T_Q80) return cols / 32;
    return cols / 2;
}
static size_t row_bytes_of(int type, int cols) {
    if (type == T_Q4K) return (size_t)(cols / 256) * 144u;
    if (type == T_Q5K) return (size_t)(cols / 256) * 176u;
    if (type == T_Q80) return (size_t)(cols / 32) * 34u;
    return (size_t)cols * 2u;
}
static size_t tensor_bytes(const Case *cs) {
    return row_bytes_of(cs->type, cs->cols) * (size_t)cs->rows;
}

static uint32_t rng_next(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}
static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}
static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median_us(double *v, int n) {
    qsort(v, n, sizeof(double), cmp_double);
    return v[n / 2];
}
static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t r = u + 0x7fffu + lsb;
    return (uint16_t)(r >> 16);
}

/* Blood quant_q8_k_row equivalent (round-to-nearest, signed iscale). */
static void quant_q8_k(const float *x, int cols, int8_t *q8, float *qd, int16_t *bs) {
    int blocks = cols / 256;
    for (int bi = 0; bi < blocks; ++bi) {
        const float *xb = x + bi * 256;
        float amax = 0.0f, maxv = 0.0f;
        for (int j = 0; j < 256; ++j) {
            float a = fabsf(xb[j]);
            if (a > amax) { amax = a; maxv = xb[j]; }
        }
        int8_t *qb = q8 + bi * 256;
        int16_t *bb = bs + bi * 16;
        if (amax == 0.0f) {
            qd[bi] = 0.0f;
            memset(qb, 0, 256);
            memset(bb, 0, 16 * sizeof(int16_t));
            continue;
        }
        float iscale = -127.0f / maxv;
        for (int g = 0; g < 16; ++g) {
            int sum = 0;
            for (int j = 0; j < 16; ++j) {
                long v = lroundf(xb[g * 16 + j] * iscale);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                qb[g * 16 + j] = (int8_t)v;
                sum += (int)v;
            }
            bb[g] = (int16_t)sum;
        }
        qd[bi] = 1.0f / iscale;
    }
}
static void quant_q8_0(const float *x, int cols, int8_t *q8, float *qd) {
    int blocks = cols / 32;
    for (int bi = 0; bi < blocks; ++bi) {
        const float *xb = x + bi * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        /* match Blood's f32_round_f16(d): the CPU kernel takes qd in f32 */
        qd[bi] = d;
        for (int j = 0; j < 32; ++j) {
            long v = lroundf(xb[j] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            q8[bi * 32 + j] = (int8_t)v;
        }
    }
}

typedef struct {
    int type, cols, blocks, B;
    int8_t *aq;
    float *qd;
    int16_t *bs;
    uint16_t *x16;
} Inputs;

static void inputs_alloc(Inputs *in, int type, int cols, int B) {
    memset(in, 0, sizeof *in);
    in->type = type; in->cols = cols; in->B = B;
    in->blocks = blocks_of(type, cols);
    if (type == T_BF16) {
        in->x16 = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)B * (size_t)cols);
    } else {
        in->aq = (int8_t *)malloc((size_t)B * (size_t)cols);
        in->qd = (float *)calloc((size_t)B * (size_t)in->blocks, sizeof(float));
        if (type == T_Q4K || type == T_Q5K)
            in->bs = (int16_t *)calloc((size_t)B * (size_t)in->blocks * 16, sizeof(int16_t));
    }
    float *x = (float *)malloc(sizeof(float) * (size_t)cols);
    for (int t = 0; t < B; ++t) {
        uint32_t s = 0x12345678u + (uint32_t)t * 2654435761u;
        for (int j = 0; j < cols; ++j)
            x[j] = ((float)(rng_next(&s) & 0xffffu) / 32768.0f - 1.0f) * 0.1f;
        if (type == T_BF16) {
            for (int j = 0; j < cols; ++j) in->x16[(size_t)t * cols + j] = f32_to_bf16(x[j]);
        } else if (type == T_Q80) {
            quant_q8_0(x, cols, in->aq + (size_t)t * cols, in->qd + (size_t)t * in->blocks);
        } else {
            quant_q8_k(x, cols, in->aq + (size_t)t * cols, in->qd + (size_t)t * in->blocks,
                       in->bs + (size_t)t * in->blocks * 16);
        }
    }
    free(x);
}
static void inputs_free(Inputs *in) {
    free(in->aq); free(in->qd); free(in->bs); free(in->x16);
    memset(in, 0, sizeof *in);
}

static void cpu_matvec(int type, const uint8_t *base, size_t flen, uint64_t abs_off,
                       int rows, int cols, Inputs *in, int t, float *y) {
    int blks = blocks_of(type, cols);
    if (type == T_Q4K) {
        q4_matvec_q4k_q8(base, flen, abs_off, (uint64_t)rows, (uint64_t)cols,
                         in->aq + (size_t)t * cols, (size_t)cols,
                         in->qd + (size_t)t * blks, (size_t)blks,
                         in->bs + (size_t)t * blks * 16, (size_t)blks * 16,
                         y, (size_t)rows);
    } else if (type == T_Q5K) {
        q4_matvec_q5k_q8(base, flen, abs_off, (uint64_t)rows, (uint64_t)cols,
                         in->aq + (size_t)t * cols, (size_t)cols,
                         in->qd + (size_t)t * blks, (size_t)blks,
                         in->bs + (size_t)t * blks * 16, (size_t)blks * 16,
                         y, (size_t)rows);
    } else if (type == T_Q80) {
        q4_matvec_q8_0_q8(base, flen, abs_off, (uint64_t)rows, (uint64_t)cols,
                          in->aq + (size_t)t * cols, (size_t)cols,
                          in->qd + (size_t)t * blks, (size_t)blks,
                          y, (size_t)rows);
    } else {
        q4_matvec_bf16(base, flen, abs_off, (uint64_t)rows, (uint64_t)cols,
                       in->x16 + (size_t)t * cols, (size_t)cols, y, (size_t)rows);
    }
}

typedef struct {
    const char *name;
    int toks;
    cl_program prog;
    cl_kernel noop, q4k, q5k, q80, bf16;
} Prog;

#define NPROG 1
static Prog g_progs[NPROG] = {
    {"base", 1, NULL, NULL, NULL, NULL, NULL, NULL},
};
static cl_api g_cl;
static cl_context g_ctx;
static cl_command_queue g_q;
static cl_device_id g_dev;

static int build_prog(Prog *p, const char *base_src) {
    const char *header = "/* one token per work-item */\n";
    size_t slen = strlen(header) + strlen(base_src);
    char *src = (char *)malloc(slen + 1);
    strcpy(src, header);
    strcat(src, base_src);
    const char *parts = src;
    size_t plen = slen;
    cl_int err = 0;
    p->prog = g_cl.CreateProgramWithSource(g_ctx, 1, &parts, &plen, &err);
    if (err != CL_SUCCESS) { printf("[error] CreateProgram %s err=%d\n", p->name, (int)err); free(src); return -1; }
    double t0 = now_us();
    err = g_cl.BuildProgram(p->prog, 1, &g_dev, "", NULL, NULL);
    double t1 = now_us();
    free(src);
    if (err != CL_SUCCESS) {
        char log[16384]; size_t lsz = 0;
        g_cl.GetProgramBuildInfo(p->prog, g_dev, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, &lsz);
        log[sizeof(log) - 1] = 0;
        printf("[error] BuildProgram %s err=%d\n[builder log]\n%s\n", p->name, (int)err, log);
        return -1;
    }
    p->noop = g_cl.CreateKernel(p->prog, "noop", &err);
    p->q4k = g_cl.CreateKernel(p->prog, "gemm_q4k", &err);
    p->q5k = g_cl.CreateKernel(p->prog, "gemm_q5k", &err);
    p->q80 = g_cl.CreateKernel(p->prog, "gemm_q80", &err);
    p->bf16 = g_cl.CreateKernel(p->prog, "gemm_bf16", &err);
    if (err != CL_SUCCESS) { printf("[error] CreateKernel %s err=%d\n", p->name, (int)err); return -1; }
    printf("[build] cfg=%s toks=%d build_ms=%.1f\n", p->name, p->toks, (t1 - t0) / 1e3);
    return 0;
}
static cl_kernel kernel_for(Prog *p, int type) {
    return type == T_Q4K ? p->q4k : type == T_Q5K ? p->q5k : type == T_Q80 ? p->q80 : p->bf16;
}

/* GPU handles for one input set. */
typedef struct { cl_mem aq, qd, bs, x16; } GpuInputs;

static int gpu_inputs_create(Inputs *in, GpuInputs *g) {
    cl_int err = 0;
    memset(g, 0, sizeof *g);
    if (in->type == T_BF16) {
        g->x16 = g_cl.CreateBuffer(g_ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                   sizeof(uint16_t) * (size_t)in->B * (size_t)in->cols, in->x16, &err);
        if (err) { printf("[error] CreateBuffer x16 err=%d\n", (int)err); return -1; }
    } else {
        g->aq = g_cl.CreateBuffer(g_ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                  (size_t)in->B * (size_t)in->cols, in->aq, &err);
        if (err) { printf("[error] CreateBuffer aq err=%d\n", (int)err); return -1; }
        g->qd = g_cl.CreateBuffer(g_ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                  sizeof(float) * (size_t)in->B * (size_t)in->blocks, in->qd, &err);
        if (err) { printf("[error] CreateBuffer qd err=%d\n", (int)err); return -1; }
        if (in->type == T_Q4K || in->type == T_Q5K) {
            g->bs = g_cl.CreateBuffer(g_ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                      sizeof(int16_t) * (size_t)in->B * (size_t)in->blocks * 16, in->bs, &err);
            if (err) { printf("[error] CreateBuffer bs err=%d\n", (int)err); return -1; }
        }
    }
    return 0;
}
static void gpu_inputs_free(GpuInputs *g) {
    if (g->aq) g_cl.ReleaseMemObject(g->aq);
    if (g->qd) g_cl.ReleaseMemObject(g->qd);
    if (g->bs) g_cl.ReleaseMemObject(g->bs);
    if (g->x16) g_cl.ReleaseMemObject(g->x16);
    memset(g, 0, sizeof *g);
}

/* Enqueue one kernel launch. Returns CL error code. */
static cl_int gpu_enqueue(Prog *p, int type, cl_mem wb, GpuInputs *gin, Inputs *in,
                          cl_mem yb, int rows, int cols, int B, int lws)
{
    cl_kernel k = kernel_for(p, type);
    cl_int err = CL_SUCCESS;
    int rows_i = rows, cols_i = cols, B_i = B;
    if ((err = g_cl.SetKernelArg(k, 0, sizeof(cl_mem), &wb)) != CL_SUCCESS) return err;
    if (type == T_BF16) {
        if ((err = g_cl.SetKernelArg(k, 1, sizeof(cl_mem), &gin->x16)) != CL_SUCCESS) return err;
        if ((err = g_cl.SetKernelArg(k, 2, sizeof(cl_mem), &yb)) != CL_SUCCESS) return err;
        if ((err = g_cl.SetKernelArg(k, 3, sizeof(int), &rows_i)) != CL_SUCCESS) return err;
        if ((err = g_cl.SetKernelArg(k, 4, sizeof(int), &cols_i)) != CL_SUCCESS) return err;
        if ((err = g_cl.SetKernelArg(k, 5, sizeof(int), &B_i)) != CL_SUCCESS) return err;
    } else if (type == T_Q80) {
        if ((err = g_cl.SetKernelArg(k, 1, sizeof(cl_mem), &gin->aq)) != CL_SUCCESS) return err;
        if ((err = g_cl.SetKernelArg(k, 2, sizeof(cl_mem), &gin->qd)) != CL_SUCCESS) return err;
        if ((err = g_cl.SetKernelArg(k, 3, sizeof(cl_mem), &yb)) != CL_SUCCESS) return err;
        if ((err = g_cl.SetKernelArg(k, 4, sizeof(int), &rows_i)) != CL_SUCCESS) return err;
        if ((err = g_cl.SetKernelArg(k, 5, sizeof(int), &cols_i)) != CL_SUCCESS) return err;
        if ((err = g_cl.SetKernelArg(k, 6, sizeof(int), &B_i)) != CL_SUCCESS) return err;
    } else {
        if ((err = g_cl.SetKernelArg(k, 1, sizeof(cl_mem), &gin->aq)) != CL_SUCCESS) return err;
        if ((err = g_cl.SetKernelArg(k, 2, sizeof(cl_mem), &gin->qd)) != CL_SUCCESS) return err;
        if ((err = g_cl.SetKernelArg(k, 3, sizeof(cl_mem), &gin->bs)) != CL_SUCCESS) return err;
        if ((err = g_cl.SetKernelArg(k, 4, sizeof(cl_mem), &yb)) != CL_SUCCESS) return err;
        if ((err = g_cl.SetKernelArg(k, 5, sizeof(int), &rows_i)) != CL_SUCCESS) return err;
        if ((err = g_cl.SetKernelArg(k, 6, sizeof(int), &cols_i)) != CL_SUCCESS) return err;
        if ((err = g_cl.SetKernelArg(k, 7, sizeof(int), &B_i)) != CL_SUCCESS) return err;
    }
    size_t gx = (size_t)((B + p->toks - 1) / p->toks);
    size_t gy = (size_t)rows;
    size_t g[2] = {gx, gy};
    size_t l[2];
    size_t *lp = NULL;
    if (lws > 0 && gx % (size_t)lws == 0) { l[0] = (size_t)lws; l[1] = 1; lp = l; }
    else if (lws > 0 && gy % (size_t)lws == 0) { l[0] = 1; l[1] = (size_t)lws; lp = l; }
    return g_cl.EnqueueNDRangeKernel(g_q, k, 2, NULL, g, lp, 0, NULL, NULL);
}

/* Median of `reps` synchronous launches (enqueue + finish each). */
static double time_sync(Prog *p, int type, cl_mem wb, GpuInputs *gin, Inputs *in,
                        cl_mem yb, int rows, int cols, int B, int lws, int reps, cl_int *last_err)
{
    double ts[32];
    if (reps > 32) reps = 32;
    /* warmup */
    cl_int e = gpu_enqueue(p, type, wb, gin, in, yb, rows, cols, B, lws);
    if (e == CL_SUCCESS) e = g_cl.Finish(g_q);
    if (last_err) *last_err = e;
    if (e != CL_SUCCESS) return -1.0;
    for (int i = 0; i < reps; ++i) {
        double t0 = now_us();
        e = gpu_enqueue(p, type, wb, gin, in, yb, rows, cols, B, lws);
        if (e == CL_SUCCESS) e = g_cl.Finish(g_q);
        ts[i] = now_us() - t0;
        if (e != CL_SUCCESS) { if (last_err) *last_err = e; return -1.0; }
    }
    return median_us(ts, reps);
}
/* Enqueue `count` launches back to back, then one finish; returns us per launch. */
static double time_pipe(Prog *p, int type, cl_mem wb, GpuInputs *gin, Inputs *in,
                        cl_mem yb, int rows, int cols, int B, int lws, int count)
{
    double t0 = now_us();
    for (int i = 0; i < count; ++i) {
        cl_int e = gpu_enqueue(p, type, wb, gin, in, yb, rows, cols, B, lws);
        if (e != CL_SUCCESS) { printf("[error] pipe enqueue err=%d\n", (int)e); return -1.0; }
    }
    cl_int e = g_cl.Finish(g_q);
    double t1 = now_us();
    if (e != CL_SUCCESS) { printf("[error] pipe finish err=%d\n", (int)e); return -1.0; }
    return (t1 - t0) / (double)count;
}

static int verify_y(const char *tag, const float *yg, const float *yc, int rows, double tol) {
    double maxabs = 0.0, sqe = 0.0, sqr = 0.0;
    for (int r = 0; r < rows; ++r) {
        double e = fabs((double)yg[r] - (double)yc[r]);
        if (e > maxabs) maxabs = e;
        sqe += e * e;
        sqr += (double)yc[r] * (double)yc[r];
    }
    double rms = sqrt(sqe / (sqr + 1e-30));
    int ok = rms < tol;
    printf("[check %s] maxabs=%.9g rms_rel=%.9g %s\n", tag, maxabs, rms, ok ? "PASS" : "FAIL");
    return ok ? 0 : -1;
}

static int choose_best_prog(int type, int rows, int cols, const uint8_t *w, size_t wbytes,
                            int B, int lws, const char *tag)
{
    Inputs in; inputs_alloc(&in, type, cols, B);
    GpuInputs gin; gpu_inputs_create(&in, &gin);
    cl_int err = 0;
    cl_mem wb = g_cl.CreateBuffer(g_ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, wbytes, (void *)w, &err);
    float *yhost = (float *)malloc(sizeof(float) * (size_t)rows * (size_t)B);
    cl_mem yb = g_cl.CreateBuffer(g_ctx, CL_MEM_READ_WRITE, sizeof(float) * (size_t)rows * (size_t)B, NULL, &err);
    double best_ms = 1e30; int best = -1, best_lws = 0;
    for (int pi = 0; pi < NPROG; ++pi) {
        if (B == 1 && g_progs[pi].toks != 1) continue;
        double us = time_sync(&g_progs[pi], type, wb, &gin, &in, yb, rows, cols, B, lws, 2, &err);
        if (us < 0) { printf("[tune] %s cfg=%s err=%d\n", tag, g_progs[pi].name, (int)err); continue; }
        printf("[tune] %s cfg=%s lws=%d ms=%.4f GMAC/s=%.2f\n", tag, g_progs[pi].name, lws,
               us / 1e3, (double)rows * (double)cols * (double)B / (us * 1e3));
        if (us < best_ms * 1e3) { best_ms = us / 1e3; best = pi; best_lws = lws; }
    }
    (void)yhost;
    int lwss[3] = {0, 64, 128};
    for (int li = 0; li < 3; ++li) {
        if (lwss[li] == lws || best < 0) continue;
        double us = time_sync(&g_progs[best], type, wb, &gin, &in, yb, rows, cols, B, lwss[li], 2, &err);
        if (us < 0) continue;
        printf("[tune] %s cfg=%s lws=%d ms=%.4f GMAC/s=%.2f\n", tag, g_progs[best].name, lwss[li],
               us / 1e3, (double)rows * (double)cols * (double)B / (us * 1e3));
        if (us / 1e3 < best_ms) { best_ms = us / 1e3; best_lws = lwss[li]; }
    }
    printf("[tune-pick] %s cfg=%s lws=%d ms=%.4f\n", tag, best >= 0 ? g_progs[best].name : "none",
           best_lws, best_ms);
    free(yhost);
    if (yb) g_cl.ReleaseMemObject(yb);
    if (wb) g_cl.ReleaseMemObject(wb);
    gpu_inputs_free(&gin);
    inputs_free(&in);
    return best < 0 ? 0 : (best * 1000 + best_lws); /* encode prog and lws */
}

static void test_copy(cl_api *c, const uint8_t *ptr, size_t max_bytes, const char *tag) {
    size_t sz = max_bytes;
    cl_int err = 0;
    cl_mem b = c->CreateBuffer(g_ctx, CL_MEM_READ_ONLY, sz, NULL, &err);
    if (err != CL_SUCCESS) { printf("[copy %s] CreateBuffer err=%d\n", tag, (int)err); return; }
    err = c->EnqueueWriteBuffer(g_q, b, CL_TRUE, 0, sz, ptr, 0, NULL, NULL);
    if (err != CL_SUCCESS) { printf("[copy %s] write err=%d\n", tag, (int)err); c->ReleaseMemObject(b); return; }
    double ts[9];
    for (int i = 0; i < 5; ++i) {
        double t0 = now_us();
        c->EnqueueWriteBuffer(g_q, b, CL_TRUE, 0, sz, ptr, 0, NULL, NULL);
        ts[i] = now_us() - t0;
    }
    double us = median_us(ts, 5);
    printf("[copy %s] bytes=%zu write_ms=%.3f GB/s=%.2f\n", tag, sz, us / 1e3,
           (double)sz / (us * 1e3));
    c->ReleaseMemObject(b);
}

/* Try a dmabuf heap allocation and importing it as a CL buffer (zero-copy). */
struct dma_heap_allocation_data { uint64_t len; uint32_t fd; uint32_t fd_flags; uint64_t heap_flags; };
#define DMA_HEAP_IOCTL_ALLOC 0xC0004800ULL
typedef struct { cl_uint allocation_type; cl_uint host_cache_policy; } ext_host_ptr_t;
typedef struct { ext_host_ptr_t ext_host_ptr; int dmabuf_filedesc; void *dmabuf_hostptr; } dmabuf_host_ptr_t;
#define CL_MEM_EXT_HOST_PTR_QCOM (1u << 29)
#define CL_MEM_DMABUF_HOST_PTR_QCOM 0x411Du
#define CL_MEM_HOST_IOCOHERENT_QCOM 0x40A9u

static void test_dmabuf(const uint8_t *w, size_t size, const float *y_cpu, int rows, int cols,
                        Inputs *in, Prog *p, int lws) {
    const char *paths[2] = {"/dev/dma_heap/system", "/dev/dma_heap/qcom,system"};
    int heap = -1;
    for (int i = 0; i < 2; ++i) {
        heap = open(paths[i], O_RDWR | O_CLOEXEC);
        if (heap >= 0) { printf("[dmabuf] opened %s\n", paths[i]); break; }
        printf("[dmabuf] open %s failed errno=%d (%s)\n", paths[i], errno, strerror(errno));
    }
    if (heap < 0) { printf("[dmabuf] result: unavailable from adb shell\n"); return; }
    struct dma_heap_allocation_data d;
    memset(&d, 0, sizeof d);
    d.len = (size + 4095u) & ~4095u;
    d.fd_flags = O_RDWR | O_CLOEXEC;
    if (ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &d) != 0) {
        printf("[dmabuf] DMA_HEAP_IOCTL_ALLOC failed errno=%d (%s)\n", errno, strerror(errno));
        close(heap);
        return;
    }
    printf("[dmabuf] alloc ok fd=%u len=%llu\n", d.fd, (unsigned long long)d.len);
    void *ptr = mmap(NULL, d.len, PROT_READ | PROT_WRITE, MAP_SHARED, (int)d.fd, 0);
    if (ptr == MAP_FAILED) {
        printf("[dmabuf] mmap failed errno=%d (%s)\n", errno, strerror(errno));
        close((int)d.fd); close(heap);
        return;
    }
    double t0 = now_us();
    memcpy(ptr, w, size);
    double t1 = now_us();
    printf("[dmabuf] host copy into dmabuf: %.3f ms %.2f GB/s\n", (t1 - t0) / 1e3,
           (double)size / ((t1 - t0) * 1e3));

    GpuInputs gin; gpu_inputs_create(in, &gin);
    cl_mem yb = g_cl.CreateBuffer(g_ctx, CL_MEM_READ_WRITE, sizeof(float) * (size_t)rows, NULL, NULL);
    float *yhost = (float *)malloc(sizeof(float) * (size_t)rows);
    cl_int err = 0;

    /* Path A: Qualcomm extension struct with CL_MEM_EXT_HOST_PTR_QCOM */
    dmabuf_host_ptr_t dp;
    memset(&dp, 0, sizeof dp);
    dp.ext_host_ptr.allocation_type = CL_MEM_DMABUF_HOST_PTR_QCOM;
    dp.ext_host_ptr.host_cache_policy = CL_MEM_HOST_IOCOHERENT_QCOM;
    dp.dmabuf_filedesc = (int)d.fd;
    dp.dmabuf_hostptr = ptr;
    cl_mem wb = g_cl.CreateBuffer(g_ctx, CL_MEM_READ_ONLY | CL_MEM_EXT_HOST_PTR_QCOM, size, &dp, &err);
    printf("[dmabuf] ext_host_ptr CreateBuffer err=%d\n", (int)err);
    if (err == CL_SUCCESS) {
        cl_int e = gpu_enqueue(p, T_Q4K, wb, &gin, in, yb, rows, cols, 1, lws);
        if (e == CL_SUCCESS) e = g_cl.Finish(g_q);
        if (e == CL_SUCCESS) {
            g_cl.EnqueueReadBuffer(g_q, yb, CL_TRUE, 0, sizeof(float) * (size_t)rows, yhost, 0, NULL, NULL);
            int ok = verify_y("dmabuf ext_host_ptr", yhost, y_cpu, rows, 1e-4) == 0;
            double us = time_sync(p, T_Q4K, wb, &gin, in, yb, rows, cols, 1, lws, 3, &e);
            printf("[dmabuf] ext_host_ptr kernel_ms=%.4f GB/s=%.2f %s\n", us / 1e3,
                   (double)size / (us * 1e3), ok ? "PASS" : "FAIL");
        } else {
            printf("[dmabuf] ext_host_ptr kernel err=%d\n", (int)e);
        }
        g_cl.ReleaseMemObject(wb);
    }
    /* Path B: plain CL_MEM_USE_HOST_PTR over the dmabuf mapping */
    err = 0;
    wb = g_cl.CreateBuffer(g_ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, size, ptr, &err);
    printf("[dmabuf] use_host_ptr CreateBuffer err=%d\n", (int)err);
    if (err == CL_SUCCESS) {
        cl_int e = gpu_enqueue(p, T_Q4K, wb, &gin, in, yb, rows, cols, 1, lws);
        if (e == CL_SUCCESS) e = g_cl.Finish(g_q);
        if (e == CL_SUCCESS) {
            g_cl.EnqueueReadBuffer(g_q, yb, CL_TRUE, 0, sizeof(float) * (size_t)rows, yhost, 0, NULL, NULL);
            int ok = verify_y("dmabuf use_host_ptr", yhost, y_cpu, rows, 1e-4) == 0;
            double us = time_sync(p, T_Q4K, wb, &gin, in, yb, rows, cols, 1, lws, 3, &e);
            printf("[dmabuf] use_host_ptr kernel_ms=%.4f GB/s=%.2f %s\n", us / 1e3,
                   (double)size / (us * 1e3), ok ? "PASS" : "FAIL");
        } else {
            printf("[dmabuf] use_host_ptr kernel err=%d\n", (int)e);
        }
        g_cl.ReleaseMemObject(wb);
    }
    free(yhost);
    g_cl.ReleaseMemObject(yb);
    gpu_inputs_free(&gin);
    munmap(ptr, d.len);
    close((int)d.fd);
    close(heap);
}

static double g_cpu1_us[NCASES];

static void bench_one(const uint8_t *base, size_t flen, const Case *cs, int idx,
                      Prog *pmat, int lws_mat, Prog *pbatch, int lws_batch, int B)
{
    Inputs in; inputs_alloc(&in, cs->type, cs->cols, B);
    size_t wbytes = tensor_bytes(cs);
    uint64_t abs_off = DATA_OFF + cs->rel_off;
    const uint8_t *wptr = base + abs_off;
    printf("\n[case] %s type=%s rows=%d cols=%d B=%d weight_bytes=%zu\n",
           cs->label, type_name(cs->type), cs->rows, cs->cols, B, wbytes);

    /* CPU 4-thread single-token timing (Blood kernel); reuse the B=1 value
     * for batch rows so GPU and CPU are compared on the same measured number. */
    float *y_cpu = (float *)malloc(sizeof(float) * (size_t)cs->rows);
    double cpu1_us;
    if (B > 1 && g_cpu1_us[idx] > 0.0) {
        cpu1_us = g_cpu1_us[idx];
        cpu_matvec(cs->type, base, flen, abs_off, cs->rows, cs->cols, &in, 0, y_cpu);
    } else {
        double ts[15];
        cpu_matvec(cs->type, base, flen, abs_off, cs->rows, cs->cols, &in, 0, y_cpu);
        for (int i = 0; i < 11; ++i) {
            double t0 = now_us();
            cpu_matvec(cs->type, base, flen, abs_off, cs->rows, cs->cols, &in, 0, y_cpu);
            ts[i] = now_us() - t0;
        }
        cpu1_us = median_us(ts, 11);
        if (B == 1) g_cpu1_us[idx] = cpu1_us;
    }
    double macs = (double)cs->rows * (double)cs->cols * (double)B;
    printf("[cpu] threads=4 B=1 ms=%.4f GB/s=%.2f GMAC/s=%.2f", cpu1_us / 1e3,
           (double)wbytes / (cpu1_us * 1e3),
           (double)cs->rows * (double)cs->cols / (cpu1_us * 1e3));
    if (B > 1) printf("  (B=%d loop ms=%.2f GMAC/s=%.2f)", B, cpu1_us / 1e3 * B,
                      macs / (cpu1_us * B * 1e3));
    printf("\n");

    Prog *p = B == 1 ? pmat : pbatch;
    int lws = B == 1 ? lws_mat : lws_batch;

    /* GPU weight buffer: USE_HOST_PTR over the mmap slice (no explicit copy). */
    cl_int err = 0;
    cl_mem wb = g_cl.CreateBuffer(g_ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, wbytes, (void *)wptr, &err);
    const char *path = "use_host_ptr";
    if (err != CL_SUCCESS) {
        printf("[gpu] use_host_ptr CreateBuffer err=%d, falling back to copy\n", (int)err);
        wb = g_cl.CreateBuffer(g_ctx, CL_MEM_READ_ONLY, wbytes, NULL, &err);
        if (err != CL_SUCCESS) { printf("[gpu] CreateBuffer err=%d\n", (int)err); free(y_cpu); inputs_free(&in); return; }
        g_cl.EnqueueWriteBuffer(g_q, wb, CL_TRUE, 0, wbytes, wptr, 0, NULL, NULL);
        path = "copy";
    }
    GpuInputs gin; gpu_inputs_create(&in, &gin);
    size_t ycount = (size_t)cs->rows * (size_t)B;
    cl_mem yb = g_cl.CreateBuffer(g_ctx, CL_MEM_READ_WRITE, sizeof(float) * ycount, NULL, &err);
    if (err != CL_SUCCESS) { printf("[gpu] CreateBuffer y err=%d\n", (int)err); }
    float *yhost = (float *)malloc(sizeof(float) * ycount);

    int reps = B == 1 ? 5 : (B <= 128 ? 3 : 2);
    cl_int lerr = 0;
    double us = time_sync(p, cs->type, wb, &gin, &in, yb, cs->rows, cs->cols, B, lws, reps, &lerr);
    if (us < 0) {
        printf("[gpu] run failed err=%d path=%s\n", (int)lerr, path);
    } else {
        err = g_cl.EnqueueReadBuffer(g_q, yb, CL_TRUE, 0, sizeof(float) * ycount, yhost, 0, NULL, NULL);
        int ok0 = verify_y("token0", yhost, y_cpu, cs->rows, cs->type == T_BF16 ? 1e-3 : 1e-4);
        int okN = 0;
        if (B > 1) {
            float *y_cpuN = (float *)malloc(sizeof(float) * (size_t)cs->rows);
            cpu_matvec(cs->type, base, flen, abs_off, cs->rows, cs->cols, &in, B - 1, y_cpuN);
            okN = verify_y("tokenN", yhost + (size_t)(B - 1) * cs->rows, y_cpuN, cs->rows,
                           cs->type == T_BF16 ? 1e-3 : 1e-4);
            free(y_cpuN);
        }
        int ok = (ok0 == 0 && (B == 1 || okN == 0));
        int np = (wbytes > 50u * 1024u * 1024u) ? 3 : 10;
        double pipe_us = time_pipe(p, cs->type, wb, &gin, &in, yb, cs->rows, cs->cols, B, lws, np);
        double gbs = (double)wbytes / (us * 1e3);
        printf("[gpu] cfg=%s lws=%d path=%s ms=%.4f eff_weight_GB/s=%.2f GMAC/s=%.2f pipe_ms=%.4f pipe_GMAC/s=%.2f verify=%s\n",
               p->name, lws, path, us / 1e3, gbs, macs / (us * 1e3), pipe_us / 1e3,
               macs / (pipe_us * 1e3), ok ? "PASS" : "FAIL");
        double cpu_total_us = cpu1_us * (double)B;
        printf("[cmp] cpu_ms=%.4f gpu_ms=%.4f speedup=%.2fx %s\n", cpu_total_us / 1e3, us / 1e3,
               cpu_total_us / us, (us < cpu_total_us) ? "GPU_FASTER" : "CPU_FASTER");
    }
    free(yhost);
    free(y_cpu);
    if (yb) g_cl.ReleaseMemObject(yb);
    g_cl.ReleaseMemObject(wb);
    gpu_inputs_free(&gin);
    inputs_free(&in);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <shard1.gguf> [max_copy_mb]\n", argv[0]);
        return 2;
    }
    const char *path = argv[1];
    long max_copy_mb = argc > 2 ? atol(argv[2]) : 32;
    if (max_copy_mb < 1) max_copy_mb = 1;

    setenv("Q4_THREADS", "4", 0);
    setenv("Q4_EXPERT_CACHE", "0", 1);

    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open"); return 2; }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat"); return 2; }
    size_t flen = (size_t)st.st_size;
    const uint8_t *base = (const uint8_t *)mmap(NULL, flen, PROT_READ, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) { perror("mmap"); return 2; }
    printf("[info] gguf=%s size=%zu threads=%s cache=%s\n", path, flen,
           getenv("Q4_THREADS"), getenv("Q4_EXPERT_CACHE"));
    {
        FILE *lf = fopen("/proc/loadavg", "r");
        if (lf) { char b[128] = {0}; if (fgets(b, sizeof b, lf)) printf("[info] loadavg=%s", b); fclose(lf); }
    }
    for (int i = 0; i < NCASES; ++i) {
        uint64_t end = DATA_OFF + CASES[i].rel_off + (uint64_t)tensor_bytes(&CASES[i]);
        if (end > (uint64_t)flen) {
            printf("[error] case %s ends at %llu beyond file %zu\n", CASES[i].label,
                   (unsigned long long)end, flen);
            return 2;
        }
    }

    if (cl_load(&g_cl) != 0) return 1;
    cl_platform_id plat = NULL;
    cl_int err = g_cl.GetPlatformIDs(1, &plat, NULL);
    if (err != CL_SUCCESS) { printf("[error] clGetPlatformIDs err=%d\n", (int)err); return 1; }
    err = g_cl.GetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &g_dev, NULL);
    if (err != CL_SUCCESS) err = g_cl.GetDeviceIDs(plat, CL_DEVICE_TYPE_ALL, 1, &g_dev, NULL);
    if (err != CL_SUCCESS) { printf("[error] clGetDeviceIDs err=%d\n", (int)err); return 1; }
    char name[256] = {0}; size_t sz = 0;
    if (g_cl.GetDeviceInfo(g_dev, CL_DEVICE_NAME, sizeof(name) - 1, name, &sz) == CL_SUCCESS)
        printf("[device] name=%s\n", name);
    char ver[256] = {0};
    if (g_cl.GetDeviceInfo(g_dev, CL_DEVICE_VERSION, sizeof(ver) - 1, ver, &sz) == CL_SUCCESS)
        printf("[device] version=%s\n", ver);
    cl_ulong gmem = 0, max_alloc = 0;
    if (g_cl.GetDeviceInfo(g_dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem), &gmem, &sz) == CL_SUCCESS)
        g_cl.GetDeviceInfo(g_dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(max_alloc), &max_alloc, &sz);
    printf("[device] global_mem=%llu max_alloc=%llu\n", (unsigned long long)gmem,
           (unsigned long long)max_alloc);
    cl_uint unified = 0;
    if (g_cl.GetDeviceInfo(g_dev, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified), &unified, &sz) == CL_SUCCESS)
        printf("[device] unified=%u\n", unified);

    g_ctx = g_cl.CreateContext(NULL, 1, &g_dev, NULL, NULL, &err);
    if (err != CL_SUCCESS) { printf("[error] CreateContext err=%d\n", (int)err); return 1; }
    g_q = g_cl.CreateCommandQueue(g_ctx, g_dev, 0, &err);
    if (err != CL_SUCCESS) { printf("[error] CreateCommandQueue err=%d\n", (int)err); return 1; }

    for (int pi = 0; pi < NPROG; ++pi)
        if (build_prog(&g_progs[pi], KERNEL_SRC) != 0) return 1;

    /* Tune matvec config/lws on Q4_K ssm_out and batch config/lws on Q4_K attn_qkv_gate. */
    const Case *tune_m = &CASES[2]; /* Q4_K ssm_out */
    const Case *tune_b = &CASES[1]; /* Q4_K attn_qkv_gate */
    int enc_m = choose_best_prog(T_Q4K, tune_m->rows, tune_m->cols,
                                 base + DATA_OFF + tune_m->rel_off, tensor_bytes(tune_m), 1, 0, "matvec_q4k_ssm_out");
    int enc_b128 = choose_best_prog(T_Q4K, tune_b->rows, tune_b->cols,
                                    base + DATA_OFF + tune_b->rel_off, tensor_bytes(tune_b), 128, 0, "batch_q4k_128");
    int enc_b512 = choose_best_prog(T_Q4K, tune_b->rows, tune_b->cols,
                                    base + DATA_OFF + tune_b->rel_off, tensor_bytes(tune_b), 512, 0, "batch_q4k_512");
    int pmat_i = enc_m / 1000, lws_mat = enc_m % 1000;
    int pb128_i = enc_b128 / 1000, lws_b128 = enc_b128 % 1000;
    int pb512_i = enc_b512 / 1000, lws_b512 = enc_b512 % 1000;
    printf("[tune-final] matvec: %s lws=%d | batch128: %s lws=%d | batch512: %s lws=%d\n",
           g_progs[pmat_i].name, lws_mat, g_progs[pb128_i].name, lws_b128,
           g_progs[pb512_i].name, lws_b512);
    Prog *pmat = &g_progs[pmat_i];
    Prog *pbatch128 = &g_progs[pb128_i];
    Prog *pbatch512 = &g_progs[pb512_i];

    /* Dispatch overhead: noop kernel sync vs pipelined. */
    {
        cl_mem yb = g_cl.CreateBuffer(g_ctx, CL_MEM_READ_WRITE, sizeof(float), NULL, &err);
        size_t g1[1] = {1};
        g_cl.SetKernelArg(pmat->noop, 0, sizeof(cl_mem), &yb);
        double ts[16];
        for (int i = 0; i < 3; ++i) {
            g_cl.EnqueueNDRangeKernel(g_q, pmat->noop, 1, NULL, g1, NULL, 0, NULL, NULL);
            g_cl.Finish(g_q);
        }
        for (int i = 0; i < 10; ++i) {
            double t0 = now_us();
            g_cl.EnqueueNDRangeKernel(g_q, pmat->noop, 1, NULL, g1, NULL, 0, NULL, NULL);
            g_cl.Finish(g_q);
            ts[i] = now_us() - t0;
        }
        double sync_us = median_us(ts, 10);
        double t0 = now_us();
        for (int i = 0; i < 100; ++i)
            g_cl.EnqueueNDRangeKernel(g_q, pmat->noop, 1, NULL, g1, NULL, 0, NULL, NULL);
        g_cl.Finish(g_q);
        double pipe_us = (now_us() - t0) / 100.0;
        printf("[dispatch] noop sync_us=%.2f pipe_us=%.2f (100 launches, one finish)\n", sync_us, pipe_us);
        float probe = -1.0f;
        g_cl.EnqueueNDRangeKernel(g_q, pmat->noop, 1, NULL, g1, NULL, 0, NULL, NULL);
        g_cl.Finish(g_q);
        g_cl.EnqueueReadBuffer(g_q, yb, CL_TRUE, 0, sizeof(float), &probe, 0, NULL, NULL);
        printf("[device] kernel HAVE_DOT4=%d\n", (int)probe);
        g_cl.ReleaseMemObject(yb);
    }

    /* Copy (upload) cost for real slices, plus USE_HOST_PTR note. */
    printf("\n[section] copy cost (clEnqueueWriteBuffer to a CL buffer)\n");
    for (int i = 0; i < NCASES; ++i) {
        size_t bytes = tensor_bytes(&CASES[i]);
        size_t cap = (size_t)max_copy_mb * 1024u * 1024u;
        if (bytes > cap) {
            char tag[96];
            snprintf(tag, sizeof tag, "%s first_%ldMB", CASES[i].label, max_copy_mb);
            test_copy(&g_cl, base + DATA_OFF + CASES[i].rel_off, cap, tag);
        } else {
            char tag[96];
            snprintf(tag, sizeof tag, "%s", CASES[i].label);
            test_copy(&g_cl, base + DATA_OFF + CASES[i].rel_off, bytes, tag);
        }
    }

    /* dmabuf zero-copy attempt on Q4_K ssm_out (4.7 MB). */
    printf("\n[section] dmabuf / ION zero-copy attempt\n");
    {
        const Case *dc = &CASES[2];
        Inputs din; inputs_alloc(&din, dc->type, dc->cols, 1);
        float *ycpu = (float *)malloc(sizeof(float) * (size_t)dc->rows);
        cpu_matvec(dc->type, base, flen, DATA_OFF + dc->rel_off, dc->rows, dc->cols, &din, 0, ycpu);
        test_dmabuf(base + DATA_OFF + dc->rel_off, tensor_bytes(dc), ycpu, dc->rows, dc->cols,
                    &din, pmat, lws_mat);
        free(ycpu);
        inputs_free(&din);
    }

    /* Matvec (decode, B=1) benchmark. */
    printf("\n[section] dense matvec B=1 (decode shapes)\n");
    for (int i = 0; i < NCASES; ++i)
        bench_one(base, flen, &CASES[i], i, pmat, lws_mat, pmat, lws_mat, 1);

    /* Batched matmul (prefill, B=128 and B=512) on per-layer dense shapes. */
    int batches[2] = {128, 512};
    for (int bi = 0; bi < 2; ++bi) {
        int B = batches[bi];
        Prog *pb = B == 128 ? pbatch128 : pbatch512;
        int lwsb = B == 128 ? lws_b128 : lws_b512;
        printf("\n[section] dense batched matmul B=%d (prefill shapes)\n", B);
        for (int i = 0; i < NCASES; ++i) {
            if (!CASES[i].in_batch) continue;
            bench_one(base, flen, &CASES[i], i, pmat, lws_mat, pb, lwsb, B);
        }
    }

    printf("\n[done]\n");
    return 0;
}
