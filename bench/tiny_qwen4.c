// Tiny synthetic Qwen4 runner for kernel-math experiments.
//
// Reads the tiny GGUF written by bench/mk_tiny_qwen4.py and runs the routed
// MoE prefill path and a decode path through the same qwen4_simd.c kernels the
// real Blood engine uses. Layers, experts and top-k come from GGUF metadata and
// expert tensor types/strides from the tensors themselves.
//
// Build (inside the Fedora podman image, from the project root):
//   clang -O3 -DQ4_SIMD_AVX2 -pthread -Isrc bench/tiny_qwen4.c -o bin/tiny_qwen4
// Build for the phone (Android arm64, same flags as the real engine):
//   $NDK/.../aarch64-linux-android28-clang -O3 -pthread -Isrc \
//       bench/tiny_qwen4.c -o bin/tiny_qwen4_android
//
// Usage:
//   tiny_qwen4 MODEL [--tokens 1008] [--decode 8] [--repeat 1]
//   tiny_qwen4 MODEL --check-block LAYER OUT.bin
//
// The current qwen4_stack.blood entry hardcodes 40 layers, 256 experts top-8,
// vocab 248320 and layer-1 PLE, so this sibling entry reuses the kernels and
// profile output instead of running the real stack binary.
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#if defined(_WIN32)
#include "qwen4_win_compat.h"
#else
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#endif

#include "qwen4_simd.c"

// qwen4_simd.c references these symbols from other translation units in the
// full package. The tiny runner does not link KV packing or the GPU path.
uint64_t q4_kv_prof_bytes(void) { return 0; }
void q4_kv_prof_reset_bytes(void) {}

int q4_gpu_moe_groups(const uint8_t *w, size_t wlen,
    uint64_t w_gate, uint64_t w_up, uint64_t w_down,
    uint64_t gate_stride, uint64_t down_stride,
    int gate_sel, int down_sel,
    const int8_t *q8all, const float *qdall, const int16_t *bsall,
    const uint16_t *etok, const float *ew, const uint64_t *eoff,
    uint64_t B, uint64_t threshold, float *out) {
    (void)w; (void)wlen; (void)w_gate; (void)w_up; (void)w_down;
    (void)gate_stride; (void)down_stride; (void)gate_sel; (void)down_sel;
    (void)q8all; (void)qdall; (void)bsall; (void)etok; (void)ew; (void)eoff;
    (void)B; (void)threshold; (void)out;
    return 0;
}

// Profiling, NPU and accelerator hooks referenced by qwen4_simd.c but not
// used by this single-TU runner.
void q4_gpu_pref_prof_reset(void) {}
void q4_gpu_pref_prof_print(void) {}
uint64_t q4_pref_hc_lo_ns(void) { return 0; }
uint64_t q4_pref_ple_post_ns(void) { return 0; }
uint64_t q4_pref_ple_emb_ns(void) { return 0; }
uint64_t q4_pref_hc_spin_ns(void) { return 0; }
uint64_t q4_pref_ple_spin_ns(void) { return 0; }
uint64_t q4_pref_hc_norm_ns(void) { return 0; }
uint64_t q4_pref_hc_gate_ns(void) { return 0; }
uint64_t q4_pref_hc_comb_ns(void) { return 0; }
uint64_t q4_pref_recr_ns(void) { return 0; }
uint64_t q4_pref_recr_conv_ns(void) { return 0; }
uint64_t q4_pref_recr_head_ns(void) { return 0; }
uint64_t q4_pref_full_attn_ns(void) { return 0; }
void q4_pref_full_attn_phase_ns(uint64_t *out4) {
    for (int i = 0; i < 4; ++i) out4[i] = 0;
}
int q4_ffn_npu_pending(uint64_t il) { (void)il; return 0; }
void q4_ffn_npu_route_cpu_begin(void) {}
int q4_ffn_npu_route_wait(uint64_t il, uint64_t B) { (void)il; (void)B; return 0; }
const uint16_t *q4_ffn_npu_out_i16_data(void) { return NULL; }
float q4_ffn_npu_out_i16_scale(void) { return 1.0f; }
int32_t q4_ffn_npu_out_i16_off(void) { return 0; }
int q4_accel_moe_enabled_for_layer(uint64_t il, uint64_t B) { (void)il; (void)B; return 0; }
int q4_accel_moe_hot_index(uint64_t e) { (void)e; return 0; }
int q4_accel_moe_hot_count(void) { return 0; }
int q4_accel_moe_gate_up(const float *x, uint64_t B, float *out) {
    (void)x; (void)B; (void)out; return 0;
}
int q4_accel_moe_stream(uint64_t il, const float *x, uint64_t B,
                        const uint16_t *ids, const float *gw, float *out) {
    (void)il; (void)x; (void)B; (void)ids; (void)gw; (void)out; return 0;
}
int q4_accel_moe_stream_prepare(uint64_t il, uint64_t B, uint64_t cols) {
    (void)il; (void)B; (void)cols; return 0;
}
void q4_accel_moe_stream_quant_row(uint64_t t, const float *row) {
    (void)t; (void)row;
}

// ---------------------------------------------------------------------------
// Minimal GGUF v3 reader.
// ---------------------------------------------------------------------------
typedef struct {
    char *name;
    uint32_t type;
    uint32_t nd;
    uint64_t dims[4];
    uint64_t off;
    uint64_t bytes;
} TinyTensor;

typedef struct {
    uint8_t *buf;
    size_t len;
    uint32_t n_layer;
    uint32_t n_experts;
    uint32_t n_used;
    uint32_t n_embd;
    uint32_t vocab;
    uint32_t alignment;
    uint64_t n_tensors;
    TinyTensor *tensors;
} TinyModel;

typedef struct {
    const uint8_t *p;
    size_t pos;
    size_t len;
} Rd;

static uint8_t rd_u8(Rd *r) { return r->p[r->pos++]; }
static uint16_t rd_u16(Rd *r) {
    uint16_t v; memcpy(&v, r->p + r->pos, 2); r->pos += 2; return v;
}
static uint32_t rd_u32(Rd *r) {
    uint32_t v; memcpy(&v, r->p + r->pos, 4); r->pos += 4; return v;
}
static uint64_t rd_u64(Rd *r) {
    uint64_t v; memcpy(&v, r->p + r->pos, 8); r->pos += 8; return v;
}
static const char *rd_str(Rd *r, uint64_t *out_len) {
    uint64_t n = rd_u64(r);
    const char *s = (const char *)(r->p + r->pos);
    r->pos += (size_t)n;
    if (out_len) *out_len = n;
    return s;
}

static int tiny_type_info(uint32_t ty, uint64_t *epb, uint64_t *bpb) {
    switch (ty) {
        case 0: *epb = 1; *bpb = 4; return 1;       // F32
        case 1: *epb = 1; *bpb = 2; return 1;       // F16
        case 8: *epb = 32; *bpb = 34; return 1;     // Q8_0
        case 12: *epb = 256; *bpb = 144; return 1;  // Q4_K
        case 13: *epb = 256; *bpb = 176; return 1;  // Q5_K
        case 16: *epb = 256; *bpb = 66; return 1;   // IQ2_XXS
        case 17: *epb = 256; *bpb = 74; return 1;   // IQ2_XS
        case 19: *epb = 256; *bpb = 50; return 1;   // IQ1_S
        case 20: *epb = 32; *bpb = 18; return 1;    // IQ4_NL
        case 29: *epb = 256; *bpb = 56; return 1;   // IQ1_M
        case 30: *epb = 1; *bpb = 2; return 1;      // BF16
        default: return 0;
    }
}

static void tiny_skip_val(Rd *r, uint32_t ty) {
    switch (ty) {
        case 0: case 1: case 7: r->pos += 1; break;
        case 2: case 3: r->pos += 2; break;
        case 4: case 5: case 6: r->pos += 4; break;
        case 10: case 11: case 12: r->pos += 8; break;
        case 8: { uint64_t n; rd_str(r, &n); break; }
        case 9: {
            uint32_t et = rd_u32(r);
            uint64_t n = rd_u64(r);
            if (et == 8) {
                for (uint64_t i = 0; i < n; ++i) { uint64_t l; rd_str(r, &l); }
            } else {
                uint64_t epb = 0, bpb = 0;
                if (!tiny_type_info(et, &epb, &bpb)) {
                    // GGUF scalar element sizes, not tensor types.
                    static const int ss[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
                    if (et < 13) r->pos += (size_t)n * (size_t)ss[et];
                } else {
                    r->pos += (size_t)n * (size_t)(bpb / epb);
                }
            }
            break;
        }
        default: break;
    }
}

static int tiny_key_is(Rd *r, const char *key, uint64_t klen) {
    return strlen(key) == klen && memcmp(r->p + r->pos, key, (size_t)klen) == 0;
}

static TinyTensor *tiny_find(TinyModel *m, const char *name) {
    for (uint64_t i = 0; i < m->n_tensors; ++i) {
        if (strcmp(m->tensors[i].name, name) == 0) return &m->tensors[i];
    }
    return NULL;
}

static int tiny_model_open(TinyModel *m, const char *path) {
    memset(m, 0, sizeof *m);
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open model"); return 0; }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat model"); close(fd); return 0; }
    m->len = (size_t)st.st_size;
    m->buf = (uint8_t *)mmap(NULL, m->len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m->buf == MAP_FAILED) { perror("mmap model"); return 0; }
    if (m->len < 24 || memcmp(m->buf, "GGUF", 4) != 0) {
        fprintf(stderr, "tiny_qwen4: not a GGUF file\n");
        return 0;
    }
    Rd r = { m->buf, 4, m->len };
    uint32_t ver = rd_u32(&r);
    if (ver != 2u && ver != 3u) { fprintf(stderr, "tiny_qwen4: bad GGUF version\n"); return 0; }
    uint64_t nt = rd_u64(&r);
    uint64_t nkv = rd_u64(&r);
    m->alignment = 32;
    for (uint64_t ki = 0; ki < nkv; ++ki) {
        uint64_t klen;
        size_t kstart = r.pos + 8;
        const char *kptr = rd_str(&r, &klen);
        uint32_t ty = rd_u32(&r);
        int handled = 0;
        if (ty == 4u) { // uint32
            uint32_t v = rd_u32(&r);
            handled = 1;
            if (tiny_key_is(&(Rd){m->buf, kstart, m->len}, "qwen4exp.block_count", klen)) m->n_layer = v;
            else if (tiny_key_is(&(Rd){m->buf, kstart, m->len}, "qwen4exp.expert_count", klen)) m->n_experts = v;
            else if (tiny_key_is(&(Rd){m->buf, kstart, m->len}, "qwen4exp.expert_used_count", klen)) m->n_used = v;
            else if (tiny_key_is(&(Rd){m->buf, kstart, m->len}, "qwen4exp.embedding_length", klen)) m->n_embd = v;
            else if (tiny_key_is(&(Rd){m->buf, kstart, m->len}, "general.alignment", klen)) m->alignment = v;
            else if (tiny_key_is(&(Rd){m->buf, kstart, m->len}, "qwen4exp.vocab_size", klen)) m->vocab = v;
        }
        if (!handled) {
            // Rewind value: we consumed ty but not the value body for unhandled keys.
            size_t vpos = r.pos;
            r.pos = vpos;
            tiny_skip_val(&r, ty);
        }
        (void)kptr;
    }
    m->n_tensors = nt;
    m->tensors = (TinyTensor *)calloc((size_t)nt, sizeof(TinyTensor));
    if (!m->tensors) return 0;
    for (uint64_t i = 0; i < nt; ++i) {
        uint64_t nlen;
        const char *np = rd_str(&r, &nlen);
        TinyTensor *t = &m->tensors[i];
        t->name = (char *)malloc((size_t)nlen + 1u);
        memcpy(t->name, np, (size_t)nlen);
        t->name[nlen] = 0;
        t->nd = rd_u32(&r);
        if (t->nd > 4u) { fprintf(stderr, "tiny_qwen4: bad tensor rank\n"); return 0; }
        for (uint32_t d = 0; d < 4u; ++d) t->dims[d] = 1;
        for (uint32_t d = 0; d < t->nd; ++d) t->dims[d] = rd_u64(&r);
        t->type = rd_u32(&r);
        uint64_t rel = rd_u64(&r);
        uint64_t epb = 0, bpb = 0;
        if (!tiny_type_info(t->type, &epb, &bpb)) {
            fprintf(stderr, "tiny_qwen4: unsupported tensor type %u for %s\n", t->type, t->name);
            return 0;
        }
        uint64_t elems = 1;
        for (uint32_t d = 0; d < 4u; ++d) elems *= t->dims[d];
        t->bytes = (elems / epb) * bpb;
        t->off = rel; // fixed up after data_offset alignment below
    }
    size_t pos = r.pos;
    uint64_t data_off = m->alignment ? ((pos + m->alignment - 1) / m->alignment) * m->alignment : pos;
    for (uint64_t i = 0; i < nt; ++i) {
        m->tensors[i].off += data_off;
        if (m->tensors[i].off + m->tensors[i].bytes > m->len) {
            fprintf(stderr, "tiny_qwen4: tensor %s outside file\n", m->tensors[i].name);
            return 0;
        }
    }
    TinyTensor *emb = tiny_find(m, "token_embd.weight");
    if (emb && m->vocab == 0u) m->vocab = (uint32_t)emb->dims[1];
    if (m->n_layer == 0u || m->n_experts == 0u || m->n_used == 0u || m->n_embd == 0u) {
        fprintf(stderr, "tiny_qwen4: missing required metadata\n");
        return 0;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Deterministic activations.
// ---------------------------------------------------------------------------
static inline uint32_t tiny_xs32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}
static void tiny_fill_activation(uint64_t layer, uint64_t tok, float *x) {
    uint32_t s = (uint32_t)(0x9e3779b9u * (uint32_t)(layer + 1u) ^ (uint32_t)(tok + 1u) * 0x85ebca6bu);
    if (s == 0u) s = 1u;
    for (uint64_t i = 0; i < 2048u; ++i) {
        uint32_t r = tiny_xs32(&s);
        x[i] = ((float)(r & 0xffffu) / 32768.0f - 1.0f) * 0.5f;
    }
}

static int tiny_op_for_type(uint32_t ty) {
    switch (ty) {
        case 19u: return Q4_OP_IQ1S;
        case 29u: return Q4_OP_IQ1M;
        case 16u: return Q4_OP_IQ2XXS;
        case 17u: return Q4_OP_IQ2XS;
        default: return -1;
    }
}

// ---------------------------------------------------------------------------
// Routed MoE block, mirroring q4_prefill_moe_layer with dynamic counts.
// ---------------------------------------------------------------------------
typedef struct {
    int gate_op;
    int down_op;
    uint64_t gate_stride;
    uint64_t down_stride;
    uint64_t gate_rb;
    uint64_t down_rb;
    uint64_t gate_off;
    uint64_t up_off;
    uint64_t down_off;
    uint64_t ginp_off;
    uint64_t sginp_off;
} TinyLayerMoE;

static int tiny_layer_moe(TinyModel *m, uint64_t il, TinyLayerMoE *lm) {
    char name[96];
    snprintf(name, sizeof name, "blk.%llu.ffn_gate_exps.weight", (unsigned long long)il);
    TinyTensor *tg = tiny_find(m, name);
    snprintf(name, sizeof name, "blk.%llu.ffn_up_exps.weight", (unsigned long long)il);
    TinyTensor *tu = tiny_find(m, name);
    snprintf(name, sizeof name, "blk.%llu.ffn_down_exps.weight", (unsigned long long)il);
    TinyTensor *td = tiny_find(m, name);
    snprintf(name, sizeof name, "blk.%llu.ffn_gate_inp.weight", (unsigned long long)il);
    TinyTensor *ti = tiny_find(m, name);
    snprintf(name, sizeof name, "blk.%llu.ffn_gate_inp_shexp.weight", (unsigned long long)il);
    TinyTensor *ts = tiny_find(m, name);
    if (!tg || !tu || !td || !ti || !ts) {
        fprintf(stderr, "tiny_qwen4: layer %llu is missing a MoE tensor\n", (unsigned long long)il);
        return 0;
    }
    if (tg->dims[0] != 2048u || tg->dims[1] != 512u || tg->dims[2] != m->n_experts ||
        tu->dims[0] != 2048u || tu->dims[1] != 512u || tu->dims[2] != m->n_experts ||
        td->dims[0] != 512u || td->dims[1] != 2048u || td->dims[2] != m->n_experts ||
        ti->dims[0] != 2048u || ti->dims[1] != m->n_experts || ti->type != 0u || ts->type != 0u) {
        fprintf(stderr, "tiny_qwen4: layer %llu MoE shapes/types differ from Qwen4\n", (unsigned long long)il);
        return 0;
    }
    lm->gate_op = tiny_op_for_type(tg->type);
    lm->down_op = tiny_op_for_type(td->type);
    if (lm->gate_op < 0 || lm->down_op < 0 || tg->type != tu->type) {
        fprintf(stderr, "tiny_qwen4: layer %llu unsupported expert types %u/%u\n",
                (unsigned long long)il, tg->type, td->type);
        return 0;
    }
    lm->gate_stride = tg->bytes / m->n_experts;
    lm->down_stride = td->bytes / m->n_experts;
    lm->gate_rb = q4_op_rb(lm->gate_op, 2048u);
    lm->down_rb = q4_op_rb(lm->down_op, 512u);
    if (lm->gate_stride != 512u * lm->gate_rb || lm->down_stride != 2048u * lm->down_rb) {
        fprintf(stderr, "tiny_qwen4: layer %llu stride mismatch\n", (unsigned long long)il);
        return 0;
    }
    lm->gate_off = tg->off;
    lm->up_off = tu->off;
    lm->down_off = td->off;
    lm->ginp_off = ti->off;
    lm->sginp_off = ts->off;
    return 1;
}

// Runs the routed MoE prefill for B tokens of one block. Mirrors the real
// q4_prefill_moe_layer math, stats and timing, but reads counts/types from GGUF.
// If ids_out/wn_out are non-null they receive B*K routing results.
static void tiny_prefill_moe_block(TinyModel *m, uint64_t il, const TinyLayerMoE *lm,
                                   const float *x, const float *shx, float *out,
                                   uint64_t B, int accumulate_stats,
                                   uint32_t *ids_out, float *wn_out) {
    if (B == 0u) return;
    const uint64_t nexp = m->n_experts;
    const uint64_t K = m->n_used;
    const uint64_t cols = 2048u;
    uint64_t t_moe0 = q4_now_ns();
    int8_t *q8all = (int8_t *)malloc((size_t)(B * cols));
    float *qdall = (float *)malloc((size_t)(B * 8u * sizeof(float)));
    int16_t *bsall = (int16_t *)malloc((size_t)(B * 128u * sizeof(int16_t)));
    uint32_t *ids_all = (uint32_t *)malloc((size_t)(B * K * sizeof(uint32_t)));
    float *wn_all = (float *)malloc((size_t)(B * K * sizeof(float)));
    float *logits = (float *)malloc((size_t)(nexp * sizeof(float)));
    float *probs = (float *)malloc((size_t)(nexp * sizeof(float)));
    uint32_t *used = (uint32_t *)malloc((size_t)(nexp * sizeof(uint32_t)));
    uint32_t *ids = (uint32_t *)malloc((size_t)(K * sizeof(uint32_t)));
    float *wsel = (float *)malloc((size_t)(K * sizeof(float)));
    if (!q8all || !qdall || !bsall || !ids_all || !wn_all || !logits || !probs || !used || !ids || !wsel) {
        fprintf(stderr, "tiny_qwen4: out of memory\n");
        exit(1);
    }
    for (uint64_t t = 0; t < B; ++t) {
        const float *xt = x + t * cols;
        q4_matvec_f32(m->buf, 0u, lm->ginp_off, nexp, cols, xt, cols, logits, nexp);
        float mx = logits[0];
        for (uint64_t e = 1; e < nexp; ++e) if (logits[e] > mx) mx = logits[e];
        float psum = 0.0f;
        for (uint64_t e = 0; e < nexp; ++e) {
            float ev = expf(logits[e] - mx);
            probs[e] = ev;
            psum += ev;
        }
        for (uint64_t e = 0; e < nexp; ++e) probs[e] = probs[e] / psum;
        memset(used, 0, (size_t)(nexp * sizeof(uint32_t)));
        for (uint64_t k = 0; k < K; ++k) {
            uint64_t best = 0;
            float bestv = -1.0f;
            for (uint64_t e = 0; e < nexp; ++e) {
                if (used[e] == 0u && probs[e] > bestv) { bestv = probs[e]; best = e; }
            }
            used[best] = 1u;
            ids[k] = (uint32_t)best;
        }
        float wsum = 0.0f;
        for (uint64_t k = 0; k < K; ++k) { wsel[k] = probs[ids[k]]; wsum += wsel[k]; }
        float wclamp = wsum < 6.103515625e-5f ? 6.103515625e-5f : wsum;
        for (uint64_t k = 0; k < K; ++k) {
            ids_all[t * K + k] = ids[k];
            wn_all[t * K + k] = wsel[k] / wclamp;
        }
        q4_c_quant_q8_k(xt, cols, q8all + t * cols, qdall + t * 8u, bsall + t * 128u);
        const float *wsg = (const float *)(m->buf + lm->sginp_off);
        float dot = 0.0f;
        for (uint64_t i = 0; i < cols; ++i) dot += wsg[i] * xt[i];
        float ssig = 1.0f / (1.0f + expf(-dot));
        const float *sht = shx + t * cols;
        float *ot = out + t * cols;
        for (uint64_t i = 0; i < cols; ++i) ot[i] = sht[i] * ssig;
    }
    if (ids_out) memcpy(ids_out, ids_all, (size_t)(B * K * sizeof(uint32_t)));
    if (wn_out) memcpy(wn_out, wn_all, (size_t)(B * K * sizeof(float)));
    uint64_t t_quant_end = q4_now_ns();
    g_moe_quant_ns += t_quant_end - t_moe0;

    uint64_t total = B * K;
    uint16_t *etok = (uint16_t *)malloc((size_t)(total * sizeof(uint16_t)));
    float *ew = (float *)malloc((size_t)(total * sizeof(float)));
    uint64_t *eoff = (uint64_t *)calloc((size_t)(nexp + 1u), sizeof(uint64_t));
    uint64_t *epos = (uint64_t *)calloc((size_t)nexp, sizeof(uint64_t));
    for (uint64_t i = 0; i < total; ++i) eoff[ids_all[i] + 1u]++;
    for (uint64_t e = 0; e < nexp; ++e) eoff[e + 1u] += eoff[e];
    for (uint64_t t = 0; t < B; ++t) {
        for (uint64_t k = 0; k < K; ++k) {
            uint64_t e = ids_all[t * K + k];
            uint64_t idx = eoff[e] + epos[e]++;
            etok[idx] = (uint16_t)t;
            ew[idx] = wn_all[t * K + k];
        }
    }
    int gate_op = lm->gate_op;
    int down_op = lm->down_op;
    uint64_t gate_stride = lm->gate_stride;
    uint64_t down_stride = lm->down_stride;
    uint64_t gate_rb = lm->gate_rb;
    uint64_t down_rb = lm->down_rb;
    uint64_t *elist = (uint64_t *)malloc((size_t)(nexp * sizeof(uint64_t)));
    uint64_t ng = 0;
    uint64_t layer_bytes = 0;
    for (uint64_t e = 0; e < nexp; ++e) {
        uint64_t cnt = eoff[e + 1u] - eoff[e];
        if (cnt == 0u) continue;
        elist[ng++] = e;
        layer_bytes += 2u * gate_stride + down_stride;
    }
    uint64_t t_group_end = q4_now_ns();
    g_moe_group_ns += t_group_end - t_quant_end;

    for (uint64_t gi = 0; gi < ng; ++gi) {
        uint64_t e = elist[gi];
        uint64_t cnt = eoff[e + 1u] - eoff[e];
        const uint16_t *toks = etok + eoff[e];
        const float *weights = ew + eoff[e];
        uint64_t gb = lm->gate_off + e * gate_stride;
        uint64_t ub = lm->up_off + e * gate_stride;
        uint64_t db = lm->down_off + e * down_stride;
        uint64_t t_g0 = q4_now_ns();
        const int8_t **q8p = (const int8_t **)malloc((size_t)(cnt * sizeof(void *)));
        const float **qdp = (const float **)malloc((size_t)(cnt * sizeof(void *)));
        const int16_t **bsp = (const int16_t **)malloc((size_t)(cnt * sizeof(void *)));
        float *gh = (float *)malloc((size_t)(cnt * 512u * sizeof(float)));
        float *uh = (float *)malloc((size_t)(cnt * 512u * sizeof(float)));
        for (uint64_t i = 0; i < cnt; ++i) {
            uint64_t tok = toks[i];
            q8p[i] = q8all + tok * cols;
            qdp[i] = qdall + tok * 8u;
            bsp[i] = bsall + tok * 128u;
        }
        uint64_t t_g1 = q4_now_ns();
        g_moe_gather_ns += t_g1 - t_g0;
        Q4MoeGateCtx gc;
        gc.op = gate_op; gc.w = m->buf;
        gc.gate_base = gb;
        gc.up_base = ub;
        gc.stride = gate_stride; gc.rb = gate_rb;
        gc.cnt = cnt; gc.q8p = q8p; gc.qdp = qdp; gc.bsp = bsp;
        gc.ssp = NULL;
        gc.gh = gh; gc.uh = uh;
        uint64_t t_pg0 = q4_now_ns();
        uint64_t t_sg0 = q4_pool_spin_ns();
        uint64_t t_bg0 = q4_pool_barriers();
        q4_parallel_rows_min_dyn(q4_moe_gate_row, &gc, 512u, 8u);
        g_moe_gate_ns += q4_now_ns() - t_pg0;
        { int oi = q4_moe_op_idx(gate_op); g_moe_gt_ns[oi] += q4_now_ns() - t_pg0; g_moe_gt_tok[oi] += cnt; g_moe_gt_calls[oi]++; }
        g_moe_spin_gate_ns += q4_pool_spin_ns() - t_sg0;
        g_moe_gate_bar += q4_pool_barriers() - t_bg0;
        uint64_t t_hq0 = q4_now_ns();
        int8_t *hq8 = (int8_t *)malloc((size_t)(cnt * 512u));
        float *hqd = (float *)malloc((size_t)(cnt * 2u * sizeof(float)));
        int16_t *hbs = (int16_t *)malloc((size_t)(cnt * 32u * sizeof(int16_t)));
        const int8_t **hq8p = (const int8_t **)malloc((size_t)(cnt * sizeof(void *)));
        const float **hqdp = (const float **)malloc((size_t)(cnt * sizeof(void *)));
        const int16_t **hbsp = (const int16_t **)malloc((size_t)(cnt * sizeof(void *)));
        for (uint64_t i = 0; i < cnt; ++i) {
            float hid[512];
            const float *gp = gh + i * 512u;
            const float *up = uh + i * 512u;
            for (uint64_t r = 0; r < 512u; ++r) {
                float gv = gp[r];
                hid[r] = (gv / (1.0f + expf(-gv))) * up[r];
            }
            q4_c_quant_q8_k(hid, 512u, hq8 + i * 512u, hqd + i * 2u, hbs + i * 32u);
            hq8p[i] = hq8 + i * 512u;
            hqdp[i] = hqd + i * 2u;
            hbsp[i] = hbs + i * 32u;
        }
        uint64_t t_hq1 = q4_now_ns();
        g_moe_hquant_ns += t_hq1 - t_hq0;
        Q4MoeDownCtx dc;
        dc.op = down_op; dc.w = m->buf;
        dc.down_base = db;
        dc.stride = down_stride; dc.rb = down_rb;
        dc.cnt = cnt; dc.q8p = hq8p; dc.qdp = hqdp; dc.bsp = hbsp;
        dc.ssp = NULL;
        dc.wl = weights; dc.tok = toks; dc.out = out;
        uint64_t t_pd0 = q4_now_ns();
        uint64_t t_sd0 = q4_pool_spin_ns();
        uint64_t t_bd0 = q4_pool_barriers();
        q4_parallel_rows_min_dyn(q4_moe_down_row, &dc, 2048u, 8u);
        g_moe_down_ns += q4_now_ns() - t_pd0;
        { int oi = q4_moe_op_idx(down_op); g_moe_dt_ns[oi] += q4_now_ns() - t_pd0; g_moe_dt_tok[oi] += cnt; g_moe_dt_calls[oi]++; }
        g_moe_spin_down_ns += q4_pool_spin_ns() - t_sd0;
        g_moe_down_bar += q4_pool_barriers() - t_bd0;
        uint64_t t_f0 = q4_now_ns();
        free(hq8); free(hqd); free(hbs); free(hq8p); free(hqdp); free(hbsp);
        free(q8p); free(qdp); free(bsp); free(gh); free(uh);
        g_moe_gather_ns += q4_now_ns() - t_f0;
    }
    if (accumulate_stats) {
        if (il == 0u) g_moe_stat_new += B;
        g_moe_stat_experts += ng;
        g_moe_stat_bytes += layer_bytes;
        g_moe_stat_ns += q4_now_ns() - t_moe0;
    }
    free(elist); free(epos); free(eoff); free(etok); free(ew);
    free(ids); free(wsel); free(used); free(probs); free(logits);
    free(ids_all); free(wn_all); free(bsall); free(qdall); free(q8all);
}

// ---------------------------------------------------------------------------
// Decode path: one token at a time through each block's routed experts.
// ---------------------------------------------------------------------------
static void tiny_decode_expert(TinyModel *m, const TinyLayerMoE *lm, uint64_t il,
                               uint64_t tok) {
    float x[2048];
    tiny_fill_activation(il, tok, x);
    uint64_t nexp = m->n_experts, K = m->n_used;
    float *logits = (float *)malloc((size_t)(nexp * sizeof(float)));
    float *probs = (float *)malloc((size_t)(nexp * sizeof(float)));
    uint32_t *used = (uint32_t *)malloc((size_t)(nexp * sizeof(uint32_t)));
    uint32_t ids[64];
    if (K > 64u) K = 64u;
    q4_matvec_f32(m->buf, 0u, lm->ginp_off, nexp, 2048u, x, 2048u, logits, nexp);
    float mx = logits[0];
    for (uint64_t e = 1; e < nexp; ++e) if (logits[e] > mx) mx = logits[e];
    float psum = 0.0f;
    for (uint64_t e = 0; e < nexp; ++e) { float ev = expf(logits[e] - mx); probs[e] = ev; psum += ev; }
    for (uint64_t e = 0; e < nexp; ++e) probs[e] /= psum;
    memset(used, 0, (size_t)(nexp * sizeof(uint32_t)));
    for (uint64_t k = 0; k < K; ++k) {
        uint64_t best = 0; float bestv = -1.0f;
        for (uint64_t e = 0; e < nexp; ++e) {
            if (!used[e] && probs[e] > bestv) { bestv = probs[e]; best = e; }
        }
        used[best] = 1; ids[k] = (uint32_t)best;
    }
    float wsum = 0.0f, wsel[64];
    for (uint64_t k = 0; k < K; ++k) { wsel[k] = probs[ids[k]]; wsum += wsel[k]; }
    float wclamp = wsum < 6.103515625e-5f ? 6.103515625e-5f : wsum;
    int8_t q8[2048];
    float qd[8];
    int16_t bs[128];
    q4_c_quant_q8_k(x, 2048u, q8, qd, bs);
    uint64_t t0 = q4_now_ns();
    float out[2048];
    memset(out, 0, sizeof out);
    for (uint64_t k = 0; k < K; ++k) {
        uint64_t e = ids[k];
        uint64_t gb = lm->gate_off + e * lm->gate_stride;
        uint64_t ub = lm->up_off + e * lm->gate_stride;
        uint64_t db = lm->down_off + e * lm->down_stride;
        float g[512], u[512];
        switch (lm->gate_op) {
            case Q4_OP_IQ1S:
                q4_expert_iq1s_q8(m->buf, m->len, gb, 512u, 2048u, q8, 2048u, qd, 8u, bs, 128u, g, 512u);
                q4_expert_iq1s_q8(m->buf, m->len, ub, 512u, 2048u, q8, 2048u, qd, 8u, bs, 128u, u, 512u);
                break;
            case Q4_OP_IQ1M:
                q4_expert_iq1m_q8(m->buf, m->len, gb, 512u, 2048u, q8, 2048u, qd, 8u, bs, 128u, g, 512u);
                q4_expert_iq1m_q8(m->buf, m->len, ub, 512u, 2048u, q8, 2048u, qd, 8u, bs, 128u, u, 512u);
                break;
            case Q4_OP_IQ2XXS:
                q4_expert_iq2xxs_q8(m->buf, m->len, gb, 512u, 2048u, q8, 2048u, qd, 8u, bs, 128u, g, 512u);
                q4_expert_iq2xxs_q8(m->buf, m->len, ub, 512u, 2048u, q8, 2048u, qd, 8u, bs, 128u, u, 512u);
                break;
            default: break;
        }
        float h[512];
        for (uint64_t r = 0; r < 512u; ++r) h[r] = (g[r] / (1.0f + expf(-g[r]))) * u[r];
        int8_t hq8[512];
        float hqd[2];
        int16_t hbs[32];
        q4_c_quant_q8_k(h, 512u, hq8, hqd, hbs);
        float d[2048];
        if (lm->down_op == Q4_OP_IQ2XXS)
            q4_expert_iq2xxs_q8(m->buf, m->len, db, 2048u, 512u, hq8, 512u, hqd, 2u, hbs, 32u, d, 2048u);
        else
            q4_expert_iq2xs_q8(m->buf, m->len, db, 2048u, 512u, hq8, 512u, hqd, 2u, hbs, 32u, d, 2048u);
        float wk = wsel[k] / wclamp;
        for (uint64_t i = 0; i < 2048u; ++i) out[i] += wk * d[i];
    }
    uint64_t t1 = q4_now_ns();
    q4_prof_add(4u, t1 - t0);
    free(used); free(probs); free(logits);
}

// ---------------------------------------------------------------------------
// Check-block dump for the f32 reference comparison.
// ---------------------------------------------------------------------------
typedef struct {
    uint64_t B, K, hidden;
    float x[1]; // followed by arrays; written manually
} TinyCheck;

static int tiny_write_check(const char *path, uint64_t B, uint64_t K,
                            const float *x, const uint32_t *ids,
                            const float *wn, const float *out) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror("open check output"); return 0; }
    uint64_t hdr[3] = { B, K, 2048u };
    fwrite(hdr, sizeof(uint64_t), 3, f);
    fwrite(x, sizeof(float), (size_t)(B * 2048u), f);
    fwrite(ids, sizeof(uint32_t), (size_t)(B * K), f);
    fwrite(wn, sizeof(float), (size_t)(B * K), f);
    fwrite(out, sizeof(float), (size_t)(B * 2048u), f);
    fclose(f);
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL [--tokens N] [--decode N] [--repeat N] [--check-block LAYER OUT]\n", argv[0]);
        return 2;
    }
    const char *model_path = argv[1];
    uint64_t B = 1008u;
    uint64_t steps = 8u;
    uint64_t repeat = 1u;
    int check = 0;
    uint64_t check_layer = 0;
    const char *check_out = NULL;
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) B = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--decode") == 0 && i + 1 < argc) steps = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--repeat") == 0 && i + 1 < argc) repeat = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--check-block") == 0 && i + 2 < argc) {
            check = 1;
            check_layer = strtoull(argv[++i], NULL, 10);
            check_out = argv[++i];
        } else {
            fprintf(stderr, "tiny_qwen4: bad argument %s\n", argv[i]);
            return 2;
        }
    }
    TinyModel m;
    if (!tiny_model_open(&m, model_path)) return 1;
    fprintf(stderr, "tiny_qwen4: model=%s bytes=%zu layers=%u experts=%u topk=%u embd=%u vocab=%u tensors=%llu\n",
            model_path, m.len, m.n_layer, m.n_experts, m.n_used, m.n_embd, m.vocab,
            (unsigned long long)m.n_tensors);

    if (check) {
        if (check_layer >= m.n_layer) {
            fprintf(stderr, "tiny_qwen4: layer out of range\n");
            return 2;
        }
        TinyLayerMoE lm;
        if (!tiny_layer_moe(&m, check_layer, &lm)) return 1;
        float *x = (float *)calloc(2048u, sizeof(float));
        float *shx = (float *)calloc(2048u, sizeof(float));
        float *out = (float *)calloc(2048u, sizeof(float));
        tiny_fill_activation(check_layer, 0u, x);
        uint32_t ids[64];
        float wn[64];
        tiny_prefill_moe_block(&m, check_layer, &lm, x, shx, out, 1u, 0, ids, wn);
        if (!tiny_write_check(check_out, 1u, m.n_used, x, ids, wn, out)) return 1;
        fprintf(stderr, "tiny_qwen4: check-block layer=%llu out=%s\n",
                (unsigned long long)check_layer, check_out);
        free(x); free(shx); free(out);
        return 0;
    }

    TinyLayerMoE *layers = (TinyLayerMoE *)calloc(m.n_layer, sizeof(TinyLayerMoE));
    for (uint64_t il = 0; il < m.n_layer; ++il) {
        if (!tiny_layer_moe(&m, il, &layers[il])) return 1;
    }
    if (B > 65535u) B = 65535u;
    float *x = (float *)malloc((size_t)(B * 2048u * sizeof(float)));
    float *shx = (float *)malloc((size_t)(B * 2048u * sizeof(float)));
    float *out = (float *)malloc((size_t)(B * 2048u * sizeof(float)));
    if (!x || !shx || !out) { fprintf(stderr, "tiny_qwen4: out of memory\n"); return 1; }
    if (repeat == 0u) repeat = 1u;
    q4_moe_pref_stats_reset();
    uint64_t t0 = q4_now_ns();
    for (uint64_t rep = 0; rep < repeat; ++rep) {
        for (uint64_t il = 0; il < m.n_layer; ++il) {
            for (uint64_t t = 0; t < B; ++t) {
                uint64_t tok = rep * B + t;
                tiny_fill_activation(il, tok, x + t * 2048u);
                tiny_fill_activation(il + 1000u, tok, shx + t * 2048u);
            }
            tiny_prefill_moe_block(&m, il, &layers[il], x, shx, out, B, 1, NULL, NULL);
        }
    }
    uint64_t t1 = q4_now_ns();
    const char *prof = getenv("Q4_PROFILE");
    if (prof && *prof && *prof != '0') {
        q4_moe_pref_stats_print();
    }
    fprintf(stderr, "tiny_qwen4 prefill: tokens=%llu passes=%llu layers=%u ms=%.1f\n",
            (unsigned long long)B, (unsigned long long)repeat, m.n_layer, (double)(t1 - t0) / 1e6);
    free(x); free(shx); free(out);

    if (steps > 0u) {
        q4_prof_reset();
        uint64_t d0 = q4_now_ns();
        for (uint64_t s = 0; s < steps; ++s) {
            for (uint64_t il = 0; il < m.n_layer; ++il) {
                tiny_decode_expert(&m, &layers[il], il, 2000u + s);
            }
        }
        uint64_t d1 = q4_now_ns();
        q4_prof_report(steps);
        fprintf(stderr, "tiny_qwen4 decode: steps=%llu layers=%u total_ms=%.1f ms_per_token=%.2f\n",
                (unsigned long long)steps, m.n_layer, (double)(d1 - d0) / 1e6,
                (double)(d1 - d0) / 1e6 / (double)steps);
    }
    return 0;
}
