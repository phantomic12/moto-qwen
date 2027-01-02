// q4_0 KV cache helpers: 32 values per 18-byte block (fp16 scale + 16 nibbles).
#if defined(_WIN32)
#include "qwen4_win_compat.h"
#endif
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include "q4_math.h"
#include <stdlib.h>
#include <time.h>
#include <stdio.h>
#if !defined(_WIN32)
#include <dirent.h>
#endif
#include <sys/stat.h>
#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif
#include <errno.h>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif

extern void q4_prof_add(uint64_t slot, uint64_t ns);
static int q4kv_prof_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("Q4_PROFILE");
        const char *c = getenv("Q4_CHUNK_PROFILE");
        const char *d = getenv("Q4_DECODE_PROFILE");
        on = ((e && *e && *e != '0') || (c && *c && *c != '0') || (d && *d && *d != '0')) ? 1 : 0;
    }
    return on;
}
static uint64_t q4kv_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
static uint64_t g_kv_read_bytes = 0;
uint64_t q4_kv_prof_bytes(void) { return g_kv_read_bytes; }
void q4_kv_prof_reset_bytes(void) { g_kv_read_bytes = 0; }
static uint64_t g_pref_hc_norm_ns = 0, g_pref_hc_gate_ns = 0, g_pref_hc_comb_ns = 0;
static uint64_t g_pref_recr_ns = 0, g_pref_full_attn_ns = 0;
static uint64_t g_pref_hc_spin_ns = 0, g_pref_ple_spin_ns = 0;
static uint64_t g_fa_phase_ns[4] = {0, 0, 0, 0}; /* score, softmax, value, gate */
static uint64_t g_recr_conv_ns = 0, g_recr_head_ns = 0;
static float *g_recr_conv_all = NULL;
static size_t g_recr_conv_all_cap = 0;
static uint64_t g_pref_hc_lo_ns = 0, g_pref_ple_post_ns = 0, g_pref_ple_emb_ns = 0;
uint64_t q4_pref_hc_lo_ns(void) { return g_pref_hc_lo_ns; }
uint64_t q4_pref_ple_post_ns(void) { return g_pref_ple_post_ns; }
uint64_t q4_pref_ple_emb_ns(void) { return g_pref_ple_emb_ns; }
void q4_pref_full_attn_phase_ns(uint64_t *out4) {
    for (int i = 0; i < 4; ++i) out4[i] = g_fa_phase_ns[i];
}
extern uint64_t q4_pool_spin_ns(void);
extern int q4_prefill_dyn_on(void);
uint64_t q4_pref_hc_spin_ns(void) { return g_pref_hc_spin_ns; }
uint64_t q4_pref_ple_spin_ns(void) { return g_pref_ple_spin_ns; }
uint64_t q4_pref_hc_norm_ns(void) { return g_pref_hc_norm_ns; }
uint64_t q4_pref_hc_gate_ns(void) { return g_pref_hc_gate_ns; }
uint64_t q4_pref_hc_comb_ns(void) { return g_pref_hc_comb_ns; }
uint64_t q4_pref_recr_ns(void) { return g_pref_recr_ns; }
uint64_t q4_pref_recr_conv_ns(void) { return g_recr_conv_ns; }
uint64_t q4_pref_recr_head_ns(void) { return g_recr_head_ns; }
uint64_t q4_pref_full_attn_ns(void) { return g_pref_full_attn_ns; }
void q4_pref_prof_reset(void) {
    g_pref_hc_norm_ns = 0; g_pref_hc_gate_ns = 0; g_pref_hc_comb_ns = 0;
    g_pref_recr_ns = 0; g_pref_full_attn_ns = 0;
    g_recr_conv_ns = 0; g_recr_head_ns = 0;
    g_pref_hc_spin_ns = 0; g_pref_ple_spin_ns = 0;
    for (int i = 0; i < 4; ++i) g_fa_phase_ns[i] = 0;
    g_pref_hc_lo_ns = 0; g_pref_ple_post_ns = 0; g_pref_ple_emb_ns = 0;
}

static uint16_t f32_to_fp16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        return (uint16_t)(sign | (mant >> shift));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static float fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) x = sign;
        else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3ffu;
            x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7f800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &x, 4); return f;
}

void q4_kv_pack_q4_0(const float *src, uint8_t *dst, size_t n) {
    size_t blocks = n / 32;
    for (size_t b = 0; b < blocks; b++) {
        const float *s = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) { float a = fabsf(s[i]); if (a > amax) amax = a; }
        float d = amax / 7.0f;
        float inv = d > 0.0f ? 1.0f / d : 0.0f;
        uint16_t dh = f32_to_fp16(d);
        dst[b * 18 + 0] = (uint8_t)(dh & 0xffu);
        dst[b * 18 + 1] = (uint8_t)(dh >> 8);
        for (int j = 0; j < 16; j++) {
            int q0 = (int)lrintf(s[2 * j] * inv) + 8;
            int q1 = (int)lrintf(s[2 * j + 1] * inv) + 8;
            if (q0 < 0) q0 = 0; if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; if (q1 > 15) q1 = 15;
            dst[b * 18 + 2 + j] = (uint8_t)((q0 & 0x0f) | ((q1 & 0x0f) << 4));
        }
    }
}

void q4_kv_unpack_q4_0(const uint8_t *src, float *dst, size_t n) {
    size_t blocks = n / 32;
    for (size_t b = 0; b < blocks; b++) {
        uint16_t dh = (uint16_t)src[b * 18] | ((uint16_t)src[b * 18 + 1] << 8);
        float d = fp16_to_f32(dh);
        for (int j = 0; j < 16; j++) {
            uint8_t q = src[b * 18 + 2 + j];
            dst[b * 32 + 2 * j] = d * (float)((int)(q & 0x0f) - 8);
            dst[b * 32 + 2 * j + 1] = d * (float)((int)(q >> 4) - 8);
        }
    }
}

float q4_kv_dot_q4_0(const float *q, const uint8_t *src, size_t n) {
    int pf = q4kv_prof_on();
    uint64_t pt0 = pf ? q4kv_now_ns() : 0ULL;
    float acc = 0.0f;
    size_t blocks = n / 32;
    for (size_t b = 0; b < blocks; b++) {
        uint16_t dh = (uint16_t)src[b * 18] | ((uint16_t)src[b * 18 + 1] << 8);
        float d = fp16_to_f32(dh);
        const float *qp = q + b * 32;
        for (int j = 0; j < 16; j++) {
            uint8_t qv = src[b * 18 + 2 + j];
            acc += qp[2 * j] * d * (float)((int)(qv & 0x0f) - 8);
            acc += qp[2 * j + 1] * d * (float)((int)(qv >> 4) - 8);
        }
    }
    if (pf) {
        g_kv_read_bytes += (uint64_t)(n / 32u) * 18u;
        q4_prof_add(13u, q4kv_now_ns() - pt0);
    }
    return acc;
}

void q4_kv_axpy_q4_0(float p, const uint8_t *src, float *acc, size_t n) {
    int pf = q4kv_prof_on();
    uint64_t pt0 = pf ? q4kv_now_ns() : 0ULL;
    size_t blocks = n / 32;
    for (size_t b = 0; b < blocks; b++) {
        uint16_t dh = (uint16_t)src[b * 18] | ((uint16_t)src[b * 18 + 1] << 8);
        float d = fp16_to_f32(dh) * p;
        float *ap = acc + b * 32;
        for (int j = 0; j < 16; j++) {
            uint8_t qv = src[b * 18 + 2 + j];
            ap[2 * j] += d * (float)((int)(qv & 0x0f) - 8);
            ap[2 * j + 1] += d * (float)((int)(qv >> 4) - 8);
        }
    }
    if (pf) {
        g_kv_read_bytes += (uint64_t)(n / 32u) * 18u;
        q4_prof_add(13u, q4kv_now_ns() - pt0);
    }
}

/* q8_0 KV block: 32 values in 34 bytes (fp16 scale + 32 signed int8). */
void q4_kv_pack_q8_0(const float *src, uint8_t *dst, size_t n) {
    size_t blocks = n / 32;
    for (size_t b = 0; b < blocks; b++) {
        const float *s = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) { float a = fabsf(s[i]); if (a > amax) amax = a; }
        float d = amax / 127.0f;
        float inv = d > 0.0f ? 1.0f / d : 0.0f;
        uint16_t dh = f32_to_fp16(d);
        dst[b * 34 + 0] = (uint8_t)(dh & 0xffu);
        dst[b * 34 + 1] = (uint8_t)(dh >> 8);
        int8_t *q = (int8_t *)(dst + b * 34 + 2);
        for (int j = 0; j < 32; j++) {
            int v = (int)lrintf(s[j] * inv);
            if (v < -127) v = -127; if (v > 127) v = 127;
            q[j] = (int8_t)v;
        }
    }
}

void q4_kv_unpack_q8_0(const uint8_t *src, float *dst, size_t n) {
    size_t blocks = n / 32;
    for (size_t b = 0; b < blocks; b++) {
        uint16_t dh = (uint16_t)src[b * 34] | ((uint16_t)src[b * 34 + 1] << 8);
        float d = fp16_to_f32(dh);
        const int8_t *q = (const int8_t *)(src + b * 34 + 2);
        for (int j = 0; j < 32; j++) dst[b * 32 + j] = d * (float)q[j];
    }
}

static float q4_kv_dot_q8_0_raw(const float *q, const uint8_t *src, size_t n) {
    float acc = 0.0f;
    size_t blocks = n / 32;
    for (size_t b = 0; b < blocks; b++) {
        uint16_t dh = (uint16_t)src[b * 34] | ((uint16_t)src[b * 34 + 1] << 8);
        float d = fp16_to_f32(dh);
        const float *qp = q + b * 32;
        const int8_t *qv = (const int8_t *)(src + b * 34 + 2);
        for (int j = 0; j < 32; j++) acc += qp[j] * d * (float)qv[j];
    }
    return acc;
}

float q4_kv_dot_q8_0(const float *q, const uint8_t *src, size_t n) {
    int pf = q4kv_prof_on();
    uint64_t pt0 = pf ? q4kv_now_ns() : 0ULL;
    float acc = q4_kv_dot_q8_0_raw(q, src, n);
    if (pf) {
        g_kv_read_bytes += (uint64_t)(n / 32u) * 34u;
        q4_prof_add(13u, q4kv_now_ns() - pt0);
    }
    return acc;
}

static void q4_kv_axpy_q8_0_raw(float p, const uint8_t *src, float *acc, size_t n) {
    size_t blocks = n / 32;
    for (size_t b = 0; b < blocks; b++) {
        uint16_t dh = (uint16_t)src[b * 34] | ((uint16_t)src[b * 34 + 1] << 8);
        float d = fp16_to_f32(dh) * p;
        float *ap = acc + b * 32;
        const int8_t *qv = (const int8_t *)(src + b * 34 + 2);
        for (int j = 0; j < 32; j++) ap[j] += d * (float)qv[j];
    }
}

void q4_kv_axpy_q8_0(float p, const uint8_t *src, float *acc, size_t n) {
    int pf = q4kv_prof_on();
    uint64_t pt0 = pf ? q4kv_now_ns() : 0ULL;
    q4_kv_axpy_q8_0_raw(p, src, acc, n);
    if (pf) {
        g_kv_read_bytes += (uint64_t)(n / 32u) * 34u;
        q4_prof_add(13u, q4kv_now_ns() - pt0);
    }
}

/* ---------- KV formats: q4_0, q8_0, f32c, turbo4 ---------- */
#define Q4KV_MAX_SLOTS 16
#define Q4KV_FMT_Q4_0 0
#define Q4KV_FMT_Q8_0 1
#define Q4KV_FMT_F32C 2
#define Q4KV_FMT_TURBO4 3

/* TurboQuant turbo4: 128 values in 66 bytes: uint16 f16 corrected norm, then
 * 64 bytes of 4-bit centroid indices (even value in low nibble, odd in high).
 * Rotation follows TheTom/llama-cpp-turboquant: R = D(s2) H / sqrt(128) D(s1),
 * inverse R^T = D(s1) H / sqrt(128) D(s2), H = 128-pt FWHT with exact scaling.
 * Centroid table is the published N(0, 1/128) 4-bit Lloyd-Max table. */
static const float q4t4_cent[16] = { -0.241529f, -0.182877f, -0.143016f, -0.111036f, -0.083292f, -0.058050f, -0.034299f, -0.011349f, 0.011349f, 0.034299f, 0.058050f, 0.083292f, 0.111036f, 0.143016f, 0.182877f, 0.241529f };
static const float q4t4_mid[15] = { -0.212203f, -0.162947f, -0.127026f, -0.097164f, -0.070671f, -0.046174f, -0.022824f, 0.000000f, 0.022824f, 0.046174f, 0.070671f, 0.097164f, 0.127026f, 0.162947f, 0.212203f };
/* Fixed +/-1 sign tables from TheTom/llama-cpp-turboquant (seed=42). */
static const float q4t4_fork_s1[128] = { -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f };
static const float q4t4_fork_s2[128] = { 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f };

static inline void q4kv_fwht128(float *x) {
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = 0; j < h; j++) {
                float a = x[i + j], b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
    const float inv = 0.08838834764831845f;
    for (int i = 0; i < 128; i++) x[i] *= inv;
}

void q4_kv_pack_turbo4(const float *src, uint8_t *dst, size_t n) {
    size_t blocks = n / 128u;
    for (size_t b = 0; b < blocks; b++) {
        const float *s = src + b * 128u;
        uint8_t *d = dst + b * 66u;
        double ss = 0.0;
        for (int i = 0; i < 128; i++) ss += (double)s[i] * (double)s[i];
        float norm = (float)sqrt(ss);
        if (!(norm > 0.0f) || !isfinite(norm)) { memset(d, 0, 66u); continue; }
        float tmp[128];
        for (int i = 0; i < 128; i++) tmp[i] = (s[i] / norm) * q4t4_fork_s1[i];
        q4kv_fwht128(tmp);
        for (int i = 0; i < 128; i++) tmp[i] *= q4t4_fork_s2[i];
        uint8_t idx[128];
        int cnt[16] = {0};
        for (int i = 0; i < 128; i++) {
            float y = tmp[i];
            int k = 0;
            while (k < 15 && y > q4t4_mid[k]) k++;
            idx[i] = (uint8_t)k;
            cnt[k]++;
        }
        double rs = 0.0;
        for (int k = 0; k < 16; k++) rs += (double)cnt[k] * (double)q4t4_cent[k] * (double)q4t4_cent[k];
        float rnorm = (float)sqrt(rs);
        uint16_t nh = f32_to_fp16(rnorm > 0.0f ? norm / rnorm : 0.0f);
        d[0] = (uint8_t)(nh & 0xffu);
        d[1] = (uint8_t)(nh >> 8);
        for (int j = 0; j < 64; j++)
            d[2 + j] = (uint8_t)((idx[2 * j] & 15u) | ((idx[2 * j + 1] & 15u) << 4));
    }
}

void q4_kv_unpack_turbo4(const uint8_t *src, float *dst, size_t n) {
    size_t blocks = n / 128u;
    for (size_t b = 0; b < blocks; b++) {
        const uint8_t *d = src + b * 66u;
        uint16_t nh = (uint16_t)d[0] | ((uint16_t)d[1] << 8);
        float norm = fp16_to_f32(nh);
        if (norm == 0.0f) { memset(dst + b * 128u, 0, 128u * sizeof(float)); continue; }
        float tmp[128];
        for (int j = 0; j < 64; j++) {
            uint8_t q = d[2 + j];
            tmp[2 * j] = q4t4_cent[q & 15u];
            tmp[2 * j + 1] = q4t4_cent[q >> 4];
        }
        for (int i = 0; i < 128; i++) tmp[i] *= q4t4_fork_s2[i];
        q4kv_fwht128(tmp);
        for (int i = 0; i < 128; i++)
            dst[b * 128u + (size_t)i] = norm * (tmp[i] * q4t4_fork_s1[i]);
    }
}

float q4_kv_dot_turbo4(const float *q, const uint8_t *src, size_t n) {
    float acc = 0.0f;
    size_t blocks = n / 128u;
    for (size_t b = 0; b < blocks; b++) {
        float tmp[128];
        q4_kv_unpack_turbo4(src + b * 66u, tmp, 128u);
        const float *qp = q + b * 128u;
        for (int i = 0; i < 128; i++) acc += qp[i] * tmp[i];
    }
    return acc;
}

void q4_kv_axpy_turbo4(float p, const uint8_t *src, float *acc, size_t n) {
    size_t blocks = n / 128u;
    for (size_t b = 0; b < blocks; b++) {
        float tmp[128];
        q4_kv_unpack_turbo4(src + b * 66u, tmp, 128u);
        float *ap = acc + b * 128u;
        for (int i = 0; i < 128; i++) ap[i] += p * tmp[i];
    }
}

static uint8_t *g_kq[Q4KV_MAX_SLOTS] = {0};
static uint8_t *g_vq[Q4KV_MAX_SLOTS] = {0};
static int g_kfmt[Q4KV_MAX_SLOTS] = {0};
static int g_vfmt[Q4KV_MAX_SLOTS] = {0};
static size_t g_kbytes[Q4KV_MAX_SLOTS] = {0};
static size_t g_vbytes[Q4KV_MAX_SLOTS] = {0};
static uint64_t g_kv_nslots = 0;
static uint64_t g_maxseq = 0;
static float *g_scores = NULL;
static float *g_fa_kf = NULL;
static float *g_fa_vf = NULL;

static int q4kv_verify_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("Q4_KV_VERIFY");
        on = (e && *e && *e != '0') ? 1 : 0;
    }
    return on;
}

static size_t q4kv_vec_bytes(int fmt, uint64_t n) {
    if (fmt == Q4KV_FMT_Q8_0) return (size_t)(n / 32u) * 34u;
    if (fmt == Q4KV_FMT_F32C) return (size_t)n * sizeof(float);
    if (fmt == Q4KV_FMT_TURBO4) return (size_t)(n / 128u) * 66u;
    return (size_t)(n / 32u) * 18u;
}

static int q4kv_fmt_for_slot(uint64_t slot, uint64_t nslots, int is_v) {
    const char *e = getenv("Q4_KV");
    if (!e || !*e) e = "q4_0";
    if (strcmp(e, "turbo4") == 0) return is_v ? Q4KV_FMT_TURBO4 : Q4KV_FMT_Q8_0;
    if (strcmp(e, "q8_0") == 0) return Q4KV_FMT_Q8_0;
    if (strcmp(e, "f32c") == 0) return Q4KV_FMT_F32C;
    if (strcmp(e, "mix_ends") == 0)
        return (slot == 0ULL || slot + 1ULL == nslots) ? Q4KV_FMT_Q8_0 : Q4KV_FMT_Q4_0;
    if (strcmp(e, "mix_even") == 0)
        return ((slot % 2ULL) == 0ULL) ? Q4KV_FMT_Q8_0 : Q4KV_FMT_Q4_0;
    return Q4KV_FMT_Q4_0;
}

void q4_kv_cache_init(uint64_t nslots, uint64_t maxseq) {
    if (nslots > Q4KV_MAX_SLOTS) nslots = Q4KV_MAX_SLOTS;
    for (uint64_t i = 0; i < g_kv_nslots; i++) { free(g_kq[i]); free(g_vq[i]); }
    free(g_scores);
    free(g_fa_kf);
    free(g_fa_vf);
    g_fa_kf = NULL;
    g_fa_vf = NULL;
    g_maxseq = maxseq;
    g_kv_nslots = nslots;
    for (uint64_t slot = 0; slot < Q4KV_MAX_SLOTS; slot++) {
        g_kq[slot] = NULL; g_vq[slot] = NULL;
        g_kfmt[slot] = 0; g_vfmt[slot] = 0;
        g_kbytes[slot] = 0; g_vbytes[slot] = 0;
    }
    for (uint64_t slot = 0; slot < nslots; slot++) {
        int kfmt = q4kv_fmt_for_slot(slot, nslots, 0);
        int vfmt = q4kv_fmt_for_slot(slot, nslots, 1);
        size_t kb = q4kv_vec_bytes(kfmt, 256u);
        size_t vb = q4kv_vec_bytes(vfmt, 256u);
        g_kfmt[slot] = kfmt; g_vfmt[slot] = vfmt;
        g_kbytes[slot] = kb; g_vbytes[slot] = vb;
        size_t ksz = (size_t)maxseq * 2u * kb;
        size_t vsz = (size_t)maxseq * 2u * vb;
        g_kq[slot] = (uint8_t *)calloc(ksz ? ksz : 1u, 1);
        g_vq[slot] = (uint8_t *)calloc(vsz ? vsz : 1u, 1);
        if ((kfmt == Q4KV_FMT_F32C || vfmt == Q4KV_FMT_F32C) && g_kq[slot] && g_vq[slot]) {
            memset(g_kq[slot], 0, ksz);
            memset(g_vq[slot], 0, vsz);
        }
    }
    g_scores = (float *)calloc(8u * (size_t)maxseq, sizeof(float));
    g_fa_kf = (float *)malloc((size_t)maxseq * 2u * 256u * sizeof(float));
    g_fa_vf = (float *)malloc((size_t)maxseq * 2u * 256u * sizeof(float));
}

static inline uint8_t *kv_ptr(int is_v, uint64_t slot, uint64_t kvh, uint64_t pos) {
    if (slot >= g_kv_nslots || slot >= Q4KV_MAX_SLOTS) return NULL;
    uint8_t *base = is_v ? g_vq[slot] : g_kq[slot];
    if (!base) return NULL;
    size_t vb = is_v ? g_vbytes[slot] : g_kbytes[slot];
    return base + ((size_t)kvh * (size_t)g_maxseq + (size_t)pos) * vb;
}

static void q4kv_pack_fmt(int fmt, const float *src, uint8_t *dst, size_t n) {
    if (fmt == Q4KV_FMT_Q4_0) q4_kv_pack_q4_0(src, dst, n);
    else if (fmt == Q4KV_FMT_Q8_0) q4_kv_pack_q8_0(src, dst, n);
    else if (fmt == Q4KV_FMT_TURBO4) q4_kv_pack_turbo4(src, dst, n);
    else memcpy(dst, src, n * sizeof(float));
}

static void q4kv_unpack_fmt(int fmt, const uint8_t *src, float *dst, size_t n) {
    if (fmt == Q4KV_FMT_Q4_0) q4_kv_unpack_q4_0(src, dst, n);
    else if (fmt == Q4KV_FMT_Q8_0) q4_kv_unpack_q8_0(src, dst, n);
    else if (fmt == Q4KV_FMT_TURBO4) q4_kv_unpack_turbo4(src, dst, n);
    else memcpy(dst, src, n * sizeof(float));
}

/* Scalar reference attention. Used on non-NEON hosts and by Q4_KV_VERIFY. */
void q4_kv_attn_full(uint64_t slot, uint64_t npos, const float *qn, size_t qnlen,
                     const float *gate, size_t gatelen, float *gated, size_t gatedlen);
#if defined(__aarch64__) || defined(__ARM_NEON) || defined(Q4_SIMD_NEON)
static void q4_kv_attn_full_neon(uint64_t slot, uint64_t npos, const float *qn, size_t qnlen,
                                 const float *gate, size_t gatelen, float *gated, size_t gatedlen);
#endif
extern void q4_parallel_rows_force_dyn(void (*fn)(void *, uint64_t), void *ctx, uint64_t rows);
typedef struct {
    uint64_t slot, start, B, Q, chunks;
    const float *qn_all, *gate_all;
    float *gated_all;
    int split_kvh;
    int use_kf;
    const float *kf, *vf;
} Q4FullBatchCtx;

static void q4_kv_attn_full_scalar(uint64_t slot, uint64_t npos, const float *qn, size_t qnlen,
                                   const float *gate, size_t gatelen, float *gated, size_t gatedlen) {
    (void)qnlen; (void)gatelen; (void)gatedlen;
    if (slot >= g_kv_nslots || !g_kq[slot] || !g_vq[slot] || !g_scores || npos == 0ULL) return;
    int kfmt = g_kfmt[slot], vfmt = g_vfmt[slot];
    float kv[256], vv[256];
    __attribute__((aligned(16))) float acc[8][256];
    for (uint64_t kvh = 0; kvh < 2ULL; kvh++) {
        uint64_t base_head = kvh * 8ULL;
        for (uint64_t j = 0; j < npos; j++) {
            const uint8_t *kp = kv_ptr(0, slot, kvh, j);
            if (!kp) continue;
            q4kv_unpack_fmt(kfmt, kp, kv, 256u);
            for (uint64_t h = 0; h < 8ULL; h++) {
                const float *qp = qn + (base_head + h) * 256ULL;
                float s = 0.0f;
                for (int d = 0; d < 256; d++) s += qp[d] * kv[d];
                g_scores[h * npos + j] = s * 0.0625f;
            }
        }
        for (uint64_t h = 0; h < 8ULL; h++) {
            float *sc = g_scores + h * npos;
            float mx = sc[0];
            for (uint64_t j = 1ULL; j < npos; j++) if (sc[j] > mx) mx = sc[j];
            float sum = 0.0f;
            for (uint64_t j = 0; j < npos; j++) {
                float ev = q4_expf(sc[j] - mx);
                sc[j] = ev; sum += ev;
            }
            float inv = 1.0f / sum;
            for (uint64_t j = 0; j < npos; j++) sc[j] *= inv;
        }
        memset(acc, 0, sizeof acc);
        for (uint64_t j = 0; j < npos; j++) {
            const uint8_t *vp = kv_ptr(1, slot, kvh, j);
            if (!vp) continue;
            q4kv_unpack_fmt(vfmt, vp, vv, 256u);
            for (uint64_t h = 0; h < 8ULL; h++) {
                float p = g_scores[h * npos + j];
                float *ap = acc[h];
                for (int d = 0; d < 256; d++) ap[d] += p * vv[d];
            }
        }
        for (uint64_t h = 0; h < 8ULL; h++) {
            uint64_t gh = base_head + h;
            const float *gp = gate + gh * 256ULL;
            float *op = gated + gh * 256ULL;
            for (int d = 0; d < 256; d++) {
                float sig = 1.0f / (1.0f + q4_expf(-gp[d]));
                op[d] = acc[h][d] * sig;
            }
        }
    }
}

static void q4_kv_full_chunk_row_scalar(void *vc, uint64_t row) {
    Q4FullBatchCtx *c = (Q4FullBatchCtx *)vc;
    uint64_t t0 = row * c->Q;
    uint64_t qcnt = c->B - t0;
    if (qcnt > c->Q) qcnt = c->Q;
    uint64_t npos_max = c->start + t0 + qcnt;
    int kfmt = g_kfmt[c->slot], vfmt = g_vfmt[c->slot];
    float *scores = (float *)malloc((size_t)qcnt * 16ULL * (size_t)npos_max * sizeof(float));
    float *acc = (float *)malloc((size_t)qcnt * 16ULL * 256ULL * sizeof(float));
    if (!scores || !acc) { free(scores); free(acc); return; }
    memset(acc, 0, (size_t)qcnt * 16ULL * 256ULL * sizeof(float));
    float kv[256], vv[256];
    for (uint64_t kvh = 0; kvh < 2ULL; kvh++) {
        uint64_t base_head = kvh * 8ULL;
        for (uint64_t j = 0; j < npos_max; j++) {
            const uint8_t *kp = kv_ptr(0, c->slot, kvh, j);
            if (!kp) continue;
            q4kv_unpack_fmt(kfmt, kp, kv, 256u);
            for (uint64_t q = 0; q < qcnt; ++q) {
                uint64_t npos_q = c->start + t0 + q + 1ULL;
                if (j >= npos_q) continue;
                const float *qbase = c->qn_all + (t0 + q) * 4096ULL + base_head * 256ULL;
                for (uint64_t h = 0; h < 8ULL; ++h) {
                    const float *qp = qbase + h * 256ULL;
                    float s = 0.0f;
                    for (int d = 0; d < 256; d++) s += qp[d] * kv[d];
                    scores[(q * 16ULL + base_head + h) * npos_max + j] = s * 0.0625f;
                }
            }
        }
        for (uint64_t q = 0; q < qcnt; ++q) {
            uint64_t npos_q = c->start + t0 + q + 1ULL;
            for (uint64_t h = 0; h < 8ULL; ++h) {
                float *sc = scores + (q * 16ULL + base_head + h) * npos_max;
                float mx = sc[0];
                for (uint64_t j = 1ULL; j < npos_q; j++) if (sc[j] > mx) mx = sc[j];
                float sum = 0.0f;
                for (uint64_t j = 0; j < npos_q; j++) {
                    float ev = q4_expf(sc[j] - mx);
                    sc[j] = ev; sum += ev;
                }
                float inv = 1.0f / sum;
                for (uint64_t j = 0; j < npos_q; j++) sc[j] *= inv;
            }
        }
        for (uint64_t j = 0; j < npos_max; j++) {
            const uint8_t *vp = kv_ptr(1, c->slot, kvh, j);
            if (!vp) continue;
            q4kv_unpack_fmt(vfmt, vp, vv, 256u);
            for (uint64_t q = 0; q < qcnt; ++q) {
                if (c->start + t0 + q + 1ULL <= j) continue;
                for (uint64_t h = 0; h < 8ULL; ++h) {
                    uint64_t gh = base_head + h;
                    float p = scores[(q * 16ULL + gh) * npos_max + j];
                    float *ap = acc + (q * 16ULL + gh) * 256ULL;
                    for (int d = 0; d < 256; d++) ap[d] += p * vv[d];
                }
            }
        }
        for (uint64_t q = 0; q < qcnt; ++q) {
            for (uint64_t h = 0; h < 8ULL; ++h) {
                uint64_t gh = base_head + h;
                const float *gp = c->gate_all + (t0 + q) * 4096ULL + gh * 256ULL;
                float *op = c->gated_all + (t0 + q) * 4096ULL + gh * 256ULL;
                const float *ap = acc + (q * 16ULL + gh) * 256ULL;
                for (int d = 0; d < 256; d++) {
                    float sig = 1.0f / (1.0f + q4_expf(-gp[d]));
                    op[d] = ap[d] * sig;
                }
            }
        }
    }
    free(scores);
    free(acc);
}

static void q4_kv_prefill_attn_all_scalar(uint64_t slot, uint64_t start, uint64_t B,
                                           const float *qn_all, size_t qnlen,
                                           const float *gate_all, size_t gatelen,
                                           float *gated_all, size_t gatedlen) {
    (void)qnlen; (void)gatelen; (void)gatedlen;
    if (slot >= g_kv_nslots || !g_kq[slot] || !g_vq[slot]) return;
    if (B == 0ULL) return;
    uint64_t tfa0 = q4kv_now_ns();
    int pf = q4kv_prof_on();
    uint64_t t0pf = pf ? q4kv_now_ns() : 0ULL;
    uint64_t Q = 4ULL;
    const char *ev = getenv("Q4_FULL_BATCH");
    if (ev && *ev) {
        long v = strtol(ev, NULL, 10);
        if (v <= 1) {
            for (uint64_t t = 0; t < B; ++t)
                q4_kv_attn_full_scalar(slot, start + t + 1ULL,
                                       qn_all + t * 4096ULL, 4096ULL,
                                       gate_all + t * 4096ULL, 4096ULL,
                                       gated_all + t * 4096ULL, 4096ULL);
            g_pref_full_attn_ns += q4kv_now_ns() - tfa0;
            return;
        }
        if (v > 8) v = 8;
        Q = (uint64_t)v;
    }
    Q4FullBatchCtx c;
    c.slot = slot; c.start = start; c.B = B; c.Q = Q;
    c.chunks = (B + Q - 1ULL) / Q;
    c.qn_all = qn_all; c.gate_all = gate_all; c.gated_all = gated_all;
    uint64_t bytes = 0ULL;
    for (uint64_t row = 0; row < c.chunks; ++row) {
        uint64_t qt0 = row * Q;
        uint64_t qcnt = B - qt0;
        if (qcnt > Q) qcnt = Q;
        uint64_t npos_max = start + qt0 + qcnt;
        bytes += npos_max * 8ULL * (uint64_t)(g_kbytes[slot] + g_vbytes[slot]);
    }
    q4_parallel_rows_force_dyn(q4_kv_full_chunk_row_scalar, &c, c.chunks);
    if (pf) {
        g_kv_read_bytes += bytes;
        q4_prof_add(10ULL, q4kv_now_ns() - t0pf);
    }
    g_pref_full_attn_ns += q4kv_now_ns() - tfa0;
}

#if defined(__aarch64__) || defined(__ARM_NEON) || defined(Q4_SIMD_NEON)
#define Q4KV_HAVE_NEON 1
#include <arm_neon.h>
#else
#define Q4KV_HAVE_NEON 0
#endif

#if Q4KV_HAVE_NEON
static inline void q4kv_deq16_regs(uint8x16_t zv, float32x4_t vd,
                                   float32x4_t *f0, float32x4_t *f1,
                                   float32x4_t *f2, float32x4_t *f3) {
    int16x8_t s0 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(zv))), vdupq_n_s16(8));
    int16x8_t s1 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(zv))), vdupq_n_s16(8));
    *f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))), vd);
    *f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd);
    *f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))), vd);
    *f3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd);
}

static inline void q4kv_deq16_q8_regs(int8x16_t qv, float32x4_t vd,
                                      float32x4_t *f0, float32x4_t *f1,
                                      float32x4_t *f2, float32x4_t *f3) {
    int16x8_t s0 = vmovl_s8(vget_low_s8(qv));
    int16x8_t s1 = vmovl_s8(vget_high_s8(qv));
    *f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))), vd);
    *f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s0))), vd);
    *f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))), vd);
    *f3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(s1))), vd);
}

static inline void q4kv_deq32_regs(const uint8_t *src, int fmt, float32x4_t f[8]) {
    if (fmt == Q4KV_FMT_F32C) {
        for (int k = 0; k < 8; k++) f[k] = vld1q_f32((const float *)src + k * 4);
        return;
    }
    uint16_t dh = (uint16_t)src[0] | ((uint16_t)src[1] << 8);
    float32x4_t vd = vdupq_n_f32(fp16_to_f32(dh));
    if (fmt == Q4KV_FMT_Q4_0) {
        uint8x16_t q = vld1q_u8(src + 2);
        uint8x16_t lo = vandq_u8(q, vdupq_n_u8(0x0f));
        uint8x16_t hi = vshrq_n_u8(q, 4);
        uint8x16x2_t z = vzipq_u8(lo, hi);
        q4kv_deq16_regs(z.val[0], vd, &f[0], &f[1], &f[2], &f[3]);
        q4kv_deq16_regs(z.val[1], vd, &f[4], &f[5], &f[6], &f[7]);
    } else {
        q4kv_deq16_q8_regs(vld1q_s8((const int8_t *)(src + 2)), vd, &f[0], &f[1], &f[2], &f[3]);
        q4kv_deq16_q8_regs(vld1q_s8((const int8_t *)(src + 18)), vd, &f[4], &f[5], &f[6], &f[7]);
    }
}

static inline void q4kv_axpy32_regs(float *ap, float32x4_t p, float32x4_t f[8]) {
    for (int i = 0; i < 8; i++)
        vst1q_f32(ap + i * 4, vfmaq_f32(vld1q_f32(ap + i * 4), f[i], p));
}

static inline void q4kv_fwht128_neon(float *x) {
    for (int h = 1; h < 4; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = 0; j < h; j++) {
                float a = x[i + j], b = x[i + j + h];
                x[i + j] = a + b; x[i + j + h] = a - b;
            }
    }
    for (int h = 4; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = 0; j < h; j += 4) {
                float32x4_t a = vld1q_f32(x + i + j);
                float32x4_t b = vld1q_f32(x + i + j + h);
                vst1q_f32(x + i + j, vaddq_f32(a, b));
                vst1q_f32(x + i + j + h, vsubq_f32(a, b));
            }
        }
    }
    const float inv = 0.08838834764831845f;
    float32x4_t vi = vdupq_n_f32(inv);
    for (int i = 0; i < 128; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vi));
}

static inline void q4kv_turbo4_deq128_neon(const uint8_t *src, float *dst) {
    const uint8_t *d = src;
    uint16_t nh = (uint16_t)d[0] | ((uint16_t)d[1] << 8);
    float norm = fp16_to_f32(nh);
    if (norm == 0.0f) { memset(dst, 0, 128u * sizeof(float)); return; }
    float tmp[128];
    for (int j = 0; j < 64; j++) {
        uint8_t q = d[2 + j];
        tmp[2 * j] = q4t4_cent[q & 15u];
        tmp[2 * j + 1] = q4t4_cent[q >> 4];
    }
    for (int i = 0; i < 128; i++) tmp[i] *= q4t4_fork_s2[i];
    q4kv_fwht128_neon(tmp);
    float32x4_t vn = vdupq_n_f32(norm);
    for (int i = 0; i < 128; i += 4)
        vst1q_f32(dst + i, vmulq_f32(vn, vmulq_f32(vld1q_f32(tmp + i), vld1q_f32(q4t4_fork_s1 + i))));
}

static inline void q4kv_axpy_turbo4_regs(float *ap, float32x4_t p, const float *v) {
    for (int i = 0; i < 256; i += 4)
        vst1q_f32(ap + i, vfmaq_f32(vld1q_f32(ap + i), vld1q_f32(v + i), p));
}

static int q4_fa_flag(const char *name, int def) {
    const char *e = getenv(name);
    if (!e || !*e) return def;
    return *e != '0';
}

static __thread float *g_fa_tls_scores = NULL;
static __thread size_t g_fa_tls_scores_cap = 0;
static __thread float *g_fa_tls_acc = NULL;

static void q4_kv_full_chunk_row_neon(void *vc, uint64_t row) {
    Q4FullBatchCtx *c = (Q4FullBatchCtx *)vc;
    uint64_t chunk = c->split_kvh ? (row >> 1) : row;
    uint64_t kvh_first = c->split_kvh ? (row & 1ULL) : 0ULL;
    uint64_t kvh_end = c->split_kvh ? (kvh_first + 1ULL) : 2ULL;
    uint64_t t0 = chunk * c->Q;
    uint64_t qcnt = c->B - t0;
    if (qcnt > c->Q) qcnt = c->Q;
    uint64_t npos_max = c->start + t0 + qcnt;
    int kfmt = g_kfmt[c->slot], vfmt = g_vfmt[c->slot];
    size_t kbpb = kfmt == Q4KV_FMT_Q8_0 ? 34u : (kfmt == Q4KV_FMT_F32C ? 128u : 18u);
    size_t vbpb = vfmt == Q4KV_FMT_Q8_0 ? 34u : (vfmt == Q4KV_FMT_F32C ? 128u : 18u);
    size_t sc_need = (size_t)qcnt * 8ULL * (size_t)npos_max;
    if (sc_need > g_fa_tls_scores_cap) {
        float *p = (float *)realloc(g_fa_tls_scores, sc_need * sizeof(float));
        if (!p) return;
        g_fa_tls_scores = p; g_fa_tls_scores_cap = sc_need;
    }
    if (!g_fa_tls_acc) {
        g_fa_tls_acc = (float *)malloc(4ULL * 8ULL * 256ULL * sizeof(float));
        if (!g_fa_tls_acc) return;
    }
    float *scores = g_fa_tls_scores;
    float *acc = g_fa_tls_acc;
    static int cached_fs = -1, cached_fso = -1;
    if (cached_fs < 0) cached_fs = q4_fa_flag("Q4_FA_SCORE_REPACK", 1);
    if (cached_fso < 0) cached_fso = q4_fa_flag("Q4_FA_SOFT_FUSE", 1);
    int fast_score = cached_fs && qcnt == 4ULL;
    int fast_soft = cached_fso;
    float mx[4 * 8];
    float inv[4 * 8];
    int pf = q4kv_prof_on();
    uint64_t ph[4] = {0, 0, 0, 0};
    for (uint64_t kvh = kvh_first; kvh < kvh_end; kvh++) {
        uint64_t base_head = kvh * 8ULL;
        memset(acc, 0, (size_t)qcnt * 8ULL * 256ULL * sizeof(float));
        if (fast_soft)
            for (uint64_t qi = 0; qi < 32ULL; ++qi) mx[qi] = -3.402823466e+38f;
        uint64_t tp0 = pf ? q4kv_now_ns() : 0ULL;
        if (fast_score && c->use_kf) {
            for (uint64_t j = 0; j < npos_max; j += 2ULL) {
                const float *kf0 = c->kf + ((size_t)kvh * (size_t)g_maxseq + (size_t)j) * 256ULL;
                int has1 = (j + 1ULL < npos_max);
                const float *kf1 = has1 ? (c->kf + ((size_t)kvh * (size_t)g_maxseq + (size_t)j + 1ULL) * 256ULL) : kf0;
                for (uint64_t ht = 0; ht < 8ULL; ht += 2ULL) {
                    float32x4_t ac0[4][2], ac1[4][2];
                    for (int q = 0; q < 4; q++)
                        for (int hh = 0; hh < 2; hh++) {
                            ac0[q][hh] = vdupq_n_f32(0.0f);
                            ac1[q][hh] = vdupq_n_f32(0.0f);
                        }
                    for (int b = 0; b < 8; b++) {
                        for (int half = 0; half < 2; half++) {
                            float32x4_t f0[4], f1[4];
                            const float *fp0 = kf0 + (size_t)b * 32u + (size_t)half * 16u;
                            const float *fp1 = kf1 + (size_t)b * 32u + (size_t)half * 16u;
                            for (int i = 0; i < 4; i++) {
                                f0[i] = vld1q_f32(fp0 + i * 4);
                                f1[i] = vld1q_f32(fp1 + i * 4);
                            }
                            int base = b * 32 + half * 16;
                            #pragma clang loop unroll(full)
                            for (int k = 0; k < 4; k++) {
                                #pragma clang loop unroll(full)
                                for (int q = 0; q < 4; q++) {
                                    const float *qbase = c->qn_all + (t0 + (uint64_t)q) * 4096ULL + base_head * 256ULL;
                                    #pragma clang loop unroll(full)
                                    for (int hh = 0; hh < 2; hh++) {
                                        const float *qp = qbase + (ht + (uint64_t)hh) * 256ULL + base + k * 4;
                                        float32x4_t qv = vld1q_f32(qp);
                                        ac0[q][hh] = vfmaq_f32(ac0[q][hh], qv, f0[k]);
                                        ac1[q][hh] = vfmaq_f32(ac1[q][hh], qv, f1[k]);
                                    }
                                }
                            }
                        }
                    }
                    for (uint64_t q = 0; q < 4ULL; ++q) {
                        uint64_t npos_q = c->start + t0 + q + 1ULL;
                        for (uint64_t hh = 0; hh < 2ULL; ++hh) {
                            uint64_t h = ht + hh;
                            if (j < npos_q) {
                                float sv = vaddvq_f32(ac0[q][hh]) * 0.0625f;
                                scores[(q * 8ULL + h) * npos_max + j] = sv;
                                if (fast_soft && sv > mx[q * 8ULL + h]) mx[q * 8ULL + h] = sv;
                            }
                            if (has1 && j + 1ULL < npos_q) {
                                float sv = vaddvq_f32(ac1[q][hh]) * 0.0625f;
                                scores[(q * 8ULL + h) * npos_max + j + 1ULL] = sv;
                                if (fast_soft && sv > mx[q * 8ULL + h]) mx[q * 8ULL + h] = sv;
                            }
                        }
                    }
                }
            }
        } else if (fast_score) {
            for (uint64_t j = 0; j < npos_max; j++) {
                const uint8_t *kp = c->use_kf ? NULL : kv_ptr(0, c->slot, kvh, j);
                const float *kfbase = c->use_kf ? (c->kf + ((size_t)kvh * (size_t)g_maxseq + (size_t)j) * 256ULL) : NULL;
                if (!c->use_kf && !kp) continue;
                for (uint64_t ht = 0; ht < 8ULL; ht += 4ULL) {
                    float32x4_t ac[4][4];
                    for (int q = 0; q < 4; q++)
                        for (int hh = 0; hh < 4; hh++) ac[q][hh] = vdupq_n_f32(0.0f);
                    for (int b = 0; b < 8; b++) {
                        float32x4_t f[8];
                        if (c->use_kf) {
                            const float *fp = kfbase + (size_t)b * 32u;
                            for (int i = 0; i < 8; i++) f[i] = vld1q_f32(fp + i * 4);
                        } else {
                            q4kv_deq32_regs(kp + (size_t)b * kbpb, kfmt, f);
                        }
                        int base = b * 32;
                        #pragma clang loop unroll(full)
                        for (int q = 0; q < 4; q++) {
                            const float *qbase = c->qn_all + (t0 + (uint64_t)q) * 4096ULL + base_head * 256ULL;
                            #pragma clang loop unroll(full)
                            for (int hh = 0; hh < 4; hh++) {
                                const float *qp = qbase + (ht + (uint64_t)hh) * 256ULL + base;
                                float32x4_t a = ac[q][hh];
                                #pragma clang loop unroll(full)
                                for (int k = 0; k < 8; k++)
                                    a = vfmaq_f32(a, vld1q_f32(qp + k * 4), f[k]);
                                ac[q][hh] = a;
                            }
                        }
                    }
                    for (uint64_t q = 0; q < 4ULL; ++q) {
                        uint64_t npos_q = c->start + t0 + q + 1ULL;
                        if (j >= npos_q) continue;
                        for (uint64_t hh = 0; hh < 4ULL; ++hh) {
                            uint64_t h = ht + hh;
                            float sv = vaddvq_f32(ac[q][hh]) * 0.0625f;
                            scores[(q * 8ULL + h) * npos_max + j] = sv;
                            if (fast_soft && sv > mx[q * 8ULL + h]) mx[q * 8ULL + h] = sv;
                        }
                    }
                }
            }
        } else {
            for (uint64_t j = 0; j < npos_max; j++) {
                const uint8_t *kp = c->use_kf ? NULL : kv_ptr(0, c->slot, kvh, j);
                const float *kfbase = c->use_kf ? (c->kf + ((size_t)kvh * (size_t)g_maxseq + (size_t)j) * 256ULL) : NULL;
                if (!c->use_kf && !kp) continue;
                float32x4_t ak[8 * 8];
                for (uint64_t q = 0; q < qcnt; ++q)
                    for (uint64_t h = 0; h < 8ULL; ++h) ak[q * 8 + h] = vdupq_n_f32(0.0f);
                for (int b = 0; b < 8; b++) {
                    float32x4_t f[8];
                    if (c->use_kf) {
                        const float *fp = kfbase + (size_t)b * 32u;
                        for (int i = 0; i < 8; i++) f[i] = vld1q_f32(fp + i * 4);
                    } else {
                        q4kv_deq32_regs(kp + (size_t)b * kbpb, kfmt, f);
                    }
                    int base = b * 32;
                    for (uint64_t q = 0; q < qcnt; ++q) {
                        const float *qbase = c->qn_all + (t0 + q) * 4096ULL + base_head * 256ULL;
                        for (uint64_t h = 0; h < 8ULL; ++h) {
                            const float *qp = qbase + h * 256ULL + base;
                            float32x4_t a = ak[q * 8 + h];
                            for (int k = 0; k < 8; k++)
                                a = vfmaq_f32(a, vld1q_f32(qp + k * 4), f[k]);
                            ak[q * 8 + h] = a;
                        }
                    }
                }
                for (uint64_t q = 0; q < qcnt; ++q) {
                    uint64_t npos_q = c->start + t0 + q + 1ULL;
                    if (j >= npos_q) continue;
                    for (uint64_t h = 0; h < 8ULL; ++h) {
                        float sv = vaddvq_f32(ak[q * 8 + h]) * 0.0625f;
                        scores[(q * 8ULL + h) * npos_max + j] = sv;
                        if (fast_soft && sv > mx[q * 8ULL + h]) mx[q * 8ULL + h] = sv;
                    }
                }
            }
        }
        uint64_t tp1 = pf ? q4kv_now_ns() : 0ULL;
        if (pf) ph[0] += tp1 - tp0;
        for (uint64_t q = 0; q < qcnt; ++q) {
            uint64_t npos_q = c->start + t0 + q + 1ULL;
            for (uint64_t h = 0; h < 8ULL; ++h) {
                float *sc = scores + (q * 8ULL + h) * npos_max;
                if (fast_soft) {
                    float mxv = mx[q * 8ULL + h];
                    float sum = 0.0f;
                    for (uint64_t j = 0; j < npos_q; j++) {
                        float ev = q4_expf(sc[j] - mxv);
                        sc[j] = ev; sum += ev;
                    }
                    inv[q * 8ULL + h] = 1.0f / sum;
                } else {
                    float mxv = sc[0];
                    for (uint64_t j = 1ULL; j < npos_q; j++) if (sc[j] > mxv) mxv = sc[j];
                    float sum = 0.0f;
                    for (uint64_t j = 0; j < npos_q; j++) {
                        float ev = q4_expf(sc[j] - mxv);
                        sc[j] = ev; sum += ev;
                    }
                    float iv = 1.0f / sum;
                    for (uint64_t j = 0; j < npos_q; j++) sc[j] *= iv;
                }
            }
        }
        uint64_t tp2 = pf ? q4kv_now_ns() : 0ULL;
        if (pf) ph[1] += tp2 - tp1;
        for (uint64_t j = 0; j < npos_max;) {
            if (vfmt == Q4KV_FMT_TURBO4) {
                const uint8_t *vp = kv_ptr(1, c->slot, kvh, j);
                if (!vp) { j++; continue; }
                float32x4_t pv[8 * 8];
                uint64_t qvalid = 0;
                for (uint64_t q = 0; q < qcnt; ++q) {
                    uint64_t npos_q = c->start + t0 + q + 1ULL;
                    if (j >= npos_q) continue;
                    qvalid++;
                    for (uint64_t h = 0; h < 8ULL; ++h) {
                        float p = scores[(q * 8ULL + h) * npos_max + j];
                        if (fast_soft) p = p * inv[q * 8ULL + h];
                        pv[q * 8 + h] = vdupq_n_f32(p);
                    }
                }
                if (qvalid) {
                    float vtmp[256];
                    q4kv_turbo4_deq128_neon(vp, vtmp);
                    q4kv_turbo4_deq128_neon(vp + 66u, vtmp + 128);
                    for (uint64_t q = 0; q < qcnt; ++q) {
                        if (c->start + t0 + q + 1ULL <= j) continue;
                        for (uint64_t h = 0; h < 8ULL; ++h) {
                            float *ap = acc + (q * 8ULL + h) * 256ULL;
                            q4kv_axpy_turbo4_regs(ap, pv[q * 8 + h], vtmp);
                        }
                    }
                }
                j++;
                continue;
            }
            const uint8_t *vp0 = c->use_kf ? NULL : kv_ptr(1, c->slot, kvh, j);
            const uint8_t *vp1 = c->use_kf ? NULL : ((j + 1ULL < npos_max) ? kv_ptr(1, c->slot, kvh, j + 1ULL) : NULL);
            const float *vf0 = c->use_kf ? (c->vf + ((size_t)kvh * (size_t)g_maxseq + (size_t)j) * 256ULL) : NULL;
            const float *vf1 = c->use_kf ? ((j + 1ULL < npos_max) ? (c->vf + ((size_t)kvh * (size_t)g_maxseq + (size_t)j + 1ULL) * 256ULL) : NULL) : NULL;
            if (!c->use_kf && !vp0) { j++; continue; }
            uint64_t pair = c->use_kf ? (vf1 ? 2ULL : 1ULL) : (vp1 ? 2ULL : 1ULL);
            float p0[4][8], p1[4][8];
            uint64_t qvalid = 0;
            for (uint64_t q = 0; q < qcnt; ++q) {
                uint64_t npos_q = c->start + t0 + q + 1ULL;
                int v0 = j < npos_q;
                int v1 = pair == 2ULL && j + 1ULL < npos_q;
                if (v0 || v1) qvalid++;
                for (uint64_t h = 0; h < 8ULL; ++h) {
                    uint64_t idx = (q * 8ULL + h) * npos_max;
                    float s0 = v0 ? scores[idx + j] : 0.0f;
                    float s1 = v1 ? scores[idx + j + 1ULL] : 0.0f;
                    if (fast_soft) {
                        float iv = inv[q * 8ULL + h];
                        s0 *= iv; s1 *= iv;
                    }
                    p0[q][h] = s0;
                    p1[q][h] = s1;
                }
            }
            if (!qvalid) { j += pair; continue; }
            for (int b = 0; b < 8; b++) {
                float32x4_t f0[8], f1[8];
                if (c->use_kf) {
                    const float *fp0 = vf0 + (size_t)b * 32u;
                    for (int i = 0; i < 8; i++) f0[i] = vld1q_f32(fp0 + i * 4);
                    if (pair == 2ULL) {
                        const float *fp1 = vf1 + (size_t)b * 32u;
                        for (int i = 0; i < 8; i++) f1[i] = vld1q_f32(fp1 + i * 4);
                    }
                } else {
                    q4kv_deq32_regs(vp0 + (size_t)b * vbpb, vfmt, f0);
                    if (pair == 2ULL) q4kv_deq32_regs(vp1 + (size_t)b * vbpb, vfmt, f1);
                }
                int off = b * 32;
                for (uint64_t q = 0; q < qcnt; ++q) {
                    int v0 = j < c->start + t0 + q + 1ULL;
                    int v1 = pair == 2ULL && j + 1ULL < c->start + t0 + q + 1ULL;
                    if (!v0 && !v1) continue;
                    for (uint64_t h = 0; h < 8ULL; ++h) {
                        float *ap = acc + (q * 8ULL + h) * 256ULL + off;
                        float32x4_t vd0 = vdupq_n_f32(p0[q][h]);
                        float32x4_t vd1 = vdupq_n_f32(pair == 2ULL ? p1[q][h] : 0.0f);
                        for (int i = 0; i < 8; i++) {
                            float32x4_t a = vfmaq_f32(vld1q_f32(ap + i * 4), f0[i], vd0);
                            if (pair == 2ULL) a = vfmaq_f32(a, f1[i], vd1);
                            vst1q_f32(ap + i * 4, a);
                        }
                    }
                }
            }
            j += pair;
        }
        uint64_t tp3 = pf ? q4kv_now_ns() : 0ULL;
        if (pf) ph[2] += tp3 - tp2;
        for (uint64_t q = 0; q < qcnt; ++q) {
            for (uint64_t h = 0; h < 8ULL; ++h) {
                uint64_t gh = base_head + h;
                const float *gp = c->gate_all + (t0 + q) * 4096ULL + gh * 256ULL;
                float *op = c->gated_all + (t0 + q) * 4096ULL + gh * 256ULL;
                const float *ap = acc + (q * 8ULL + h) * 256ULL;
                for (int d = 0; d < 256; d++) {
                    float sig = 1.0f / (1.0f + q4_expf(-gp[d]));
                    op[d] = ap[d] * sig;
                }
            }
        }
        if (pf) ph[3] += q4kv_now_ns() - tp3;
    }
    if (pf) for (int i = 0; i < 4; ++i) __atomic_fetch_add(&g_fa_phase_ns[i], ph[i], __ATOMIC_RELAXED);
}

static void q4_kv_prefill_attn_all_neon(uint64_t slot, uint64_t start, uint64_t B,
                                        const float *qn_all, size_t qnlen,
                                        const float *gate_all, size_t gatelen,
                                        float *gated_all, size_t gatedlen) {
    (void)qnlen; (void)gatelen; (void)gatedlen;
    if (slot >= g_kv_nslots || !g_kq[slot] || !g_vq[slot]) return;
    if (B == 0ULL) return;
    uint64_t tfa0 = q4kv_now_ns();
    int pf = q4kv_prof_on();
    uint64_t t0pf = pf ? q4kv_now_ns() : 0ULL;
    uint64_t Q = 4ULL;
    const char *ev = getenv("Q4_FULL_BATCH");
    if (ev && *ev) {
        long v = strtol(ev, NULL, 10);
        if (v <= 1) {
            for (uint64_t t = 0; t < B; ++t)
                q4_kv_attn_full_neon(slot, start + t + 1ULL,
                                     qn_all + t * 4096ULL, 4096ULL,
                                     gate_all + t * 4096ULL, 4096ULL,
                                     gated_all + t * 4096ULL, 4096ULL);
            g_pref_full_attn_ns += q4kv_now_ns() - tfa0;
            return;
        }
        if (v > 8) v = 8;
        Q = (uint64_t)v;
    }
    Q4FullBatchCtx c;
    c.slot = slot; c.start = start; c.B = B; c.Q = Q;
    c.chunks = (B + Q - 1ULL) / Q;
    c.qn_all = qn_all; c.gate_all = gate_all; c.gated_all = gated_all;
    c.split_kvh = q4_fa_flag("Q4_FA_SPLIT_KVH", 1);
    c.use_kf = 0;
    c.kf = NULL; c.vf = NULL;
    if (g_kfmt[slot] == Q4KV_FMT_Q8_0 && g_vfmt[slot] == Q4KV_FMT_Q8_0 && g_fa_kf && g_fa_vf) {
        uint64_t nd = start + B;
        if (nd > g_maxseq) nd = g_maxseq;
        size_t kb = g_kbytes[slot] / 8u, vb = g_vbytes[slot] / 8u;
        for (uint64_t kvh = 0; kvh < 2ULL; kvh++) {
            for (uint64_t pos = 0; pos < nd; pos++) {
                const uint8_t *kp = kv_ptr(0, slot, kvh, pos);
                const uint8_t *vp = kv_ptr(1, slot, kvh, pos);
                if (!kp || !vp) continue;
                float *kd = g_fa_kf + ((size_t)kvh * (size_t)g_maxseq + (size_t)pos) * 256ULL;
                float *vd = g_fa_vf + ((size_t)kvh * (size_t)g_maxseq + (size_t)pos) * 256ULL;
                for (int b = 0; b < 8; b++) {
                    float32x4_t f[8];
                    q4kv_deq32_regs(kp + (size_t)b * kb, Q4KV_FMT_Q8_0, f);
                    for (int i = 0; i < 8; i++) vst1q_f32(kd + b * 32 + i * 4, f[i]);
                    q4kv_deq32_regs(vp + (size_t)b * vb, Q4KV_FMT_Q8_0, f);
                    for (int i = 0; i < 8; i++) vst1q_f32(vd + b * 32 + i * 4, f[i]);
                }
            }
        }
        c.use_kf = 1;
        c.kf = g_fa_kf; c.vf = g_fa_vf;
    }
    uint64_t bytes = 0ULL;
    for (uint64_t row = 0; row < c.chunks; ++row) {
        uint64_t qt0 = row * Q;
        uint64_t qcnt = B - qt0;
        if (qcnt > Q) qcnt = Q;
        uint64_t npos_max = start + qt0 + qcnt;
        bytes += npos_max * 8ULL * (uint64_t)(g_kbytes[slot] + g_vbytes[slot]);
    }
    uint64_t nrows = c.split_kvh ? (c.chunks * 2ULL) : c.chunks;
    q4_parallel_rows_force_dyn(q4_kv_full_chunk_row_neon, &c, nrows);
    if (pf) {
        g_kv_read_bytes += bytes;
        q4_prof_add(10ULL, q4kv_now_ns() - t0pf);
    }
    g_pref_full_attn_ns += q4kv_now_ns() - tfa0;
}

static void q4_kv_attn_full_neon(uint64_t slot, uint64_t npos, const float *qn, size_t qnlen,
                                 const float *gate, size_t gatelen, float *gated, size_t gatedlen) {
    (void)qnlen; (void)gatelen; (void)gatedlen;
    if (slot >= g_kv_nslots || !g_kq[slot] || !g_vq[slot] || !g_scores || npos == 0ULL) return;
    uint64_t tfa0 = q4kv_now_ns();
    int pf = q4kv_prof_on();
    uint64_t bytes = 0ULL;
    int kfmt = g_kfmt[slot], vfmt = g_vfmt[slot];
    size_t kbpb = kfmt == Q4KV_FMT_Q8_0 ? 34u : (kfmt == Q4KV_FMT_F32C ? 128u : 18u);
    size_t vbpb = vfmt == Q4KV_FMT_Q8_0 ? 34u : (vfmt == Q4KV_FMT_F32C ? 128u : 18u);
    for (uint64_t kvh = 0; kvh < 2ULL; kvh++) {
        uint64_t base_head = kvh * 8ULL;
        const float *qbase = qn + base_head * 256ULL;
        const float *qp0 = qbase + 0 * 256ULL;
        const float *qp1 = qbase + 1 * 256ULL;
        const float *qp2 = qbase + 2 * 256ULL;
        const float *qp3 = qbase + 3 * 256ULL;
        const float *qp4 = qbase + 4 * 256ULL;
        const float *qp5 = qbase + 5 * 256ULL;
        const float *qp6 = qbase + 6 * 256ULL;
        const float *qp7 = qbase + 7 * 256ULL;
        uint64_t t0 = pf ? q4kv_now_ns() : 0ULL;
        for (uint64_t j = 0; j < npos; j++) {
            const uint8_t *kp = kv_ptr(0, slot, kvh, j);
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
            float32x4_t a4 = a0, a5 = a0, a6 = a0, a7 = a0;
            for (int b = 0; b < 8; b++) {
                float32x4_t f[8];
                q4kv_deq32_regs(kp + (size_t)b * kbpb, kfmt, f);
                int base = b * 32;
                for (int k = 0; k < 8; k++) {
                    int off = base + k * 4;
                    a0 = vfmaq_f32(a0, vld1q_f32(qp0 + off), f[k]);
                    a1 = vfmaq_f32(a1, vld1q_f32(qp1 + off), f[k]);
                    a2 = vfmaq_f32(a2, vld1q_f32(qp2 + off), f[k]);
                    a3 = vfmaq_f32(a3, vld1q_f32(qp3 + off), f[k]);
                    a4 = vfmaq_f32(a4, vld1q_f32(qp4 + off), f[k]);
                    a5 = vfmaq_f32(a5, vld1q_f32(qp5 + off), f[k]);
                    a6 = vfmaq_f32(a6, vld1q_f32(qp6 + off), f[k]);
                    a7 = vfmaq_f32(a7, vld1q_f32(qp7 + off), f[k]);
                }
            }
            g_scores[0 * npos + j] = vaddvq_f32(a0) * 0.0625f;
            g_scores[1 * npos + j] = vaddvq_f32(a1) * 0.0625f;
            g_scores[2 * npos + j] = vaddvq_f32(a2) * 0.0625f;
            g_scores[3 * npos + j] = vaddvq_f32(a3) * 0.0625f;
            g_scores[4 * npos + j] = vaddvq_f32(a4) * 0.0625f;
            g_scores[5 * npos + j] = vaddvq_f32(a5) * 0.0625f;
            g_scores[6 * npos + j] = vaddvq_f32(a6) * 0.0625f;
            g_scores[7 * npos + j] = vaddvq_f32(a7) * 0.0625f;
        }
        bytes += npos * 8ULL * (uint64_t)g_kbytes[slot];
        uint64_t t1 = pf ? q4kv_now_ns() : 0ULL;
        for (uint64_t h = 0; h < 8ULL; h++) {
            float *sc = g_scores + h * npos;
            float mx = sc[0];
            for (uint64_t j = 1ULL; j < npos; j++) if (sc[j] > mx) mx = sc[j];
            float sum = 0.0f;
            for (uint64_t j = 0; j < npos; j++) {
                float ev = q4_expf(sc[j] - mx);
                sc[j] = ev; sum += ev;
            }
            float inv = 1.0f / sum;
            for (uint64_t j = 0; j < npos; j++) sc[j] *= inv;
        }
        uint64_t t2 = pf ? q4kv_now_ns() : 0ULL;
        __attribute__((aligned(16))) float acc[8][256];
        memset(acc, 0, sizeof acc);
        for (uint64_t j = 0; j < npos; j++) {
            const uint8_t *vp = kv_ptr(1, slot, kvh, j);
            float32x4_t p0 = vdupq_n_f32(g_scores[0 * npos + j]);
            float32x4_t p1 = vdupq_n_f32(g_scores[1 * npos + j]);
            float32x4_t p2 = vdupq_n_f32(g_scores[2 * npos + j]);
            float32x4_t p3 = vdupq_n_f32(g_scores[3 * npos + j]);
            float32x4_t p4 = vdupq_n_f32(g_scores[4 * npos + j]);
            float32x4_t p5 = vdupq_n_f32(g_scores[5 * npos + j]);
            float32x4_t p6 = vdupq_n_f32(g_scores[6 * npos + j]);
            float32x4_t p7 = vdupq_n_f32(g_scores[7 * npos + j]);
            if (vfmt == Q4KV_FMT_TURBO4) {
                float vtmp[256];
                q4kv_turbo4_deq128_neon(vp, vtmp);
                q4kv_turbo4_deq128_neon(vp + 66u, vtmp + 128);
                q4kv_axpy_turbo4_regs(acc[0], p0, vtmp);
                q4kv_axpy_turbo4_regs(acc[1], p1, vtmp);
                q4kv_axpy_turbo4_regs(acc[2], p2, vtmp);
                q4kv_axpy_turbo4_regs(acc[3], p3, vtmp);
                q4kv_axpy_turbo4_regs(acc[4], p4, vtmp);
                q4kv_axpy_turbo4_regs(acc[5], p5, vtmp);
                q4kv_axpy_turbo4_regs(acc[6], p6, vtmp);
                q4kv_axpy_turbo4_regs(acc[7], p7, vtmp);
            } else {
                for (int b = 0; b < 8; b++) {
                    float32x4_t f[8];
                    q4kv_deq32_regs(vp + (size_t)b * vbpb, vfmt, f);
                    int off = b * 32;
                    q4kv_axpy32_regs(acc[0] + off, p0, f);
                    q4kv_axpy32_regs(acc[1] + off, p1, f);
                    q4kv_axpy32_regs(acc[2] + off, p2, f);
                    q4kv_axpy32_regs(acc[3] + off, p3, f);
                    q4kv_axpy32_regs(acc[4] + off, p4, f);
                    q4kv_axpy32_regs(acc[5] + off, p5, f);
                    q4kv_axpy32_regs(acc[6] + off, p6, f);
                    q4kv_axpy32_regs(acc[7] + off, p7, f);
                }
            }
        }
        bytes += npos * 8ULL * (uint64_t)g_vbytes[slot];
        for (uint64_t h = 0; h < 8ULL; h++) {
            uint64_t gh = base_head + h;
            const float *gp = gate + gh * 256ULL;
            float *op = gated + gh * 256ULL;
            for (int d = 0; d < 256; d++) {
                float sig = 1.0f / (1.0f + q4_expf(-gp[d]));
                op[d] = acc[h][d] * sig;
            }
        }
        uint64_t t3 = pf ? q4kv_now_ns() : 0ULL;
        if (pf) {
            q4_prof_add(10ULL, t1 - t0);
            q4_prof_add(11ULL, t2 - t1);
            q4_prof_add(12ULL, t3 - t2);
        }
    }
    if (pf) g_kv_read_bytes += bytes;
    g_pref_full_attn_ns += q4kv_now_ns() - tfa0;
}
#endif

static void q4kv_verify_compare(const char *tag, uint64_t slot, uint64_t a, uint64_t b,
                                const float *ref, const float *got, size_t n) {
    float maxd = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(ref[i] - got[i]);
        if (d > maxd) maxd = d;
    }
    static int calls = 0;
    if (calls < 8 || maxd > 1e-3f) {
        fprintf(stderr, "[kv verify] %s slot=%llu a=%llu b=%llu n=%zu maxabs=%.6g\n",
                tag, (unsigned long long)slot, (unsigned long long)a,
                (unsigned long long)b, n, maxd);
    }
    calls++;
}

extern int q4_fullattn_npu_run(const float *Q, const float *K, const float *V, float *O, uint64_t B);

static int q4_fa_npu_env_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("Q4_FULL_ATTN_NPU");
        on = (e && strcmp(e, "1") == 0) ? 1 : 0;
    }
    return on;
}

typedef struct {
    const float *pre;
    const float *gate;
    float *gated;
} Q4FaGateCtx;

static void q4_fa_gate_row(void *vc, uint64_t row) {
    Q4FaGateCtx *c = (Q4FaGateCtx *)vc;
    uint64_t t = row / 16u;
    uint64_t h = row % 16u;
    uint64_t off = t * 4096u + h * 256u;
    const float *pp = c->pre + off;
    const float *gp = c->gate + off;
    float *op = c->gated + off;
    for (uint64_t d = 0; d < 256u; ++d) {
        float sig = 1.0f / (1.0f + q4_expf(-gp[d]));
        op[d] = pp[d] * sig;
    }
}

static int q4_kv_prefill_attn_npu(uint64_t slot, uint64_t start, uint64_t B,
                                  const float *qn_all, const float *gate_all,
                                  float *gated_all) {
    if (start != 0u || B == 0u || B > 1024u) return 0;
    if (slot >= Q4KV_MAX_SLOTS || !g_kq[slot] || !g_vq[slot]) return 0;
    size_t kn = (size_t)B * 512u;
    size_t on = (size_t)B * 4096u;
    float *K = (float *)malloc(kn * sizeof(float));
    float *V = (float *)malloc(kn * sizeof(float));
    float *O = (float *)malloc(on * sizeof(float));
    if (!K || !V || !O) { free(K); free(V); free(O); return 0; }
    int pf = q4kv_prof_on();
    uint64_t t0 = pf ? q4kv_now_ns() : 0ULL;
    float ktmp[256], vtmp[256];
    int kfmt = g_kfmt[slot], vfmt = g_vfmt[slot];
    for (uint64_t t = 0; t < B; ++t) {
        for (uint64_t kvh = 0; kvh < 2u; ++kvh) {
            const uint8_t *kp = kv_ptr(0, slot, kvh, t);
            const uint8_t *vp = kv_ptr(1, slot, kvh, t);
            if (!kp || !vp) { free(K); free(V); free(O); return 0; }
            q4kv_unpack_fmt(kfmt, kp, ktmp, 256u);
            q4kv_unpack_fmt(vfmt, vp, vtmp, 256u);
            memcpy(K + t * 512u + kvh * 256u, ktmp, 256u * sizeof(float));
            memcpy(V + t * 512u + kvh * 256u, vtmp, 256u * sizeof(float));
        }
    }
    uint64_t t1 = pf ? q4kv_now_ns() : 0ULL;
    int rc = q4_fullattn_npu_run(qn_all, K, V, O, B);
    uint64_t t2 = pf ? q4kv_now_ns() : 0ULL;
    if (rc != 0) { free(K); free(V); free(O); return 0; }
    Q4FaGateCtx gc;
    gc.pre = O; gc.gate = gate_all; gc.gated = gated_all;
    q4_parallel_rows_force_dyn(q4_fa_gate_row, &gc, B * 16u);
    uint64_t t3 = pf ? q4kv_now_ns() : 0ULL;
    free(K); free(V); free(O);
    if (pf) {
        g_pref_full_attn_ns += t3 - t0;
        __atomic_fetch_add(&g_fa_phase_ns[0], t1 - t0, __ATOMIC_RELAXED);
        __atomic_fetch_add(&g_fa_phase_ns[2], t2 - t1, __ATOMIC_RELAXED);
        __atomic_fetch_add(&g_fa_phase_ns[3], t3 - t2, __ATOMIC_RELAXED);
    }
    return 1;
}

void q4_kv_prefill_attn_all(uint64_t slot, uint64_t start, uint64_t B,
                            const float *qn_all, size_t qnlen,
                            const float *gate_all, size_t gatelen,
                            float *gated_all, size_t gatedlen) {
    (void)qnlen; (void)gatelen;
    if (q4_fa_npu_env_on() && q4_kv_prefill_attn_npu(slot, start, B, qn_all, gate_all, gated_all)) return;
#if Q4KV_HAVE_NEON
    if (!q4kv_verify_on()) {
        q4_kv_prefill_attn_all_neon(slot, start, B, qn_all, qnlen, gate_all, gatelen, gated_all, gatedlen);
        return;
    }
    size_t n = (size_t)B * 4096u;
    float *ref = (float *)malloc(n * sizeof(float));
    if (!ref) {
        q4_kv_prefill_attn_all_neon(slot, start, B, qn_all, qnlen, gate_all, gatelen, gated_all, gatedlen);
        return;
    }
    q4_kv_prefill_attn_all_scalar(slot, start, B, qn_all, qnlen, gate_all, gatelen, ref, n);
    q4_kv_prefill_attn_all_neon(slot, start, B, qn_all, qnlen, gate_all, gatelen, gated_all, gatedlen);
    q4kv_verify_compare("prefill", slot, start, B, ref, gated_all, n);
    free(ref);
#else
    q4_kv_prefill_attn_all_scalar(slot, start, B, qn_all, qnlen, gate_all, gatelen, gated_all, gatedlen);
#endif
}

void q4_kv_attn_full(uint64_t slot, uint64_t npos, const float *qn, size_t qnlen,
                     const float *gate, size_t gatelen, float *gated, size_t gatedlen) {
    (void)gatelen;
#if Q4KV_HAVE_NEON
    if (!q4kv_verify_on()) {
        q4_kv_attn_full_neon(slot, npos, qn, qnlen, gate, gatelen, gated, gatedlen);
        return;
    }
    size_t n = 4096u;
    float *ref = (float *)malloc(n * sizeof(float));
    if (!ref) {
        q4_kv_attn_full_neon(slot, npos, qn, qnlen, gate, gatelen, gated, gatedlen);
        return;
    }
    q4_kv_attn_full_scalar(slot, npos, qn, qnlen, gate, gatelen, ref, n);
    q4_kv_attn_full_neon(slot, npos, qn, qnlen, gate, gatelen, gated, gatedlen);
    q4kv_verify_compare("decode", slot, npos, 1, ref, gated, n);
    free(ref);
#else
    q4_kv_attn_full_scalar(slot, npos, qn, qnlen, gate, gatelen, gated, gatedlen);
#endif
}

void q4_kv_cache_store(int is_v, uint64_t slot, uint64_t kvh, uint64_t pos,
                       const float *src, size_t srclen, uint64_t off, uint64_t n) {
    (void)srclen;
    uint8_t *b = kv_ptr(is_v, slot, kvh, pos);
    if (!b) return;
    int fmt = is_v ? g_vfmt[slot] : g_kfmt[slot];
    q4kv_pack_fmt(fmt, src + off, b, n);
}

float q4_kv_cache_dot_k(uint64_t slot, uint64_t kvh, uint64_t pos,
                        const float *q, size_t qlen, uint64_t off, uint64_t n) {
    (void)qlen;
    const uint8_t *b = kv_ptr(0, slot, kvh, pos);
    if (!b) return 0.0f;
    int fmt = g_kfmt[slot];
    if (fmt == Q4KV_FMT_Q4_0) return q4_kv_dot_q4_0(q + off, b, n);
    if (fmt == Q4KV_FMT_Q8_0) return q4_kv_dot_q8_0(q + off, b, n);
    if (fmt == Q4KV_FMT_TURBO4) return q4_kv_dot_turbo4(q + off, b, n);
    float acc = 0.0f;
    for (uint64_t i = 0; i < n; i++) acc += q[off + i] * ((const float *)b)[i];
    return acc;
}

void q4_kv_cache_axpy_v(uint64_t slot, uint64_t kvh, uint64_t pos, float p,
                        float *acc, size_t acclen, uint64_t off, uint64_t n) {
    (void)acclen;
    const uint8_t *b = kv_ptr(1, slot, kvh, pos);
    if (!b) return;
    int fmt = g_vfmt[slot];
    if (fmt == Q4KV_FMT_Q4_0) q4_kv_axpy_q4_0(p, b, acc + off, n);
    else if (fmt == Q4KV_FMT_Q8_0) q4_kv_axpy_q8_0(p, b, acc + off, n);
    else if (fmt == Q4KV_FMT_TURBO4) q4_kv_axpy_turbo4(p, b, acc + off, n);
    else {
        const float *fp = (const float *)b;
        for (uint64_t i = 0; i < n; i++) acc[off + i] += p * fp[i];
    }
}

/* ---------- Prefill helpers: recurrent SSM + HC mixing ---------- */
extern void q4_parallel_rows_force(void (*fn)(void *, uint64_t), void *ctx, uint64_t rows);
extern void q4_parallel_rows_force_dyn(void (*fn)(void *, uint64_t), void *ctx, uint64_t rows);

static inline float q4pf_ldf(const uint8_t *w, uint64_t off) {
    float f; memcpy(&f, w + off, 4); return f;
}
static inline float q4pf_sigmoid(float x) { return 1.0f / (1.0f + q4_expf(-x)); }
static inline float q4pf_silu(float x) { return x / (1.0f + q4_expf(-x)); }
static inline float q4pf_softplus(float x) { return x > 20.0f ? x : q4_log1pf(q4_expf(x)); }

#if Q4KV_HAVE_NEON
static inline float32x4_t q4pf_expq(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(88.0f));
    float32x4_t k = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.4426950408889634f)));
    float32x4_t r = vfmsq_f32(x, k, vdupq_n_f32(0.6931471805599453f));
    float32x4_t p = vdupq_n_f32(1.0f / 120.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t ki = vcvtq_s32_f32(k);
    ki = vaddq_s32(ki, vdupq_n_s32(127));
    ki = vshlq_n_s32(ki, 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(ki));
}
static inline float32x4_t q4pf_sigmoidq(float32x4_t x) {
    float32x4_t e = q4pf_expq(vnegq_f32(x));
    float32x4_t d = vaddq_f32(vdupq_n_f32(1.0f), e);
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    return r;
}

#endif

typedef struct {
    float *states;
    uint64_t sbase_layer;
    const float *kn, *qn, *conv_s;
    const float *beta_sig, *exp_gate;
    float *attn_out;
} Q4PrefillRecrCtx;

static void q4_prefill_recr_head(void *vc, uint64_t h) {
    Q4PrefillRecrCtx *c = (Q4PrefillRecrCtx *)vc;
    int hk = (int)(h % 16ULL);
    const float *kp = c->kn + hk * 128;
    const float *qp = c->qn + hk * 128;
    const float *vp = c->conv_s + 4096 + h * 128;
    float *st = c->states + c->sbase_layer + h * 16384ULL;
    float eg = c->exp_gate[h];
    float bh = c->beta_sig[h];
    float delta[128];
    for (int j = 0; j < 128; ++j) {
        float *row = st + j * 128;
        float sum = 0.0f;
        for (int i = 0; i < 128; ++i) {
            float sv = row[i] * eg;
            row[i] = sv;
            sum += sv * kp[i];
        }
        delta[j] = (vp[j] - sum) * bh;
    }
    float *out = c->attn_out + h * 128;
    const float inv_sqrt128 = 1.0f / sqrtf(128.0f);
    for (int j = 0; j < 128; ++j) {
        float *row = st + j * 128;
        float dj = delta[j];
        float sum = 0.0f;
        for (int i = 0; i < 128; ++i) {
            float sv = row[i] + dj * kp[i];
            row[i] = sv;
            sum += sv * qp[i];
        }
        out[j] = sum * inv_sqrt128;
    }
}


extern void q4_qkv_npu_hc_quant_row(uint64_t t, const float *row);
extern const uint16_t *q4_qkv_npu_out_i16_data(void);
extern float q4_qkv_npu_out_i16_scale(void);
extern int32_t q4_qkv_npu_out_i16_off(void);
extern void q4_attn_npu_quant_cols(uint64_t t, uint64_t col0, const float *v, uint64_t n);
extern void q4_attn_npu_quant_row(uint64_t t, const float *row);
extern const uint16_t *q4_attn_npu_out_i16_data(void);
extern float q4_attn_npu_out_i16_scale(void);
extern int32_t q4_attn_npu_out_i16_off(void);
extern void q4_ffn_npu_quant_row(uint64_t t, const float *row);

typedef struct {
    uint64_t B, slot;
    const float *qa;
    const uint16_t *qa16;
    float qa_scale;
    int32_t qa_off;
    float *conv_hist;
    const float *w;
    uint64_t conv_w;
    float *conv_all;
} Q4RecrConvCtx;

static void q4_prefill_recr_conv_row(void *vc, uint64_t row) {
    Q4RecrConvCtx *c = (Q4RecrConvCtx *)vc;
    uint64_t c0 = row * 256ULL;
    uint64_t c1 = c0 + 256ULL;
    if (c1 > 8192ULL) c1 = 8192ULL;
    uint64_t cbase = c->slot * 24576ULL;
    float *h0 = c->conv_hist + cbase;
    float *h1 = h0 + 8192;
    float *h2 = h1 + 8192;
    for (uint64_t t = 0; t < c->B; ++t) {
        const float *qaptr = c->qa ? c->qa + t * 12288ULL : NULL;
        const uint16_t *qaptr16 = c->qa16 ? c->qa16 + t * 12288ULL : NULL;
        float *dst = c->conv_all + t * 8192ULL;
        for (uint64_t ch = c0; ch < c1; ++ch) {
            uint64_t wc = c->conv_w + 4ULL * ch * 4ULL;
            float a = h0[ch], b = h1[ch], d = h2[ch];
            float qv = qaptr ? qaptr[ch] : ((float)qaptr16[ch] + (float)c->qa_off) * c->qa_scale;
            float v = a * q4pf_ldf(c->w, wc) + b * q4pf_ldf(c->w, wc + 4)
                    + d * q4pf_ldf(c->w, wc + 8) + qv * q4pf_ldf(c->w, wc + 12);
            dst[ch] = q4pf_silu(v);
            h0[ch] = b; h1[ch] = d; h2[ch] = qv;
        }
    }
}

typedef struct {
    uint64_t B;
    const float *qa;
    const uint16_t *qa16;
    float qa_scale;
    int32_t qa_off;
    const float *baa;
    const float *w;
    uint64_t dt_w, a_w, norm_w;
    const float *conv_all;
    float *states;
    uint64_t sbase_layer;
    float *final_all;
} Q4RecrHeadBatchCtx;

#if Q4KV_HAVE_NEON
static void q4_prefill_recr_head_batch(void *vc, uint64_t h) {
    Q4RecrHeadBatchCtx *c = (Q4RecrHeadBatchCtx *)vc;
    int hk = (int)(h % 16ULL);
    const float eps = 0.000001f;
    const float inv_sqrt128 = 1.0f / sqrtf(128.0f);
    float *st = c->states + c->sbase_layer + h * 16384ULL;
    for (uint64_t t = 0; t < c->B; ++t) {
        const float *qaptr = c->qa + t * 12288ULL;
        const uint16_t *qaptr16 = c->qa16 ? c->qa16 + t * 12288ULL : NULL;
        const float *baptr = c->baa + t * 64ULL;
        const float *conv_s = c->conv_all + t * 8192ULL;
        float beta_sig = q4pf_sigmoid(baptr[h]);
        float sp = q4pf_softplus(baptr[32 + h] + q4pf_ldf(c->w, c->dt_w + 4ULL * h));
        float gate = sp * q4pf_ldf(c->w, c->a_w + 4ULL * h);
        float eg = q4_expf(gate);
        float qn[128], kn[128];
        float sq = 0.0f, sk = 0.0f;
        const float *qc = conv_s + hk * 128;
        const float *kc = conv_s + 2048 + hk * 128;
        for (int j = 0; j < 128; ++j) { sq += qc[j] * qc[j]; sk += kc[j] * kc[j]; }
        float iq = 1.0f / sqrtf(sq + eps);
        float ik = 1.0f / sqrtf(sk + eps);
        for (int j = 0; j < 128; ++j) { qn[j] = qc[j] * iq; kn[j] = kc[j] * ik; }
        const float *kp = kn;
        const float *qp = qn;
        const float *vp = conv_s + 4096 + h * 128;
        float out[128];
        float32x4_t veg = vdupq_n_f32(eg);
        for (int j = 0; j < 128; j += 2) {
            float *row0 = st + j * 128;
            float *row1 = st + (j + 1) * 128;
            float32x4_t a00 = vdupq_n_f32(0.0f), a01 = a00, a02 = a00, a03 = a00;
            float32x4_t a10 = a00, a11 = a00, a12 = a00, a13 = a00;
            for (int i = 0; i < 128; i += 16) {
                float32x4_t k0 = vld1q_f32(kp + i), k1 = vld1q_f32(kp + i + 4);
                float32x4_t k2 = vld1q_f32(kp + i + 8), k3 = vld1q_f32(kp + i + 12);
                float32x4_t s0 = vmulq_f32(vld1q_f32(row0 + i), veg);
                float32x4_t s1 = vmulq_f32(vld1q_f32(row0 + i + 4), veg);
                float32x4_t s2 = vmulq_f32(vld1q_f32(row0 + i + 8), veg);
                float32x4_t s3 = vmulq_f32(vld1q_f32(row0 + i + 12), veg);
                vst1q_f32(row0 + i, s0); vst1q_f32(row0 + i + 4, s1);
                vst1q_f32(row0 + i + 8, s2); vst1q_f32(row0 + i + 12, s3);
                a00 = vfmaq_f32(a00, s0, k0); a01 = vfmaq_f32(a01, s1, k1);
                a02 = vfmaq_f32(a02, s2, k2); a03 = vfmaq_f32(a03, s3, k3);
                s0 = vmulq_f32(vld1q_f32(row1 + i), veg);
                s1 = vmulq_f32(vld1q_f32(row1 + i + 4), veg);
                s2 = vmulq_f32(vld1q_f32(row1 + i + 8), veg);
                s3 = vmulq_f32(vld1q_f32(row1 + i + 12), veg);
                vst1q_f32(row1 + i, s0); vst1q_f32(row1 + i + 4, s1);
                vst1q_f32(row1 + i + 8, s2); vst1q_f32(row1 + i + 12, s3);
                a10 = vfmaq_f32(a10, s0, k0); a11 = vfmaq_f32(a11, s1, k1);
                a12 = vfmaq_f32(a12, s2, k2); a13 = vfmaq_f32(a13, s3, k3);
            }
            float sum0 = vaddvq_f32(vaddq_f32(vaddq_f32(a00, a01), vaddq_f32(a02, a03)));
            float sum1 = vaddvq_f32(vaddq_f32(vaddq_f32(a10, a11), vaddq_f32(a12, a13)));
            float32x4_t vd0 = vdupq_n_f32((vp[j] - sum0) * beta_sig);
            float32x4_t vd1 = vdupq_n_f32((vp[j + 1] - sum1) * beta_sig);
            a00 = vdupq_n_f32(0.0f); a01 = a00; a02 = a00; a03 = a00;
            a10 = a00; a11 = a00; a12 = a00; a13 = a00;
            for (int i = 0; i < 128; i += 16) {
                float32x4_t k0 = vld1q_f32(kp + i), k1 = vld1q_f32(kp + i + 4);
                float32x4_t k2 = vld1q_f32(kp + i + 8), k3 = vld1q_f32(kp + i + 12);
                float32x4_t q0 = vld1q_f32(qp + i), q1 = vld1q_f32(qp + i + 4);
                float32x4_t q2 = vld1q_f32(qp + i + 8), q3 = vld1q_f32(qp + i + 12);
                float32x4_t s0 = vfmaq_f32(vld1q_f32(row0 + i), vd0, k0);
                float32x4_t s1 = vfmaq_f32(vld1q_f32(row0 + i + 4), vd0, k1);
                float32x4_t s2 = vfmaq_f32(vld1q_f32(row0 + i + 8), vd0, k2);
                float32x4_t s3 = vfmaq_f32(vld1q_f32(row0 + i + 12), vd0, k3);
                vst1q_f32(row0 + i, s0); vst1q_f32(row0 + i + 4, s1);
                vst1q_f32(row0 + i + 8, s2); vst1q_f32(row0 + i + 12, s3);
                a00 = vfmaq_f32(a00, s0, q0); a01 = vfmaq_f32(a01, s1, q1);
                a02 = vfmaq_f32(a02, s2, q2); a03 = vfmaq_f32(a03, s3, q3);
                s0 = vfmaq_f32(vld1q_f32(row1 + i), vd1, k0);
                s1 = vfmaq_f32(vld1q_f32(row1 + i + 4), vd1, k1);
                s2 = vfmaq_f32(vld1q_f32(row1 + i + 8), vd1, k2);
                s3 = vfmaq_f32(vld1q_f32(row1 + i + 12), vd1, k3);
                vst1q_f32(row1 + i, s0); vst1q_f32(row1 + i + 4, s1);
                vst1q_f32(row1 + i + 8, s2); vst1q_f32(row1 + i + 12, s3);
                a10 = vfmaq_f32(a10, s0, q0); a11 = vfmaq_f32(a11, s1, q1);
                a12 = vfmaq_f32(a12, s2, q2); a13 = vfmaq_f32(a13, s3, q3);
            }
            out[j] = vaddvq_f32(vaddq_f32(vaddq_f32(a00, a01), vaddq_f32(a02, a03))) * inv_sqrt128;
            out[j + 1] = vaddvq_f32(vaddq_f32(vaddq_f32(a10, a11), vaddq_f32(a12, a13))) * inv_sqrt128;
        }
        double ss = 0.0;
        for (int j = 0; j < 128; ++j) { double v = out[j]; ss += v * v; }
        float mean = (float)(ss / 128.0);
        float sc = 1.0f / sqrtf(mean + eps);
        float *fo = c->final_all + t * 4096ULL + h * 128;
        for (int j = 0; j < 128; ++j) {
            float r = out[j] * sc;
            float wv = q4pf_ldf(c->w, c->norm_w + 4ULL * (uint64_t)j);
            float z = qaptr16 ? ((float)qaptr16[8192 + h * 128 + j] + (float)c->qa_off) * c->qa_scale : qaptr[8192 + h * 128 + j];
            fo[j] = r * wv * q4pf_sigmoid(z);
        }
        q4_attn_npu_quant_cols(t, h * 128ULL, fo, 128u);
    }
}
#else
static void q4_prefill_recr_head_batch(void *vc, uint64_t h) {
    Q4RecrHeadBatchCtx *c = (Q4RecrHeadBatchCtx *)vc;
    int hk = (int)(h % 16ULL);
    const float eps = 0.000001f;
    const float inv_sqrt128 = 1.0f / sqrtf(128.0f);
    float *st = c->states + c->sbase_layer + h * 16384ULL;
    for (uint64_t t = 0; t < c->B; ++t) {
        const float *qaptr = c->qa + t * 12288ULL;
        const uint16_t *qaptr16 = c->qa16 ? c->qa16 + t * 12288ULL : NULL;
        const float *baptr = c->baa + t * 64ULL;
        const float *conv_s = c->conv_all + t * 8192ULL;
        float beta_sig = q4pf_sigmoid(baptr[h]);
        float sp = q4pf_softplus(baptr[32 + h] + q4pf_ldf(c->w, c->dt_w + 4ULL * h));
        float gate = sp * q4pf_ldf(c->w, c->a_w + 4ULL * h);
        float eg = q4_expf(gate);
        float qn[128], kn[128];
        float sq = 0.0f, sk = 0.0f;
        const float *qc = conv_s + hk * 128;
        const float *kc = conv_s + 2048 + hk * 128;
        for (int j = 0; j < 128; ++j) { sq += qc[j] * qc[j]; sk += kc[j] * kc[j]; }
        float iq = 1.0f / sqrtf(sq + eps);
        float ik = 1.0f / sqrtf(sk + eps);
        for (int j = 0; j < 128; ++j) { qn[j] = qc[j] * iq; kn[j] = kc[j] * ik; }
        const float *kp = kn;
        const float *qp = qn;
        const float *vp = conv_s + 4096 + h * 128;
        float delta[128];
        for (int j = 0; j < 128; ++j) {
            float *row = st + j * 128;
            float sum = 0.0f;
            for (int i = 0; i < 128; ++i) {
                float sv = row[i] * eg;
                row[i] = sv;
                sum += sv * kp[i];
            }
            delta[j] = (vp[j] - sum) * beta_sig;
        }
        float out[128];
        for (int j = 0; j < 128; ++j) {
            float *row = st + j * 128;
            float dj = delta[j];
            float sum = 0.0f;
            for (int i = 0; i < 128; ++i) {
                float sv = row[i] + dj * kp[i];
                row[i] = sv;
                sum += sv * qp[i];
            }
            out[j] = sum * inv_sqrt128;
        }
        double ss = 0.0;
        for (int j = 0; j < 128; ++j) { double v = out[j]; ss += v * v; }
        float mean = (float)(ss / 128.0);
        float sc = 1.0f / sqrtf(mean + eps);
        float *fo = c->final_all + t * 4096ULL + h * 128;
        for (int j = 0; j < 128; ++j) {
            float r = out[j] * sc;
            float wv = q4pf_ldf(c->w, c->norm_w + 4ULL * (uint64_t)j);
            float z = qaptr16 ? ((float)qaptr16[8192 + h * 128 + j] + (float)c->qa_off) * c->qa_scale : qaptr[8192 + h * 128 + j];
            fo[j] = r * wv * q4pf_sigmoid(z);
        }
        q4_attn_npu_quant_cols(t, h * 128ULL, fo, 128u);
    }
}
#endif

static int q4_recr_batch_enabled(void) {
    const char *e = getenv("Q4_RECR_BATCH");
    if (e && e[0] == '0') return 0;
    return 1;
}

static void q4_prefill_recr_layer_impl(uint64_t B, uint64_t slot,
                           const float *qa, const uint16_t *qa16, float qa_scale, int32_t qa_off,
                           const float *baa, size_t baa_len,
                           const uint8_t *w, size_t wlen,
                           uint64_t dt_w, uint64_t a_w, uint64_t conv_w, uint64_t norm_w,
                           float *states, size_t states_len,
                           float *conv_hist, size_t conv_len,
                           float *final_all, size_t final_len) {
    (void)baa_len; (void)wlen; (void)states_len; (void)conv_len; (void)final_len;
    uint64_t trl0 = q4kv_now_ns();
    if (q4_recr_batch_enabled()) {
        size_t need = (size_t)B * 8192ULL;
        if (need > g_recr_conv_all_cap) {
            float *np = (float *)realloc(g_recr_conv_all, need * sizeof(float));
            if (np) { g_recr_conv_all = np; g_recr_conv_all_cap = need; }
        }
        float *conv_all = g_recr_conv_all;
        if (conv_all && need <= g_recr_conv_all_cap) {
            uint64_t cbase = slot * 24576ULL;
            uint64_t sbase_layer = slot * 524288ULL;
            Q4RecrConvCtx cc;
            cc.B = B; cc.slot = slot; cc.qa = qa; cc.qa16 = qa16;
            cc.qa_scale = qa_scale; cc.qa_off = qa_off; cc.conv_hist = conv_hist;
            cc.w = w; cc.conv_w = conv_w; cc.conv_all = conv_all;
            uint64_t tcv0 = q4kv_now_ns();
            q4_parallel_rows_force_dyn(q4_prefill_recr_conv_row, &cc, 32ULL);
            uint64_t tcv1 = q4kv_now_ns();
            Q4RecrHeadBatchCtx hc;
            hc.B = B; hc.qa = qa; hc.qa16 = qa16; hc.qa_scale = qa_scale; hc.qa_off = qa_off;
            hc.baa = baa; hc.w = w;
            hc.dt_w = dt_w; hc.a_w = a_w; hc.norm_w = norm_w;
            hc.conv_all = conv_all; hc.states = states; hc.sbase_layer = sbase_layer;
            hc.final_all = final_all;
            q4_parallel_rows_force_dyn(q4_prefill_recr_head_batch, &hc, 32ULL);
            uint64_t thd1 = q4kv_now_ns();
            g_recr_conv_ns += tcv1 - tcv0;
            g_recr_head_ns += thd1 - tcv1;
            g_pref_recr_ns += q4kv_now_ns() - trl0;
            return;
        }
    }
    const float eps = 0.000001f;
    float qn[2048], kn[2048], conv_s[8192], attn_out[4096];
    float beta_sig[32], gate[32], exp_gate[32];
    uint64_t cbase = slot * 24576ULL;
    uint64_t sbase_layer = slot * 524288ULL;
    float qa_row[12288];
    for (uint64_t t = 0; t < B; ++t) {
        const float *qaptr = qa ? qa + t * 12288ULL : qa_row;
        if (!qa && qa16) {
            const uint16_t *q16 = qa16 + t * 12288ULL;
            for (int c = 0; c < 12288; ++c)
                qa_row[c] = ((float)q16[c] + (float)qa_off) * qa_scale;
        }
        const float *baptr = baa + t * 64ULL;
        for (int h = 0; h < 32; ++h) {
            beta_sig[h] = q4pf_sigmoid(baptr[h]);
            float sp = q4pf_softplus(baptr[32 + h] + q4pf_ldf(w, dt_w + 4ULL * (uint64_t)h));
            gate[h] = sp * q4pf_ldf(w, a_w + 4ULL * (uint64_t)h);
            exp_gate[h] = q4_expf(gate[h]);
        }
        float *h0 = conv_hist + cbase;
        float *h1 = h0 + 8192;
        float *h2 = h1 + 8192;
        for (int c = 0; c < 8192; ++c) {
            uint64_t wc = conv_w + 4ULL * (uint64_t)c * 4ULL;
            float v = h0[c] * q4pf_ldf(w, wc) + h1[c] * q4pf_ldf(w, wc + 4)
                    + h2[c] * q4pf_ldf(w, wc + 8) + qaptr[c] * q4pf_ldf(w, wc + 12);
            conv_s[c] = q4pf_silu(v);
        }
        for (int c = 0; c < 8192; ++c) {
            h0[c] = h1[c]; h1[c] = h2[c]; h2[c] = qaptr[c];
        }
        for (int h = 0; h < 16; ++h) {
            float sq = 0.0f, sk = 0.0f;
            const float *qc = conv_s + h * 128;
            const float *kc = conv_s + 2048 + h * 128;
            for (int j = 0; j < 128; ++j) { sq += qc[j] * qc[j]; sk += kc[j] * kc[j]; }
            float iq = 1.0f / sqrtf(sq + eps);
            float ik = 1.0f / sqrtf(sk + eps);
            for (int j = 0; j < 128; ++j) {
                qn[h * 128 + j] = qc[j] * iq;
                kn[h * 128 + j] = kc[j] * ik;
            }
        }
        Q4PrefillRecrCtx rc;
        rc.states = states; rc.sbase_layer = sbase_layer;
        rc.kn = kn; rc.qn = qn; rc.conv_s = conv_s;
        rc.beta_sig = beta_sig; rc.exp_gate = exp_gate; rc.attn_out = attn_out;
        q4_parallel_rows_force(q4_prefill_recr_head, &rc, 32ULL);
        for (int h = 0; h < 32; ++h) {
            const float *ap = attn_out + h * 128;
            double ss = 0.0;
            for (int j = 0; j < 128; ++j) { double v = ap[j]; ss += v * v; }
            float mean = (float)(ss / 128.0);
            float sc = 1.0f / sqrtf(mean + eps);
            for (int j = 0; j < 128; ++j) {
                float r = ap[j] * sc;
                float wv = q4pf_ldf(w, norm_w + 4ULL * (uint64_t)j);
                float z = qaptr[8192 + h * 128 + j];
                final_all[t * 4096ULL + h * 128 + j] = r * wv * q4pf_sigmoid(z);
            }
        }
        q4_attn_npu_quant_row(t, final_all + t * 4096ULL);
    }
    g_pref_recr_ns += q4kv_now_ns() - trl0;
}

void q4_prefill_recr_layer(uint64_t B, uint64_t slot,
                           const float *qa, size_t qa_len,
                           const float *baa, size_t baa_len,
                           const uint8_t *w, size_t wlen,
                           uint64_t dt_w, uint64_t a_w, uint64_t conv_w, uint64_t norm_w,
                           float *states, size_t states_len,
                           float *conv_hist, size_t conv_len,
                           float *final_all, size_t final_len) {
    (void)qa_len;
    q4_prefill_recr_layer_impl(B, slot, qa, NULL, 0.0f, 0, baa, baa_len, w, wlen,
                               dt_w, a_w, conv_w, norm_w, states, states_len,
                               conv_hist, conv_len, final_all, final_len);
}

void q4_prefill_recr_layer_i16(uint64_t B, uint64_t slot,
                               const float *baa, size_t baa_len,
                               const uint8_t *w, size_t wlen,
                               uint64_t dt_w, uint64_t a_w, uint64_t conv_w, uint64_t norm_w,
                               float *states, size_t states_len,
                               float *conv_hist, size_t conv_len,
                               float *final_all, size_t final_len) {
    const uint16_t *qa16 = q4_qkv_npu_out_i16_data();
    float sc = q4_qkv_npu_out_i16_scale();
    int32_t off = q4_qkv_npu_out_i16_off();
    if (!qa16) { return; }
    q4_prefill_recr_layer_impl(B, slot, NULL, qa16, sc, off, baa, baa_len, w, wlen,
                               dt_w, a_w, conv_w, norm_w, states, states_len,
                               conv_hist, conv_len, final_all, final_len);
}

static uint64_t q4_hc_par_min(void) {
    const char *e = getenv("Q4_HC_PAR_MIN");
    if (e && *e) return (uint64_t)strtoull(e, NULL, 10);
    return 512ULL;
}
static void q4_hc_run(void (*fn)(void *, uint64_t), void *ctx, uint64_t B) {
    uint64_t s0 = q4_pool_spin_ns();
    if (B >= q4_hc_par_min()) {
        if (q4_prefill_dyn_on()) q4_parallel_rows_force_dyn(fn, ctx, B);
        else q4_parallel_rows_force(fn, ctx, B);
    } else {
        for (uint64_t t = 0; t < B; ++t) fn(ctx, t);
    }
    g_pref_hc_spin_ns += q4_pool_spin_ns() - s0;
}
typedef struct {
    const float *hc; const float *nw;
    float *hcnorm_batch;
    const float *lo; const float *ga; const float *hnb;
    float *inject; float *lo_batch; float *mixed;
} Q4PrefillHcCtx;

static int q4_norm_ple_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("Q4_NORM_PLE");
        on = (!e || !*e || *e != '0') ? 1 : 0;
    }
    return on;
}

#if Q4KV_HAVE_NEON
static int q4_norm_fast_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("Q4_NORM_HC");
        on = (!e || !*e || *e != '0') ? 1 : 0;
    }
    return on;
}
static void q4_prefill_hc_norm_row(void *vc, uint64_t t) {
    Q4PrefillHcCtx *c = (Q4PrefillHcCtx *)vc;
    const float eps = 0.000001f;
    const float *hp = c->hc + t * 8192ULL;
    float *hn = c->hcnorm_batch + t * 8192ULL;
    int fast = q4_norm_fast_on();
    double ss4[4] = {0.0, 0.0, 0.0, 0.0};
    if (fast) {
        const float *x0 = hp, *x1 = hp + 2048, *x2 = hp + 4096, *x3 = hp + 6144;
        for (int i = 0; i < 2048; ++i) {
            double v0 = x0[i]; ss4[0] += v0 * v0;
            double v1 = x1[i]; ss4[1] += v1 * v1;
            double v2 = x2[i]; ss4[2] += v2 * v2;
            double v3 = x3[i]; ss4[3] += v3 * v3;
        }
    } else {
        for (int st = 0; st < 4; ++st) {
            const float *x = hp + st * 2048;
            double ss = 0.0;
            for (int i = 0; i < 2048; ++i) { double v = x[i]; ss += v * v; }
            ss4[st] = ss;
        }
    }
    for (int st = 0; st < 4; ++st) {
        const float *x = hp + st * 2048;
        double ss = ss4[st];
        float mean = (float)(ss / 2048.0);
        float scale = 1.0f / sqrtf(mean + eps);
        float32x4_t sc = vdupq_n_f32(scale);
        float *oh = hn + st * 2048;
        const float *nw = c->nw + st * 2048;
        for (int i = 0; i < 2048; i += 4) {
            float32x4_t v = vmulq_f32(vld1q_f32(x + i), sc);
            vst1q_f32(oh + i, vmulq_f32(v, vld1q_f32(nw + i)));
        }
    }
}
#else
static void q4_prefill_hc_norm_row(void *vc, uint64_t t) {
    Q4PrefillHcCtx *c = (Q4PrefillHcCtx *)vc;
    const float eps = 0.000001f;
    const float *hp = c->hc + t * 8192ULL;
    float *hn = c->hcnorm_batch + t * 8192ULL;
    for (int st = 0; st < 4; ++st) {
        const float *x = hp + st * 2048;
        double ss = 0.0;
        for (int i = 0; i < 2048; ++i) { double v = x[i]; ss += v * v; }
        float mean = (float)(ss / 2048.0);
        float scale = 1.0f / sqrtf(mean + eps);
        float *oh = hn + st * 2048;
        const float *nw = c->nw + st * 2048;
        for (int i = 0; i < 2048; ++i) oh[i] = (x[i] * scale) * nw[i];
    }
}
#endif

void q4_prefill_hc_norm(uint64_t B, const float *hc, size_t hc_len,
                        const uint8_t *w, size_t wlen, uint64_t norm_w,
                        float *hcnorm_batch, size_t hnb_len) {
    (void)hc_len; (void)wlen; (void)hnb_len;
    uint64_t thc0 = q4kv_now_ns();
    Q4PrefillHcCtx c;
    c.hc = hc; c.nw = (const float *)(w + norm_w);
    c.hcnorm_batch = hcnorm_batch;
    c.lo = NULL; c.ga = NULL; c.hnb = NULL; c.inject = NULL; c.lo_batch = NULL; c.mixed = NULL;
    q4_hc_run(q4_prefill_hc_norm_row, &c, B);
    g_pref_hc_norm_ns += q4kv_now_ns() - thc0;
}

static void q4_prefill_hc_lo_row(void *vc, uint64_t t) {
    Q4PrefillHcCtx *c = (Q4PrefillHcCtx *)vc;
    const float *lo = c->lo + t * 260ULL;
    for (int h = 0; h < 4; ++h) c->inject[t * 4ULL + (uint64_t)h] = lo[256 + h] * 0.25f;
    for (int i = 0; i < 256; ++i) {
        float v = lo[i] * 0.25f;
        c->lo_batch[t * 256ULL + (uint64_t)i] = v / (1.0f + q4_expf(-v));
    }
}

void q4_prefill_hc_lo(uint64_t B, const float *lo, size_t lo_len, float *inject, size_t inject_len, float *lo_batch, size_t lo_batch_len) {
    (void)lo_len; (void)inject_len; (void)lo_batch_len;
    uint64_t t0 = q4kv_now_ns();
    Q4PrefillHcCtx c;
    c.lo = lo; c.inject = inject; c.lo_batch = lo_batch;
    c.hc = NULL; c.nw = NULL; c.hcnorm_batch = NULL;
    c.ga = NULL; c.hnb = NULL; c.mixed = NULL;
    q4_hc_run(q4_prefill_hc_lo_row, &c, B);
    g_pref_hc_lo_ns += q4kv_now_ns() - t0;
}

#if Q4KV_HAVE_NEON
static void q4_prefill_hc_gate_row(void *vc, uint64_t t) {
    Q4PrefillHcCtx *c = (Q4PrefillHcCtx *)vc;
    const float *h0 = c->hnb + t * 8192;
    const float *g0 = c->ga + t * 8192;
    float *m = c->mixed + t * 2048;
    for (int i = 0; i < 2048; i += 4) {
        float32x4_t a0 = vmulq_f32(vld1q_f32(h0 + i), q4pf_sigmoidq(vld1q_f32(g0 + i)));
        float32x4_t a1 = vmulq_f32(vld1q_f32(h0 + 2048 + i), q4pf_sigmoidq(vld1q_f32(g0 + 2048 + i)));
        float32x4_t a2 = vmulq_f32(vld1q_f32(h0 + 4096 + i), q4pf_sigmoidq(vld1q_f32(g0 + 4096 + i)));
        float32x4_t a3 = vmulq_f32(vld1q_f32(h0 + 6144 + i), q4pf_sigmoidq(vld1q_f32(g0 + 6144 + i)));
        float32x4_t acc = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
        vst1q_f32(m + i, vmulq_f32(acc, vdupq_n_f32(0.25f)));
    }
    q4_qkv_npu_hc_quant_row(t, m);
    q4_ffn_npu_quant_row(t, m);
}
#else
static void q4_prefill_hc_gate_row(void *vc, uint64_t t) {
    Q4PrefillHcCtx *c = (Q4PrefillHcCtx *)vc;
    const float *h0 = c->hnb + t * 8192;
    const float *g0 = c->ga + t * 8192;
    float *m = c->mixed + t * 2048;
    for (int i = 0; i < 2048; ++i) {
        float acc = 0.0f;
        for (int st = 0; st < 4; ++st)
            acc += h0[st * 2048 + i] * q4pf_sigmoid(g0[st * 2048 + i]);
        m[i] = acc * 0.25f;
    }
    q4_qkv_npu_hc_quant_row(t, m);
    q4_ffn_npu_quant_row(t, m);
}
#endif

void q4_prefill_hc_gate(uint64_t B, const float *hnb, size_t hnb_len,
                        const float *ga, size_t ga_len, float *mixed, size_t mixed_len) {
    (void)hnb_len; (void)ga_len; (void)mixed_len;
    uint64_t thg0 = q4kv_now_ns();
    Q4PrefillHcCtx c;
    c.hnb = hnb; c.ga = ga; c.mixed = mixed;
    c.hc = NULL; c.nw = NULL; c.hcnorm_batch = NULL;
    c.lo = NULL; c.inject = NULL; c.lo_batch = NULL;
    q4_hc_run(q4_prefill_hc_gate_row, &c, B);
    g_pref_hc_gate_ns += q4kv_now_ns() - thg0;
}

#if Q4KV_HAVE_NEON
static void q4_prefill_hc_combine_row(void *vc, uint64_t t) {
    Q4PrefillHcCtx *c = (Q4PrefillHcCtx *)vc;
    float *hp = c->hc + t * 8192;
    const float *lp = c->mixed + t * 2048;
    const float *ip = c->inject + t * 4;
    float32x4_t vw0 = vdupq_n_f32(2.0f * q4pf_sigmoid(ip[0]));
    float32x4_t vw1 = vdupq_n_f32(2.0f * q4pf_sigmoid(ip[1]));
    float32x4_t vw2 = vdupq_n_f32(2.0f * q4pf_sigmoid(ip[2]));
    float32x4_t vw3 = vdupq_n_f32(2.0f * q4pf_sigmoid(ip[3]));
    float *o0 = hp, *o1 = hp + 2048, *o2 = hp + 4096, *o3 = hp + 6144;
    for (int i = 0; i < 2048; i += 4) {
        float32x4_t vp = vld1q_f32(lp + i);
        vst1q_f32(o0 + i, vfmaq_f32(vld1q_f32(o0 + i), vp, vw0));
        vst1q_f32(o1 + i, vfmaq_f32(vld1q_f32(o1 + i), vp, vw1));
        vst1q_f32(o2 + i, vfmaq_f32(vld1q_f32(o2 + i), vp, vw2));
        vst1q_f32(o3 + i, vfmaq_f32(vld1q_f32(o3 + i), vp, vw3));
    }
}
#else
static void q4_prefill_hc_combine_row(void *vc, uint64_t t) {
    Q4PrefillHcCtx *c = (Q4PrefillHcCtx *)vc;
    float *hp = c->hc + t * 8192;
    const float *lp = c->mixed + t * 2048;
    const float *ip = c->inject + t * 4;
    for (int s = 0; s < 4; ++s) {
        float w = 2.0f * q4pf_sigmoid(ip[s]);
        float *o = hp + s * 2048;
        for (int i = 0; i < 2048; ++i) o[i] += w * lp[i];
    }
}
#endif

void q4_prefill_hc_combine(uint64_t B, float *hc, size_t hc_len,
                           const float *lin, size_t lin_len,
                           const float *inject, size_t inj_len) {
    (void)hc_len; (void)lin_len; (void)inj_len;
    uint64_t thc0 = q4kv_now_ns();
    Q4PrefillHcCtx c;
    c.hc = hc; c.mixed = (float *)lin; c.inject = (float *)inject;
    c.nw = NULL; c.hcnorm_batch = NULL;
    c.lo = NULL; c.ga = NULL; c.hnb = NULL; c.lo_batch = NULL;
    q4_hc_run(q4_prefill_hc_combine_row, &c, B);
    g_pref_hc_comb_ns += q4kv_now_ns() - thc0;
}

typedef struct {
    uint64_t B;
    float *hc;
    const float *weights;
    const uint16_t *raw;
    float scale;
    int32_t off;
} Q4PrefillHcI16Ctx;

static void q4_prefill_hc_combine_i16_row(void *vc, uint64_t t) {
    Q4PrefillHcI16Ctx *c = (Q4PrefillHcI16Ctx *)vc;
    float *hp = c->hc + t * 8192ULL;
    const uint16_t *rp = c->raw + t * 2048ULL;
    const float *wp = c->weights + t * 4ULL;
    float w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
    float sc = c->scale;
    float off = (float)c->off;
    for (int i = 0; i < 2048; ++i) {
        float lp = ((float)rp[i] + off) * sc;
        hp[i] += w0 * lp;
        hp[2048 + i] += w1 * lp;
        hp[4096 + i] += w2 * lp;
        hp[6144 + i] += w3 * lp;
    }
}

static float *g_comb_i16_w = NULL;
static size_t g_comb_i16_w_cap = 0;

void q4_prefill_hc_combine_i16_prep(uint64_t B, const float *inject) {
    if (B == 0u || !inject) return;
    if (B * 4u > g_comb_i16_w_cap) {
        float *np = (float *)realloc(g_comb_i16_w, (size_t)(B * 4u) * sizeof(float));
        if (!np) return;
        g_comb_i16_w = np;
        g_comb_i16_w_cap = (size_t)(B * 4u);
    }
    for (uint64_t t = 0; t < B; ++t) {
        const float *ip = inject + t * 4ULL;
        float *wp = g_comb_i16_w + t * 4ULL;
        for (int s = 0; s < 4; ++s) wp[s] = 2.0f * q4pf_sigmoid(ip[s]);
    }
}

void q4_prefill_hc_combine_i16(uint64_t B, float *hc, size_t hc_len) {
    (void)hc_len;
    const uint16_t *raw = q4_attn_npu_out_i16_data();
    if (!raw || !hc || !g_comb_i16_w) return;
    uint64_t thc0 = q4kv_now_ns();
    Q4PrefillHcI16Ctx c;
    c.B = B; c.hc = hc; c.weights = g_comb_i16_w;
    c.raw = raw; c.scale = q4_attn_npu_out_i16_scale(); c.off = q4_attn_npu_out_i16_off();
    q4_hc_run(q4_prefill_hc_combine_i16_row, &c, B);
    g_pref_hc_comb_ns += q4kv_now_ns() - thc0;
}

/* ---------- Batched PLE fast path (Q4_PREFILL_PLE_FAST) ---------- */
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
static uint64_t q4_ple_vocab(uint64_t h) {
    static const uint64_t v[16] = {
        10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL,
        10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
        10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
        10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL
    };
    return v[h & 15u];
}
static uint64_t q4_ple_offset(uint64_t h) {
    static const uint64_t v[16] = {
        0ULL, 10000019ULL, 20000098ULL, 30000201ULL,
        40000322ULL, 50000461ULL, 60000602ULL, 70000771ULL,
        80000960ULL, 90001183ULL, 100001412ULL, 110001659ULL,
        120001912ULL, 130002173ULL, 140002444ULL, 150002747ULL
    };
    return v[h & 15u];
}
static const float q4_ple_iq4nl[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f
};

static uint32_t g_q4_ple_ty = 20u;
static uint64_t g_q4_ple_rb = 72ULL;
static uint32_t g_q4_ple_conv_ty = 1u;

void q4_ple_set_type(uint32_t ty) {
    g_q4_ple_ty = ty;
    if (ty == 8u) g_q4_ple_rb = 136ULL;
    else if (ty == 20u) g_q4_ple_rb = 72ULL;
    else g_q4_ple_rb = 72ULL;
}

void q4_ple_set_conv_type(uint32_t ty) {
    g_q4_ple_conv_ty = ty;
}

static inline float q4_ple_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

void q4_ple_dequant_row(const uint8_t *w, size_t wlen, uint64_t ple_base, uint64_t row, float *out, size_t outlen) {
    (void)wlen; (void)outlen;
    const uint8_t *blk = w + ple_base + row * g_q4_ple_rb;
    if (g_q4_ple_ty == 8u) {
        for (int bi = 0; bi < 4; ++bi) {
            const uint8_t *b = blk + bi * 34;
            float d = fp16_to_f32((uint16_t)(b[0] | ((uint16_t)b[1] << 8)));
            const int8_t *qs = (const int8_t *)(b + 2);
            for (int j = 0; j < 32; ++j) out[bi * 32 + j] = d * (float)qs[j];
        }
    } else {
        for (int bi = 0; bi < 4; ++bi) {
            const uint8_t *b = blk + bi * 18;
            uint16_t dh = (uint16_t)(b[0] | ((uint16_t)b[1] << 8));
            float d = fp16_to_f32(dh);
            const uint8_t *qs = b + 2;
            for (int j = 0; j < 16; ++j) {
                uint8_t q = qs[j];
                out[bi * 32 + j] = d * q4_ple_iq4nl[q & 15u];
                out[bi * 32 + j + 16] = d * q4_ple_iq4nl[q >> 4];
            }
        }
    }
}

typedef struct {
    uint64_t B, start, ple_base;
    const uint64_t *ids;
    const uint8_t *w;
    float *out;
} Q4PleEmbCtx;

static void q4_prefill_ple_emb_row(void *vc, uint64_t t) {
    Q4PleEmbCtx *c = (Q4PleEmbCtx *)vc;
    uint64_t gpos = c->start + t;
    uint64_t curtok = c->ids[gpos];
    uint64_t ctx1 = gpos == 0ULL ? 248044ULL : c->ids[gpos - 1ULL];
    uint64_t ctx2 = gpos < 2ULL ? 248044ULL : c->ids[gpos - 2ULL];
    uint64_t mixed2 = (curtok * 23703573157769ULL) ^ (ctx1 * 20109073645365ULL);
    uint64_t mixed3 = mixed2 ^ (ctx2 * 8052911324071ULL);
    float *dst = c->out + t * 2048ULL;
    const uint8_t *blks[16];
    for (uint64_t h = 0; h < 16ULL; ++h) {
        uint64_t mixed = h < 8ULL ? mixed2 : mixed3;
        uint64_t row = (mixed % q4_ple_vocab(h)) + q4_ple_offset(h);
        blks[h] = c->w + c->ple_base + row * g_q4_ple_rb;
        const uintptr_t pg = (uintptr_t)blks[h] & ~(uintptr_t)4095u;
        madvise((void *)pg, 4096u, MADV_WILLNEED);
    }
    for (uint64_t h = 0; h < 16ULL; ++h) {
        uint64_t mixed = h < 8ULL ? mixed2 : mixed3;
        uint64_t row = (mixed % q4_ple_vocab(h)) + q4_ple_offset(h);
        float *o = dst + h * 128ULL;
        if (g_q4_ple_ty == 8u) {
            const uint8_t *blk = blks[h];
            for (int bi = 0; bi < 4; ++bi) {
                const uint8_t *b = blk + bi * 34;
                float d = fp16_to_f32((uint16_t)(b[0] | ((uint16_t)b[1] << 8)));
                const int8_t *qs = (const int8_t *)(b + 2);
                for (int j = 0; j < 32; ++j) o[bi * 32 + j] = d * (float)qs[j];
            }
        } else {
            const uint8_t *blk = blks[h];
            for (int bi = 0; bi < 4; ++bi) {
                const uint8_t *b = blk + bi * 18;
                uint16_t dh = (uint16_t)(b[0] | ((uint16_t)b[1] << 8));
                float d = fp16_to_f32(dh);
                const uint8_t *qs = b + 18 - 18 + 2;
                for (int j = 0; j < 16; ++j) {
                    uint8_t q = qs[j];
                    o[bi * 32 + j] = d * q4_ple_iq4nl[q & 15u];
                    o[bi * 32 + j + 16] = d * q4_ple_iq4nl[q >> 4];
                }
            }
        }
    }
}

void q4_prefill_ple_emb(uint64_t B, const uint64_t *ids, size_t ids_len,
                        uint64_t start, const uint8_t *w, size_t wlen,
                        uint64_t ple_base, float *out, size_t out_len) {
    (void)ids_len; (void)wlen; (void)out_len;
    if (B == 0ULL) return;
    Q4PleEmbCtx c;
    c.B = B; c.start = start; c.ple_base = ple_base;
    c.ids = ids; c.w = w; c.out = out;
    uint64_t ps0_emb = q4kv_now_ns();
    uint64_t ps0 = q4_pool_spin_ns();
    if (B >= 8ULL) {
        if (q4_prefill_dyn_on()) q4_parallel_rows_force_dyn(q4_prefill_ple_emb_row, &c, B);
        else q4_parallel_rows_force(q4_prefill_ple_emb_row, &c, B);
    } else {
        for (uint64_t t = 0; t < B; ++t) q4_prefill_ple_emb_row(&c, t);
    }
    g_pref_ple_spin_ns += q4_pool_spin_ns() - ps0;
    g_pref_ple_emb_ns += q4kv_now_ns() - ps0_emb;
}

#if Q4_DET_MATH
static inline float q4_blood_sigmoid(float x) { return 1.0f / (1.0f + q4_expf(-x)); }
static inline float q4_blood_silu(float x) { return x / (1.0f + q4_expf(-x)); }
#else
/* Blood std.f32.exp (std/math/exp.blood): Estrin degree-7 Taylor with 2^k scaling.
 * Production arm64 keeps this PLE exp path; Q4_DET_MATH=1 uses q4_expf. */
static inline float q4_blood_expf(float x) {
    uint32_t ax;
    memcpy(&ax, &x, 4);
    ax &= 0x7fffffffu;
    if (ax - 0x00800000u >= 0x422c0000u) {
        if (ax < 0x00800000u) return 1.0f;
        if (ax > 0x7f800000u) return x;
        if (x <= -87.336545f) return 0.0f;
        if (x > 88.72284f) { uint32_t ib = 0x7f800000u; float inf; memcpy(&inf, &ib, 4); return inf; }
    }
    float y = x * 1.44269502f;
    int32_t k = (int32_t)(y < 0.0f ? y - 0.5f : y + 0.5f);
    float kf = (float)k;
    float r = (x - kf * 0.693145751953125f) - kf * 1.428606765330187e-6f;
    float r2 = r * r;
    float a = 1.0f + r;
    float b = r * 0.16666667f + 0.5f;
    float c = r * 0.0083333333f + 0.041666668f;
    float d = r * 0.0001984127f + 0.0013888889f;
    float p = r2 * (r2 * (r2 * d + c) + b) + a;
    if (k > 127) {
        uint32_t tb = 0x7f000000u; float t; memcpy(&t, &tb, 4);
        return (p * t) * 2.0f;
    }
    uint32_t sb = (uint32_t)(k + 127) << 23;
    float s; memcpy(&s, &sb, 4);
    return p * s;
}
static inline float q4_blood_sigmoid(float x) { return 1.0f / (1.0f + q4_blood_expf(-x)); }
static inline float q4_blood_silu(float x) { return x / (1.0f + q4_blood_expf(-x)); }
#endif

static void q4_ple_rms_norm_f32(const float *x, uint64_t n, float eps, float *out) {
    double ss = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        float v = x[i];
        float vv = v * v;
        ss += (double)vv;
    }
    float mean = (float)(ss / (double)n);
    float scale = 1.0f / sqrtf(mean + eps);
    for (uint64_t i = 0; i < n; ++i) out[i] = x[i] * scale;
}
static inline float q4_ple_rms_scale(const float *x, uint64_t n, float eps, int fast) {
    double ss = 0.0;
#if Q4KV_HAVE_NEON
    if (fast && (n & 7ULL) == 0ULL) {
        float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
        float64x2_t a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
        for (uint64_t i = 0; i < n; i += 8) {
            float32x4_t x0 = vld1q_f32(x + i);
            float32x4_t x1 = vld1q_f32(x + i + 4);
            float64x2_t d0 = vcvt_f64_f32(vget_low_f32(x0));
            float64x2_t d1 = vcvt_f64_f32(vget_high_f32(x0));
            float64x2_t d2 = vcvt_f64_f32(vget_low_f32(x1));
            float64x2_t d3 = vcvt_f64_f32(vget_high_f32(x1));
            a0 = vfmaq_f64(a0, d0, d0);
            a1 = vfmaq_f64(a1, d1, d1);
            a2 = vfmaq_f64(a2, d2, d2);
            a3 = vfmaq_f64(a3, d3, d3);
        }
        float64x2_t s2 = vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3));
        ss = vgetq_lane_f64(s2, 0) + vgetq_lane_f64(s2, 1);
    } else
#endif
    {
        for (uint64_t i = 0; i < n; ++i) {
            float v = x[i];
            float vv = v * v;
            ss += (double)vv;
        }
    }
    float mean = (float)(ss / (double)n);
    return 1.0f / sqrtf(mean + eps);
}
static inline void q4_ple_rms_scale4(const float *x0, const float *x1,
                                     const float *x2, const float *x3,
                                     uint64_t n, float eps, float out[4]) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        float v0 = x0[i]; float vv0 = v0 * v0; s0 += (double)vv0;
        float v1 = x1[i]; float vv1 = v1 * v1; s1 += (double)vv1;
        float v2 = x2[i]; float vv2 = v2 * v2; s2 += (double)vv2;
        float v3 = x3[i]; float vv3 = v3 * v3; s3 += (double)vv3;
    }
    double s[4] = {s0, s1, s2, s3};
    for (int k = 0; k < 4; ++k) {
        float mean = (float)(s[k] / (double)n);
        out[k] = 1.0f / sqrtf(mean + eps);
    }
}

typedef struct {
    uint64_t t0, nt;
    const float *pka, *pva;
    float *hc;
    const uint8_t *w;
    uint64_t w_nk, w_nq, w_nc, w_pc;
    float *nc;
    const float *hist;
} Q4PlePostCtx;

static void q4_prefill_ple_post_row1(void *vc, uint64_t lt) {
    Q4PlePostCtx *c = (Q4PlePostCtx *)vc;
    uint64_t t = c->t0 + lt;
    const float *pk = c->pka + t * 8192ULL;
    const float *pv = c->pva + t * 2048ULL;
    float *hcp = c->hc + t * 8192ULL;
    float gbuf[8192];
    const float *wnk = (const float *)(c->w + c->w_nk);
    const float *wnq = (const float *)(c->w + c->w_nq);
    const float *wnc = (const float *)(c->w + c->w_nc);
    const float eps = 0.000001f;
    const float inv_sqrt = 1.0f / sqrtf(2048.0f);
    float gates[4];
    int fast = q4_norm_ple_on();
    if (fast) {
        float ik4[4], iq4[4], sc4[4];
        q4_ple_rms_scale4(pk, pk + 2048, pk + 4096, pk + 6144, 2048, eps, ik4);
        q4_ple_rms_scale4(hcp, hcp + 2048, hcp + 4096, hcp + 6144, 2048, eps, iq4);
        for (int st = 0; st < 4; ++st) {
            float ik = ik4[st], iq = iq4[st];
            float dot = 0.0f;
            for (int j = 0; j < 2048; ++j) {
                int idx = st * 2048 + j;
                float kv = (pk[idx] * ik) * wnk[idx];
                float qv = (hcp[idx] * iq) * wnq[idx];
                dot += kv * qv;
            }
            float sv = dot * inv_sqrt;
            float av = fabsf(sv);
            float clamped = av < 1e-6f ? 1e-6f : av;
            float mag = sqrtf(clamped);
            float sign = sv > 0.0f ? 1.0f : (sv < 0.0f ? -1.0f : 0.0f);
            gates[st] = q4_blood_sigmoid(sign * mag);
        }
        for (int st = 0; st < 4; ++st) {
            float g = gates[st];
            for (int j = 0; j < 2048; ++j) gbuf[st * 2048 + j] = pv[j] * g;
        }
        q4_ple_rms_scale4(gbuf, gbuf + 2048, gbuf + 4096, gbuf + 6144, 2048, eps, sc4);
        float *ncp = c->nc + lt * 8192ULL;
        for (int st = 0; st < 4; ++st) {
            float sc = sc4[st];
            for (int j = 0; j < 2048; ++j) {
                int idx = st * 2048 + j;
                float gv = gbuf[idx];
                ncp[idx] = (gv * sc) * wnc[idx];
                hcp[idx] = hcp[idx] + gv;
            }
        }
        return;
    }
    float kbuf[2048];
    for (int st = 0; st < 4; ++st) {
        q4_ple_rms_norm_f32(pk + st * 2048, 2048, eps, kbuf);
        for (int j = 0; j < 2048; ++j) kbuf[j] = kbuf[j] * wnk[st * 2048 + j];
        q4_ple_rms_norm_f32(hcp + st * 2048, 2048, eps, gbuf);
        for (int j = 0; j < 2048; ++j) gbuf[j] = gbuf[j] * wnq[st * 2048 + j];
        float dot = 0.0f;
        for (int j = 0; j < 2048; ++j) dot += kbuf[j] * gbuf[j];
        float sv = dot * inv_sqrt;
        float av = fabsf(sv);
        float clamped = av < 1e-6f ? 1e-6f : av;
        float mag = sqrtf(clamped);
        float sign = sv > 0.0f ? 1.0f : (sv < 0.0f ? -1.0f : 0.0f);
        gates[st] = q4_blood_sigmoid(sign * mag);
    }
    for (int st = 0; st < 4; ++st) {
        float g = gates[st];
        for (int j = 0; j < 2048; ++j) gbuf[st * 2048 + j] = pv[j] * g;
    }
    float *ncp = c->nc + lt * 8192ULL;
    for (int st = 0; st < 4; ++st) {
        q4_ple_rms_norm_f32(gbuf + st * 2048, 2048, eps, ncp + st * 2048);
        for (int j = 0; j < 2048; ++j) {
            int idx = st * 2048 + j;
            ncp[idx] = ncp[idx] * wnc[idx];
        }
    }
    for (int i = 0; i < 8192; ++i) hcp[i] = hcp[i] + gbuf[i];
}

static void q4_prefill_ple_post_row2(void *vc, uint64_t lt) {
    Q4PlePostCtx *c = (Q4PlePostCtx *)vc;
    uint64_t t = c->t0 + lt;
    const float *hist = c->hist;
    uint64_t i0 = lt, i1 = lt + 3ULL, i2 = lt + 6ULL;
    const float *r0 = i0 < 9ULL ? hist + i0 * 8192ULL : c->nc + (i0 - 9ULL) * 8192ULL;
    const float *r1 = i1 < 9ULL ? hist + i1 * 8192ULL : c->nc + (i1 - 9ULL) * 8192ULL;
    const float *r2 = i2 < 9ULL ? hist + i2 * 8192ULL : c->nc + (i2 - 9ULL) * 8192ULL;
    const float *nc = c->nc + lt * 8192ULL;
    float *hcp = c->hc + t * 8192ULL;
    const uint8_t *w = c->w;
    for (int ch = 0; ch < 8192; ++ch) {
        uint64_t wc = c->w_pc + 8ULL * (uint64_t)ch;
        int bf = (g_q4_ple_conv_ty == 30u);
        float w0 = bf ? q4_ple_bf16_to_f32((uint16_t)(w[wc] | ((uint16_t)w[wc + 1] << 8)))
                      : fp16_to_f32((uint16_t)(w[wc] | ((uint16_t)w[wc + 1] << 8)));
        float w1 = bf ? q4_ple_bf16_to_f32((uint16_t)(w[wc + 2] | ((uint16_t)w[wc + 3] << 8)))
                      : fp16_to_f32((uint16_t)(w[wc + 2] | ((uint16_t)w[wc + 3] << 8)));
        float w2 = bf ? q4_ple_bf16_to_f32((uint16_t)(w[wc + 4] | ((uint16_t)w[wc + 5] << 8)))
                      : fp16_to_f32((uint16_t)(w[wc + 4] | ((uint16_t)w[wc + 5] << 8)));
        float w3 = bf ? q4_ple_bf16_to_f32((uint16_t)(w[wc + 6] | ((uint16_t)w[wc + 7] << 8)))
                      : fp16_to_f32((uint16_t)(w[wc + 6] | ((uint16_t)w[wc + 7] << 8)));
        float v = w0 * r0[ch] + w1 * r1[ch] + w2 * r2[ch] + w3 * nc[ch];
        float conv = q4_blood_silu(v);
        hcp[ch] = hcp[ch] + conv;
    }
}

void q4_prefill_ple_post(uint64_t B, const float *pka, size_t pka_len,
                         const float *pva, size_t pva_len,
                         float *hc, size_t hc_len,
                         const uint8_t *w, size_t wlen,
                         uint64_t w_nk, uint64_t w_nq, uint64_t w_nc, uint64_t w_pc,
                         float *ple_hist, size_t hist_len) {
    (void)pka_len; (void)pva_len; (void)hc_len; (void)wlen; (void)hist_len;
    if (B == 0ULL) return;
    uint64_t tpost0 = q4kv_now_ns();
    uint64_t chunk = B < 128ULL ? B : 128ULL;
    float *nc = (float *)malloc((size_t)chunk * 8192u * sizeof(float));
    float *tmp_hist = (float *)malloc(9u * 8192u * sizeof(float));
    if (!nc || !tmp_hist) { free(nc); free(tmp_hist); return; }
    Q4PlePostCtx c;
    c.pka = pka; c.pva = pva; c.hc = hc; c.w = w;
    c.w_nk = w_nk; c.w_nq = w_nq; c.w_nc = w_nc; c.w_pc = w_pc;
    c.nc = nc;
    for (uint64_t t0 = 0; t0 < B; t0 += chunk) {
        uint64_t nt = B - t0;
        if (nt > chunk) nt = chunk;
        c.t0 = t0; c.nt = nt; c.hist = ple_hist;
        uint64_t ps0 = q4_pool_spin_ns();
        if (nt >= 8ULL) {
            if (q4_prefill_dyn_on()) q4_parallel_rows_force_dyn(q4_prefill_ple_post_row1, &c, nt);
            else q4_parallel_rows_force(q4_prefill_ple_post_row1, &c, nt);
        } else {
            for (uint64_t lt = 0; lt < nt; ++lt) q4_prefill_ple_post_row1(&c, lt);
        }
        if (nt >= 8ULL) {
            if (q4_prefill_dyn_on()) q4_parallel_rows_force_dyn(q4_prefill_ple_post_row2, &c, nt);
            else q4_parallel_rows_force(q4_prefill_ple_post_row2, &c, nt);
        } else {
            for (uint64_t lt = 0; lt < nt; ++lt) q4_prefill_ple_post_row2(&c, lt);
        }
        g_pref_ple_spin_ns += q4_pool_spin_ns() - ps0;
        for (uint64_t sh = 0; sh < 9ULL; ++sh) {
            uint64_t idx = nt + sh;
            const float *src = idx < 9ULL ? ple_hist + idx * 8192ULL
                                          : nc + (idx - 9ULL) * 8192ULL;
            memcpy(tmp_hist + sh * 8192ULL, src, 8192u * sizeof(float));
        }
        memcpy(ple_hist, tmp_hist, 9u * 8192u * sizeof(float));
    }
    free(nc); free(tmp_hist);
    g_pref_ple_post_ns += q4kv_now_ns() - tpost0;
}
#if defined(__clang__)
#pragma clang fp contract(on)
#endif

/* ---------- Decode-only bit-exact helpers for HC mix and recurrent state ---------- */
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
static inline float q4_blood_half_round(float v) {
#if defined(__aarch64__) || defined(__ARM_NEON)
    __fp16 h = (__fp16)v;
    return (float)h;
#else
    uint32_t x;
    memcpy(&x, &v, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xffu;
    uint32_t mant = x & 0x7fffffu;
    uint32_t h;
    if (exp == 0xffu) {
        h = sign | (mant ? 0x7e00u : 0x7c00u);
    } else {
        int e = (int)exp - 127 + 15;
        if (e >= 31) h = sign | 0x7c00u;
        else if (e <= 0) {
            if (e < -10) h = sign;
            else {
                uint32_t m = mant | 0x800000u;
                uint32_t sh = (uint32_t)(14 - e);
                uint32_t q = (m + (1u << (sh - 1u)) - 1u + ((m >> sh) & 1u)) >> sh;
                h = sign | q;
            }
        } else {
            uint32_t q = (mant + 0x0fffu + ((mant >> 13) & 1u)) >> 13;
            if (q == 0x400u) { e++; q = 0; }
            if (e >= 31) h = sign | 0x7c00u;
            else h = sign | ((uint32_t)e << 10) | q;
        }
    }
    uint32_t oexp = (h >> 10) & 0x1fu;
    uint32_t omant = h & 0x3ffu;
    uint32_t o;
    if (oexp == 0) {
        if (omant == 0) o = (h & 0x8000u) << 16;
        else {
            uint32_t e = 1;
            while ((omant & 0x400u) == 0) { omant <<= 1; e--; }
            omant &= 0x3ffu;
            o = ((h & 0x8000u) << 16) | ((e + 112u) << 23) | (omant << 13);
        }
    } else if (oexp == 31) {
        o = ((h & 0x8000u) << 16) | 0x7f800000u | (omant << 13);
    } else {
        o = ((h & 0x8000u) << 16) | ((oexp + 112u) << 23) | (omant << 13);
    }
    float r; memcpy(&r, &o, 4); return r;
#endif
}
static void q4_blood_quant_q8_0_core(const float *x, uint64_t cols, float *qd, int8_t *q8) {
    uint64_t blocks = cols / 32u;
    for (uint64_t bi = 0; bi < blocks; ++bi) {
        const float *xb = x + bi * 32u;
#if defined(__aarch64__) || defined(__ARM_NEON)
        float32x4_t am0 = vabsq_f32(vld1q_f32(xb + 0));
        float32x4_t am1 = vabsq_f32(vld1q_f32(xb + 4));
        float32x4_t am2 = vabsq_f32(vld1q_f32(xb + 8));
        float32x4_t am3 = vabsq_f32(vld1q_f32(xb + 12));
        float32x4_t am4 = vabsq_f32(vld1q_f32(xb + 16));
        float32x4_t am5 = vabsq_f32(vld1q_f32(xb + 20));
        float32x4_t am6 = vabsq_f32(vld1q_f32(xb + 24));
        float32x4_t am7 = vabsq_f32(vld1q_f32(xb + 28));
        am0 = vmaxq_f32(vmaxq_f32(am0, am1), vmaxq_f32(am2, am3));
        am4 = vmaxq_f32(vmaxq_f32(am4, am5), vmaxq_f32(am6, am7));
        float amax = vmaxvq_f32(vmaxq_f32(am0, am4));
        float d = amax / 127.0f;
        float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
        qd[bi] = q4_blood_half_round(d);
        float32x4_t vid = vdupq_n_f32(id);
        float32x4_t vzero = vdupq_n_f32(0.0f);
        float32x4_t vhalf = vdupq_n_f32(0.5f);
        int32x4_t vone = vdupq_n_s32(1);
        int8_t *qb = q8 + bi * 32u;
        for (int j = 0; j < 32; j += 8) {
            float32x4_t v0 = vmulq_f32(vld1q_f32(xb + j), vid);
            float32x4_t v1 = vmulq_f32(vld1q_f32(xb + j + 4), vid);
            float32x4_t a0 = vabsq_f32(v0);
            float32x4_t a1 = vabsq_f32(v1);
            int32x4_t t0 = vcvtq_s32_f32(a0);
            int32x4_t t1 = vcvtq_s32_f32(a1);
            float32x4_t f0 = vsubq_f32(a0, vcvtq_f32_s32(t0));
            float32x4_t f1 = vsubq_f32(a1, vcvtq_f32_s32(t1));
            uint32x4_t gt0 = vcgtq_f32(f0, vhalf), lt0 = vcltq_f32(f0, vhalf);
            uint32x4_t gt1 = vcgtq_f32(f1, vhalf), lt1 = vcltq_f32(f1, vhalf);
            int32x4_t te0 = vaddq_s32(t0, vandq_s32(t0, vone));
            int32x4_t te1 = vaddq_s32(t1, vandq_s32(t1, vone));
            int32x4_t m0 = vbslq_s32(gt0, vaddq_s32(t0, vone), vbslq_s32(lt0, t0, te0));
            int32x4_t m1 = vbslq_s32(gt1, vaddq_s32(t1, vone), vbslq_s32(lt1, t1, te1));
            int32x4_t q0 = vbslq_s32(vcltq_f32(v0, vzero), vnegq_s32(m0), m0);
            int32x4_t q1 = vbslq_s32(vcltq_f32(v1, vzero), vnegq_s32(m1), m1);
            int16x8_t s16 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
            vst1_s8(qb + j, vmovn_s16(s16));
        }
#else
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float av = fabsf(xb[j]);
            if (av > amax) amax = av;
        }
        float d = amax / 127.0f;
        float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
        qd[bi] = q4_blood_half_round(d);
        int8_t *qb = q8 + bi * 32u;
        for (int j = 0; j < 32; ++j) {
            float v = xb[j] * id;
            float av = fabsf(v);
            int32_t ti = (int32_t)av;
            float frac = av - (float)ti;
            int32_t mag;
            if (frac > 0.5f) mag = ti + 1;
            else if (frac < 0.5f) mag = ti;
            else mag = ((ti & 1) == 0) ? ti : (ti + 1);
            int32_t q = (v < 0.0f) ? -mag : mag;
            qb[j] = (int8_t)q;
        }
#endif
    }
}
void q4_blood_quant_q8_0(const float *x, size_t x_len, uint64_t xoff, uint64_t cols,
                         float *qd, size_t qd_len, int8_t *q8, size_t q8_len) {
    (void)x_len; (void)qd_len; (void)q8_len;
    q4_blood_quant_q8_0_core(x + xoff, cols, qd, q8);
}
void q4_blood_hc_norm_quant(const float *nx, size_t nx_len, const uint8_t *w, size_t wlen,
                            uint64_t wn, float *hn, size_t hn_len,
                            float *qd, size_t qd_len, int8_t *q8, size_t q8_len) {
    (void)nx_len; (void)wlen; (void)hn_len; (void)qd_len; (void)q8_len;
    for (uint64_t i = 0; i < 8192u; i += 4u) {
#if defined(__aarch64__) || defined(__ARM_NEON)
        float32x4_t xv = vld1q_f32(nx + i);
        float32x4_t wv = vld1q_f32((const float *)(w + wn) + i);
        vst1q_f32(hn + i, vmulq_f32(xv, wv));
#else
        for (uint64_t k = 0; k < 4u; ++k) {
            float xv = nx[i + k];
            float wv = q4pf_ldf(w, wn + 4u * (i + k));
            hn[i + k] = xv * wv;
        }
#endif
    }
    q4_blood_quant_q8_0_core(hn, 8192u, qd, q8);
}
void q4_blood_hc_gate_mix(const float *hn, size_t hn_len, const float *hg, size_t hg_len,
                          float *mixed, size_t mixed_len) {
    (void)hn_len; (void)hg_len; (void)mixed_len;
    for (uint64_t i = 0; i < 2048u; ++i) {
        float acc = 0.0f;
        for (uint64_t s = 0; s < 4u; ++s) {
            float sig = q4_blood_sigmoid(hg[s * 2048u + i]);
            float prod = hn[s * 2048u + i] * sig;
            acc = acc + prod;
        }
        mixed[i] = acc * 0.25f;
    }
}
typedef struct {
    uint64_t slot;
    const float *v_conv, *k_norm, *q_norm, *beta_sig, *gate;
    float *states, *attn_out;
} Q4DecRecrCtx;
static void q4_decode_recr_head(void *vc, uint64_t h) {
    Q4DecRecrCtx *c = (Q4DecRecrCtx *)vc;
    uint64_t hk = h % 16u;
    const float *kp = c->k_norm + hk * 128u;
    const float *qp = c->q_norm + hk * 128u;
    const float *vp = c->v_conv + h * 128u;
    float *st = c->states + c->slot * 524288u + h * 16384u;
#if Q4_DET_MATH
    float eg = q4_expf(c->gate[h]);
#else
    float eg = q4_blood_expf(c->gate[h]);
#endif
    float bh = c->beta_sig[h];
    float delta[128];
    for (uint64_t j = 0; j < 128u; ++j) {
        float *row = st + j * 128u;
        float sum = 0.0f;
        for (uint64_t i = 0; i < 128u; ++i) {
            float sv = row[i] * eg;
            row[i] = sv;
            float prod = sv * kp[i];
            sum = sum + prod;
        }
        float sub = vp[j] - sum;
        delta[j] = sub * bh;
    }
    float *out = c->attn_out + h * 128u;
    float inv_sqrt128 = 1.0f / sqrtf(128.0f);
    for (uint64_t j = 0; j < 128u; ++j) {
        float *row = st + j * 128u;
        float dj = delta[j];
        float sum = 0.0f;
        for (uint64_t i = 0; i < 128u; ++i) {
            float prod = dj * kp[i];
            float sv = row[i] + prod;
            row[i] = sv;
            float qprod = sv * qp[i];
            sum = sum + qprod;
        }
        out[j] = sum * inv_sqrt128;
    }
}
void q4_decode_recr_state(uint64_t slot,
                          const float *v_conv, size_t v_conv_len,
                          const float *k_norm, size_t k_norm_len,
                          const float *q_norm, size_t q_norm_len,
                          const float *beta_sig, size_t beta_sig_len,
                          const float *gate, size_t gate_len,
                          float *states, size_t states_len,
                          float *attn_out, size_t attn_out_len) {
    (void)v_conv_len; (void)k_norm_len; (void)q_norm_len;
    (void)beta_sig_len; (void)gate_len; (void)states_len; (void)attn_out_len;
    Q4DecRecrCtx c;
    c.slot = slot; c.v_conv = v_conv; c.k_norm = k_norm; c.q_norm = q_norm;
    c.beta_sig = beta_sig; c.gate = gate; c.states = states; c.attn_out = attn_out;
    q4_parallel_rows_force(q4_decode_recr_head, &c, 32ULL);
}
#if defined(__clang__)
#pragma clang fp contract(on)
#endif

/* ---------- Persistent KV cache (Step 42) ----------
 * File layout (little-endian):
 *   128-byte header: magic "QW4KVC01", version, model_hash, cfg_hash,
 *   n_tokens, maxseq, nslots, nv, states_len, conv_len, ple_len, kv_bytes,
 *   header_size=128, reserved[2].
 *   ids[n_tokens] u64, raw packed KV for slots (K/V, kvh, pos 0..n_tokens-1),
 *   logits[nv] f32, states[states_len] f32, conv[conv_len] f32, ple[ple_len] f32.
 */
#define Q4KV_CACHE_MAGIC "QW4KVC01"
#define Q4KV_CACHE_VERSION 1ULL
#define Q4KV_CACHE_HDR 128ULL

static void q4kv_put_u64(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)((v >> (8 * i)) & 0xffu);
}
static uint64_t q4kv_get_u64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= ((uint64_t)p[i]) << (8 * i);
    return v;
}
static uint64_t q4kv_fnv64_update(uint64_t h, const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t q4_model_hash(const uint8_t *b1, size_t l1, const uint8_t *b2, size_t l2) {
    uint64_t h = 14695981039346656037ULL;
    size_t n1 = l1 < (1u << 20) ? l1 : (1u << 20);
    size_t n2 = l2 < (1u << 20) ? l2 : (1u << 20);
    uint64_t sizes[2];
    sizes[0] = (uint64_t)l1;
    sizes[1] = (uint64_t)l2;
    h = q4kv_fnv64_update(h, sizes, sizeof(sizes));
    if (b1) h = q4kv_fnv64_update(h, b1, n1);
    if (b2) h = q4kv_fnv64_update(h, b2, n2);
    return h;
}

static uint64_t q4kv_cfg_hash(void) {
    uint64_t h = 14695981039346656037ULL;
    const char *e = getenv("Q4_KV");
    if (!e) e = "";
    h = q4kv_fnv64_update(h, e, strlen(e) + 1u);
    uint64_t vals[6];
    vals[0] = g_maxseq;
    vals[1] = g_kv_nslots;
    for (uint64_t s = 0; s < Q4KV_MAX_SLOTS; s++) {
        vals[2] = (uint64_t)g_kfmt[s];
        vals[3] = (uint64_t)g_vfmt[s];
        vals[4] = (uint64_t)g_kbytes[s];
        vals[5] = (uint64_t)g_vbytes[s];
        h = q4kv_fnv64_update(h, vals, sizeof(vals));
    }
    return h;
}

static uint64_t q4kv_kv_payload_bytes(uint64_t n_tokens) {
    uint64_t total = 0;
    for (uint64_t slot = 0; slot < g_kv_nslots; slot++) {
        total += n_tokens * 2ULL * (uint64_t)g_kbytes[slot];
        total += n_tokens * 2ULL * (uint64_t)g_vbytes[slot];
    }
    return total;
}

static uint64_t q4_kv_state_save_to(const char *path, uint64_t n_tokens, uint64_t model_hash,
                          const uint64_t *ids, size_t ids_len,
                          const float *logits, size_t logits_len,
                          const float *states, size_t states_len,
                          const float *conv, size_t conv_len,
                          const float *ple, size_t ple_len) {
    if (g_kv_nslots == 0ULL || !g_kq[0] || !g_vq[0]) {
        fprintf(stderr, "kv_save: ERROR no packed KV cache allocated\n");
        return 0ULL;
    }
    if (n_tokens == 0ULL || n_tokens > g_maxseq || ids_len < n_tokens) {
        fprintf(stderr, "kv_save: ERROR bad n_tokens=%llu maxseq=%llu ids_len=%zu\n",
                (unsigned long long)n_tokens, (unsigned long long)g_maxseq, ids_len);
        return 0ULL;
    }
    uint64_t kv_bytes = q4kv_kv_payload_bytes(n_tokens);
    uint64_t cfg_hash = q4kv_cfg_hash();
    char tmp[1024];
    if (strlen(path) > sizeof(tmp) - 8) {
        fprintf(stderr, "kv_save: ERROR path too long\n");
        return 0ULL;
    }
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) {
        fprintf(stderr, "kv_save: ERROR cannot open %s\n", tmp);
        return 0ULL;
    }
    setvbuf(f, NULL, _IOFBF, 1u << 20);
    uint8_t hdr[Q4KV_CACHE_HDR];
    memset(hdr, 0, sizeof(hdr));
    memcpy(hdr, Q4KV_CACHE_MAGIC, 8);
    q4kv_put_u64(hdr + 8, Q4KV_CACHE_VERSION);
    q4kv_put_u64(hdr + 16, model_hash);
    q4kv_put_u64(hdr + 24, cfg_hash);
    q4kv_put_u64(hdr + 32, n_tokens);
    q4kv_put_u64(hdr + 40, g_maxseq);
    q4kv_put_u64(hdr + 48, g_kv_nslots);
    q4kv_put_u64(hdr + 56, (uint64_t)logits_len);
    q4kv_put_u64(hdr + 64, (uint64_t)states_len);
    q4kv_put_u64(hdr + 72, (uint64_t)conv_len);
    q4kv_put_u64(hdr + 80, (uint64_t)ple_len);
    q4kv_put_u64(hdr + 88, kv_bytes);
    q4kv_put_u64(hdr + 96, Q4KV_CACHE_HDR);
    int ok = (fwrite(hdr, 1, sizeof(hdr), f) == sizeof(hdr));
    if (ok) ok = (fwrite(ids, sizeof(uint64_t), (size_t)n_tokens, f) == (size_t)n_tokens);
    for (uint64_t slot = 0; ok && slot < g_kv_nslots; slot++) {
        for (int is_v = 0; is_v < 2 && ok; is_v++) {
            uint8_t *base = is_v ? g_vq[slot] : g_kq[slot];
            size_t vb = is_v ? g_vbytes[slot] : g_kbytes[slot];
            for (uint64_t kvh = 0; ok && kvh < 2ULL; kvh++) {
                const uint8_t *src = base + (size_t)kvh * (size_t)g_maxseq * vb;
                ok = (fwrite(src, vb, (size_t)n_tokens, f) == (size_t)n_tokens);
            }
        }
    }
    if (ok && logits_len > 0) ok = (fwrite(logits, sizeof(float), logits_len, f) == logits_len);
    if (ok && states_len > 0) ok = (fwrite(states, sizeof(float), states_len, f) == states_len);
    if (ok && conv_len > 0) ok = (fwrite(conv, sizeof(float), conv_len, f) == conv_len);
    if (ok && ple_len > 0) ok = (fwrite(ple, sizeof(float), ple_len, f) == ple_len);
    if (ok) ok = (fflush(f) == 0);
    if (fclose(f) != 0) ok = 0;
    if (!ok) {
        fprintf(stderr, "kv_save: ERROR write failed %s\n", tmp);
        remove(tmp);
        return 0ULL;
    }
    if (rename(tmp, path) != 0) {
        fprintf(stderr, "kv_save: ERROR rename %s -> %s\n", tmp, path);
        remove(tmp);
        return 0ULL;
    }
    uint64_t total = Q4KV_CACHE_HDR + n_tokens * 8ULL + kv_bytes
                   + (uint64_t)logits_len * 4ULL + ((uint64_t)states_len + (uint64_t)conv_len + (uint64_t)ple_len) * 4ULL;
    fprintf(stderr, "kv_save: ok path=%s tokens=%llu bytes=%llu model_hash=%016llx cfg_hash=%016llx\n",
            path, (unsigned long long)n_tokens, (unsigned long long)total,
            (unsigned long long)model_hash, (unsigned long long)cfg_hash);
    return 1ULL;
}

static uint64_t q4_kv_state_load_path(const char *path, uint64_t model_hash,
                          uint64_t *ids, size_t ids_len,
                          float *logits, size_t logits_len,
                          float *states, size_t states_len,
                          float *conv, size_t conv_len,
                          float *ple, size_t ple_len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "kv_load: REFUSED path=%s reason=cannot_open\n", path);
        return 0ULL;
    }
    uint8_t hdr[Q4KV_CACHE_HDR];
    if (fread(hdr, 1, sizeof(hdr), f) != sizeof(hdr) || memcmp(hdr, Q4KV_CACHE_MAGIC, 8) != 0) {
        fprintf(stderr, "kv_load: REFUSED path=%s reason=bad_header\n", path);
        fclose(f); return 0ULL;
    }
    uint64_t ver = q4kv_get_u64(hdr + 8);
    uint64_t f_model = q4kv_get_u64(hdr + 16);
    uint64_t f_cfg = q4kv_get_u64(hdr + 24);
    uint64_t n_tokens = q4kv_get_u64(hdr + 32);
    uint64_t f_maxseq = q4kv_get_u64(hdr + 40);
    uint64_t f_nslots = q4kv_get_u64(hdr + 48);
    uint64_t f_nv = q4kv_get_u64(hdr + 56);
    uint64_t f_states = q4kv_get_u64(hdr + 64);
    uint64_t f_conv = q4kv_get_u64(hdr + 72);
    uint64_t f_ple = q4kv_get_u64(hdr + 80);
    uint64_t f_kv_bytes = q4kv_get_u64(hdr + 88);
    uint64_t f_hdr = q4kv_get_u64(hdr + 96);
    uint64_t cfg_hash = q4kv_cfg_hash();
    if (ver != Q4KV_CACHE_VERSION || f_hdr != Q4KV_CACHE_HDR) {
        fprintf(stderr, "kv_load: REFUSED path=%s reason=version_or_header version=%llu\n", path, (unsigned long long)ver);
        fclose(f); return 0ULL;
    }
    if (f_model != model_hash) {
        fprintf(stderr, "kv_load: REFUSED path=%s reason=model_mismatch file=%016llx current=%016llx\n",
                path, (unsigned long long)f_model, (unsigned long long)model_hash);
        fclose(f); return 0ULL;
    }
    if (f_cfg != cfg_hash) {
        fprintf(stderr, "kv_load: REFUSED path=%s reason=kv_settings_mismatch file=%016llx current=%016llx\n",
                path, (unsigned long long)f_cfg, (unsigned long long)cfg_hash);
        fclose(f); return 0ULL;
    }
    if (n_tokens == 0ULL || n_tokens > g_maxseq || f_maxseq != g_maxseq || f_nslots != g_kv_nslots
        || f_nv != (uint64_t)logits_len || f_states != (uint64_t)states_len
        || f_conv != (uint64_t)conv_len || f_ple != (uint64_t)ple_len
        || ids_len < n_tokens || f_kv_bytes != q4kv_kv_payload_bytes(n_tokens)) {
        fprintf(stderr, "kv_load: REFUSED path=%s reason=shape_mismatch tokens=%llu maxseq=%llu/%llu nslots=%llu/%llu nv=%llu/%zu state=%llu/%zu conv=%llu/%zu ple=%llu/%zu kv_bytes=%llu\n",
                path, (unsigned long long)n_tokens, (unsigned long long)f_maxseq, (unsigned long long)g_maxseq,
                (unsigned long long)f_nslots, (unsigned long long)g_kv_nslots, (unsigned long long)f_nv, logits_len,
                (unsigned long long)f_states, states_len, (unsigned long long)f_conv, conv_len,
                (unsigned long long)f_ple, ple_len, (unsigned long long)f_kv_bytes);
        fclose(f); return 0ULL;
    }
    int ok = (fread(ids, sizeof(uint64_t), (size_t)n_tokens, f) == (size_t)n_tokens);
    for (uint64_t slot = 0; ok && slot < g_kv_nslots; slot++) {
        for (int is_v = 0; is_v < 2 && ok; is_v++) {
            uint8_t *base = is_v ? g_vq[slot] : g_kq[slot];
            size_t vb = is_v ? g_vbytes[slot] : g_kbytes[slot];
            if (!base) { ok = 0; break; }
            for (uint64_t kvh = 0; ok && kvh < 2ULL; kvh++) {
                for (uint64_t pos = 0; ok && pos < n_tokens; pos++) {
                    uint8_t *dst = base + ((size_t)kvh * (size_t)g_maxseq + (size_t)pos) * vb;
                    ok = (fread(dst, 1, vb, f) == vb);
                }
            }
        }
    }
    if (ok && logits_len > 0) ok = (fread(logits, sizeof(float), logits_len, f) == logits_len);
    if (ok && states_len > 0) ok = (fread(states, sizeof(float), states_len, f) == states_len);
    if (ok && conv_len > 0) ok = (fread(conv, sizeof(float), conv_len, f) == conv_len);
    if (ok && ple_len > 0) ok = (fread(ple, sizeof(float), ple_len, f) == ple_len);
    fclose(f);
    if (!ok) {
        fprintf(stderr, "kv_load: REFUSED path=%s reason=short_read\n", path);
        return 0ULL;
    }
    fprintf(stderr, "kv_load: ok path=%s tokens=%llu model_hash=%016llx cfg_hash=%016llx\n",
            path, (unsigned long long)n_tokens, (unsigned long long)model_hash, (unsigned long long)cfg_hash);
    return n_tokens;
}

static void q4kv_touch_path(const char *path);

/* Explicit env overrides keep their original behaviour; "0" disables. */
void q4_f32_copy(float *dst, size_t dst_len, const float *src, size_t src_len) {
    if (!dst || !src || dst_len < src_len || src_len == 0ULL) return;
    if (dst != src) memcpy(dst, src, src_len * sizeof(float));
}

uint64_t q4_kv_state_save(uint64_t n_tokens, uint64_t model_hash,
                          const uint64_t *ids, size_t ids_len,
                          const float *logits, size_t logits_len,
                          const float *states, size_t states_len,
                          const float *conv, size_t conv_len,
                          const float *ple, size_t ple_len) {
    const char *path = getenv("Q4_KV_SAVE");
    if (!path || !*path || strcmp(path, "0") == 0) return 0ULL;
    uint64_t r = q4_kv_state_save_to(path, n_tokens, model_hash, ids, ids_len, logits, logits_len, states, states_len, conv, conv_len, ple, ple_len);
    if (r) q4kv_touch_path(path);
    return r;
}

uint64_t q4_kv_state_load(uint64_t model_hash,
                          uint64_t *ids, size_t ids_len,
                          float *logits, size_t logits_len,
                          float *states, size_t states_len,
                          float *conv, size_t conv_len,
                          float *ple, size_t ple_len) {
    const char *path = getenv("Q4_KV_LOAD");
    if (!path || !*path || strcmp(path, "0") == 0) return 0ULL;
    uint64_t r = q4_kv_state_load_path(path, model_hash, ids, ids_len, logits, logits_len, states, states_len, conv, conv_len, ple, ple_len);
    if (r) q4kv_touch_path(path);
    return r;
}

/* Automatic persistent cache: files live in Q4_KV_DIR (default "kv"), named
 * by FNV-1a 64 of the cached token prefix.  The directory keeps the 4 most
 * recently used .kv files; load and save touch mtime so LRU is by use. */
#define Q4KV_CACHE_MAX_FILES 4ULL

static void q4kv_touch_path(const char *path) {
    if (utimensat(AT_FDCWD, path, NULL, 0) != 0) { /* best effort */ }
}

static void q4kv_prune_dir(const char *dir, const char *keep, uint64_t max_files) {
    DIR *dp = opendir(dir);
    if (!dp) return;
    typedef struct { char name[256]; struct timespec mt; } Q4KvEnt;
    Q4KvEnt ents[512];
    size_t n = 0;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL && n < 512) {
        const char *nm = de->d_name;
        size_t l = strlen(nm);
        if (l < 4 || strcmp(nm + l - 3, ".kv") != 0) continue;
        char full[1024];
        snprintf(full, sizeof(full), "%s/%s", dir, nm);
        struct stat st;
        if (stat(full, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        snprintf(ents[n].name, sizeof(ents[n].name), "%s", nm);
        ents[n].mt = st.st_mtim;
        n++;
    }
    closedir(dp);
    while (n > max_files) {
        size_t oldest = n;
        for (size_t i = 0; i < n; i++) {
            char full[1024];
            snprintf(full, sizeof(full), "%s/%s", dir, ents[i].name);
            if (keep && strcmp(full, keep) == 0) continue;
            if (oldest == n || ents[i].mt.tv_sec < ents[oldest].mt.tv_sec ||
                (ents[i].mt.tv_sec == ents[oldest].mt.tv_sec && ents[i].mt.tv_nsec < ents[oldest].mt.tv_nsec)) oldest = i;
        }
        if (oldest == n) break;
        char full[1024];
        snprintf(full, sizeof(full), "%s/%s", dir, ents[oldest].name);
        if (unlink(full) == 0) fprintf(stderr, "kv_cache: evict path=%s\n", full);
        ents[oldest] = ents[n - 1];
        n--;
    }
}

typedef struct {
    uint64_t ver, model_hash, cfg_hash, n_tokens, maxseq, nslots, nv, states, conv, ple, kv_bytes, hdr;
} Q4KvHdrInfo;

static int q4kv_parse_header(const uint8_t *hdr, Q4KvHdrInfo *h) {
    if (memcmp(hdr, Q4KV_CACHE_MAGIC, 8) != 0) return 0;
    h->ver = q4kv_get_u64(hdr + 8);
    h->model_hash = q4kv_get_u64(hdr + 16);
    h->cfg_hash = q4kv_get_u64(hdr + 24);
    h->n_tokens = q4kv_get_u64(hdr + 32);
    h->maxseq = q4kv_get_u64(hdr + 40);
    h->nslots = q4kv_get_u64(hdr + 48);
    h->nv = q4kv_get_u64(hdr + 56);
    h->states = q4kv_get_u64(hdr + 64);
    h->conv = q4kv_get_u64(hdr + 72);
    h->ple = q4kv_get_u64(hdr + 80);
    h->kv_bytes = q4kv_get_u64(hdr + 88);
    h->hdr = q4kv_get_u64(hdr + 96);
    return 1;
}

static uint64_t q4kv_ids_hash(const uint64_t *ids, uint64_t n_tokens) {
    uint64_t h = 14695981039346656037ULL;
    for (uint64_t i = 0; i < n_tokens; i++) {
        uint8_t b[8];
        q4kv_put_u64(b, ids[i]);
        h = q4kv_fnv64_update(h, b, 8);
    }
    return h;
}

uint64_t q4_kv_auto_save(uint64_t n_tokens, uint64_t model_hash,
                         const uint64_t *ids, size_t ids_len,
                         const float *logits, size_t logits_len,
                         const float *states, size_t states_len,
                         const float *conv, size_t conv_len,
                         const float *ple, size_t ple_len) {
    const char *dir = getenv("Q4_KV_DIR");
    if (!dir || !*dir) dir = "kv";
    if (strlen(dir) > 850 || n_tokens == 0ULL || ids_len < (size_t)n_tokens) return 0ULL;
    if (mkdir(dir, 0777) != 0 && errno != EEXIST) {
        fprintf(stderr, "kv_save: ERROR cannot mkdir %s\n", dir);
        return 0ULL;
    }
    uint64_t h = q4kv_ids_hash(ids, n_tokens);
    char path[1024];
    snprintf(path, sizeof(path), "%s/%016llx.kv", dir, (unsigned long long)h);
    uint64_t r = q4_kv_state_save_to(path, n_tokens, model_hash, ids, ids_len, logits, logits_len, states, states_len, conv, conv_len, ple, ple_len);
    if (r) {
        q4kv_touch_path(path);
        q4kv_prune_dir(dir, path, Q4KV_CACHE_MAX_FILES);
    }
    return r;
}

uint64_t q4_kv_auto_load(uint64_t model_hash,
                         const uint64_t *prompt_ids, size_t prompt_len,
                         uint64_t *ids, size_t ids_len,
                         float *logits, size_t logits_len,
                         float *states, size_t states_len,
                         float *conv, size_t conv_len,
                         float *ple, size_t ple_len,
                         uint64_t min_tokens) {
    const char *dir = getenv("Q4_KV_DIR");
    if (!dir || !*dir) dir = "kv";
    if (strlen(dir) > 800) return 0ULL;
    DIR *dp = opendir(dir);
    if (!dp) {
        fprintf(stderr, "kv_cache: miss dir=%s prompt_tokens=%zu reason=no_dir\n", dir, prompt_len);
        return 0ULL;
    }
    uint64_t cfg_hash = q4kv_cfg_hash();
    uint64_t best = min_tokens;
    char best_path[1024];
    best_path[0] = 0;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        const char *nm = de->d_name;
        size_t l = strlen(nm);
        if (l < 4 || strcmp(nm + l - 3, ".kv") != 0) continue;
        char path[1024];
        snprintf(path, sizeof(path), "%s/%s", dir, nm);
        FILE *f = fopen(path, "rb");
        if (!f) continue;
        uint8_t hdr[Q4KV_CACHE_HDR];
        if (fread(hdr, 1, sizeof(hdr), f) != sizeof(hdr)) { fclose(f); continue; }
        Q4KvHdrInfo h;
        if (!q4kv_parse_header(hdr, &h)) { fclose(f); continue; }
        if (h.ver != Q4KV_CACHE_VERSION || h.hdr != Q4KV_CACHE_HDR) {
            fprintf(stderr, "kv_cache: skip path=%s reason=version_or_header\n", path);
            fclose(f); continue;
        }
        if (h.model_hash != model_hash) {
            fprintf(stderr, "kv_cache: skip path=%s reason=model_mismatch file=%016llx current=%016llx\n", path, (unsigned long long)h.model_hash, (unsigned long long)model_hash);
            fclose(f); continue;
        }
        if (h.cfg_hash != cfg_hash) {
            fprintf(stderr, "kv_cache: skip path=%s reason=kv_settings_mismatch file=%016llx current=%016llx\n", path, (unsigned long long)h.cfg_hash, (unsigned long long)cfg_hash);
            fclose(f); continue;
        }
        if (h.n_tokens == 0ULL || h.n_tokens > g_maxseq || h.maxseq != g_maxseq || h.nslots != g_kv_nslots
            || h.nv != (uint64_t)logits_len || h.states != (uint64_t)states_len
            || h.conv != (uint64_t)conv_len || h.ple != (uint64_t)ple_len
            || ids_len < h.n_tokens || h.kv_bytes != q4kv_kv_payload_bytes(h.n_tokens)) {
            fprintf(stderr, "kv_cache: skip path=%s reason=shape_mismatch\n", path);
            fclose(f); continue;
        }
        if (h.n_tokens <= best || h.n_tokens > prompt_len) { fclose(f); continue; }
        uint64_t *file_ids = (uint64_t *)malloc((size_t)h.n_tokens * sizeof(uint64_t));
        if (!file_ids) { fclose(f); continue; }
        int ok = (fread(file_ids, sizeof(uint64_t), (size_t)h.n_tokens, f) == (size_t)h.n_tokens);
        fclose(f);
        if (!ok) { free(file_ids); continue; }
        uint64_t lcp = 0;
        while (lcp < h.n_tokens && file_ids[lcp] == prompt_ids[lcp]) lcp++;
        free(file_ids);
        if (lcp >= h.n_tokens) {
            best = h.n_tokens;
            snprintf(best_path, sizeof(best_path), "%s", path);
        }
    }
    closedir(dp);
    if (!best_path[0]) {
        fprintf(stderr, "kv_cache: miss dir=%s prompt_tokens=%zu inproc=%llu\n", dir, prompt_len, (unsigned long long)min_tokens);
        return 0ULL;
    }
    uint64_t t0 = q4kv_now_ns();
    uint64_t n_loaded = q4_kv_state_load_path(best_path, model_hash, ids, ids_len, logits, logits_len, states, states_len, conv, conv_len, ple, ple_len);
    if (n_loaded == 0ULL) return 0ULL;
    q4kv_touch_path(best_path);
    q4kv_prune_dir(dir, best_path, Q4KV_CACHE_MAX_FILES);
    uint64_t ms = (q4kv_now_ns() - t0) / 1000000ULL;
    fprintf(stderr, "kv_restore: ok path=%s tokens=%llu ms=%llu\n", best_path, (unsigned long long)n_loaded, (unsigned long long)ms);
    return n_loaded;
}
