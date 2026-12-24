// q4_0 KV cache helpers: 32 values per 18-byte block (fp16 scale + 16 nibbles).
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <time.h>

extern void q4_prof_add(uint64_t slot, uint64_t ns);
static int q4kv_prof_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("Q4_PROFILE");
        on = (e && *e && *e != '0') ? 1 : 0;
    }
    return on;
}
static uint64_t q4kv_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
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
    if (pf) q4_prof_add(13u, q4kv_now_ns() - pt0);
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
    if (pf) q4_prof_add(13u, q4kv_now_ns() - pt0);
}

static uint8_t *g_kq=NULL,*g_vq=NULL; static uint64_t g_maxseq=0;
void q4_kv_cache_init(uint64_t nslots,uint64_t maxseq){size_t nb=(size_t)nslots*2u*256u/32u;g_maxseq=maxseq;g_kq=(uint8_t*)calloc(nb*(size_t)maxseq*18u,1);g_vq=(uint8_t*)calloc(nb*(size_t)maxseq*18u,1);}
static size_t po(uint64_t slot,uint64_t kvh,uint64_t pos,uint64_t nb){return (((size_t)(slot*2u+kvh)*(size_t)g_maxseq+(size_t)pos)*(size_t)nb)*18u;}
void q4_kv_cache_store(int is_v,uint64_t slot,uint64_t kvh,uint64_t pos,const float *src,size_t srclen,uint64_t off,uint64_t n){(void)srclen;uint8_t *b=(is_v?g_vq:g_kq);if(b)q4_kv_pack_q4_0(src+off,b+po(slot,kvh,pos,n/32u),n);}
float q4_kv_cache_dot_k(uint64_t slot,uint64_t kvh,uint64_t pos,const float *q,size_t qlen,uint64_t off,uint64_t n){(void)qlen;if(!g_kq)return 0.0f;return q4_kv_dot_q4_0(q+off,g_kq+po(slot,kvh,pos,n/32u),n);}
void q4_kv_cache_axpy_v(uint64_t slot,uint64_t kvh,uint64_t pos,float p,float *acc,size_t acclen,uint64_t off,uint64_t n){(void)acclen;if(!g_vq)return;q4_kv_axpy_q4_0(p,g_vq+po(slot,kvh,pos,n/32u),acc+off,n);}
