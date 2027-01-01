// Engine math selection.  Deterministic math uses only IEEE-754 scalar
// operations with fixed evaluation order (no libm calls, no FMA contraction),
// so Windows x86-64 and Linux x86-64 give the same bits.  Android arm64 keeps
// the platform libm calls used by production.  Override with
// -DQ4_DET_MATH=1 (deterministic) or -DQ4_DET_MATH=0 (platform libm).
#ifndef Q4_MATH_H
#define Q4_MATH_H
#include <stdint.h>
#include <string.h>
#include <math.h>
#ifndef Q4_DET_MATH
#if defined(__aarch64__) || defined(__ARM_NEON) || defined(Q4_SIMD_NEON) || defined(__ANDROID__)
#define Q4_DET_MATH 0
#else
#define Q4_DET_MATH 1
#endif
#endif
#if Q4_DET_MATH
// Keep every engine math step separate: no FMA contraction, so x86-64 and
// arm64 give the same bits.  The engine C files use the default (on) contract
// setting, restored after these functions.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma STDC FP_CONTRACT OFF
#endif

// expf: double range reduction and an Estrin degree-9 Taylor polynomial,
// rounded once to float.  Relative error against exact exp is at most about
// half a float ULP; all operations are separated so no FMA can fuse.
static inline float q4_expf(float x) {
    if (x != x) return x;
    if (x > 88.72284f) {
        uint32_t ib = 0x7f800000u;
        float inf;
        memcpy(&inf, &ib, 4);
        return inf;
    }
    if (x < -104.0f) return 0.0f;
    double xd = (double)x;
    double y = xd * 1.4426950408889634;
    double yr = y < 0.0 ? y - 0.5 : y + 0.5;
    int32_t k = (int32_t)yr;
    double kd = (double)k;
    double t0 = kd * 0.6931471803691238;
    double r = xd - t0;
    double t1 = kd * 1.9082149292705877e-10;
    r = r - t1;
    double r2 = r * r;
    double r4 = r2 * r2;
    double b0 = r * 1.0;
    b0 = 1.0 + b0;
    double b1 = r * 1.6666666666666666e-1;
    b1 = 5.0000000000000000e-1 + b1;
    double b2 = r * 8.3333333333333332e-3;
    b2 = 4.1666666666666664e-2 + b2;
    double b3 = r * 1.9841269841269841e-4;
    b3 = 1.3888888888888889e-3 + b3;
    double b4 = r * 2.7557319223985893e-6;
    b4 = 2.4801587301587302e-5 + b4;
    double b01 = b1 * r2;
    b01 = b0 + b01;
    double b23 = b3 * r2;
    b23 = b2 + b23;
    double t2 = b4 * r4;
    b23 = b23 + t2;
    double t3 = b23 * r4;
    double p = b01 + t3;
    uint64_t sb = (uint64_t)(k + 1023) << 52;
    double s;
    memcpy(&s, &sb, 8);
    double v = p * s;
    return (float)v;
}

// double exp for the PPL log-sum-exp score.  Range reduction by ln2,
// degree-13 Taylor Horner in double, then 2^k scaling.
static inline double q4_exp_d(double x) {
    if (x != x) return x;
    if (x >= 709.782712893384) {
        uint64_t ib = 0x7ff0000000000000ULL;
        double inf;
        memcpy(&inf, &ib, 8);
        return inf;
    }
    if (x <= -745.1332191019411) return 0.0;
    double y = x * 1.4426950408889634;
    double yr = y < 0.0 ? y - 0.5 : y + 0.5;
    int64_t k = (int64_t)yr;
    double kd = (double)k;
    double t0 = kd * 0.6931471803691238;
    double r = x - t0;
    double t1 = kd * 1.9082149292705877e-10;
    r = r - t1;
    double p = 1.6059043836821613e-10;
    p = p * r;
    p = p + 2.0876756987868100e-9;
    p = p * r;
    p = p + 2.5052108385441720e-8;
    p = p * r;
    p = p + 2.7557319223985890e-7;
    p = p * r;
    p = p + 2.7557319223985893e-6;
    p = p * r;
    p = p + 2.4801587301587302e-5;
    p = p * r;
    p = p + 1.9841269841269841e-4;
    p = p * r;
    p = p + 1.3888888888888889e-3;
    p = p * r;
    p = p + 8.3333333333333332e-3;
    p = p * r;
    p = p + 4.1666666666666664e-2;
    p = p * r;
    p = p + 1.6666666666666666e-1;
    p = p * r;
    p = p + 5.0000000000000000e-1;
    p = p * r;
    p = p + 1.0;
    p = p * r;
    p = p + 1.0;
    if (k > 1023) {
        uint64_t ib = 0x7ff0000000000000ULL;
        double inf;
        memcpy(&inf, &ib, 8);
        return inf;
    }
    if (k < -1022) {
        int64_t k2 = k + 1022;
        if (k2 < -1022) return 0.0;
        uint64_t b1 = (uint64_t)(-1022 + 1023) << 52;
        double s1;
        memcpy(&s1, &b1, 8);
        p = p * s1;
        uint64_t b2 = (uint64_t)(k2 + 1023) << 52;
        double s2;
        memcpy(&s2, &b2, 8);
        return p * s2;
    }
    uint64_t sb = (uint64_t)(k + 1023) << 52;
    double s;
    memcpy(&s, &sb, 8);
    return p * s;
}

// double natural log for the PPL score.  Range reduction to m in
// [sqrt(1/2), sqrt(2)] then atanh series in u = (m-1)/(m+1).
static inline double q4_log_d(double x) {
    if (x != x) return x;
    uint64_t bits;
    memcpy(&bits, &x, 8);
    if ((bits & 0x7fffffffffffffffULL) == 0) {
        uint64_t nb = 0xfff0000000000000ULL;
        double ninf;
        memcpy(&ninf, &nb, 8);
        return ninf;
    }
    if (x < 0.0) {
        uint64_t nb = 0x7ff8000000000000ULL;
        double nanv;
        memcpy(&nanv, &nb, 8);
        return nanv;
    }
    if ((bits & 0x7fffffffffffffffULL) >= 0x7ff0000000000000ULL) return x;
    int64_t e = (int64_t)((bits >> 52) & 0x7ffu) - 1023;
    uint64_t mb = (bits & 0x000fffffffffffffULL) | 0x3ff0000000000000ULL;
    double m;
    memcpy(&m, &mb, 8);
    if (m > 1.4142135623730951) {
        m = m * 0.5;
        e += 1;
    }
    double z = m - 1.0;
    double den = 2.0 + z;
    double u = z / den;
    double u2 = u * u;
    double sum = 1.0 / 25.0;
    sum = sum * u2;
    sum = sum + 1.0 / 23.0;
    sum = sum * u2;
    sum = sum + 1.0 / 21.0;
    sum = sum * u2;
    sum = sum + 1.0 / 19.0;
    sum = sum * u2;
    sum = sum + 1.0 / 17.0;
    sum = sum * u2;
    sum = sum + 1.0 / 15.0;
    sum = sum * u2;
    sum = sum + 1.0 / 13.0;
    sum = sum * u2;
    sum = sum + 1.0 / 11.0;
    sum = sum * u2;
    sum = sum + 1.0 / 9.0;
    sum = sum * u2;
    sum = sum + 1.0 / 7.0;
    sum = sum * u2;
    sum = sum + 1.0 / 5.0;
    sum = sum * u2;
    sum = sum + 1.0 / 3.0;
    sum = sum * u2;
    sum = sum + 1.0;
    double lm = u * sum;
    lm = lm * 2.0;
    double ed = (double)e;
    double el = ed * 0.6931471805599453;
    return el + lm;
}

// float log1p for softplus (input is q4_expf(y), so x >= 0 in engine use).
static inline float q4_log1pf(float x) {
    if (x != x) return x;
    if (x <= -1.0f) {
        uint32_t nb = 0xff800000u;
        float ninf;
        memcpy(&ninf, &nb, 4);
        return ninf;
    }
    double d = (double)x;
    if (d < 1.0e-4) {
        double r = d * 0.3333333333333333;
        r = r * d;
        r = 0.5 - r;
        r = r * d;
        r = d - r;
        return (float)r;
    }
    double one = 1.0 + d;
    return (float)q4_log_d(one);
}

#if defined(__clang__)
#pragma clang fp contract(on)
#elif defined(__GNUC__)
#pragma STDC FP_CONTRACT ON
#endif
#else
#define q4_expf(x) expf(x)
#define q4_exp_d(x) exp(x)
#define q4_log_d(x) log(x)
#define q4_log1pf(x) log1pf(x)
#endif

#endif
