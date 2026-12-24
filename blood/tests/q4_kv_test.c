#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include "../src/q4_kv.c"

static float val(uint32_t s) {
    s = s * 1664525u + 1013904223u;
    return ((float)((s >> 8) & 0xffffu) / 32768.0f) - 1.0f;
}

int main(void) {
    enum { N = 256 };
    float k[N], v[N], q[N], tmp[N], kf[N], vf[N], accq[N], accf[N], scoreq[4], scoref[4];
    uint8_t kp[N / 32 * 18], vp[N / 32 * 18];
    uint32_t s = 7u;
    for (int i = 0; i < N; i++) { k[i] = val(s); v[i] = val(s); q[i] = val(s); }
    q4_kv_pack_q4_0(k, kp, N);
    q4_kv_pack_q4_0(v, vp, N);
    q4_kv_unpack_q4_0(kp, kf, N);
    q4_kv_unpack_q4_0(vp, vf, N);
    float maxerr = 0.0f, maxval = 0.0f;
    for (int i = 0; i < N; i++) {
        float e = fabsf(k[i] - kf[i]); if (e > maxerr) maxerr = e;
        if (fabsf(k[i]) > maxval) maxval = fabsf(k[i]);
        if (fabsf(v[i] - vf[i]) > maxerr) maxerr = fabsf(v[i] - vf[i]);
    }
    float dotq = q4_kv_dot_q4_0(q, kp, N), dotf = 0.0f;
    for (int i = 0; i < N; i++) { dotf += q[i] * k[i]; accq[i] = 0.0f; accf[i] = 0.0f; }
    q4_kv_axpy_q4_0(0.5f, vp, accq, N);
    for (int i = 0; i < N; i++) accf[i] = 0.5f * v[i];
    float maxacc = 0.0f;
    for (int i = 0; i < N; i++) { float e = fabsf(accq[i] - accf[i]); if (e > maxacc) maxacc = e; }
    float mxq = -1e30f, mxf = -1e30f;
    for (int h = 0; h < 4; h++) {
        scoreq[h] = q4_kv_dot_q4_0(q, kp, N) * 0.0625f;
        scoref[h] = dotf * 0.0625f;
        if (scoreq[h] > mxq) mxq = scoreq[h];
        if (scoref[h] > mxf) mxf = scoref[h];
    }
    float sq = 0.0f, sf = 0.0f;
    for (int h = 0; h < 4; h++) { sq += expf(scoreq[h] - mxq); sf += expf(scoref[h] - mxf); }
    float p = expf(scoreq[0] - mxq) / sq;
    int ok = maxerr <= maxval / 7.0f * 1.20f && fabsf(dotq - dotf) <= fabsf(dotf) * 0.08f + 1e-6f && maxacc <= maxval * 0.08f + 1e-6f && p >= 0.0f && p <= 1.0f;
    printf("max_abs_quant_error=%.6f max_abs=%.6f\n", maxerr, maxval);
    printf("dot_f32=%.6f dot_q4=%.6f rel_diff=%.5f\n", dotf, dotq, fabsf(dotq - dotf) / (fabsf(dotf) + 1e-9f));
    printf("axpy_max_abs_diff=%.6f softmax_prob=%.6f ratio_limit=%.6f\n", maxacc, p, maxval / 7.0f * 1.20f);
    printf("%s\n", ok ? "PASS q4_0 KV math check" : "FAIL q4_0 KV math check");
    return ok ? 0 : 1;
}
