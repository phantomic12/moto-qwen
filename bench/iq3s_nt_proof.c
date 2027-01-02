/* PC proof for docs/qwen4-prefill-breakthroughs.md
 * Compares three IQ3_S x q8_K row-dot schedules on synthetic data:
 *   A: current-like 4-token tiles (decode each 64-weight group once per tile)
 *   B: decode each row once to int8, then dot all tokens of the expert
 *   C: decode 4 rows once, then loop tokens and share the activation load
 *      across the 4 rows.
 * The exact IQ3_S block layout and arithmetic order follow
 * blood/src/q4_extra_impl.inc q4_dot_iq3s_q8_row_nt.
 * Build (Windows x86 host):
 *   cmd //c "C:\Users\Yoav\temp\blood\env.cmd clang -O3 -mavx2 bench/iq3s_nt_proof.c -o bin/iq3s_nt_proof.exe"
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <immintrin.h>
#include <windows.h>
#include "../blood/src/qwen4_extra_grids.inc"

#define NROWS 512
#define NBLK 8
#define ROWB (NBLK * 110)

static inline float half_to_float(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            float v = (float)m * (1.0f / 16777216.0f);
            float out;
            memcpy(&out, &v, 4);
            f = ((uint32_t)(s ? -1.0f : 1.0f) & 0x80000000u) | ((uint32_t)(*(uint32_t *)&out) & 0x7fffffffu);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static inline int32_t dot32_avx2(const int8_t *w, const int8_t *a) {
    __m128i w0 = _mm_loadu_si128((const __m128i *)w);
    __m128i w1 = _mm_loadu_si128((const __m128i *)(w + 16));
    __m128i a0 = _mm_loadu_si128((const __m128i *)a);
    __m128i a1 = _mm_loadu_si128((const __m128i *)(a + 16));
    __m256i p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w0), _mm256_cvtepi8_epi16(a0));
    __m256i p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w1), _mm256_cvtepi8_epi16(a1));
    __m256i p = _mm256_add_epi32(p0, p1);
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline void block_scales(const uint8_t *blk, uint8_t sc[8]) {
    for (int i = 0; i < 4; ++i) {
        sc[i]     = (uint8_t)(2u * (blk[106 + i] & 0x0fu) + 1u);
        sc[i + 4] = (uint8_t)(2u * (blk[106 + i] >> 4) + 1u);
    }
}

/* Decode 64 IQ3_S weights for one ib32 pair (it = 0..3) of a 256-weight block. */
static inline void decode_iter(const uint8_t *blk, int it, int8_t out[64]) {
    const uint8_t *qs = blk + 2 + 16 * it;
    const uint8_t *qh = blk + 66;
    const uint16_t *signs = (const uint16_t *)(blk + 74) + 4 * it;
    uint32_t g[16];
    uint32_t b0 = qh[2 * it], b1 = qh[2 * it + 1];
    for (int k = 0; k < 8; ++k) {
        uint32_t i0 = (uint32_t)qs[k] | (((b0 >> k) & 1u) << 8);
        uint32_t i1 = (uint32_t)qs[8 + k] | (((b1 >> k) & 1u) << 8);
        g[k] = Q4_IQ3S_GRID[i0];
        g[8 + k] = Q4_IQ3S_GRID[i1];
    }
    for (int a = 0; a < 4; ++a) {
        uint16_t sg = signs[a];
        for (int e = 0; e < 4; ++e) {
            uint32_t v = g[4 * a + e];
            for (int b = 0; b < 4; ++b) {
                int idx = 16 * a + 4 * e + b;
                int sbit = 4 * e + b;
                int w = (int)(int8_t)((v >> (8 * b)) & 0xffu);
                int w2 = ((sg >> sbit) & 1u) ? -w : w;
                out[idx] = (int8_t)w2;
            }
        }
    }
}

typedef struct {
    int8_t w[2048];
    uint8_t sc[8][8];
    float d[8];
} DecRow;

static inline void decode_row(const uint8_t *row, DecRow *dr) {
    for (int bi = 0; bi < 8; ++bi) {
        const uint8_t *blk = row + bi * 110;
        dr->d[bi] = half_to_float((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
        block_scales(blk, dr->sc[bi]);
        for (int it = 0; it < 4; ++it)
            decode_iter(blk, it, dr->w + bi * 256 + it * 64);
    }
}

static float dot_dec_row(const DecRow *dr, const int8_t *a, const float *qd) {
    double sumf = 0.0;
    for (int bi = 0; bi < 8; ++bi) {
        int32_t sumi1 = 0, sumi2 = 0;
        for (int it = 0; it < 4; ++it) {
            const int8_t *w = dr->w + bi * 256 + it * 64;
            const int8_t *ap = a + bi * 256 + it * 64;
            sumi1 += dot32_avx2(w, ap) * (int32_t)dr->sc[bi][it];
            sumi2 += dot32_avx2(w + 32, ap + 32) * (int32_t)dr->sc[bi][it + 4];
        }
        float d = dr->d[bi] * qd[bi];
        sumf += (double)d * (double)(sumi1 + sumi2);
    }
    return (float)sumf;
}

/* A: current 4-token tile schedule, one row. */
static void row_tile4(const uint8_t *row, const int8_t *q8, const float *qd,
                      int nt, float *out) {
    double sumf[4] = {0, 0, 0, 0};
    for (int bi = 0; bi < 8; ++bi) {
        const uint8_t *blk = row + bi * 110;
        float db = half_to_float((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
        uint8_t sc[8];
        block_scales(blk, sc);
        int32_t sumi1[4] = {0, 0, 0, 0}, sumi2[4] = {0, 0, 0, 0};
        for (int it = 0; it < 4; ++it) {
            int8_t w[64];
            decode_iter(blk, it, w);
            int32_t s1 = (int32_t)sc[it], s2 = (int32_t)sc[it + 4];
            for (int t = 0; t < nt; ++t) {
                const int8_t *ap = q8 + t * 2048 + bi * 256 + it * 64;
                sumi1[t] += dot32_avx2(w, ap) * s1;
                sumi2[t] += dot32_avx2(w + 32, ap + 32) * s2;
            }
        }
        for (int t = 0; t < nt; ++t) {
            float d = db * qd[t * 8 + bi];
            sumf[t] += (double)d * (double)(sumi1[t] + sumi2[t]);
        }
    }
    for (int t = 0; t < nt; ++t) out[t] = (float)sumf[t];
}

static double now_ms(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1000.0 / (double)f.QuadPart;
}

int main(void) {
    uint8_t *rows = (uint8_t *)malloc((size_t)NROWS * ROWB);
    int8_t *q8 = (int8_t *)malloc((size_t)64 * 2048);
    float *qd = (float *)malloc((size_t)64 * 8 * sizeof(float));
    DecRow *all = (DecRow *)malloc((size_t)NROWS * sizeof(DecRow));
    if (!rows || !q8 || !qd || !all) { fprintf(stderr, "oom\n"); return 1; }
    uint32_t st = 123456789u;
    for (size_t i = 0; i < (size_t)NROWS * ROWB; ++i) {
        st = st * 1664525u + 1013904223u;
        rows[i] = (uint8_t)(st >> 24);
    }
    for (int r = 0; r < NROWS; ++r) {
        for (int bi = 0; bi < NBLK; ++bi) {
            uint8_t *blk = rows + (size_t)r * ROWB + bi * 110;
            uint16_t hb = (uint16_t)(0x1c00 + ((r * 7 + bi * 13) & 0x3ff));
            blk[0] = (uint8_t)(hb & 0xff);
            blk[1] = (uint8_t)(hb >> 8);
        }
    }
    for (int t = 0; t < 64; ++t) {
        for (int i = 0; i < 2048; ++i) {
            st = st * 1664525u + 1013904223u;
            q8[t * 2048 + i] = (int8_t)(((int)(st >> 24) % 41) - 20);
        }
        for (int b = 0; b < 8; ++b) {
            st = st * 1664525u + 1013904223u;
            qd[t * 8 + b] = 0.005f + (float)((st >> 24) & 0xff) * 1e-5f;
        }
    }

    const int Ns[4] = {4, 14, 40, 58};
    for (int ni = 0; ni < 4; ++ni) {
        int N = Ns[ni];
        float *outA = (float *)malloc((size_t)N * NROWS * sizeof(float));
        float *outB = (float *)malloc((size_t)N * NROWS * sizeof(float));
        float *outC = (float *)malloc((size_t)N * NROWS * sizeof(float));
        int reps = N <= 4 ? 60 : (N <= 14 ? 30 : 12);

        double t0 = now_ms();
        for (int rep = 0; rep < reps; ++rep) {
            for (int r = 0; r < NROWS; ++r) {
                for (int base = 0; base < N; base += 4) {
                    int nt = N - base < 4 ? N - base : 4;
                    float tmp[4];
                    row_tile4(rows + (size_t)r * ROWB, q8 + base * 2048, qd + base * 8, nt, tmp);
                    for (int t = 0; t < nt; ++t) outA[(base + t) * NROWS + r] = tmp[t];
                }
            }
        }
        double tA = (now_ms() - t0) / reps;

        t0 = now_ms();
        for (int rep = 0; rep < reps; ++rep) {
            DecRow dr;
            for (int r = 0; r < NROWS; ++r) {
                decode_row(rows + (size_t)r * ROWB, &dr);
                for (int t = 0; t < N; ++t)
                    outB[t * NROWS + r] = dot_dec_row(&dr, q8 + t * 2048, qd + t * 8);
            }
        }
        double tB = (now_ms() - t0) / reps;

        t0 = now_ms();
        for (int rep = 0; rep < reps; ++rep) {
            for (int rg = 0; rg < NROWS; rg += 4) {
                DecRow dr[4];
                for (int r = 0; r < 4; ++r) decode_row(rows + (size_t)(rg + r) * ROWB, &dr[r]);
                for (int t = 0; t < N; ++t) {
                    const int8_t *a = q8 + t * 2048;
                    const float *q = qd + t * 8;
                    double sumf[4] = {0, 0, 0, 0};
                    for (int bi = 0; bi < 8; ++bi) {
                        int32_t s1v[4] = {0, 0, 0, 0}, s2v[4] = {0, 0, 0, 0};
                        for (int it = 0; it < 4; ++it) {
                            const int8_t *ap = a + bi * 256 + it * 64;
                            for (int r = 0; r < 4; ++r) {
                                const int8_t *w = dr[r].w + bi * 256 + it * 64;
                                s1v[r] += dot32_avx2(w, ap) * (int32_t)dr[r].sc[bi][it];
                                s2v[r] += dot32_avx2(w + 32, ap + 32) * (int32_t)dr[r].sc[bi][it + 4];
                            }
                        }
                        for (int r = 0; r < 4; ++r) {
                            float d = dr[r].d[bi] * q[bi];
                            sumf[r] += (double)d * (double)(s1v[r] + s2v[r]);
                        }
                    }
                    for (int r = 0; r < 4; ++r) outC[t * NROWS + rg + r] = (float)sumf[r];
                }
            }
        }
        double tC = (now_ms() - t0) / reps;

        int eqB = 1, eqC = 1, badB = 0, badC = 0;
        double maxB = 0.0, maxC = 0.0;
        for (int i = 0; i < N * NROWS; ++i) {
            if (memcmp(&outA[i], &outB[i], 4) != 0) { eqB = 0; if (badB++ < 3) printf("  B diff i=%d A=%.9g B=%.9g\n", i, outA[i], outB[i]); }
            if (memcmp(&outA[i], &outC[i], 4) != 0) { eqC = 0; if (badC++ < 3) printf("  C diff i=%d A=%.9g C=%.9g\n", i, outA[i], outC[i]); }
            double db = outA[i] - outB[i]; if (db < 0) db = -db; if (db > maxB) maxB = db;
            double dc = outA[i] - outC[i]; if (dc < 0) dc = -dc; if (dc > maxC) maxC = dc;
        }
        double macs = (double)NROWS * N * 2048.0;
        printf("N=%2d  A_tile4 %7.3f ms   B_decode1 %7.3f ms (%.2fx)   C_decode1_4rows %7.3f ms (%.2fx)   B_exact=%d(max %.3g) C_exact=%d(max %.3g)   A_gmac_s=%.1f\n",
               N, tA, tB, tA / tB, tC, tA / tC, eqB, maxB, eqC, maxC, macs / (tA * 1e6));
        free(outA); free(outB); free(outC);
    }

    /* Decode-only and dot-only cost of the baseline row (512 rows). */
    double t0 = now_ms();
    for (int r = 0; r < NROWS; ++r) decode_row(rows + (size_t)r * ROWB, &all[r]);
    double tDecAll = now_ms() - t0;
    volatile float sink = 0.0f;
    t0 = now_ms();
    for (int rep = 0; rep < 20; ++rep) {
        float acc = 0.0f;
        for (int r = 0; r < NROWS; ++r)
            acc += dot_dec_row(&all[r], q8, qd);
        sink = acc;
    }
    double tDotOne = (now_ms() - t0) / 20.0;
    printf("decode-only 512 rows: %.3f ms; one-token dot on decoded 512 rows: %.3f ms; decode/dot ratio=%.2f (sink %.3g)\n",
           tDecAll, tDotOne, tDecAll / tDotOne, (double)sink);
    free(rows); free(q8); free(qd); free(all);
    return 0;
}
