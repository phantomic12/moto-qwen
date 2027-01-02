/* ---- Generic quant support for non-production model layouts ------------- */
static uint64_t g_xtype_ns[32];
static uint64_t g_xtype_bytes[32];
static uint64_t g_xtype_calls[32];
static double g_xtype_macs[32];
static void q4_xtype_prof_add(uint32_t ty, uint64_t ns, uint64_t bytes, double macs) {
    if (ty < 32u) {
        g_xtype_ns[ty] += ns;
        g_xtype_bytes[ty] += bytes;
        g_xtype_calls[ty] += 1u;
        g_xtype_macs[ty] += macs;
    }
}
enum {
    Q4_T_F32 = 0, Q4_T_Q8_0 = 8, Q4_T_Q4_K = 12, Q4_T_Q5_K = 13, Q4_T_Q6_K = 14,
    Q4_T_IQ2_XXS = 16, Q4_T_IQ2_XS = 17, Q4_T_IQ3_XXS = 18, Q4_T_IQ1_S = 19,
    Q4_T_IQ4_NL = 20, Q4_T_IQ3_S = 21, Q4_T_IQ2_S = 22, Q4_T_IQ4_XS = 23,
    Q4_T_IQ1_M = 29, Q4_T_BF16 = 30
};

static uint64_t q4_gen_bpb(uint32_t ty) {
    switch (ty) {
        case Q4_T_Q8_0: return 34u;
        case Q4_T_Q4_K: return 144u;
        case Q4_T_Q5_K: return 176u;
        case Q4_T_Q6_K: return 210u;
        case Q4_T_IQ2_XXS: return 66u;
        case Q4_T_IQ2_XS: return 74u;
        case Q4_T_IQ3_XXS: return 98u;
        case Q4_T_IQ1_S: return 50u;
        case Q4_T_IQ4_NL: return 18u;
        case Q4_T_IQ3_S: return 110u;
        case Q4_T_IQ2_S: return 82u;
        case Q4_T_IQ4_XS: return 136u;
        case Q4_T_IQ1_M: return 56u;
        case Q4_T_BF16: return 2u;
        case Q4_T_F32: return 4u;
        default: return 0u;
    }
}

static uint64_t q4_gen_row_bytes(uint32_t ty, uint64_t cols) {
    if (ty == Q4_T_F32) return cols * 4u;
    if (ty == Q4_T_BF16) return cols * 2u;
    if (ty == Q4_T_Q8_0) return (cols / 32u) * 34u;
    if (ty == Q4_T_IQ4_NL) return (cols / 32u) * 18u;
    return (cols / 256u) * q4_gen_bpb(ty);
}

static Q4_TARGET void q4_dequant_block_256(uint32_t ty, const uint8_t *blk, float *y) {
    if (ty == Q4_T_IQ4_XS) {
        const float d = q4_f16_to_f32(q4_ld16(blk));
        const uint16_t sh = q4_ld16(blk + 2u);
        const uint8_t *sl = blk + 4u;
        const uint8_t *qs = blk + 8u;
        for (uint32_t ib = 0; ib < 8u; ++ib) {
            const int ls = (int)((sl[ib / 2u] >> (4u * (ib % 2u))) & 0xfu) | (int)(((sh >> (2u * ib)) & 3u) << 4);
            const float dl = d * (float)(ls - 32);
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint8_t q = qs[j];
                y[ib * 32u + j] = dl * (float)Q4_KVALUES_IQ4NL[q & 15u];
                y[ib * 32u + j + 16u] = dl * (float)Q4_KVALUES_IQ4NL[q >> 4];
            }
            qs += 16u;
        }
    } else if (ty == Q4_T_Q6_K) {
        const float d = q4_f16_to_f32(q4_ld16(blk + 208u));
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128u;
        const int8_t *sc = (const int8_t *)(blk + 192u);
        for (uint32_t n = 0; n < 2u; ++n) {
            for (uint32_t l = 0; l < 32u; ++l) {
                const int is = (int)(l / 16u);
                const int q1 = (int)((ql[l] & 0xfu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int q2 = (int)((ql[l + 32u] & 0xfu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int q4 = (int)((ql[l + 32u] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                y[n * 128u + l + 0u] = d * (float)sc[is + 0] * (float)q1;
                y[n * 128u + l + 32u] = d * (float)sc[is + 2] * (float)q2;
                y[n * 128u + l + 64u] = d * (float)sc[is + 4] * (float)q3;
                y[n * 128u + l + 96u] = d * (float)sc[is + 6] * (float)q4;
            }
            ql += 64u; qh += 32u; sc += 8u;
        }
    } else if (ty == Q4_T_IQ2_S) {
        const float d = q4_f16_to_f32(q4_ld16(blk));
        const uint8_t *qs = blk + 2u;
        const uint8_t *qh = blk + 66u;
        const uint8_t *scales = blk + 74u;
        const uint8_t *signs = qs + 32u;
        for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
            const float db0 = d * (0.5f + (float)(scales[ib32] & 0xfu)) * 0.25f;
            const float db1 = d * (0.5f + (float)(scales[ib32] >> 4)) * 0.25f;
            for (uint32_t l = 0; l < 4u; ++l) {
                const float dl = (l < 2u) ? db0 : db1;
                const uint32_t gi = (uint32_t)qs[l] | (uint32_t)((qh[ib32] << (8 - 2 * l)) & 0x300);
                const uint8_t *grid = (const uint8_t *)(Q4_IQ2S_GRID + gi);
                for (uint32_t j = 0; j < 8u; ++j) {
                    y[ib32 * 32u + l * 8u + j] = dl * (float)grid[j] *
                        ((signs[l] & Q4_KMASK_IQ2XS[j]) ? -1.0f : 1.0f);
                }
            }
            qs += 4u; signs += 4u;
        }
    } else if (ty == Q4_T_IQ3_S) {
        const float d = q4_f16_to_f32(q4_ld16(blk));
        const uint8_t *qs = blk + 2u;
        const uint8_t *qh = blk + 66u;
        const uint8_t *signs = blk + 74u;
        const uint8_t *scales = blk + 106u;
        uint32_t yoff = 0u;
        for (uint32_t ib32 = 0; ib32 < 8u; ib32 += 2u) {
            const float db1 = d * (1.0f + 2.0f * (float)(scales[ib32 / 2u] & 0xfu));
            const float db2 = d * (1.0f + 2.0f * (float)(scales[ib32 / 2u] >> 4));
            for (uint32_t l = 0; l < 4u; ++l) {
                const uint32_t i1 = (uint32_t)qs[2u * l] | (uint32_t)((qh[0] << (8 - 2 * (int)l)) & 256);
                const uint32_t i2 = (uint32_t)qs[2u * l + 1u] | (uint32_t)((qh[0] << (7 - 2 * (int)l)) & 256);
                const uint8_t *g1 = (const uint8_t *)(Q4_IQ3S_GRID + i1);
                const uint8_t *g2 = (const uint8_t *)(Q4_IQ3S_GRID + i2);
                for (uint32_t j = 0; j < 4u; ++j) {
                    y[yoff + j] = db1 * (float)g1[j] * ((signs[l] & Q4_KMASK_IQ2XS[j]) ? -1.0f : 1.0f);
                    y[yoff + j + 4u] = db1 * (float)g2[j] * ((signs[l] & Q4_KMASK_IQ2XS[j + 4u]) ? -1.0f : 1.0f);
                }
                yoff += 8u;
            }
            qs += 8u; signs += 4u;
            for (uint32_t l = 0; l < 4u; ++l) {
                const uint32_t i1 = (uint32_t)qs[2u * l] | (uint32_t)((qh[1] << (8 - 2 * (int)l)) & 256);
                const uint32_t i2 = (uint32_t)qs[2u * l + 1u] | (uint32_t)((qh[1] << (7 - 2 * (int)l)) & 256);
                const uint8_t *g1 = (const uint8_t *)(Q4_IQ3S_GRID + i1);
                const uint8_t *g2 = (const uint8_t *)(Q4_IQ3S_GRID + i2);
                for (uint32_t j = 0; j < 4u; ++j) {
                    y[yoff + j] = db2 * (float)g1[j] * ((signs[l] & Q4_KMASK_IQ2XS[j]) ? -1.0f : 1.0f);
                    y[yoff + j + 4u] = db2 * (float)g2[j] * ((signs[l] & Q4_KMASK_IQ2XS[j + 4u]) ? -1.0f : 1.0f);
                }
                yoff += 8u;
            }
            qh += 2u; qs += 8u; signs += 4u;
        }
    } else if (ty == Q4_T_IQ3_XXS) {
        const float d = q4_f16_to_f32(q4_ld16(blk));
        const uint8_t *qs = blk + 2u;
        const uint8_t *ss = blk + 66u;
        for (uint32_t ib32 = 0; ib32 < 8u; ++ib32) {
            const uint32_t aux32 = q4_ld32(ss + 4u * ib32);
            const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            for (uint32_t l = 0; l < 4u; ++l) {
                const uint8_t signs = Q4_KSIGNS_IQ2XS[(aux32 >> (7u * l)) & 127u];
                const uint8_t *g1 = (const uint8_t *)(Q4_IQ3XXS_GRID + qs[2u * l]);
                const uint8_t *g2 = (const uint8_t *)(Q4_IQ3XXS_GRID + qs[2u * l + 1u]);
                for (uint32_t j = 0; j < 4u; ++j) {
                    y[ib32 * 32u + l * 8u + j] = db * (float)g1[j] *
                        ((signs & Q4_KMASK_IQ2XS[j]) ? -1.0f : 1.0f);
                    y[ib32 * 32u + l * 8u + j + 4u] = db * (float)g2[j] *
                        ((signs & Q4_KMASK_IQ2XS[j + 4u]) ? -1.0f : 1.0f);
                }
            }
            qs += 8u;
        }
    } else if (ty == Q4_T_Q4_K) {
        const float d = q4_f16_to_f32(q4_ld16(blk));
        const float dmin = q4_f16_to_f32(q4_ld16(blk + 2u));
        for (uint32_t k = 0; k < 4u; ++k) {
            int32_t sc0, mn0, sc1, mn1;
            q4_scale_min(blk, 2u * k, &sc0, &mn0);
            q4_scale_min(blk, 2u * k + 1u, &sc1, &mn1);
            const float ds0 = d * (float)sc0, dm0 = dmin * (float)mn0;
            const float ds1 = d * (float)sc1, dm1 = dmin * (float)mn1;
            const uint8_t *q = blk + 16u + 32u * k;
            for (uint32_t l = 0; l < 32u; ++l) {
                y[64u * k + l] = ds0 * (float)(q[l] & 0xfu) - dm0;
                y[64u * k + 32u + l] = ds1 * (float)(q[l] >> 4) - dm1;
            }
        }
    } else {
        for (uint32_t i = 0; i < 256u; ++i) y[i] = 0.0f;
    }
}

#if defined(Q4_USE_NEON)
static const int8_t Q4_IQ4NL_I8[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};
static inline uint32x4_t q4_gen_vld1q_u32x4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    uint32_t t[4] = {a, b, c, d};
    return vld1q_u32(t);
}

/* Fused ARM NEON dot for IQ4_XS x q8_K (same algorithm as llama.cpp ARM). */
static Q4_TARGET Q4_DOT4_TARGET float q4_dot_iq4xs_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols,
                                           const int8_t *q8, const float *qd) {
    const uint64_t nb = cols / 256u;
    const int8x16_t values = vld1q_s8(Q4_IQ4NL_I8);
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    const int32x4_t z = vdupq_n_s32(0);
    double sumf = 0.0;
    for (uint64_t bi = 0; bi < nb; ++bi) {
        const uint8_t *blk = w + row_off + bi * 136u;
        const float d = q4_f16_to_f32(q4_ld16(blk)) * qd[bi];
        const uint16_t h0 = q4_ld16(blk + 2u);
        const uint8_t *scales_l = blk + 4u;
        const uint8_t *q4 = blk + 8u;
        const int8_t *aq = q8 + bi * 256u;
        uint16_t h = h0;
        int32_t sumi1 = 0, sumi2 = 0;
        for (uint32_t ib = 0; ib < 4u; ++ib) {
            const uint8x16_t q0 = vld1q_u8(q4);
            const uint8x16_t q1 = vld1q_u8(q4 + 16u);
            q4 += 32u;
            const int8x16_t a0 = vld1q_s8(aq);
            const int8x16_t a1 = vld1q_s8(aq + 16u);
            const int8x16_t a2 = vld1q_s8(aq + 32u);
            const int8x16_t a3 = vld1q_s8(aq + 48u);
            aq += 64u;
            const int8x16_t w0 = vqtbl1q_s8(values, vandq_u8(q0, m4b));
            const int8x16_t w1 = vqtbl1q_s8(values, vshrq_n_u8(q0, 4));
            const int8x16_t w2 = vqtbl1q_s8(values, vandq_u8(q1, m4b));
            const int8x16_t w3 = vqtbl1q_s8(values, vshrq_n_u8(q1, 4));
            const int32x4_t p1 = vdotq_s32(vdotq_s32(z, w0, a0), w1, a1);
            const int32x4_t p2 = vdotq_s32(vdotq_s32(z, w2, a2), w3, a3);
            const int32_t ls1 = (int32_t)((scales_l[ib] & 0xfu) | ((h << 4) & 0x30u)) - 32;
            const int32_t ls2 = (int32_t)((scales_l[ib] >> 4) | ((h << 2) & 0x30u)) - 32;
            h >>= 4;
            sumi1 += vaddvq_s32(p1) * ls1;
            sumi2 += vaddvq_s32(p2) * ls2;
        }
        sumf += (double)d * (double)(sumi1 + sumi2);
    }
    return (float)sumf;
}

/* Fused ARM NEON dot for IQ2_S x q8_K (same algorithm as llama.cpp ARM). */
static Q4_TARGET Q4_DOT4_TARGET float q4_dot_iq2s_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols,
                                          const int8_t *q8, const float *qd) {
    static const uint8_t k_mask1[32] = {
        0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00, 0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,
        0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02, 0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03 };
    static const uint8_t k_mask2[16] = {1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
    const uint8x16_t mask2 = vld1q_u8(k_mask2);
    const uint8x16_t mask1_lo = vld1q_u8(k_mask1);
    const uint8x16_t mask1_hi = vld1q_u8(k_mask1 + 16);
    const uint8x16_t m1 = vdupq_n_u8(1);
    const int32x4_t vzero = vdupq_n_s32(0);
    const uint64_t nb = cols / 256u;
    double sumf = 0.0;
    for (uint64_t bi = 0; bi < nb; ++bi) {
        const uint8_t *blk = w + row_off + bi * 82u;
        const float d = q4_f16_to_f32(q4_ld16(blk)) * qd[bi];
        const uint8_t *qs = blk + 2u;
        const uint8_t *qh = blk + 66u;
        const uint16_t *signs = (const uint16_t *)(blk + 34u);
        const uint8_t *scales = blk + 74u;
        const int8_t *aq = q8 + bi * 256u;
        int32_t sumi1 = 0, sumi2 = 0;
        for (uint32_t ib32 = 0; ib32 < 8u; ib32 += 2u) {
            const int8x16_t a0 = vld1q_s8(aq);
            const int8x16_t a1 = vld1q_s8(aq + 16u);
            const int8x16_t a2 = vld1q_s8(aq + 32u);
            const int8x16_t a3 = vld1q_s8(aq + 48u);
            aq += 64u;
            const int8x16_t g0 = vcombine_s8(
                vld1_s8((const int8_t *)(Q4_IQ2S_GRID + (qs[0] | ((qh[ib32] << 8) & 0x300u)))),
                vld1_s8((const int8_t *)(Q4_IQ2S_GRID + (qs[1] | ((qh[ib32] << 6) & 0x300u)))));
            const int8x16_t g1 = vcombine_s8(
                vld1_s8((const int8_t *)(Q4_IQ2S_GRID + (qs[2] | ((qh[ib32] << 4) & 0x300u)))),
                vld1_s8((const int8_t *)(Q4_IQ2S_GRID + (qs[3] | ((qh[ib32] << 2) & 0x300u)))));
            const int8x16_t g2 = vcombine_s8(
                vld1_s8((const int8_t *)(Q4_IQ2S_GRID + (qs[4] | ((qh[ib32+1] << 8) & 0x300u)))),
                vld1_s8((const int8_t *)(Q4_IQ2S_GRID + (qs[5] | ((qh[ib32+1] << 6) & 0x300u)))));
            const int8x16_t g3 = vcombine_s8(
                vld1_s8((const int8_t *)(Q4_IQ2S_GRID + (qs[6] | ((qh[ib32+1] << 4) & 0x300u)))),
                vld1_s8((const int8_t *)(Q4_IQ2S_GRID + (qs[7] | ((qh[ib32+1] << 2) & 0x300u)))));
            qs += 8u;
            uint8x16_t v0 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)signs[0] | ((uint32_t)signs[1] << 16)));
            uint8x16_t v1 = vandq_u8(vqtbl1q_u8(v0, mask1_hi), mask2);
            v0 = vandq_u8(vqtbl1q_u8(v0, mask1_lo), mask2);
            v0 = vceqq_u8(v0, mask2); v1 = vceqq_u8(v1, mask2);
            const int8x16_t s0 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(v0, m1)), g0);
            const int8x16_t s1 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(v1, m1)), g1);
            v0 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)signs[2] | ((uint32_t)signs[3] << 16)));
            v1 = vandq_u8(vqtbl1q_u8(v0, mask1_hi), mask2);
            v0 = vandq_u8(vqtbl1q_u8(v0, mask1_lo), mask2);
            v0 = vceqq_u8(v0, mask2); v1 = vceqq_u8(v1, mask2);
            const int8x16_t s2 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(v0, m1)), g2);
            const int8x16_t s3 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(v1, m1)), g3);
            signs += 4u;
            const int32x4_t p1 = vdotq_s32(vzero, s0, a0);
            const int32x4_t p2 = vdotq_s32(vzero, s1, a1);
            const int32x4_t p3 = vdotq_s32(vzero, s2, a2);
            const int32x4_t p4 = vdotq_s32(vzero, s3, a3);
            sumi1 += vaddvq_s32(p1) * (1 + 2 * (int32_t)(scales[ib32] & 0xfu));
            sumi2 += vaddvq_s32(p2) * (1 + 2 * (int32_t)(scales[ib32] >> 4));
            sumi1 += vaddvq_s32(p3) * (1 + 2 * (int32_t)(scales[ib32 + 1u] & 0xfu));
            sumi2 += vaddvq_s32(p4) * (1 + 2 * (int32_t)(scales[ib32 + 1u] >> 4));
        }
        sumf += (double)d * (double)(sumi1 + sumi2);
    }
    return (float)(0.125 * sumf);
}

/* IQ2_S x q8_K for up to 4 tokens at once; grid and sign decode are shared. */
static Q4_TARGET Q4_DOT4_TARGET void q4_dot_iq2s_q8_row_nt(const uint8_t *w, uint64_t row_off, uint64_t cols,
                                          const int8_t * const *q8p, const float * const *qdp,
                                          int nt, float *out) {
    if (nt <= 0) return;
    if (nt > 4) nt = 4;
    static const uint8_t k_mask1[32] = {
        0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00, 0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,
        0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02, 0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03 };
    static const uint8_t k_mask2[16] = {1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
    const uint8x16_t mask2 = vld1q_u8(k_mask2);
    const uint8x16_t mask1_lo = vld1q_u8(k_mask1);
    const uint8x16_t mask1_hi = vld1q_u8(k_mask1 + 16);
    const uint8x16_t m1 = vdupq_n_u8(1);
    const int32x4_t vzero = vdupq_n_s32(0);
    const uint64_t nb = cols / 256u;
    double sumf[4] = {0.0, 0.0, 0.0, 0.0};
    for (uint64_t bi = 0; bi < nb; ++bi) {
        const uint8_t *blk = w + row_off + bi * 82u;
        const float db = q4_f16_to_f32(q4_ld16(blk));
        const uint8_t *qs = blk + 2u;
        const uint8_t *qh = blk + 66u;
        const uint16_t *signs = (const uint16_t *)(blk + 34u);
        const uint8_t *scales = blk + 74u;
        int32_t sumi1[4] = {0, 0, 0, 0};
        int32_t sumi2[4] = {0, 0, 0, 0};
        for (uint32_t ib32 = 0; ib32 < 8u; ib32 += 2u) {
            const int8x16_t g0 = vcombine_s8(
                vld1_s8((const int8_t *)(Q4_IQ2S_GRID + (qs[0] | ((qh[ib32] << 8) & 0x300u)))),
                vld1_s8((const int8_t *)(Q4_IQ2S_GRID + (qs[1] | ((qh[ib32] << 6) & 0x300u)))));
            const int8x16_t g1 = vcombine_s8(
                vld1_s8((const int8_t *)(Q4_IQ2S_GRID + (qs[2] | ((qh[ib32] << 4) & 0x300u)))),
                vld1_s8((const int8_t *)(Q4_IQ2S_GRID + (qs[3] | ((qh[ib32] << 2) & 0x300u)))));
            const int8x16_t g2 = vcombine_s8(
                vld1_s8((const int8_t *)(Q4_IQ2S_GRID + (qs[4] | ((qh[ib32+1] << 8) & 0x300u)))),
                vld1_s8((const int8_t *)(Q4_IQ2S_GRID + (qs[5] | ((qh[ib32+1] << 6) & 0x300u)))));
            const int8x16_t g3 = vcombine_s8(
                vld1_s8((const int8_t *)(Q4_IQ2S_GRID + (qs[6] | ((qh[ib32+1] << 4) & 0x300u)))),
                vld1_s8((const int8_t *)(Q4_IQ2S_GRID + (qs[7] | ((qh[ib32+1] << 2) & 0x300u)))));
            qs += 8u;
            uint8x16_t v0 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)signs[0] | ((uint32_t)signs[1] << 16)));
            uint8x16_t v1 = vandq_u8(vqtbl1q_u8(v0, mask1_hi), mask2);
            v0 = vandq_u8(vqtbl1q_u8(v0, mask1_lo), mask2);
            v0 = vceqq_u8(v0, mask2); v1 = vceqq_u8(v1, mask2);
            const int8x16_t s0 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(v0, m1)), g0);
            const int8x16_t s1 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(v1, m1)), g1);
            v0 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)signs[2] | ((uint32_t)signs[3] << 16)));
            v1 = vandq_u8(vqtbl1q_u8(v0, mask1_hi), mask2);
            v0 = vandq_u8(vqtbl1q_u8(v0, mask1_lo), mask2);
            v0 = vceqq_u8(v0, mask2); v1 = vceqq_u8(v1, mask2);
            const int8x16_t s2 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(v0, m1)), g2);
            const int8x16_t s3 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(v1, m1)), g3);
            signs += 4u;
            const int32_t sc1 = 1 + 2 * (int32_t)(scales[ib32] & 0xfu);
            const int32_t sc2 = 1 + 2 * (int32_t)(scales[ib32] >> 4);
            const int32_t sc3 = 1 + 2 * (int32_t)(scales[ib32 + 1u] & 0xfu);
            const int32_t sc4 = 1 + 2 * (int32_t)(scales[ib32 + 1u] >> 4);
            for (int t = 0; t < nt; ++t) {
                const int8_t *aq = q8p[t] + bi * 256u + 32u * ib32;
                const int8x16_t a0 = vld1q_s8(aq);
                const int8x16_t a1 = vld1q_s8(aq + 16u);
                const int8x16_t a2 = vld1q_s8(aq + 32u);
                const int8x16_t a3 = vld1q_s8(aq + 48u);
                const int32x4_t p1 = vdotq_s32(vzero, s0, a0);
                const int32x4_t p2 = vdotq_s32(vzero, s1, a1);
                const int32x4_t p3 = vdotq_s32(vzero, s2, a2);
                const int32x4_t p4 = vdotq_s32(vzero, s3, a3);
                sumi1[t] += vaddvq_s32(p1) * sc1;
                sumi2[t] += vaddvq_s32(p2) * sc2;
                sumi1[t] += vaddvq_s32(p3) * sc3;
                sumi2[t] += vaddvq_s32(p4) * sc4;
            }
        }
        for (int t = 0; t < nt; ++t) {
            const float d = db * qdp[t][bi];
            sumf[t] += (double)d * (double)(sumi1[t] + sumi2[t]);
        }
    }
    for (int t = 0; t < nt; ++t) out[t] = (float)(0.125 * sumf[t]);
}

/* Fused ARM NEON dot for IQ3_S x q8_K (same algorithm as llama.cpp ARM). */
static Q4_TARGET Q4_DOT4_TARGET float q4_dot_iq3s_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols,
                                          const int8_t *q8, const float *qd) {
    static const uint8_t k_mask1[32] = {
        0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00, 0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,
        0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02, 0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03 };
    static const uint8_t k_mask2[16] = {1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
    static const int16_t k_shift[8] = {8,7,6,5,4,3,2,1};
    const uint8x16_t mask1_lo = vld1q_u8(k_mask1);
    const uint8x16_t mask1_hi = vld1q_u8(k_mask1 + 16);
    const uint8x16_t mask2 = vld1q_u8(k_mask2);
    const int16x8_t hshift = vld1q_s16(k_shift);
    const uint16x8_t m256 = vdupq_n_u16(256);
    const uint8x16_t m1 = vdupq_n_u8(1);
    const uint64_t nb = cols / 256u;
    double sumf = 0.0;
    for (uint64_t bi = 0; bi < nb; ++bi) {
        const uint8_t *blk = w + row_off + bi * 110u;
        const float d = q4_f16_to_f32(q4_ld16(blk)) * qd[bi];
        const uint8_t *qs = blk + 2u;
        const uint8_t *qh = blk + 66u;
        const uint16_t *signs = (const uint16_t *)(blk + 74u);
        const uint8_t *scales = blk + 106u;
        const int8_t *aq = q8 + bi * 256u;
        uint32_t scales32[2];
        memcpy(scales32, scales, 4u);
        scales32[1] = (((scales32[0] >> 4) & 0x0f0f0f0fu) << 1) | 0x01010101u;
        scales32[0] = ((scales32[0] & 0x0f0f0f0fu) << 1) | 0x01010101u;
        const uint8_t *scales8 = (const uint8_t *)scales32;
        int32_t sumi1 = 0, sumi2 = 0;
        for (uint32_t ib32 = 0; ib32 < 8u; ib32 += 2u) {
            const int8x16_t a0 = vld1q_s8(aq);
            const int8x16_t a1 = vld1q_s8(aq + 16u);
            const int8x16_t a2 = vld1q_s8(aq + 32u);
            const int8x16_t a3 = vld1q_s8(aq + 48u);
            aq += 64u;
            const uint8x16_t idx_l = vld1q_u8(qs); qs += 16u;
            const uint16x8_t ilo = vorrq_u16(vmovl_u8(vget_low_u8(idx_l)),
                vandq_u16(vshlq_u16(vdupq_n_u16(qh[ib32]), hshift), m256));
            const uint16x8_t ihi = vorrq_u16(vmovl_u8(vget_high_u8(idx_l)),
                vandq_u16(vshlq_u16(vdupq_n_u16(qh[ib32 + 1u]), hshift), m256));
            uint16_t i0[8], i1[8];
            vst1q_u16(i0, ilo); vst1q_u16(i1, ihi);
            const uint32x4_t aux0 = q4_gen_vld1q_u32x4(Q4_IQ3S_GRID[i0[0]], Q4_IQ3S_GRID[i0[1]], Q4_IQ3S_GRID[i0[2]], Q4_IQ3S_GRID[i0[3]]);
            const uint32x4_t aux1 = q4_gen_vld1q_u32x4(Q4_IQ3S_GRID[i0[4]], Q4_IQ3S_GRID[i0[5]], Q4_IQ3S_GRID[i0[6]], Q4_IQ3S_GRID[i0[7]]);
            const uint32x4_t aux2 = q4_gen_vld1q_u32x4(Q4_IQ3S_GRID[i1[0]], Q4_IQ3S_GRID[i1[1]], Q4_IQ3S_GRID[i1[2]], Q4_IQ3S_GRID[i1[3]]);
            const uint32x4_t aux3 = q4_gen_vld1q_u32x4(Q4_IQ3S_GRID[i1[4]], Q4_IQ3S_GRID[i1[5]], Q4_IQ3S_GRID[i1[6]], Q4_IQ3S_GRID[i1[7]]);
            uint8x16_t v0 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)signs[0] | ((uint32_t)signs[1] << 16)));
            uint8x16_t v1 = vandq_u8(vqtbl1q_u8(v0, mask1_hi), mask2);
            v0 = vandq_u8(vqtbl1q_u8(v0, mask1_lo), mask2);
            v0 = vorrq_u8(vceqq_u8(v0, mask2), m1);
            v1 = vorrq_u8(vceqq_u8(v1, mask2), m1);
            const int8x16_t s0 = vmulq_s8(vreinterpretq_s8_u8(v0), vreinterpretq_s8_u32(aux0));
            const int8x16_t s1 = vmulq_s8(vreinterpretq_s8_u8(v1), vreinterpretq_s8_u32(aux1));
            v0 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)signs[2] | ((uint32_t)signs[3] << 16)));
            v1 = vandq_u8(vqtbl1q_u8(v0, mask1_hi), mask2);
            v0 = vandq_u8(vqtbl1q_u8(v0, mask1_lo), mask2);
            v0 = vorrq_u8(vceqq_u8(v0, mask2), m1);
            v1 = vorrq_u8(vceqq_u8(v1, mask2), m1);
            signs += 4u;
            const int8x16_t s2 = vmulq_s8(vreinterpretq_s8_u8(v0), vreinterpretq_s8_u32(aux2));
            const int8x16_t s3 = vmulq_s8(vreinterpretq_s8_u8(v1), vreinterpretq_s8_u32(aux3));
            const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), s0, a0), s1, a1);
            const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), s2, a2), s3, a3);
            sumi1 += vaddvq_s32(p1) * (int32_t)scales8[ib32 / 2u + 0u];
            sumi2 += vaddvq_s32(p2) * (int32_t)scales8[ib32 / 2u + 4u];
        }
        sumf += (double)d * (double)(sumi1 + sumi2);
    }
    return (float)sumf;
}

/* IQ3_S x q8_K for up to 4 tokens at once.  Decodes the grid and sign
 * vectors once per block and reuses them across tokens; per-token integer
 * accumulation and double scale order match q4_dot_iq3s_q8_row exactly. */
static Q4_TARGET Q4_DOT4_TARGET void q4_dot_iq3s_q8_row_nt(const uint8_t *w, uint64_t row_off, uint64_t cols,
                                          const int8_t * const *q8p, const float * const *qdp,
                                          int nt, float *out) {
    if (nt <= 0) return;
    if (nt > 4) nt = 4;
    static const uint8_t k_mask1[32] = {
        0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00, 0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,
        0x02,0x02,0x02,0x02,0x02,0x02,0x02,0x02, 0x03,0x03,0x03,0x03,0x03,0x03,0x03,0x03 };
    static const uint8_t k_mask2[16] = {1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
    static const int16_t k_shift[8] = {8,7,6,5,4,3,2,1};
    const uint8x16_t mask1_lo = vld1q_u8(k_mask1);
    const uint8x16_t mask1_hi = vld1q_u8(k_mask1 + 16);
    const uint8x16_t mask2 = vld1q_u8(k_mask2);
    const int16x8_t hshift = vld1q_s16(k_shift);
    const uint16x8_t m256 = vdupq_n_u16(256);
    const uint8x16_t m1 = vdupq_n_u8(1);
    const uint64_t nb = cols / 256u;
    double sumf[4] = {0.0, 0.0, 0.0, 0.0};
    for (uint64_t bi = 0; bi < nb; ++bi) {
        const uint8_t *blk = w + row_off + bi * 110u;
        const float db = q4_f16_to_f32(q4_ld16(blk));
        const uint8_t *qs = blk + 2u;
        const uint8_t *qh = blk + 66u;
        const uint16_t *signs = (const uint16_t *)(blk + 74u);
        const uint8_t *scales = blk + 106u;
        uint32_t scales32[2];
        memcpy(scales32, scales, 4u);
        scales32[1] = (((scales32[0] >> 4) & 0x0f0f0f0fu) << 1) | 0x01010101u;
        scales32[0] = ((scales32[0] & 0x0f0f0f0fu) << 1) | 0x01010101u;
        const uint8_t *scales8 = (const uint8_t *)scales32;
        int32_t sumi1[4] = {0, 0, 0, 0};
        int32_t sumi2[4] = {0, 0, 0, 0};
        for (uint32_t ib32 = 0; ib32 < 8u; ib32 += 2u) {
            const uint8x16_t idx_l = vld1q_u8(qs); qs += 16u;
            const uint16x8_t ilo = vorrq_u16(vmovl_u8(vget_low_u8(idx_l)),
                vandq_u16(vshlq_u16(vdupq_n_u16(qh[ib32]), hshift), m256));
            const uint16x8_t ihi = vorrq_u16(vmovl_u8(vget_high_u8(idx_l)),
                vandq_u16(vshlq_u16(vdupq_n_u16(qh[ib32 + 1u]), hshift), m256));
            uint16_t i0[8], i1[8];
            vst1q_u16(i0, ilo); vst1q_u16(i1, ihi);
            const uint32x4_t aux0 = q4_gen_vld1q_u32x4(Q4_IQ3S_GRID[i0[0]], Q4_IQ3S_GRID[i0[1]], Q4_IQ3S_GRID[i0[2]], Q4_IQ3S_GRID[i0[3]]);
            const uint32x4_t aux1 = q4_gen_vld1q_u32x4(Q4_IQ3S_GRID[i0[4]], Q4_IQ3S_GRID[i0[5]], Q4_IQ3S_GRID[i0[6]], Q4_IQ3S_GRID[i0[7]]);
            const uint32x4_t aux2 = q4_gen_vld1q_u32x4(Q4_IQ3S_GRID[i1[0]], Q4_IQ3S_GRID[i1[1]], Q4_IQ3S_GRID[i1[2]], Q4_IQ3S_GRID[i1[3]]);
            const uint32x4_t aux3 = q4_gen_vld1q_u32x4(Q4_IQ3S_GRID[i1[4]], Q4_IQ3S_GRID[i1[5]], Q4_IQ3S_GRID[i1[6]], Q4_IQ3S_GRID[i1[7]]);
            uint8x16_t v0 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)signs[0] | ((uint32_t)signs[1] << 16)));
            uint8x16_t v1 = vandq_u8(vqtbl1q_u8(v0, mask1_hi), mask2);
            v0 = vandq_u8(vqtbl1q_u8(v0, mask1_lo), mask2);
            v0 = vorrq_u8(vceqq_u8(v0, mask2), m1);
            v1 = vorrq_u8(vceqq_u8(v1, mask2), m1);
            const int8x16_t s0 = vmulq_s8(vreinterpretq_s8_u8(v0), vreinterpretq_s8_u32(aux0));
            const int8x16_t s1 = vmulq_s8(vreinterpretq_s8_u8(v1), vreinterpretq_s8_u32(aux1));
            v0 = vreinterpretq_u8_u32(vdupq_n_u32((uint32_t)signs[2] | ((uint32_t)signs[3] << 16)));
            v1 = vandq_u8(vqtbl1q_u8(v0, mask1_hi), mask2);
            v0 = vandq_u8(vqtbl1q_u8(v0, mask1_lo), mask2);
            v0 = vorrq_u8(vceqq_u8(v0, mask2), m1);
            v1 = vorrq_u8(vceqq_u8(v1, mask2), m1);
            signs += 4u;
            const int8x16_t s2 = vmulq_s8(vreinterpretq_s8_u8(v0), vreinterpretq_s8_u32(aux2));
            const int8x16_t s3 = vmulq_s8(vreinterpretq_s8_u8(v1), vreinterpretq_s8_u32(aux3));
            const int32_t sc1 = (int32_t)scales8[ib32 / 2u + 0u];
            const int32_t sc2 = (int32_t)scales8[ib32 / 2u + 4u];
            for (int t = 0; t < nt; ++t) {
                const int8_t *aq = q8p[t] + bi * 256u + 32u * ib32;
                const int8x16_t a0 = vld1q_s8(aq);
                const int8x16_t a1 = vld1q_s8(aq + 16u);
                const int8x16_t a2 = vld1q_s8(aq + 32u);
                const int8x16_t a3 = vld1q_s8(aq + 48u);
                const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), s0, a0), s1, a1);
                const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), s2, a2), s3, a3);
                sumi1[t] += vaddvq_s32(p1) * sc1;
                sumi2[t] += vaddvq_s32(p2) * sc2;
            }
        }
        for (int t = 0; t < nt; ++t) {
            const float d = db * qdp[t][bi];
            sumf[t] += (double)d * (double)(sumi1[t] + sumi2[t]);
        }
    }
    for (int t = 0; t < nt; ++t) out[t] = (float)sumf[t];
}

/* Fused ARM NEON dot for Q6_K x q8_K. Centering q6 by -32 avoids bsums. */
static Q4_TARGET Q4_DOT4_TARGET float q4_dot_q6k_n_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols,
                                                          const int8_t *q8, const float *qd) {
    const uint8x16_t m4b = vdupq_n_u8(0x0f);
    const uint8x16_t m3 = vdupq_n_u8(3);
    const int8x16_t m32 = vdupq_n_s8(32);
    const int32x4_t z = vdupq_n_s32(0);
    const uint64_t nb = cols / 256u;
    double sumf = 0.0;
    for (uint64_t bi = 0; bi < nb; ++bi) {
        const uint8_t *blk = w + row_off + bi * 210u;
        const float d = q4_f16_to_f32(q4_ld16(blk + 208u)) * qd[bi];
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128u;
        const int8_t *scale = (const int8_t *)(blk + 192u);
        const int8_t *aq = q8 + bi * 256u;
        int32_t isum = 0;
        for (uint32_t j = 0; j < 2u; ++j) {
            const uint8x16_t qh0 = vld1q_u8(qh);
            const uint8x16_t qh1 = vld1q_u8(qh + 16u);
            qh += 32u;
            const uint8x16_t qb0 = vld1q_u8(ql);
            const uint8x16_t qb1 = vld1q_u8(ql + 16u);
            const uint8x16_t qb2 = vld1q_u8(ql + 32u);
            const uint8x16_t qb3 = vld1q_u8(ql + 48u);
            ql += 64u;
            int8x16_t a0 = vld1q_s8(aq);
            int8x16_t a1 = vld1q_s8(aq + 16u);
            int8x16_t a2 = vld1q_s8(aq + 32u);
            int8x16_t a3 = vld1q_s8(aq + 48u);
            aq += 64u;
            uint8x16_t h0 = vshlq_n_u8(vandq_u8(m3, qh0), 4);
            uint8x16_t h1 = vshlq_n_u8(vandq_u8(m3, qh1), 4);
            uint8x16_t h2 = vshlq_n_u8(vandq_u8(m3, vshrq_n_u8(qh0, 2)), 4);
            uint8x16_t h3 = vshlq_n_u8(vandq_u8(m3, vshrq_n_u8(qh1, 2)), 4);
            int8x16_t v0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qb0, m4b), h0)), m32);
            int8x16_t v1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qb1, m4b), h1)), m32);
            int8x16_t v2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qb2, m4b), h2)), m32);
            int8x16_t v3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qb3, m4b), h3)), m32);
            isum += vaddvq_s32(vdotq_s32(z, v0, a0)) * (int32_t)scale[0]
                  + vaddvq_s32(vdotq_s32(z, v1, a1)) * (int32_t)scale[1]
                  + vaddvq_s32(vdotq_s32(z, v2, a2)) * (int32_t)scale[2]
                  + vaddvq_s32(vdotq_s32(z, v3, a3)) * (int32_t)scale[3];
            scale += 4u;
            a0 = vld1q_s8(aq); a1 = vld1q_s8(aq + 16u); a2 = vld1q_s8(aq + 32u); a3 = vld1q_s8(aq + 48u);
            aq += 64u;
            h0 = vshlq_n_u8(vandq_u8(m3, vshrq_n_u8(qh0, 4)), 4);
            h1 = vshlq_n_u8(vandq_u8(m3, vshrq_n_u8(qh1, 4)), 4);
            h2 = vshlq_n_u8(vandq_u8(m3, vshrq_n_u8(qh0, 6)), 4);
            h3 = vshlq_n_u8(vandq_u8(m3, vshrq_n_u8(qh1, 6)), 4);
            v0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qb0, 4), h0)), m32);
            v1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qb1, 4), h1)), m32);
            v2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qb2, 4), h2)), m32);
            v3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qb3, 4), h3)), m32);
            isum += vaddvq_s32(vdotq_s32(z, v0, a0)) * (int32_t)scale[0]
                  + vaddvq_s32(vdotq_s32(z, v1, a1)) * (int32_t)scale[1]
                  + vaddvq_s32(vdotq_s32(z, v2, a2)) * (int32_t)scale[2]
                  + vaddvq_s32(vdotq_s32(z, v3, a3)) * (int32_t)scale[3];
            scale += 4u;
        }
        sumf += (double)d * (double)isum;
    }
    return (float)sumf;
}

/* Fused ARM NEON dot for IQ2_XXS x q8_K. */
static Q4_TARGET Q4_DOT4_TARGET float q4_dot_iq2xxs_n_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols,
                                                            const int8_t *q8, const float *qd) {
    const int32x4_t z = vdupq_n_s32(0);
    const uint64_t nb = cols / 256u;
    double sumf = 0.0;
    for (uint64_t bi = 0; bi < nb; ++bi) {
        const uint8_t *blk = w + row_off + bi * 66u;
        const float d = q4_f16_to_f32(q4_ld16(blk)) * qd[bi];
        const uint16_t *q2 = (const uint16_t *)(blk + 2u);
        const int8_t *aq = q8 + bi * 256u;
        uint32_t aux32[4];
        const uint8_t *aux8 = (const uint8_t *)aux32;
        double sumf1 = 0.0, sumf2 = 0.0;
        for (uint32_t ib32 = 0; ib32 < 8u; ib32 += 2u) {
            const int8x16_t a0 = vld1q_s8(aq);
            const int8x16_t a1 = vld1q_s8(aq + 16u);
            const int8x16_t a2 = vld1q_s8(aq + 32u);
            const int8x16_t a3 = vld1q_s8(aq + 48u);
            aq += 64u;
            memcpy(aux32, q2, 16u); q2 += 8u;
            int8x16_t g0 = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ2XXS_GRID[aux8[0]]),
                                      vld1_s8((const int8_t *)&Q4_IQ2XXS_GRID[aux8[1]]));
            int8x16_t g1 = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ2XXS_GRID[aux8[2]]),
                                      vld1_s8((const int8_t *)&Q4_IQ2XXS_GRID[aux8[3]]));
            int8x16_t g2 = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ2XXS_GRID[aux8[8]]),
                                      vld1_s8((const int8_t *)&Q4_IQ2XXS_GRID[aux8[9]]));
            int8x16_t g3 = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ2XXS_GRID[aux8[10]]),
                                      vld1_s8((const int8_t *)&Q4_IQ2XXS_GRID[aux8[11]]));
            const int8x16_t s0 = vcombine_s8(vld1_s8(Q4_SIGN8[(aux32[1] >> 0u) & 127u]),
                                            vld1_s8(Q4_SIGN8[(aux32[1] >> 7u) & 127u]));
            const int8x16_t s1 = vcombine_s8(vld1_s8(Q4_SIGN8[(aux32[1] >> 14u) & 127u]),
                                            vld1_s8(Q4_SIGN8[(aux32[1] >> 21u) & 127u]));
            const int8x16_t s2 = vcombine_s8(vld1_s8(Q4_SIGN8[(aux32[3] >> 0u) & 127u]),
                                            vld1_s8(Q4_SIGN8[(aux32[3] >> 7u) & 127u]));
            const int8x16_t s3 = vcombine_s8(vld1_s8(Q4_SIGN8[(aux32[3] >> 14u) & 127u]),
                                            vld1_s8(Q4_SIGN8[(aux32[3] >> 21u) & 127u]));
            g0 = vmulq_s8(g0, s0); g1 = vmulq_s8(g1, s1); g2 = vmulq_s8(g2, s2); g3 = vmulq_s8(g3, s3);
            const int32x4_t p1 = vdotq_s32(vdotq_s32(z, g0, a0), g1, a1);
            const int32x4_t p2 = vdotq_s32(vdotq_s32(z, g2, a2), g3, a3);
            sumf1 += (double)vaddvq_s32(p1) * (0.5 + (double)(aux32[1] >> 28));
            sumf2 += (double)vaddvq_s32(p2) * (0.5 + (double)(aux32[3] >> 28));
        }
        sumf += (double)d * (sumf1 + sumf2);
    }
    return (float)(0.25 * sumf);
}

/* Fused ARM NEON dot for IQ2_XS x q8_K. */
static Q4_TARGET Q4_DOT4_TARGET float q4_dot_iq2xs_n_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols,
                                                           const int8_t *q8, const float *qd) {
    const int32x4_t z = vdupq_n_s32(0);
    const uint64_t nb = cols / 256u;
    double sumf = 0.0;
    for (uint64_t bi = 0; bi < nb; ++bi) {
        const uint8_t *blk = w + row_off + bi * 74u;
        const float d = q4_f16_to_f32(q4_ld16(blk)) * qd[bi];
        const uint16_t *q2 = (const uint16_t *)(blk + 2u);
        const uint8x8_t sc8 = vld1_u8(blk + 66u);
        const int8_t *aq = q8 + bi * 256u;
        const uint8x8_t sl = vand_u8(sc8, vdup_n_u8(0x0f));
        const uint8x8_t sh = vshr_n_u8(sc8, 4);
        uint8x16_t sc = vcombine_u8(vzip1_u8(sl, sh), vzip2_u8(sl, sh));
        sc = vaddq_u8(vshlq_n_u8(sc, 1), vdupq_n_u8(1));
        const uint16x8_t s1 = vmovl_u8(vget_low_u8(sc));
        const uint16x8_t s2 = vmovl_u8(vget_high_u8(sc));
        int32x4_t sc32[4];
        sc32[0] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s1)));
        sc32[1] = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(s1)));
        sc32[2] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s2)));
        sc32[3] = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(s2)));
        int32x4_t sumi = z;
        for (uint32_t ib64 = 0; ib64 < 4u; ++ib64) {
            const int8x16_t a0 = vld1q_s8(aq);
            const int8x16_t a1 = vld1q_s8(aq + 16u);
            const int8x16_t a2 = vld1q_s8(aq + 32u);
            const int8x16_t a3 = vld1q_s8(aq + 48u);
            aq += 64u;
            int8x16_t g0 = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ2XS_GRID[q2[0] & 511u]),
                                      vld1_s8((const int8_t *)&Q4_IQ2XS_GRID[q2[1] & 511u]));
            int8x16_t g1 = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ2XS_GRID[q2[2] & 511u]),
                                      vld1_s8((const int8_t *)&Q4_IQ2XS_GRID[q2[3] & 511u]));
            int8x16_t g2 = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ2XS_GRID[q2[4] & 511u]),
                                      vld1_s8((const int8_t *)&Q4_IQ2XS_GRID[q2[5] & 511u]));
            int8x16_t g3 = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ2XS_GRID[q2[6] & 511u]),
                                      vld1_s8((const int8_t *)&Q4_IQ2XS_GRID[q2[7] & 511u]));
            const int8x16_t s0 = vcombine_s8(vld1_s8(Q4_SIGN8[q2[0] >> 9]), vld1_s8(Q4_SIGN8[q2[1] >> 9]));
            const int8x16_t s1 = vcombine_s8(vld1_s8(Q4_SIGN8[q2[2] >> 9]), vld1_s8(Q4_SIGN8[q2[3] >> 9]));
            const int8x16_t s2 = vcombine_s8(vld1_s8(Q4_SIGN8[q2[4] >> 9]), vld1_s8(Q4_SIGN8[q2[5] >> 9]));
            const int8x16_t s3 = vcombine_s8(vld1_s8(Q4_SIGN8[q2[6] >> 9]), vld1_s8(Q4_SIGN8[q2[7] >> 9]));
            q2 += 8u;
            g0 = vmulq_s8(g0, s0); g1 = vmulq_s8(g1, s1); g2 = vmulq_s8(g2, s2); g3 = vmulq_s8(g3, s3);
            const int32x4_t p1 = vdotq_s32(z, g0, a0);
            const int32x4_t p2 = vdotq_s32(z, g1, a1);
            const int32x4_t p3 = vdotq_s32(z, g2, a2);
            const int32x4_t p4 = vdotq_s32(z, g3, a3);
            const int32x4_t p = vpaddq_s32(vpaddq_s32(p1, p2), vpaddq_s32(p3, p4));
            sumi = vmlaq_s32(sumi, p, sc32[ib64]);
        }
        sumf += (double)d * (double)vaddvq_s32(sumi);
    }
    return (float)(0.125 * sumf);
}

/* Fused ARM NEON dot for IQ3_XXS x q8_K. */
static Q4_TARGET Q4_DOT4_TARGET float q4_dot_iq3xxs_n_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols,
                                                            const int8_t *q8, const float *qd) {
    const int32x4_t z = vdupq_n_s32(0);
    const uint64_t nb = cols / 256u;
    double sumf = 0.0;
    for (uint64_t bi = 0; bi < nb; ++bi) {
        const uint8_t *blk = w + row_off + bi * 98u;
        const float d = q4_f16_to_f32(q4_ld16(blk)) * qd[bi];
        const uint8_t *q3 = blk + 2u;
        const uint8_t *gas = blk + 66u;
        const int8_t *aq = q8 + bi * 256u;
        double sumf1 = 0.0, sumf2 = 0.0;
        for (uint32_t ib32 = 0; ib32 < 8u; ib32 += 2u) {
            const int8x16_t a0 = vld1q_s8(aq);
            const int8x16_t a1 = vld1q_s8(aq + 16u);
            const int8x16_t a2 = vld1q_s8(aq + 32u);
            const int8x16_t a3 = vld1q_s8(aq + 48u);
            aq += 64u;
            uint32_t aux32[2];
            memcpy(aux32, gas, 8u); gas += 8u;
            const uint32x4_t g0 = q4_gen_vld1q_u32x4(Q4_IQ3XXS_GRID[q3[0]], Q4_IQ3XXS_GRID[q3[1]],
                                                     Q4_IQ3XXS_GRID[q3[2]], Q4_IQ3XXS_GRID[q3[3]]);
            const uint32x4_t g1 = q4_gen_vld1q_u32x4(Q4_IQ3XXS_GRID[q3[4]], Q4_IQ3XXS_GRID[q3[5]],
                                                     Q4_IQ3XXS_GRID[q3[6]], Q4_IQ3XXS_GRID[q3[7]]);
            const uint32x4_t g2 = q4_gen_vld1q_u32x4(Q4_IQ3XXS_GRID[q3[8]], Q4_IQ3XXS_GRID[q3[9]],
                                                     Q4_IQ3XXS_GRID[q3[10]], Q4_IQ3XXS_GRID[q3[11]]);
            const uint32x4_t g3 = q4_gen_vld1q_u32x4(Q4_IQ3XXS_GRID[q3[12]], Q4_IQ3XXS_GRID[q3[13]],
                                                     Q4_IQ3XXS_GRID[q3[14]], Q4_IQ3XXS_GRID[q3[15]]);
            q3 += 16u;
            const int8x16_t s0 = vcombine_s8(vld1_s8(Q4_SIGN8[(aux32[0] >> 0u) & 127u]),
                                            vld1_s8(Q4_SIGN8[(aux32[0] >> 7u) & 127u]));
            const int8x16_t s1 = vcombine_s8(vld1_s8(Q4_SIGN8[(aux32[0] >> 14u) & 127u]),
                                            vld1_s8(Q4_SIGN8[(aux32[0] >> 21u) & 127u]));
            const int8x16_t s2 = vcombine_s8(vld1_s8(Q4_SIGN8[(aux32[1] >> 0u) & 127u]),
                                            vld1_s8(Q4_SIGN8[(aux32[1] >> 7u) & 127u]));
            const int8x16_t s3 = vcombine_s8(vld1_s8(Q4_SIGN8[(aux32[1] >> 14u) & 127u]),
                                            vld1_s8(Q4_SIGN8[(aux32[1] >> 21u) & 127u]));
            const int8x16_t v0 = vmulq_s8(s0, vreinterpretq_s8_u32(g0));
            const int8x16_t v1 = vmulq_s8(s1, vreinterpretq_s8_u32(g1));
            const int8x16_t v2 = vmulq_s8(s2, vreinterpretq_s8_u32(g2));
            const int8x16_t v3 = vmulq_s8(s3, vreinterpretq_s8_u32(g3));
            const int32x4_t p1 = vdotq_s32(vdotq_s32(z, v0, a0), v1, a1);
            const int32x4_t p2 = vdotq_s32(vdotq_s32(z, v2, a2), v3, a3);
            sumf1 += (double)vaddvq_s32(p1) * (0.5 + (double)(aux32[0] >> 28));
            sumf2 += (double)vaddvq_s32(p2) * (0.5 + (double)(aux32[1] >> 28));
        }
        sumf += (double)d * (sumf1 + sumf2);
    }
    return (float)(0.5 * sumf);
}
#endif

static Q4_TARGET float q4_dot_generic_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols,
                                             uint32_t ty, const int8_t *q8, const float *qd) {
#if defined(Q4_USE_NEON)
    if (ty == Q4_T_IQ4_XS) return q4_dot_iq4xs_q8_row(w, row_off, cols, q8, qd);
    if (ty == Q4_T_IQ2_S) return q4_dot_iq2s_q8_row(w, row_off, cols, q8, qd);
    if (ty == Q4_T_IQ3_S) return q4_dot_iq3s_q8_row(w, row_off, cols, q8, qd);
    if (ty == Q4_T_Q6_K) return q4_dot_q6k_n_q8_row(w, row_off, cols, q8, qd);
    if (ty == Q4_T_IQ2_XXS) return q4_dot_iq2xxs_n_q8_row(w, row_off, cols, q8, qd);
    if (ty == Q4_T_IQ2_XS) return q4_dot_iq2xs_n_q8_row(w, row_off, cols, q8, qd);
    if (ty == Q4_T_IQ3_XXS) return q4_dot_iq3xxs_n_q8_row(w, row_off, cols, q8, qd);
#endif
    double total = 0.0;
    if (ty == Q4_T_BF16) {
        for (uint64_t bi = 0; bi < cols / 256u; ++bi) {
            double acc = 0.0;
            for (uint64_t i = 0; i < 256u; ++i) {
                const float wf = q4_f32_bits((uint32_t)q4_ld16(w + row_off + 2u * (bi * 256u + i)) << 16);
                acc += (double)wf * (double)q8[bi * 256u + i];
            }
            total += acc * (double)qd[bi];
        }
    } else if (ty == Q4_T_F32) {
        for (uint64_t bi = 0; bi < cols / 256u; ++bi) {
            double acc = 0.0;
            for (uint64_t i = 0; i < 256u; ++i) {
                const float wf = q4_f32_bits(q4_ld32(w + row_off + 4u * (bi * 256u + i)));
                acc += (double)wf * (double)q8[bi * 256u + i];
            }
            total += acc * (double)qd[bi];
        }
    } else if (ty == Q4_T_Q8_0) {
        const uint64_t nb = cols / 256u;
        for (uint64_t bi = 0; bi < nb; ++bi) {
            double acc = 0.0;
            for (uint64_t sb = 0; sb < 8u; ++sb) {
                const uint8_t *blk = w + row_off + (bi * 8u + sb) * 34u;
                const float d = q4_f16_to_f32(q4_ld16(blk));
                for (uint64_t j = 0; j < 32u; ++j)
                    acc += (double)(d * (float)(int8_t)blk[2u + j]) * (double)q8[bi * 256u + sb * 32u + j];
            }
            total += acc * (double)qd[bi];
        }
    } else {
        const uint64_t bpb = q4_gen_bpb(ty);
        const uint64_t nb = cols / 256u;
        float y[256];
        for (uint64_t bi = 0; bi < nb; ++bi) {
            q4_dequant_block_256(ty, w + row_off + bi * bpb, y);
            double acc = 0.0;
            for (uint64_t i = 0; i < 256u; ++i) acc += (double)y[i] * (double)q8[bi * 256u + i];
            total += acc * (double)qd[bi];
        }
    }
    return (float)total;
}

static Q4_TARGET float q4_dot_generic_q8_0_row(const uint8_t *w, uint64_t row_off, uint64_t cols,
                                               uint32_t ty, const int8_t *q8, const float *qd) {
    if (ty == Q4_T_Q8_0) return q4_dot_q8_0_q8_row(w, row_off, cols, q8, qd);
    double total = 0.0;
    if (ty == Q4_T_BF16 || ty == Q4_T_F32) {
        for (uint64_t bi = 0; bi < cols; bi += 32u) {
            double acc = 0.0;
            for (uint64_t j = 0; j < 32u && bi + j < cols; ++j) {
                const uint64_t idx = bi + j;
                float wf;
                if (ty == Q4_T_BF16) wf = q4_f32_bits((uint32_t)q4_ld16(w + row_off + 2u * idx) << 16);
                else wf = q4_f32_bits(q4_ld32(w + row_off + 4u * idx));
                acc += (double)wf * (double)q8[idx];
            }
            total += acc * (double)qd[bi / 32u];
        }
    } else {
        const uint64_t bpb = q4_gen_bpb(ty);
        const uint64_t nb = cols / 256u;
        float y[256];
        for (uint64_t bi = 0; bi < nb; ++bi) {
            q4_dequant_block_256(ty, w + row_off + bi * bpb, y);
            for (uint64_t sb = 0; sb < 8u; ++sb) {
                double acc = 0.0;
                for (uint64_t j = 0; j < 32u; ++j)
                    acc += (double)y[sb * 32u + j] * (double)q8[bi * 256u + sb * 32u + j];
                total += acc * (double)qd[bi * 8u + sb];
            }
        }
    }
    return (float)total;
}

typedef struct {
    const uint8_t *w;
    uint64_t abs_off, rows, cols, rb;
    uint32_t ty;
    const int8_t *q8;
    const float *qd;
    float *y;
    int q8k;
} Q4GenMatCtx;

static void q4_gen_mat_row(void *vc, uint64_t r) {
    Q4GenMatCtx *c = (Q4GenMatCtx *)vc;
    const uint64_t off = c->abs_off + r * c->rb;
    c->y[r] = c->q8k ? q4_dot_generic_q8_row(c->w, off, c->cols, c->ty, c->q8, c->qd)
                     : q4_dot_generic_q8_0_row(c->w, off, c->cols, c->ty, c->q8, c->qd);
}

static void q4_gen_matvec(const uint8_t *w, uint64_t abs_off, uint64_t rows, uint64_t cols,
                          uint32_t ty, const int8_t *q8, const float *qd, float *y, int q8k) {
    Q4GenMatCtx c;
    c.w = w; c.abs_off = abs_off; c.rows = rows; c.cols = cols;
    c.rb = q4_gen_row_bytes(ty, cols); c.ty = ty; c.q8 = q8; c.qd = qd; c.y = y; c.q8k = q8k;
    uint64_t t0 = q4_now_ns();
    q4_parallel_rows(q4_gen_mat_row, &c, rows);
    q4_xtype_prof_add(ty, q4_now_ns() - t0, rows * c.rb, (double)rows * (double)cols);
}

void q4_matvec_any_q8(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols, uint32_t type,
                      const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                      const int16_t *bs, size_t bslen, float *y, size_t ylen) {
    (void)wlen; (void)q8len; (void)qdlen; (void)bslen; (void)ylen;
    switch (type) {
        case Q4_T_Q4_K: q4_matvec_q4k_q8(w, wlen, abs_off, rows, cols, q8, q8len, qd, qdlen, bs, bslen, y, ylen); return;
        case Q4_T_Q5_K: q4_matvec_q5k_q8(w, wlen, abs_off, rows, cols, q8, q8len, qd, qdlen, bs, bslen, y, ylen); return;
        case Q4_T_IQ1_S: q4_matvec_iq1s_q8(w, wlen, abs_off, rows, cols, q8, q8len, qd, qdlen, bs, bslen, y, ylen); return;
        case Q4_T_IQ1_M: q4_matvec_iq1m_q8(w, wlen, abs_off, rows, cols, q8, q8len, qd, qdlen, bs, bslen, y, ylen); return;
        case Q4_T_IQ2_XXS: q4_matvec_iq2xxs_q8(w, wlen, abs_off, rows, cols, q8, q8len, qd, qdlen, bs, bslen, y, ylen); return;
        case Q4_T_IQ2_XS: q4_matvec_iq2xs_q8(w, wlen, abs_off, rows, cols, q8, q8len, qd, qdlen, bs, bslen, y, ylen); return;
        default: q4_gen_matvec(w, abs_off, rows, cols, type, q8, qd, y, 1); return;
    }
}

void q4_matvec_any_q8_0(const uint8_t *w, size_t wlen, uint64_t abs_off, uint64_t rows, uint64_t cols, uint32_t type,
                        const int8_t *q8, size_t q8len, const float *qd, size_t qdlen, float *y, size_t ylen) {
    (void)wlen; (void)q8len; (void)qdlen; (void)ylen;
    if (type == Q4_T_Q8_0) {
        q4_matvec_q8_0_q8(w, wlen, abs_off, rows, cols, q8, q8len, qd, qdlen, y, ylen);
        return;
    }
    q4_gen_matvec(w, abs_off, rows, cols, type, q8, qd, y, 0);
}

static void q4_expert_one_matvec(const uint8_t *w, size_t wlen, uint64_t off, uint64_t rows, uint64_t cols,
                                 uint32_t type, const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                                 const int16_t *bs, size_t bslen, float *y, size_t ylen) {
    switch (type) {
        case Q4_T_IQ1_S: q4_matvec_iq1s_q8(w, wlen, off, rows, cols, q8, q8len, qd, qdlen, bs, bslen, y, ylen); return;
        case Q4_T_IQ1_M: q4_matvec_iq1m_q8(w, wlen, off, rows, cols, q8, q8len, qd, qdlen, bs, bslen, y, ylen); return;
        case Q4_T_IQ2_XXS: q4_matvec_iq2xxs_q8(w, wlen, off, rows, cols, q8, q8len, qd, qdlen, bs, bslen, y, ylen); return;
        case Q4_T_IQ2_XS: q4_matvec_iq2xs_q8(w, wlen, off, rows, cols, q8, q8len, qd, qdlen, bs, bslen, y, ylen); return;
        default: q4_gen_matvec(w, off, rows, cols, type, q8, qd, y, 1); return;
    }
}

void q4_expert_rows_any_q8(const uint8_t *w, size_t wlen, const uint64_t *offs, size_t offs_len,
                           uint32_t type, uint64_t rows, uint64_t cols,
                           const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                           const int16_t *bs, size_t bslen, float *y, size_t ylen) {
    (void)ylen;
    for (size_t k = 0; k < offs_len; ++k)
        q4_expert_one_matvec(w, wlen, offs[k], rows, cols, type, q8, q8len, qd, qdlen, bs, bslen, y + k * rows, rows);
}

void q4_expert_rows_any_q8_batch(const uint8_t *w, size_t wlen, const uint64_t *offs, size_t offs_len,
                                 uint32_t type, uint64_t rows, uint64_t cols,
                                 const int8_t *q8, size_t q8len, const float *qd, size_t qdlen,
                                 const int16_t *bs, size_t bslen, float *y, size_t ylen) {
    (void)ylen;
    uint64_t nb = cols / 256u;
    for (size_t k = 0; k < offs_len; ++k)
        q4_expert_one_matvec(w, wlen, offs[k], rows, cols, type,
                             q8 + k * cols, q8len > k * cols ? q8len - k * cols : 0u,
                             qd + k * nb, qdlen > k * nb ? qdlen - k * nb : 0u,
                             bs + k * nb * 16u, bslen > k * nb * 16u ? bslen - k * nb * 16u : 0u,
                             y + k * rows, rows);
}
