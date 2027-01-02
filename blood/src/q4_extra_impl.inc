/* ---- Generic quant support for non-production model layouts ------------- */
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

static Q4_TARGET float q4_dot_generic_q8_row(const uint8_t *w, uint64_t row_off, uint64_t cols,
                                             uint32_t ty, const int8_t *q8, const float *qd) {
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
    q4_parallel_rows(q4_gen_mat_row, &c, rows);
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
