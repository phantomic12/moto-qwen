static float q4_dot_any_expert_q8_row(const uint8_t *w, uint64_t off, uint64_t cols,
                                      uint32_t ty, const int8_t *q8, const float *qd, const int16_t *bs) {
    switch (ty) {
        case 19u: return q4_dot_iq1s_q8_row(w, off, cols, q8, qd, bs);
        case 29u: return q4_dot_iq1m_q8_row(w, off, cols, q8, qd, bs);
        case 16u:
#if defined(Q4_USE_NEON)
            return q4_dot_iq2xxs_n_q8_row(w, off, cols, q8, qd);
#else
            return q4_dot_iq2xxs_q8_row(w, off, cols, q8, qd, bs);
#endif
        case 17u:
#if defined(Q4_USE_NEON)
            return q4_dot_iq2xs_n_q8_row(w, off, cols, q8, qd);
#else
            return q4_dot_iq2xs_q8_row(w, off, cols, q8, qd, bs);
#endif
        default: return q4_dot_generic_q8_row(w, off, cols, ty, q8, qd);
    }
}

/* Generic routed-expert prefill for quant types without a fast kernel. */
typedef struct {
    const uint8_t *w;
    uint64_t gate_base, up_base, rb, cols, cnt;
    uint32_t gate_ty, up_ty;
    const int8_t * const *q8p;
    const float * const *qdp;
    const int16_t * const *bsp;
    float *gh, *uh;
} Q4GenMoeGuCtx;

static void q4_gen_moe_gu_row(void *vc, uint64_t idx) {
    Q4GenMoeGuCtx *c = (Q4GenMoeGuCtx *)vc;
    const uint64_t t = idx / 512u;
    const uint64_t row = idx % 512u;
    const uint64_t off = row * c->rb;
    c->gh[t * 512u + row] = q4_dot_any_expert_q8_row(c->w, c->gate_base + off, c->cols,
        c->gate_ty, c->q8p[t], c->qdp[t], c->bsp[t]);
    c->uh[t * 512u + row] = q4_dot_any_expert_q8_row(c->w, c->up_base + off, c->cols,
        c->up_ty, c->q8p[t], c->qdp[t], c->bsp[t]);
}

#if defined(Q4_USE_NEON)
typedef struct {
    const uint8_t *w;
    uint64_t gate_base, up_base, rb, cols, cnt;
    uint32_t gate_ty, up_ty;
    const int8_t * const *q8p;
    const float * const *qdp;
    float *gh, *uh;
} Q4GenMoeGu4Ctx;

static void q4_gen_moe_gu4_row(void *vc, uint64_t idx) {
    Q4GenMoeGu4Ctx *c = (Q4GenMoeGu4Ctx *)vc;
    const uint64_t tile = idx / 512u;
    const uint64_t row = idx % 512u;
    const uint64_t base = tile * 4u;
    int nt = (int)(c->cnt - base < 4u ? c->cnt - base : 4u);
    const int8_t *q8s[4];
    const float *qds[4];
    for (int j = 0; j < nt; ++j) {
        q8s[j] = c->q8p[base + (uint64_t)j];
        qds[j] = c->qdp[base + (uint64_t)j];
    }
    float g[4], u[4];
    const uint64_t off = row * c->rb;
    if (c->gate_ty == Q4_T_IQ2_S) {
        q4_dot_iq2s_q8_row_nt(c->w, c->gate_base + off, c->cols, q8s, qds, nt, g);
        q4_dot_iq2s_q8_row_nt(c->w, c->up_base + off, c->cols, q8s, qds, nt, u);
    } else {
        q4_dot_iq3s_q8_row_nt(c->w, c->gate_base + off, c->cols, q8s, qds, nt, g);
        q4_dot_iq3s_q8_row_nt(c->w, c->up_base + off, c->cols, q8s, qds, nt, u);
    }
    for (int j = 0; j < nt; ++j) {
        c->gh[(base + (uint64_t)j) * 512u + row] = g[j];
        c->uh[(base + (uint64_t)j) * 512u + row] = u[j];
    }
}
#endif

typedef struct {
    const uint8_t *w;
    uint64_t down_base, rb, cnt, eoff;
    uint32_t down_ty;
    const int8_t *hq8;
    const float *hqd;
    float *downv;
} Q4GenMoeDownCtx;

static void q4_gen_moe_down_row(void *vc, uint64_t idx) {
    Q4GenMoeDownCtx *c = (Q4GenMoeDownCtx *)vc;
    const uint64_t t = idx / 2048u;
    const uint64_t row = idx % 2048u;
    const int8_t *q8 = c->hq8 + t * 512u;
    const float *qd = c->hqd + t * 2u;
    c->downv[t * 2048u + row] = q4_dot_any_expert_q8_row(c->w, c->down_base + row * c->rb, 512u, c->down_ty, q8, qd, NULL);
}

#if defined(Q4_USE_NEON)
typedef struct {
    const uint8_t *w;
    uint64_t down_base, rb, cnt;
    uint32_t down_ty;
    const int8_t *hq8;
    const float *hqd;
    float *downv;
} Q4GenMoeDown4Ctx;

static void q4_gen_moe_down4_row(void *vc, uint64_t idx) {
    Q4GenMoeDown4Ctx *c = (Q4GenMoeDown4Ctx *)vc;
    const uint64_t tile = idx / 2048u;
    const uint64_t row = idx % 2048u;
    const uint64_t base = tile * 4u;
    int nt = (int)(c->cnt - base < 4u ? c->cnt - base : 4u);
    const int8_t *q8s[4];
    const float *qds[4];
    for (int j = 0; j < nt; ++j) {
        q8s[j] = c->hq8 + (base + (uint64_t)j) * 512u;
        qds[j] = c->hqd + (base + (uint64_t)j) * 2u;
    }
    float v[4];
    if (c->down_ty == Q4_T_IQ2_S)
        q4_dot_iq2s_q8_row_nt(c->w, c->down_base + row * c->rb, 512u, q8s, qds, nt, v);
    else
        q4_dot_iq3s_q8_row_nt(c->w, c->down_base + row * c->rb, 512u, q8s, qds, nt, v);
    for (int j = 0; j < nt; ++j)
        c->downv[(base + (uint64_t)j) * 2048u + row] = v[j];
}
#endif

typedef struct {
    const float *gh, *uh;
    int8_t *hq8;
    float *hqd;
} Q4GenMoeHqCtx;

static void q4_gen_moe_hq_row(void *vc, uint64_t t) {
    Q4GenMoeHqCtx *c = (Q4GenMoeHqCtx *)vc;
    float hid[512];
    const float *gp = c->gh + t * 512u;
    const float *up = c->uh + t * 512u;
    for (uint64_t r = 0; r < 512u; ++r) {
        const float gv = gp[r];
        hid[r] = (gv / (1.0f + q4_expf(-gv))) * up[r];
    }
    int16_t hbs[32];
    q4_c_quant_q8_k(hid, 512u, c->hq8 + t * 512u, c->hqd + t * 2u, hbs);
}

static void q4_prefill_moe_generic(uint64_t B, const uint8_t *w,
                                   uint64_t w_gate, uint64_t w_up, uint64_t w_down,
                                   uint32_t gate_ty, uint32_t up_ty, uint32_t down_ty,
                                   uint64_t gate_stride, uint64_t down_stride,
                                   uint64_t gate_rb, uint64_t down_rb,
                                   const uint64_t *elist, uint64_t ng,
                                   const uint64_t *eoff, const uint16_t *etok, const float *ew,
                                   const int8_t *q8all, const float *qdall, const int16_t *bsall, float *out) {
    (void)B;
    uint64_t maxcnt = 0u;
    for (uint64_t gi = 0; gi < ng; ++gi) {
        uint64_t e = elist[gi];
        uint64_t cnt = eoff[e + 1u] - eoff[e];
        if (cnt > maxcnt) maxcnt = cnt;
    }
    if (maxcnt == 0u) return;
    float *gh = (float *)malloc((size_t)maxcnt * 512u * sizeof(float));
    float *uh = (float *)malloc((size_t)maxcnt * 512u * sizeof(float));
    int8_t *hq8 = (int8_t *)malloc((size_t)maxcnt * 512u);
    float *hqd = (float *)malloc((size_t)maxcnt * 2u * sizeof(float));
    float *downv = (float *)malloc((size_t)maxcnt * 2048u * sizeof(float));
    const int8_t **q8p = (const int8_t **)malloc((size_t)maxcnt * sizeof(void *));
    const float **qdp = (const float **)malloc((size_t)maxcnt * sizeof(void *));
    const int16_t **bsp = (const int16_t **)malloc((size_t)maxcnt * sizeof(void *));
    if (!gh || !uh || !hq8 || !hqd || !downv || !q8p || !qdp || !bsp) {
        free(gh); free(uh); free(hq8); free(hqd); free(downv);
        free(q8p); free(qdp); free(bsp);
        fprintf(stderr, "q4_prefill_moe_generic: out of memory maxcnt=%llu\n", (unsigned long long)maxcnt);
        return;
    }
    for (uint64_t gi = 0; gi < ng; ++gi) {
        const uint64_t e = elist[gi];
        const uint64_t start = eoff[e];
        const uint64_t cnt = eoff[e + 1u] - start;
        if (cnt == 0u) continue;
        for (uint64_t i = 0; i < cnt; ++i) {
            const uint64_t tok = etok[start + i];
            q8p[i] = q8all + tok * 2048u;
            qdp[i] = qdall + tok * 8u;
            bsp[i] = bsall + tok * 128u;
        }
        uint64_t tgu0 = q4_now_ns();
#if defined(Q4_USE_NEON)
        if ((gate_ty == Q4_T_IQ3_S || gate_ty == Q4_T_IQ2_S) && gate_ty == up_ty) {
            Q4GenMoeGu4Ctx gc;
            gc.w = w; gc.gate_base = w_gate + e * gate_stride; gc.up_base = w_up + e * gate_stride;
            gc.rb = gate_rb; gc.cols = 2048u; gc.cnt = cnt;
            gc.gate_ty = gate_ty; gc.up_ty = up_ty;
            gc.q8p = q8p; gc.qdp = qdp; gc.gh = gh; gc.uh = uh;
            uint64_t tiles = (cnt + 3u) / 4u;
            q4_parallel_rows_batch(q4_gen_moe_gu4_row, &gc, tiles * 512u, 128u);
        } else
#endif
        {
            Q4GenMoeGuCtx gc;
            gc.w = w; gc.gate_base = w_gate + e * gate_stride; gc.up_base = w_up + e * gate_stride;
            gc.rb = gate_rb; gc.cols = 2048u; gc.cnt = cnt;
            gc.gate_ty = gate_ty; gc.up_ty = up_ty;
            gc.q8p = q8p; gc.qdp = qdp; gc.bsp = bsp; gc.gh = gh; gc.uh = uh;
            q4_parallel_rows_batch(q4_gen_moe_gu_row, &gc, cnt * 512u, 128u);
        }
        uint64_t tgu1 = q4_now_ns();
        double gu_macs = (double)cnt * 2.0 * 512.0 * 2048.0;
        uint64_t gu_bytes = cnt * 512u * (gate_rb + q4_gen_row_bytes(up_ty, 2048u));
        if (gate_ty == up_ty) {
            q4_xtype_prof_add(gate_ty, tgu1 - tgu0, gu_bytes, gu_macs);
        } else {
            q4_xtype_prof_add(gate_ty, (tgu1 - tgu0) / 2u, gu_bytes / 2u, gu_macs / 2.0);
            q4_xtype_prof_add(up_ty, (tgu1 - tgu0) / 2u, gu_bytes / 2u, gu_macs / 2.0);
        }
        Q4GenMoeHqCtx hc;
        hc.gh = gh; hc.uh = uh; hc.hq8 = hq8; hc.hqd = hqd;
        if (cnt >= 8u)
            q4_parallel_rows_min_dyn(q4_gen_moe_hq_row, &hc, cnt, 8u);
        else {
            for (uint64_t t = 0; t < cnt; ++t) q4_gen_moe_hq_row(&hc, t);
        }
        uint64_t tdn0 = q4_now_ns();
#if defined(Q4_USE_NEON)
        if (down_ty == Q4_T_IQ3_S || down_ty == Q4_T_IQ2_S) {
            Q4GenMoeDown4Ctx dc;
            dc.w = w; dc.down_base = w_down + e * down_stride; dc.rb = down_rb;
            dc.cnt = cnt; dc.down_ty = down_ty; dc.hq8 = hq8; dc.hqd = hqd; dc.downv = downv;
            uint64_t tiles = (cnt + 3u) / 4u;
            q4_parallel_rows_batch(q4_gen_moe_down4_row, &dc, tiles * 2048u, 128u);
        } else
#endif
        {
            Q4GenMoeDownCtx dc;
            dc.w = w; dc.down_base = w_down + e * down_stride; dc.rb = down_rb;
            dc.cnt = cnt; dc.eoff = start; dc.down_ty = down_ty;
            dc.hq8 = hq8; dc.hqd = hqd; dc.downv = downv;
            q4_parallel_rows_batch(q4_gen_moe_down_row, &dc, cnt * 2048u, 128u);
        }
        uint64_t tdn1 = q4_now_ns();
        q4_xtype_prof_add(down_ty, tdn1 - tdn0, cnt * 2048u * down_rb,
                          (double)cnt * 2048.0 * 512.0);
        for (uint64_t t = 0; t < cnt; ++t) {
            const uint64_t tok = etok[start + t];
            const float wl = ew[start + t];
            float *o = out + tok * 2048u;
            const float *s = downv + t * 2048u;
#if defined(Q4_USE_NEON)
            float32x4_t wv = vdupq_n_f32(wl);
            for (uint64_t k = 0; k < 2048u; k += 4u) {
                float32x4_t ov = vld1q_f32(o + k);
                float32x4_t sv = vld1q_f32(s + k);
                vst1q_f32(o + k, vfmaq_f32(ov, wv, sv));
            }
#else
            for (uint64_t k = 0; k < 2048u; ++k) o[k] = fmaf(wl, s[k], o[k]);
#endif
        }
    }
    free(gh); free(uh); free(hq8); free(hqd); free(downv);
    free(q8p); free(qdp); free(bsp);
}
