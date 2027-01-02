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
    uint64_t gate_base, up_base, rb, cols, eoff, cnt;
    uint32_t gate_ty, up_ty;
    const int8_t *q8all;
    const float *qdall;
    const int16_t *bsall;
    const uint16_t *etok;
    float *gh, *uh;
} Q4GenMoeGuCtx;

static void q4_gen_moe_gu_row(void *vc, uint64_t idx) {
    Q4GenMoeGuCtx *c = (Q4GenMoeGuCtx *)vc;
    const uint64_t t = idx / 512u;
    const uint64_t row = idx % 512u;
    const uint64_t tok = c->etok[c->eoff + t];
    const int8_t *q8 = c->q8all + tok * c->cols;
    const float *qd = c->qdall + tok * (c->cols / 256u);
    const int16_t *bs = c->bsall + tok * (c->cols / 16u);
    const uint64_t off = row * c->rb;
    c->gh[t * 512u + row] = q4_dot_any_expert_q8_row(c->w, c->gate_base + off, c->cols, c->gate_ty, q8, qd, bs);
    c->uh[t * 512u + row] = q4_dot_any_expert_q8_row(c->w, c->up_base + off, c->cols, c->up_ty, q8, qd, bs);
}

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

static void q4_prefill_moe_generic(uint64_t B, const uint8_t *w,
                                   uint64_t w_gate, uint64_t w_up, uint64_t w_down,
                                   uint32_t gate_ty, uint32_t up_ty, uint32_t down_ty,
                                   uint64_t gate_stride, uint64_t down_stride,
                                   uint64_t gate_rb, uint64_t down_rb,
                                   const uint64_t *elist, uint64_t ng,
                                   const uint64_t *eoff, const uint16_t *etok, const float *ew,
                                   const int8_t *q8all, const float *qdall, const int16_t *bsall, float *out) {
    (void)B;
    for (uint64_t gi = 0; gi < ng; ++gi) {
        const uint64_t e = elist[gi];
        const uint64_t start = eoff[e];
        const uint64_t cnt = eoff[e + 1u] - start;
        if (cnt == 0u) continue;
        float *gh = (float *)malloc((size_t)cnt * 512u * sizeof(float));
        float *uh = (float *)malloc((size_t)cnt * 512u * sizeof(float));
        int8_t *hq8 = (int8_t *)malloc((size_t)cnt * 512u);
        float *hqd = (float *)malloc((size_t)cnt * 2u * sizeof(float));
        float *downv = (float *)malloc((size_t)cnt * 2048u * sizeof(float));
        if (!gh || !uh || !hq8 || !hqd || !downv) {
            free(gh); free(uh); free(hq8); free(hqd); free(downv);
            fprintf(stderr, "q4_prefill_moe_generic: out of memory cnt=%llu\n", (unsigned long long)cnt);
            return;
        }
        Q4GenMoeGuCtx gc;
        gc.w = w; gc.gate_base = w_gate + e * gate_stride; gc.up_base = w_up + e * gate_stride;
        gc.rb = gate_rb; gc.cols = 2048u; gc.eoff = start; gc.cnt = cnt;
        gc.gate_ty = gate_ty; gc.up_ty = up_ty;
        gc.q8all = q8all; gc.qdall = qdall; gc.bsall = bsall; gc.etok = etok; gc.gh = gh; gc.uh = uh;
        uint64_t tgu0 = q4_now_ns();
        q4_parallel_rows(q4_gen_moe_gu_row, &gc, cnt * 512u);
        uint64_t tgu1 = q4_now_ns();
        double gu_macs = (double)cnt * 2.0 * 512.0 * 2048.0;
        uint64_t gu_bytes = cnt * 512u * (gate_rb + q4_gen_row_bytes(up_ty, 2048u));
        if (gate_ty == up_ty) {
            q4_xtype_prof_add(gate_ty, tgu1 - tgu0, gu_bytes, gu_macs);
        } else {
            q4_xtype_prof_add(gate_ty, (tgu1 - tgu0) / 2u, gu_bytes / 2u, gu_macs / 2.0);
            q4_xtype_prof_add(up_ty, (tgu1 - tgu0) / 2u, gu_bytes / 2u, gu_macs / 2.0);
        }
        int16_t hbs[32];
        for (uint64_t t = 0; t < cnt; ++t) {
            float hid[512];
            const float *gp = gh + t * 512u;
            const float *up = uh + t * 512u;
            for (uint64_t r = 0; r < 512u; ++r) {
                const float gv = gp[r];
                hid[r] = (gv / (1.0f + q4_expf(-gv))) * up[r];
            }
            q4_c_quant_q8_k(hid, 512u, hq8 + t * 512u, hqd + t * 2u, hbs);
        }
        Q4GenMoeDownCtx dc;
        dc.w = w; dc.down_base = w_down + e * down_stride; dc.rb = down_rb;
        dc.cnt = cnt; dc.eoff = start; dc.down_ty = down_ty;
        dc.hq8 = hq8; dc.hqd = hqd; dc.downv = downv;
        uint64_t tdn0 = q4_now_ns();
        q4_parallel_rows(q4_gen_moe_down_row, &dc, cnt * 2048u);
        uint64_t tdn1 = q4_now_ns();
        q4_xtype_prof_add(down_ty, tdn1 - tdn0, cnt * 2048u * down_rb,
                          (double)cnt * 2048.0 * 512.0);
        for (uint64_t t = 0; t < cnt; ++t) {
            const uint64_t tok = etok[start + t];
            const float wl = ew[start + t];
            float *o = out + tok * 2048u;
            const float *s = downv + t * 2048u;
            for (uint64_t k = 0; k < 2048u; ++k) o[k] = fmaf(wl, s[k], o[k]);
        }
        free(gh); free(uh); free(hq8); free(hqd); free(downv);
    }
}
