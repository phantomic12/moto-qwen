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

/* Generic routed-expert prefill for quant types without a fast kernel.
 * One combined per-layer work list replaces the per-expert fan-out: gate/up,
 * hquant, down and output accumulation each run as one parallel batch over
 * all routed pairs in the layer.  Per-token arithmetic is unchanged. */
typedef struct {
    const uint8_t *w;
    uint64_t w_gate, w_up, w_down;
    uint64_t gate_stride, down_stride, gate_rb, down_rb;
    uint32_t gate_ty, up_ty, down_ty;
    const int8_t * const *q8p;
    const float * const *qdp;
    const int16_t * const *bsp;
    const uint16_t *tile_e;
    const uint32_t *tile_base;
    const uint16_t *tile_nt;
    float *gh, *uh;
    int8_t *hq8;
    float *hqd;
    float *downv;
    const float *ew;
    const uint16_t *tok_pair;
    float *out;
} Q4GenMoeAllCtx;

static uint64_t g_gen_cap_pairs = 0u, g_gen_cap_tiles = 0u;
static float *g_gen_gh = NULL, *g_gen_uh = NULL, *g_gen_hqd = NULL, *g_gen_downv = NULL;
static int8_t *g_gen_hq8 = NULL;
static const int8_t **g_gen_q8p = NULL;
static const float **g_gen_qdp = NULL;
static const int16_t **g_gen_bsp = NULL;
static uint16_t *g_gen_tile_e = NULL, *g_gen_tile_nt = NULL, *g_gen_tok_pair = NULL;
static uint32_t *g_gen_tile_base = NULL;

static int q4_gen_moe_reserve(uint64_t pairs, uint64_t tiles) {
    if (g_gen_cap_pairs < pairs) {
        free(g_gen_gh); free(g_gen_uh); free(g_gen_hqd); free(g_gen_downv);
        free(g_gen_hq8); free(g_gen_q8p); free(g_gen_qdp); free(g_gen_bsp);
        free(g_gen_tok_pair);
        g_gen_gh = NULL; g_gen_uh = NULL; g_gen_hqd = NULL; g_gen_downv = NULL;
        g_gen_hq8 = NULL; g_gen_q8p = NULL; g_gen_qdp = NULL; g_gen_bsp = NULL;
        g_gen_tok_pair = NULL; g_gen_cap_pairs = 0u;
        g_gen_gh = (float *)malloc((size_t)pairs * 512u * sizeof(float));
        g_gen_uh = (float *)malloc((size_t)pairs * 512u * sizeof(float));
        g_gen_hq8 = (int8_t *)malloc((size_t)pairs * 512u);
        g_gen_hqd = (float *)malloc((size_t)pairs * 2u * sizeof(float));
        g_gen_downv = (float *)malloc((size_t)pairs * 2048u * sizeof(float));
        g_gen_q8p = (const int8_t **)malloc((size_t)pairs * sizeof(void *));
        g_gen_qdp = (const float **)malloc((size_t)pairs * sizeof(void *));
        g_gen_bsp = (const int16_t **)malloc((size_t)pairs * sizeof(void *));
        g_gen_tok_pair = (uint16_t *)malloc((size_t)pairs * sizeof(uint16_t));
        if (!g_gen_gh || !g_gen_uh || !g_gen_hq8 || !g_gen_hqd || !g_gen_downv ||
            !g_gen_q8p || !g_gen_qdp || !g_gen_bsp || !g_gen_tok_pair) {
            free(g_gen_gh); free(g_gen_uh); free(g_gen_hqd); free(g_gen_downv);
            free(g_gen_hq8); free(g_gen_q8p); free(g_gen_qdp); free(g_gen_bsp);
            free(g_gen_tok_pair);
            g_gen_gh = NULL; g_gen_uh = NULL; g_gen_hqd = NULL; g_gen_downv = NULL;
            g_gen_hq8 = NULL; g_gen_q8p = NULL; g_gen_qdp = NULL; g_gen_bsp = NULL;
            g_gen_tok_pair = NULL;
            return 0;
        }
        g_gen_cap_pairs = pairs;
    }
    if (g_gen_cap_tiles < tiles) {
        free(g_gen_tile_e); free(g_gen_tile_nt); free(g_gen_tile_base);
        g_gen_tile_e = NULL; g_gen_tile_nt = NULL; g_gen_tile_base = NULL;
        g_gen_cap_tiles = 0u;
        g_gen_tile_e = (uint16_t *)malloc((size_t)tiles * sizeof(uint16_t));
        g_gen_tile_nt = (uint16_t *)malloc((size_t)tiles * sizeof(uint16_t));
        g_gen_tile_base = (uint32_t *)malloc((size_t)tiles * sizeof(uint32_t));
        if (!g_gen_tile_e || !g_gen_tile_nt || !g_gen_tile_base) {
            free(g_gen_tile_e); free(g_gen_tile_nt); free(g_gen_tile_base);
            g_gen_tile_e = NULL; g_gen_tile_nt = NULL; g_gen_tile_base = NULL;
            return 0;
        }
        g_gen_cap_tiles = tiles;
    }
    return 1;
}

static void q4_gen_moe_gu_row(void *vc, uint64_t idx) {
    Q4GenMoeAllCtx *c = (Q4GenMoeAllCtx *)vc;
    const uint64_t ti = idx >> 9;
    const uint64_t row = idx & 511u;
    const uint64_t e = c->tile_e[ti];
    const uint64_t base = c->tile_base[ti];
    const uint64_t nt = c->tile_nt[ti];
    const uint64_t gate_base = c->w_gate + e * c->gate_stride;
    const uint64_t up_base = c->w_up + e * c->gate_stride;
    const uint64_t off = row * c->gate_rb;
    const int8_t *q8s[4];
    const float *qds[4];
    for (uint64_t j = 0; j < nt; ++j) {
        q8s[j] = c->q8p[base + j];
        qds[j] = c->qdp[base + j];
    }
    float g[4], u[4];
#if defined(Q4_USE_NEON)
    if ((c->gate_ty == Q4_T_IQ3_S || c->gate_ty == Q4_T_IQ2_S) && c->gate_ty == c->up_ty) {
        if (c->gate_ty == Q4_T_IQ2_S) {
            q4_dot_iq2s_q8_row_nt(c->w, gate_base + off, 2048u, q8s, qds, (int)nt, g);
            q4_dot_iq2s_q8_row_nt(c->w, up_base + off, 2048u, q8s, qds, (int)nt, u);
        } else {
            q4_dot_iq3s_q8_row_nt(c->w, gate_base + off, 2048u, q8s, qds, (int)nt, g);
            q4_dot_iq3s_q8_row_nt(c->w, up_base + off, 2048u, q8s, qds, (int)nt, u);
        }
        for (uint64_t j = 0; j < nt; ++j) {
            c->gh[(base + j) * 512u + row] = g[j];
            c->uh[(base + j) * 512u + row] = u[j];
        }
        return;
    }
#endif
    for (uint64_t j = 0; j < nt; ++j) {
        const uint64_t p = base + j;
        c->gh[p * 512u + row] = q4_dot_any_expert_q8_row(c->w, gate_base + off, 2048u,
            c->gate_ty, q8s[j], qds[j], c->bsp[p]);
        c->uh[p * 512u + row] = q4_dot_any_expert_q8_row(c->w, up_base + off, 2048u,
            c->up_ty, q8s[j], qds[j], c->bsp[p]);
    }
}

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

static void q4_gen_moe_down_row(void *vc, uint64_t idx) {
    Q4GenMoeAllCtx *c = (Q4GenMoeAllCtx *)vc;
    const uint64_t ti = idx >> 11;
    const uint64_t row = idx & 2047u;
    const uint64_t e = c->tile_e[ti];
    const uint64_t base = c->tile_base[ti];
    const uint64_t nt = c->tile_nt[ti];
    const uint64_t down_base = c->w_down + e * c->down_stride;
    const uint64_t roff = down_base + row * c->down_rb;
    const int8_t *q8s[4];
    const float *qds[4];
    for (uint64_t j = 0; j < nt; ++j) {
        q8s[j] = c->hq8 + (base + j) * 512u;
        qds[j] = c->hqd + (base + j) * 2u;
    }
    float v[4];
#if defined(Q4_USE_NEON)
    if (c->down_ty == Q4_T_IQ3_S || c->down_ty == Q4_T_IQ2_S) {
        if (c->down_ty == Q4_T_IQ2_S)
            q4_dot_iq2s_q8_row_nt(c->w, roff, 512u, q8s, qds, (int)nt, v);
        else
            q4_dot_iq3s_q8_row_nt(c->w, roff, 512u, q8s, qds, (int)nt, v);
        for (uint64_t j = 0; j < nt; ++j)
            c->downv[(base + j) * 2048u + row] = v[j];
        return;
    }
#endif
    for (uint64_t j = 0; j < nt; ++j) {
        const uint64_t p = base + j;
        c->downv[p * 2048u + row] = q4_dot_any_expert_q8_row(c->w, roff, 512u,
            c->down_ty, q8s[j], qds[j], NULL);
    }
}

static void q4_gen_moe_acc_row(void *vc, uint64_t t) {
    Q4GenMoeAllCtx *c = (Q4GenMoeAllCtx *)vc;
    float *o = c->out + t * 2048u;
    for (uint64_t j = 0; j < 8u; ++j) {
        const uint64_t p = c->tok_pair[t * 8u + j];
        const float wl = c->ew[p];
        const float *s = c->downv + p * 2048u;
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

static void q4_prefill_moe_generic(uint64_t B, const uint8_t *w,
                                   uint64_t w_gate, uint64_t w_up, uint64_t w_down,
                                   uint32_t gate_ty, uint32_t up_ty, uint32_t down_ty,
                                   uint64_t gate_stride, uint64_t down_stride,
                                   uint64_t gate_rb, uint64_t down_rb,
                                   const uint64_t *elist, uint64_t ng,
                                   const uint64_t *eoff, const uint16_t *etok, const float *ew,
                                   const int8_t *q8all, const float *qdall, const int16_t *bsall, float *out) {
    uint64_t t_gen0 = q4_now_ns();
    uint64_t total = 0u;
    for (uint64_t gi = 0; gi < ng; ++gi) {
        const uint64_t e = elist[gi];
        total += eoff[e + 1u] - eoff[e];
    }
    if (total == 0u) return;
    const uint64_t max_tiles = ng + total / 4u + 8u;
    if (!q4_gen_moe_reserve(total, max_tiles)) return;
    uint64_t ntiles = 0u;
    for (uint64_t gi = 0; gi < ng; ++gi) {
        const uint64_t e = elist[gi];
        const uint64_t start = eoff[e];
        const uint64_t cnt = eoff[e + 1u] - start;
        for (uint64_t off = 0; off < cnt; off += 4u) {
            const uint64_t rem = cnt - off;
            g_gen_tile_e[ntiles] = (uint16_t)e;
            g_gen_tile_base[ntiles] = (uint32_t)(start + off);
            g_gen_tile_nt[ntiles] = (uint16_t)(rem < 4u ? rem : 4u);
            ntiles++;
        }
    }
    for (uint64_t i = 0; i < total; ++i) {
        const uint64_t tok = etok[i];
        g_gen_q8p[i] = q8all + tok * 2048u;
        g_gen_qdp[i] = qdall + tok * 8u;
        g_gen_bsp[i] = bsall + tok * 128u;
    }
    {
        uint8_t *tc = (uint8_t *)calloc((size_t)B, 1u);
        if (tc) {
            for (uint64_t i = 0; i < total; ++i) {
                const uint64_t tok = etok[i];
                if (tok < B && tc[tok] < 8u)
                    g_gen_tok_pair[tok * 8u + tc[tok]++] = (uint16_t)i;
            }
            free(tc);
        } else {
            for (uint64_t t = 0; t < B; ++t) {
                uint64_t c = 0u;
                for (uint64_t i = 0; i < total && c < 8u; ++i)
                    if (etok[i] == (uint16_t)t) g_gen_tok_pair[t * 8u + c++] = (uint16_t)i;
            }
        }
    }
    Q4GenMoeAllCtx ac;
    ac.w = w; ac.w_gate = w_gate; ac.w_up = w_up; ac.w_down = w_down;
    ac.gate_stride = gate_stride; ac.down_stride = down_stride;
    ac.gate_rb = gate_rb; ac.down_rb = down_rb;
    ac.gate_ty = gate_ty; ac.up_ty = up_ty; ac.down_ty = down_ty;
    ac.q8p = g_gen_q8p; ac.qdp = g_gen_qdp; ac.bsp = g_gen_bsp;
    ac.tile_e = g_gen_tile_e; ac.tile_base = g_gen_tile_base; ac.tile_nt = g_gen_tile_nt;
    ac.gh = g_gen_gh; ac.uh = g_gen_uh; ac.hq8 = g_gen_hq8; ac.hqd = g_gen_hqd;
    ac.downv = g_gen_downv; ac.ew = ew; ac.tok_pair = g_gen_tok_pair; ac.out = out;
    g_moe_gather_ns += q4_now_ns() - t_gen0;

    uint64_t tgu0 = q4_now_ns();
    q4_parallel_rows_batch(q4_gen_moe_gu_row, &ac, ntiles * 512u, 128u);
    uint64_t tgu1 = q4_now_ns();
    double gu_macs = (double)total * 2.0 * 512.0 * 2048.0;
    uint64_t gu_bytes = total * 512u * (gate_rb + q4_gen_row_bytes(up_ty, 2048u));
    g_moe_gate_ns += tgu1 - tgu0;
    if (gate_ty == up_ty) {
        q4_xtype_prof_add(gate_ty, tgu1 - tgu0, gu_bytes, gu_macs);
    } else {
        q4_xtype_prof_add(gate_ty, (tgu1 - tgu0) / 2u, gu_bytes / 2u, gu_macs / 2.0);
        q4_xtype_prof_add(up_ty, (tgu1 - tgu0) / 2u, gu_bytes / 2u, gu_macs / 2.0);
    }
    uint64_t thq0 = q4_now_ns();
    Q4GenMoeHqCtx hc;
    hc.gh = g_gen_gh; hc.uh = g_gen_uh; hc.hq8 = g_gen_hq8; hc.hqd = g_gen_hqd;
    if (total >= 16u)
        q4_parallel_rows_min_dyn(q4_gen_moe_hq_row, &hc, total, 16u);
    else {
        for (uint64_t t = 0; t < total; ++t) q4_gen_moe_hq_row(&hc, t);
    }
    g_moe_hquant_ns += q4_now_ns() - thq0;
    uint64_t tdn0 = q4_now_ns();
    q4_parallel_rows_batch(q4_gen_moe_down_row, &ac, ntiles * 2048u, 128u);
    uint64_t tdn1 = q4_now_ns();
    g_moe_down_ns += tdn1 - tdn0;
    q4_xtype_prof_add(down_ty, tdn1 - tdn0, total * 2048u * down_rb,
                      (double)total * 2048.0 * 512.0);
    uint64_t tacc0 = q4_now_ns();
    q4_parallel_rows_batch(q4_gen_moe_acc_row, &ac, B, 8u);
    g_moe_acc_ns += q4_now_ns() - tacc0;
}
