#!/usr/bin/env python3
"""Generate row-wide direct-decode batched routed-MoE fast kernels."""

HEADER = """// ---------------------------------------------------------------------------
// Q4_PREFILL_MOE_FAST: direct packed-block decode for routed expert rows.
// A 256-element weight block is decoded once per output row into 16 NEON
// int8 registers (8 sub-blocks x 2 vectors), then applied to every token of
// the expert.  The token tile holds T accumulator vectors in registers, so the
// block decode is not repeated for other tiles.  There is no decoded-row stack
// copy.  Integer lane sums and double accumulation order match q4_dec_dot4 /
// q4_dec_dot4_iq1m_gu (the default Q4_ROW_DECODE_ONCE path) exactly.
// ---------------------------------------------------------------------------
"""

def weave8(ib):
    """Return (scale word variable, shift) for IQ1_M sub-block ib."""
    return "sw%d" % (ib // 2), 6 * (ib % 2)

def gen_op(op, T):
    name = "q4_moe_fast_%s_%d" % (op.lower(), T)
    o = []
    o.append("Q4_DOT4_TARGET static void %s(" % name)
    o.append("    const uint8_t *w, uint64_t row_off, uint64_t cols,")
    o.append("    const int8_t * const *q8p, const float * const *qdp,")
    o.append("    const int16_t * const *bsp, const int16_t * const *ssp,")
    o.append("    uint64_t base, uint64_t cnt, float *out, uint64_t out_stride) {")
    o.append("    (void)bsp; (void)ssp;")
    o.append("    const uint64_t blocks = cols / 256u;")
    o.append("    const int32x4_t zero = vdupq_n_s32(0);")
    o.append("    double sumf[cnt];")
    o.append("    for (uint64_t t = 0; t < cnt; ++t) sumf[t] = 0.0;")
    o.append("    for (uint64_t bi = 0; bi < blocks; ++bi) {")

    # Per-block scale / block header and all 8 sub-block weight vectors.
    if op == "iq1s":
        o.append("        const uint8_t *blk = w + row_off + bi * 50u;")
        o.append("        float d = q4_f16_to_f32(q4_ld16(blk));")
    elif op == "iq1m":
        o.append("        const uint8_t *blk = w + row_off + bi * 56u;")
        o.append("        uint32_t sw0 = (uint32_t)blk[48] | ((uint32_t)blk[49] << 8);")
        o.append("        uint32_t sw1 = (uint32_t)blk[50] | ((uint32_t)blk[51] << 8);")
        o.append("        uint32_t sw2 = (uint32_t)blk[52] | ((uint32_t)blk[53] << 8);")
        o.append("        uint32_t sw3 = (uint32_t)blk[54] | ((uint32_t)blk[55] << 8);")
        o.append("        uint32_t scale_bits = (sw0 >> 12) | ((sw1 >> 8) & 0x00f0u) | ((sw2 >> 4) & 0x0f00u) | (sw3 & 0xf000u);")
        o.append("        float d = q4_f16_to_f32((uint16_t)scale_bits);")
        o.append("        double gdsc = (double)d * 0.125;")
    elif op == "iq2xxs":
        o.append("        const uint8_t *blk = w + row_off + bi * 66u;")
        o.append("        float d = q4_f16_to_f32(q4_ld16(blk));")
    elif op == "iq2xs":
        o.append("        const uint8_t *blk = w + row_off + bi * 74u;")
        o.append("        float d = q4_f16_to_f32(q4_ld16(blk));")
        o.append("        double dsc = (double)d * 0.125;")
    else:
        raise ValueError(op)
    o.append("        int8x16_t " + ", ".join(
        "g01_%d, g23_%d" % (i, i) for i in range(8)) + ";")
    for ib in range(8):
        o.append("        {")
        if op == "iq1s":
            o.append("            uint32_t qh = (uint32_t)q4_ld16(blk + 34u + 2u * %du);" % ib)
            o.append("            uint32_t q4v = q4_ld32(blk + 2u + 4u * %du);" % ib)
            o.append("            uint64_t j0 = (uint64_t)((q4v & 0xFFu) | (((qh >> 0u) & 7u) << 8));")
            o.append("            uint64_t j1 = (uint64_t)(((q4v >> 8) & 0xFFu) | (((qh >> 3u) & 7u) << 8));")
            o.append("            uint64_t j2 = (uint64_t)(((q4v >> 16) & 0xFFu) | (((qh >> 6u) & 7u) << 8));")
            o.append("            uint64_t j3 = (uint64_t)(((q4v >> 24) & 0xFFu) | (((qh >> 9u) & 7u) << 8));")
            o.append("            g01_%d = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ1S_GRID[j0])," % ib)
            o.append("                                    vld1_s8((const int8_t *)&Q4_IQ1S_GRID[j1]));")
            o.append("            g23_%d = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ1S_GRID[j2])," % ib)
            o.append("                                    vld1_s8((const int8_t *)&Q4_IQ1S_GRID[j3]));")
        elif op == "iq1m":
            o.append("            uint32_t qhb = 2u * %du;" % ib)
            o.append("            uint32_t qh0 = blk[32u + qhb], qh1 = blk[32u + qhb + 1u];")
            o.append("            uint32_t qob = 4u * %du;" % ib)
            o.append("            uint64_t j0 = (uint64_t)(blk[qob] | ((qh0 << 8) & 0x700u));")
            o.append("            uint64_t j1 = (uint64_t)(blk[qob + 1u] | ((qh0 << 4) & 0x700u));")
            o.append("            uint64_t j2 = (uint64_t)(blk[qob + 2u] | ((qh1 << 8) & 0x700u));")
            o.append("            uint64_t j3 = (uint64_t)(blk[qob + 3u] | ((qh1 << 4) & 0x700u));")
            o.append("            g01_%d = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ1S_GRID[j0])," % ib)
            o.append("                                    vld1_s8((const int8_t *)&Q4_IQ1S_GRID[j1]));")
            o.append("            g23_%d = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ1S_GRID[j2])," % ib)
            o.append("                                    vld1_s8((const int8_t *)&Q4_IQ1S_GRID[j3]));")
        elif op == "iq2xxs":
            o.append("            uint64_t qo = 2u + 8u * %du;" % ib)
            o.append("            uint32_t aw0 = q4_ld32(blk + qo), aw1 = q4_ld32(blk + qo + 4u);")
            for l in range(4):
                sh = 8 * l
                ssh = 7 * l
                o.append("            int8x8_t g%d_%d = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XXS_GRID[(aw0 >> %du) & 0xFFu])), vld1_s8(Q4_SIGN8[(aw1 >> %du) & 127u]));" % (l, ib, sh, ssh))
            o.append("            g01_%d = vcombine_s8(g0_%d, g1_%d);" % (ib, ib, ib))
            o.append("            g23_%d = vcombine_s8(g2_%d, g3_%d);" % (ib, ib, ib))
        elif op == "iq2xs":
            o.append("            uint64_t qob = 2u + 8u * %du;" % ib)
            for l in range(4):
                o.append("            uint32_t qv%d_%d = (uint32_t)blk[qob + %du] | ((uint32_t)blk[qob + %du] << 8);" % (l, ib, 2 * l, 2 * l + 1))
                o.append("            int8x8_t g%d_%d = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XS_GRID[qv%d_%d & 511u])), vld1_s8(Q4_SIGN8[qv%d_%d >> 9]));" % (l, ib, l, ib, l, ib))
            o.append("            g01_%d = vcombine_s8(g0_%d, g1_%d);" % (ib, ib, ib))
            o.append("            g23_%d = vcombine_s8(g2_%d, g3_%d);" % (ib, ib, ib))
        o.append("        }")

    def tok_line(ib, token_expr, ti, bvar=None, svar=None):
        bvar = bvar or ("bsp[base + %s]" % token_expr)
        svar = svar or ("ssp[base + %s]" % token_expr)
        if op == "iq1s":
            return ("a%d = vmlaq_n_s32(a%d, dv, ls); c%d += cw * ((int32_t)%s[bi * 16u + 2u * %du] + (int32_t)%s[bi * 16u + 2u * %du + 1u]);"
                    % (ti, ti, ti, bvar, ib, bvar, ib))
        if op == "iq1m":
            return ("a%d = vaddq_s32(a%d, dv); const int16_t *qs = %s + si; c%d += cc0 * (int32_t)qs[0] + cc1 * (int32_t)qs[1] + cc2 * (int32_t)qs[2] + cc3 * (int32_t)qs[3];"
                    % (ti, ti, svar, ti))
        if op == "iq2xxs":
            return "a%d = vmlaq_n_s32(a%d, dv, ls);" % (ti, ti)
        return ("int32x4_t d23 = vdotq_s32(zero, g23_%d, vld1q_s8(aq + 16u)); a%d = vmlaq_n_s32(a%d, d01, o0); a%d = vmlaq_n_s32(a%d, d23, o1);"
                % (ib, ti, ti, ti, ti))

    def meta_block(ib):
        lines = []
        if op == "iq1s":
            lines.append("uint32_t qh = (uint32_t)q4_ld16(blk + 34u + 2u * %du);" % ib)
            lines.append("int32_t ls = (int32_t)(2u * ((qh >> 12) & 7u) + 1u);")
            lines.append("int32_t cw = (qh & 0x8000u) ? -ls : ls;")
        elif op == "iq1m":
            sw, sh = weave8(ib)
            lines.append("uint32_t s16 = %s; uint32_t sh = %du;" % (sw, sh))
            lines.append("int32_t o0 = (int32_t)(2u * ((s16 >> sh) & 7u) + 1u);")
            lines.append("int32_t o1 = (int32_t)(2u * ((s16 >> (sh + 3u)) & 7u) + 1u);")
            lines.append("uint32_t qh0 = blk[32u + 2u * %du], qh1 = blk[32u + 2u * %du + 1u];" % (ib, ib))
            lines.append("int32_t d0 = (qh0 & 8u) ? -1 : 1, d1 = (qh0 & 0x80u) ? -1 : 1, d2 = (qh1 & 8u) ? -1 : 1, d3 = (qh1 & 0x80u) ? -1 : 1;")
            lines.append("int32_t cc0 = o0 * d0, cc1 = o0 * d1, cc2 = o1 * d2, cc3 = o1 * d3;")
            lines.append("uint64_t si = (bi * 8u + %du) * 12u;" % ib)
            lines.append("int8x16_t w01 = vmulq_s8(g01_%d, vdupq_n_s8((int8_t)(o0 * 8)));" % ib)
            lines.append("int8x16_t w23 = vmulq_s8(g23_%d, vdupq_n_s8((int8_t)(o1 * 8)));" % ib)
        elif op == "iq2xxs":
            lines.append("uint32_t aw1 = q4_ld32(blk + 2u + 8u * %du + 4u);" % ib)
            lines.append("int32_t ls = (int32_t)(2u * (aw1 >> 28) + 1u);")
        elif op == "iq2xs":
            lines.append("uint32_t sc = blk[66u + %du];" % ib)
            lines.append("int32_t o0 = (int32_t)(2u * (sc & 0x0fu) + 1u), o1 = (int32_t)(2u * (sc >> 4) + 1u);")
        lines.append("uint64_t off = bi * 256u + %du * 32u;" % ib)
        return lines

    def acc_decl():
        s = "int32x4_t " + ", ".join("a%d = zero" % i for i in range(T)) + ";"
        if op in ("iq1s", "iq1m"):
            s += " int32_t " + ", ".join("c%d = 0" % i for i in range(T)) + ";"
        return s

    def feed_decl():
        if op == "iq1s":
            return ["int32x4_t dv = vdotq_s32(zero, g01_%d, vld1q_s8(aq));", "dv = vdotq_s32(dv, g23_%d, vld1q_s8(aq + 16u));"]
        if op == "iq1m":
            return ["int32x4_t dv = vdotq_s32(zero, w01, vld1q_s8(aq));", "dv = vdotq_s32(dv, w23, vld1q_s8(aq + 16u));"]
        if op == "iq2xxs":
            return ["int32x4_t dv = vdotq_s32(zero, g01_%d, vld1q_s8(aq));", "dv = vdotq_s32(dv, g23_%d, vld1q_s8(aq + 16u));"]
        return ["int32x4_t d01 = vdotq_s32(zero, g01_%d, vld1q_s8(aq));"]

    def emit_token_update(ib, texpr, ti, qvar=None, bvar=None, svar=None):
        qvar = qvar or ("q8p[base + %s]" % texpr)
        o.append("            {")
        o.append("                const int8_t *aq = %s + off;" % qvar)
        for line in feed_decl():
            o.append("                " + (line % ib if "%d" in line else line))
        o.append("                " + tok_line(ib, texpr, ti, bvar, svar))
        o.append("            }")

    def emit_reduce(texpr, ti, qdvar=None):
        qdvar = qdvar or ("qdp[base + %s]" % texpr)
        if op == "iq1s":
            o.append("            sumf[%s] += (double)d * (double)%s[bi] * (double)((float)vaddvq_s32(a%d) + 0.125f * (float)c%d);"
                     % (texpr, qdvar, ti, ti))
        elif op == "iq1m":
            o.append("            sumf[%s] += (gdsc * (double)(vaddvq_s32(a%d) + c%d)) * (double)%s[bi];"
                     % (texpr, ti, ti, qdvar))
        elif op == "iq2xxs":
            o.append("            sumf[%s] += (double)d * (double)%s[bi] * (double)(float)vaddvq_s32(a%d);"
                     % (texpr, qdvar, ti))
        else:
            o.append("            sumf[%s] += (dsc * (double)vaddvq_s32(a%d)) * (double)%s[bi];"
                     % (texpr, ti, qdvar))

    # T-token register tiles.
    o.append("        uint64_t ntt = cnt & ~(uint64_t)%du;" % (T - 1))
    o.append("        for (uint64_t t0 = 0; t0 < ntt; t0 += %du) {" % T)
    for ti in range(T):
        o.append("            const int8_t *q%d = q8p[base + t0 + %du];" % (ti, ti))
        o.append("            const float *qd%d = qdp[base + t0 + %du];" % (ti, ti))
        if op == "iq1s":
            o.append("            const int16_t *bs%d = bsp[base + t0 + %du];" % (ti, ti))
        if op == "iq1m":
            o.append("            const int16_t *ss%d = ssp[base + t0 + %du];" % (ti, ti))
    o.append("            " + acc_decl())
    for ib in range(8):
        o.append("            {")
        for ml in meta_block(ib):
            o.append("                " + ml)
        for ti in range(T):
            emit_token_update(ib, "t0 + %du" % ti, ti, "q%d" % ti,
                              ("bs%d" % ti) if op == "iq1s" else None,
                              ("ss%d" % ti) if op == "iq1m" else None)
        o.append("            }")
    for ti in range(T):
        emit_reduce("t0 + %du" % ti, ti, "qd%d" % ti)
    o.append("        }")
    # Tail tokens.
    o.append("        for (uint64_t tt = ntt; tt < cnt; ++tt) {")
    o.append("            " + acc_decl())
    for ib in range(8):
        o.append("            {")
        for ml in meta_block(ib):
            o.append("                " + ml)
        emit_token_update(ib, "tt", 0)
        o.append("            }")
    emit_reduce("tt", 0)
    o.append("        }")
    o.append("    }")
    if op == "iq2xxs":
        o.append("    for (uint64_t t = 0; t < cnt; ++t) out[(base + t) * out_stride] = 0.125f * (float)sumf[t];")
    else:
        o.append("    for (uint64_t t = 0; t < cnt; ++t) out[(base + t) * out_stride] = (float)sumf[t];")
    o.append("}")
    return "\n".join(o)

DISPATCH = """
static int q4_prefill_moe_fast_enabled(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("Q4_PREFILL_MOE_FAST");
        mode = (e && e[0] == '1') ? 1 : 0;
    }
    return mode;
}

static int q4_prefill_moe_tile(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("Q4_PREFILL_MOE_TILE");
        mode = (e && atoi(e) == 4) ? 4 : 8;
    }
    return mode;
}

static int q4_moe_fast_gate_ok(int op, const int16_t * const *ssp) {
    if (!q4_prefill_moe_fast_enabled() || !q4_row_decode_once_enabled() ||
        !q4_sdot_enabled() || q4_moe_dot8_enabled()) return 0;
    if (op == Q4_OP_IQ1S || op == Q4_OP_IQ2XXS) return 1;
    if (op == Q4_OP_IQ1M && ssp && q4_iq1m_intacc_enabled() &&
        q4_iq1m_gufuse_enabled() && q4_iq1m_lane_enabled() &&
        q4_iq1m_corr_enabled()) return 1;
    return 0;
}

static int q4_moe_fast_down_ok(int op) {
    if (!q4_prefill_moe_fast_enabled() || !q4_row_decode_once_enabled() ||
        !q4_sdot_enabled() || q4_moe_dot8_enabled()) return 0;
    if (op == Q4_OP_IQ2XXS) return 1;
    if (op == Q4_OP_IQ2XS && q4_iq2xs_lane_enabled()) return 1;
    return 0;
}

static void q4_moe_fast_tile(int op, int tile, const uint8_t *w, uint64_t row_off, uint64_t cols,
                             const int8_t * const *q8p, const float * const *qdp,
                             const int16_t * const *bsp, const int16_t * const *ssp,
                             uint64_t base, uint64_t cnt, float *out, uint64_t out_stride) {
    const char *nm = (op == Q4_OP_IQ1S) ? "iq1s" : ((op == Q4_OP_IQ1M) ? "iq1m" : ((op == Q4_OP_IQ2XXS) ? "iq2xxs" : "iq2xs"));
    (void)nm;
    if (op == Q4_OP_IQ1S) {
        if (tile == 4) q4_moe_fast_iq1s_4(w, row_off, cols, q8p, qdp, bsp, ssp, base, cnt, out, out_stride);
        else q4_moe_fast_iq1s_8(w, row_off, cols, q8p, qdp, bsp, ssp, base, cnt, out, out_stride);
    } else if (op == Q4_OP_IQ1M) {
        if (tile == 4) q4_moe_fast_iq1m_4(w, row_off, cols, q8p, qdp, bsp, ssp, base, cnt, out, out_stride);
        else q4_moe_fast_iq1m_8(w, row_off, cols, q8p, qdp, bsp, ssp, base, cnt, out, out_stride);
    } else if (op == Q4_OP_IQ2XXS) {
        if (tile == 4) q4_moe_fast_iq2xxs_4(w, row_off, cols, q8p, qdp, bsp, ssp, base, cnt, out, out_stride);
        else q4_moe_fast_iq2xxs_8(w, row_off, cols, q8p, qdp, bsp, ssp, base, cnt, out, out_stride);
    } else {
        if (tile == 4) q4_moe_fast_iq2xs_4(w, row_off, cols, q8p, qdp, bsp, ssp, base, cnt, out, out_stride);
        else q4_moe_fast_iq2xs_8(w, row_off, cols, q8p, qdp, bsp, ssp, base, cnt, out, out_stride);
    }
}
"""

def main():
    parts = [HEADER]
    for T in (4, 8):
        for op in ("iq1s", "iq1m", "iq2xxs", "iq2xs"):
            parts.append(gen_op(op, T))
            parts.append("")
    parts.append(DISPATCH)
    text = "\n".join(parts)
    p = "blood/src/qwen4_simd.c"
    s = open(p).read()
    marker = "// ---------------------------------------------------------------------------\n// Q4_PREFILL_MOE_FAST: direct packed-block decode"
    start = s.index(marker)
    end = s.index("typedef struct {\n    int op;\n    const uint8_t *w;\n    uint64_t gate_base, up_base;", start)
    s = s[:start] + text + "\n" + s[end:]
    open(p, "w").write(s)
    print("inserted", len(text), "chars")

if __name__ == "__main__":
    main()
