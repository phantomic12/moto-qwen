#!/usr/bin/env python3
"""Generate fused gate+up direct-decode routed-MoE fast kernels."""
import sys

def gen(op, T):
    name = "q4_moe_fast_gu_%s_%d" % (op, T)
    o = []
    o.append("Q4_DOT4_TARGET static void %s(" % name)
    o.append("    const uint8_t *w, uint64_t goff, uint64_t uoff, uint64_t cols,")
    o.append("    const int8_t * const *q8p, const float * const *qdp,")
    o.append("    const int16_t * const *bsp, const int16_t * const *ssp,")
    o.append("    uint64_t base, uint64_t cnt, float *gout, float *uout, uint64_t out_stride) {")
    o.append("    const uint64_t blocks = cols / 256u;")
    o.append("    const int32x4_t zero = vdupq_n_s32(0);")
    o.append("    double sumg[cnt], sumu[cnt];")
    o.append("    for (uint64_t t = 0; t < cnt; ++t) { sumg[t] = 0.0; sumu[t] = 0.0; }")
    o.append("    for (uint64_t bi = 0; bi < blocks; ++bi) {")
    stride = {"iq1s": 50, "iq1m": 56, "iq2xxs": 66}[op]
    o.append("        const uint8_t *bg = w + goff + bi * %du;" % stride)
    o.append("        const uint8_t *bu = w + uoff + bi * %du;" % stride)
    if op == "iq1s":
        o.append("        float dg = q4_f16_to_f32(q4_ld16(bg));")
        o.append("        float du = q4_f16_to_f32(q4_ld16(bu));")
    elif op == "iq1m":
        for nm, blk in (("g", "bg"), ("u", "bu")):
            o.append("        uint32_t %s_sw0 = (uint32_t)%s[48] | ((uint32_t)%s[49] << 8);" % (nm, blk, blk))
            o.append("        uint32_t %s_sw1 = (uint32_t)%s[50] | ((uint32_t)%s[51] << 8);" % (nm, blk, blk))
            o.append("        uint32_t %s_sw2 = (uint32_t)%s[52] | ((uint32_t)%s[53] << 8);" % (nm, blk, blk))
            o.append("        uint32_t %s_sw3 = (uint32_t)%s[54] | ((uint32_t)%s[55] << 8);" % (nm, blk, blk))
            o.append("        uint32_t %s_sb = (%s_sw0 >> 12) | ((%s_sw1 >> 8) & 0x00f0u) | ((%s_sw2 >> 4) & 0x0f00u) | (%s_sw3 & 0xf000u);" % (nm, nm, nm, nm, nm))
            o.append("        float d%s = q4_f16_to_f32((uint16_t)%s_sb);" % (nm, nm))
            o.append("        double %sdsc = (double)d%s * 0.125;" % (nm, nm))
    else:
        o.append("        float dg = q4_f16_to_f32(q4_ld16(bg));")
        o.append("        float du = q4_f16_to_f32(q4_ld16(bu));")

    def decode_weight(blk, ib, v, side):
        """Emit decode of one sub-block into vector vars and metadata. side = g/u."""
        lines = []
        if op == "iq1s":
            lines.append("uint32_t qh_%s = (uint32_t)q4_ld16(%s + 34u + 2u * %du);" % (side, blk, ib))
            lines.append("uint32_t q4v_%s = q4_ld32(%s + 2u + 4u * %du);" % (side, blk, ib))
            lines.append("uint64_t j0_%s = (uint64_t)((q4v_%s & 0xFFu) | (((qh_%s >> 0u) & 7u) << 8));" % (side, side, side))
            lines.append("uint64_t j1_%s = (uint64_t)(((q4v_%s >> 8) & 0xFFu) | (((qh_%s >> 3u) & 7u) << 8));" % (side, side, side))
            lines.append("uint64_t j2_%s = (uint64_t)(((q4v_%s >> 16) & 0xFFu) | (((qh_%s >> 6u) & 7u) << 8));" % (side, side, side))
            lines.append("uint64_t j3_%s = (uint64_t)(((q4v_%s >> 24) & 0xFFu) | (((qh_%s >> 9u) & 7u) << 8));" % (side, side, side))
            lines.append("int8x16_t gg01_%s = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ1S_GRID[j0_%s]), vld1_s8((const int8_t *)&Q4_IQ1S_GRID[j1_%s]));" % (side, side, side))
            lines.append("int8x16_t gg23_%s = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ1S_GRID[j2_%s]), vld1_s8((const int8_t *)&Q4_IQ1S_GRID[j3_%s]));" % (side, side, side))
            lines.append("int32_t ls_%s = (int32_t)(2u * ((qh_%s >> 12) & 7u) + 1u);" % (side, side))
            lines.append("int32_t cw_%s = (qh_%s & 0x8000u) ? -ls_%s : ls_%s;" % (side, side, side, side))
        elif op == "iq1m":
            sw = "%s_sw%d" % (side, ib // 2)
            sh = 6 * (ib % 2)
            lines.append("int32_t o0_%s = (int32_t)(2u * ((%s >> %du) & 7u) + 1u);" % (side, sw, sh))
            lines.append("int32_t o1_%s = (int32_t)(2u * ((%s >> %du) & 7u) + 1u);" % (side, sw, sh + 3))
            lines.append("uint32_t qhb_%s = 2u * %du;" % (side, ib))
            lines.append("uint32_t qh0_%s = %s[32u + qhb_%s], qh1_%s = %s[32u + qhb_%s + 1u];" % (side, blk, side, side, blk, side))
            lines.append("uint32_t qob_%s = 4u * %du;" % (side, ib))
            lines.append("uint64_t j0_%s = (uint64_t)(%s[qob_%s] | ((qh0_%s << 8) & 0x700u));" % (side, blk, side, side))
            lines.append("uint64_t j1_%s = (uint64_t)(%s[qob_%s + 1u] | ((qh0_%s << 4) & 0x700u));" % (side, blk, side, side))
            lines.append("uint64_t j2_%s = (uint64_t)(%s[qob_%s + 2u] | ((qh1_%s << 8) & 0x700u));" % (side, blk, side, side))
            lines.append("uint64_t j3_%s = (uint64_t)(%s[qob_%s + 3u] | ((qh1_%s << 4) & 0x700u));" % (side, blk, side, side))
            lines.append("int8x16_t gg01_%s = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ1S_GRID[j0_%s]), vld1_s8((const int8_t *)&Q4_IQ1S_GRID[j1_%s]));" % (side, side, side))
            lines.append("int8x16_t gg23_%s = vcombine_s8(vld1_s8((const int8_t *)&Q4_IQ1S_GRID[j2_%s]), vld1_s8((const int8_t *)&Q4_IQ1S_GRID[j3_%s]));" % (side, side, side))
            lines.append("int8x16_t w01_%s = vmulq_s8(gg01_%s, vdupq_n_s8((int8_t)(o0_%s * 8)));" % (side, side, side))
            lines.append("int8x16_t w23_%s = vmulq_s8(gg23_%s, vdupq_n_s8((int8_t)(o1_%s * 8)));" % (side, side, side))
            lines.append("int32_t d0_%s = (qh0_%s & 8u) ? -1 : 1, d1_%s = (qh0_%s & 0x80u) ? -1 : 1, d2_%s = (qh1_%s & 8u) ? -1 : 1, d3_%s = (qh1_%s & 0x80u) ? -1 : 1;" % (side, side, side, side, side, side, side, side))
            lines.append("int32_t cc0_%s = o0_%s * d0_%s, cc1_%s = o0_%s * d1_%s, cc2_%s = o1_%s * d2_%s, cc3_%s = o1_%s * d3_%s;" % (side, side, side, side, side, side, side, side, side, side, side, side))
        else:
            lines.append("uint64_t qo_%s = 2u + 8u * %du;" % (side, ib))
            lines.append("uint32_t aw0_%s = q4_ld32(%s + qo_%s), aw1_%s = q4_ld32(%s + qo_%s + 4u);" % (side, blk, side, side, blk, side))
            for l in range(4):
                lines.append("int8x8_t t%d_%s = vmul_s8(vreinterpret_s8_u8(vld1_u8((const uint8_t *)&Q4_IQ2XXS_GRID[(aw0_%s >> %du) & 0xFFu])), vld1_s8(Q4_SIGN8[(aw1_%s >> %du) & 127u]));" % (l, side, side, 8 * l, side, 7 * l))
            lines.append("int8x16_t gg01_%s = vcombine_s8(t0_%s, t1_%s);" % (side, side, side))
            lines.append("int8x16_t gg23_%s = vcombine_s8(t2_%s, t3_%s);" % (side, side, side))
            lines.append("int32_t ls_%s = (int32_t)(2u * (aw1_%s >> 28) + 1u);" % (side, side))
        return lines

    def emit_tile(tokens, ind, texprs, t0expr, tile_name):
        """tokens: list of ti indices; texprs: list of C token expressions."""
        Tn = len(tokens)
        for ti in tokens:
            o.append(ind + "const int8_t *q%d = q8p[base + %s];" % (ti, texprs[ti]))
            o.append(ind + "const float *qd%d = qdp[base + %s];" % (ti, texprs[ti]))
            if op == "iq1s":
                o.append(ind + "const int16_t *bs%d = bsp[base + %s];" % (ti, texprs[ti]))
            if op == "iq1m":
                o.append(ind + "const int16_t *ss%d = ssp[base + %s];" % (ti, texprs[ti]))
        decl = "int32x4_t " + ", ".join("ag%d = zero" % i for i in range(Tn)) + ", " + ", ".join("au%d = zero" % i for i in range(Tn)) + ";"
        if op in ("iq1s", "iq1m"):
            decl += " int32_t " + ", ".join("cg%d = 0" % i for i in range(Tn)) + ", " + ", ".join("cu%d = 0" % i for i in range(Tn)) + ";"
        o.append(ind + decl)
        for ib in range(8):
            o.append(ind + "{")
            i2 = ind + "    "
            for ml in decode_weight("bg", ib, "g", "g"):
                o.append(i2 + ml)
            for ml in decode_weight("bu", ib, "u", "u"):
                o.append(i2 + ml)
            o.append(i2 + "uint64_t off = bi * 256u + %du * 32u;" % ib)
            if op == "iq1s":
                o.append(i2 + "uint64_t bo = bi * 16u + 2u * %du;" % ib)
            if op == "iq1m":
                o.append(i2 + "uint64_t si = (bi * 8u + %du) * 12u;" % ib)
            for ti in tokens:
                o.append(i2 + "{")
                o.append(i2 + "    const int8_t *aq = q%d + off;" % ti)
                o.append(i2 + "    int8x16_t a01 = vld1q_s8(aq);")
                o.append(i2 + "    int8x16_t a23 = vld1q_s8(aq + 16u);")
                if op == "iq1s":
                    o.append(i2 + "    int32x4_t dgv = vdotq_s32(zero, gg01_g, a01); dgv = vdotq_s32(dgv, gg23_g, a23);")
                    o.append(i2 + "    ag%d = vmlaq_n_s32(ag%d, dgv, ls_g);" % (ti, ti))
                    o.append(i2 + "    int32_t bsg = (int32_t)bs%d[bo] + (int32_t)bs%d[bo + 1u];" % (ti, ti))
                    o.append(i2 + "    cg%d += cw_g * bsg;" % ti)
                    o.append(i2 + "    int32x4_t duv = vdotq_s32(zero, gg01_u, a01); duv = vdotq_s32(duv, gg23_u, a23);")
                    o.append(i2 + "    au%d = vmlaq_n_s32(au%d, duv, ls_u);" % (ti, ti))
                    o.append(i2 + "    int32_t bsu = (int32_t)bs%d[bo] + (int32_t)bs%d[bo + 1u];" % (ti, ti))
                    o.append(i2 + "    cu%d += cw_u * bsu;" % ti)
                elif op == "iq1m":
                    o.append(i2 + "    const int16_t *qs = ss%d + si;" % ti)
                    o.append(i2 + "    int32_t q0v = (int32_t)qs[0], q1v = (int32_t)qs[1], q2v = (int32_t)qs[2], q3v = (int32_t)qs[3];")
                    o.append(i2 + "    int32x4_t dgv = vdotq_s32(zero, w01_g, a01); dgv = vdotq_s32(dgv, w23_g, a23);")
                    o.append(i2 + "    ag%d = vaddq_s32(ag%d, dgv);" % (ti, ti))
                    o.append(i2 + "    cg%d += cc0_g * q0v + cc1_g * q1v + cc2_g * q2v + cc3_g * q3v;" % ti)
                    o.append(i2 + "    int32x4_t duv = vdotq_s32(zero, w01_u, a01); duv = vdotq_s32(duv, w23_u, a23);")
                    o.append(i2 + "    au%d = vaddq_s32(au%d, duv);" % (ti, ti))
                    o.append(i2 + "    cu%d += cc0_u * q0v + cc1_u * q1v + cc2_u * q2v + cc3_u * q3v;" % ti)
                else:
                    o.append(i2 + "    int32x4_t dgv = vdotq_s32(zero, gg01_g, a01); dgv = vdotq_s32(dgv, gg23_g, a23);")
                    o.append(i2 + "    ag%d = vmlaq_n_s32(ag%d, dgv, ls_g);" % (ti, ti))
                    o.append(i2 + "    int32x4_t duv = vdotq_s32(zero, gg01_u, a01); duv = vdotq_s32(duv, gg23_u, a23);")
                    o.append(i2 + "    au%d = vmlaq_n_s32(au%d, duv, ls_u);" % (ti, ti))
                o.append(i2 + "}")
            o.append(ind + "}")
        for ti in tokens:
            if op == "iq1s":
                o.append(ind + "sumg[%s] += (double)dg * (double)qd%d[bi] * (double)((float)vaddvq_s32(ag%d) + 0.125f * (float)cg%d);" % (texprs[ti], ti, ti, ti))
                o.append(ind + "sumu[%s] += (double)du * (double)qd%d[bi] * (double)((float)vaddvq_s32(au%d) + 0.125f * (float)cu%d);" % (texprs[ti], ti, ti, ti))
            elif op == "iq1m":
                o.append(ind + "sumg[%s] += (gdsc * (double)(vaddvq_s32(ag%d) + cg%d)) * (double)qd%d[bi];" % (texprs[ti], ti, ti, ti))
                o.append(ind + "sumu[%s] += (udsc * (double)(vaddvq_s32(au%d) + cu%d)) * (double)qd%d[bi];" % (texprs[ti], ti, ti, ti))
            else:
                o.append(ind + "sumg[%s] += (double)dg * (double)qd%d[bi] * (double)(float)vaddvq_s32(ag%d);" % (texprs[ti], ti, ti))
                o.append(ind + "sumu[%s] += (double)du * (double)qd%d[bi] * (double)(float)vaddvq_s32(au%d);" % (texprs[ti], ti, ti))

    o.append("        uint64_t ntt = cnt & ~(uint64_t)%du;" % (T - 1))
    o.append("        for (uint64_t t0 = 0; t0 < ntt; t0 += %du) {" % T)
    emit_tile(list(range(T)), "            ", ["t0 + %du" % ti for ti in range(T)], "t0", "tile")
    o.append("        }")
    o.append("        for (uint64_t tt = ntt; tt < cnt; ++tt) {")
    emit_tile([0], "            ", ["tt"], "tt", "tail")
    o.append("        }")
    o.append("    }")
    if op == "iq2xxs":
        o.append("    for (uint64_t t = 0; t < cnt; ++t) {")
        o.append("        gout[(base + t) * out_stride] = 0.125f * (float)sumg[t];")
        o.append("        uout[(base + t) * out_stride] = 0.125f * (float)sumu[t];")
        o.append("    }")
    else:
        o.append("    for (uint64_t t = 0; t < cnt; ++t) {")
        o.append("        gout[(base + t) * out_stride] = (float)sumg[t];")
        o.append("        uout[(base + t) * out_stride] = (float)sumu[t];")
        o.append("    }")
    o.append("}")
    return "\n".join(o)

def main():
    parts = ["// Q4_MOE_FAST_GU_START"]
    for T in (4, 8):
        for op in ("iq1s", "iq1m", "iq2xxs"):
            parts.append(gen(op, T))
            parts.append("")
    parts.append("static int q4_moe_fast_gu_tile(void) {")
    parts.append('    const char *e = getenv("Q4_PREFILL_MOE_GUT");')
    parts.append("    return (e && atoi(e) == 8) ? 8 : 4;")
    parts.append("}")
    parts.append("static void q4_moe_fast_gu(int op, int tile, const uint8_t *w, uint64_t goff, uint64_t uoff, uint64_t cols,")
    parts.append("                           const int8_t * const *q8p, const float * const *qdp,")
    parts.append("                           const int16_t * const *bsp, const int16_t * const *ssp,")
    parts.append("                           uint64_t base, uint64_t cnt, float *gout, float *uout, uint64_t out_stride) {")
    for op in ("iq1s", "iq1m", "iq2xxs"):
        kw = "if" if op == "iq1s" else "else if"
        parts.append("    %s (op == Q4_OP_%s) {" % (kw, op.upper()))
        parts.append("        if (tile == 8) q4_moe_fast_gu_%s_8(w, goff, uoff, cols, q8p, qdp, bsp, ssp, base, cnt, gout, uout, out_stride);" % op)
        parts.append("        else q4_moe_fast_gu_%s_4(w, goff, uoff, cols, q8p, qdp, bsp, ssp, base, cnt, gout, uout, out_stride);" % op)
        parts.append("    }")
    parts.append("}")
    parts.append("// Q4_MOE_FAST_GU_END")
    text = "\n".join(parts) + "\n"
    p = "blood/src/qwen4_simd.c"
    s = open(p).read()
    a = "// Q4_MOE_FAST_GU_START"
    b = "// Q4_MOE_FAST_GU_END"
    if a in s and b in s:
        i = s.index(a); j = s.index(b, i) + len(b)
        s = s[:i] + text.rstrip("\n") + s[j:]
    else:
        anchor = "static int q4_prefill_moe_fast_enabled(void)"
        k = s.index(anchor)
        s = s[:k] + text + "\n" + s[k:]
    open(p, "w").write(s)
    print("wrote fused gu", len(text))

if __name__ == "__main__":
    main()
