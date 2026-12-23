#!/usr/bin/env python3
"""Compare two llama.cpp noise-floor output dirs (or a Blood error table).

Usage: qwen4_noise_compare.py DIR_A DIR_B [BLOOD_ERRORS_TXT]
Reads hidden/prompt_l_last-N.bin, logits_*.bin and ids.txt.
For layer 39 the file already holds the last prompt token; for layers
0..38 the prompt tensor has shape [2048,4,31] and we take the last token
slice. Prints per-layer max abs diff, relative error, mean hidden norm.
If BLOOD_ERRORS_TXT is given, each line is "layer e0 e1" (max hidden error
for token0/token1 of the 9419/11 check) and it computes relative errors and
norms against DIR_A's 9419/11 l_last files when present.
"""
import os
import struct
import sys
import math


def load_f32(path):
    with open(path, "rb") as f:
        data = f.read()
    n = len(data) // 4
    return list(struct.unpack("<%df" % n, data[:n * 4]))


def last_token_hidden(path):
    vals = load_f32(path)
    if len(vals) > 8192:
        vals = vals[-8192:]
    return vals


def stats(a, b):
    n = len(a)
    md = 0.0
    maxa = 0.0
    maxb = 0.0
    sa = 0.0
    sb = 0.0
    for x, y in zip(a, b):
        d = abs(x - y)
        if d > md:
            md = d
        if abs(x) > maxa:
            maxa = abs(x)
        if abs(y) > maxb:
            maxb = abs(y)
        sa += x * x
        sb += y * y
    rmsa = math.sqrt(sa / n)
    rmsb = math.sqrt(sb / n)
    rel = md / maxa if maxa > 0 else 0.0
    return md, maxa, maxb, rel, rmsa, rmsb


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    da, db = sys.argv[1], sys.argv[2]
    blood_file = sys.argv[3] if len(sys.argv) > 3 else None
    print("=== prompt last-token hidden: %s vs %s ===" % (da, db))
    print("layer  max_abs_diff  rel_err  max_abs  mean_norm_A  mean_norm_B")
    for il in range(40):
        pa = os.path.join(da, "hidden", "prompt_l_last-%d.bin" % il)
        pb = os.path.join(db, "hidden", "prompt_l_last-%d.bin" % il)
        if not (os.path.exists(pa) and os.path.exists(pb)):
            continue
        a = last_token_hidden(pa)
        b = last_token_hidden(pb)
        md, ma, mb, rel, ra, rb = stats(a, b)
        print("%2d  %.9g  %.6g  %.6g  %.6g  %.6g" % (il, md, rel, ma, ra, rb))
    print("=== logits ===")
    names = ["logits_prompt.bin"] + ["logits_gen%d.bin" % s for s in range(1, 8)]
    for name in names:
        pa = os.path.join(da, name)
        pb = os.path.join(db, name)
        if not (os.path.exists(pa) and os.path.exists(pb)):
            continue
        a = load_f32(pa)
        b = load_f32(pb)
        md, ma, mb, rel, ra, rb = stats(a, b)
        print("%s max_abs_diff=%.9g rel_err=%.6g max_abs_A=%.6g mean_norm_A=%.6g" %
              (name, md, rel, ma, ra))
    pa = os.path.join(da, "ids.txt")
    pb = os.path.join(db, "ids.txt")
    if os.path.exists(pa) and os.path.exists(pb):
        ia = [int(x) for x in open(pa).read().split()]
        ib = [int(x) for x in open(pb).read().split()]
        match = sum(1 for x, y in zip(ia, ib) if x == y)
        print("ids_A=%s" % " ".join(str(x) for x in ia))
        print("ids_B=%s" % " ".join(str(x) for x in ib))
        print("id_matches=%d/%d" % (match, min(len(ia), len(ib))))
    if blood_file:
        print("=== Blood vs %s hidden (9419/11 files if present) ===" % da)
        print("layer  blood_max_err  ref_max_abs  rel_err  mean_norm_ref")
        rows = []
        for line in open(blood_file):
            parts = line.split()
            if len(parts) == 3:
                rows.append((int(parts[0]), float(parts[1]), float(parts[2])))
        for il, e0, e1 in rows:
            # match the token0/token1 files under da if laid out as t0_tok/last
            pa = os.path.join(da, "t0", "l_last-%d.bin" % il)
            pb = os.path.join(da, "t1", "l_last-%d.bin" % il)
            if not (os.path.exists(pa) and os.path.exists(pb)):
                continue
            a = load_f32(pa)
            b = load_f32(pb)
            e = max(e0, e1)
            ma = max(abs(x) for x in a)
            mb = max(abs(x) for x in b)
            refmax = max(ma, mb)
            rms = math.sqrt((sum(x*x for x in a) + sum(x*x for x in b)) / (len(a) + len(b)))
            print("%2d  %.9g  %.6g  %.6g  %.6g" % (il, e, refmax, e / refmax if refmax else 0, rms))
    return 0


if __name__ == "__main__":
    sys.exit(main())
