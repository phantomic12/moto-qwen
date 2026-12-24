#!/usr/bin/env python3
"""Compare Blood f32/f64 short-prompt outputs and per-layer hidden tables.

Usage:
  qwen4_f64_compare.py F32_DIR F64_DIR LLAMA_HIDDEN LLAMA_LOGITS \
      [REF2_LOGITS] [LAYERS_F32_LOG] [LAYERS_F64_LOG]

F32_DIR/F64_DIR contain prompt_l_last-39.bin and logits_prompt.bin.
LLAMA_HIDDEN is the llama.cpp prompt_l_last-39.bin (last 8192 f32 values
are the last prompt token).  LLAMA_LOGITS is the flash-off prompt logits.
"""
import math
import re
import struct
import sys


def load_f32(path):
    data = open(path, "rb").read()
    n = len(data) // 4
    return struct.unpack("<%df" % n, data[:n * 4])


def max_abs(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def parse_layers(path):
    rows = []
    for line in open(path):
        m = re.match(r"layer (\d+): (\S+) (\S+) (\S+)", line)
        if m:
            rows.append((int(m.group(1)), float(m.group(2)),
                         float(m.group(3)), float(m.group(4))))
    return rows


def ratios(vals):
    out = []
    for i in range(1, len(vals)):
        if vals[i - 1] > 0:
            out.append(vals[i] / vals[i - 1])
    if not out:
        return 0.0, 0.0, 0.0
    arith = sum(out) / len(out)
    geom = math.exp(sum(math.log(x) for x in out) / len(out))
    late = out[2:]
    late_geom = (math.exp(sum(math.log(x) for x in late) / len(late))
                 if late and all(x > 0 for x in late) else 0.0)
    return arith, geom, late_geom


def main():
    if len(sys.argv) < 5:
        print(__doc__)
        return 2
    f32_dir, f64_dir, llama_h, llama_l = sys.argv[1:5]
    ref2_l = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "-" else None
    layers_f32 = sys.argv[6] if len(sys.argv) > 6 else None
    layers_f64 = sys.argv[7] if len(sys.argv) > 7 else None

    h32 = load_f32(f32_dir + "/prompt_l_last-39.bin")
    h64 = load_f32(f64_dir + "/prompt_l_last-39.bin")
    hl = load_f32(llama_h)
    if len(hl) > 8192:
        hl = hl[-8192:]
    l32 = load_f32(f32_dir + "/logits_prompt.bin")
    l64 = load_f32(f64_dir + "/logits_prompt.bin")
    ll = load_f32(llama_l)

    print("hidden f32 vs f64: %.9g" % max_abs(h32, h64))
    print("hidden f32 vs llama: %.9g" % max_abs(h32, hl))
    print("hidden f64 vs llama: %.9g" % max_abs(h64, hl))
    print("logits f32 vs f64: %.9g" % max_abs(l32, l64))
    print("logits f32 vs llama: %.9g" % max_abs(l32, ll))
    print("logits f64 vs llama: %.9g" % max_abs(l64, ll))
    if ref2_l:
        lr = load_f32(ref2_l)
        print("logits f32 vs ref2: %.9g" % max_abs(l32, lr))
        print("logits f64 vs ref2: %.9g" % max_abs(l64, lr))

    if layers_f32 and layers_f64:
        r32 = parse_layers(layers_f32)
        r64 = parse_layers(layers_f64)
        print("layer  f32_tok0  f32_tok1  f64_tok0  f64_tok1")
        for i in range(len(r32)):
            print("%2d  %.9g  %.9g  %.9g  %.9g" %
                  (r32[i][0], r32[i][1], r32[i][2], r64[i][1], r64[i][2]))
        for name, rows in (("f32", r32), ("f64", r64)):
            for label, idx in (("tok0", 1), ("tok1", 2), ("max", 3)):
                ar, gm, lgm = ratios([r[idx] for r in rows])
                print("%s %s: arith=%.6g geom=%.6g late_geom=%.6g" %
                      (name, label, ar, gm, lgm))
    return 0


if __name__ == "__main__":
    sys.exit(main())
