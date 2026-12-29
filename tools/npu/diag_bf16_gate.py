#!/usr/bin/env python3
"""Summarize B=31 hook/layer isolation dumps against the HF-dense BF16 gate."""
import glob
import os
import re
import sys

import numpy as np

DIAG = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "bench", "npu_corpus")
CPU = 148.5033031716549
REF = 153.85068575938422


def get_sum(path):
    text = open(path, "rb").read().decode("utf-8", "ignore")
    m = re.search(r"ppl_result: count=31 sum_nll=([0-9.eE+-]+)", text)
    return float(m.group(1)) if m else None


def row(name, value, kind="layer"):
    return (kind, name, value, value - CPU, abs(value - REF) - abs(CPU - REF))


rows = []
for hook, fn in [("QKV", "iso2_qkv_b31.log"), ("ATTN", "iso2_attn_b31.log"), ("FFN", "iso2_ffn_b31.log")]:
    v = get_sum(os.path.join(DIAG, fn))
    if v is not None:
        rows.append(row(hook, v, "hook_all_layers"))
with open(os.path.join(OUT, "diag_hooks_b31.tsv"), "w") as f:
    f.write("hook\tsum_nll\tdelta_vs_cpu\tdist_change_vs_hf\n")
    for _, name, v, d, c in rows:
        f.write("%s\t%.12f\t%+.6f\t%+.6f\n" % (name, v, d, c))

for shape, pat in [("qkv", "qkv_layer_*.log"), ("attn", "attn_layer_*.log"), ("ffn", "ffn_layer_*.log")]:
    out = []
    for path in glob.glob(os.path.join(DIAG, pat)):
        layer = int(re.search(r"_(\d+)\.log$", path).group(1))
        v = get_sum(path)
        if v is not None:
            out.append(row(layer, v))
    out.sort(key=lambda r: r[1])
    with open(os.path.join(OUT, "diag_%s_layers_b31.tsv" % shape), "w") as f:
        f.write("layer\tsum_nll\tdelta_vs_cpu\tdist_change_vs_hf\n")
        for _, layer, v, d, c in out:
            f.write("%d\t%.12f\t%+.6f\t%+.6f\n" % (layer, v, d, c))

# Hidden-state rel_L2 vs CPU, layers 0-5.
hidden = {}
for tag in ("cpu", "qkv", "attn", "ffn", "all"):
    d = os.path.join(DIAG, "hid_" + tag)
    vals = []
    for layer in range(6):
        vals.append(np.fromfile(os.path.join(d, "l%d_hc.bin" % layer), dtype=np.float32).reshape(-1, 8192))
    hidden[tag] = vals
with open(os.path.join(OUT, "diag_hidden_rel.tsv"), "w") as f:
    f.write("layer\tqkv_rel_l2\tattn_rel_l2\tffn_rel_l2\tall_rel_l2\n")
    for layer in range(6):
        base = hidden["cpu"][layer]
        den = np.sqrt(np.sum(base.astype(np.float64) ** 2))
        vals = []
        for tag in ("qkv", "attn", "ffn", "all"):
            diff = hidden[tag][layer].astype(np.float64) - base.astype(np.float64)
            vals.append(np.sqrt(np.sum(diff * diff)) / den)
        f.write("%d\t%.8f\t%.8f\t%.8f\t%.8f\n" % (layer, vals[0], vals[1], vals[2], vals[3]))

print("hook isolation B=31 (CPU %.9f, HF ref %.9f)" % (CPU, REF))
for _, name, v, d, c in rows:
    print("%-5s %.9f delta=%+.6f dist_change=%+.6f" % (name, v, d, c))
for shape in ("qkv", "ffn", "attn"):
    print(shape, "largest away-from-HF single-layer shifts:")
    lines = open(os.path.join(OUT, "diag_%s_layers_b31.tsv" % shape)).read().splitlines()[1:]
    arr = [line.split("\t") for line in lines]
    arr.sort(key=lambda x: float(x[2]))
    for x in arr[:5]:
        print("  layer %s delta=%s dist_change=%s" % (x[0], x[2], x[3]))
