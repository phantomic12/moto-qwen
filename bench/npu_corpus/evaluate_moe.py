#!/usr/bin/env python3
"""Evaluate all-hooks + MoE NPU ring4 against the 24-passage pooled gate."""
import glob
import os
import re

ROOT = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(ROOT)

KINDS = {
    1: "prose", 2: "prose", 3: "prose", 4: "prose",
    5: "code", 6: "code", 7: "code", 8: "code",
    9: "technical", 10: "technical", 11: "technical", 12: "technical",
    13: "prose", 14: "prose", 15: "prose", 16: "prose",
    17: "code", 18: "code", 19: "code", 20: "code",
    21: "technical", 22: "technical", 23: "technical", 24: "technical",
}


def load_sum(pat):
    out = {}
    for p in glob.glob(pat):
        m = re.search(r"ppl_result: count=(\d+) sum_nll=([0-9.eE+-]+)", open(p).read())
        if m:
            out[os.path.basename(p).split("_")[0]] = (int(m.group(1)), float(m.group(2)))
    return out


def main():
    refs = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "ref_hf_dense_group*.txt"))) + \
            sorted(glob.glob(os.path.join(ROOT, "ref_hf_dense_new_group*.txt"))):
        for line in open(p):
            m = re.search(r"set=passage(\d+)\.tok B=(\d+) sum_nll=([0-9.eE+-]+)", line)
            if m:
                refs["passage" + m.group(1)] = float(m.group(3))
    cpu = load_sum(os.path.join(ROOT, "phone_out", "passage*_cpu.log"))
    moe = load_sum(os.path.join(ROOT, "phone_out_moe", "passage*_npu.log"))
    rows = []
    for i in range(1, 25):
        name = "passage%02d" % i
        B, c = cpu[name]
        Bn, n = moe[name]
        assert B == Bn, (name, B, Bn)
        ref = refs[name]
        dc, dn = abs(c - ref), abs(n - ref)
        pct = 100.0 * (n - c) / abs(c)
        rows.append((name, KINDS[i], B, ref, c, n, dc, dn, pct))
    n = len(rows)
    tokens = sum(r[2] for r in rows)
    ref_sum = sum(r[3] for r in rows)
    cpu_sum = sum(r[4] for r in rows)
    moe_sum = sum(r[5] for r in rows)
    cpu_pool = abs(cpu_sum - ref_sum)
    moe_pool = abs(moe_sum - ref_sum)
    gap = moe_pool - cpu_pool
    max_pct = max(rows, key=lambda r: r[8])
    wins = sum(1 for r in rows if r[7] < r[6])
    ok = moe_pool <= cpu_pool and all(r[8] <= 2.0 for r in rows)
    print("tokens=%d ref=%.6f cpu=%.6f moe=%.6f cpu_pool=%.6f moe_pool=%.6f gap=%.6f wins=%d/24 max_pct=%.4f%% pass=%s" %
          (tokens, ref_sum, cpu_sum, moe_sum, cpu_pool, moe_pool, gap, wins, max_pct[8], ok))
    print("max_worse=%s" % max_pct[0])
    for r in rows:
        print("%s\t%s\t%d\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%+.4f%%" %
              (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]))
    tsv = os.path.join(ROOT, "results_moe.tsv")
    with open(tsv, "w") as f:
        f.write("set\tkind\tB\tref\tcpu\tmoe\tcpu_dist\tmoe_dist\tmoe_vs_cpu_pct\n")
        for r in rows:
            f.write("%s\t%s\t%d\t%.17g\t%.17g\t%.17g\t%.10f\t%.10f\t%+.4f\n" % r)


if __name__ == "__main__":
    main()
