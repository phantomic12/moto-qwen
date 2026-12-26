#!/usr/bin/env python3
"""Parse Q4_MOE_ROUTE_STATS=1 logs and print per-layer distinct expert counts.

usage: density_analysis.py <route_256.txt> <route_512.txt> [route_1024.txt]
Each file has 40 lines per prefill chunk (layer=0..39, B=<chunk size>).
"""
import re
import sys


def load(path):
    rows = []
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = re.search(r"moe_route: layer=(\d+) B=(\d+) pairs=(\d+) distinct=(\d+) toks_per_hit=([\d.]+)", line)
        if m:
            rows.append((int(m.group(1)), int(m.group(2)), int(m.group(3)),
                         int(m.group(4)), float(m.group(5))))
    return rows


def main():
    for path in sys.argv[1:]:
        rows = load(path)
        if not rows:
            continue
        B = rows[0][1]
        chunks = len(rows) // 40
        by_layer = {}
        for lay, _, pairs, dist, tph in rows:
            by_layer.setdefault(lay, []).append((dist, tph))
        avg_all = sum(r[3] for r in rows) / len(rows)
        print(f"== {path}: B={B} chunks={chunks} rows={len(rows)}")
        print(f"avg distinct={avg_all:.2f} min={min(r[3] for r in rows)} max={max(r[3] for r in rows)} "
              f"avg_toks_per_hit={sum(r[2] for r in rows) / sum(r[3] for r in rows):.2f}")
        print("per-layer avg distinct (over chunks) and avg tokens/hit:")
        for lay in range(40):
            vals = by_layer[lay]
            d = sum(v[0] for v in vals) / len(vals)
            t = sum(v[1] for v in vals) / len(vals)
            print(f"  layer {lay:2d}: distinct={d:6.2f} toks_per_hit={t:6.2f} "
                  f"chunks={[v[0] for v in vals]}")


if __name__ == "__main__":
    main()
