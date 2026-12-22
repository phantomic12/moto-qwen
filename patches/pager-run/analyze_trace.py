#!/usr/bin/env python3
"""Analyze routing trace counts: total calls, per-tensor counts, hot coverage for K."""
import sys, collections, statistics

paths = sys.argv[1:]
counts = {}
total_ids = 0
total_lines = 0
for path in paths:
    with open(path, errors='replace') as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            name = parts[0]
            nt = int(parts[1]); ni = int(parts[2])
            ids = [int(x) for x in parts[3:3 + nt * ni]]
            if not ids:
                continue
            c = counts.setdefault(name, collections.Counter())
            for i in ids:
                c[i] += 1
            total_ids += len(ids)
            total_lines += 1
print(f"tensors={len(counts)} lines={total_lines} ids={total_ids}")
for K in (32, 48, 51, 60, 65, 71, 80, 94, 100, 110):
    hot = 0
    cov = 0
    for name, c in counts.items():
        top = c.most_common(K)
        hot += len(top)
        cov += sum(v for _, v in top)
    print(f"K={K:3d}/tensor pinned={hot:5d} ids={hot*120 if False else ''} coverage={cov/total_ids:.3f}")
# per-tensor expert count distribution
ns = [len(c) for c in counts.values()]
print("experts used per tensor: min/med/max", min(ns), statistics.median(ns), max(ns))
