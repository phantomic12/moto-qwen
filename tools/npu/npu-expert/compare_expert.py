#!/usr/bin/env python3
"""Compare QNN expert outputs against the NEON float32 CPU reference.

usage: compare_expert.py <data_dir>
Expects out_<B>_w<4|8>_<plain|ws|ext>.f32 and ref_b<B>.f32 in data_dir.
"""
import glob
import os
import re
import sys
import numpy as np


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "."
    rows = []
    for path in sorted(glob.glob(os.path.join(d, "out_*_w*_*.f32"))):
        m = re.search(r"out_(\d+)_w(4|8)_(plain|ws|ext)\.f32$", path)
        if not m:
            continue
        B, w, var = int(m.group(1)), m.group(2), m.group(3)
        refp = os.path.join(d, f"ref_b{B}.f32")
        if not os.path.exists(refp):
            continue
        y = np.fromfile(path, dtype="<f4").astype(np.float64)
        r = np.fromfile(refp, dtype="<f4").astype(np.float64)
        e = y - r
        maxabs = float(np.max(np.abs(e)))
        rms_rel = float(np.sqrt(np.sum(e * e) / (np.sum(r * r) + 1e-30)))
        cos = float(np.dot(y, r) / (np.sqrt(np.dot(y, y) * np.dot(r, r)) + 1e-30))
        rows.append((B, int(w), var, maxabs, rms_rel, cos, float(np.max(np.abs(r)))))
    print(f"{'B':>4} {'W':>2} {'variant':<6} {'max_abs':>10} {'rms_rel':>10} {'cos':>12} {'max_ref':>10}")
    for B, w, var, ma, rr, c, mr in rows:
        print(f"{B:>4} {w:>2} {var:<6} {ma:>10.5f} {rr:>10.6f} {c:>12.9f} {mr:>10.4f}")


if __name__ == "__main__":
    main()
