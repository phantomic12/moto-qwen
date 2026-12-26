#!/usr/bin/env python3
"""Compare NPU small-shape outputs with the CPU NEON reference.
usage: compare_small.py <data_dir>  (files: multi_ws_out_bB.f32, ref_bB.f32,
small_bB_out.f32, multi_ws_out_xq_bB.f32)
"""
import os
import struct
import sys

d = sys.argv[1]


def load(name):
    data = open(os.path.join(d, name), "rb").read()
    n = len(data) // 4
    return struct.unpack(f"<{n}f", data)


for B in (8, 16, 32, 64):
    y_npu = load(f"multi_ws_out_b{B}.f32")
    y_ws = load(f"multi_ws_ext_out_b{B}.f32")
    y_s = load(f"small_b{B}_out_b{B}.f32")
    y_ref = load(f"ref_b{B}.f32")
    y_xq = load(f"multi_ws_out_xq_b{B}.f32")
    n = len(y_npu)
    max_abs = max(abs(a - b) for a, b in zip(y_npu, y_ref))
    mean_abs = sum(abs(a - b) for a, b in zip(y_npu, y_ref)) / n
    rel_l2 = (sum((a - b) ** 2 for a, b in zip(y_npu, y_ref)) ** 0.5) / (
        sum(b * b for b in y_ref) ** 0.5 + 1e-30
    )
    max_x = max(abs(v) for v in y_xq)
    max_y = max(abs(v) for v in y_ref)
    ref_rms = (sum(v * v for v in y_ref) / n) ** 0.5
    ws_same = y_npu == y_ws
    single_same = y_npu == y_s
    print(
        f"B={B:2d} n={n} max|x|={max_x:.3f} max|y_ref|={max_y:.3f} rms_ref={ref_rms:.3f} "
        f"npu_vs_ref max_abs={max_abs:.5f} mean_abs={mean_abs:.6f} rel_l2={rel_l2:.4f} "
        f"multi_ws_eq_single={single_same} multi_ws_plain_eq_ext={ws_same}"
    )
