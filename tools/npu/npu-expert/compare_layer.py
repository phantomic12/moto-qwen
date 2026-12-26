#!/usr/bin/env python3
"""Compare the NPU layer prototype output with the CPU NEON reference.
usage: compare_layer.py <npu_out.f32> <ref_out.f32>
"""
import struct
import sys


def load(p):
    d = open(p, "rb").read()
    n = len(d) // 4
    return struct.unpack(f"<{n}f", d)


a = load(sys.argv[1])
b = load(sys.argv[2])
n = len(a)
assert n == len(b) == 256 * 2048, (n, len(b))
max_abs = max(abs(x - y) for x, y in zip(a, b))
mean_abs = sum(abs(x - y) for x, y in zip(a, b)) / n
rel_l2 = (sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5) / (
    sum(y * y for y in b) ** 0.5 + 1e-30
)
print(
    f"layer compare n={n} max_abs={max_abs:.6f} mean_abs={mean_abs:.6f} rel_l2={rel_l2:.6f} "
    f"max_abs_ref={max(abs(v) for v in b):.4f} rms_ref={(sum(v*v for v in b)/n)**0.5:.4f}"
)
