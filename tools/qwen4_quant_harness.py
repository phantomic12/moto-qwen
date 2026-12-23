#!/usr/bin/env python3
"""Byte-compare Blood q8_0/q8_K quantizers with llama.cpp quantizers.

Usage: qwen4_quant_harness.py BLOOD_BIN REF_BIN
Uses temporary files in the system temp directory.
"""
import os
import random
import struct
import subprocess
import sys
import tempfile


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def pack_floats(vals):
    return struct.pack("<%df" % len(vals), *vals)


def next_after(x, direction):
    import math
    return f32(math.nextafter(f32(x), math.inf if direction > 0 else -math.inf))


def make_q80_vectors():
    rng = random.Random(12345)
    vals = []
    # Random blocks with random scales and mixed signs.
    for _ in range(80):
        scale = f32(10.0 ** rng.uniform(-4.0, 4.0))
        sign = -1.0 if rng.random() < 0.5 else 1.0
        block = [f32(sign * scale * rng.uniform(-1.0, 1.0)) for _ in range(32)]
        block[rng.randrange(32)] = f32(sign * scale)
        vals.extend(block)
    # Exact half-integer ties, max=127 gives id=1.
    ties = [127.0, -127.0]
    for k in range(0, 60):
        ties.append(f32(k + 0.5))
        ties.append(f32(-(k + 0.5)))
    while len(ties) < 32 * 8:
        ties.append(0.25)
    for b in range(8):
        vals.extend(ties[b * 32:(b + 1) * 32])
    # Ties with amax=254 (id=0.5): odd ints map to exact .5.
    block = [254.0, -254.0] + [f32(v) for v in (1, 3, 5, 7, -1, -3, -5, -7) * 4][:30]
    vals.extend(block)
    # Ties with amax=63.5 (id=2): quarter values map to exact .5.
    block = [63.5, -63.5] + [f32(v) for v in (0.25, 0.75, 1.25, 1.75, -0.25, -0.75, -1.25, -1.75) * 4][:30]
    vals.extend(block)
    # Near-tie neighbors around 0.5, 1.5, 2.5, -0.5.
    block = [127.0]
    for t in (0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, -3.5):
        block.extend([next_after(t, -1), next_after(t, 1)])
    while len(block) < 32:
        block.append(0.0)
    vals.extend(block[:32])
    # Zero blocks and small denormals.
    vals.extend([0.0] * 32)
    vals.extend([-0.0] * 32)
    vals.extend([1e-30] * 32)
    return vals


def make_q8k_vectors():
    rng = random.Random(67890)
    out = []
    # Random 256-blocks with random scales.
    for _ in range(20):
        scale = f32(10.0 ** rng.uniform(-4.0, 4.0))
        sign = -1.0 if rng.random() < 0.5 else 1.0
        block = [f32(sign * scale * rng.uniform(-1.0, 1.0)) for _ in range(256)]
        block[rng.randrange(256)] = f32(sign * scale)
        out.extend(block)
    # Ties: max = 127 => iscale = -1, x = +-(k+0.5) maps to exact half.
    for maxv, step in ((127.0, 1.0), (-127.0, 1.0), (254.0, 2.0), (-254.0, 2.0)):
        block = [f32(maxv)]
        k = 0
        while len(block) < 256:
            tonext = f32((k + 0.5) * step)
            block.append(tonext)
            if len(block) < 256:
                block.append(f32(-tonext))
            k += 1
        out.extend(block)
    # Near ties.
    block = [127.0]
    for k in range(1, 128):
        block.append(next_after(k + 0.5, -1))
        block.append(next_after(k + 0.5, 1))
    if len(block) < 256:
        block.extend([0.0] * (256 - len(block)))
    out.extend(block[:256])
    # Zero block.
    out.extend([0.0] * 256)
    return out


def run_blood(blood_bin, mode, data, td):
    inp = os.path.join(td, mode + "_in.bin")
    with open(inp, "wb") as f:
        f.write(pack_floats(data))
    p = subprocess.run([blood_bin, "q80" if mode.startswith("q80") else "q8k", inp],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError("blood failed: %s" % p.stderr.decode())
    nums = p.stdout.split()
    return bytes(int(v) for v in nums)


def run_ref(ref_bin, mode, data, td):
    inp = os.path.join(td, mode + "_in.bin")
    out = os.path.join(td, mode + "_out.bin")
    with open(inp, "wb") as f:
        f.write(pack_floats(data))
    p = subprocess.run([ref_bin, mode, inp, out], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError("ref failed: %s" % p.stderr.decode())
    with open(out, "rb") as f:
        return f.read()


def compare(name, a, b, block_size):
    if len(a) != len(b):
        print("%s: SIZE DIFF blood=%d ref=%d" % (name, len(a), len(b)))
        return False
    diffs = []
    for bi in range(len(a) // block_size):
        ba = a[bi * block_size:(bi + 1) * block_size]
        bb = b[bi * block_size:(bi + 1) * block_size]
        if ba != bb:
            n = sum(1 for x, y in zip(ba, bb) if x != y)
            first = next(i for i, (x, y) in enumerate(zip(ba, bb)) if x != y)
            diffs.append((bi, n, first, ba[first], bb[first]))
    print("%s: blocks=%d differing_blocks=%d differing_bytes=%d" % (
        name, len(a) // block_size, len(set(d[0] for d in diffs)),
        sum(d[1] for d in diffs)))
    for d in diffs[:8]:
        print("  block=%d bytes_diff=%d first_byte=%d blood=%d ref=%d" % d)
    return len(diffs) == 0


def main():
    if len(sys.argv) != 3:
        print("usage: qwen4_quant_harness.py BLOOD_BIN REF_BIN")
        return 2
    blood_bin, ref_bin = sys.argv[1], sys.argv[2]
    with tempfile.TemporaryDirectory(prefix="qwen4_quant_") as td:
        q80 = make_q80_vectors()
        q8k = make_q8k_vectors()
        blood80 = run_blood(blood_bin, "q80", q80, td)
        bloodk = run_blood(blood_bin, "q8k", q8k, td)
        print("inputs: q8_0 floats=%d blocks=%d; q8_K floats=%d blocks=%d" % (
            len(q80), len(q80) // 32, len(q8k), len(q8k) // 256))
        ok = True
        for mode in ("q80_ref", "q80_x86"):
            ref = run_ref(ref_bin, mode, q80, td)
            ok &= compare("blood vs " + mode, blood80, ref, 34)
        for mode in ("q8k_ref", "q8k_x86"):
            ref = run_ref(ref_bin, mode, q8k, td)
            ok &= compare("blood vs " + mode, bloodk, ref, 292)
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
