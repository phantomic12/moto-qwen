#!/usr/bin/env python3
"""Pack the ternary expert weights (float32 file) into per-row INT4 nibbles.

Each 512x2048 or 2048x512 row is scaled by max_abs/7 and quantized to
{-7,0,+7}; two signed 4-bit codes are packed per byte. Output size is
3,145,728 / 2 = 1,572,864 bytes (1.6 MB), the real raw weight size.
usage: pack_ternary_i4.py <weights.f32> <out_i4.bin>
"""
import sys
import numpy as np

D, H = 2048, 512


def main():
    w = np.fromfile(sys.argv[1], dtype="<f4")
    assert w.size == 3 * H * D, w.size
    out = bytearray()
    off = 0
    for rows, cols in ((H, D), (H, D), (D, H)):
        m = w[off:off + rows * cols].reshape(rows, cols)
        off += rows * cols
        mx = np.max(np.abs(m), axis=1, keepdims=True)
        q = np.rint(m / (mx / 7.0 + 1e-30)).astype(np.int8)
        q = np.clip(q, -7, 7).reshape(-1)
        nib = (q & 0x0F).astype(np.uint8)
        packed = nib[0::2] | (nib[1::2] << 4)
        out.extend(packed.tobytes())
    with open(sys.argv[2], "wb") as f:
        f.write(out)
    print(f"wrote {sys.argv[2]} bytes={len(out)} (expected {3*H*D//2})")


if __name__ == "__main__":
    main()
