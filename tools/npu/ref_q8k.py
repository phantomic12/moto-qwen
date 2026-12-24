#!/usr/bin/env python3
"""CPU q8_K x Q4_K matvec reference for QNN numeric-error checks.

Mirrors the Blood/llama.cpp q8_K quantizer and Q4_K block dot. Reads the raw
Q4_K rows from a GGUF shard and writes float32 logits.
"""
import argparse
import numpy as np


def quant_q8_k(x: np.ndarray):
    assert x.shape == (2048,)
    q = np.zeros(2048, dtype=np.int8)
    qd = np.zeros(8, dtype=np.float32)
    bsum = np.zeros((8, 16), dtype=np.int32)
    for bi in range(8):
        b = x[bi * 256:(bi + 1) * 256]
        idx = int(np.argmax(np.abs(b)))
        amax = abs(float(b[idx]))
        maxv = float(b[idx])
        if amax == 0.0:
            continue
        iscale = -127.0 / maxv
        v = np.rint(iscale * b).astype(np.int32)
        v = np.minimum(v, 127)
        q[bi * 256:(bi + 1) * 256] = v.astype(np.int8)
        qd[bi] = 1.0 / iscale
        bsum[bi] = q[bi * 256:(bi + 1) * 256].astype(np.int32).reshape(16, 16).sum(axis=1)
    return q, qd, bsum


def ref_matvec(raw: bytes, rows: int, cols: int, x: np.ndarray):
    nb = cols // 256
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(rows * nb, 144)
    d = blocks[:, 0:2].copy().view('<f2').astype(np.float32)[:, 0]
    dmin = blocks[:, 2:4].copy().view('<f2').astype(np.float32)[:, 0]
    scb = blocks[:, 4:16].astype(np.int32)
    qs = blocks[:, 16:144]
    scales = np.empty((rows * nb, 8), dtype=np.int32)
    mins = np.empty((rows * nb, 8), dtype=np.int32)
    for j in range(4):
        s0, s4, s8 = scb[:, j], scb[:, j + 4], scb[:, j + 8]
        scales[:, j] = s0 & 63
        mins[:, j] = s4 & 63
        scales[:, j + 4] = (s8 & 15) | ((s0 >> 6) << 4)
        mins[:, j + 4] = (s8 >> 4) | ((s4 >> 6) << 4)
    q, qd, bsum = quant_q8_k(x)
    q8 = q.astype(np.int32)
    # For each block: 8 sub-blocks of 32 weights: qs[32*(j//2)] low/high nibble.
    vals = np.empty((rows * nb, 8, 32), dtype=np.int32)
    for j in range(8):
        qb = qs[:, 32 * (j // 2): 32 * (j // 2) + 32].astype(np.int32)
        vals[:, j, :] = (qb & 15) if j % 2 == 0 else (qb >> 4)
    # dot for each subblock with corresponding q8 block (bi = block % 8) and 32 slice.
    out = np.zeros((rows,), dtype=np.float64)
    for bi in range(nb):
        idx = np.arange(bi, rows * nb, nb)
        v = vals[idx]  # (rows, 8, 32)
        qb = q8[bi * 256:(bi + 1) * 256].reshape(8, 32)
        dot = (v * qb[None, :, :]).sum(axis=2).astype(np.int64)  # (rows, 8)
        b = bsum[bi].reshape(8, 2).sum(axis=1)  # (8,) per 32-value sub-block
        sumi = (scales[idx].astype(np.int64) * dot).sum(axis=1)
        sumi_m = (mins[idx].astype(np.int64) * b[None, :]).sum(axis=1)
        out += qd[bi] * (d[idx].astype(np.float64) * sumi - dmin[idx].astype(np.float64) * sumi_m)
    return out.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--abs-offset", type=int, required=True)
    ap.add_argument("--row-start", type=int, default=0)
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--cols", type=int, default=2048)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rb = (args.cols // 256) * 144
    off = args.abs_offset + args.row_start * rb
    with open(args.shard, "rb") as f:
        f.seek(off)
        raw = f.read(args.rows * rb)
    if len(raw) != args.rows * rb:
        raise SystemExit("short read")
    x = np.fromfile(args.input, dtype=np.float32).reshape(-1)
    if x.size != args.cols:
        raise SystemExit(f"input has {x.size} floats, expected {args.cols}")
    y = ref_matvec(raw, args.rows, args.cols, x)
    y.tofile(args.out)
    print(f"wrote {args.out} rows={args.rows} first4={y[:4]}")


if __name__ == "__main__":
    main()
