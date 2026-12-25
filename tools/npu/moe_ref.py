#!/usr/bin/env python3
"""CPU q8_K reference for the hot IQ1_S expert gate/up subset.

Uses the same q8_K quantization as tools/npu/head_ref.c and the IQ1_S block
dequantization, then evaluates x @ W for each hot expert. Output layout matches
the QNN graph: [B, K*1024], gate[512] then up[512] per expert.
"""
import argparse
import numpy as np

from make_moe_onnx import dequant_iq1s_rows, load_iq1s_grid, tensor_table


def quant_q8_k(x: np.ndarray) -> tuple:
    B, cols = x.shape
    blocks = cols // 256
    q8 = np.zeros((B, cols), dtype=np.int8)
    qd = np.zeros((B, blocks), dtype=np.float32)
    bs = np.zeros((B, blocks, 16), dtype=np.int16)
    for t in range(B):
        for bi in range(blocks):
            xb = x[t, bi * 256:(bi + 1) * 256].astype(np.float32)
            amax = 0.0
            maxv = 0.0
            for j in range(256):
                v = float(xb[j])
                av = abs(v)
                if av > amax:
                    amax = av
                    maxv = v
            if amax == 0.0:
                qd[t, bi] = 0.0
                continue
            iscale = -127.0 / maxv
            for g in range(16):
                s = 0
                for jj in range(16):
                    j = g * 16 + jj
                    fval = np.float32(iscale) * xb[j]
                    mv = np.float32(fval + np.float32(12582912.0))
                    bits = np.frombuffer(np.float32(mv).tobytes(), dtype=np.uint32)[0]
                    v = int(bits & 0x007FFFFF) - 0x00400000
                    if v > 127:
                        v = 127
                    q8[t, bi * 256 + j] = v
                    s += v
                bs[t, bi, g] = s
            qd[t, bi] = np.float32(1.0 / iscale)
    return q8, qd, bs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--experts", required=True)
    ap.add_argument("--grid-inc", required=True)
    ap.add_argument("--x", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    experts = [int(v) for v in args.experts.split(",") if v.strip()]
    grid = load_iq1s_grid(args.grid_inc)
    tabs = tensor_table(args.shard)
    gname = f"blk.{args.layer}.ffn_gate_exps.weight"
    uname = f"blk.{args.layer}.ffn_up_exps.weight"
    rows, cols = 512, 2048
    rb = (cols // 256) * 50
    esize = rows * rb
    x = np.fromfile(args.x, dtype=np.float32).reshape(-1, cols)
    B = x.shape[0]
    q8, qd, _ = quant_q8_k(x)
    out = np.empty((B, len(experts), 1024), dtype=np.float32)
    gate_off = tabs[gname][2]
    up_off = tabs[uname][2]
    with open(args.shard, "rb") as f:
        for j, e in enumerate(experts):
            f.seek(gate_off + e * esize)
            wg = dequant_iq1s_rows(f.read(esize), rows, cols, grid).astype(np.float32)
            f.seek(up_off + e * esize)
            wu = dequant_iq1s_rows(f.read(esize), rows, cols, grid).astype(np.float32)
            acc_g = np.zeros((rows, B), dtype=np.float64)
            acc_u = np.zeros((rows, B), dtype=np.float64)
            for bi in range(8):
                sl = slice(bi * 256, (bi + 1) * 256)
                q8b = q8[:, sl].astype(np.float64).T  # [256, B]
                qdb = qd[:, bi].astype(np.float64)[None, :]  # [1, B]
                acc_g += qdb * (wg[:, sl].astype(np.float64) @ q8b)
                acc_u += qdb * (wu[:, sl].astype(np.float64) @ q8b)
            out[:, j, 0:512] = acc_g.T
            out[:, j, 512:1024] = acc_u.T
    out.tofile(args.out)
    print(f"wrote {args.out} B={B} K={len(experts)} bytes={out.nbytes}")


if __name__ == "__main__":
    main()
