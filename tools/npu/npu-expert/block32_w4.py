#!/usr/bin/env python3
"""Block-32 affine W4 quantizer and dense payload for one layer-11 expert.

Format (exact, no header), per tensor in order gate, up, down:
  - packed 4-bit unsigned q, row-major along K: byte = q[2i] | (q[2i+1] << 4)
  - fp16 little-endian scale, shape [rows, K/32]
  - fp16 little-endian offset (quantization zero-point), shape [rows, K/32]

Dequant: w = (q + offset) * scale, q in 0..15.
One affine scale + offset per 32 consecutive K weights.

Sizes:
  gate 512x2048, up 512x2048, down 2048x512 -> 3,145,728 weights, 98,304 blocks
  weights 1,572,864 B + scales 196,608 B + offsets 196,608 B = 1,966,080 B.
"""
import os
import sys
import numpy as np

WORK = "/home/yoav/npu-work/npu-expert"
INC = "/home/yoav/blood/proj/src/qwen4_grids.inc"
BLOCK = 32
TENSORS = [
    ("gate", 512, 2048),
    ("up", 512, 2048),
    ("down", 2048, 512),
]
PAYLOAD_SIZE = 1966080
SCALE_BYTES = 512 * 2048 // BLOCK * 2 + 512 * 2048 // BLOCK * 2 + 2048 * 512 // BLOCK * 2
OFFSET_BYTES = SCALE_BYTES
WEIGHT_BYTES = (3 * 512 * 2048) // 2


def quantize_affine(W, block=BLOCK):
    """Affine W4 block quantizer. W is [rows, K] float32.
    Returns q uint8 [rows,K] (0..15), scale fp16 [rows,K/block],
    offset fp16 [rows,K/block], with dequant = (q + offset) * scale.
    """
    W = np.ascontiguousarray(W, dtype=np.float32)
    rows, K = W.shape
    assert K % block == 0, (W.shape, block)
    nb = K // block
    blk = W.reshape(rows, nb, block)
    lo = blk.min(axis=2)
    hi = blk.max(axis=2)
    s = (hi - lo) / 15.0
    degenerate = s <= 0
    s_safe = np.where(degenerate, 1.0, s)
    off = np.where(degenerate, lo, lo / s_safe)
    # Round metadata to the stored fp16 values, then quantize against them.
    s16 = s_safe.astype(np.float16)
    off16 = off.astype(np.float16)
    s32 = s16.astype(np.float32)
    off32 = off16.astype(np.float32)
    q = np.rint(blk / s32[:, :, None] - off32[:, :, None])
    q = np.clip(q, 0, 15).astype(np.uint8).reshape(rows, K)
    return q, s16, off16


def dequant(q, scale, offset, block=BLOCK):
    rows, K = q.shape
    nb = K // block
    s32 = scale.astype(np.float32)
    off32 = offset.astype(np.float32)
    out = (q.astype(np.float32).reshape(rows, nb, block) + off32[:, :, None]) * s32[:, :, None]
    return out.reshape(rows, K).astype(np.float32)


def quantize_sym(W, block=BLOCK):
    """Symmetric W4 block-32 (what the A16 K-split fallback uses in QNN).
    Returns signed int4 values in -8..7 (int8 array), scale fp16 [rows,K/block].
    """
    W = np.ascontiguousarray(W, dtype=np.float32)
    rows, K = W.shape
    nb = K // block
    blk = W.reshape(rows, nb, block)
    amax = np.abs(blk).max(axis=2)
    s = amax / 7.0
    s = np.where(s > 0, s, 1.0)
    s16 = s.astype(np.float16)
    s32 = s16.astype(np.float32)
    q = np.clip(np.rint(blk / s32[:, :, None]), -8, 7).astype(np.int8).reshape(rows, K)
    return q, s16


def dequant_sym(q, scale, block=BLOCK):
    rows, K = q.shape
    nb = K // block
    return (q.astype(np.float32).reshape(rows, nb, block) * scale.astype(np.float32)[:, :, None]).reshape(rows, K)


def pack_tensor(W):
    q, s16, off16 = quantize_affine(W)
    flat = q.reshape(-1)
    assert flat.size % 2 == 0
    packed = (flat[0::2] | (flat[1::2] << 4)).astype(np.uint8)
    return packed.tobytes() + s16.astype("<f2").tobytes() + off16.astype("<f2").tobytes(), q, s16, off16


def write_payload(Wg, Wu, Wd, path):
    parts = []
    stats = {}
    total = 0
    for (name, rows, K), W in zip(TENSORS, (Wg, Wu, Wd)):
        assert W.shape == (rows, K), (name, W.shape)
        raw, q, s16, off16 = pack_tensor(W)
        parts.append(raw)
        total += len(raw)
        dq = dequant(q, s16, off16)
        rel = float(np.sqrt(((dq.astype(np.float64) - W.astype(np.float64)) ** 2).sum()) /
                    np.sqrt((W.astype(np.float64) ** 2).sum()))
        stats[name] = {
            "bytes": len(raw), "blocks": rows * (K // BLOCK),
            "weights_rel_L2": rel,
        }
    assert total == PAYLOAD_SIZE, (total, PAYLOAD_SIZE)
    with open(path, "wb") as f:
        for raw in parts:
            f.write(raw)
    assert os.path.getsize(path) == PAYLOAD_SIZE
    return stats


def read_payload(path):
    size = os.path.getsize(path)
    assert size == PAYLOAD_SIZE, (size, PAYLOAD_SIZE)
    data = open(path, "rb").read()
    out = {}
    pos = 0
    for name, rows, K in TENSORS:
        nb = K // BLOCK
        wb = rows * K // 2
        sb = rows * nb * 2
        ob = rows * nb * 2
        pb = data[pos:pos + wb]; pos += wb
        pscale = np.frombuffer(data[pos:pos + sb], dtype="<f2").reshape(rows, nb); pos += sb
        poff = np.frombuffer(data[pos:pos + ob], dtype="<f2").reshape(rows, nb); pos += ob
        b = np.frombuffer(pb, dtype=np.uint8)
        q = np.empty((rows * K,), dtype=np.uint8)
        q[0::2] = b & 0x0F
        q[1::2] = (b >> 4) & 0x0F
        out[name] = {
            "q": q.reshape(rows, K),
            "scale": pscale,
            "offset": poff,
            "W": dequant(q.reshape(rows, K), pscale, poff),
        }
    assert pos == size, (pos, size)
    return out


def load_expert_weights(e):
    sys.path.insert(0, WORK)
    import make_one_real as M
    g1 = M.load_iq1s_grid(INC)
    g2, s2 = M.load_iq2_tables(INC)
    for s in ("00001-of-00002", "00002-of-00002"):
        tabs = M.tensor_table(M.SH % s)
        if "blk.11.ffn_gate_exps.weight" in tabs:
            shard = M.SH % s
            break
    gd, gt, goff = tabs["blk.11.ffn_gate_exps.weight"]
    ud, ut, uoff = tabs["blk.11.ffn_up_exps.weight"]
    dd, dt, doff = tabs["blk.11.ffn_down_exps.weight"]
    gsz = 512 * 8 * 50
    dsz = 2048 * 2 * 66
    with open(shard, "rb") as f:
        f.seek(goff + e * gsz); Wg = M.dequant_iq1s_rows(f.read(gsz), 512, 2048, g1)
        f.seek(uoff + e * gsz); Wu = M.dequant_iq1s_rows(f.read(gsz), 512, 2048, g1)
        f.seek(doff + e * dsz); Wd = M.dequant_iq2xxs(f.read(dsz), 2048, 512, g2, s2)
    return Wg, Wu, Wd


def main():
    if len(sys.argv) < 4 or sys.argv[1] != "encode":
        print("usage: block32_w4.py encode <expert> <out_payload>")
        return 2
    e = int(sys.argv[2])
    out = sys.argv[3]
    Wg, Wu, Wd = load_expert_weights(e)
    stats = write_payload(Wg, Wu, Wd, out)
    print("payload", out, "bytes", os.path.getsize(out),
          "weights", WEIGHT_BYTES, "scale_bytes", SCALE_BYTES,
          "offset_bytes", OFFSET_BYTES)
    for k, v in stats.items():
        print(k, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
