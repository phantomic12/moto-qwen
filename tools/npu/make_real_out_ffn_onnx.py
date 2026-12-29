#!/usr/bin/env python3
"""Build real-weight block-32 W8 ONNX graphs for layer-0 attention output and shared FFN.

Usage:
  make_real_out_ffn_onnx.py --shape attn --batch 1024 --calib final_all.f32 --out build/attn_out_l0_b1024_a16
  make_real_out_ffn_onnx.py --shape ffn  --batch 1024 --calib mixed.f32    --out build/ffn_shx_l0_b1024_a16

attn: x[B,4096] @ blk.0.ssm_out.weight[4096,2048] (Q4_K) -> y[B,2048]
ffn : gate/up blk.0.ffn_{gate,up}_shexp.weight (Q5_K) -> SwiGLU -> down (Q5_K) -> y[B,2048]
"""
import argparse
import os
import struct
import numpy as np

HID = 2048
ATTN_K = 4096
SHARED_H = 512
BLOCK = 32
SHARDS = [
    "/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
    "/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf",
]


def tensor_table(path):
    def rd(f, fmt):
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))

    def rstr(f):
        (n,) = rd(f, "<Q")
        return f.read(n).decode("utf-8", "replace")

    def skip(f, ty):
        if ty == 8:
            rstr(f)
        elif ty == 9:
            (ety,) = rd(f, "<I")
            (n,) = rd(f, "<Q")
            for _ in range(n):
                skip(f, ety)
        elif ty in (0, 1, 7):
            f.read(1)
        elif ty in (2, 3):
            f.read(2)
        elif ty in (4, 5, 6):
            f.read(4)
        elif ty in (10, 11, 12):
            f.read(8)
        else:
            raise ValueError(f"bad gguf type {ty}")

    alignment = 32
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver, nt, nk = rd(f, "<IQQ")
        for _ in range(nk):
            k = rstr(f)
            (ty,) = rd(f, "<I")
            if ty == 8:
                v = rstr(f)
                if k == "general.alignment":
                    alignment = int(v)
            elif ty == 4:
                v = rd(f, "<I")[0]
                if k == "general.alignment":
                    alignment = v
            else:
                skip(f, ty)
        out = {}
        for _ in range(nt):
            name = rstr(f)
            (nd,) = rd(f, "<I")
            dims = rd(f, "<" + "Q" * nd)
            (et,) = rd(f, "<I")
            (off,) = rd(f, "<Q")
            out[name] = (dims, et, off)
        pos = f.tell()
        data_start = (pos + alignment - 1) // alignment * alignment
    for name, (dims, et, off) in list(out.items()):
        out[name] = (dims, et, off + data_start)
    return out


def read_tensor(name, rows, cols, ty):
    for sh in SHARDS:
        tabs = tensor_table(sh)
        if name not in tabs:
            continue
        dims, et, off = tabs[name]
        assert et == ty, (name, et, ty)
        assert (int(dims[0]), int(dims[1])) == (cols, rows), (name, dims, rows, cols)
        blk = 144 if ty == 12 else 176
        row_bytes = (cols // 256) * blk
        with open(sh, "rb") as f:
            f.seek(off)
            raw = f.read(rows * row_bytes)
        assert len(raw) == rows * row_bytes, (name, len(raw), rows * row_bytes)
        return raw
    raise KeyError(name)


def scales_min(b):
    nb = b.shape[0]
    sc = np.empty((nb, 8), dtype=np.int32)
    mn = np.empty((nb, 8), dtype=np.int32)
    for j in range(4):
        sc[:, j] = b[:, 4 + j] & 63
        mn[:, j] = b[:, 8 + j] & 63
    for j in range(4, 8):
        s8 = b[:, 4 + j + 4].astype(np.int32)
        s4 = b[:, 4 + j - 4].astype(np.int32)
        sj = b[:, 4 + j].astype(np.int32)
        sc[:, j] = (s8 & 15) | ((s4 >> 6) << 4)
        mn[:, j] = (s8 >> 4) | ((sj >> 6) << 4)
    return sc, mn


def dequant_q4k(raw, rows, cols):
    nb = rows * (cols // 256)
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 144)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32)[:, 0]
    dmin = b[:, 2:4].copy().view("<f2").astype(np.float32)[:, 0]
    sc, mn = scales_min(b)
    qs = b[:, 16:144]
    out = np.empty((nb, 8, 32), dtype=np.float32)
    for j in range(4):
        q = qs[:, 32 * j:32 * j + 32]
        out[:, 2 * j, :] = (d[:, None] * sc[:, 2 * j, None]) * (q & 15).astype(np.float32) \
            - dmin[:, None] * mn[:, 2 * j, None]
        out[:, 2 * j + 1, :] = (d[:, None] * sc[:, 2 * j + 1, None]) * (q >> 4).astype(np.float32) \
            - dmin[:, None] * mn[:, 2 * j + 1, None]
    return out.reshape(rows, cols)


def dequant_q5k(raw, rows, cols):
    nb = rows * (cols // 256)
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 176)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32)[:, 0]
    dmin = b[:, 2:4].copy().view("<f2").astype(np.float32)[:, 0]
    sc, mn = scales_min(b)
    qh = b[:, 16:48]
    qs = b[:, 48:176]
    out = np.empty((nb, 8, 32), dtype=np.float32)
    for g in range(4):
        ql = qs[:, 32 * g:32 * g + 32].astype(np.int32)
        h0 = ((qh & (1 << (2 * g))) != 0).astype(np.int32)
        h1 = ((qh & (1 << (2 * g + 1))) != 0).astype(np.int32)
        j0, j1 = 2 * g, 2 * g + 1
        out[:, j0, :] = (d[:, None] * sc[:, j0, None]) * ((ql & 15) + 16 * h0) \
            - dmin[:, None] * mn[:, j0, None]
        out[:, j1, :] = (d[:, None] * sc[:, j1, None]) * ((ql >> 4) + 16 * h1) \
            - dmin[:, None] * mn[:, j1, None]
    return out.reshape(rows, cols)


def load_w(name, rows, cols, ty):
    raw = read_tensor(name, rows, cols, ty)
    W = dequant_q4k(raw, rows, cols) if ty == 12 else dequant_q5k(raw, rows, cols)
    print("W", name, W.shape, "type", ty, "rms", float(np.sqrt((W.astype(np.float64) ** 2).mean())),
          "maxabs", float(np.abs(W).max()), flush=True)
    return W.astype(np.float32)


def make_graph(xn, yn, inits, nodes, B, out, name):
    import onnx
    from onnx import TensorProto, helper

    inp = helper.make_tensor_value_info(xn, TensorProto.FLOAT, [B, inits["in_dim"]])
    outp = helper.make_tensor_value_info(yn, TensorProto.FLOAT, [B, inits["out_dim"]])
    g = helper.make_graph(nodes, name, [inp], [outp], inits["list"])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], producer_name="blood-npu-real-" + name)
    onnx.save(m, out + ".onnx")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", choices=["attn", "ffn"], required=True)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import onnx  # noqa: F401
    from onnx import TensorProto, helper

    inits = []
    nodes = []

    def const(nm, arr):
        a = np.ascontiguousarray(arr, dtype="<f4")
        inits.append(helper.make_tensor(nm, TensorProto.FLOAT, list(a.shape), a.tobytes(), raw=True))

    def slice_node(nm, inp, start, end, axis, o):
        inits.append(helper.make_tensor(nm + "_s", TensorProto.INT64, [1], [start]))
        inits.append(helper.make_tensor(nm + "_e", TensorProto.INT64, [1], [end]))
        inits.append(helper.make_tensor(nm + "_a", TensorProto.INT64, [1], [axis]))
        nodes.append(helper.make_node("Slice", [inp, nm + "_s", nm + "_e", nm + "_a"], [o], name=nm))

    def dense(x, W, prefix, blocks):
        # W is [N, K] in GGUF layout (rows, cols); x is [B,K] -> y [B,N].
        # Balanced Add tree avoids a 128-deep serial dependency chain.
        N, K = W.shape
        parts = []
        for k in range(blocks):
            wk = W[:, k * BLOCK:(k + 1) * BLOCK].T
            const(f"W_{prefix}_{k}", wk)
            slice_node(f"slx_{prefix}_{k}", x, k * BLOCK, (k + 1) * BLOCK, 1, f"xs_{prefix}_{k}")
            o = f"part_{prefix}_{k}"
            nodes.append(helper.make_node("MatMul", [f"xs_{prefix}_{k}", f"W_{prefix}_{k}"], [o], name=f"mm_{prefix}_{k}"))
            parts.append(o)
        lvl = 0
        while len(parts) > 1:
            nxt = []
            for i in range(0, len(parts), 2):
                if i + 1 < len(parts):
                    o = f"tree_{prefix}_{lvl}_{i // 2}"
                    nodes.append(helper.make_node("Add", [parts[i], parts[i + 1]], [o], name=o))
                    nxt.append(o)
                else:
                    nxt.append(parts[i])
            parts = nxt
            lvl += 1
        return parts[0]

    if args.shape == "attn":
        W = load_w(f"blk.{args.layer}.ssm_out.weight", HID, ATTN_K, 12)
        y = dense("x", W, "o", ATTN_K // BLOCK)
        nodes.append(helper.make_node("Identity", [y], ["y"], name="out_y"))
        meta = {"list": inits, "in_dim": ATTN_K, "out_dim": HID}
        make_graph("x", "y", meta, nodes, args.batch, args.out, "attn_out_block32")
        expect = args.batch * ATTN_K
    else:
        wg = load_w(f"blk.{args.layer}.ffn_gate_shexp.weight", SHARED_H, HID, 13)
        wu = load_w(f"blk.{args.layer}.ffn_up_shexp.weight", SHARED_H, HID, 13)
        wd = load_w(f"blk.{args.layer}.ffn_down_shexp.weight", HID, SHARED_H, 13)
        wgu = np.concatenate([wg, wu], axis=0)  # [1024, 2048]
        gu = dense("x", wgu, "gu", HID // BLOCK)
        slice_node("sl_gate", gu, 0, SHARED_H, 1, "gate")
        slice_node("sl_up", gu, SHARED_H, 2 * SHARED_H, 1, "up")
        nodes.append(helper.make_node("Sigmoid", ["gate"], ["sig"], name="sig"))
        nodes.append(helper.make_node("Mul", ["gate", "sig"], ["silu"], name="silu"))
        nodes.append(helper.make_node("Mul", ["silu", "up"], ["h"], name="swiglu"))
        y = dense("h", wd, "d", SHARED_H // BLOCK)
        nodes.append(helper.make_node("Identity", [y], ["y"], name="out_y"))
        meta = {"list": inits, "in_dim": HID, "out_dim": HID}
        make_graph("x", "y", meta, nodes, args.batch, args.out, "ffn_shx_block32")
        expect = args.batch * HID
    x = np.fromfile(args.calib, dtype="<f4")
    assert x.size == expect, (x.size, expect)
    x.tofile(args.out + "_calib.raw")
    with open(args.out + "_calib.txt", "w") as f:
        f.write(os.path.abspath(args.out + "_calib.raw") + "\n")
    print("wrote", args.out + ".onnx", flush=True)


if __name__ == "__main__":
    main()
