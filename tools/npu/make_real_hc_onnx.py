#!/usr/bin/env python3
"""Build a block-64 W8 ONNX graph for one HC low-rank projection.

--part down: x[B,8192] @ W[8192,260] -> y[B,260]   (Q8_0 down_inject)
--part up:   x[B,256]  @ W[256,8192] -> y[B,8192]  (Q4_K up gate)

Weights come from the IQ1_S GGUF shards. Calibration is a real layer input
dump (1024 rows) with --calib. Output K-split MatMuls use a serial Add chain
like the QKV graph, to keep partial memory low.
"""
import argparse
import os
import struct
import numpy as np

BLOCK = 64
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


def dequant_q8_0(raw, rows, cols):
    nb = rows * (cols // 32)
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 34)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32)[:, 0]
    q = b[:, 2:34].copy().view(np.int8).astype(np.float32)
    return (d[:, None] * q).reshape(rows, cols)


def dequant_q4k(raw, rows, cols):
    nb = rows * (cols // 256)
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 144)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32)[:, 0]
    dmin = b[:, 2:4].copy().view("<f2").astype(np.float32)[:, 0]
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
    qs = b[:, 16:144]
    out = np.empty((nb, 8, 32), dtype=np.float32)
    for j in range(4):
        q = qs[:, 32 * j:32 * j + 32]
        out[:, 2 * j, :] = (d[:, None] * sc[:, 2 * j, None]) * (q & 15).astype(np.float32) \
            - dmin[:, None] * mn[:, 2 * j, None]
        out[:, 2 * j + 1, :] = (d[:, None] * sc[:, 2 * j + 1, None]) * (q >> 4).astype(np.float32) \
            - dmin[:, None] * mn[:, 2 * j + 1, None]
    return out.reshape(rows, cols)


def load_w(name, rows, cols, ty):
    for sh in SHARDS:
        tab = tensor_table(sh)
        if name not in tab:
            continue
        dims, et, off = tab[name]
        assert et == ty, (name, et, ty)
        assert (int(dims[0]), int(dims[1])) == (cols, rows), (name, dims, rows, cols)
        if ty == 8:  # Q8_0
            row_bytes = (cols // 32) * 34
        elif ty == 12:  # Q4_K
            row_bytes = (cols // 256) * 144
        else:
            raise ValueError(ty)
        with open(sh, "rb") as f:
            f.seek(off)
            raw = f.read(rows * row_bytes)
        assert len(raw) == rows * row_bytes, (name, len(raw), rows * row_bytes)
        W = dequant_q8_0(raw, rows, cols) if ty == 8 else dequant_q4k(raw, rows, cols)
        print("W", name, W.shape, "type", ty, "rms",
              float(np.sqrt((W.astype(np.float64) ** 2).mean())),
              "maxabs", float(np.abs(W).max()), flush=True)
        return W.astype(np.float32)
    raise KeyError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--branch", choices=["attn", "ffn"], default="attn")
    ap.add_argument("--part", choices=["down", "up"], required=True)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--block", type=int, default=BLOCK)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import onnx  # noqa: F401
    from onnx import TensorProto, helper

    stage = "attn" if args.branch == "attn" else "ffn"
    if args.part == "down":
        name = f"blk.{args.layer}.hc_{stage}_down_inject.weight"
        W = load_w(name, 260, 8192, 8)
        in_dim, out_dim = 8192, 260
    else:
        name = f"blk.{args.layer}.hc_{stage}_up.weight"
        W = load_w(name, 8192, 256, 12)
        in_dim, out_dim = 256, 8192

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

    blocks = in_dim // args.block
    acc = None
    for k in range(blocks):
        wk = W[:, k * args.block:(k + 1) * args.block].T
        const(f"W_{k}", wk)
        slice_node(f"slx_{k}", "x", k * args.block, (k + 1) * args.block, 1, f"xs_{k}")
        o = f"part_{k}"
        nodes.append(helper.make_node("MatMul", [f"xs_{k}", f"W_{k}"], [o], name=f"mm_{k}"))
        if acc is None:
            acc = o
        else:
            na = f"add_{k}"
            nodes.append(helper.make_node("Add", [acc, o], [na], name=na))
            acc = na
    nodes.append(helper.make_node("Identity", [acc], ["y"], name="out_y"))
    inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [args.batch, in_dim])
    outp = helper.make_tensor_value_info("y", TensorProto.FLOAT, [args.batch, out_dim])
    g = helper.make_graph(nodes, f"hc_{stage}_{args.part}", [inp], [outp], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)],
                          producer_name=f"blood-npu-hc-{stage}-{args.part}")
    onnx.save(m, args.out + ".onnx")

    x = np.fromfile(args.calib, dtype="<f4")
    assert x.size == args.batch * in_dim, (x.size, args.batch * in_dim)
    x.tofile(args.out + "_calib.raw")
    with open(args.out + "_calib.txt", "w") as f:
        f.write(os.path.abspath(args.out + "_calib.raw") + "\n")
    print("wrote", args.out + ".onnx", flush=True)


if __name__ == "__main__":
    main()
