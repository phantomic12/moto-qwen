#!/usr/bin/env python3
"""Build a float32 ONNX graph for hot IQ1_S expert gate/up weights.

Input x is [B, 2048]. Output y is [B, K*1024]: for each hot expert j, columns
j*1024 .. j*1024+511 are gate and the next 512 are up. The GGUF expert tensor
is [512 rows, 2048 cols] of IQ1_S blocks (50 bytes per 256 values); the ONNX
B matrix is the transposed row-major weight.
"""
import argparse
import re
import struct
import numpy as np

GRID_RE = re.compile(r"Q4_IQ1S_GRID\[2048\]\s*=\s*\{(.*?)\};", re.S)


def load_iq1s_grid(path: str) -> np.ndarray:
    txt = open(path, "r", encoding="utf-8").read()
    m = GRID_RE.search(txt)
    if not m:
        raise SystemExit(f"IQ1_S grid not found in {path}")
    words = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m.group(1))]
    if len(words) != 2048:
        raise SystemExit(f"expected 2048 grid words, got {len(words)}")
    g = np.empty((2048, 8), dtype=np.int8)
    for i, w in enumerate(words):
        g[i] = np.frombuffer(struct.pack("<Q", w), dtype=np.int8)
    return g


def dequant_iq1s_rows(raw: bytes, rows: int, cols: int, grid: np.ndarray) -> np.ndarray:
    blocks = cols // 256
    nb = rows * blocks
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 50)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32)[:, 0]
    qs = b[:, 2:34]
    qh = b[:, 34:50].copy().view("<u2").astype(np.uint16)
    out = np.empty((nb, 8, 32), dtype=np.float32)
    for ib in range(8):
        h = qh[:, ib]
        dl = d * (2.0 * ((h >> 12) & 7) + 1.0)
        delta = np.where((h & 0x8000) != 0, -0.125, 0.125).astype(np.float32)
        for l in range(4):
            idx = (qs[:, 4 * ib + l].astype(np.uint16) | (((h >> (3 * l)) & 7) << 8)).astype(np.int32)
            vals = grid[idx].astype(np.float32) + delta[:, None]
            out[:, ib, l * 8:(l + 1) * 8] = dl[:, None] * vals
    return out.reshape(rows, cols)


def tensor_table(path: str):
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
        if f.read(4) != b"GGUF":
            raise SystemExit("not GGUF")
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--experts", required=True, help="comma-separated expert ids")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--grid-inc", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    experts = [int(x) for x in args.experts.split(",") if x.strip()]
    if not experts:
        raise SystemExit("no experts")
    grid = load_iq1s_grid(args.grid_inc)
    tabs = tensor_table(args.shard)
    gname = f"blk.{args.layer}.ffn_gate_exps.weight"
    uname = f"blk.{args.layer}.ffn_up_exps.weight"
    if gname not in tabs or uname not in tabs:
        raise SystemExit("expert tensor not in shard")
    gdims, gty, goff = tabs[gname]
    udims, uty, uoff = tabs[uname]
    if gty != 19 or uty != 19:
        raise SystemExit(f"expected IQ1_S (19), got gate={gty} up={uty}")
    rows, cols = 512, 2048
    rb = (cols // 256) * 50
    esize = rows * rb
    k = len(experts)
    w = np.empty((cols, k * 1024), dtype=np.float32)
    with open(args.shard, "rb") as f:
        for j, e in enumerate(experts):
            f.seek(goff + e * esize)
            graw = f.read(esize)
            f.seek(uoff + e * esize)
            uraw = f.read(esize)
            if len(graw) != esize or len(uraw) != esize:
                raise SystemExit("short read")
            wg = dequant_iq1s_rows(graw, rows, cols, grid).T
            wu = dequant_iq1s_rows(uraw, rows, cols, grid).T
            w[:, j * 1024:j * 1024 + 512] = wg
            w[:, j * 1024 + 512:(j + 1) * 1024] = wu

    import onnx
    from onnx import TensorProto, helper
    inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [args.batch, cols])
    outp = helper.make_tensor_value_info("y", TensorProto.FLOAT, [args.batch, k * 1024])
    wten = helper.make_tensor("W", TensorProto.FLOAT, [cols, k * 1024], w.tobytes(), raw=True)
    node = helper.make_node("MatMul", ["x", "W"], ["y"], name="matmul_moe_gateup")
    graph = helper.make_graph([node], "qnn_moe", [inp], [outp], [wten])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)],
                              producer_name="blood-npu")
    onnx.save(model, args.out)
    print(f"wrote {args.out} B={args.batch} layer={args.layer} experts={experts} "
          f"gate/up_off={goff}/{uoff} bytes={w.nbytes}")


if __name__ == "__main__":
    main()
