#!/usr/bin/env python3
"""Build a block-64 K-split W4 ONNX graph for one expert of one MoE block.

Same shapes as the W8 expert graph: x[B,2048] -> gate/up -> SwiGLU -> down ->
y[B,2048]. Weights are split into 64-wide K slices so QNN's per-row W4 scales
give one scale per 64 K values per output channel (block-64 layout).
"""
import json
import os
import sys
import numpy as np

WORK = "/home/yoav/npu-work/npu-expert"
sys.path.insert(0, WORK)
import make_one_real as M
import iq_dequant as Q

BLOCK = 64


def load_expert(b, e):
    inc = "/home/yoav/blood/proj/src/qwen4_grids.inc"
    g1 = M.load_iq1s_grid(inc)
    gxx, sxx = M.load_iq2_tables(inc)
    gxs, sxs = Q.load_iq2xs_tables(inc)
    T = Q.block_types()

    def find(part):
        for k, v in T.items():
            if k == part:
                return v
        raise KeyError(part)

    def get(part, rows, rb):
        (dims, typ, off), shard = find(part)
        with open(shard, "rb") as f:
            f.seek(off + e * rows * rb)
            return f.read(rows * rb), typ

    def dec(typ, raw, rows, cols):
        if typ == 19: return M.dequant_iq1s_rows(raw, rows, cols, g1)
        if typ == 16: return M.dequant_iq2xxs(raw, rows, cols, gxx, sxx)
        if typ == 29: return Q.dequant_iq1m(raw, rows, cols, g1)
        if typ == 17: return Q.dequant_iq2xs(raw, rows, cols, gxs, sxs)
        raise ValueError(typ)

    def grb(typ): return {19: 8 * 50, 29: 8 * 56, 16: 8 * 66}[typ]
    def drb(typ): return {16: 2 * 66, 17: 2 * 74}[typ]
    gtyp = find(f"blk.{b}.ffn_gate_exps.weight")[0][1]
    utyp = find(f"blk.{b}.ffn_up_exps.weight")[0][1]
    dtyp = find(f"blk.{b}.ffn_down_exps.weight")[0][1]
    rg, _ = get(f"blk.{b}.ffn_gate_exps.weight", 512, grb(gtyp))
    ru, _ = get(f"blk.{b}.ffn_up_exps.weight", 512, grb(utyp))
    rd, _ = get(f"blk.{b}.ffn_down_exps.weight", 2048, drb(dtyp))
    return (dec(gtyp, rg, 512, 2048), dec(utyp, ru, 512, 2048),
            dec(dtyp, rd, 2048, 512))


def main():
    if len(sys.argv) < 5:
        print("usage: make_block_b64_w4_expert.py <block> <expert> <workdir> <name>")
        return 2
    b, e = int(sys.argv[1]), int(sys.argv[2])
    workdir, name = sys.argv[3], sys.argv[4]
    os.makedirs(workdir, exist_ok=True)
    Wg, Wu, Wd = load_expert(b, e)
    Wgu = np.concatenate([Wg.T, Wu.T], axis=1).astype("<f4")  # [2048,1024]
    WdT = Wd.T.astype("<f4")                                  # [512,2048]

    from onnx import TensorProto, helper
    import onnx

    inits, nodes = [], []

    def const(nm, arr):
        a = np.ascontiguousarray(arr, dtype="<f4")
        inits.append(helper.make_tensor(nm, TensorProto.FLOAT, list(a.shape),
                                        a.tobytes(), raw=True))

    def slice_node(nm, inp, start, end, axis, out):
        for suf, val in (("s", start), ("e", end), ("a", axis)):
            inits.append(helper.make_tensor(f"{nm}_{suf}", TensorProto.INT64, [1], [val]))
        nodes.append(helper.make_node("Slice", [inp, f"{nm}_s", f"{nm}_e", f"{nm}_a"],
                                      [out], name=nm))

    ng = 2048 // BLOCK
    for k in range(ng):
        const(f"Wgu_{k}", Wgu[k * BLOCK:(k + 1) * BLOCK, :])
        slice_node(f"sl_x_{k}", "x", k * BLOCK, (k + 1) * BLOCK, 1, f"xs_{k}")
        out = "gu_acc_0" if k == 0 else f"gu_part_{k}"
        nodes.append(helper.make_node("MatMul", [f"xs_{k}", f"Wgu_{k}"], [out],
                                      name=f"mm_gu_{k}"))
    for k in range(1, ng):
        nodes.append(helper.make_node("Add", [f"gu_acc_{k - 1}", f"gu_part_{k}"],
                                      [f"gu_acc_{k}"], name=f"add_gu_{k}"))
    slice_node("sl_gate", f"gu_acc_{ng - 1}", 0, 512, 1, "gate")
    slice_node("sl_up", f"gu_acc_{ng - 1}", 512, 1024, 1, "up")
    nodes.append(helper.make_node("Sigmoid", ["gate"], ["sig"], name="sig"))
    nodes.append(helper.make_node("Mul", ["gate", "sig"], ["silu"], name="silu"))
    nodes.append(helper.make_node("Mul", ["silu", "up"], ["h"], name="swiglu"))

    nd = 512 // BLOCK
    for j in range(nd):
        const(f"Wd_{j}", WdT[j * BLOCK:(j + 1) * BLOCK, :])
        slice_node(f"sl_h_{j}", "h", j * BLOCK, (j + 1) * BLOCK, 1, f"hs_{j}")
        out = "d_acc_0" if j == 0 else f"d_part_{j}"
        nodes.append(helper.make_node("MatMul", [f"hs_{j}", f"Wd_{j}"], [out],
                                      name=f"mm_d_{j}"))
    for j in range(1, nd):
        nodes.append(helper.make_node("Add", [f"d_acc_{j - 1}", f"d_part_{j}"],
                                      [f"d_acc_{j}"], name=f"add_d_{j}"))
    nodes.append(helper.make_node("Identity", [f"d_acc_{nd - 1}"], ["y"], name="out_y"))

    inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [64, 2048])
    outp = helper.make_tensor_value_info("y", TensorProto.FLOAT, [64, 2048])
    graph = helper.make_graph(nodes, name, [inp], [outp], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)],
                              producer_name="blood-w4")
    onnx_path = os.path.join(workdir, f"{name}.onnx")
    onnx.save(model, onnx_path)

    # Per-expert activation ranges over the full B=1024 block input.
    x_all = np.fromfile(f"{WORK}/dump40/blk{b:02d}.x", dtype="<f4").reshape(1024, 2048)
    ov = {}

    def add_range(nm, arr):
        lo, hi = float(arr.min()), float(arr.max())
        if lo == hi:
            lo -= 1e-4
            hi += 1e-4
        ov[nm] = [{"bitwidth": 16, "min": lo, "max": hi}]

    add_range("x", x_all)
    for k in range(ng):
        xs = x_all[:, k * BLOCK:(k + 1) * BLOCK]
        add_range(f"xs_{k}", xs)
    acc = None
    for k in range(ng):
        part = x_all[:, k * BLOCK:(k + 1) * BLOCK] @ Wgu[k * BLOCK:(k + 1) * BLOCK, :]
        if k == 0:
            acc = part
            add_range("gu_acc_0", acc)
        else:
            add_range(f"gu_part_{k}", part)
            acc = acc + part
            add_range(f"gu_acc_{k}", acc)
    gate = acc[:, :512]
    up = acc[:, 512:]
    sig = 1.0 / (1.0 + np.exp(-gate))
    silu = gate * sig
    h = silu * up
    for nm, arr in (("gate", gate), ("up", up), ("sig", sig), ("silu", silu), ("h", h)):
        add_range(nm, arr)
    for j in range(nd):
        add_range(f"hs_{j}", h[:, j * BLOCK:(j + 1) * BLOCK])
    acc = None
    for j in range(nd):
        part = h[:, j * BLOCK:(j + 1) * BLOCK] @ WdT[j * BLOCK:(j + 1) * BLOCK, :]
        if j == 0:
            acc = part
            add_range("d_acc_0", acc)
        else:
            add_range(f"d_part_{j}", part)
            acc = acc + part
            add_range(f"d_acc_{j}", acc)
    add_range("y", acc)
    enc = os.path.join(workdir, f"{name}_enc.json")
    with open(enc, "w") as f:
        json.dump({"activation_encodings": ov, "param_encodings": {}}, f)
    print("wrote", onnx_path, enc, "x_rms", float(np.sqrt((x_all.astype(np.float64) ** 2).mean())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
