#!/usr/bin/env python3
"""Build the block-32 W4 K-split ONNX graph and activation overrides for one
layer-11 expert at B=64.

The A16 QNN MatMul/FullyConnected path only accepts symmetric per-row scales,
so block-32 scales are emulated with one MatMul per 32-wide K slice:
  64 MatMuls for gate+up (K=2048, N=1024, output gate then up)
  16 MatMuls for down    (K=512,  N=2048)
Each slice weight [32, N] is per-row quantized (N row scales = one scale per
K block per output channel). Add chains sum the partial products.
"""
import json
import os
import sys
import numpy as np

import block32_w4 as B
from block32_w4 import WORK

INC = "/home/yoav/blood/proj/src/qwen4_grids.inc"
SHARED_ENC = os.path.join(WORK, "enc_l11_b64_fix.json")


def make_onnx(Wg, Wu, Wd, Bsz, path):
    from onnx import TensorProto, helper
    import onnx

    Wgu = np.concatenate([Wg.T, Wu.T], axis=1).astype("<f4")  # [2048, 1024]
    WdT = Wd.T.astype("<f4")                                  # [512, 2048]
    inits = []
    nodes = []

    def init(name, arr):
        inits.append(helper.make_tensor(name, TensorProto.FLOAT, list(arr.shape),
                                       np.ascontiguousarray(arr).astype("<f4").tobytes(), raw=True))

    def slice_node(name, inp, start, end, axis, out):
        s = helper.make_tensor(name + "_s", TensorProto.INT64, [1], [start])
        e = helper.make_tensor(name + "_e", TensorProto.INT64, [1], [end])
        a = helper.make_tensor(name + "_a", TensorProto.INT64, [1], [axis])
        inits.extend([s, e, a])
        nodes.append(helper.make_node("Slice", [inp, name + "_s", name + "_e", name + "_a"],
                                      [out], name=name))

    def add_tree(parts, prefix):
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

    # gate+up: 64 K slices of 32 -> [B, 1024]
    parts = []
    for k in range(64):
        init(f"Wgu_{k}", Wgu[k * 32:(k + 1) * 32, :])
        slice_node(f"sl_x_{k}", "x", k * 32, (k + 1) * 32, 1, f"xs_{k}")
        out = f"gu_part_{k}"
        nodes.append(helper.make_node("MatMul", [f"xs_{k}", f"Wgu_{k}"], [out],
                                      name=f"mm_gu_{k}"))
        parts.append(out)
    gu = add_tree(parts, "gu")
    slice_node("sl_gate", gu, 0, 512, 1, "gate")
    slice_node("sl_up", gu, 512, 1024, 1, "up")
    nodes.append(helper.make_node("Sigmoid", ["gate"], ["sig"], name="sig"))
    nodes.append(helper.make_node("Mul", ["gate", "sig"], ["silu"], name="silu"))
    nodes.append(helper.make_node("Mul", ["silu", "up"], ["h"], name="swiglu"))

    # down: 16 K slices of 32 -> [B, 2048]
    parts = []
    for j in range(16):
        init(f"Wd_{j}", WdT[j * 32:(j + 1) * 32, :])
        slice_node(f"sl_h_{j}", "h", j * 32, (j + 1) * 32, 1, f"hs_{j}")
        out = f"d_part_{j}"
        nodes.append(helper.make_node("MatMul", [f"hs_{j}", f"Wd_{j}"], [out],
                                      name=f"mm_d_{j}"))
        parts.append(out)
    y = add_tree(parts, "d")
    nodes.append(helper.make_node("Identity", [y], ["y"], name="out_y"))

    inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [Bsz, 2048])
    outp = helper.make_tensor_value_info("y", TensorProto.FLOAT, [Bsz, 2048])
    graph = helper.make_graph(nodes, "expert_mlp_ksplit32", [inp], [outp], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)],
                              producer_name="blood")
    onnx.save(model, path)
    return Wgu, WdT


def main():
    if len(sys.argv) < 3:
        print("usage: make_ksplit_expert.py <expert> <B> [workdir]")
        return 2
    e = int(sys.argv[1])
    Bsz = int(sys.argv[2])
    workdir = sys.argv[3] if len(sys.argv) > 3 else os.path.join(WORK, "b32_work")
    os.makedirs(workdir, exist_ok=True)

    Wg, Wu, Wd = B.load_expert_weights(e)
    onnx_path = os.path.join(workdir, f"ksplit_e{e}_b{Bsz}.onnx")
    Wgu, WdT = make_onnx(Wg, Wu, Wd, Bsz, onnx_path)

    x_all = np.fromfile(f"{WORK}/moe_l11_1024.x", dtype="<f4").reshape(1024, 2048).astype(np.float32)
    shared = json.load(open(SHARED_ENC))["activation_encodings"]
    ov = {k: v for k, v in shared.items()}
    ranges = {}

    def add_range(name, arr):
        lo = float(arr.min()); hi = float(arr.max())
        if lo == hi:
            lo -= 1e-4; hi += 1e-4
        ranges[name] = (lo, hi)
        ov[name] = [{"bitwidth": 16, "min": lo, "max": hi}]

    # x slice outputs use the shared x envelope
    xr = shared["x"][0]
    for k in range(64):
        ov[f"xs_{k}"] = [{"bitwidth": 16, "min": xr["min"], "max": xr["max"]}]

    # gate+up partials accumulated in the same order as the graph
    acc = None
    for k in range(64):
        part = x_all[:, k * 32:(k + 1) * 32] @ Wgu[k * 32:(k + 1) * 32, :]
        if k == 0:
            acc = part
            add_range("gu_acc_0", acc)
        else:
            add_range(f"gu_part_{k}", part)
            acc = acc + part
            add_range(f"gu_acc_{k}", acc)
    g_ref = x_all @ Wg.T
    u_ref = x_all @ Wu.T
    s_ref = 1.0 / (1.0 + np.exp(-g_ref))
    h_ref = (g_ref * s_ref) * u_ref
    hr = shared["h"][0]
    for j in range(16):
        ov[f"hs_{j}"] = [{"bitwidth": 16, "min": hr["min"], "max": hr["max"]}]
    acc = None
    for j in range(16):
        part = h_ref[:, j * 32:(j + 1) * 32] @ WdT[j * 32:(j + 1) * 32, :]
        if j == 0:
            acc = part
            add_range("d_acc_0", acc)
        else:
            add_range(f"d_part_{j}", part)
            acc = acc + part
            add_range(f"d_acc_{j}", acc)

    enc = {"activation_encodings": ov, "param_encodings": {}}
    enc_path = os.path.join(workdir, f"enc_ksplit_e{e}_b{Bsz}.json")
    json.dump(enc, open(enc_path, "w"), indent=1)
    calib_path = os.path.join(workdir, "calib_ksplit.txt")
    with open(calib_path, "w") as f:
        f.write(os.path.abspath(f"{WORK}/calib_x64_0.raw") + "\n")
        f.write(os.path.abspath(f"{WORK}/calib_x64_1.raw") + "\n")
    meta = {"expert": e, "B": Bsz, "matmuls": {"gate_up": 64, "down": 16},
            "onnx": onnx_path, "enc": enc_path, "calib": calib_path,
            "ranges": {k: [round(v[0], 6), round(v[1], 6)] for k, v in ranges.items()}}
    json.dump(meta, open(os.path.join(workdir, f"ksplit_e{e}_b{Bsz}.meta.json"), "w"), indent=1)
    print("built", onnx_path, "overrides", len(ov), "tensors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
