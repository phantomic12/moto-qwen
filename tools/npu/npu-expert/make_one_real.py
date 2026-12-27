#!/usr/bin/env python3
"""Build one real layer-11 expert (B16) with real dequantized weights.
Dequant: IQ1_S for gate/up (from make_moe_onnx), IQ2_XXS for down (llama layout).
Measures real activation ranges over 256 rows, overrides all activation
encodings, converts to W4A16 context. Usage: make_one_real.py <expert_id>
"""
import json
import os
import re
import struct
import subprocess
import sys

import numpy as np

WORK = "/home/yoav/npu-work/npu-expert"
sys.path.insert(0, WORK)
from make_moe_onnx import dequant_iq1s_rows, load_iq1s_grid, tensor_table

SH = "/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-%s.gguf"


def load_iq2_tables(inc):
    txt = open(inc).read()
    m = re.search(r"Q4_IQ2XXS_GRID\[256\]\s*=\s*\{(.*?)\};", txt, re.S)
    words = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m.group(1))]
    assert len(words) == 256, len(words)
    grid = np.empty((256, 8), dtype=np.int8)
    for i, w in enumerate(words):
        grid[i] = np.frombuffer(struct.pack("<Q", w), dtype=np.int8)
    part = txt[txt.find("Q4_SIGN8[128][8] = {"):]
    rows = re.findall(r"\{([^{}]*)\}", part)
    sign = np.array([[int(v) for v in r.split(",")] for r in rows[:128]], dtype=np.int8)
    assert sign.shape == (128, 8), sign.shape
    return grid, sign


def dequant_iq2xxs(raw, rows, cols, grid, sign):
    nb = rows * (cols // 256)
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 66)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32)[:, 0]
    qs = b[:, 2:]
    out = np.empty((nb, 8, 32), dtype=np.float32)
    for ib in range(8):
        seg = qs[:, 8 * ib:8 * ib + 8]
        s32 = seg.astype(np.uint32)
        a0 = s32[:, 0] | (s32[:, 1] << 8) | (s32[:, 2] << 16) | (s32[:, 3] << 24)
        a1 = s32[:, 4] | (s32[:, 5] << 8) | (s32[:, 6] << 16) | (s32[:, 7] << 24)
        db = d * (0.5 + (a1 >> 28).astype(np.float32)) * 0.25
        for l in range(4):
            idx = ((a0 >> (8 * l)) & 0xFF).astype(np.int32)
            sidx = ((a1 >> (7 * l)) & 127).astype(np.int32)
            out[:, ib, l * 8:(l + 1) * 8] = db[:, None] * grid[idx].astype(np.float32) * sign[sidx].astype(np.float32)
    return out.reshape(rows, cols)


def main():
    e = int(sys.argv[1])
    shape = 16
    grid1 = load_iq1s_grid("/home/yoav/blood/proj/src/qwen4_grids.inc")
    grid2, sign2 = load_iq2_tables("/home/yoav/blood/proj/src/qwen4_grids.inc")
    for s in ("00001-of-00002", "00002-of-00002"):
        tabs = tensor_table(SH % s)
        if "blk.11.ffn_gate_exps.weight" in tabs:
            shard = SH % s
            break
    gd, gt, goff = tabs["blk.11.ffn_gate_exps.weight"]
    ud, ut, uoff = tabs["blk.11.ffn_up_exps.weight"]
    dd, dt, doff = tabs["blk.11.ffn_down_exps.weight"]
    print("types gate/up/down", gt, ut, dt, "dims down", dd)
    gsz = 512 * (2048 // 256) * 50
    dsz = 2048 * (512 // 256) * 66
    with open(shard, "rb") as f:
        f.seek(goff + e * gsz); Wg = dequant_iq1s_rows(f.read(gsz), 512, 2048, grid1)
        f.seek(uoff + e * gsz); Wu = dequant_iq1s_rows(f.read(gsz), 512, 2048, grid1)
        f.seek(doff + e * dsz); Wd = dequant_iq2xxs(f.read(dsz), 2048, 512, grid2, sign2)
    x = np.fromfile(f"{WORK}/moe_l11_256.x", dtype="<f4").reshape(256, 2048)
    g = x @ Wg.T; u = x @ Wu.T; s = 1 / (1 + np.exp(-g)); sl = g * s; h = sl * u; y = h @ Wd.T
    real = {"x": x, "gate": g, "up": u, "sig": s, "silu": sl, "h": h, "y": y}
    ov = {}
    for name, a in real.items():
        ov[name] = [{"bitwidth": 16, "min": float(a.min()), "max": float(a.max())}]
    json.dump({"activation_encodings": ov, "param_encodings": {}},
              open(f"{WORK}/enc_real_e{e}.json", "w"), indent=1)
    from onnx import TensorProto, helper
    import onnx
    inits = [helper.make_tensor("Wg", TensorProto.FLOAT, list(Wg.T.shape), Wg.T.astype("<f4").tobytes(), raw=True),
             helper.make_tensor("Wu", TensorProto.FLOAT, list(Wu.T.shape), Wu.T.astype("<f4").tobytes(), raw=True),
             helper.make_tensor("Wd", TensorProto.FLOAT, list(Wd.T.shape), Wd.T.astype("<f4").tobytes(), raw=True)]
    nodes = [helper.make_node("MatMul", ["x", "Wg"], ["gate"], name="mm_gate"),
             helper.make_node("MatMul", ["x", "Wu"], ["up"], name="mm_up"),
             helper.make_node("Sigmoid", ["gate"], ["sig"], name="sig"),
             helper.make_node("Mul", ["gate", "sig"], ["silu"], name="silu"),
             helper.make_node("Mul", ["silu", "up"], ["h"], name="swiglu"),
             helper.make_node("MatMul", ["h", "Wd"], ["y"], name="mm_down")]
    inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [shape, 2048])
    outp = helper.make_tensor_value_info("y", TensorProto.FLOAT, [shape, 2048])
    graph = helper.make_graph(nodes, "expert_mlp", [inp], [outp], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="blood")
    onnx.save(model, f"{WORK}/real_e{e}_b16.onnx")
    print("built onnx, ranges", {k: (round(v[0]["min"], 3), round(v[0]["max"], 3)) for k, v in ov.items()})


if __name__ == "__main__":
    main()
