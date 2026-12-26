#!/usr/bin/env python3
"""Build the B16 W8 real-weight ONNX for one layer-11 expert (shared activation overrides)."""
import os
import sys
import numpy as np

WORK = "/home/yoav/npu-work/npu-expert"
sys.path.insert(0, WORK)
import make_one_real as M


def main():
    e = int(sys.argv[1])
    shape = 64
    g1 = M.load_iq1s_grid("/home/yoav/blood/proj/src/qwen4_grids.inc")
    g2, s2 = M.load_iq2_tables("/home/yoav/blood/proj/src/qwen4_grids.inc")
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
    onnx.save(model, f"{WORK}/l11_b64_fix_work/real_l11_e{e}_b64.onnx")


if __name__ == "__main__":
    main()
