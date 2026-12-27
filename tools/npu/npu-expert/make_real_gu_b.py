#!/usr/bin/env python3
"""Build one real layer-11 IQ1_S expert gate+up graph for B=16/64/256.
Weights: dequantized expert 45 gate/up from e45fix/weights45.f32.
Graph: x [B,2048] @ Wgu [2048,1024] -> y [B,1024] (gate first, up second).
Writes ONNX + activation overrides + calibration list under gu_work/.
Usage: make_real_gu_b.py <B> <workdir>
"""
import json
import os
import sys
import numpy as np

WORK = "/home/yoav/npu-work/npu-expert"


def main():
    B = int(sys.argv[1])
    wd = sys.argv[2]
    os.makedirs(wd, exist_ok=True)
    w = np.fromfile(f"{WORK}/e45fix/weights45.f32", dtype="<f4")
    assert w.size == (512 * 2048 * 2 + 2048 * 512)
    Wg = w[:512 * 2048].reshape(512, 2048)
    Wu = w[512 * 2048:2 * 512 * 2048].reshape(512, 2048)
    Wgu = np.concatenate([Wg, Wu], axis=0).T  # [2048, 1024]
    x1024 = np.fromfile(f"{WORK}/moe_l11_1024.x", dtype="<f4").reshape(1024, 2048)
    ids = np.fromfile(f"{WORK}/moe_l11_1024.ids", dtype="<u2").reshape(1024, 8)
    hit = np.where((ids == 45).any(axis=1))[0]
    assert len(hit) >= 16, len(hit)
    y = x1024 @ Wgu  # real routed tokens (all 1024 rows) range for gate+up
    ov = {
        "activation_encodings": {
            "x": [{"bitwidth": 16, "min": float(x1024.min()), "max": float(x1024.max())}],
            "y": [{"bitwidth": 16, "min": float(y.min()), "max": float(y.max())}],
        },
        "param_encodings": {},
    }
    json.dump(ov, open(f"{wd}/enc_gu.json", "w"), indent=1)
    # calibration input: B real rows routed to expert 45 (cycle if needed)
    rows = np.take(hit, np.arange(B) % len(hit))
    cal = x1024[rows].astype("<f4")
    cal.tofile(f"{wd}/calib_gu.raw")
    with open(f"{wd}/calib_gu.txt", "w") as f:
        f.write(os.path.abspath(f"{wd}/calib_gu.raw") + "\n")
    # test input: another B real rows (or all tokens cycling)
    test = x1024[np.arange(B) % 1024].astype("<f4")
    test.tofile(f"{wd}/x_gu_{B}.f32")
    from onnx import TensorProto, helper
    import onnx
    inits = [helper.make_tensor("Wgu", TensorProto.FLOAT, list(Wgu.shape),
                                Wgu.astype("<f4").tobytes(), raw=True)]
    nodes = [helper.make_node("MatMul", ["x", "Wgu"], ["y"], name="mm_gate_up")]
    inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [B, 2048])
    outp = helper.make_tensor_value_info("y", TensorProto.FLOAT, [B, 1024])
    graph = helper.make_graph(nodes, "gate_up", [inp], [outp], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)],
                              producer_name="blood")
    onnx.save(model, f"{wd}/gu_b{B}.onnx")
    print("built", f"{wd}/gu_b{B}.onnx", "hit_rows", len(hit),
          "x_range", float(x1024.min()), float(x1024.max()),
          "y_range", float(y.min()), float(y.max()))


if __name__ == "__main__":
    main()
