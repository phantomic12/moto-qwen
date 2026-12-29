#!/usr/bin/env python3
"""Make a single-MatMul ONNX graph for the block-32 W8 custom-op probe.

The graph has one MatMul x[B,2048] @ W[2048,12288] (no K-split).  A separate
float block-scale tensor [N,64] (one scale per 32-element K block) is written as
<out>_S.raw; the QNN model patch adds it as the third input of the custom op
W8MatMulBlock32.  Weights are deterministic random int8 values (performance
probe only).  For shared FFN the graph has gate+up [2048,1024] and down
[512,2048] MatMuls (two custom ops), in the same file family.
"""
import argparse
import os
import numpy as np

HID = 2048
QKV_N = 12288
SHARED_H = 512
BLOCK = 32


def write_x(rng, B, out):
    x = np.clip(rng.normal(0.0, 1.0, size=(B, HID)), -4.0, 4.0).astype("<f4")
    x.tofile(out + "_x.f32")
    x.tofile(out + "_calib.raw")
    open(out + "_calib.txt", "w").write(os.path.abspath(out + "_calib.raw") + "\n")


def make_qkv(B, out, seed=301):
    import onnx
    from onnx import TensorProto, helper

    rng = np.random.default_rng(seed)
    w_i8 = rng.integers(-127, 128, size=(HID, QKV_N), dtype=np.int8)
    w = (w_i8.astype(np.float32) * 0.0005).astype("<f4")
    scales = rng.uniform(0.0004, 0.0005, size=(QKV_N, HID // BLOCK)).astype("<f4")
    scales.tofile(out + "_S.raw")
    np.ascontiguousarray(w).tofile(out + "_W.f32")
    inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [B, HID])
    outp = helper.make_tensor_value_info("y", TensorProto.FLOAT, [B, QKV_N])
    wt = helper.make_tensor("W", TensorProto.FLOAT, [HID, QKV_N], w.tobytes(), raw=True)
    node = helper.make_node("MatMul", ["x", "W"], ["y"], name="mm")
    g = helper.make_graph([node], "qkv_native", [inp], [outp], [wt])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], producer_name="blood-npu-native")
    onnx.save(m, out + ".onnx")
    write_x(rng, B, out)
    print(f"wrote {out}.onnx qkv_native B={B} K={HID} N={QKV_N}")


def make_ffn(B, out, seed=302):
    import onnx
    from onnx import TensorProto, helper

    rng = np.random.default_rng(seed)
    NGU = 2 * SHARED_H
    wgu_i8 = rng.integers(-127, 128, size=(HID, NGU), dtype=np.int8)
    wgu = (wgu_i8.astype(np.float32) * 0.0005).astype("<f4")
    sgu = rng.uniform(0.0004, 0.0005, size=(NGU, HID // BLOCK)).astype("<f4")
    wd_i8 = rng.integers(-127, 128, size=(SHARED_H, HID), dtype=np.int8)
    wd = (wd_i8.astype(np.float32) * 0.0005).astype("<f4")
    sd = rng.uniform(0.0004, 0.0005, size=(HID, SHARED_H // BLOCK)).astype("<f4")
    sgu.tofile(out + "_Sgu.raw")
    sd.tofile(out + "_Sd.raw")
    inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [B, HID])
    outp = helper.make_tensor_value_info("y", TensorProto.FLOAT, [B, HID])
    w1 = helper.make_tensor("Wgu", TensorProto.FLOAT, [HID, NGU], wgu.tobytes(), raw=True)
    w2 = helper.make_tensor("Wd", TensorProto.FLOAT, [SHARED_H, HID], wd.tobytes(), raw=True)
    nodes = [
        helper.make_node("MatMul", ["x", "Wgu"], ["gu"], name="mm_gu"),
        helper.make_node("Slice", ["gu", "s0", "s1", "s2"], ["gate"], name="sl_gate"),
        helper.make_node("Slice", ["gu", "s3", "s1", "s2"], ["up"], name="sl_up"),
        helper.make_node("Sigmoid", ["gate"], ["sig"], name="sig"),
        helper.make_node("Mul", ["gate", "sig"], ["silu"], name="silu"),
        helper.make_node("Mul", ["silu", "up"], ["h"], name="swiglu"),
        helper.make_node("MatMul", ["h", "Wd"], ["y"], name="mm_d"),
    ]
    inits = [
        w1, w2,
        helper.make_tensor("s0", TensorProto.INT64, [1], [0]),
        helper.make_tensor("s1", TensorProto.INT64, [1], [SHARED_H]),
        helper.make_tensor("s2", TensorProto.INT64, [1], [1]),
        helper.make_tensor("s3", TensorProto.INT64, [1], [SHARED_H]),
    ]
    g = helper.make_graph(nodes, "ffn_native", [inp], [outp], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], producer_name="blood-npu-native")
    onnx.save(m, out + ".onnx")
    write_x(rng, B, out)
    print(f"wrote {out}.onnx ffn_native B={B} K={HID} Ngu={NGU} down={SHARED_H}x{HID}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", choices=["qkv", "ffn"], required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    (make_qkv if a.shape == "qkv" else make_ffn)(a.batch, a.out)


if __name__ == "__main__":
    main()
