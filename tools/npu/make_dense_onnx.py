#!/usr/bin/env python3
"""Make K-split block-32 W8 ONNX graphs for dense QKV and shared FFN probes.

The QNN 2.53 ONNX converter on this host cannot emit W8
QNN_QUANTIZATION_ENCODING_BLOCK (native block-32 MatMul) for A16/A8 graphs, so
each K=2048 tensor is split into 64 MatMuls of width 32 and each K=512 tensor
into 16 MatMuls of width 32.  With --use_per_row_quantization, each [32,N]
slice gets one weight scale per output channel, which is exactly one int8
scale per 32 K weights.

Actual Qwen4 stack shapes (from blood/src/qwen4_stack.blood and profile):
  QKV recurrent: x[B,2048] @ W[2048,12288] per layer, 30 layers.
  Shared FFN:    gate+up x[B,2048] @ W[2048,1024], SwiGLU -> h[B,512],
                 down h[B,512] @ W[512,2048], per layer, 40 layers.

Weights are deterministic random int8 values (performance probe only).
Writes <out>.onnx, <out>_x.f32 and <out>_calib.raw (+ .txt list).
"""
import argparse
import os
import numpy as np

HID = 2048
QKV_N = 12288
SHARED_H = 512
BLOCK = 32


def make_qkv(B, out, seed=101):
    import onnx
    from onnx import TensorProto, helper

    rng = np.random.default_rng(seed)
    inits, nodes = [], []

    def const(name, arr):
        a = np.ascontiguousarray(arr, dtype="<f4")
        inits.append(helper.make_tensor(name, TensorProto.FLOAT, list(a.shape), a.tobytes(), raw=True))

    def slice_node(name, inp, start, end, axis, o):
        inits.append(helper.make_tensor(name + "_s", TensorProto.INT64, [1], [start]))
        inits.append(helper.make_tensor(name + "_e", TensorProto.INT64, [1], [end]))
        inits.append(helper.make_tensor(name + "_a", TensorProto.INT64, [1], [axis]))
        nodes.append(helper.make_node("Slice", [inp, name + "_s", name + "_e", name + "_a"], [o], name=name))

    # Keep serial chain for wide QKV partials (50 MB each at B=1024); a tree
    # measured slower on the real QKV graph because too many partials stay live.
    for k in range(HID // BLOCK):
        w = (rng.integers(-127, 128, size=(BLOCK, QKV_N), dtype=np.int8).astype(np.float32) * 0.0005)
        const(f"W_{k}", w)
        slice_node(f"slx_{k}", "x", k * BLOCK, (k + 1) * BLOCK, 1, f"xs_{k}")
        o = f"acc_{k}" if k == 0 else f"part_{k}"
        nodes.append(helper.make_node("MatMul", [f"xs_{k}", f"W_{k}"], [o], name=f"mm_{k}"))
        if k:
            nodes.append(helper.make_node("Add", [f"acc_{k - 1}", o], [f"acc_{k}"], name=f"add_{k}"))
    nodes.append(helper.make_node("Identity", [f"acc_{HID // BLOCK - 1}"], ["y"], name="out_y"))
    inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [B, HID])
    outp = helper.make_tensor_value_info("y", TensorProto.FLOAT, [B, QKV_N])
    g = helper.make_graph(nodes, "qkv_dense_block32", [inp], [outp], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], producer_name="blood-npu-dense")
    onnx.save(m, out + ".onnx")
    x = np.clip(rng.normal(0.0, 1.0, size=(B, HID)), -4.0, 4.0).astype("<f4")
    x.tofile(out + "_x.f32")
    x.tofile(out + "_calib.raw")
    open(out + "_calib.txt", "w").write(os.path.abspath(out + "_calib.raw") + "\n")
    print(f"wrote {out}.onnx qkv B={B} K={HID} N={QKV_N} slices={HID // BLOCK}")


def make_ffn(B, out, seed=202):
    import onnx
    from onnx import TensorProto, helper

    rng = np.random.default_rng(seed)
    inits, nodes = [], []
    NGU = 2 * SHARED_H

    def const(name, arr):
        a = np.ascontiguousarray(arr, dtype="<f4")
        inits.append(helper.make_tensor(name, TensorProto.FLOAT, list(a.shape), a.tobytes(), raw=True))

    def slice_node(name, inp, start, end, axis, o):
        inits.append(helper.make_tensor(name + "_s", TensorProto.INT64, [1], [start]))
        inits.append(helper.make_tensor(name + "_e", TensorProto.INT64, [1], [end]))
        inits.append(helper.make_tensor(name + "_a", TensorProto.INT64, [1], [axis]))
        nodes.append(helper.make_node("Slice", [inp, name + "_s", name + "_e", name + "_a"], [o], name=name))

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
    for k in range(HID // BLOCK):
        w = (rng.integers(-127, 128, size=(BLOCK, NGU), dtype=np.int8).astype(np.float32) * 0.0005)
        const(f"Wgu_{k}", w)
        slice_node(f"slx_{k}", "x", k * BLOCK, (k + 1) * BLOCK, 1, f"xs_{k}")
        o = f"gu_part_{k}"
        nodes.append(helper.make_node("MatMul", [f"xs_{k}", f"Wgu_{k}"], [o], name=f"mm_gu_{k}"))
        parts.append(o)
    gu = add_tree(parts, "gu")
    slice_node("sl_gate", gu, 0, SHARED_H, 1, "gate")
    slice_node("sl_up", gu, SHARED_H, NGU, 1, "up")
    nodes.append(helper.make_node("Sigmoid", ["gate"], ["sig"], name="sig"))
    nodes.append(helper.make_node("Mul", ["gate", "sig"], ["silu"], name="silu"))
    nodes.append(helper.make_node("Mul", ["silu", "up"], ["h"], name="swiglu"))

    # down: 16 K slices of 32 -> [B, 2048]
    parts = []
    for j in range(SHARED_H // BLOCK):
        w = (rng.integers(-127, 128, size=(BLOCK, HID), dtype=np.int8).astype(np.float32) * 0.0005)
        const(f"Wd_{j}", w)
        slice_node(f"slh_{j}", "h", j * BLOCK, (j + 1) * BLOCK, 1, f"hs_{j}")
        o = f"d_part_{j}"
        nodes.append(helper.make_node("MatMul", [f"hs_{j}", f"Wd_{j}"], [o], name=f"mm_d_{j}"))
        parts.append(o)
    y = add_tree(parts, "d")
    nodes.append(helper.make_node("Identity", [y], ["y"], name="out_y"))
    inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [B, HID])
    outp = helper.make_tensor_value_info("y", TensorProto.FLOAT, [B, HID])
    g = helper.make_graph(nodes, "ffn_dense_block32", [inp], [outp], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], producer_name="blood-npu-dense")
    onnx.save(m, out + ".onnx")
    x = np.clip(rng.normal(0.0, 1.0, size=(B, HID)), -4.0, 4.0).astype("<f4")
    x.tofile(out + "_x.f32")
    x.tofile(out + "_calib.raw")
    open(out + "_calib.txt", "w").write(os.path.abspath(out + "_calib.raw") + "\n")
    print(f"wrote {out}.onnx shared_ffn B={B} K={HID} N={NGU} slices={HID // BLOCK}+{SHARED_H // BLOCK}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", choices=["qkv", "ffn"], required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--out", required=True, help="output prefix (without extension)")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if args.shape == "qkv":
        make_qkv(args.batch, args.out)
    else:
        make_ffn(args.batch, args.out)


if __name__ == "__main__":
    main()
