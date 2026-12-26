#!/usr/bin/env python3
"""Build a float32 ONNX graph for one Qwen4 routed expert (ternary weights).

Expert math (matches Qwen4 blood/src/qwen4_stack.blood):
  gate = x @ Wg^T            x:[B,2048] Wg:[512,2048]
  up   = x @ Wu^T            Wu:[512,2048]
  h    = silu(gate) * up     h:[B,512]
  y    = h @ Wd^T            Wd:[2048,512] -> y:[B,2048]

Weights are deterministic ternary values {-s, 0, +s} with a per-row scale s.
That maps exactly to per-row INT4 (q = +-7, 0) and INT8 (q = +-127, 0) after
symmetric per-row quantization, so W4/W8 weight error is zero.

Writes:
  <out>.onnx          float32 graph, input x [B,2048], output y [B,2048]
  <out>_weights.f32   raw float32 Wg (512x2048), Wu (512x2048), Wd (2048x512)
  <out>_calib.raw     calibration input float32 B*2048 (list file is <out>_calib.txt)
  <out>_x.f32         test input float32 B*2048 (different seed)
"""
import argparse
import os
import numpy as np

D = 2048
H = 512


def ternary_matrix(rng, rows, cols):
    """rows x cols matrix of {-s,0,+s} per row with scale s in [0.03, 0.09]."""
    scales = rng.uniform(0.03, 0.09, size=(rows, 1)).astype(np.float32)
    pat = rng.integers(-1, 2, size=(rows, cols), dtype=np.int8)
    # guarantee at least one +-1 per row so row max == scale
    for r in range(rows):
        if not pat[r].any():
            pat[r, int(rng.integers(0, cols))] = 1 if rng.random() < 0.5 else -1
    return (pat.astype(np.float32) * scales), pat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    B = args.batch
    rng = np.random.default_rng(args.seed)

    Wg, pg = ternary_matrix(rng, H, D)
    Wu, pu = ternary_matrix(rng, H, D)
    Wd, pd = ternary_matrix(rng, D, H)
    tri_frac = (np.count_nonzero(pg) + np.count_nonzero(pu) + np.count_nonzero(pd)) / float(
        pg.size + pu.size + pd.size)
    nz = np.count_nonzero(pg) + np.count_nonzero(pu) + np.count_nonzero(pd)
    pos = int((pg > 0).sum() + (pu > 0).sum() + (pd > 0).sum())
    neg = int((pg < 0).sum() + (pu < 0).sum() + (pd < 0).sum())

    with open(args.out + "_weights.f32", "wb") as f:
        f.write(Wg.astype("<f4").tobytes())
        f.write(Wu.astype("<f4").tobytes())
        f.write(Wd.astype("<f4").tobytes())

    calib = np.clip(rng.normal(0.0, 1.0, size=(B, D)), -4.0, 4.0).astype("<f4")
    calib.tofile(args.out + "_calib.raw")
    with open(args.out + "_calib.txt", "w") as f:
        f.write(os.path.abspath(args.out + "_calib.raw") + "\n")
    xtest = np.clip(rng.normal(0.0, 1.0, size=(B, D)), -4.0, 4.0).astype("<f4")
    xtest.tofile(args.out + "_x.f32")

    import onnx
    from onnx import TensorProto, helper

    def init(name, arr):
        return helper.make_tensor(name, TensorProto.FLOAT, list(arr.shape),
                                  arr.astype("<f4").tobytes(), raw=True)

    # ONNX MatMul: x [B,in] @ W [in,out]
    inits = [
        init("Wg", Wg.T.copy()),
        init("Wu", Wu.T.copy()),
        init("Wd", Wd.T.copy()),
    ]
    nodes = [
        helper.make_node("MatMul", ["x", "Wg"], ["gate"], name="mm_gate"),
        helper.make_node("MatMul", ["x", "Wu"], ["up"], name="mm_up"),
        helper.make_node("Sigmoid", ["gate"], ["sig"], name="sig"),
        helper.make_node("Mul", ["gate", "sig"], ["silu"], name="silu"),
        helper.make_node("Mul", ["silu", "up"], ["h"], name="swiglu"),
        helper.make_node("MatMul", ["h", "Wd"], ["y"], name="mm_down"),
    ]
    inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [B, D])
    outp = helper.make_tensor_value_info("y", TensorProto.FLOAT, [B, D])
    graph = helper.make_graph(nodes, "expert_mlp", [inp], [outp], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)],
                              producer_name="blood-npu-expert")
    onnx.save(model, args.out + ".onnx")
    print(f"wrote {args.out}.onnx B={B} Wg/Wu={H}x{D} Wd={D}x{H} "
          f"ternary_nz={nz}/{pg.size+pu.size+pd.size} ({tri_frac*100:.1f}%) "
          f"pos={pos} neg={neg}")


if __name__ == "__main__":
    main()
