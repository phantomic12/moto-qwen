#!/usr/bin/env python3
"""Build one static B=1024 fused causal full-attention graph (no layer weights).

Inputs : Q [1024,16,256], K [1024,2,256], V [1024,2,256] (f32 ONNX)
Output : O [1024,16,256] = attention result before the output gate.
16 query heads, 2 KV heads (GQA 8:1), scale 0.0625, causal mask, softmax+PV.
"""
import json
import numpy as np
import onnx
from onnx import TensorProto, helper

T = 1024
NH = 16
NKV = 2
D = 256
OUT_DIR = "/home/yoav/npu-work/npu-expert/attn_b1024"

# GQA gather indices: 8 query heads per KV head.
idx = np.repeat(np.arange(NKV, dtype=np.int64), NH // NKV)

# Causal mask additive: 0 where j <= i, -10000 where j > i.
mask = np.zeros((T, T), dtype=np.float32)
mask[np.triu_indices(T, k=1)] = -50.0

inits = [
    helper.make_tensor("gqa_idx", TensorProto.INT64, [NH], idx.tobytes(), raw=True),
    helper.make_tensor("causal_mask", TensorProto.FLOAT, [T, T], mask.tobytes(), raw=True),
    helper.make_tensor("scale", TensorProto.FLOAT, [], np.array([0.0625], dtype=np.float32).tobytes(), raw=True),
]
nodes = [
    helper.make_node("Transpose", ["Q"], ["Qh"], perm=[1, 0, 2], name="q_transpose"),
    helper.make_node("Transpose", ["K"], ["Kh"], perm=[1, 0, 2], name="k_transpose"),
    helper.make_node("Transpose", ["V"], ["Vh"], perm=[1, 0, 2], name="v_transpose"),
    helper.make_node("Gather", ["Kh", "gqa_idx"], ["Krep"], axis=0, name="k_gqa"),
    helper.make_node("Gather", ["Vh", "gqa_idx"], ["Vrep"], axis=0, name="v_gqa"),
    helper.make_node("Transpose", ["Krep"], ["Kt"], perm=[0, 2, 1], name="k_transpose_t"),
    helper.make_node("Mul", ["Qh", "scale"], ["Qs"], name="q_scale"),
    helper.make_node("MatMul", ["Qs", "Kt"], ["scores"], name="qk_matmul"),
    helper.make_node("Add", ["scores", "causal_mask"], ["masked"], name="causal_add"),
    helper.make_node("Softmax", ["masked"], ["probs"], axis=2, name="softmax"),
    helper.make_node("MatMul", ["probs", "Vrep"], ["pv"], name="pv_matmul"),
    helper.make_node("Transpose", ["pv"], ["O"], perm=[1, 0, 2], name="o_transpose"),
]
inp = [
    helper.make_tensor_value_info("Q", TensorProto.FLOAT, [T, NH, D]),
    helper.make_tensor_value_info("K", TensorProto.FLOAT, [T, NKV, D]),
    helper.make_tensor_value_info("V", TensorProto.FLOAT, [T, NKV, D]),
]
outp = helper.make_tensor_value_info("O", TensorProto.FLOAT, [T, NH, D])
model = helper.make_model(helper.make_graph(nodes, "fused_full_attn_b1024", inp, [outp], inits),
                          opset_imports=[helper.make_opsetid("", 13)], producer_name="blood")
onnx.save(model, f"{OUT_DIR}/attn_b1024.onnx")

# Synthetic calibration inputs (deterministic); real input encodings are
# overridden in attn_b1024_enc.json by the builder from measured ranges.
rng = np.random.default_rng(4)
Q = rng.standard_normal((T, NH, D)).astype("<f4")
K = rng.standard_normal((T, NKV, D)).astype("<f4")
V = (rng.standard_normal((T, NKV, D)) * 2.0).astype("<f4")
for name, arr in (("Q", Q), ("K", K), ("V", V)):
    arr.tofile(f"{OUT_DIR}/calib_{name}.raw")
with open(f"{OUT_DIR}/calib.txt", "w") as f:
    f.write(" ".join(f"{OUT_DIR}/calib_{name}.raw" for name in ("Q", "K", "V")) + "\n")

# Safe fixed-16 input ranges. Override with real measured ranges when available.
enc = {
    "activation_encodings": {
        "Q": [{"bitwidth": 16, "min": -8.0, "max": 8.0}],
        "K": [{"bitwidth": 16, "min": -8.0, "max": 8.0}],
        "V": [{"bitwidth": 16, "min": -8.0, "max": 8.0}],
        "O": [{"bitwidth": 16, "min": -16.0, "max": 16.0}],
    },
    "param_encodings": {},
}
json.dump(enc, open(f"{OUT_DIR}/attn_b1024_enc.json", "w"), indent=1)
print("wrote", f"{OUT_DIR}/attn_b1024.onnx")
