#!/usr/bin/env python3
"""FP32 reference accuracy gate for layer-0 attention output and fused shared FFN."""
import json, os, sys
import numpy as np

BASE = "/home/yoav/npu-work/step56_accuracy"
HF = os.path.join(BASE, "hf")
ACC = os.path.join(BASE, "acc")
NEW = os.path.join(ACC, "acc_new")


def bf16(path):
    raw = np.fromfile(path, dtype=np.uint16)
    u32 = raw.astype(np.uint32) << 16
    return u32.view(np.float32)


def load_tensor(prefix):
    fn = os.path.join(HF, prefix.replace(".", "_") + ".bin")
    meta = json.load(open(fn + ".json"))
    return bf16(fn).reshape(meta["shape"])


def rel(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    return float(np.sqrt(np.sum((a - b) ** 2) / np.sum(b * b)))


def f32file(path):
    return np.fromfile(path, dtype=np.float32)


idx4096 = np.arange(4096).reshape(16, 2, 128).transpose(1, 0, 2).reshape(4096)
w_out_raw = load_tensor("model.language_model.layers.0.linear_attn.out_proj.weight")
w_out = w_out_raw[:, idx4096]
w_gate = load_tensor("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight")
w_up = load_tensor("model.language_model.layers.0.mlp.shared_expert.up_proj.weight")
w_down = load_tensor("model.language_model.layers.0.mlp.shared_expert.down_proj.weight")

x_attn = f32file(os.path.join(NEW, "attn_in.f32")).reshape(1024, 4096)
y_attn_cur = f32file(os.path.join(NEW, "attn_out.f32")).reshape(1024, 2048)
y_attn_ref = x_attn @ w_out.T

x_ffn = f32file(os.path.join(NEW, "ffn_in.f32")).reshape(1024, 2048)
y_ffn_cur = f32file(os.path.join(NEW, "ffn_out.f32")).reshape(1024, 2048)
g = x_ffn @ w_gate.T
u = x_ffn @ w_up.T
silu = g / (1.0 + np.exp(-g))
y_ffn_ref = (silu * u) @ w_down.T

out = {
    "attn_cur_rel_l2": rel(y_attn_cur, y_attn_ref),
    "ffn_cur_rel_l2": rel(y_ffn_cur, y_ffn_ref),
}
for name, path, ref, key in [
    ("attn_npu", os.path.join(ACC, "attn_npu.f32"), y_attn_ref, "attn_npu_rel_l2"),
    ("ffn_npu", os.path.join(ACC, "ffn_npu.f32"), y_ffn_ref, "ffn_npu_rel_l2"),
]:
    if os.path.exists(path):
        y = f32file(path).reshape(1024, 2048)
        out[key] = rel(y, ref)
        print(name, key, "%.8g" % out[key], flush=True)
print("attn current rel_l2=%.8g" % out["attn_cur_rel_l2"])
print("ffn current rel_l2=%.8g" % out["ffn_cur_rel_l2"])
json.dump(out, open(os.path.join(BASE, "accuracy_out_ffn_result.json"), "w"), indent=2)
