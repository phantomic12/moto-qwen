#!/usr/bin/env python3
"""Compare current Q4_K/Q5_K and block-32 W8 layer-0 outputs against original BF16->fp32 weights."""
import json, os, sys
import numpy as np

BASE = "/home/yoav/npu-work/step56_accuracy"
HF = os.path.join(BASE, "hf")
ACC = os.path.join(BASE, "acc")

def bf16(path):
    raw = np.fromfile(path, dtype=np.uint16)
    u32 = raw.astype(np.uint32) << 16
    return u32.view(np.float32)

def load_tensor(prefix):
    fn = os.path.join(HF, prefix.replace(".", "_") + ".bin")
    meta = json.load(open(fn + ".json"))
    arr = bf16(fn).reshape(meta["shape"])
    return arr

def rel(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    return float(np.sqrt(np.sum((a - b) ** 2) / np.sum(b * b)))

def f32file(path):
    return np.fromfile(path, dtype=np.float32)

# Load original model layer-0 weights.
# GGUF stores V rows and Z rows in tiled head order: arange(n).reshape(16,2,128).transpose(1,0,2).reshape(n).
w_qkv_raw = load_tensor("model.language_model.layers.0.linear_attn.in_proj_qkv.weight")
w_z_raw = load_tensor("model.language_model.layers.0.linear_attn.in_proj_z.weight")
q_w = w_qkv_raw[:2048]
k_w = w_qkv_raw[2048:4096]
v_w = w_qkv_raw[4096:]
def reorder_v(w, n):
    idx = np.arange(n).reshape(16, 2, 128).transpose(1, 0, 2).reshape(n)
    return w[idx]
v_w = reorder_v(v_w, 4096)
w_z = reorder_v(w_z_raw, 4096)
w_qkv = np.concatenate([q_w, k_w, v_w, w_z], axis=0)
w_gate = load_tensor("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight")
w_up = load_tensor("model.language_model.layers.0.mlp.shared_expert.up_proj.weight")
w_down = load_tensor("model.language_model.layers.0.mlp.shared_expert.down_proj.weight")
print("weights", w_qkv.shape, w_gate.shape, w_up.shape, w_down.shape, flush=True)

x_qkv = f32file(os.path.join(ACC, "acc_cur/qkv_in.f32")).reshape(1024, 2048)
x_ffn = f32file(os.path.join(ACC, "acc_cur/ffn_in.f32")).reshape(1024, 2048)
xq1 = f32file(os.path.join(ACC, "acc_w8m1/qkv_in.f32")).reshape(1024, 2048)
xf1 = f32file(os.path.join(ACC, "acc_w8m1/ffn_in.f32")).reshape(1024, 2048)
print("same inputs cur/w8m1:", np.array_equal(x_qkv, xq1), np.array_equal(x_ffn, xf1), flush=True)

# FP32 reference output used same input for each path (fp32 matmul).
y_qkv_ref = x_qkv @ w_qkv.T

outs = {}
for tag in ("acc_cur", "acc_w8m1", "acc_w8m2"):
    yq = f32file(os.path.join(ACC, tag, "qkv_out.f32")).reshape(1024, 12288)
    yf = f32file(os.path.join(ACC, tag, "ffn_out.f32")).reshape(1024, 2048)
    xt = f32file(os.path.join(ACC, tag, "ffn_in.f32")).reshape(1024, 2048)
    g = xt @ w_gate.T
    u = xt @ w_up.T
    silu = g / (1.0 + np.exp(-g))
    y_ffn_ref = (silu * u) @ w_down.T
    rq = rel(yq, y_qkv_ref)
    rf = rel(yf, y_ffn_ref)
    outs[tag] = {"qkv_rel_l2": rq, "ffn_rel_l2": rf}
    print(tag, "qkv_rel_l2=%.8g ffn_rel_l2=%.8g" % (rq, rf), flush=True)

# Also check per-token max/mean rel L2 for the current path to see spread.
yq = f32file(os.path.join(ACC, "acc_cur/qkv_out.f32")).reshape(1024, 12288)
yf = f32file(os.path.join(ACC, "acc_cur/ffn_out.f32")).reshape(1024, 2048)
rq_tok = np.sqrt(np.sum((yq.astype(np.float64) - y_qkv_ref) ** 2, axis=1) / np.sum(y_qkv_ref.astype(np.float64) ** 2, axis=1))
rf_tok = np.sqrt(np.sum((yf.astype(np.float64) - y_ffn_ref) ** 2, axis=1) / np.sum(y_ffn_ref.astype(np.float64) ** 2, axis=1))
print("cur qkv token rel min/med/max %.8g %.8g %.8g" % (rq_tok.min(), np.median(rq_tok), rq_tok.max()))
print("cur ffn token rel min/med/max %.8g %.8g %.8g" % (rf_tok.min(), np.median(rf_tok), rf_tok.max()))
json.dump(outs, open(os.path.join(BASE, "accuracy_result.json"), "w"), indent=2)
