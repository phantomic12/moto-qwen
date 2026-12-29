#!/usr/bin/env python3
"""Download only layer-0 QKV and shared-FFN tensors from the original HF safetensors via HTTP range requests."""
import json, os, struct, sys, urllib.request

BASE = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/home/yoav/npu-work/step56_accuracy/hf"
WANT = [
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
    "model.language_model.layers.0.linear_attn.in_proj_z.weight",
    "model.language_model.layers.0.linear_attn.out_proj.weight",
    "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
    "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
    "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
]

def rng(url, start, end):
    req = urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (start, end)})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()

os.makedirs(OUT, exist_ok=True)
idx = json.load(open("/tmp/qwen4_index.json"))["weight_map"]
by_shard = {}
for name in WANT:
    by_shard.setdefault(idx[name], []).append(name)

for shard, names in by_shard.items():
    url = BASE + shard
    head = rng(url, 0, 7)
    n = struct.unpack("<Q", head)[0]
    had = json.loads(rng(url, 8, 8 + n - 1))
    for name in names:
        info = had[name]
        start = 8 + n + info["data_offsets"][0]
        end = 8 + n + info["data_offsets"][1] - 1
        print(name, shard, info["dtype"], info["shape"], "bytes", end - start + 1, flush=True)
        data = rng(url, start, end)
        if len(data) != end - start + 1:
            raise RuntimeError("short read %s %d != %d" % (name, len(data), end - start + 1))
        fn = os.path.join(OUT, name.replace(".", "_") + ".bin")
        open(fn, "wb").write(data)
        json.dump({"name": name, "dtype": info["dtype"], "shape": info["shape"], "file": fn},
                  open(fn + ".json", "w"))
