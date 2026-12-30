#!/usr/bin/env python3
"""Cooled paired B=1024 run: deployed baseline vs fused full-attention NPU candidate."""
import json, os, re, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pref_kernel_bench as pb

SERIAL = os.environ.get("Q4_ADB_SERIAL", "192.168.1.147:5555")
ADB = ["adb", "-s", SERIAL]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")
QQ = "/data/local/tmp/qwen4chat"
M1 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
M2 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
TEXT = QQ + "/step29_ppl_text_4k.txt"
BASE = "/data/local/tmp/qwen4_stack_16k_cache"
CAND = "/data/local/tmp/attn_b1024/qwen4_stack_attn"


def parse(out):
    res = pb.parse_log(out)
    m = re.search(r"q4_chunk_profile: B=(\d+) total_ms=([0-9.]+)", out)
    if m:
        res["B"] = int(m.group(1))
        res["total_ms"] = float(m.group(2))
    m = re.search(r"q4_chunk_fa: score_ms=([0-9.]+) softmax_ms=([0-9.]+) value_ms=([0-9.]+) gate_ms=([0-9.]+)", out)
    if m:
        res["fa_unpack_ms"] = float(m.group(1))
        res["fa_softmax_ms"] = float(m.group(2))
        res["fa_npu_ms"] = float(m.group(3))
        res["fa_gate_ms"] = float(m.group(4))
    m = re.search(r"q4_chunk_detail:.*attn_recr_core_ms=([0-9.]+) attn_full_scores_ms=([0-9.]+)", out)
    if m:
        res["attn_recr_core_ms"] = float(m.group(1))
        res["attn_full_scores_ms"] = float(m.group(2))
    calls = []
    for line in out.splitlines():
        if line.startswith("fullattn_npu: call="):
            d = dict(re.findall(r"(\w+)=([^ ]+)", line))
            calls.append(d)
    res["fa_calls"] = calls
    return res


def run_one(tag, binary, extra=""):
    pb.wait_cool(41.5, 600)
    cmd = (f"cd /data/local/tmp && env Q4_THREADS=4 Q4_ACCEL=off Q4_PREFILL_BATCH=1024 "
           f"Q4_PROFILE=0 Q4_PPL=1 Q4_KV=q8_0 Q4_CHUNK_PROFILE=1 "
           f"Q4_PREFILL_BATCHED_QKV=1 Q4_PREFILL_BATCHED_HC=1 "
           f"Q4_PREFILL_BATCHED_PLE=1 Q4_PREFILL_BATCHED_ATTN=1 "
           f"Q4_PREFILL_LAST_LOGITS=1 {extra} {binary} {M1} {M2} PPL {TEXT} /tmp/attn_fa_out 1024")
    sampler = pb.Sampler()
    t0 = time.time()
    p = subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True,
                       timeout=900, env=ENV)
    wall = time.time() - t0
    meta = sampler.summary()
    out = p.stdout + p.stderr
    logp = "bench/attn_fa_b1024_%s.log" % tag
    with open(logp, "w", encoding="utf-8", newline="\n") as f:
        f.write(out)
    res = {"tag": tag, "binary": binary, "extra": extra, "rc": p.returncode,
           "wall_s": round(wall, 2)}
    res.update(meta)
    res.update(parse(out))
    with open("bench/attn_fa_b1024_%s.json" % tag, "w") as f:
        json.dump(res, f, indent=2)
    print("RESULT", json.dumps(res, sort_keys=True), flush=True)
    return res


if __name__ == "__main__":
    subprocess.run(ADB + ["shell", "sh %s/stop.sh" % QQ], capture_output=True, env=ENV)
    pairs = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    for i in range(1, pairs + 1):
        run_one("base_r%d" % i, BASE)
        run_one("cand_r%d" % i, CAND, "Q4_FULL_ATTN_NPU=1")
    print("DONE", flush=True)
