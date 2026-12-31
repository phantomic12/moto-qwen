#!/usr/bin/env python3
"""Probe decode wall per token and CPU frequency at 8k context.

Starts a temporary server on :8090 with the 8k base cache and a debug binary
that logs decode_step_log lines (run_ms, gap_ms, per-cpu kHz). Runs either a
short suffix (~40 new tokens, cool) or a session-like suffix (500 new tokens,
about 38 s prefill) and then 24 decode tokens. Stops servers at the end.
"""
import json, os, re, subprocess, sys, time, urllib.request

ADB = ["adb", "-s", os.environ.get("Q4_ADB_SERIAL", "192.168.1.147:5555")]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")
URL = "http://127.0.0.1:18090"
M1 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
M2 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
BASE = "/data/local/tmp/q4android/kv_final_backup/3a7ae7adba917236.kv"
SYS = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
MID = "<|im_end|>\n<|im_start|>assistant\n<think></think>\n"

def make_prompt(words):
    return SYS + " ".join(["the"] * words) + MID

def adb_shell(cmd, timeout=60):
    return subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True,
                          timeout=timeout, env=ENV)

def stop_servers():
    adb_shell("sh /data/local/tmp/qwen4chat/stop.sh >/dev/null 2>&1 || true; "
              "killall qwen4-chat-server qwen4_stack_16k_cache qwen4_stack_dbg_dec 2>/dev/null || true")
    time.sleep(2)

def health():
    try:
        with urllib.request.urlopen(URL + "/healthz", timeout=5) as r:
            return "ok" in r.read().decode()
    except Exception:
        return False

def post(prompt, max_tokens=24):
    data = json.dumps({"prompt": prompt, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(URL + "/chat", data=data,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        raw = resp.read().decode()
    return json.loads(raw), time.perf_counter() - t0

def run(mode, new_words, bin_path, tag):
    kdir = "/data/local/tmp/q4android/kv_gap_probe"
    log = f"/data/local/tmp/q4android/decode_gap_{tag}.log"
    stop_servers()
    r = adb_shell(f"rm -rf {kdir}; mkdir -p {kdir}; cp '{BASE}' {kdir}/base.kv")
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    envs = ("Q4_ACCEL=off Q4_QKV_NPU=0 Q4_ATTN_NPU=0 Q4_FFN_NPU=0 Q4_MOE_NPU=0 "
            "Q4_FULL_ATTN_NPU=0 Q4_KV=q8_0 Q4_PREFILL_BATCH=1024 Q4_GPU_TB=4 "
            "Q4_GPU_LWS=64 LLAMA_CTX=16384 Q4_KV_DIR=" + kdir +
            " Q4_DECODE_STEP_LOG=1")
    cmd = (f"nohup env {envs} /data/local/tmp/qwen4chat/qwen4-chat-server "
           f"-listen 127.0.0.1:8090 -blood {bin_path} "
           f"-shard1 {M1} -shard2 {M2} > {log} 2>&1 < /dev/null &")
    r = adb_shell(cmd, timeout=15)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    for _ in range(60):
        if health():
            break
        time.sleep(1)
    else:
        raise RuntimeError("server health timeout")
    temp0 = adb_shell("cat /sys/class/power_supply/battery/temp 2>/dev/null || true").stdout.strip()
    maxf0 = adb_shell("for i in 0 3 7; do cat /sys/devices/system/cpu/cpu$i/cpufreq/scaling_max_freq; done").stdout.split()
    prompt = make_prompt(8000 - 24) + " the" * new_words
    resp, wall = post(prompt, 24)
    time.sleep(0.3)
    temp1 = adb_shell("cat /sys/class/power_supply/battery/temp 2>/dev/null || true").stdout.strip()
    maxf1 = adb_shell("for i in 0 3 7; do cat /sys/devices/system/cpu/cpu$i/cpufreq/scaling_max_freq; done").stdout.split()
    txt = adb_shell(f"cat {log}", timeout=30).stdout.replace("\r", "")
    local = f"bench/decode_gap_{tag}.log"
    with open(local, "w", encoding="utf-8") as f:
        f.write(txt)
    steps = []
    for line in txt.splitlines():
        if line.startswith("decode_step_log:"):
            m = re.search(r"run_ms=([0-9.]+) gap_ms=([0-9.]+) cpu_khz=([0-9,]+)", line)
            if m:
                steps.append({"run_ms": float(m.group(1)), "gap_ms": float(m.group(2)),
                              "cpu_khz": [int(x) for x in m.group(3).split(",")]})
    ms = float(resp.get("ms", 0)); first = float(resp.get("first_token_ms", 0))
    pre = float(resp.get("prefill_ms", 0)); rt = int(resp.get("tokens", 0))
    summary = {
        "tag": tag, "mode": mode, "new_words": new_words, "bin": bin_path,
        "wall_s": round(wall, 3), "prompt_tokens": resp.get("prompt_tokens"),
        "reply_tokens": rt, "prefill_ms": pre, "first_token_ms": first,
        "ms": ms, "decode_ms_per_token": round((ms - first) / rt, 3) if rt else 0,
        "battery_temp_c_before": temp0, "battery_temp_c_after": temp1,
        "scaling_max_khz_before": maxf0, "scaling_max_khz_after": maxf1,
        "steps": steps,
    }
    out = f"bench/decode_gap_{tag}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"TAG {tag} prompt={summary['prompt_tokens']} tok={rt} prefill_ms={pre:.3f} "
          f"first_ms={first:.3f} total_ms={ms:.3f} dec_ms_tok={summary['decode_ms_per_token']} "
          f"temp {temp0}->{temp1}")
    if steps:
        for name, idx in [("cpu0", 0), ("cpu1", 1), ("cpu2", 2), ("cpu3", 3),
                          ("cpu4", 4), ("cpu5", 5), ("cpu6", 6), ("cpu7", 7)]:
            vals = [s["cpu_khz"][idx] for s in steps]
            print(f"  {name}: first={vals[0]} last={vals[-1]} min={min(vals)} max={max(vals)}")
        print("  run_ms:", [s["run_ms"] for s in steps])
        print("  gap_ms:", [s["gap_ms"] for s in steps])
        print("  cpu3 all:", [s["cpu_khz"][3] for s in steps])
        print("  cpu7 all:", [s["cpu_khz"][7] for s in steps])
    return summary

if __name__ == "__main__":
    mode = sys.argv[1]
    new_words = 40 if mode == "short" else 500
    bin_path = sys.argv[2]
    tag = sys.argv[3]
    try:
        run(mode, new_words, bin_path, tag)
    finally:
        stop_servers()
