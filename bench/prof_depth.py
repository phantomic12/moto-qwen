#!/usr/bin/env python3
"""Profile a ~500-token suffix prefill after a fully reused base cache at 2k/4k/8k.

Runs a temporary profiled server on production :8090 (stop production first) and
saves the chunk profile lines. The base cache must match fixed_overhead.py's
make_prompt(depth - 24) token stream.
"""
import json, os, re, subprocess, sys, time, urllib.request

ADB = ["adb", "-s", os.environ.get("Q4_ADB_SERIAL", "192.168.1.147:5555")]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")
URL = "http://127.0.0.1:18090"
M1 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
M2 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
BASES = {
    2000: "/data/local/tmp/q4android/kv_2k_save/f87d12b89f962636.kv",
    4000: "/data/local/tmp/q4android/keep_4000.kv",
    8000: "/data/local/tmp/q4android/kv_final_backup/3a7ae7adba917236.kv",
}
SYS = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
MID = "<|im_end|>\n<|im_start|>assistant\n<think></think>\n"

def make_prompt(words):
    return SYS + " ".join(["the"] * words) + MID

def adb_shell(cmd, timeout=60):
    return subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True,
                          timeout=timeout, env=ENV)

def stop_servers():
    adb_shell("sh /data/local/tmp/qwen4chat/stop.sh >/dev/null 2>&1 || true; "
              "killall qwen4-chat-server qwen4_stack_16k_cache 2>/dev/null || true")
    time.sleep(2)

def health():
    try:
        with urllib.request.urlopen(URL + "/healthz", timeout=5) as r:
            return "ok" in r.read().decode()
    except Exception:
        return False

def post(prompt, max_tokens=1):
    data = json.dumps({"prompt": prompt, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(URL + "/chat", data=data,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        raw = resp.read().decode()
    return json.loads(raw), time.perf_counter() - t0

def run_depth(depth):
    kdir = "/data/local/tmp/q4android/kv_prof"
    log = f"/data/local/tmp/q4android/prof_depth_{depth}.log"
    stop_servers()
    r = adb_shell(f"rm -rf {kdir}; mkdir -p {kdir}; cp '{BASES[depth]}' {kdir}/base.kv")
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    envs = ("Q4_ACCEL=off Q4_QKV_NPU=0 Q4_ATTN_NPU=0 Q4_FFN_NPU=0 Q4_MOE_NPU=0 "
            "Q4_FULL_ATTN_NPU=0 Q4_KV=q8_0 Q4_PREFILL_BATCH=1024 Q4_GPU_TB=4 "
            "Q4_GPU_LWS=64 LLAMA_CTX=16384 Q4_PROFILE=1 Q4_CHUNK_PROFILE=1 "
            f"Q4_KV_DIR={kdir} Q4_KV_SAVE=0")
    bin_name = os.environ.get("Q4_BIN_NAME")
    bin_path = (f"/data/local/tmp/q4android/{bin_name}" if bin_name
                else "/data/local/tmp/qwen4_stack_16k_cache")
    cmd = (f"nohup env {envs} /data/local/tmp/qwen4chat/qwen4-chat-server "
           f"-listen 127.0.0.1:8090 -blood {bin_path} "
           f"-shard1 {M1} -shard2 {M2} > {log} 2>&1 < /dev/null &")
    r = adb_shell(cmd, timeout=15)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    for _ in range(40):
        if health():
            break
        time.sleep(1)
    else:
        raise RuntimeError("server health timeout")
    prompt = make_prompt(depth - 24) + " the" * 500
    resp, wall = post(prompt, 1)
    time.sleep(0.2)
    r = adb_shell(f"cat {log}", timeout=30)
    txt = r.stdout.replace("\r", "")
    local = f"bench/prof_depth_{depth}.log"
    with open(local, "w", encoding="utf-8") as f:
        f.write(txt)
    out = {"depth": depth, "wall_s": round(wall, 3), "response": resp,
           "chunk_profile": [], "chunk_section": [], "chunk_fa": [], "chunk_detail": [],
           "chunk_recr": [], "chunk_norm": [], "prefill_profile": []}
    for line in txt.splitlines():
        if line.startswith("q4_chunk_profile:"):
            out["chunk_profile"].append(line)
        elif line.startswith("q4_chunk_section:"):
            m = re.search(r"section=(\S+) ms=([0-9.]+)", line)
            if m: out["chunk_section"].append([m.group(1), float(m.group(2))])
        elif line.startswith("q4_chunk_fa:"):
            out["chunk_fa"].append(line)
        elif line.startswith("q4_chunk_detail:"):
            out["chunk_detail"].append(line)
        elif line.startswith("q4_chunk_recr:"):
            out["chunk_recr"].append(line)
        elif line.startswith("q4_chunk_norm:"):
            out["chunk_norm"].append(line)
        elif line.startswith("prefill_profile:"):
            out["prefill_profile"].append(line)
    with open(f"bench/prof_depth_{depth}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"DEPTH {depth} prompt_tokens={resp.get('prompt_tokens')} "
          f"prefill_ms={resp.get('prefill_ms')} wall={wall:.3f}")
    for line in out["chunk_section"]:
        print("  ", line)
    for line in out["chunk_fa"]:
        print("  ", line)
    for line in out["prefill_profile"]:
        print("  ", line)

if __name__ == "__main__":
    depths = [int(x) for x in (sys.argv[1:] or ["2000", "4000", "8000"])]
    try:
        for d in depths:
            run_depth(d)
    finally:
        stop_servers()
