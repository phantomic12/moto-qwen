#!/usr/bin/env python3
"""Step 29 short-context KV ladder: 256-token prompt, 220 greedy tokens.

Runs qwen4_stack_16k on the phone for f32, q8_0, q4_0, mix_ends, mix_even,
compares generated IDs with the saved llama.cpp greedy run, and samples
MemAvailable and process RSS/VmHWM while the engine runs.
"""
import os, re, subprocess, time, json, sys

SER = "192.168.1.147:5555"
ADB = ["adb", "-s", SER]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")
QQ = "/data/local/tmp/qwen4chat"
M1 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
M2 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
BIN = QQ + "/bin/qwen4_stack_16k"
PROMPT = QQ + "/quality_prompt256.bin"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LLAMA = [int(x) for x in open(os.path.join(ROOT, "bench", "step29_llama_ids.txt")).read().split()]
SETTINGS = [("f32", "f32"), ("q8_0", "q8_0"), ("q4_0", "q4_0"), ("mix_ends", "mix_ends"), ("mix_even", "mix_even")]

def adb_shell(cmd, timeout=30):
    p = subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True, timeout=timeout, env=ENV)
    return p.returncode, p.stdout + p.stderr

def sample():
    rc, out = adb_shell("grep MemAvailable /proc/meminfo; pid=$(pidof qwen4_stack_16k | awk '{print $1}'); if [ -n \"$pid\" ]; then grep -E 'VmRSS|VmHWM' /proc/$pid/status; fi")
    ma = None
    rss = hwm = None
    for line in out.splitlines():
        m = re.search(r"MemAvailable:\s+(\d+)", line)
        if m: ma = int(m.group(1))
        m = re.search(r"VmRSS:\s+(\d+)", line)
        if m: rss = int(m.group(1))
        m = re.search(r"VmHWM:\s+(\d+)", line)
        if m: hwm = int(m.group(1))
    return ma, rss, hwm

def run_one(label, kv):
    outfile = QQ + "/step29_short_%s_ids.txt" % label
    adb_shell("rm -f " + outfile)
    base = ("cd /data/local/tmp && Q4_THREADS=4 Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64 "
            "Q4_PREFILL_BATCH=1024 Q4_PROFILE=0 Q4_GREEDY=1 Q4_KV=%s " % kv)
    cmd = base + BIN + " " + M1 + " " + M2 + " GEN " + PROMPT + " " + outfile + " 220"
    p = subprocess.Popen(ADB + ["shell", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV)
    min_ma = None; max_rss = 0; max_hwm = 0; samples = 0
    t0 = time.time()
    while p.poll() is None:
        ma, rss, hwm = sample()
        if ma is not None:
            min_ma = ma if min_ma is None else min(min_ma, ma)
        if rss: max_rss = max(max_rss, rss)
        if hwm: max_hwm = max(max_hwm, hwm)
        samples += 1
        if time.time() - t0 > 900:
            p.kill(); break
        time.sleep(1.0)
    out, _ = p.communicate()
    rc = p.returncode
    rco, ids_txt = adb_shell("cat " + outfile)
    gen = [int(x) for x in ids_txt.split()]
    prefix = 0
    while prefix < min(len(gen), len(LLAMA)) and gen[prefix] == LLAMA[prefix]:
        prefix += 1
    res = {
        "label": label, "q4_kv": kv, "rc": rc,
        "prompt_tokens": 256, "max_new": 220,
        "generated": len(gen), "match_prefix": prefix,
        "first_diff_index": prefix if prefix < len(LLAMA) else None,
        "llama_at_diff": LLAMA[prefix] if prefix < len(LLAMA) else None,
        "engine_at_diff": gen[prefix] if prefix < len(gen) else None,
        "samples": samples,
        "min_mem_available_kb": min_ma,
        "max_vmrss_kb": max_rss,
        "max_vmhwm_kb": max_hwm,
        "elapsed_s": round(time.time() - t0, 1),
        "ids_head": gen[:20],
        "ids": gen,
        "output_tail": "\n".join(out.splitlines()[-15:]),
    }
    print(json.dumps({k: v for k, v in res.items() if k not in ("ids", "output_tail")}, ensure_ascii=False), flush=True)
    return res

def main():
    results = []
    for label, kv in SETTINGS:
        results.append(run_one(label, kv))
    outp = os.path.join(ROOT, "bench", "step29_short_ladder.json")
    with open(outp, "w") as f: json.dump(results, f, indent=2)
    print("wrote", outp)

if __name__ == "__main__":
    main()
