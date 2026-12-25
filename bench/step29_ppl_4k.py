#!/usr/bin/env python3
"""Step 29 ~4k-context PPL gate on the phone for f32, q8_0 and q4_0 KV.

Text: tools/qwen4_quality_text.txt repeated twice separated by newline
(4083 llama tokens). Scores the first 4,000 tokens: targets 1..4000, context
positions 0..3999, in 1024/1024/1024/928 prefill chunks. Each chunk prints a
ppl_result; this script sums count and sum_nll across the four chunks.
Compares each engine PPL with llama.cpp at the same 4,000-token window under
the +2.0% rule when bench/step29_llama_ppl_4k_result.txt is present.
"""
import os, re, subprocess, time, json, sys, math

SER = "192.168.1.147:5555"
ADB = ["adb", "-s", SER]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")
QQ = "/data/local/tmp/qwen4chat"
M1 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
M2 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
BIN = QQ + "/bin/qwen4_stack_16k"
TEXT = QQ + "/step29_ppl_text_4k.txt"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETTINGS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["f32", "q8_0", "q4_0"]
LLAMA_PATH = os.path.join(ROOT, "bench", "step29_llama_ppl4k_result.txt")
LLAMA_PPL = None

def adb_shell(cmd, timeout=30):
    p = subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True, timeout=timeout, env=ENV)
    return p.returncode, p.stdout + p.stderr

def sample():
    rc, out = adb_shell("grep MemAvailable /proc/meminfo; pid=$(pidof qwen4_stack_16k | awk '{print $1}'); if [ -n \"$pid\" ]; then grep -E 'VmRSS|VmHWM' /proc/$pid/status; fi")
    ma = rss = hwm = None
    for line in out.splitlines():
        m = re.search(r"MemAvailable:\s+(\d+)", line)
        if m: ma = int(m.group(1))
        m = re.search(r"VmRSS:\s+(\d+)", line)
        if m: rss = int(m.group(1))
        m = re.search(r"VmHWM:\s+(\d+)", line)
        if m: hwm = int(m.group(1))
    return ma, rss, hwm

def parse_llama():
    global LLAMA_PPL
    if not os.path.exists(LLAMA_PATH):
        return
    txt = open(LLAMA_PATH).read()
    m = re.search(r"count=(\d+) sum_nll=([0-9.eE+-]+) nll_per_token=([0-9.eE+-]+) ppl=([0-9.eE+-]+)", txt)
    if m:
        LLAMA_PPL = float(m.group(4))

def run_one(label, kv):
    base = ("cd /data/local/tmp && Q4_THREADS=4 Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64 "
            "Q4_PREFILL_BATCH=1024 Q4_PROFILE=0 Q4_PPL=1 Q4_KV=%s " % kv)
    cmd = base + BIN + " " + M1 + " " + M2 + " PPL " + TEXT + " /tmp/step29_ppl_out 4000"
    p = subprocess.Popen(ADB + ["shell", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=ENV)
    min_ma = None; max_rss = 0; max_hwm = 0; samples = 0
    t0 = time.time()
    while p.poll() is None:
        ma, rss, hwm = sample()
        if ma is not None: min_ma = ma if min_ma is None else min(min_ma, ma)
        if rss: max_rss = max(max_rss, rss)
        if hwm: max_hwm = max(max_hwm, hwm)
        samples += 1
        if time.time() - t0 > 3000:
            p.kill(); break
        time.sleep(2.0)
    out, _ = p.communicate()
    rc = p.returncode
    chunks = []
    for m in re.finditer(r"ppl_result: count=(\d+) sum_nll=([0-9.eE+-]+) nll_per_token=([0-9.eE+-]+) ppl=([0-9.eE+-]+)", out):
        chunks.append({"count": int(m.group(1)), "sum_nll": float(m.group(2)), "ppl": float(m.group(4))})
    count = sum(c["count"] for c in chunks)
    sum_nll = sum(c["sum_nll"] for c in chunks)
    res = {
        "label": label, "q4_kv": kv, "rc": rc, "chunks": chunks,
        "count": count, "sum_nll": sum_nll,
        "nll_per_token": (sum_nll / count) if count else None,
        "ppl": math.exp(sum_nll / count) if count else None,
        "samples": samples,
        "min_mem_available_kb": min_ma,
        "max_vmrss_kb": max_rss,
        "max_vmhwm_kb": max_hwm,
        "elapsed_s": round(time.time() - t0, 1),
        "output_tail": "\n".join(out.splitlines()[-15:]),
    }
    if LLAMA_PPL and res["ppl"] is not None:
        pct = (res["ppl"] / LLAMA_PPL - 1.0) * 100.0
        res["above_llama_pct"] = pct
        res["pass"] = pct <= 2.0
    print(json.dumps({k: v for k, v in res.items() if k != "output_tail"}, ensure_ascii=False), flush=True)
    return res

def main():
    parse_llama()
    results = []
    for label in SETTINGS:
        kv = "f32c" if label == "f32" else label
        results.append(run_one(label, kv))
    outp = os.path.join(ROOT, "bench", "step29_ppl_4k.json")
    with open(outp, "w") as f: json.dump({"llama_ppl": LLAMA_PPL, "runs": results}, f, indent=2)
    print("wrote", outp)

if __name__ == "__main__":
    main()
