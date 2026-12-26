#!/usr/bin/env python3
"""Run cooled 8-turn sessions for decode expert read flags (eio task)."""
import os, re, subprocess, sys, time, json, csv

SERIAL = "192.168.1.147:5555"
ADB = ["adb", "-s", SERIAL]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")
QQ = "/data/local/tmp/qwen4chat"
BIN = "/data/local/tmp/qwen4_stack_eio_test"
LOG = QQ + "/qwen4-chat.log"

CONFIGS = [
    ("off", {}),
    ("coalesce", {"Q4_EXPERT_COALESCE": "1"}),
    ("prefetch", {"Q4_EXPERT_PREFETCH": "1"}),
    ("both", {"Q4_EXPERT_COALESCE": "1", "Q4_EXPERT_PREFETCH": "1"}),
]

def adb_shell(cmd, timeout=120):
    p = subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True,
                       timeout=timeout, env=ENV)
    return p.returncode, (p.stdout + p.stderr)

def max_cpu_temp():
    rc, out = adb_shell("dumpsys thermalservice | grep -E 'mName=CPU[0-7]'", timeout=30)
    vals = [float(x) for x in re.findall(r"mValue=([0-9.]+)", out)]
    return max(vals) if vals else -1.0

def wait_cool(limit=41.5, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        t = max_cpu_temp()
        if 0 < t <= limit:
            print("cooled %.1fC after %.0fs" % (t, time.time() - t0), flush=True)
            return t
        print("waiting cool: %.1fC" % t, flush=True)
        time.sleep(10)
    return max_cpu_temp()

def stop_server():
    adb_shell("sh %s/stop.sh" % QQ, timeout=60)

def run_one(tag, flags):
    outbase = "bench/agent_128k_batched_t4_eio_%s" % tag
    print("=== %s start temp %.1fC ===" % (tag, max_cpu_temp()), flush=True)
    stop_server()
    kvdir = QQ + "/kv_eio_" + tag
    adb_shell("rm -rf %s" % kvdir, timeout=60)
    envs = " ".join("%s=%s" % (k, v) for k, v in flags.items())
    cmd = ("cd %s && env LLAMA_CTX=16384 Q4_KV=q8_0 Q4_ACCEL=off Q4_THREADS=4 "
           "Q4_PREFILL_BATCH=1024 Q4_KV_DIR=%s QWEN4_CHAT_BLOOD=%s %s sh start.sh"
           % (QQ, kvdir, BIN, envs))
    rc, out = adb_shell(cmd, timeout=120)
    print("start rc=%d %s" % (rc, out.strip()), flush=True)
    adb_shell("curl -s http://127.0.0.1:8090/healthz", timeout=30)
    subprocess.run(ADB + ["forward", "tcp:18090", "tcp:8090"], capture_output=True, env=ENV)
    t_start = time.time()
    p = subprocess.run(["python", "bench/agent_http.py", "--url", "http://127.0.0.1:18090/chat",
                        "--turns", "8", "--max-tokens", "24", "--log", LOG,
                        "--out", outbase + ".csv", "--json", outbase + ".json"],
                       capture_output=True, text=True, timeout=900, env=ENV)
    with open(outbase + ".log", "w", encoding="utf-8", newline="\n") as f:
        f.write(p.stdout)
        f.write(p.stderr)
    print(p.stdout, flush=True)
    # collect server log
    rc, slog = adb_shell("cat %s" % LOG, timeout=60)
    with open("bench/eio_%s_server.log" % tag, "w", encoding="utf-8", newline="\n") as f:
        f.write(slog)
    # summarize csv
    rows = []
    with open(outbase + ".csv", newline="") as f:
        rows = list(csv.DictReader(f))
    pre = sum(float(r["prefill_s"]) for r in rows)
    dec = sum(float(r["decode_s"]) for r in rows)
    tot = sum(float(r["total_s"]) for r in rows)
    toks = sum(int(r["reply_tokens"]) for r in rows)
    print("SUMMARY %s rows=%d tokens=%d prefill=%.2f decode=%.2f total=%.2f endtemp=%.1fC" %
          (tag, len(rows), toks, pre, dec, tot, max_cpu_temp()), flush=True)
    eio = [l for l in slog.splitlines() if l.startswith("decode_expert_io")]
    for l in eio:
        print("  " + l, flush=True)
    stop_server()

def main():
    tags = sys.argv[1:] or [c[0] for c in CONFIGS]
    for tag, flags in CONFIGS:
        if tag not in tags:
            continue
        wait_cool(41.5, 180)
        run_one(tag, flags)
    print("ALL DONE", flush=True)

if __name__ == "__main__":
    main()
