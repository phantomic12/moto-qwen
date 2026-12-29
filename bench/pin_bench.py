#!/usr/bin/env python3
"""Run chunk profiles with an optional taskset CPU mask (pin experiment)."""
import json, os, re, statistics, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pref_kernel_bench as pb

SERIAL = os.environ.get("Q4_ADB_SERIAL", "ZY22JH55BV")
ADB = ["adb", "-s", SERIAL]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")
QQ = "/data/local/tmp/qwen4chat"
M1 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
M2 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
TEXT = QQ + "/step29_ppl_text_4k.txt"


def run_one(tag, binary, pin=None, threads=4, flags=None, cool=True):
    if cool:
        pb.wait_cool(48.0, 600)
    flags = flags or {}
    envs = " ".join("%s=%s" % (k, v) for k, v in flags.items())
    pref = ("taskset %s " % pin) if pin else ""
    cmd = (f"cd /data/local/tmp && {pref}env Q4_THREADS={threads} Q4_ACCEL=off "
           f"Q4_PREFILL_BATCH=1024 Q4_PROFILE=1 Q4_PPL=1 Q4_KV=q8_0 "
           f"Q4_CHUNK_PROFILE=1 Q4_PREFILL_LAST_LOGITS=1 {envs} {binary} "
           f"{M1} {M2} PPL {TEXT} /tmp/pref_kern_out 1024")
    sampler = pb.Sampler()
    t0 = time.time()
    p = subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True,
                       timeout=900, env=ENV)
    wall = time.time() - t0
    meta = sampler.summary()
    out = p.stdout + p.stderr
    with open("bench/pin_%s.log" % tag, "w", encoding="utf-8", newline="\n") as f:
        f.write(out)
    res = {"tag": tag, "pin": pin or "none", "threads": threads,
           "rc": p.returncode, "wall_s": round(wall, 2)}
    res.update(meta)
    res.update(pb.parse_log(out))
    with open("bench/pin_%s.json" % tag, "w") as f:
        json.dump(res, f, indent=2)
    print("RESULT", json.dumps(res, sort_keys=True), flush=True)
    return res


if __name__ == "__main__":
    order = sys.argv[1:] or ["none", "3-6"]
    binary = "/data/local/tmp/qwen4_stack_16k_cache"
    subprocess.run(ADB + ["shell", "sh %s/stop.sh" % QQ], capture_output=True, env=ENV)
    results = []
    for tag in order:
        pin = None if tag == "none" else tag
        threads = int(os.environ.get("Q4_BENCH_THREADS", "4"))
        results.append(run_one(tag, binary, pin=pin, threads=threads))
    print("DONE", flush=True)
