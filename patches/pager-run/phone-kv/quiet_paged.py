#!/usr/bin/env python3
"""Quiet phone runner for the paged-KV + compact indexer + top-K tests.

Usage: quiet_paged.py NAME CACHE POLICY THREADS TOKENS CTX PROMPT KV EXTRA [TEMP_MAX] [SETTLE]
Waits for load1 < 1.0 and CPU <= TEMP_MAX, settles, runs prep + drop caches,
clears logcat, runs run_paged.sh, and records wall time, kills, and memory.
"""
import subprocess
import sys
import time
import re

ADB = ["/home/yoav/platform-tools/adb", "-s", "ZY22JH55BV"]
ROOT = "/data/local/tmp/qwen4"
STATE = "/tmp/phonekv/quiet_state.log"


def sh(cmd, timeout=60):
    p = subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True, timeout=timeout)
    return p.stdout, p.stderr, p.returncode


def get_state():
    out, _, _ = sh("cat /proc/loadavg; dumpsys thermalservice 2>/dev/null | grep -E 'mName=CPU[0-9]'")
    m = re.search(r"^([0-9.]+) ([0-9.]+) ([0-9.]+)", out, re.M)
    load1 = float(m.group(1)) if m else None
    temps = [float(x) for x in re.findall(r"mValue=([0-9.]+),.*mName=CPU[0-9]", out)]
    return load1, (max(temps) if temps else -1.0)


def wait_quiet(temp_max, timeout=600):
    t0 = time.time()
    while True:
        load1, maxt = get_state()
        if load1 is not None and load1 < 1.0 and maxt >= 0 and maxt <= temp_max:
            return load1, maxt, time.time() - t0
        if time.time() - t0 > timeout:
            return load1, maxt, time.time() - t0
        time.sleep(5)


def kills():
    out, _, _ = sh("logcat -d -b all 2>/dev/null | grep 'lowmemorykiller: Kill' | grep -v 'service requested'")
    return len([x for x in out.splitlines() if "lowmemorykiller: Kill" in x])


def mem_fields():
    out, _, _ = sh("grep -E 'MemFree|MemAvailable|SwapFree|SwapTotal' /proc/meminfo")
    vals = {}
    for line in out.splitlines():
        p = line.split()
        if len(p) >= 2:
            vals[p[0].rstrip(":")] = int(p[1])
    return vals


def main():
    name, cache, policy, threads, tokens, ctx, prompt, kv, extra = sys.argv[1:10]
    temp_max = float(sys.argv[10]) if len(sys.argv) > 10 else 47.0
    settle = int(sys.argv[11]) if len(sys.argv) > 11 else 5
    load1, maxt, waited = wait_quiet(temp_max)
    time.sleep(settle)
    load1b, maxtb = get_state()
    sh("logcat -c")
    sh("sh /data/local/tmp/qwen4/prep.sh")
    _, err, rc = sh("sh /data/local/tmp/qwen4/drop.sh")
    if rc != 0:
        print(f"{name}: DROP_CACHES FAILED rc={rc} err={err}", flush=True)
    pre = mem_fields()
    t0 = time.time()
    out, err, rc = sh(
        f"sh /data/local/tmp/qwen4/runs/phonekv/run_paged.sh '{name}' '{cache}' '{policy}' "
        f"'{threads}' '{tokens}' '{ctx}' '{prompt}' '{kv}' '{extra}'",
        timeout=14400,
    )
    elapsed = time.time() - t0
    post = mem_fields()
    post_load, post_temp = get_state()
    k = kills()
    exitcode = "?"
    so, _, _ = sh(f"cat {ROOT}/runs/phonekv/{name}.exit 2>/dev/null")
    if so.strip():
        exitcode = so.strip()
    state = (
        f"run={name} ctx={ctx} tokens={tokens} kv={kv} prompt={prompt} policy={policy} "
        f"pre_load1={load1:.2f} settle_load1={load1b:.2f} pre_temp={maxt:.1f} "
        f"settle_temp={maxtb:.1f} waited={waited:.0f}s wall={elapsed:.1f}s "
        f"post_load1={post_load} post_temp={post_temp:.1f} kills={k} exit={exitcode} "
        f"preFree={pre.get('MemFree')} preAvail={pre.get('MemAvailable')} preSwapFree={pre.get('SwapFree')} "
        f"postFree={post.get('MemFree')} postAvail={post.get('MemAvailable')} postSwapFree={post.get('SwapFree')} "
        f"shell_rc={rc} extra={extra}"
    )
    with open(STATE, "a") as f:
        f.write(state + "\n")
    print(state, flush=True)


if __name__ == "__main__":
    main()
