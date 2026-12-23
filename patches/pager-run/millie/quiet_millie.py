#!/usr/bin/env python3
"""Quiet repeat runner for plain llama-cli Millie tests.

Usage: quiet_millie.py NAME CTX TOKENS PROMPT KV [N_REPEATS] [TEMP_MAX] [SETTLE] [EXTRA] [QUALITY]
Waits until 1-min load < 1.0 and max CPU thermal <= TEMP_MAX, settles SETTLE
seconds, drops caches, clears logcat, runs millie_run.sh (or quality_run.sh),
records state and kills.
"""
import os, subprocess, sys, time, re

DEV = os.environ.get("ADB_DEVICE", "192.168.1.147:5555")
ADB = [os.environ.get("ADB", "adb"), "-s", DEV]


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
        if load1 is not None and load1 < 1.0 and 0 <= maxt <= temp_max:
            return load1, maxt, time.time() - t0
        if time.time() - t0 > timeout:
            return load1, maxt, time.time() - t0
        time.sleep(5)


def kills():
    out, _, _ = sh("logcat -d -b all 2>/dev/null | grep -iE 'lowmemorykiller: Kill|Killing.*to free'")
    n = 0
    for line in out.splitlines():
        low = line.lower()
        if "adbd" in low or "service requested" in low or "grep" in low or "shell" in low:
            continue
        if "lowmemorykiller" in low or "killing" in low:
            n += 1
    return n


def mem_fields():
    out, _, _ = sh("grep -E 'MemFree|MemAvailable|SwapFree|SwapTotal' /proc/meminfo")
    vals = {}
    for line in out.splitlines():
        p = line.split()
        if len(p) >= 2:
            vals[p[0].rstrip(":")] = int(p[1])
    return vals


def main():
    name, ctx, tokens, prompt, kv = sys.argv[1:6]
    nrep = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    temp_max = float(sys.argv[7]) if len(sys.argv) > 7 else 47.0
    settle = int(sys.argv[8]) if len(sys.argv) > 8 else 5
    extra = sys.argv[9] if len(sys.argv) > 9 else ""
    mode = sys.argv[10] if len(sys.argv) > 10 else ""
    quality = mode in ("quality", "turns")
    for r in range(1, nrep + 1):
        rn = f"{name}_r{r}"
        load1, maxt, waited = wait_quiet(temp_max)
        time.sleep(settle)
        load1b, maxtb = get_state()
        sh("logcat -c")
        _, err, rc = sh("sh /data/local/tmp/qwen4/drop.sh")
        if rc != 0:
            print(f"{rn}: DROP_CACHES FAILED rc={rc} err={err}", flush=True)
        pre = mem_fields()
        t0 = time.time()
        if mode == "turns":
            cmd = f"sh /data/local/tmp/qwen4/quality_turns.sh '{rn}' 4"
        elif quality:
            cmd = f"sh /data/local/tmp/qwen4/quality_run.sh '{rn}' '{tokens}' '{ctx}' '{prompt}' 4 '{extra}'"
        else:
            cmd = f"sh /data/local/tmp/qwen4/millie_run.sh '{rn}' '{tokens}' '{ctx}' '{prompt}' '{kv}' 4 '{extra}'"
        out, err, rc = sh(cmd, timeout=28800)
        elapsed = time.time() - t0
        post = mem_fields()
        post_load, post_temp = get_state()
        k = kills()
        exitcode = "?"
        so, _, _ = sh(f"cat /data/local/tmp/qwen4/runs/{rn}.exit 2>/dev/null")
        if so.strip():
            exitcode = so.strip()
        state = (f"run={rn} ctx={ctx} kv={kv} prompt={prompt} tokens={tokens} quality={mode!r} "
                 f"pre_load1={load1:.2f} settle_load1={load1b:.2f} pre_temp={maxt:.1f} "
                 f"settle_temp={maxtb:.1f} waited={waited:.0f}s wall={elapsed:.1f}s "
                 f"post_load1={post_load} post_temp={post_temp:.1f} kills={k} exit={exitcode} "
                 f"preFree={pre.get('MemFree')} preAvail={pre.get('MemAvailable')} preSwapFree={pre.get('SwapFree')} "
                 f"postFree={post.get('MemFree')} postAvail={post.get('MemAvailable')} postSwapFree={post.get('SwapFree')}")
        with open("/tmp/quiet-millie.state", "a") as f:
            f.write(state + "\n")
        print(state, flush=True)


if __name__ == "__main__":
    main()
