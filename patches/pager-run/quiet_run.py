#!/usr/bin/env python3
"""Quiet repeat runner for the Qwen4 phone pager on Fedora -> adb phone.

Usage: quiet_run.py NAME CACHE POLICY THREADS N_REPEATS TOKENS EXTRA [TEMP_MAX]
Waits until 1-min load < 1.0 and max CPU thermal <= TEMP_MAX, drops caches as
root via drop.sh, clears logcat, runs run_one.sh, records pre/post load+temp
and lowmemorykiller kill count in runs/<name>.state.
"""
import subprocess, sys, time, re

ADB = ["/home/user/platform-tools/adb", "-s", "PHONE_SERIAL"]

def sh(cmd, timeout=60):
    p = subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True, timeout=timeout)
    return p.stdout, p.stderr, p.returncode

def get_state():
    out, _, _ = sh("cat /proc/loadavg; dumpsys thermalservice 2>/dev/null | grep -E 'mName=CPU[0-9]'")
    load1 = None
    m = re.search(r"^([0-9.]+) ([0-9.]+) ([0-9.]+)", out, re.M)
    if m:
        load1 = float(m.group(1))
    temps = [float(x) for x in re.findall(r"mValue=([0-9.]+),.*mName=CPU[0-9]", out)]
    maxt = max(temps) if temps else -1.0
    return load1, maxt

def wait_quiet(temp_max, timeout=240):
    t0 = time.time()
    while True:
        load1, maxt = get_state()
        if load1 is not None and load1 < 1.0 and maxt >= 0 and maxt <= temp_max:
            return load1, maxt, time.time() - t0
        if time.time() - t0 > timeout:
            return load1, maxt, time.time() - t0
        time.sleep(5)

def kills():
    out, _, _ = sh("logcat -d -b all 2>/dev/null | grep -iE 'lowmemorykiller|Killing.*to free'")
    n = 0
    for line in out.splitlines():
        low = line.lower()
        if 'adbd' in low or 'service requested' in low or 'grep' in low or 'shell' in low:
            continue
        if 'lowmemorykiller' in low or 'killing' in low:
            n += 1
    return n

def main():
    name, cache, policy, threads, nrep, tokens, extra = sys.argv[1:8]
    temp_max = float(sys.argv[8]) if len(sys.argv) > 8 else 47.0
    start = int(sys.argv[9]) if len(sys.argv) > 9 else 1
    nrep = int(nrep); threads = int(threads); tokens = int(tokens)
    for r in range(start, start + nrep):
        rn = f"{name}_r{r}"
        load1, maxt, waited = wait_quiet(temp_max)
        sh("logcat -c")
        _, err, rc = sh("sh /data/local/tmp/qwen4/drop.sh")
        if rc != 0:
            print(f"{rn}: DROP_CACHES FAILED rc={rc} err={err}", flush=True)
        pre_ma, _, _ = sh("grep MemAvailable /proc/meminfo")
        out, err, rc = sh(
            f"sh /data/local/tmp/qwen4/run_one.sh '{rn}' '{cache}' '{policy}' '{tokens}' '' '{extra}' '{threads}'",
            timeout=600)
        post_load, post_temp = get_state()
        k = kills()
        exitcode = "?"
        so, _, _ = sh(f"cat /data/local/tmp/qwen4/runs/{rn}.exit 2>/dev/null")
        if so.strip():
            exitcode = so.strip()
        state = f"run={rn} pre_load1={load1:.2f} pre_temp={maxt:.1f} waited={waited:.0f}s post_load1={post_load} post_temp={post_temp:.1f} kills={k} exit={exitcode} {pre_ma.strip()}"
        with open(f"/tmp/quiet-{name}.state", "a") as f:
            f.write(state + "\n")
        print(state, flush=True)

if __name__ == "__main__":
    main()
