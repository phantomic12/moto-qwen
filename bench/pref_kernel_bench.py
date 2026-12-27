#!/usr/bin/env python3
"""Run cooled serving-chunk benchmarks with chunk profile and kernel rates."""
import json, os, re, statistics, subprocess, sys, threading, time

SERIAL = os.environ.get("Q4_ADB_SERIAL", "192.168.1.147:5555")
ADB = ["adb", "-s", SERIAL]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")
QQ = "/data/local/tmp/qwen4chat"
M1 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
M2 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
TEXT = QQ + "/step29_ppl_text_4k.txt"


def adb_shell(cmd, timeout=180):
    p = subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True,
                       timeout=timeout, env=ENV)
    return p.returncode, (p.stdout + p.stderr)


def temps_and_clock():
    rc, out = adb_shell("dumpsys thermalservice | grep -E 'mName=CPU[0-7]'", timeout=30)
    vals = [float(x) for x in re.findall(r"mValue=([0-9.]+)", out)]
    rc, co = adb_shell("for c in 3 4 5 6 7; do echo -n \"$c \"; "
                       "cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq "
                       "2>/dev/null || echo 0; done", timeout=20)
    clocks = []
    for line in co.splitlines():
        p = line.split()
        if len(p) == 2 and p[1].isdigit():
            clocks.append(int(p[1]) / 1000.0)
    return (max(vals) if vals else -1.0), (statistics.mean(clocks) if clocks else -1.0)


def wait_cool(limit=41.5, timeout=360):
    t0 = time.time()
    while time.time() - t0 < timeout:
        t, _ = temps_and_clock()
        if 0 < t <= limit:
            print("cooled %.1fC after %.0fs" % (t, time.time() - t0), flush=True)
            return t
        print("waiting cool: %.1fC" % t, flush=True)
        time.sleep(10)
    t, _ = temps_and_clock()
    return t


class Sampler:
    def __init__(self):
        self.stop = threading.Event()
        self.samples = []
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        while not self.stop.is_set():
            t, c = temps_and_clock()
            self.samples.append((time.time(), t, c))
            self.stop.wait(2.0)

    def summary(self):
        self.stop.set()
        ts = [s[1] for s in self.samples if s[1] > 0]
        cs = [s[2] for s in self.samples if s[2] > 0]
        return {
            "start_temp_c": round(ts[0], 1) if ts else -1.0,
            "peak_temp_c": round(max(ts), 1) if ts else -1.0,
            "avg_temp_c": round(statistics.mean(ts), 1) if ts else -1.0,
            "avg_big_mhz": round(statistics.mean(cs), 1) if cs else -1.0,
            "samples": len(self.samples),
        }


def parse_log(out):
    res = {}
    m = re.search(r"q4_chunk_profile: B=(\d+) total_ms=([0-9.]+)", out)
    if m:
        res["B"] = int(m.group(1))
        res["total_ms"] = float(m.group(2))
    for sec in re.findall(r"q4_chunk_section: section=(\S+) ms=([0-9.]+)", out):
        res.setdefault("sections_ms", {})[sec[0]] = float(sec[1])
    kernels = []
    for line in out.splitlines():
        if line.startswith("q4_kernel_prof:"):
            d = {}
            for k, v in re.findall(r"(\w+)=([^ ]+)", line[len("q4_kernel_prof:"):]):
                d[k] = v
            kernels.append(d)
    res["kernels"] = kernels
    m = re.search(r"ppl_result: count=(\d+) sum_nll=([0-9.eE+-]+)", out)
    if m:
        res["ppl_count"] = int(m.group(1))
        res["ppl_sum_nll"] = float(m.group(2))
    return res


def run_one(tag, binary, flags=None, cool=True, limit=41.5):
    if cool:
        wait_cool(limit)
    flags = flags or {}
    envs = " ".join("%s=%s" % (k, v) for k, v in flags.items())
    cmd = ("cd /data/local/tmp && env Q4_THREADS=4 Q4_ACCEL=off Q4_PREFILL_BATCH=1024 "
           "Q4_PROFILE=0 Q4_PPL=1 Q4_KV=q8_0 Q4_CHUNK_PROFILE=1 "
           "Q4_PREFILL_BATCHED_QKV=1 Q4_PREFILL_BATCHED_HC=1 "
           "Q4_PREFILL_BATCHED_PLE=1 Q4_PREFILL_BATCHED_ATTN=1 "
           "Q4_PREFILL_LAST_LOGITS=1 %s %s %s %s PPL %s /tmp/pref_kern_out 1024"
           % (envs, binary, M1, M2, TEXT))
    sampler = Sampler()
    t0 = time.time()
    p = subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True,
                       timeout=900, env=ENV)
    wall = time.time() - t0
    meta = sampler.summary()
    out = p.stdout + p.stderr
    logp = "bench/pref_kernel_%s.log" % tag
    with open(logp, "w", encoding="utf-8", newline="\n") as f:
        f.write(out)
    res = {"tag": tag, "rc": p.returncode, "wall_s": round(wall, 2)}
    res.update(meta)
    res.update(parse_log(out))
    with open("bench/pref_kernel_%s.json" % tag, "w") as f:
        json.dump(res, f, indent=2)
    print("RESULT", json.dumps(res, sort_keys=True), flush=True)
    return res


if __name__ == "__main__":
    tag = sys.argv[1]
    binary = sys.argv[2] if len(sys.argv) > 2 else "/data/local/tmp/qwen4_stack_prefmeas"
    flags = {}
    for a in sys.argv[3:]:
        if "=" in a:
            k, v = a.split("=", 1)
            flags[k] = v
    run_one(tag, binary, flags)
