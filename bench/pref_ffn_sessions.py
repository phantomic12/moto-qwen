#!/usr/bin/env python3
"""Cooled 8-turn session measurement for Q4_PREFILL_FFN_FAST (off/on)."""
import csv, json, os, re, statistics, subprocess, sys, threading, time

SERIAL = "192.168.1.147:5555"
ADB = ["adb", "-s", SERIAL]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")
QQ = "/data/local/tmp/qwen4chat"
LOG = QQ + "/qwen4-chat.log"
BIN = "/data/local/tmp/qwen4_stack_ffntest"


def adb_shell(cmd, timeout=180):
    p = subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True,
                       timeout=timeout, env=ENV)
    return p.returncode, (p.stdout + p.stderr)


def max_temp():
    rc, out = adb_shell("dumpsys thermalservice | grep -E 'mName=CPU[0-7]'", timeout=30)
    vals = [float(x) for x in re.findall(r"mValue=([0-9.]+)", out)]
    return max(vals) if vals else -1.0


def wait_cool(limit=41.5, timeout=360):
    t0 = time.time()
    while time.time() - t0 < timeout:
        t = max_temp()
        if 0 < t <= limit:
            print("cooled %.1fC after %.0fs" % (t, time.time() - t0), flush=True)
            return t
        print("waiting cool: %.1fC" % t, flush=True)
        time.sleep(10)
    return max_temp()


class Sampler:
    def __init__(self):
        self.stop = threading.Event()
        self.temps = []
        self.clocks = []
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        cmd = ("for c in 3 4 5 6 7; do echo -n \"$c \"; "
               "cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq "
               "2>/dev/null || echo 0; done")
        while not self.stop.is_set():
            t = max_temp()
            rc, out = adb_shell(cmd, timeout=15)
            vals = []
            for line in out.splitlines():
                p = line.split()
                if len(p) == 2 and p[1].isdigit():
                    vals.append(int(p[1]) / 1000.0)
            if t > 0:
                self.temps.append(t)
            if vals:
                self.clocks.extend(v for v in vals if v > 0)
            self.stop.wait(2.0)

    def summary(self):
        self.stop.set()
        return {
            "start_temp_c": round(self.temps[0], 1) if self.temps else -1.0,
            "peak_temp_c": round(max(self.temps), 1) if self.temps else -1.0,
            "avg_temp_c": round(statistics.mean(self.temps), 1) if self.temps else -1.0,
            "avg_big_mhz": round(statistics.mean(self.clocks), 1) if self.clocks else -1.0,
            "samples": len(self.temps),
        }


def stop_server():
    adb_shell("sh %s/stop.sh" % QQ, timeout=60)


def run_one(tag, flags, binary=BIN, start_temp=None, leave_running=False):
    outbase = "bench/agent_128k_batched_t4_ffn_%s" % tag
    stop_server()
    kvdir = QQ + "/kv_ffn_" + tag
    adb_shell("rm -rf %s" % kvdir, timeout=60)
    envs = " ".join("%s=%s" % (k, v) for k, v in flags.items())
    cmd = ("cd %s && env LLAMA_CTX=16384 Q4_KV=q8_0 Q4_ACCEL=off Q4_THREADS=4 "
           "Q4_PREFILL_BATCH=1024 Q4_KV_DIR=%s QWEN4_CHAT_BLOOD=%s %s sh start.sh"
           % (QQ, kvdir, binary, envs))
    rc, out = adb_shell(cmd, timeout=180)
    print("start %s rc=%d %s" % (tag, rc, out.strip()), flush=True)
    for _ in range(60):
        rc, h = adb_shell("curl -s http://127.0.0.1:8090/healthz", timeout=30)
        if "ok" in h:
            break
        time.sleep(0.5)
    print("healthz %s" % h.strip(), flush=True)
    subprocess.run(ADB + ["forward", "tcp:18090", "tcp:8090"], capture_output=True, env=ENV)
    sampler = Sampler()
    t0 = time.time()
    p = subprocess.run(["python", "bench/agent_http.py", "--url", "http://127.0.0.1:18090/chat",
                        "--turns", "8", "--max-tokens", "24", "--log", LOG,
                        "--out", outbase + ".csv", "--json", outbase + ".json"],
                       capture_output=True, text=True, timeout=1200, env=ENV)
    wall = time.time() - t0
    meta = sampler.summary()
    with open(outbase + ".log", "w", encoding="utf-8", newline="\n") as f:
        f.write(p.stdout + p.stderr)
    print(p.stdout, flush=True)
    rc, slog = adb_shell("cat %s" % LOG, timeout=60)
    with open("bench/ffn_%s_server.log" % tag, "w", encoding="utf-8", newline="\n") as f:
        f.write(slog)
    rows = list(csv.DictReader(open(outbase + ".csv", newline="")))
    pre = sum(float(r["prefill_s"]) for r in rows)
    dec = sum(float(r["decode_s"]) for r in rows)
    tot = sum(float(r["total_s"]) for r in rows)
    toks = sum(int(r["reply_tokens"]) for r in rows)
    minmem = min(int(r["min_memavailable_mib"]) for r in rows)
    res = {
        "tag": tag, "start_temp_c": round(start_temp, 1) if start_temp else meta["start_temp_c"],
        "peak_temp_c": meta["peak_temp_c"], "avg_temp_c": meta["avg_temp_c"],
        "avg_big_mhz": meta["avg_big_mhz"], "rows": len(rows), "tokens": toks,
        "prefill_s": round(pre, 2), "decode_s": round(dec, 2), "total_s": round(tot, 2),
        "decode_ms_per_token": round(dec * 1000.0 / toks, 1) if toks else 0.0,
        "min_memavailable_mib": minmem, "wall_s": round(wall, 1),
    }
    print("SUMMARY " + json.dumps(res, sort_keys=True), flush=True)
    if not leave_running:
        stop_server()
    return res


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "off"
    if mode == "off":
        st = wait_cool(41.5)
        res = run_one("off", {}, BIN, st)
    elif mode == "on":
        st = wait_cool(41.5)
        res = run_one("on", {"Q4_PREFILL_FFN_FAST": "1"}, BIN, st)
    else:
        st = wait_cool(41.5)
        res = run_one("fresh", {}, "/data/local/tmp/qwen4_stack_16k_cache", st,
                      leave_running=True)
    with open("bench/pref_ffn_session_%s.json" % mode, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
