#!/usr/bin/env python3
"""Cooled 8-turn RAM hot-expert cache sweep, interleaved with off arms.

Order: 512, off1, 1536, off2, 2929, off3 (each arm cooled, fresh KV dir).
Records start temp, average big-core clock (cpu3-7), min MemAvailable, decode
time, hit rate and bytes served from RAM per token.
"""
import csv, json, os, re, statistics, subprocess, sys, threading, time

SERIAL = "192.168.1.147:5555"
ADB = ["adb", "-s", SERIAL]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")
QQ = "/data/local/tmp/qwen4chat"
BIN = "/data/local/tmp/qwen4_stack_ram_test"
LOG = QQ + "/qwen4-chat.log"

ORDER = [("512", 512), ("off1", 0), ("1536", 1536), ("off2", 0), ("2929", 2929), ("off3", 0)]


def adb_shell(cmd, timeout=120):
    p = subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True,
                       timeout=timeout, env=ENV)
    return p.returncode, (p.stdout + p.stderr)


def max_cpu_temp():
    rc, out = adb_shell("dumpsys thermalservice | grep -E 'mName=CPU[0-7]'", timeout=30)
    vals = [float(x) for x in re.findall(r"mValue=([0-9.]+)", out)]
    return max(vals) if vals else -1.0


def read_memavail_kb():
    rc, out = adb_shell("grep MemAvailable /proc/meminfo", timeout=20)
    m = re.search(r"MemAvailable:\s+(\d+)", out)
    return int(m.group(1)) if m else -1


def wait_cool(limit=41.5, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        t = max_cpu_temp()
        if 0 < t <= limit:
            print("cooled %.1fC after %.0fs" % (t, time.time() - t0), flush=True)
            return t
        print("waiting cool: %.1fC" % t, flush=True)
        time.sleep(10)
    return max_cpu_temp()


class ClockSampler:
    """Sample cpu3-7 cur_freq every second over the whole session."""
    def __init__(self):
        self.stop = threading.Event()
        self.samples = []
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        cmd = ("for c in 3 4 5 6 7; do echo -n \"$c \"; "
               "cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq 2>/dev/null || echo 0; done")
        while not self.stop.is_set():
            rc, out = adb_shell(cmd, timeout=15)
            vals = []
            for line in out.splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    vals.append(int(parts[1]) / 1000.0)
            if vals:
                self.samples.append((time.time(), vals))
            self.stop.wait(2.0)

    def summary(self):
        self.stop.set()
        vals = [v for _, vs in self.samples for v in vs if v > 0]
        if not vals:
            return {"avg_big_mhz": -1.0, "avg_cpu7_mhz": -1.0, "n": 0}
        cpu7 = [vs[-1] for _, vs in self.samples if len(vs) >= 5 and vs[-1] > 0]
        return {"avg_big_mhz": round(statistics.mean(vals), 1),
                "avg_cpu7_mhz": round(statistics.mean(cpu7), 1) if cpu7 else -1.0,
                "n": len(self.samples)}


def stop_server():
    adb_shell("sh %s/stop.sh" % QQ, timeout=60)


def parse_ram_lines(slog):
    hits = misses = bytes_ram = bytes_sel = toks = 0
    slots = bytes_cache = -1
    for line in slog.splitlines():
        m = re.search(r"decode_expert_ram tokens=(\d+) slots=(\d+) bytes=(\d+) hits=(\d+) misses=(\d+) hit_rate_pct=([0-9.]+) bytes_from_ram_per_token=([0-9.]+) bytes_selected_per_token=([0-9.]+) hit_bytes_pct=([0-9.]+)", line)
        if m:
            toks += int(m.group(1)); slots = int(m.group(2)); bytes_cache = int(m.group(3))
            hits += int(m.group(4)); misses += int(m.group(5))
            bytes_ram += float(m.group(7)) * int(m.group(1))
            bytes_sel += float(m.group(8)) * int(m.group(1))
        m = re.search(r"expert_ram: enabled requested_mb=(\d+) effective_mb=(\d+) clamped=(\d+) slots=(\d+) bytes=(\d+) spans=(\d+) requests=(\d+) load_ms=([0-9.]+)", line)
        if m:
            print("  startup:", line.strip(), flush=True)
    total = hits + misses
    return {
        "hits": hits, "misses": misses,
        "hit_rate_pct": (100.0 * hits / total) if total else 0.0,
        "bytes_from_ram_per_token": (bytes_ram / toks) if toks else 0.0,
        "bytes_selected_per_token": (bytes_sel / toks) if toks else 0.0,
        "hit_bytes_pct": (100.0 * bytes_ram / bytes_sel) if bytes_sel else 0.0,
        "ram_tokens": toks, "cache_slots": slots, "cache_bytes": bytes_cache,
    }


def run_one(tag, mb, start_temp):
    outbase = "bench/agent_128k_batched_t4_ram_%s" % tag
    stop_server()
    kvdir = QQ + "/kv_ram_" + tag
    adb_shell("rm -rf %s" % kvdir, timeout=60)
    flags = "Q4_EXPERT_RAM_MB=%d" % mb if mb > 0 else ""
    cmd = ("cd %s && env LLAMA_CTX=16384 Q4_KV=q8_0 Q4_ACCEL=off Q4_THREADS=4 "
           "Q4_PREFILL_BATCH=1024 Q4_KV_DIR=%s QWEN4_CHAT_BLOOD=%s %s sh start.sh"
           % (QQ, kvdir, BIN, flags))
    rc, out = adb_shell(cmd, timeout=180)
    print("start %s rc=%d %s" % (tag, rc, out.strip()), flush=True)
    adb_shell("curl -s http://127.0.0.1:8090/healthz", timeout=30)
    subprocess.run(ADB + ["forward", "tcp:18090", "tcp:8090"], capture_output=True, env=ENV)
    sampler = ClockSampler()
    t0 = time.time()
    p = subprocess.run(["python", "bench/agent_http.py", "--url", "http://127.0.0.1:18090/chat",
                        "--turns", "8", "--max-tokens", "24", "--log", LOG,
                        "--out", outbase + ".csv", "--json", outbase + ".json"],
                       capture_output=True, text=True, timeout=1200, env=ENV)
    wall = time.time() - t0
    clocks = sampler.summary()
    with open(outbase + ".log", "w", encoding="utf-8", newline="\n") as f:
        f.write(p.stdout)
        f.write(p.stderr)
    print(p.stdout, flush=True)
    rc, slog = adb_shell("cat %s" % LOG, timeout=60)
    with open("bench/ram_%s_server.log" % tag, "w", encoding="utf-8", newline="\n") as f:
        f.write(slog)
    rows = list(csv.DictReader(open(outbase + ".csv", newline="")))
    pre = sum(float(r["prefill_s"]) for r in rows)
    dec = sum(float(r["decode_s"]) for r in rows)
    tot = sum(float(r["total_s"]) for r in rows)
    toks = sum(int(r["reply_tokens"]) for r in rows)
    minmem = min(int(r["min_memavailable_mib"]) for r in rows)
    ram = parse_ram_lines(slog)
    res = {
        "tag": tag, "requested_mb": mb, "start_temp_c": start_temp,
        "avg_big_mhz": clocks["avg_big_mhz"], "avg_cpu7_mhz": clocks["avg_cpu7_mhz"],
        "end_temp_c": max_cpu_temp(),
        "rows": len(rows), "tokens": toks, "prefill_s": round(pre, 2),
        "decode_s": round(dec, 2), "total_s": round(tot, 2),
        "decode_ms_per_token": round(dec * 1000.0 / toks, 1) if toks else 0.0,
        "decode_tok_s": round(toks / dec, 3) if dec else 0.0,
        "min_memavailable_mib": minmem,
        "wall_s": round(wall, 1),
    }
    res.update(ram)
    # Estimate exposed storage wait from hit bytes share and the measured
    # 151.7 ms/token explicit-read wait baseline for 231,211,008 B/token.
    missed_frac = 1.0 - (ram["hit_bytes_pct"] / 100.0)
    res["storage_wait_ms_est"] = round(151.7 * missed_frac, 1) if mb > 0 else 151.7
    print("SUMMARY %s" % json.dumps(res, sort_keys=True), flush=True)
    stop_server()
    return res


def main():
    results = []
    for tag, mb in ORDER:
        st = wait_cool(41.5, 240)
        results.append(run_one(tag, mb, st))
        json.dump(results, open("bench/ram_sweep_summary.json", "w"), indent=2)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
