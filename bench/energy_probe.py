#!/usr/bin/env python3
"""Measure energy, wall, clock, and temperature for one 8k suffix prefill
(500 new tokens) plus 24 decode tokens under a prefill thread/mask schedule.

Starts a temporary server on :8090 using the 8k base cache, streams a phone-side
battery/clock sampler via adb, sends one request, and writes a JSON summary.
"""
import json, os, re, subprocess, sys, threading, time, urllib.request

ADB = ["adb", "-s", os.environ.get("Q4_ADB_SERIAL", "192.168.1.147:5555")]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")
URL = "http://127.0.0.1:18090"
M1 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
M2 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
BASE = "/data/local/tmp/q4android/kv_final_backup/3a7ae7adba917236.kv"
SYS = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
MID = "<|im_end|>\n<|im_start|>assistant\n" + "<" + "think" + ">" + "</" + "think" + ">" + "\n"
SAMPLER = """#!/system/bin/sh
while :; do
  read up x < /proc/uptime
  read t < /sys/class/power_supply/battery/temp
  read i < /sys/class/power_supply/battery/current_now
  read v < /sys/class/power_supply/battery/voltage_now
  read u < /sys/class/power_supply/usb/online
  read f0 < /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq
  read f1 < /sys/devices/system/cpu/cpu1/cpufreq/scaling_cur_freq
  read f2 < /sys/devices/system/cpu/cpu2/cpufreq/scaling_cur_freq
  read f3 < /sys/devices/system/cpu/cpu3/cpufreq/scaling_cur_freq
  read f4 < /sys/devices/system/cpu/cpu4/cpufreq/scaling_cur_freq
  read f5 < /sys/devices/system/cpu/cpu5/cpufreq/scaling_cur_freq
  read f6 < /sys/devices/system/cpu/cpu6/cpufreq/scaling_cur_freq
  read f7 < /sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq
  read m3 < /sys/devices/system/cpu/cpu3/cpufreq/scaling_max_freq
  read m7 < /sys/devices/system/cpu/cpu7/cpufreq/scaling_max_freq
  echo "$up $t $i $v $u $f0 $f1 $f2 $f3 $f4 $f5 $f6 $f7 $m3 $m7"
  sleep 0.15
done
"""

def make_prompt(words):
    return SYS + " ".join(["the"] * words) + MID

def adb_shell(cmd, timeout=60):
    return subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True,
                          timeout=timeout, env=ENV)

def stop_servers():
    adb_shell("sh /data/local/tmp/qwen4chat/stop.sh >/dev/null 2>&1 || true; "
              "killall qwen4-chat-server qwen4_stack_16k_cache 2>/dev/null || true")
    time.sleep(2)

def health():
    try:
        with urllib.request.urlopen(URL + "/healthz", timeout=5) as r:
            return "ok" in r.read().decode()
    except Exception:
        return False

def post(prompt, max_tokens=24):
    data = json.dumps({"prompt": prompt, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(URL + "/chat", data=data,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as resp:
        raw = resp.read().decode()
    t1 = time.time()
    return json.loads(raw), t0, t1

class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.samples = []
        self.stop_ev = threading.Event()
        self.proc = None
    def run(self):
        adb_shell("cat > /data/local/tmp/q4android/energy_sampler.sh <<'EOF'\n" + SAMPLER + "\nEOF\nchmod 755 /data/local/tmp/q4android/energy_sampler.sh")
        self.proc = subprocess.Popen(ADB + ["shell", "sh /data/local/tmp/q4android/energy_sampler.sh"],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, env=ENV, bufsize=1)
        while not self.stop_ev.is_set():
            line = self.proc.stdout.readline()
            if not line:
                break
            parts = line.split()
            if len(parts) < 15:
                continue
            try:
                vals = [int(x) for x in parts[1:]]
            except ValueError:
                continue
            self.samples.append({"t": time.time(), "up": float(parts[0]),
                                 "temp": vals[0], "cur": vals[1], "volt": vals[2],
                                 "usb": vals[3], "f": vals[4:12],
                                 "m3": vals[12], "m7": vals[13]})
    def stop(self):
        self.stop_ev.set()
        try:
            if self.proc:
                self.proc.terminate()
        except Exception:
            pass

def phase_stats(samples, a, b):
    ss = [s for s in samples if a <= s["t"] <= b]
    if len(ss) < 2:
        return {"n": len(ss)}
    dt = [ss[i+1]["t"] - ss[i]["t"] for i in range(len(ss)-1)]
    cur = [-0.5 * (ss[i]["cur"] + ss[i+1]["cur"]) for i in range(len(ss)-1)]
    volt = [0.5 * (ss[i]["volt"] + ss[i+1]["volt"]) for i in range(len(ss)-1)]
    joule = sum(cur[i] * 1e-6 * volt[i] * 1e-6 * dt[i] for i in range(len(dt)))
    dur = b - a
    avg_w = joule / dur if dur > 0 else 0.0
    n = len(ss)
    def at(frac):
        s = ss[min(n-1, max(0, int(round(frac * (n-1)))))]
        mid = sum(s["f"][3:7]) / 4.0
        return {"cpu7_khz": s["f"][7], "mid_avg_khz": round(mid),
                "cpu0_khz": s["f"][0], "temp": s["temp"], "cur_ua": s["cur"],
                "usb": s["usb"], "m3": s["m3"], "m7": s["m7"]}
    return {"n": n, "duration": round(dur, 3), "joules": round(joule, 3),
            "avg_w": round(avg_w, 3), "min_cur_ua": min(s["cur"] for s in ss),
            "max_cur_ua": max(s["cur"] for s in ss),
            "avg_cur_ua": round(sum(s["cur"] for s in ss) / n, 1),
            "temp_start": ss[0]["temp"], "temp_mid": ss[n // 2]["temp"], "temp_end": ss[-1]["temp"],
            "start": at(0.0), "mid": at(0.5), "end": at(1.0)}

def run(tag, extra_env):
    kdir = "/data/local/tmp/q4android/kv_energy"
    log = f"/data/local/tmp/q4android/energy_{tag}.log"
    stop_servers()
    r = adb_shell(f"rm -rf {kdir}; mkdir -p {kdir}; cp '{BASE}' {kdir}/base.kv")
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    envs = ("Q4_ACCEL=off Q4_QKV_NPU=0 Q4_ATTN_NPU=0 Q4_FFN_NPU=0 Q4_MOE_NPU=0 "
            "Q4_FULL_ATTN_NPU=0 Q4_KV=q8_0 Q4_PREFILL_BATCH=1024 Q4_GPU_TB=4 "
            "Q4_GPU_LWS=64 LLAMA_CTX=16384 Q4_KV_SAVE=0 "
            f"Q4_KV_DIR={kdir} " + extra_env)
    cmd = (f"nohup env {envs} /data/local/tmp/qwen4chat/qwen4-chat-server "
           f"-listen 127.0.0.1:8090 -blood /data/local/tmp/qwen4_stack_16k_cache "
           f"-shard1 {M1} -shard2 {M2} > {log} 2>&1 < /dev/null &")
    r = adb_shell(cmd, timeout=15)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    for _ in range(60):
        if health():
            break
        time.sleep(1)
    else:
        raise RuntimeError("server health timeout")
    pre = adb_shell("for f in /sys/class/power_supply/battery/temp /sys/class/power_supply/battery/current_now /sys/class/power_supply/battery/voltage_now /sys/class/power_supply/usb/online; do printf '%s=' \"$f\"; cat $f; done")
    sampler = Sampler()
    sampler.start()
    time.sleep(1.5)
    suffix = int(os.environ.get("Q4_ENERGY_SUFFIX", "500"))
    prompt = make_prompt(8000 - 24) + " the" * suffix
    resp, t0, t1 = post(prompt, 24)
    time.sleep(0.3)
    sampler.stop()
    sampler.join(timeout=3)
    wall = t1 - t0
    ms = float(resp.get("ms", 0)); first = float(resp.get("first_token_ms", 0)); pms = float(resp.get("prefill_ms", 0))
    srv0 = t0 + 0.01
    srv_end = srv0 + ms / 1000.0
    pref_end = srv0 + first / 1000.0
    pref_start = srv0 + (first - pms) / 1000.0
    ps = phase_stats(sampler.samples, pref_start, pref_end)
    ds = phase_stats(sampler.samples, pref_end, srv_end)
    ptokens = suffix; rtok = int(resp.get("tokens", 24))
    pwall = pms / 1000.0
    dwall = (ms - first) / 1000.0
    summary = {"tag": tag, "env": extra_env, "suffix_tokens": suffix, "request_wall_s": round(wall, 3),
               "prompt_tokens": resp.get("prompt_tokens"), "reply_tokens": rtok,
               "prefill_ms": pms, "first_ms": first, "total_ms": ms,
               "prefill_wall_s": round(pwall, 3), "decode_wall_s": round(dwall, 3),
               "pre_battery": pre.stdout.replace("\r", "").strip(),
               "prefill": ps, "decode": ds,
               "prefill_tps": round(ptokens / pwall, 3),
               "prefill_j_per_tok": round(ps.get("joules", 0) / ptokens, 4),
               "prefill_tok_per_j": round(ptokens / ps["joules"], 4) if ps.get("joules", 0) > 0 else None,
               "prefill_tok_per_s_per_w": round((ptokens / pwall) / ps["avg_w"], 4) if ps.get("avg_w", 0) > 0 else None,
               "decode_tps": round(rtok / dwall, 3),
               "decode_j_per_tok": round(ds.get("joules", 0) / rtok, 4),
               "decode_tok_per_j": round(rtok / ds["joules"], 4) if ds.get("joules", 0) > 0 else None,
               "decode_tok_per_s_per_w": round((rtok / dwall) / ds["avg_w"], 4) if ds.get("avg_w", 0) > 0 else None}
    out = f"bench/energy_{tag}.json"
    json.dump(summary, open(out, "w"), indent=2)
    print(json.dumps(summary, indent=2))
    return summary

if __name__ == "__main__":
    tag = sys.argv[1]
    extra = sys.argv[2] if len(sys.argv) > 2 else ""
    try:
        run(tag, extra)
    finally:
        stop_servers()
