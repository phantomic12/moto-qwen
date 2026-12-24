#!/usr/bin/env python3
"""8k-position decode bench while varying the dense prefill weight cache.

For each dense-cache setting the server is restarted, a 108-token prompt is
prefilled once (caching dense weights), then 8 tokens are decoded with
Q4_PROFILE_POS=8000.  Reports decode s/token, profile routed_experts ms/token
(expert work and reads), and min MemAvailable during the request.
"""
import argparse, json, os, re, subprocess, sys, threading, time, urllib.request

SER = "192.168.1.147:5555"
ADB = ["adb", "-s", SER]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")
QQ = "/data/local/tmp/qwen4chat"
LOG = QQ + "/qwen4-chat.log"
URL = "http://127.0.0.1:18090/chat"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_session import msg, GEN
from agent_http import SYS

def sh(cmd, timeout=60):
    p = subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True,
                       timeout=timeout, env=ENV)
    return p.returncode, p.stdout + p.stderr

def memavail_kb():
    rc, out = sh("awk '/^MemAvailable:/ {print $2; exit}' /proc/meminfo", timeout=15)
    try:
        return int(out.strip().splitlines()[-1])
    except Exception:
        return 0

class Sampler:
    def __init__(self):
        self.stop = threading.Event()
        self.active = False
        self.mn = None
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()
    def run(self):
        while not self.stop.is_set():
            if self.active:
                v = memavail_kb()
                if v and (self.mn is None or v < self.mn):
                    self.mn = v
            self.stop.wait(1.0)
    def begin(self):
        self.mn = None
        self.active = True
    def end(self):
        self.active = False
        return self.mn
    def close(self):
        self.stop.set()

def post(prompt, max_tokens):
    data = json.dumps({"prompt": prompt, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())

def stop_server():
    sh("kill $(cat %s/qwen4-chat.pid) 2>/dev/null; kill $(pidof qwen4_stack_128k) 2>/dev/null; sleep 1; rm -f %s/qwen4-chat.pid; true" % (QQ, QQ))

def start_server(env_extra):
    stop_server()
    env = "unset Q4_THREADS; export Q4_PROFILE=1 Q4_PROFILE_POS=8000; " + env_extra + "; sh %s/start.sh" % QQ
    rc, out = sh(env, timeout=60)
    for _ in range(40):
        try:
            with urllib.request.urlopen("http://127.0.0.1:18090/healthz", timeout=2) as r:
                if r.status == 200:
                    return rc, out
        except Exception:
            time.sleep(1)
    raise RuntimeError("server did not start: " + out)

def profile_from_log():
    rc, out = sh("tail -n 120 %s" % LOG, timeout=20)
    lines = out.splitlines()
    idx = None
    for i, ln in enumerate(lines):
        if ln.startswith("decode_profile tokens "):
            idx = i
    d = {}
    if idx is not None:
        for ln in lines[idx:]:
            if not ln.startswith("decode_profile "):
                break
            m = re.match(r"decode_profile tokens (\d+) total_ms_per_token ([\d.]+)", ln)
            if m:
                d["profile_tokens"] = int(m.group(1)); d["profile_total_ms_per_token"] = float(m.group(2))
            m = re.match(r"decode_profile\s+routed_experts\s+ms_per_token ([\d.]+) share ([\d.]+)%", ln)
            if m:
                d["routed_experts_ms_per_token"] = float(m.group(1)); d["routed_share_pct"] = float(m.group(2))
            m = re.search(r"SUMMARY moe_experts_ms ([\d.]+) dense_layers_ms ([\d.]+) attn_all_ms ([\d.]+)", ln)
            if m:
                d["moe_experts_ms"] = float(m.group(1)); d["dense_layers_ms"] = float(m.group(2)); d["attn_all_ms"] = float(m.group(3))
    return d

def run_one(cache_mb, release, expert_cache, tokens):
    env = "export Q4_GPU_CACHE_MB=%d Q4_RELEASE_CACHE=%d " % (cache_mb, 1 if release else 0)
    if expert_cache:
        env += "Q4_EXPERT_CACHE=%d " % expert_cache
    start_server(env)
    sampler = Sampler()
    prompt = SYS + msg("user", "Agent turn 1: Use the add tool with a=17 and b=25. Reply with only the tool call.") + GEN
    before = memavail_kb()
    sampler.begin()
    t0 = time.time()
    try:
        r = post(prompt, tokens)
    finally:
        mn = sampler.end()
        sampler.close()
    wall = time.time() - t0
    prof = profile_from_log()
    after = memavail_kb()
    ms = float(r["ms"]); first = float(r["first_token_ms"]); pre = float(r["prefill_ms"])
    dec_s = max(0.0, (ms - first) / 1000.0)
    steps = max(1, int(r["tokens"]) - 1)
    res = {
        "cache_mb": cache_mb, "release_cache": bool(release), "expert_cache": expert_cache or 0,
        "prompt_tokens": r["prompt_tokens"], "reply_tokens": r["tokens"],
        "prefill_s": round(pre / 1000.0, 2),
        "decode_s": round(dec_s, 2),
        "decode_s_per_token": round(dec_s / steps, 3),
        "wall_s": round(wall, 2),
        "mem_before_mb": round(before / 1024.0, 0),
        "mem_after_mb": round(after / 1024.0, 0),
        "mem_min_mb": round((mn or 0) / 1024.0, 0),
    }
    res.update(prof)
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="0,512,1380", help="comma list of Q4_GPU_CACHE_MB values")
    ap.add_argument("--release", action="store_true", help="set Q4_RELEASE_CACHE=1")
    ap.add_argument("--expert-cache", default="", help="comma list of Q4_EXPERT_CACHE entries")
    ap.add_argument("--tokens", type=int, default=8)
    ap.add_argument("--out", default="bench/decode_cache_ab.json")
    a = ap.parse_args()
    sh("adb forward tcp:18090 tcp:8090", timeout=20) if False else None
    rows = []
    ecs = [int(x) for x in a.expert_cache.split(",") if x] or [0]
    for mb in [int(x) for x in a.cache.split(",") if x]:
        for ec in ecs:
            r = run_one(mb, a.release, ec if ec else None, a.tokens)
            rows.append(r)
            print(json.dumps(r), flush=True)
    json.dump(rows, open(a.out, "w"), indent=2)

if __name__ == "__main__":
    main()
