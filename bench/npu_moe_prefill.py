#!/usr/bin/env python3
"""Measure fresh-prompt prefill time on a spare phone server port.

Starts the chat server on 127.0.0.1:18081 (forwarded to host tcp:18091) with a
private KV dir and log. Never touches the production server on :8090.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import threading
import time
import urllib.request

ADB = ["/home/yoav/platform-tools/adb", "-s", os.environ.get("Q4_ADB_SERIAL", "192.168.1.147:5555")]
PHONE = "/data/local/tmp"
QQ = PHONE + "/qwen4chat"
SERVER = QQ + "/qwen4-chat-server"
TEST = PHONE + "/qnn-moetest"
M1 = PHONE + "/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
M2 = PHONE + "/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"


def adb_shell(cmd, timeout=120):
    return subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True, timeout=timeout)


class Sampler:
    def __init__(self):
        self.stop = threading.Event()
        self.mem = []
        self.cur = []
        self.temp = []
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        while not self.stop.is_set():
            p = adb_shell(
                "cat /proc/meminfo | grep MemAvailable; "
                "cat /sys/class/power_supply/battery/current_now 2>/dev/null; "
                "cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1",
                timeout=15)
            lines = p.stdout.splitlines()
            if lines:
                m = re.match(r"MemAvailable:\s+(\d+)", lines[0])
                if m:
                    self.mem.append(int(m.group(1)) // 1024)
            if len(lines) >= 2 and lines[1].strip().lstrip("-").isdigit():
                self.cur.append(int(lines[1].strip()))
            if len(lines) >= 3 and lines[2].strip().isdigit():
                self.temp.append(int(lines[2].strip()) / 1000.0)
            self.stop.wait(2.0)

    def summary(self):
        self.stop.set()
        def stats(v):
            if not v:
                return None
            return {"min": min(v), "max": max(v), "avg": round(sum(v) / len(v), 1)}
        return {"memavailable_mib": stats(self.mem), "battery_current_ua": stats(self.cur),
                "temp_c": stats(self.temp)}


def run_one(mode, binpath, prompt_file, port=18091, outdir="bench/npu_revival"):
    prompt = json.load(open(prompt_file))["prompt"]
    max_tokens = int(json.load(open(prompt_file)).get("max_tokens", 1))
    stamp = str(int(time.time()))
    kvdir = f"{TEST}/kv_{mode}_{stamp}"
    log = f"{TEST}/srv_{mode}.log"
    pidf = f"{TEST}/srv_{mode}.pid"
    adb_shell(f"rm -rf {shlex.quote(kvdir)} {shlex.quote(log)} {shlex.quote(pidf)}; mkdir -p {shlex.quote(kvdir)} {TEST}")
    env = {
        "LLAMA_CTX": "16384", "Q4_ACCEL": "off", "Q4_ATTN_NPU": "0", "Q4_FFN_NPU": "0",
        "Q4_FULL_ATTN_NPU": "0", "Q4_GPU_LWS": "64", "Q4_GPU_TB": "4", "Q4_KV": "q8_0",
        "Q4_KV_DIR": kvdir, "Q4_PREFILL_BATCH": "1024", "Q4_QKV_NPU": "0",
        "Q4_PROFILE": "1", "Q4_CHUNK_PROFILE": "1",
        "Q4_MOE_NPU": "1" if mode == "npu" else "0",
        "Q4_MOE_NPU_DATA_DIR": f"{TEST}/best36_data",
        "Q4_MOE_NPU_CTX_DIR": f"{TEST}/best36_ctx",
    }
    envs = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    start = (f"cd {QQ} && env {envs} nohup {SERVER} -listen 127.0.0.1:18081 "
             f"-blood {shlex.quote(binpath)} -shard1 {shlex.quote(M1)} -shard2 {shlex.quote(M2)} "
             f">{shlex.quote(log)} 2>&1 </dev/null & echo $! > {shlex.quote(pidf)}")
    try:
        adb_shell(start, timeout=5)
    except subprocess.TimeoutExpired:
        pass
    time.sleep(1.5)
    # wait healthz over adb direct
    ok = False
    for _ in range(80):
        p = adb_shell("curl -s -m 2 http://127.0.0.1:18081/healthz", timeout=10)
        if "ok" in (p.stdout or ""):
            ok = True
            break
        time.sleep(0.5)
    if not ok:
        logtxt = adb_shell(f"tail -n 40 {log}").stdout
        adb_shell(f"kill $(cat {pidf}) 2>/dev/null || true; pkill -f 'qwen4_stack_npu4fix.*SERVE' 2>/dev/null || true")
        raise RuntimeError("test server did not become healthy: " + logtxt)
    subprocess.run(ADB + ["forward", f"tcp:{port}", "tcp:18081"], capture_output=True)
    sampler = Sampler()
    data = json.dumps({"prompt": prompt, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/chat", data=data,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.loads(r.read().decode())
    wall = time.time() - t0
    time.sleep(1.0)
    meta = sampler.summary()
    # collect peak RSS of test binary process before stopping
    psout = adb_shell("ps -ef | grep qwen4_stack_npu4fix | grep -v grep").stdout
    adb_shell("for p in $(ps -ef | grep 'qwen4-chat-server -listen 127.0.0.1:18081' | grep -v grep | awk '{print $2}'); do kill $p 2>/dev/null || true; done; "
              "sleep 0.5; for p in $(ps -ef | grep qwen4_stack_npu4fix | grep -v grep | awk '{print $2}'); do kill $p 2>/dev/null || true; done; "
              "for p in $(ps -ef | grep 'qwen4-chat-server -listen 127.0.0.1:18081' | grep -v grep | awk '{print $2}'); do kill -9 $p 2>/dev/null || true; done")
    adb_shell(f"rm -rf {shlex.quote(kvdir)}")
    res = {
        "mode": mode, "bin": binpath, "prompt_tokens": resp.get("prompt_tokens"),
        "prefill_ms": resp.get("prefill_ms"), "first_token_ms": resp.get("first_token_ms"),
        "ms": resp.get("ms"), "tokens": resp.get("tokens"), "encode_ms": resp.get("encode_ms"),
        "wall_s": round(wall, 2), "sampler": meta, "ps_test": psout.strip(),
        "resp_keys": {k: resp.get(k) for k in ("prompt_tokens", "tokens", "prefill_ms", "first_token_ms", "ms", "encode_ms")},
    }
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"timing_{mode}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    logtxt = adb_shell(f"tail -n 200 {log}").stdout
    with open(os.path.join(outdir, f"timing_{mode}.server.log"), "w", encoding="utf-8", newline="\n") as f:
        f.write(logtxt)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cpu", "npu"], required=True)
    ap.add_argument("--bin", default=PHONE + "/qwen4_stack_npu4fix")
    ap.add_argument("--prompt-file", default="bench/e2e_req2_copy.json")
    ap.add_argument("--port", type=int, default=18091)
    ap.add_argument("--outdir", default="bench/npu_revival")
    a = ap.parse_args()
    print(json.dumps(run_one(a.mode, a.bin, a.prompt_file, a.port, a.outdir)), flush=True)


if __name__ == "__main__":
    main()
