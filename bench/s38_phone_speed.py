#!/usr/bin/env python3
"""Step 38 phone speed harness: fixed 256/1024 prompts and 8-turn 16k session."""
import argparse, csv, json, os, re, subprocess, sys, time, urllib.request

SER = "ZY22JH55BV"
ADB = ["adb", "-s", SER]
QQ = "/data/local/tmp/qwen4chat"
M1 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
M2 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
OLD = QQ + "/bin/qwen4_stack_16k"
NEW = QQ + "/bin/qwen4_stack_16k.s38"
OUT = "bench/s38_phone"
URL = "http://127.0.0.1:18090/chat"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prefill_bench import SYS, GEN, filler

def adb(cmd, timeout=60):
    p = subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr

def temps():
    rc, out = adb("for d in /sys/class/thermal/thermal_zone*; do t=$(cat $d/temp 2>/dev/null); y=$(cat $d/type 2>/dev/null); echo $y $t; done")
    vals = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            v = int(parts[1])
        except ValueError:
            continue
        if 0 < v < 150000:
            vals[parts[0]] = v / 1000.0
    return vals

def cool_status(v):
    cg = {k: x for k, x in v.items() if k.startswith(("cpu-", "cpuss-", "gpuss-"))}
    mx = max(cg.values()) if cg else 0.0
    skin = {k: v.get(k) for k in ("front_temp", "back_temp", "battery")}
    return mx, max(v.values()) if v else 0.0, skin

def wait_cool(limit=41.5, skin_limit=33.0, max_s=1800):
    # Phone protocol: hottest CPU/GPU sensor <= 41.5 C and front/back skin <= 33 C
    # (some always-on CPU sensors idle near 40 C; PMIC/charging sensors stay warmer).
    t0 = time.time()
    while True:
        v = temps()
        mx, allmx, skin = cool_status(v)
        sfront = skin.get("front_temp") or 0.0
        sback = skin.get("back_temp") or 0.0
        print("cool check cpu_gpu=%.2fC skin_front=%.2f skin_back=%.2f max_all=%.2f elapsed=%.0fs" % (mx, sfront, sback, allmx, time.time() - t0), flush=True)
        if mx <= limit and sfront <= skin_limit and sback <= skin_limit:
            return mx
        if time.time() - t0 > max_s:
            print("WARN cooling timed out at %.2fC" % mx, flush=True)
            return mx
        time.sleep(30)

def stop_server():
    adb("sh %s/stop.sh" % QQ)
    adb("killall qwen4-chat-server qwen4_stack_16k qwen4_stack_16k.s38 2>/dev/null; true")
    for _ in range(20):
        rc, out = adb("pidof qwen4_stack_16k qwen4_stack_16k.s38 qwen4-chat-server 2>/dev/null; true")
        if not out.strip():
            break
        time.sleep(1)

def start_server(binary, no_prefix=False):
    env = "LLAMA_CTX=16384 Q4_KV=q8_0 QWEN4_CHAT_BLOOD=%s" % binary
    if no_prefix:
        env += " Q4_NO_PREFIX=1"
    stop_server()
    rc, out = adb("cd %s && %s sh %s/start.sh" % (QQ, env, QQ), timeout=60)
    print("start", binary, "prefix_off" if no_prefix else "prefix_on", "rc", rc, out.strip(), flush=True)
    for _ in range(60):
        rc, log = adb("tail -n 40 %s/qwen4-chat.log" % QQ)
        if "SERVE ready maxseq=16384" in log:
            return True
        time.sleep(1)
    print("server did not become ready:", log, flush=True)
    return False

def post(prompt, max_tokens=24):
    data = json.dumps({"prompt": prompt, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())

def prompt_for(words):
    return SYS + "<|im_start|>user\nAgent task: %s<|im_end|>\n" % filler(words) + GEN

def run_fixed(label, binary, rounds):
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for r in range(1, rounds + 1):
        stop_server()
        wait_cool()
        if not start_server(binary, no_prefix=True):
            raise SystemExit("server failed")
        for target, words in ((256, 228), (1024, 996)):
            prompt = prompt_for(words)
            bmax, ball, bskin = cool_status(temps())
            t0 = time.time()
            resp = post(prompt, 24)
            wall = time.time() - t0
            amax, aall, askin = cool_status(temps())
            pre = float(resp.get("prefill_ms", 0.0))
            first = float(resp.get("first_token_ms", 0.0))
            ms = float(resp.get("ms", 0.0))
            tok = int(resp.get("tokens", 0))
            np = int(resp.get("prompt_tokens", 0))
            dec_ms = max(0.0, ms - first)
            row = {"label": label, "round": r, "target": target, "prompt_tokens": np,
                   "tokens": tok, "prefill_ms": pre, "first_token_ms": first, "total_ms": ms,
                   "decode_ms": dec_ms, "wall_s": wall,
                   "prefill_tok_s": np / (pre / 1000.0) if pre else 0.0,
                   "decode_tok_s": (tok - 1) / (dec_ms / 1000.0) if dec_ms > 0 and tok > 0 else 0.0,
                   "temp_before_cpu_gpu": bmax, "temp_after_cpu_gpu": amax,
                   "temp_before_skin": bskin, "temp_after_skin": askin}
            rows.append(row)
            print("FIXED %s" % json.dumps(row), flush=True)
        stop_server()
    with open("%s/%s_fixed.json" % (OUT, label), "w") as f:
        json.dump(rows, f, indent=2)
    return rows

def run_session(label, binary, rounds, round_start=1):
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for r in range(round_start, round_start + rounds):
        stop_server()
        wait_cool()
        if not start_server(binary, no_prefix=False):
            raise SystemExit("server failed")
        csvp = "%s/%s_sess_r%d.csv" % (OUT, label, r)
        jsonp = "%s/%s_sess_r%d.json" % (OUT, label, r)
        logp = "%s/%s_sess_r%d.out" % (OUT, label, r)
        cmd = [sys.executable, "bench/agent_http.py", "--url", URL,
               "--turns", "8", "--max-tokens", "24", "--out", csvp, "--json", jsonp]
        t0 = time.time()
        with open(logp, "w", encoding="utf-8", newline="\n") as lf:
            p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=1800)
        wall = time.time() - t0
        data = json.load(open(jsonp)) if os.path.exists(jsonp) else {}
        turns = data.get("turns", [])
        total = sum(float(x.get("total_s", 0.0)) for x in turns)
        pre = sum(float(x.get("prefill_s", 0.0)) for x in turns)
        dec = sum(float(x.get("decode_s", 0.0)) for x in turns)
        reused = sum(int(x.get("reused", 0)) for x in turns)
        amax, aall, askin = cool_status(temps())
        row = {"label": label, "round": r, "rc": p.returncode, "wall_s": wall,
               "turns": len(turns), "total_s": total, "prefill_s": pre, "decode_s": dec,
               "reused_tokens": reused, "temp_after_cpu_gpu": amax, "temp_after_skin": askin}
        rows.append(row)
        print("SESSION %s" % json.dumps(row), flush=True)
        stop_server()
    with open("%s/%s_sess.json" % (OUT, label), "w") as f:
        json.dump(rows, f, indent=2)
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fixed", "session"])
    ap.add_argument("--bin", choices=["old", "new"], required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--round-start", type=int, default=1)
    a = ap.parse_args()
    subprocess.run(["adb", "-s", SER, "forward", "tcp:18090", "tcp:8090"], check=False)
    binary = OLD if a.bin == "old" else NEW
    if a.mode == "fixed":
        run_fixed(a.bin, binary, a.rounds)
    else:
        run_session(a.bin, binary, a.rounds, a.round_start)

if __name__ == "__main__":
    main()
