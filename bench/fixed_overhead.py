#!/usr/bin/env python3
"""Measure fixed per-request overhead with a full-prefix 1-token append.

Requires the saved prompt-boundary cache for each size in the server KV dir.
For each size, sends base prompt + 1 token with max_tokens=1. The first request
loads the base cache from disk (if it is not the in-process cache); the second
request appends one more token using the in-process prefix. Reports response
fields and the server log save/restore lines.
"""
import argparse, json, os, re, subprocess, time, urllib.request

ADB = ["adb", "-s", os.environ.get("Q4_ADB_SERIAL", "192.168.1.147:5555")]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")
SYS = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
MID = "<|im_end|>\n<|im_start|>assistant\n<think></think>\n"
LOG = "/data/local/tmp/qwen4chat/qwen4-chat.log"

def make_prompt(words):
    return SYS + " ".join(["the"] * words) + MID

def post(url, prompt, max_tokens):
    data = json.dumps({"prompt": prompt, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=7200) as resp:
        raw = resp.read().decode()
    return json.loads(raw), time.perf_counter() - t0

def log_tail(n=400, logpath=LOG):
    r = subprocess.run(ADB + ["shell", f"tail -n {n} {logpath}"],
                       capture_output=True, text=True, timeout=30, env=ENV)
    return r.stdout.replace("\r", "")

def parse_log(txt):
    out = {}
    for line in txt.splitlines():
        if line.startswith("serve_prefix:"):
            m = re.search(r"cached=(\d+) lcp=(\d+) reuse=(\w+) start=(\d+) np=(\d+)", line)
            if m:
                out["prefix"] = {"cached": int(m.group(1)), "lcp": int(m.group(2)),
                                 "reuse": m.group(3), "start": int(m.group(4)), "np": int(m.group(5))}
        if line.startswith("kv_restore:"):
            m = re.search(r"tokens=(\d+) ms=(\d+)", line)
            if m: out["restore"] = {"tokens": int(m.group(1)), "ms": int(m.group(2))}
        if line.startswith("kv_save_turn:"):
            m = re.search(r"tokens=(\d+) ms=(\d+)", line)
            if m: out["save"] = {"tokens": int(m.group(1)), "ms": int(m.group(2))}
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18090/chat")
    ap.add_argument("--sizes", default="2000,4000,8000")
    ap.add_argument("--out", default="bench/fixed_overhead.json")
    a = ap.parse_args()
    rows = []
    for size in [int(x) for x in a.sizes.split(",")]:
        base = make_prompt(size - 24)
        seq = [base + " the", base + " the the"]
        for label, prompt in zip(["disk_load", "inproc"], seq):
            r, wall = post(a.url, prompt, 1)
            time.sleep(0.2)
            lt = log_tail()
            pl = parse_log(lt)
            ms = float(r.get("ms", 0.0)); first = float(r.get("first_token_ms", 0.0))
            pre = float(r.get("prefill_ms", 0.0)); enc = float(r.get("encode_ms", 0.0))
            wall_ms = wall * 1000.0
            row = {"size": size, "step": label, "wall_s": round(wall, 3),
                   "prompt_tokens": r.get("prompt_tokens"), "tokens": r.get("tokens"),
                   "encode_ms": enc, "prefill_ms": pre, "first_token_ms": first,
                   "ms": ms, "reply": r.get("reply", ""),
                   "snapshot_argmax_ms": round(max(0.0, ms - first), 3),
                   "post_response_ms": round(max(0.0, wall_ms - ms), 3),
                   "fixed_wall_ms": round(max(0.0, wall_ms - pre), 3),
                   "prefix": pl.get("prefix"), "restore": pl.get("restore"),
                   "save": pl.get("save")}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    json.dump(rows, open(a.out, "w"), indent=2)

if __name__ == "__main__":
    main()
