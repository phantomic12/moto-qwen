#!/usr/bin/env python3
"""Measure prefill on a fresh prompt or a suffix prompt over the HTTP server."""
import argparse, json, os, sys, time, urllib.request, subprocess, re

SER = "192.168.1.147:5555"
LOG = "/data/local/tmp/qwen4chat/qwen4-chat.log"
SYS = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
GEN = "<|im_start|>assistant\n<think>\n</think>\n"

WORDS = "tool result ok path src module value checked line status pass".split()

def filler(n):
    return " ".join((WORDS * ((n // len(WORDS)) + 1))[:n])

def post(url, prompt, max_tokens=24):
    data = json.dumps({"prompt": prompt, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())

def log_lines():
    r = subprocess.run(["adb", "-s", SER, "shell", f"tail -n 80 {LOG}"],
                       capture_output=True, text=True, timeout=20)
    return r.stdout.splitlines()

def last_prefix(lines):
    for ln in reversed(lines):
        m = re.search(r"cached=(\d+) lcp=(\d+) reuse=(\w+) start=(\d+) np=(\d+)", ln)
        if m:
            return dict(cached=int(m.group(1)), lcp=int(m.group(2)),
                        reuse=m.group(3) == "true", start=int(m.group(4)), np=int(m.group(5)))
    return None

def report(lines, label):
    pre = [ln for ln in lines if ln.startswith("prefill_")]
    print(f"--- {label} ---")
    for ln in pre[-12:]:
        print(ln)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18090/chat")
    ap.add_argument("--mode", choices=["fresh", "suffix", "seq"], default="fresh")
    ap.add_argument("--words", type=int, default=456)
    ap.add_argument("--max-tokens", type=int, default=1)
    ap.add_argument("--label", default="")
    ap.add_argument("--suffix-words", default="")
    ap.add_argument("--no-gate", action="store_true", help="skip the accuracy gate")
    ap.add_argument("--gate-skip-quality", action="store_true", help="gate perplexity only")
    a = ap.parse_args()
    if a.mode == "seq":
        prompt = SYS + f"<|im_start|>user\nAgent task: {filler(a.words)}<|im_end|>\n" + GEN
        r = post(a.url, prompt, a.max_tokens)
        lines = log_lines()
        print("fresh:", json.dumps({k: r.get(k) for k in ("prompt_tokens", "tokens", "prefill_ms", "first_token_ms", "ms")}), flush=True)
        pf = last_prefix(lines)
        if pf: print("prefix:", pf, flush=True)
        report(lines, (a.label + " fresh") if a.label else "fresh")
        cur = prompt + r.get("reply", "")
        for sw in [int(x) for x in a.suffix_words.split(",") if x]:
            nxt = cur + "<|im_end|>\n<|im_start|>tool\nTool result add: 44. " + filler(sw) + "<|im_end|>\n" + GEN
            r = post(a.url, nxt, a.max_tokens)
            lines = log_lines()
            print(f"suffix_words={sw}:", json.dumps({k: r.get(k) for k in ("prompt_tokens", "tokens", "prefill_ms", "first_token_ms", "ms")}), flush=True)
            pf = last_prefix(lines)
            if pf: print("prefix:", pf, flush=True)
            report(lines, (a.label + f" suffix_words={sw}") if a.label else f"suffix_words={sw}")
            cur = nxt + r.get("reply", "")
        run_gate(a)
        return
    if a.mode == "fresh":
        prompt = SYS + f"<|im_start|>user\nAgent task: {filler(a.words)}<|im_end|>\n" + GEN
        r = post(a.url, prompt, a.max_tokens)
        lines = log_lines()
        print(json.dumps({k: r.get(k) for k in ("prompt_tokens", "tokens", "prefill_ms", "first_token_ms", "ms")}))
        pf = last_prefix(lines)
        if pf: print("prefix:", pf)
        report(lines, a.label or f"fresh words={a.words}")
        run_gate(a)
    else:
        p1 = SYS + "<|im_start|>user\nAgent turn 1: Use the add tool with a=17 and b=25. Reply with only the tool call.<|im_end|>\n" + GEN
        r1 = post(a.url, p1, a.max_tokens)
        reply = r1.get("reply", "")
        p2 = (p1 + reply + "<|im_end|>\n<|im_start|>tool\nTool result: "
              + filler(a.words) + "<|im_end|>\n" + GEN)
        r2 = post(a.url, p2, a.max_tokens)
        lines = log_lines()
        print("turn1:", json.dumps({k: r1.get(k) for k in ("prompt_tokens", "tokens")}))
        print("turn2:", json.dumps({k: r2.get(k) for k in ("prompt_tokens", "tokens", "prefill_ms", "first_token_ms", "ms")}))
        pf = last_prefix(lines)
        if pf: print("prefix:", pf)
        report(lines, a.label or f"suffix words={a.words}")
        run_gate(a)

def run_gate(a):
    if a.no_gate:
        return
    here = os.path.dirname(os.path.abspath(__file__))
    cmd = [sys.executable, os.path.join(here, "accuracy_gate.py"), "--no-restart"]
    if a.gate_skip_quality:
        cmd.append("--skip-quality")
    if a.label:
        cmd += ["--out", os.path.join(here, "accuracy_gate_%s.json" % a.label)]
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        print("accuracy gate FAILED", flush=True)
        sys.exit(rc)

if __name__ == "__main__":
    main()
