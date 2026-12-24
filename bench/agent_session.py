#!/usr/bin/env python3
"""Five-turn agent session benchmark against qwen4_stack SERVE on the phone."""
import argparse, json, os, subprocess, sys, threading, time

SERVE = ("cd /data/local/tmp/q4android && S1=/data/local/tmp/qwen4/models/"
         "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf; S2=/data/local/tmp/qwen4/models/"
         "Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf; "
         "Q4_THREADS=4 Q4_EXPERT_CACHE=0 Q4_ACCEL=off Q4_PREFILL_BATCH=128 "
         "{extra} taskset ff ./qwen4_stack_gpu \"$S1\" \"$S2\" SERVE /tmp/unused /tmp/o 1")

SYS = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
GEN = "<|im_start|>assistant\n thinking</think>\n"

def msg(role, text):
    if role == "assistant":
        return "<|im_start|>assistant\n thinking</think>\n" + text + "<|im_end|>\n"
    return f"<|im_start|>{role}\n{text}<|im_end|>\n"

class Serve:
    def __init__(self, extra=""):
        extra = (extra + " " + os.environ.get("Q4_EXTRA", "")).strip()
        self.p = subprocess.Popen(["adb", "-s", "192.168.1.147:5555", "shell", SERVE.format(extra=extra)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  env=dict(os.environ, MSYS_NO_PATHCONV="1"))
        self.err = []
        threading.Thread(target=self._er, daemon=True).start()
    def _er(self):
        while True:
            c = self.p.stderr.read(1)
            if not c: break
            self.err.append(c)
    def request(self, prompt="", max_tokens=4, tools=b"", msgs=None):
        b = prompt.encode()
        hdr = f"{max_tokens} {len(b)} {len(tools)} {0 if msgs is None else len(msgs)}\n".encode()
        payload = b + tools
        if msgs:
            for role, text in msgs:
                tb = text.encode()
                payload += f"{role[0]} {len(tb)}\n".encode() + tb
        self.p.stdin.write(hdr + payload)
        self.p.stdin.flush()
        hdr = b""
        while not hdr.endswith(b"\n"):
            c = self.p.stdout.read(1)
            if not c: raise RuntimeError("server closed")
            hdr += c
        parts = hdr.decode(errors="replace").strip().split()
        n = int(parts[-1]); body = b""
        while len(body) < n:
            c = self.p.stdout.read(n - len(body))
            if not c: break
            body += c
        return parts, body.decode("utf-8", "replace")
    def close(self):
        try: self.p.stdin.close()
        except Exception: pass
        time.sleep(.2)
        self.p.kill()
        return b"".join(self.err).decode("utf-8", "replace")

def filler(nwords):
    base = "tool result ok path src module value checked line status pass "
    return (base * ((nwords // len(base.split())) + 1)).split()[:nwords]

def build_turn(history, turn, target_tokens, prev_tokens):
    # grow history with a tool result sized from the previous measured token count
    if turn > 1:
        add = max(10, int((target_tokens - prev_tokens) * 4 / 5))
        history.append(("tool", "Tool result: " + " ".join(filler(add))))
    history.append(("user", f"Agent turn {turn}: continue the task and answer briefly."))
    return history

def run_session(rounds, targets, no_prefix, reps_tokens=4):
    out = {}
    print("turn,prompt_tokens,prefill_ms,decode_ms,total_ms", flush=True)
    for r in range(rounds):
        sv = Serve("Q4_NO_PREFIX=1" if no_prefix else "")
        history = []
        prev = 0
        for t, target in enumerate(targets, 1):
            msgs = build_turn(history, t, target, prev)
            parts, reply = sv.request(msgs=msgs, max_tokens=reps_tokens)
            kind = parts[0]
            np, rtok = int(parts[1]), int(parts[2])
            enc_us, pre_us, first_us, tot_us = map(int, parts[3:7])
            row = out.setdefault(t, {"prompt": [], "prefill": [], "decode": [], "total": []})
            row["prompt"].append(np); row["prefill"].append(pre_us / 1e6); row["decode"].append((tot_us - first_us) / 1e6); row["total"].append(tot_us / 1e6)
            if rounds == 1:
                print(f"{t},{np},{pre_us/1000:.1f},{(tot_us-first_us)/1000:.1f},{tot_us/1000:.1f}", flush=True)
            history.append(("assistant", reply))
            prev = np
        sv.close()
    if rounds > 1:
        print("turn,prompt_tokens,prefill_ms,decode_ms,total_ms")
    for t in sorted(out):
        row = out[t]; n = len(row["prompt"])
        def st(k):
            a = row[k]; return sum(a) / len(a), (max(a) - min(a)) if len(a) > 1 else 0.0
        pm, ps = st("prompt"); fm, fs = st("prefill"); dm, ds = st("decode"); tm, ts = st("total")
        print(f"{t},{pm:.1f},{fm*1000:.1f},{dm*1000:.1f},{tm*1000:.1f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--targets", default="300,800,1400,2000,2500")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--tools", action="store_true")
    a = ap.parse_args()
    if a.tools:
        tools = json.dumps([{"type": "function", "function": {"name": "add", "description": "Add two integers", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}}]).encode()
        sv = Serve("")
        first = [("user", "Use the add tool to add 2 and 3. Respond with only the tool call.")]
        parts, body = sv.request(max_tokens=48, tools=tools, msgs=first)
        print(json.dumps({"kind": parts[0], "tokens": parts[1:3], "prefill_ms": int(parts[4]) / 1000, "total_ms": int(parts[6]) / 1000, "body": body}), flush=True)
        call = json.loads(body)
        name = call[0]["name"] if isinstance(call, list) else call["name"]
        args = call[0]["arguments"] if isinstance(call, list) else call["arguments"]
        result = str(args.get("a", 0) + args.get("b", 0))
        second = first + [("assistant", body), ("tool", result), ("user", "Use the tool result to answer: what is 2+3? Reply with just the number.")]
        parts2, body2 = sv.request(max_tokens=4, tools=tools, msgs=second)
        print(json.dumps({"kind2": parts2[0], "tokens2": parts2[1:3], "prefill_ms2": int(parts2[4]) / 1000, "total_ms2": int(parts2[6]) / 1000, "body2": body2}), flush=True)
        sv.close()
    else:
        run_session(a.rounds, [int(x) for x in a.targets.split(",")], a.baseline)
