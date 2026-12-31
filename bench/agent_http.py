#!/usr/bin/env python3
"""Growing agent session over the qwen4-chat HTTP server, one session.

Each turn adds an assistant reply and a user or tool message to the same
conversation. The default 10-turn plan grows from about 500 to about 8,000
tokens and uses two real add-tool calls with real tool results. Measures
prompt tokens, reused tokens, new tokens, first token ms, prefill ms, decode
ms/token, turn wall time, and min MemAvailable on the phone. Stops if prefix
reuse fails or the server fails.
"""
import argparse, csv, json, os, re, subprocess, sys, threading, time, urllib.request, urllib.error

SERIAL = os.environ.get("Q4_ADB_SERIAL", "192.168.1.147:5555")
ADB = ["adb", "-s", SERIAL]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_session import SYS as BASE_SYS, GEN, msg, filler

SYS = (BASE_SYS.replace("<|im_end|>\n",
       "\n\nTool add(a, b) adds two integers. To call it reply with only this form:\n"
       "<tool_call>\n<function=add>\n<parameter=a>\n17\n</parameter>\n"
       "<parameter=b>\n25\n</parameter>\n</function>\n</tool_call><|im_end|>\n"))

class Sampler:
    def __init__(self):
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.active = False
        self.turn_min = None
        self.t = None
    def run(self):
        while not self.stop.is_set():
            try:
                r = subprocess.run(ADB + ["shell", "cat /proc/meminfo"], capture_output=True, text=True, timeout=10, env=ENV)
                for line in r.stdout.splitlines():
                    if line.startswith("MemAvailable:"):
                        mb = int(line.split()[1]) // 1024
                        with self.lock:
                            if self.active and (self.turn_min is None or mb < self.turn_min):
                                self.turn_min = mb
            except Exception:
                pass
            self.stop.wait(2)
    def begin(self):
        with self.lock:
            self.active = True
            self.turn_min = None
    def end(self):
        with self.lock:
            self.active = False
            return self.turn_min
    def close(self):
        self.stop.set()

def read_mem():
    try:
        r = subprocess.run(ADB + ["shell", "cat /proc/meminfo"], capture_output=True, text=True, timeout=15, env=ENV)
        for line in r.stdout.splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except Exception:
        pass
    return -1

def read_prefix(logpath):
    last = None
    for _ in range(4):
        try:
            r = subprocess.run(ADB + ["shell", f"tail -n 300 {logpath}"],
                               capture_output=True, text=True, timeout=30, env=ENV)
            for line in r.stdout.splitlines():
                m = re.search(r"cached=(\d+) lcp=(\d+) reuse=(\w+) start=(\d+) np=(\d+)", line)
                if line.startswith("serve_prefix:") and m:
                    last = {"cached": int(m.group(1)), "lcp": int(m.group(2)),
                            "reuse": m.group(3) == "true", "start": int(m.group(4)), "np": int(m.group(5))}
            if last is not None:
                return last
        except Exception:
            pass
        time.sleep(1.0)
    return last

def post(url, prompt, max_tokens):
    data = json.dumps({"prompt": prompt, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=7200) as resp:
        raw = resp.read().decode()
    return json.loads(raw), time.perf_counter() - t0

def parse_add_call(reply):
    a = re.search(r"<parameter=a>\s*(-?\d+)\s*</parameter>", reply, re.S)
    b = re.search(r"<parameter=b>\s*(-?\d+)\s*</parameter>", reply, re.S)
    if not a or not b or "<function=add>" not in reply:
        return None
    return int(a.group(1)), int(b.group(1))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18080/chat")
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--targets", default="")
    ap.add_argument("--log", default="/data/local/tmp/qwen4chat/qwen4-chat.log")
    ap.add_argument("--out", default="bench/agent_http.csv")
    ap.add_argument("--json", default="bench/agent_http.json")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    targets = [int(x) for x in a.targets.split(",") if x.strip()] if a.targets else []
    turns = len(targets) if targets else a.turns
    if not targets:
        targets = [0] * turns

    sampler = Sampler()
    msgs = []
    rows = []
    stopped = None
    sys_prompt = SYS if not a.tag else SYS.replace("Reasoning effort is set to off.", "Reasoning effort is set to off. Session " + a.tag + ".", 1)
    prev_reply = ""
    prev_prompt_tokens = 0
    prev_reply_tokens = 0
    tool_rounds = {}  # turn -> (a, b, result)
    fields = ["turn", "added", "max_tokens", "prompt_tokens", "reused", "new_tokens", "reuse", "lcp",
              "encode_ms", "prefill_ms", "first_token_ms", "decode_ms_per_token", "turn_wall_s",
              "reply_tokens", "min_memavailable_mib", "tool_call", "reply_head"]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        f.flush()
        for t in range(1, turns + 1):
            target = targets[t - 1]
            if t > 1:
                msgs.append(("assistant", prev_reply))
            max_tokens = a.max_tokens
            if t == 1:
                added = "user"
                overhead = 30
                fill = max(0, (target - overhead) if target else 0)
                body = ("Project notes: " + " ".join(filler(fill)) +
                        "\nAgent turn 1: Use the add tool with a=17 and b=25. Reply with only the tool call.")
                max_tokens = 64
            elif t == 4:
                added = "user"
                fill = max(0, target - prev_prompt_tokens - prev_reply_tokens - 35) if target else 0
                body = ("Context update: " + " ".join(filler(fill)) +
                        "\nAgent turn 4: Use the add tool with a=123 and b=456. Reply with only the tool call.")
                max_tokens = 64
            elif t == 2 or t == 5:
                added = "tool"
                call_t = 1 if t == 2 else 4
                aa, bb, res = tool_rounds[call_t]
                head = f"Tool result add({aa}, {bb}) = {res}."
                fill = max(0, target - prev_prompt_tokens - prev_reply_tokens - len(head.split()) - 20) if target else 0
                body = head + (" " + " ".join(filler(fill)) if fill else "")
            else:
                added = "user"
                head = f"Agent turn {t}: Continue the task with the earlier tool result and give the next step in one short sentence."
                fill = max(0, target - prev_prompt_tokens - prev_reply_tokens - len(head.split()) - 20) if target else (160 if t % 2 == 0 else 0)
                body = head + (" " + " ".join(filler(fill)) if fill else "")
            msgs.append((added, body))
            prompt = sys_prompt + "".join(msg(r, x) for r, x in msgs) + GEN
            sampler.begin()
            row = {"turn": t, "added": added, "max_tokens": max_tokens, "prompt_tokens": 0, "reused": 0,
                   "new_tokens": 0, "reuse": "no", "lcp": 0, "encode_ms": 0.0, "prefill_ms": 0.0,
                   "first_token_ms": 0.0, "decode_ms_per_token": 0.0, "turn_wall_s": 0.0,
                   "reply_tokens": 0, "min_memavailable_mib": -1, "tool_call": "",
                   "reply_head": ""}
            try:
                r, wall_s = post(a.url, prompt, max_tokens)
                time.sleep(0.5)
                min_avail = read_mem()
                pf = read_prefix(a.log)
                if pf is None:
                    raise RuntimeError("no serve_prefix line in server log")
                pt = int(r.get("prompt_tokens", 0))
                rt = int(r.get("tokens", 0))
                ms = float(r.get("ms", 0.0))
                first_ms = float(r.get("first_token_ms", 0.0))
                pre_ms = float(r.get("prefill_ms", 0.0))
                enc_ms = float(r.get("encode_ms", 0.0))
                reuse = bool(pf["reuse"]) and pf["start"] > 0
                reused = pf["start"] if reuse else 0
                new = max(0, pf["np"] - reused)
                reply = r.get("reply", "")
                tool_note = ""
                if t in (1, 4):
                    parsed = parse_add_call(reply)
                    if parsed is None:
                        raise RuntimeError(f"turn {t} did not return a tool call: {reply[:160]!r}")
                    aa, bb = parsed
                    res = aa + bb
                    tool_rounds[t] = (aa, bb, res)
                    tool_note = f"add({aa},{bb})={res}"
                decode_ms = max(0.0, ms - first_ms)
                row.update({"prompt_tokens": pt, "reused": reused, "new_tokens": new,
                            "reuse": "yes" if reuse else "no", "lcp": pf["lcp"],
                            "encode_ms": round(enc_ms, 3), "prefill_ms": round(pre_ms, 3),
                            "first_token_ms": round(first_ms, 3),
                            "decode_ms_per_token": round(decode_ms / rt, 3) if rt > 0 else 0.0,
                            "turn_wall_s": round(wall_s, 3),
                            "min_memavailable_mib": min_avail if min_avail is not None else -1,
                            "reply_tokens": rt, "tool_call": tool_note,
                            "reply_head": " ".join(reply.split())[:120]})
                prev_reply = reply
                prev_prompt_tokens = pt
                prev_reply_tokens = rt
                print(f"turn {t} {added}: prompt={pt} reused={reused} new={new} reuse={'yes' if reuse else 'no'} "
                      f"lcp={pf['lcp']} first={row['first_token_ms']}ms prefill={row['prefill_ms']}ms "
                      f"dec_ms_tok={row['decode_ms_per_token']} tok={rt} wall={row['turn_wall_s']}s "
                      f"min_mem={row['min_memavailable_mib']}MiB {tool_note}", flush=True)
                w.writerow(row); f.flush()
                rows.append(row)
                if t > 1 and not reuse:
                    stopped = f"reuse broke at turn {t}"
                    print("STOP:", stopped, flush=True)
                    break
            except Exception as e:
                row["min_memavailable_mib"] = read_mem()
                row["reply_head"] = f"ERROR: {e}"[:120]
                w.writerow(row); f.flush()
                rows.append(row)
                stopped = f"turn {t} failed: {e}"
                print("STOP:", stopped, flush=True)
                break
    sampler.close()
    summary = {"turns": rows, "stopped": stopped,
               "session_total_s": sum(r["turn_wall_s"] for r in rows)}
    json.dump(summary, open(a.json, "w"), indent=2)
    if stopped:
        raise SystemExit(2)

if __name__ == "__main__":
    main()
