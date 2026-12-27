#!/usr/bin/env python3
"""Growing agent session over the qwen4-chat HTTP server, one session.

Each turn adds a user or tool message to the same conversation. Measures prompt
tokens, reused tokens, new tokens, prefill/decode/total seconds, and min
MemAvailable on the phone. Stops if prefix reuse fails or the server fails.
"""
import argparse, csv, json, os, re, subprocess, threading, time, urllib.request, urllib.error

SERIAL = os.environ.get("Q4_ADB_SERIAL", "192.168.1.147:5555")
ADB = ["adb", "-s", SERIAL]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")

import sys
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
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()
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

def read_prefix(logpath):
    r = subprocess.run(ADB + ["shell", f"grep '^serve_prefix:' {logpath} | tail -n 1"],
                       capture_output=True, text=True, timeout=15, env=ENV)
    m = re.search(r"cached=(\d+) lcp=(\d+) reuse=(\w+) start=(\d+) np=(\d+)", r.stdout)
    if not m:
        return None
    return {"cached": int(m.group(1)), "lcp": int(m.group(2)),
            "reuse": m.group(3) == "true", "start": int(m.group(4)), "np": int(m.group(5))}

def post(url, prompt, max_tokens):
    data = json.dumps({"prompt": prompt, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read().decode())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18090/chat")
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--log", default="/data/local/tmp/qwen4chat/qwen4-chat.log")
    ap.add_argument("--out", default="bench/agent_128k.csv")
    ap.add_argument("--json", default="bench/agent_128k.json")
    a = ap.parse_args()

    sampler = Sampler()
    msgs = []
    rows = []
    history = []
    stopped = None
    prev_reply = ""
    fields = ["turn", "added", "prompt_tokens", "reused", "new_tokens", "reuse", "lcp",
              "prefill_s", "decode_s", "total_s", "min_memavailable_mib", "reply_tokens",
              "reply_head"]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        f.flush()
        for t in range(1, a.turns + 1):
            if t > 1:
                msgs.append(("assistant", prev_reply))
            if t == 1:
                added = "user"
                msgs.append(("user", "Agent turn 1: Use the add tool with a=17 and b=25. Reply with only the tool call."))
            elif t % 2 == 0:
                added = "tool"
                res = 17 + 25 + t
                body = (f"Tool result add(turn={t}): {res}. " +
                        " ".join(filler(160)))
                msgs.append(("tool", body))
            else:
                added = "user"
                msgs.append(("user", f"Agent turn {t}: Continue the task with the earlier tool result and give the next step in one short sentence."))
            prompt = SYS + "".join(msg(r, x) for r, x in msgs) + GEN
            started = time.time()
            sampler.begin()
            row = {"turn": t, "added": added, "prompt_tokens": 0, "reused": 0, "new_tokens": 0,
                   "reuse": "no", "lcp": 0, "prefill_s": 0.0, "decode_s": 0.0, "total_s": 0.0,
                   "min_memavailable_mib": -1, "reply_tokens": 0, "reply_head": ""}
            try:
                r = post(a.url, prompt, a.max_tokens)
                time.sleep(1.0)
                min_avail = sampler.end()
                pf = read_prefix(a.log)
                if pf is None:
                    raise RuntimeError("no serve_prefix line in server log")
                pt = int(r.get("prompt_tokens", 0))
                rt = int(r.get("tokens", 0))
                ms = float(r.get("ms", 0.0))
                first_ms = float(r.get("first_token_ms", 0.0))
                pre_ms = float(r.get("prefill_ms", 0.0))
                reuse = bool(pf["reuse"]) and pf["start"] > 0
                reused = pf["start"] if reuse else 0
                new = max(0, pf["np"] - reused)
                reply = r.get("reply", "")
                row.update({"prompt_tokens": pt, "reused": reused, "new_tokens": new,
                            "reuse": "yes" if reuse else "no", "lcp": pf["lcp"],
                            "prefill_s": round(pre_ms / 1000.0, 2),
                            "decode_s": round(max(0.0, ms - first_ms) / 1000.0, 2),
                            "total_s": round(ms / 1000.0, 2),
                            "min_memavailable_mib": min_avail if min_avail is not None else -1,
                            "reply_tokens": rt,
                            "reply_head": " ".join(reply.split())[:120]})
                prev_reply = reply
                print(f"turn {t} {added}: prompt={pt} reused={reused} new={new} reuse={'yes' if reuse else 'no'} "
                      f"lcp={pf['lcp']} prefill={row['prefill_s']}s decode={row['decode_s']}s "
                      f"total={row['total_s']}s min_mem={row['min_memavailable_mib']}MiB reply_tok={rt}",
                      flush=True)
                w.writerow(row); f.flush()
                rows.append(row)
                if t > 1 and not reuse:
                    stopped = f"reuse broke at turn {t}"
                    print("STOP:", stopped, flush=True)
                    break
            except Exception as e:
                row["min_memavailable_mib"] = sampler.end() or -1
                row["reply_head"] = f"ERROR: {e}"[:120]
                w.writerow(row); f.flush()
                rows.append(row)
                stopped = f"turn {t} failed: {e}"
                print("STOP:", stopped, flush=True)
                break
    sampler.close()
    summary = {"turns": rows, "stopped": stopped,
               "elapsed_s": sum(r["total_s"] for r in rows)}
    json.dump(summary, open(a.json, "w"), indent=2)
    if stopped:
        raise SystemExit(2)

if __name__ == "__main__":
    main()
