#!/usr/bin/env python3
"""8-turn host SERVE session pair harness (no HTTP, direct Blood stdio)."""
import argparse, json, os, re, subprocess, threading, time

BASE_SYS = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
SYS = (BASE_SYS.replace("<|im_end|>\n",
       "\n\nTool add(a, b) adds two integers. To call it reply with only this form:\n"
       "<tool_call>\n<function=add>\n<parameter=a>\n17\n</parameter>\n"
       "<parameter=b>\n25\n</parameter>\n</function>\n</tool_call><|im_end|>\n"))
GEN = "<|im_start|>assistant\n thinking\n"

def msg(role, text):
    if role == "assistant":
        return "<|im_start|>assistant\n thinking\n" + text + "<|im_end|>\n"
    return f"<|im_start|>{role}\n{text}<|im_end|>\n"

def filler(nwords):
    base = "tool result ok path src module value checked line status pass "
    return (base * ((nwords // len(base.split())) + 1)).split()[:nwords]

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
                with open("/proc/meminfo") as f:
                    for line in f:
                        if line.startswith("MemAvailable:"):
                            mb = int(line.split()[1]) // 1024
                            with self.lock:
                                if self.active and (self.turn_min is None or mb < self.turn_min):
                                    self.turn_min = mb
                            break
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

class Serve:
    def __init__(self, binary, s1, s2, extra_env):
        env = dict(os.environ)
        env.update({"Q4_THREADS": "8", "Q4_ACCEL": "off", "Q4_PREFILL_BATCH": "1024",
                    "Q4_PROFILE": "1", "Q4_KV": "turbo4"})
        env.update(extra_env)
        self.p = subprocess.Popen([binary, s1, s2, "SERVE", "", "", "0"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, env=env)
        self.lines = []
        self.lock = threading.Lock()
        self.er = threading.Thread(target=self._read_err, daemon=True)
        self.er.start()
    def _read_err(self):
        for raw in iter(self.p.stderr.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            with self.lock:
                self.lines.append(line)
    def prefix_count(self):
        with self.lock:
            return len(self.lines)
    def wait_prefix(self, before, timeout=5.0):
        end = time.time() + timeout
        while time.time() < end:
            with self.lock:
                for line in reversed(self.lines[before:]):
                    if line.startswith("serve_prefix:"):
                        m = re.search(r"cached=(\d+) lcp=(\d+) reuse=(\w+) start=(\d+) np=(\d+)", line)
                        if m:
                            return {"cached": int(m.group(1)), "lcp": int(m.group(2)),
                                    "reuse": m.group(3) == "true", "start": int(m.group(4)),
                                    "np": int(m.group(5))}
            time.sleep(0.05)
        return None
    def request(self, prompt, max_tokens):
        b = prompt.encode()
        hdr = f"{max_tokens} {len(b)} 0 0\n".encode()
        self.p.stdin.write(hdr + b)
        self.p.stdin.flush()
        h = b""
        while not h.endswith(b"\n"):
            c = self.p.stdout.read(1)
            if not c:
                raise RuntimeError("server closed")
            h += c
        parts = h.decode(errors="replace").strip().split()
        if not parts or parts[0] != "OK" or len(parts) != 8:
            raise RuntimeError(f"bad response header {h!r}")
        vals = [int(x) for x in parts[1:]]
        ptok, rtok, enc_us, pre_us, first_us, total_us, reply_len = vals
        body = b""
        while len(body) < reply_len:
            c = self.p.stdout.read(reply_len - len(body))
            if not c:
                break
            body += c
        return {"prompt_tokens": ptok, "tokens": rtok, "encode_us": enc_us,
                "prefill_us": pre_us, "first_us": first_us, "total_us": total_us,
                "reply": body.decode("utf-8", "replace")}
    def close(self):
        try:
            self.p.stdin.close()
        except Exception:
            pass
        time.sleep(0.2)
        self.p.kill()
        try:
            self.p.wait(timeout=5)
        except Exception:
            pass

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--s1", required=True)
    ap.add_argument("--s2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args()
    extra_env = {}
    for kv in a.env:
        if "=" in kv:
            k, v = kv.split("=", 1)
            extra_env[k] = v
    sampler = Sampler()
    sv = Serve(a.binary, a.s1, a.s2, extra_env)
    msgs = []
    rows = []
    prev_reply = ""
    stopped = None
    for t in range(1, a.turns + 1):
        if t > 1:
            msgs.append(("assistant", prev_reply))
        if t == 1:
            added = "user"
            msgs.append(("user", "Agent turn 1: Use the add tool with a=17 and b=25. Reply with only the tool call."))
        elif t % 2 == 0:
            added = "tool"
            res = 17 + 25 + t
            body = (f"Tool result add(turn={t}): {res}. " + " ".join(filler(160)))
            msgs.append(("tool", body))
        else:
            added = "user"
            msgs.append(("user", f"Agent turn {t}: Continue the task with the earlier tool result and give the next step in one short sentence."))
        prompt = SYS + "".join(msg(r, x) for r, x in msgs) + GEN
        before = sv.prefix_count()
        sampler.begin()
        started = time.time()
        row = {"turn": t, "added": added, "prompt_tokens": 0, "reused": 0, "new_tokens": 0,
               "reuse": "no", "lcp": 0, "prefill_s": 0.0, "decode_s": 0.0, "total_s": 0.0,
               "min_memavailable_mib": -1, "reply_tokens": 0, "reply_head": ""}
        try:
            r = sv.request(prompt, a.max_tokens)
            time.sleep(0.2)
            min_avail = sampler.end()
            pf = sv.wait_prefix(before)
            if pf is None:
                raise RuntimeError("no serve_prefix line in server log")
            pt = int(r.get("prompt_tokens", 0)); rt = int(r.get("tokens", 0))
            pre_us = float(r.get("prefill_us", 0)); first_us = float(r.get("first_us", 0)); total_us = float(r.get("total_us", 0))
            reuse = bool(pf["reuse"]) and pf["start"] > 0
            reused = pf["start"] if reuse else 0
            new = max(0, pf["np"] - reused)
            reply = r.get("reply", "")
            row.update({"prompt_tokens": pt, "reused": reused, "new_tokens": new,
                        "reuse": "yes" if reuse else "no", "lcp": pf["lcp"],
                        "prefill_s": round(pre_us / 1e6, 2),
                        "decode_s": round(max(0.0, (total_us - first_us)) / 1e6, 2),
                        "total_s": round(total_us / 1e6, 2),
                        "min_memavailable_mib": min_avail if min_avail is not None else -1,
                        "reply_tokens": rt, "reply_head": " ".join(reply.split())[:120]})
            prev_reply = reply
            print(f"turn {t} {added}: prompt={pt} reused={reused} new={new} reuse={'yes' if reuse else 'no'} lcp={pf['lcp']} prefill={row['prefill_s']}s decode={row['decode_s']}s total={row['total_s']}s min_mem={row['min_memavailable_mib']}MiB reply_tok={rt}", flush=True)
            rows.append(row)
            if t > 1 and not reuse:
                stopped = f"reuse broke at turn {t}"
                print("STOP:", stopped, flush=True)
                break
        except Exception as e:
            row["min_memavailable_mib"] = sampler.end() or -1
            row["reply_head"] = f"ERROR: {e}"[:120]
            rows.append(row)
            stopped = f"turn {t} failed: {e}"
            print("STOP:", stopped, flush=True)
            break
    sampler.close()
    sv.close()
    elapsed = sum(r["total_s"] for r in rows)
    prefill = sum(r["prefill_s"] for r in rows)
    decode = sum(r["decode_s"] for r in rows)
    minmem = min([r["min_memavailable_mib"] for r in rows if r["min_memavailable_mib"] >= 0] or [-1])
    summary = {"turns": rows, "stopped": stopped, "elapsed_s": round(elapsed, 2),
               "prefill_s": round(prefill, 2), "decode_s": round(decode, 2),
               "min_memavailable_mib": minmem}
    with open(a.out, "w") as f:
        f.write("turn,added,prompt_tokens,reused,new_tokens,reuse,lcp,prefill_s,decode_s,total_s,min_memavailable_mib,reply_tokens,reply_head\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ["turn","added","prompt_tokens","reused","new_tokens","reuse","lcp","prefill_s","decode_s","total_s","min_memavailable_mib","reply_tokens","reply_head"]) + "\n")
    with open(a.json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"SUMMARY elapsed={elapsed:.2f} prefill={prefill:.2f} decode={decode:.2f} minmem={minmem} stopped={stopped}", flush=True)
    if stopped:
        raise SystemExit(2)

if __name__ == "__main__":
    main()
