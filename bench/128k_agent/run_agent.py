"""One growing multi-turn coding-agent session against the spare qwen4 server.

This script is run on the host. It talks to the phone through an adb forward
on 127.0.0.1:18081, sends one rendered Qwen transcript per turn, samples the
phone during each request, and writes transcripts, logs and a CSV under
bench/128k_agent/.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request

ADB = r"C:/Users/Yoav/android-toolchain/sdk/platform-tools/adb.exe"
SERIAL = "192.168.1.147:5555"
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")

SYS = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
GEN = "<|im_start|>assistant\n thinking</think>\n"


def msg(role, text):
    if role == "assistant":
        return "<|im_start|>assistant\n thinking</think>\n" + text + "<|im_end|>\n"
    return f"<|im_start|>{role}\n{text}<|im_end|>\n"


def adb_shell(cmd, timeout=30):
    return subprocess.check_output(
        [ADB, "-s", SERIAL, "shell", cmd],
        text=True,
        timeout=timeout,
        env=ENV,
        stderr=subprocess.DEVNULL,
    )


def sample(binname):
    cmd = (
        'T=$(cat /sys/class/power_supply/battery/temp); '
        'M=$(awk "/MemAvailable/{print \\$2}" /proc/meminfo); '
        "P=$(ps -A -o PID,ARGS | grep '" + binname + "' | grep -v grep | grep SERVE | awk '{print $1}' | head -1); "
        'if [ -n "$P" ]; then R=$(awk "/VmRSS/{print \\$2}" /proc/$P/status 2>/dev/null); '
        'W=$(awk "/VmHWM/{print \\$2}" /proc/$P/status 2>/dev/null); else R=0; W=0; fi; '
        'B=$(cat /sys/class/thermal/thermal_zone108/temp 2>/dev/null || echo 0); '
        'F=$(cat /sys/class/thermal/thermal_zone107/temp 2>/dev/null || echo 0); '
        'C7=$(cat /sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq 2>/dev/null || echo 0); '
        'C0=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null || echo 0); '
        'ST=$(cat /sys/class/power_supply/battery/status 2>/dev/null || echo x); '
        'echo "$T $M ${R:-0} ${W:-0} $B $F $C7 $C0 $ST"'
    )
    out = adb_shell(cmd, timeout=15).strip()
    parts = out.split()
    return {
        "temp_c": int(parts[0]) / 10.0,
        "memavail_mib": int(parts[1]) // 1024,
        "rss_mib": int(parts[2]) // 1024,
        "hwm_mib": int(parts[3]) // 1024,
        "back_temp_c": int(parts[4]) / 1000.0,
        "front_temp_c": int(parts[5]) / 1000.0,
        "cpu7_khz": int(parts[6]),
        "cpu0_khz": int(parts[7]),
        "battery_status": parts[8],
    }


def thermal_status():
    try:
        out = adb_shell("dumpsys thermalservice | grep -m1 'Thermal Status' || true", timeout=15)
        m = re.search(r"Thermal Status:\s*(\d+)", out)
        return int(m.group(1)) if m else -1
    except Exception:
        return -1


def peak(samples):
    if not samples:
        return {}
    return {
        "temp_c": max(s["temp_c"] for s in samples),
        "rss_mib": max(s["rss_mib"] for s in samples),
        "hwm_mib": max(s["hwm_mib"] for s in samples),
        "memavail_mib": min(s["memavail_mib"] for s in samples),
        "back_temp_c": max(s["back_temp_c"] for s in samples),
        "front_temp_c": max(s["front_temp_c"] for s in samples),
        "cpu7_khz_max": max(s["cpu7_khz"] for s in samples),
        "cpu7_khz_min": min(s["cpu7_khz"] for s in samples if s["cpu7_khz"] > 0) if any(s["cpu7_khz"] > 0 for s in samples) else 0,
    }


def read_prefix(logpath):
    last = None
    try:
        out = adb_shell(f"tail -n 200 {logpath.lstrip('/')}", timeout=30)
        for line in out.splitlines():
            m = re.search(r"cached=(\d+) lcp=(\d+) reuse=(\w+) start=(\d+) np=(\d+)", line)
            if line.startswith("serve_prefix:") and m:
                last = {
                    "cached": int(m.group(1)),
                    "lcp": int(m.group(2)),
                    "reuse": m.group(3) == "true",
                    "start": int(m.group(4)),
                    "np": int(m.group(5)),
                }
    except Exception as exc:
        print("prefix read error:", exc, flush=True)
    return last


def post(url, prompt, max_tokens, timeout=21600):
    data = json.dumps({"prompt": prompt, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode()
    return json.loads(raw), time.time() - t0


def make_words(kind, n, salt=0):
    """Build roughly n words of plausible tool/user context."""
    out = []
    i = 1
    while len(out) < n:
        k = i + salt * 1000
        if kind == "code":
            block = (
                f"--- src/pricing/rules_{k % 97}.py ---\n"
                f"def apply_rule_{k}(amount, code):\n"
                f"    # rule {k}: check code, apply percent, keep rounding before tax\n"
                f"    if code == 'TEAM{5 + (k % 7)}':\n"
                f"        discount = (amount * {5 + (k % 9)}) // 100\n"
                f"        return max(0, amount - discount)\n"
                f"    return amount\n"
            )
        elif kind == "pytest":
            block = (
                f"tests/test_pricing_{k % 53}.py::test_rule_{k} PASSED "
                f"amount={100 + (k * 7) % 900} code=TEAM{5 + (k % 7)} "
                f"expected={k % 17} status=pass\n"
            )
        elif kind == "log":
            block = (
                f"2027-01-02T04:{k % 60:02d}:{k % 59:02d}Z INFO checkout service "
                f"pricing module cart_{k % 71} request_id=req-{k:05d} "
                f"status=pass latency_ms={(k * 13) % 400} floor_check=ok\n"
            )
        elif kind == "review":
            block = (
                f"Review comment {k} on src/checkout/cart_{k % 89}.py line {k % 400}: "
                f"keep rounding before tax, clamp discounted amount at zero, "
                f"and add a regression test for rule {k}.\n"
            )
        else:
            block = (
                f"Project context entry {k}: module src/pricing/part_{k % 67}.py "
                f"was checked, tests pass, and the status is pass.\n"
            )
        out.extend(block.split())
        i += 1
    return " ".join(out[:n])


def first_turn_text():
    return (
        "You are a coding assistant working in the repo. Read the small file below.\n"
        "Make this change: in apply_promo_v7, keep old behavior, make code SAVE10 give "
        "10 percent off, add VIP20 for 20 percent off, and floor the result at 0. "
        "Reply with the updated function only, then stop.\n\n"
        "File: src/pricing/apply_promo_v7.py\n"
        "```python\n"
        "def apply_promo_v7(amount, code):\n"
        "    if amount < 0:\n"
        "        raise ValueError('negative amount')\n"
        "    if code == 'WELCOME5':\n"
        "        return amount - (amount * 5 // 100)\n"
        "    if code == 'OLD15':\n"
        "        return amount - (amount * 15 // 100)\n"
        "    return amount\n"
        "```\n"
        "Context: the pricing service imports this function from the checkout path. "
        "Keep the function name and the two-argument signature unchanged. "
        "Add a short comment above each new code branch. "
        "Only show the function body in your reply.\n"
    )


TURNS = [
    {"kind": "first", "role": "user", "max_tokens": 128},
    {"kind": "pytest", "role": "tool", "max_tokens": 48,
     "task": "The test run after your patch failed. Read the test file and pytest output below. Tell me the failing case and the fix in two short sentences."},
    {"kind": "code", "role": "tool", "max_tokens": 48,
     "task": "Here are the pricing rules and legacy modules from the repo. Check whether your function should reuse any helper from these files. Reply in two short sentences."},
    {"kind": "log", "role": "tool", "max_tokens": 48,
     "task": "Here is the checkout service log and stack trace from a zero-floor test. Diagnose the bug and reply with the fix in two short sentences."},
    {"kind": "review", "role": "user", "max_tokens": 48,
     "task": "The team left the code review comments below on the pricing change. Address the most important comment and reply in two short sentences."},
    {"kind": "code", "role": "tool", "max_tokens": 48,
     "task": "Here is the config and documentation snapshot for the pricing module. Say what test command or doc update should follow in two short sentences."},
    {"kind": "pytest", "role": "tool", "max_tokens": 48,
     "task": "Here is the wider test matrix and benchmark log. State whether the change is ready to merge in two short sentences."},
    {"kind": "log", "role": "tool", "max_tokens": 48,
     "task": "Here is the coverage report and module inventory for the checkout package. Give the next step in two short sentences."},
    {"kind": "review", "role": "user", "max_tokens": 48,
     "task": "These are the final integration notes from the team. Reply with one short sentence on the remaining risk."},
    {"kind": "recall", "role": "user", "max_tokens": 48,
     "task": "Before we finish, answer from the first message only: what was the original function name, which new discount code did I ask you to add first, and what floor value did I ask for? Answer in one short sentence."},
]


def target_list(size):
    if size == 32768:
        mids = [4200, 7900, 11600, 15300, 19000, 22700, 26400, 30000]
    elif size == 65536:
        mids = [8200, 15800, 23400, 31000, 38600, 46200, 53800, 60000]
    else:
        mids = [16000, 31500, 47000, 62500, 78000, 93500, 109000, 121500]
    return [640] + mids + [0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:18081/chat")
    ap.add_argument("--outdir", default="bench/128k_agent")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    tag = args.tag or str(args.size)
    os.makedirs(args.outdir, exist_ok=True)
    targets = target_list(args.size)
    csv_path = os.path.join(args.outdir, f"agent_{tag}_turns.csv")
    tpath = os.path.join(args.outdir, f"transcript_{tag}.txt")
    jpath = os.path.join(args.outdir, f"transcript_{tag}.jsonl")
    fields = [
        "turn", "role", "kind", "prompt_tokens", "reused_tokens", "new_tokens",
        "reuse", "lcp", "encode_ms", "prefill_ms", "first_token_ms",
        "prefill_tok_s_new", "decode_tok_s", "prompt_eval_tok_s",
        "turn_wall_s", "reply_tokens", "peak_rss_mib", "peak_hwm_mib",
        "min_memavail_mib", "peak_temp_c", "peak_back_temp_c",
        "peak_front_temp_c", "min_cpu7_khz", "thermal_status", "samples", "recall_pass", "reply_head",
    ]
    stop = threading.Event()
    samples = []
    active = False
    session_start = sample(args.bin)
    min_all = session_start["memavail_mib"]
    peak_rss = session_start["rss_mib"]
    peak_hwm = session_start["hwm_mib"]
    peak_temp = session_start["temp_c"]

    def poll():
        nonlocal min_all, peak_rss, peak_hwm, peak_temp
        while not stop.is_set():
            try:
                s = sample(args.bin)
                if active:
                    samples.append(s)
                    min_all = min(min_all, s["memavail_mib"])
                    peak_rss = max(peak_rss, s["rss_mib"])
                    peak_hwm = max(peak_hwm, s["hwm_mib"])
                    peak_temp = max(peak_temp, s["temp_c"])
            except Exception:
                pass
            stop.wait(3.0)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    rows = []
    hist = []  # (role, text)
    prev_prompt_tokens = 0
    prev_reply = ""
    prev_reply_tokens = 0
    calib = 1.0
    stopped = None
    recall_pass = None
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        w = csv.DictWriter(cf, fieldnames=fields)
        w.writeheader()
        cf.flush()
        for ti, spec in enumerate(TURNS, 1):
            if ti > 1:
                hist.append(("assistant", prev_reply))
            target = targets[ti - 1]
            words_added = 0
            if spec["kind"] == "first":
                body = first_turn_text()
            elif spec["kind"] == "recall":
                body = spec["task"]
            else:
                max_tokens = spec["max_tokens"]
                # need new tokens to hit the absolute target for this turn
                need = max(50, target - prev_prompt_tokens - prev_reply_tokens - 140)
                words_added = max(40, int(need * calib))
                context = make_words(spec["kind"], words_added, salt=ti)
                body = spec["task"] + "\n\n--- tool/context ---\n" + context
            max_tokens = spec["max_tokens"]
            hist.append((spec["role"], body))
            prompt = SYS + "".join(msg(r, x) for r, x in hist) + GEN
            active = True
            samples = []
            turn_start = sample(args.bin)
            row = {k: "" for k in fields}
            row.update({"turn": ti, "role": spec["role"], "kind": spec["kind"],
                        "prompt_tokens": 0, "reused_tokens": 0, "new_tokens": 0,
                        "reuse": "", "lcp": 0, "encode_ms": 0.0, "prefill_ms": 0.0,
                        "first_token_ms": 0.0, "prefill_tok_s_new": 0.0,
                        "decode_tok_s": 0.0, "prompt_eval_tok_s": 0.0,
                        "turn_wall_s": 0.0, "reply_tokens": 0,
                        "peak_rss_mib": 0, "peak_hwm_mib": 0, "min_memavail_mib": 0,
                        "peak_temp_c": 0.0, "peak_back_temp_c": 0.0,
                        "peak_front_temp_c": 0.0, "min_cpu7_khz": 0, "thermal_status": "", "samples": 0,
                        "recall_pass": "", "reply_head": ""})
            err = None
            try:
                print(f"[{tag}] turn {ti} {spec['kind']} target={target} sending...", flush=True)
                resp, wall = post(args.url, prompt, max_tokens)
                reply = resp.get("reply", "")
                pt = int(resp.get("prompt_tokens", 0))
                rt = int(resp.get("tokens", 0))
                ms = float(resp.get("ms", 0.0))
                first_ms = float(resp.get("first_token_ms", 0.0))
                pre_ms = float(resp.get("prefill_ms", 0.0))
                enc_ms = float(resp.get("encode_ms", 0.0))
                pf = read_prefix(args.log)
                if pf is None:
                    raise RuntimeError("no serve_prefix in log")
                reuse = bool(pf["reuse"]) and pf["start"] > 0
                reused = pf["start"] if reuse else 0
                new = max(0, pf["np"] - reused)
                decode_tps = 0.0
                if rt > 1 and ms > first_ms:
                    decode_tps = (rt - 1) * 1000.0 / (ms - first_ms)
                pre_new_tps = new * 1000.0 / pre_ms if pre_ms > 0 else 0.0
                pre_all_tps = pt * 1000.0 / pre_ms if pre_ms > 0 else 0.0
                if ti > 1 and spec["kind"] != "recall":
                    added_tokens = max(1, pt - prev_prompt_tokens)
                    avg_words = len(prompt.split())
                    prev_words = len(hist and "" or "")
                    # calibrate only roughly from the new context size
                    if words_added > 0:
                        filler_tokens = max(1, added_tokens - prev_reply_tokens)
                        calib = max(0.2, min(3.0, 0.5 * calib + 0.5 * (words_added / filler_tokens)))
                end_s = sample(args.bin)
                samples.append(end_s)
                active = False
                pk = peak(samples)
                row.update({
                    "prompt_tokens": pt, "reused_tokens": reused, "new_tokens": new,
                    "reuse": "yes" if reuse else "no", "lcp": pf["lcp"],
                    "encode_ms": round(enc_ms, 1), "prefill_ms": round(pre_ms, 1),
                    "first_token_ms": round(first_ms, 1),
                    "prefill_tok_s_new": round(pre_new_tps, 3),
                    "decode_tok_s": round(decode_tps, 3),
                    "prompt_eval_tok_s": round(pre_all_tps, 3),
                    "turn_wall_s": round(wall, 2), "reply_tokens": rt,
                    "peak_rss_mib": pk.get("rss_mib", 0),
                    "peak_hwm_mib": pk.get("hwm_mib", 0),
                    "min_memavail_mib": pk.get("memavail_mib", 0),
                    "peak_temp_c": pk.get("temp_c", 0.0),
                    "peak_back_temp_c": pk.get("back_temp_c", 0.0),
                    "peak_front_temp_c": pk.get("front_temp_c", 0.0),
                    "min_cpu7_khz": pk.get("cpu7_khz_min", 0),
                    "thermal_status": thermal_status(),
                    "samples": len(samples),
                })
                if spec["kind"] == "recall":
                    low = reply.lower()
                    ok = ("apply_promo_v7" in low and "save10" in low and
                          re.search(r"(floor[^0-9]{0,20}(0|zero)|\b(0|zero)\b)", low) is not None)
                    recall_pass = bool(ok)
                    row["recall_pass"] = "yes" if ok else "no"
                row["reply_head"] = " ".join(reply.split())[:180]
                prev_prompt_tokens = pt
                prev_reply_tokens = rt
                prev_reply = reply
                print(f"[{tag}] turn {ti}: prompt={pt} reused={reused} new={new} "
                      f"reuse={'yes' if reuse else 'no'} first={first_ms:.1f}ms "
                      f"prefill={pre_ms:.1f}ms new_tps={pre_new_tps:.2f} "
                      f"decode={decode_tps:.2f}t/s wall={wall:.1f}s reply={rt}t "
                      f"mem={row['min_memavail_mib']}MiB temp={row['peak_temp_c']}C "
                      f"recall={row['recall_pass']}", flush=True)
                with open(tpath, "a", encoding="utf-8", newline="\n") as tf:
                    tf.write(f"\n===== TURN {ti} {spec['kind']} ({spec['role']}) =====\n")
                    tf.write(f"target_tokens={target} prompt_tokens={pt} new_tokens={new} "
                             f"reused_tokens={reused} reuse={'yes' if reuse else 'no'} "
                             f"lcp={pf['lcp']} wall_s={wall:.2f}\n")
                    tf.write("--- PROMPT ---\n")
                    tf.write(prompt)
                    tf.write("\n--- REPLY ---\n")
                    tf.write(reply + "\n")
                with open(jpath, "a", encoding="utf-8", newline="\n") as jf:
                    jf.write(json.dumps({
                        "turn": ti, "kind": spec["kind"], "role": spec["role"],
                        "target_tokens": target, "prompt_tokens": pt, "new_tokens": new,
                        "reused_tokens": reused, "reply_tokens": rt, "wall_s": round(wall, 2),
                        "reply": reply, "row": row,
                    }) + "\n")
                if ti > 1 and not reuse:
                    stopped = f"reuse broke at turn {ti}"
                    print(f"[{tag}] STOP: {stopped}", flush=True)
            except Exception as exc:
                active = False
                err = str(exc)
                row["reply_head"] = f"ERROR: {err}"[:180]
                stopped = f"turn {ti} failed: {err}"
                print(f"[{tag}] ERROR turn {ti}: {err}", flush=True)
                with open(os.path.join(args.outdir, f"run_{tag}.log"), "a", encoding="utf-8") as lf:
                    lf.write(f"ERROR turn {ti}: {err}\n")
            w.writerow(row)
            cf.flush()
            rows.append(row)
            if stopped:
                break
    stop.set()
    th.join(timeout=2)
    summary = {
        "size": args.size, "tag": tag, "bin": args.bin,
        "turns_done": len(rows), "stopped": stopped,
        "starting_temp_c": session_start["temp_c"],
        "starting_memavail_mib": session_start["memavail_mib"],
        "session_peak_rss_mib": peak_rss, "session_peak_hwm_mib": peak_hwm,
        "session_min_memavail_mib": min_all, "session_peak_temp_c": peak_temp,
        "recall_pass": recall_pass,
        "rows": rows,
    }
    with open(os.path.join(args.outdir, f"summary_{tag}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2)
    print(f"[{tag}] DONE turns={len(rows)} stopped={stopped} start_temp={session_start['temp_c']} "
          f"peak_temp={peak_temp} peak_rss={peak_rss} min_mem={min_all} recall={recall_pass}", flush=True)


if __name__ == "__main__":
    main()
