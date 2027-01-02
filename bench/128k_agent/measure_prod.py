"""One short and one long fixed request to the production A server on :8090."""
import json
import subprocess
import sys
import threading
import time
import urllib.request

ADB = r"C:/Users/Yoav/android-toolchain/sdk/platform-tools/adb.exe"
SERIAL = "192.168.1.147:5555"
URL = "http://127.0.0.1:8090/chat"
OUT = "bench/q4pick/fixed_prod_r4.log"


def sample():
    cmd = (
        'T=$(cat /sys/class/power_supply/battery/temp); '
        'M=$(awk "/MemAvailable/{print \\$2}" /proc/meminfo); '
        'P=$(pidof qwen4_stack_a16k 2>/dev/null | tr " " "\\n" | head -1); '
        'if [ -n "$P" ]; then R=$(awk "/VmRSS/{print \\$2}" /proc/$P/status); '
        'W=$(awk "/VmHWM/{print \\$2}" /proc/$P/status); else R=0; W=0; fi; '
        'B=$(cat /sys/class/thermal/thermal_zone108/temp 2>/dev/null || echo 0); '
        'F=$(cat /sys/class/thermal/thermal_zone107/temp 2>/dev/null || echo 0); '
        'echo "$T $M $R $W $B $F"'
    )
    out = subprocess.check_output(
        ["adb", "-s", SERIAL, "shell", cmd], text=True, timeout=10
    ).strip()
    t, m, r, w, b, f = [int(x) for x in out.split()]
    return {
        "temp_c": t / 10.0,
        "memavail_mib": m // 1024,
        "rss_mib": r // 1024,
        "hwm_mib": w // 1024,
        "back_temp_c": b / 1000.0,
        "front_temp_c": f / 1000.0,
    }


def peak(samples):
    return {
        "temp_c": max(s["temp_c"] for s in samples),
        "rss_mib": max(s["rss_mib"] for s in samples),
        "hwm_mib": max(s["hwm_mib"] for s in samples),
        "memavail_mib": min(s["memavail_mib"] for s in samples),
        "back_temp_c": max(s["back_temp_c"] for s in samples),
        "front_temp_c": max(s["front_temp_c"] for s in samples),
    }


def request(name, prompt, max_tokens):
    samples = []
    stop = threading.Event()

    def poll():
        while not stop.is_set():
            try:
                samples.append(sample())
            except Exception as exc:
                print("sample error:", exc, file=sys.stderr)
            stop.wait(1.0)

    start_env = sample()
    th = threading.Thread(target=poll, daemon=True)
    th.start()
    body = json.dumps({"prompt": prompt, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(
        URL, data=body, headers={"Content-Type": "application/json"}
    )
    wall0 = time.time()
    err = None
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read().decode())
    except Exception as exc:
        err = str(exc)
        data = {}
    wall = time.time() - wall0
    stop.set()
    th.join(timeout=2)
    end_env = sample()
    samples.append(end_env)
    decode_tps = None
    if data.get("tokens", 0) > 1 and data.get("ms", 0) > data.get("first_token_ms", 0):
        decode_tps = round(
            (data["tokens"] - 1) * 1000.0 / (data["ms"] - data["first_token_ms"]), 3
        )
    rec = {
        "name": name,
        "wall_s": round(wall, 2),
        "err": err,
        "reply": data.get("reply"),
        "tokens": data.get("tokens"),
        "first_token_ms": data.get("first_token_ms"),
        "prefill_ms": data.get("prefill_ms"),
        "prefill_tokens_per_s": data.get("prefill_tokens_per_s"),
        "decode_tok_s": decode_tps,
        "prompt_tokens": data.get("prompt_tokens"),
        "start_env": start_env,
        "end_env": end_env,
        "peak": peak(samples),
        "samples": len(samples),
    }
    print(json.dumps(rec), flush=True)
    return rec


def main():
    sys_prompt = "You are a concise assistant. Use plain text only. Answer in one short sentence."
    short = sys_prompt + "\n\nWhat is 2+2? Reply with just the number."
    notes = " ".join(
        f"Note {i}: project module entry {i} was checked and marked pass in src."
        for i in range(1, 33)
    )
    long_prompt = (
        sys_prompt
        + "\n\nLong prefill probe q4pick. Project notes: "
        + notes
        + "\nQuestion: Reply with one short sentence about the project notes."
    )
    recs = [
        request("short", short, 48),
        request("long", long_prompt, 24),
    ]
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
