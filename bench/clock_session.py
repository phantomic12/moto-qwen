#!/usr/bin/env python3
"""Run one 10-turn agent HTTP session on a spare phone server with clock telemetry.

Uses the production binary SHA /data/local/tmp/qwen4_stack_16k_cache and the
production flags, on 127.0.0.1:18081 (forwarded to host tcp:18091). Applies
clock/charge via the root helper request file /data/local/tmp/q4clock/req.
"""
import argparse
import csv
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.request

ADB = ["/home/yoav/platform-tools/adb", "-s", os.environ.get("Q4_ADB_SERIAL", "192.168.1.147:5555")]
PHONE = "/data/local/tmp"
QQ = PHONE + "/qwen4chat"
SERVER = QQ + "/qwen4-chat-server"
BLOOD = PHONE + "/qwen4_stack_16k_cache"
TEST = PHONE + "/q4clock"
M1 = PHONE + "/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
M2 = PHONE + "/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
BASE_SYS = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
GEN = "<|im_start|>assistant\n" + "<" + "think" + ">" + "</" + "think" + ">" + "\n"
SYS = BASE_SYS.replace("<|im_end|>\n",
    "\n\nTool add(a, b) adds two integers. To call it reply with only this form:\n"
    "<tool_call>\n<function=add>\n<parameter=a>\n17\n</parameter>\n"
    "<parameter=b>\n25\n</parameter>\n</function>\n</tool_call><|im_end|>\n")
DEFAULT_TARGETS = [500, 1300, 2200, 3100, 4000, 4900, 5800, 6700, 7400, 7900]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")


def adb_shell(cmd, timeout=60):
    return subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True,
                          timeout=timeout, env=ENV)


def msg(role, text):
    if role == "assistant":
        return "<|im_start|>assistant\n" + "<" + "think" + ">" + "</" + "think" + ">" + "\n" + text + "<|im_end|>\n"
    return f"<|im_start|>{role}\n{text}<|im_end|>\n"


def filler(nwords):
    base = "tool result ok path src module value checked line status pass "
    return (base * ((nwords // len(base.split())) + 1)).split()[:nwords]


def read_env():
    cmd = ("t=$(cat /sys/class/power_supply/battery/temp 2>/dev/null); "
           "c=$(cat /sys/class/power_supply/battery/current_now 2>/dev/null); "
           "s=$(cat /sys/class/power_supply/battery/status 2>/dev/null); "
           "cl=$(cat /sys/class/power_supply/battery/charge_control_limit 2>/dev/null); "
           "m0=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null); "
           "m3=$(cat /sys/devices/system/cpu/cpu3/cpufreq/scaling_max_freq 2>/dev/null); "
           "m7=$(cat /sys/devices/system/cpu/cpu7/cpufreq/scaling_max_freq 2>/dev/null); "
           "cap=$(cat /sys/class/power_supply/battery/capacity 2>/dev/null); "
           "echo \"$t $c $s $cl $m0 $m3 $m7 $cap\"")
    out = adb_shell(cmd, timeout=10).stdout.strip().split()
    if len(out) < 8:
        raise RuntimeError("read_env failed: " + repr(out))
    try:
        batt_c = int(out[0]) / 10.0
    except ValueError:
        batt_c = None
    try:
        cur = int(out[1])
    except ValueError:
        cur = None
    try:
        cap = int(out[7])
    except ValueError:
        cap = None
    return {"batt_c": batt_c, "cur_ua": cur, "status": out[2],
            "charge_limit": out[3], "little_max": out[4], "mid_max": out[5], "cpu7_max": out[6],
            "capacity": cap}


def root_req(little, mid, cpu7, charge, timeout=30):
    adb_shell(f"rm -f {TEST}/ack")
    adb_shell(f"echo 'set {little} {mid} {cpu7} {charge}' > {TEST}/req")
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        last = adb_shell(f"cat {TEST}/ack 2>/dev/null").stdout.strip()
        if last.startswith("ok ") and f"charge={charge}" in last:
            return last
        time.sleep(0.3)
    raise RuntimeError(f"root helper did not apply set {little} {mid} {cpu7} {charge}: {last!r}")


def read_mem():
    try:
        out = adb_shell("grep MemAvailable /proc/meminfo", timeout=10).stdout
        for line in out.splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except Exception:
        pass
    return -1


def read_prefix(logpath):
    last = None
    for _ in range(4):
        try:
            r = adb_shell(f"tail -n 400 {logpath}", timeout=20)
            for line in r.stdout.splitlines():
                m = re.search(r"cached=(\d+) lcp=(\d+) reuse=(\w+) start=(\d+) np=(\d+)", line)
                if line.startswith("serve_prefix:") and m:
                    last = {"cached": int(m.group(1)), "lcp": int(m.group(2)),
                            "reuse": m.group(3) == "true", "start": int(m.group(4)), "np": int(m.group(5))}
            if last is not None:
                return last
        except Exception:
            pass
        time.sleep(0.5)
    return last


def parse_add_call(reply):
    a = re.search(r"<parameter=a>\s*(-?\d+)\s*</parameter>", reply, re.S)
    b = re.search(r"<parameter=b>\s*(-?\d+)\s*</parameter>", reply, re.S)
    if not a or not b or "<function=add>" not in reply:
        return None
    return int(a.group(1)), int(b.group(1))


def post(url, prompt, max_tokens):
    data = json.dumps({"prompt": prompt, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=7200) as resp:
        raw = resp.read().decode()
    return json.loads(raw), time.perf_counter() - t0


def start_server(tag, port=18091):
    kvdir = f"{TEST}/kv_{tag}_{int(time.time())}"
    log = f"{TEST}/server_{tag}.log"
    pidf = f"{TEST}/server_{tag}.pid"
    adb_shell(f"rm -rf {shlex.quote(kvdir)} {shlex.quote(log)} {shlex.quote(pidf)}; mkdir -p {shlex.quote(kvdir)}")
    env = {
        "LLAMA_CTX": "16384", "Q4_ACCEL": "off", "Q4_ATTN_NPU": "0", "Q4_FFN_NPU": "0",
        "Q4_FULL_ATTN_NPU": "0", "Q4_QKV_NPU": "0", "Q4_MOE_NPU": "0", "Q4_GPU_LWS": "64",
        "Q4_GPU_TB": "4", "Q4_KV": "q8_0", "Q4_KV_DIR": kvdir, "Q4_PREFILL_BATCH": "1024",
    }
    envs = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    start = (f"cd {QQ} && env {envs} nohup {SERVER} -listen 127.0.0.1:18081 "
             f"-blood {shlex.quote(BLOOD)} -shard1 {shlex.quote(M1)} -shard2 {shlex.quote(M2)} "
             f">{shlex.quote(log)} 2>&1 </dev/null & echo $! > {shlex.quote(pidf)}")
    try:
        adb_shell(start, timeout=5)
    except subprocess.TimeoutExpired:
        pass
    ok = False
    for _ in range(120):
        p = adb_shell("curl -s -m 2 http://127.0.0.1:18081/healthz", timeout=10)
        if "ok" in (p.stdout or ""):
            ok = True
            break
        time.sleep(0.5)
    if not ok:
        raise RuntimeError("test server did not become healthy")
    subprocess.run(ADB + ["forward", f"tcp:{port}", "tcp:18081"], capture_output=True, env=ENV)
    return kvdir, log, pidf


def stop_server(port=18091):
    ps = adb_shell("ps -ef", timeout=15).stdout.splitlines()
    procs = []
    for line in ps:
        parts = line.split()
        if len(parts) >= 3 and parts[1].isdigit() and parts[2].isdigit():
            procs.append((int(parts[1]), int(parts[2]), " ".join(parts[7:] if len(parts) > 7 else parts[3:])))
    roots = {pid for pid, ppid, cmd in procs if "qwen4-chat-server" in cmd and "127.0.0.1:18081" in cmd}
    kill = set(roots)
    changed = True
    while changed:
        changed = False
        for pid, ppid, cmd in procs:
            if ppid in kill and pid not in kill:
                kill.add(pid)
                changed = True
    if kill:
        pids = " ".join(str(p) for p in kill)
        adb_shell(f"kill {pids} 2>/dev/null || true; sleep 0.5; kill -9 {pids} 2>/dev/null || true", timeout=15)
    subprocess.run(ADB + ["forward", "--remove", f"tcp:{port}"], capture_output=True, env=ENV)


def wait_cool(cool_to, charge, little, mid, cpu7, max_wait=900, expect=None):
    deadline = time.time() + max_wait
    last_print = 0
    while True:
        e = read_env()
        now = time.time()
        if now - last_print >= 15:
            print(f"cool wait: batt={e['batt_c']}C status={e['status']} charge_limit={e['charge_limit']} caps={e['little_max']},{e['mid_max']},{e['cpu7_max']}", flush=True)
            last_print = now
        root_req(little, mid, cpu7, charge)
        if e["batt_c"] is not None and e["batt_c"] <= cool_to:
            time.sleep(1.5)
            e2 = read_env()
            if expect is None:
                expect = (little, mid, cpu7)
            caps_ok = (e2["little_max"] == str(expect[0]) and e2["mid_max"] == str(expect[1]) and e2["cpu7_max"] == str(expect[2]))
            if e2["batt_c"] is not None and e2["batt_c"] <= cool_to and caps_ok:
                return e2
            print(f"cool wait: recheck caps={e2['little_max']},{e2['mid_max']},{e2['cpu7_max']} expected={expect}", flush=True)
        if now >= deadline:
            raise RuntimeError(f"cool wait timed out at batt={e['batt_c']}C")
        time.sleep(5)


def run_session(a):
    targets = [int(x) for x in a.targets.split(",")]
    tag = a.tag or a.setting
    little, mid, cpu7 = [int(x) for x in a.caps.split(",")]
    expect = tuple(int(x) for x in (a.expect_caps or a.caps).split(",")) if (a.expect_caps or a.caps).count(",") == 2 else (little, mid, cpu7)
    outdir = a.outdir
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, f"session_{tag}")
    if not a.external_server:
        root_req(little, mid, cpu7, a.charge)
        kvdir, log, pidf = start_server(tag, a.port)
    else:
        kvdir = None
        log = a.server_log
        if not log:
            raise RuntimeError("--external-server needs --server-log")
        subprocess.run(ADB + ["forward", f"tcp:{a.port}", "tcp:18081"], capture_output=True, env=ENV)
    try:
        if a.external_server:
            time.sleep(1.0)
            start_env = read_env()
        elif not a.no_cool:
            start_env = wait_cool(a.cool_to, a.charge, little, mid, cpu7, expect=expect)
        else:
            time.sleep(2.0)
            root_req(little, mid, cpu7, a.charge)
            time.sleep(1.0)
            start_env = read_env()
        print(f"session start tag={tag} setting={a.setting} caps={little},{mid},{cpu7} charge={a.charge} env={start_env}", flush=True)
        url = f"http://127.0.0.1:{a.port}/chat"
        sys_prompt = SYS
        if a.session_tag:
            sys_prompt = SYS.replace("Reasoning effort is set to off.", "Reasoning effort is set to off. Session " + a.session_tag + ".", 1)
        msgs = []
        rows = []
        stopped = None
        prev_reply = ""
        prev_prompt_tokens = 0
        prev_reply_tokens = 0
        tool_rounds = {}
        fields = ["turn", "added", "max_tokens", "prompt_tokens", "reused", "new_tokens", "reuse", "lcp",
                  "encode_ms", "prefill_ms", "first_token_ms", "decode_ms_per_token", "turn_wall_s",
                  "reply_tokens", "min_memavailable_mib", "tool_call", "reply_head",
                  "batt_temp_start_c", "batt_temp_end_c", "cpu7_max_start_khz", "cpu7_max_end_khz",
                  "mid_max_start_khz", "mid_max_end_khz", "batt_current_start_ua", "batt_current_end_ua",
                  "batt_status_start", "batt_status_end",
                  "batt_capacity_start_pct", "batt_capacity_end_pct"]
        with open(base + ".csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for t in range(1, len(targets) + 1):
                target = targets[t - 1]
                if t > 1:
                    msgs.append(("assistant", prev_reply))
                max_tokens = 24
                if t == 1:
                    added = "user"
                    fill = max(0, target - 30)
                    body = ("Project notes: " + " ".join(filler(fill)) +
                            "\nAgent turn 1: Use the add tool with a=17 and b=25. Reply with only the tool call.")
                    max_tokens = 64
                elif t == 4:
                    added = "user"
                    fill = max(0, target - prev_prompt_tokens - prev_reply_tokens - 35)
                    body = ("Context update: " + " ".join(filler(fill)) +
                            "\nAgent turn 4: Use the add tool with a=123 and b=456. Reply with only the tool call.")
                    max_tokens = 64
                elif t == 2 or t == 5:
                    added = "tool"
                    aa, bb, res = tool_rounds[1 if t == 2 else 4]
                    head = f"Tool result add({aa}, {bb}) = {res}."
                    fill = max(0, target - prev_prompt_tokens - prev_reply_tokens - len(head.split()) - 20)
                    body = head + ((" " + " ".join(filler(fill))) if fill else "")
                else:
                    added = "user"
                    head = f"Agent turn {t}: Continue the task with the earlier tool result and give the next step in one short sentence."
                    fill = max(0, target - prev_prompt_tokens - prev_reply_tokens - len(head.split()) - 20)
                    body = head + ((" " + " ".join(filler(fill))) if fill else "")
                msgs.append((added, body))
                prompt = sys_prompt + "".join(msg(r, x) for r, x in msgs) + GEN
                row = {k: "" for k in fields}
                row.update({"turn": t, "added": added, "max_tokens": max_tokens})
                try:
                    env_start = read_env()
                    r, wall_s = post(url, prompt, max_tokens)
                    env_end = read_env()
                    time.sleep(0.4)
                    min_avail = read_mem()
                    pf = read_prefix(log)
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
                        tool_rounds[t] = (aa, bb, aa + bb)
                        tool_note = f"add({aa},{bb})={aa + bb}"
                    decode_ms = max(0.0, ms - first_ms)
                    row.update({
                        "prompt_tokens": pt, "reused": reused, "new_tokens": new,
                        "reuse": "yes" if reuse else "no", "lcp": pf["lcp"],
                        "encode_ms": round(enc_ms, 3), "prefill_ms": round(pre_ms, 3),
                        "first_token_ms": round(first_ms, 3),
                        "decode_ms_per_token": round(decode_ms / rt, 3) if rt > 0 else 0.0,
                        "turn_wall_s": round(wall_s, 3),
                        "min_memavailable_mib": min_avail if min_avail is not None else -1,
                        "reply_tokens": rt, "tool_call": tool_note,
                        "reply_head": " ".join(reply.split())[:120],
                        "batt_temp_start_c": env_start["batt_c"], "batt_temp_end_c": env_end["batt_c"],
                        "cpu7_max_start_khz": env_start["cpu7_max"], "cpu7_max_end_khz": env_end["cpu7_max"],
                        "mid_max_start_khz": env_start["mid_max"], "mid_max_end_khz": env_end["mid_max"],
                        "batt_current_start_ua": env_start["cur_ua"], "batt_current_end_ua": env_end["cur_ua"],
                        "batt_status_start": env_start["status"], "batt_status_end": env_end["status"],
                        "batt_capacity_start_pct": env_start.get("capacity"),
                        "batt_capacity_end_pct": env_end.get("capacity"),
                    })
                    prev_reply = reply
                    prev_prompt_tokens = pt
                    prev_reply_tokens = rt
                    print(f"turn {t} prompt={pt} new={new} prefill={row['prefill_ms']}ms "
                          f"dec_ms_tok={row['decode_ms_per_token']} tok={rt} wall={row['turn_wall_s']}s "
                          f"temp={row['batt_temp_start_c']}->{row['batt_temp_end_c']}C "
                          f"cpu7max={row['cpu7_max_start_khz']}->{row['cpu7_max_end_khz']} {tool_note}", flush=True)
                    w.writerow(row); f.flush()
                    rows.append(row)
                    if t > 1 and not reuse:
                        stopped = f"reuse broke at turn {t}"
                        print("STOP:", stopped, flush=True)
                        break
                except Exception as e:
                    row["reply_head"] = f"ERROR: {e}"[:120]
                    w.writerow(row); f.flush()
                    rows.append(row)
                    stopped = f"turn {t} failed: {e}"
                    print("STOP:", stopped, flush=True)
                    break
        summary = {"tag": tag, "setting": a.setting, "caps": a.caps, "charge": a.charge,
                   "turns": rows, "stopped": stopped,
                   "session_total_s": sum(float(r["turn_wall_s"] or 0) for r in rows)}
        with open(base + ".json", "w") as f:
            json.dump(summary, f, indent=2)
        logtxt = adb_shell(f"cat {log}", timeout=20).stdout
        with open(base + ".server.log", "w", newline="\n") as f:
            f.write(logtxt)
        if stopped:
            raise SystemExit(2)
    finally:
        if not a.external_server:
            stop_server(a.port)
            adb_shell(f"rm -rf {shlex.quote(kvdir)}")
        else:
            subprocess.run(ADB + ["forward", "--remove", f"tcp:{a.port}"], capture_output=True, env=ENV)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--caps", required=True, help="little,mid,cpu7 in kHz")
    ap.add_argument("--expect-caps", default="", help="actual little,mid,cpu7 after kernel rounding/thermal restore")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--cool-to", type=float, default=30.0)
    ap.add_argument("--no-cool", action="store_true")
    ap.add_argument("--session-tag", default="")
    ap.add_argument("--targets", default=",".join(str(x) for x in DEFAULT_TARGETS))
    ap.add_argument("--port", type=int, default=18091)
    ap.add_argument("--outdir", default="bench/q4clock")
    ap.add_argument("--external-server", action="store_true", help="use an already running server (cool-serve test)")
    ap.add_argument("--server-log", default="", help="phone path of the external server log")
    a = ap.parse_args()
    run_session(a)


if __name__ == "__main__":
    main()
