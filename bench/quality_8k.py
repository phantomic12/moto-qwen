#!/usr/bin/env python3
"""8k (MAXSEQ=8192) q4_0 vs f32 KV quality check with a 300-token reply."""
import json, os, re, subprocess, sys, threading, time

kv = sys.argv[1] if len(sys.argv) > 1 else "f32"
binary = sys.argv[2] if len(sys.argv) > 2 else "/data/local/tmp/qwen4chat/bin/qwen4_stack_8k"
out = sys.argv[3] if len(sys.argv) > 3 else f"bench/quality_8k_{kv}.json"
prompt = open("tools/qwen4_agent_quality_prompt.txt", encoding="utf-8").read().strip()

ADB = ["adb", "-s", "192.168.1.147:5555"]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")
q4env = "Q4_THREADS=4 Q4_EXPERT_CACHE=0 Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64 Q4_PREFILL_BATCH=512"
if kv == "q4_0":
    q4env += " Q4_KV=q4_0"
SERVE = ("cd /data/local/tmp && " + q4env + " taskset ff " + binary +
         " /data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
         " /data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
         " SERVE /tmp/unused /tmp/o 1")

p = None
ready = threading.Event()
err_lines = []
maxseq_seen = ""

def er():
    global maxseq_seen
    for raw in iter(p.stderr.readline, b""):
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        err_lines.append(line)
        if "SERVE ready maxseq=" in line:
            m = re.search(r"maxseq=(\d+)", line)
            if m:
                maxseq_seen = m.group(1)
            ready.set()

def request(stdin, stdout, msgs, max_tokens):
    payload = b""
    for role, text in msgs:
        tb = text.encode()
        payload += f"{role[0]} {len(tb)}\n".encode() + tb
    stdin.write(f"{max_tokens} 0 0 {len(msgs)}\n".encode() + payload)
    stdin.flush()
    hdr = b""
    while not hdr.endswith(b"\n"):
        c = stdout.read(1)
        if not c:
            raise RuntimeError("server closed")
        hdr += c
    line = hdr.decode("utf-8", "replace").strip()
    parts = line.split()
    if not line.startswith("OK") or len(parts) != 8:
        raise RuntimeError("bad response: " + line)
    np, rtok, enc_us, pre_us, first_us, tot_us, rlen = map(int, parts[1:8])
    body = b""
    while len(body) < rlen:
        c = stdout.read(rlen - len(body))
        if not c:
            break
        body += c
    return {"prompt_tokens": np, "reply_tokens": rtok, "prefill_ms": pre_us / 1000.0,
            "total_ms": tot_us / 1000.0, "reply": body.decode("utf-8", "replace")}

result = {"kv": kv, "maxseq": maxseq_seen, "binary": binary}
try:
    p = subprocess.Popen(ADB + ["shell", SERVE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, env=ENV)
    threading.Thread(target=er, daemon=True).start()
    if not ready.wait(300):
        raise RuntimeError("server not ready within 300 s")
    result.update(request(p.stdin, p.stdout, [("user", prompt)], 300))
except Exception as e:
    result["error"] = str(e)
finally:
    if p is not None:
        try:
            p.stdin.close()
        except Exception:
            pass
        try:
            p.wait(timeout=8)
        except Exception:
            p.kill()
    subprocess.run(ADB + ["shell", "pkill -f " + os.path.basename(binary) + " 2>/dev/null || true"],
                   capture_output=True, env=ENV)
json.dump(result, open(out, "w", encoding="utf-8"), indent=2)
print(json.dumps({k: v for k, v in result.items() if k != "reply"}))
print(result.get("reply", ""))
sys.exit(0 if "error" not in result else 1)
