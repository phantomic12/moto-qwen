#!/bin/sh
# Probe one MAXSEQ/kv-format setting on the phone.
# Usage:
#   bench/ceiling_probe.sh MAXSEQ f32|q4_0 [BLOOD_BIN] [OUT_CSV]
#   bench/ceiling_probe.sh fill MAXSEQ f32|q4_0 BLOOD_BIN [OUT_CSV]
# Size mode: start the binary built for MAXSEQ with direct SERVE (this allocates
# the whole KV cache), send a short ~200-token prompt, sample MemAvailable and
# RSS during and after the run. Row:
#   seq,kv_format,allocated_kv_mib,min_memavailable_mib,completed
# Fill mode: direct SERVE session, warm ~1100-token prefix, then one
# ~1500-token prompt with prefix reuse, to show the context is usable. Row:
#   seq,kv_format,prefix_prompt_tokens,prompt_tokens,prefill_ms,total_ms,prefix_reuse,min_memavailable_mib,completed
# BLOOD_BIN must be built with the requested MAXSEQ. No TCP port is used.
set -u
MODE=size
if [ "${1:-}" = "fill" ]; then MODE=fill; shift; fi
MAXSEQ="${1:?usage: ceiling_probe.sh [fill] MAXSEQ f32|q4_0 [BLOOD_BIN] [OUT_CSV]}"
KV="${2:?usage: ceiling_probe.sh [fill] MAXSEQ f32|q4_0 [BLOOD_BIN] [OUT_CSV]}"
BLOOD="${3:-/data/local/tmp/qwen4chat/bin/qwen4_stack_4k}"
OUT="${4:-bench/ceiling.csv}"
if [ "$KV" = "q4_0" ]; then KVF=q4_0; else KVF=f32; fi

python - "$MODE" "$MAXSEQ" "$KVF" "$BLOOD" "$OUT" <<'PY'
import os, re, subprocess, sys, threading, time

mode, seq, kvf, blood, out = sys.argv[1:6]
ADB = ["adb", "-s", "192.168.1.147:5555"]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")
q4env = "Q4_THREADS=4 Q4_EXPERT_CACHE=0 Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64 Q4_PREFILL_BATCH=512"
if kvf == "q4_0":
    q4env += " Q4_KV=q4_0"
SERVE = ("cd /data/local/tmp && " + q4env + " taskset ff " + blood +
         " /data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
         " /data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
         " SERVE /tmp/unused /tmp/o 1")

# KV allocation for MAXSEQ: N_FULL=10 layers, 2 caches (K and V), 2 kv heads,
# 256 values per head position. f32 = 4 bytes/value, q4_0 = 8 blocks * 18 bytes
# per head.
if kvf == "f32":
    alloc_bytes = 2 * 10 * 2 * 256 * int(seq) * 4
else:
    alloc_bytes = 2 * 10 * 2 * int(seq) * 8 * 18
alloc_mib = round(alloc_bytes / 1048576.0, 2)

def filler(n):
    base = "tool result ok path src module value checked line status pass "
    return (base * ((n // len(base.split())) + 1)).split()[:n]

p = None
sampler_stop = threading.Event()
err_lines = []
ready = threading.Event()
maxseq_seen = ""
min_avail = -1
peak_rss = 0
lock = threading.Lock()

def stderr_reader():
    global maxseq_seen
    for raw in iter(p.stderr.readline, b""):
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        with lock:
            err_lines.append(line)
        if "SERVE ready maxseq=" in line:
            m = re.search(r"maxseq=(\d+)", line)
            if m:
                maxseq_seen = m.group(1)
            ready.set()

def sampler():
    global min_avail, peak_rss
    while not sampler_stop.is_set():
        try:
            r = subprocess.run(ADB + ["shell", "cat /proc/meminfo; ps -A -o RSS,NAME 2>/dev/null"],
                               capture_output=True, text=True, timeout=10, env=ENV)
            for line in r.stdout.splitlines():
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) // 1024
                    with lock:
                        if min_avail < 0 or avail < min_avail:
                            min_avail = avail
                m = re.match(r"\s*(\d+)\s+.*qwen4_stack", line)
                if m and int(m.group(1)) > peak_rss:
                    peak_rss = int(m.group(1))
        except Exception:
            pass
        sampler_stop.wait(2)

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
    if not line.startswith("OK"):
        raise RuntimeError("bad response: " + line)
    parts = line.split()
    if len(parts) != 8:
        raise RuntimeError("bad response: " + line)
    np, rtok, enc_us, pre_us, first_us, tot_us, rlen = map(int, parts[1:8])
    body = b""
    while len(body) < rlen:
        c = stdout.read(rlen - len(body))
        if not c:
            break
        body += c
    return np, rtok, pre_us / 1000.0, tot_us / 1000.0, body.decode("utf-8", "replace")

def write_row(vals):
    with open(out, "a") as f:
        f.write(",".join(str(v) for v in vals) + "\n")

completed = "no"
np1 = np2 = 0
prefill2 = total2 = 0.0
reuse_flag = "no"
err_msg = ""
try:
    p = subprocess.Popen(ADB + ["shell", SERVE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, env=ENV)
    threading.Thread(target=stderr_reader, daemon=True).start()
    threading.Thread(target=sampler, daemon=True).start()
    if not ready.wait(300):
        raise RuntimeError("server not ready within 300 s")
    if mode == "fill":
        history = [("user", "Warm the prefix for the context fill test. " + " ".join(filler(1100)))]
        np1, r1tok, pre1, tot1, reply1 = request(p.stdin, p.stdout, history, 8)
        history.append(("assistant", reply1))
        history.append(("user", "End of the fill test. " + " ".join(filler(380))))
        np2, r2tok, prefill2, total2, reply2 = request(p.stdin, p.stdout, history, 16)
        time.sleep(4)
        sampler_stop.set()
        with lock:
            reuse_lines = [l for l in err_lines if l.startswith("serve_prefix:")]
        if reuse_lines:
            m = re.search(r"cached=(\d+) lcp=(\d+) reuse=(\w+) start=(\d+) np=(\d+)", reuse_lines[-1])
            if m and m.group(3) == "true" and int(m.group(4)) > 0:
                reuse_flag = "yes"
        if reply1 and reply2 and np2 >= 1200 and np2 <= int(seq) and reuse_flag == "yes":
            completed = "yes"
        print(f"fill seq={seq} kv={kvf} prefix_prompt_tokens={np1} prompt_tokens={np2} "
              f"prefill_ms={prefill2:.1f} total_ms={total2:.1f} prefix_reuse={reuse_flag} "
              f"min_memavailable_mib={min_avail} peak_rss_mib={round(peak_rss/1024,1)} completed={completed}",
              flush=True)
    else:
        msgs = [("user", "Short memory probe. " + " ".join(filler(200)))]
        np1, rtok, pre1, tot1, reply = request(p.stdin, p.stdout, msgs, 16)
        time.sleep(4)
        sampler_stop.set()
        if reply and np1 >= 100 and maxseq_seen == seq:
            completed = "yes"
        print(f"seq={seq} kv={kvf} maxseq_seen={maxseq_seen} allocated_kv_mib={alloc_mib} "
              f"prompt_tokens={np1} min_memavailable_mib={min_avail} "
              f"peak_rss_mib={round(peak_rss/1024,1)} completed={completed}", flush=True)
except Exception as e:
    err_msg = str(e)
    sampler_stop.set()
    print(f"{mode} seq={seq} kv={kvf} error={e} completed=no", file=sys.stderr, flush=True)
finally:
    sampler_stop.set()
    if p is not None:
        try:
            p.stdin.close()
        except Exception:
            pass
        try:
            p.wait(timeout=8)
        except Exception:
            p.kill()
    # make sure the remote stack binary is not left behind
    subprocess.run(ADB + ["shell", "pkill -f " + os.path.basename(blood) + " 2>/dev/null || true"],
                   capture_output=True, env=ENV)
    if mode == "fill":
        write_row([seq, kvf, np1, np2, round(prefill2, 1), round(total2, 1), reuse_flag, min_avail, completed])
    else:
        write_row([seq, kvf, alloc_mib, min_avail, completed])
sys.exit(0 if completed == "yes" else 1)
PY
exit $?
