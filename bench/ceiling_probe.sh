#!/bin/sh
# Probe one MAXSEQ/kv-format setting on the phone using spare port 8091 only.
# Usage:
#   bench/ceiling_probe.sh MAXSEQ f32|q4_0 [BLOOD_BIN] [OUT_CSV]
#   bench/ceiling_probe.sh fill MAXSEQ f32|q4_0 BLOOD_BIN [OUT_CSV]
# Size mode: start the binary built for MAXSEQ (this allocates the whole KV
# cache), send a short ~200-token prompt, sample MemAvailable and RSS during
# and after the run. Row: seq,kv_format,allocated_kv_mib,min_memavailable_mib,completed
# Fill mode: direct SERVE session, warm ~1100-token prefix, then one
# ~1500-token prompt with prefix reuse, to show the context is usable.
# BLOOD_BIN must be built with the requested MAXSEQ. Never touches 8080/8090.
set -u
MODE=size
if [ "${1:-}" = "fill" ]; then MODE=fill; shift; fi
MAXSEQ="${1:?usage: ceiling_probe.sh [fill] MAXSEQ f32|q4_0 [BLOOD_BIN] [OUT_CSV]}"
KV="${2:?usage: ceiling_probe.sh [fill] MAXSEQ f32|q4_0 [BLOOD_BIN] [OUT_CSV]}"
BLOOD="${3:-/data/local/tmp/qwen4chat/bin/qwen4_stack_4k}"
OUT="${4:-bench/ceiling.csv}"
ADB="adb -s 192.168.1.147:5555"
PORT=8091
CHAT=/data/local/tmp/qwen4chat/qwen4-chat-server
if [ "$KV" = "q4_0" ]; then KVF=q4_0; else KVF=f32; fi
Q4ENV="Q4_THREADS=4 Q4_EXPERT_CACHE=0 Q4_ACCEL=off Q4_PREFILL_BATCH=128"
if [ "$KV" = "q4_0" ]; then Q4ENV="$Q4ENV Q4_KV=q4_0"; fi
# KV allocation for MAXSEQ: N_FULL=10 layers, 2 caches (K and V), 256 values
# per head position. f32 = 4 bytes/value, q4_0 = 8 blocks * 18 bytes per head.
ALLOOC_MIB=$(python -c "
seq=$MAXSEQ
if '$KVF'=='f32': b = 10*2*256*seq*4
else: b = 10*2*seq*8*18
print(round(b/1048576.0, 2))")

if [ "$MODE" = "fill" ]; then
  python - "$MAXSEQ" "$KVF" "$BLOOD" "$Q4ENV" "$OUT" "$ADB" <<'PY'
import os, re, subprocess, sys, threading, time
seq, kvf, blood, q4env, out, adb = sys.argv[1:7]
ADB = adb.split()
SERVE = ("cd /data/local/tmp && " + q4env + " taskset ff " + blood +
         " /data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
         " /data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
         " SERVE /tmp/unused /tmp/o 1")
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")

def filler(n):
    base = "tool result ok path src module value checked line status pass "
    return (base * ((n // len(base.split())) + 1)).split()[:n]

def write_row(vals):
    with open(out, "a") as f:
        f.write(",".join(str(v) for v in vals) + "\n")

p = None
sampler_stop = threading.Event()
err_lines = []
ready = threading.Event()
min_avail = -1
peak_rss = 0

def stderr_reader():
    for raw in iter(p.stderr.readline, b""):
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        err_lines.append(line)
        if "SERVE ready maxseq=" in line:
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
                    if min_avail < 0 or avail < min_avail:
                        min_avail = avail
                m = re.match(r"\s*(\d+)\s+.*qwen4", line)
                if m and int(m.group(1)) > peak_rss:
                    peak_rss = int(m.group(1))
        except Exception:
            pass
        sampler_stop.wait(2)

def request(stdin, stdout, msgs, max_tokens):
    tools = b""
    payload = b""
    for role, text in msgs:
        tb = text.encode()
        payload += f"{role[0]} {len(tb)}\n".encode() + tb
    stdin.write(f"{max_tokens} 0 {len(tools)} {len(msgs)}\n".encode() + payload)
    stdin.flush()
    hdr = b""
    while not hdr.endswith(b"\n"):
        c = stdout.read(1)
        if not c:
            raise RuntimeError("server closed")
        hdr += c
    line = hdr.decode("utf-8", "replace").strip()
    if line.startswith("ERR"):
        raise RuntimeError(line)
    parts = line.split()
    if len(parts) != 8 or parts[0] != "OK":
        raise RuntimeError("bad response: " + line)
    np, rtok, enc_us, pre_us, first_us, tot_us, rlen = map(int, parts[1:8])
    body = b""
    while len(body) < rlen:
        c = stdout.read(rlen - len(body))
        if not c:
            break
        body += c
    return np, rtok, pre_us / 1000.0, (tot_us - first_us) / 1000.0, tot_us / 1000.0, body.decode("utf-8", "replace")

completed = "no"
np1 = np2 = 0
prefill2 = total2 = 0.0
reuse_flag = "no"
try:
    p = subprocess.Popen(ADB + ["shell", SERVE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, env=ENV)
    threading.Thread(target=stderr_reader, daemon=True).start()
    threading.Thread(target=sampler, daemon=True).start()
    if not ready.wait(300):
        raise RuntimeError("server not ready within 300 s")
    history = [("user", "Warm the prefix for the context fill test. " + " ".join(filler(1100)))]
    np1, r1tok, pre1, dec1, tot1, reply1 = request(p.stdin, p.stdout, history, 8)
    history.append(("assistant", reply1))
    history.append(("user", "End of the fill test. " + " ".join(filler(380))))
    np2, r2tok, prefill2, dec2, total2, reply2 = request(p.stdin, p.stdout, history, 16)
    time.sleep(4)
    sampler_stop.set()
    reuse_lines = [l for l in err_lines if l.startswith("serve_prefix:")]
    if reuse_lines:
        last = reuse_lines[-1]
        m = re.search(r"cached=(\d+) lcp=(\d+) reuse=(\w+) start=(\d+) np=(\d+)", last)
        if m and m.group(3) == "true" and int(m.group(4)) > 0:
            reuse_flag = "yes"
    if reply1 and reply2 and np2 >= 1200 and np2 <= int(seq) and reuse_flag == "yes":
        completed = "yes"
    print(f"fill seq={seq} kv={kvf} prefix_prompt_tokens={np1} prompt_tokens={np2} "
          f"prefill_ms={prefill2:.1f} total_ms={total2:.1f} prefix_reuse={reuse_flag} "
          f"min_memavailable_mib={min_avail} peak_rss_mib={round(peak_rss/1024,1)} completed={completed}", flush=True)
except Exception as e:
    sampler_stop.set()
    print(f"fill seq={seq} kv={kvf} error={e} completed=no", file=sys.stderr, flush=True)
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
    write_row([seq, kvf, np1, np2, round(prefill2, 1), round(total2, 1), reuse_flag, min_avail, completed])
sys.exit(0 if completed == "yes" else 1)
PY
  exit $?
fi

LOG=/data/local/tmp/q4_ceiling_${MAXSEQ}_${KV}.log
PIDFILE=/data/local/tmp/q4_ceiling_${MAXSEQ}_${KV}.pid
clean() {
  if [ -n "${SPID:-}" ]; then
    $ADB shell "kill $SPID 2>/dev/null || true" >/dev/null 2>&1 || true
  fi
  $ADB forward --remove tcp:$PORT >/dev/null 2>&1 || true
  rm -f "$PIDFILE" 2>/dev/null || true
}
trap clean EXIT INT TERM
# fail if port 8091 is already used on the phone
if $ADB shell "grep -q ':1F9B ' /proc/net/tcp /proc/net/tcp6 2>/dev/null" 2>/dev/null; then
  echo "port $PORT busy on phone"; exit 4
fi
$ADB forward tcp:$PORT tcp:$PORT >/dev/null 2>&1 || true
SPID=$($ADB shell "cd /data/local/tmp && $Q4ENV nohup $CHAT -listen 127.0.0.1:$PORT -blood $BLOOD -shard1 /data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf -shard2 /data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf >$LOG 2>&1 </dev/null & echo \$!" 2>/dev/null | tr -d '\r')
if [ -z "$SPID" ]; then echo "failed to start chat server"; exit 5; fi
$ADB shell "echo $SPID > $PIDFILE" >/dev/null 2>&1 || true
# sampler runs from server start through the short prompt and 4 s after it
TMP=$(mktemp)
TMPW=$(cygpath -m "$TMP" 2>/dev/null || echo "$TMP")
(
  while true; do
    $ADB shell "cat /proc/meminfo; ps -A -o RSS,NAME 2>/dev/null" 2>/dev/null | tr -d '\r'
    sleep 2
  done
) > "$TMP" &
SAMPLER=$!
# wait for the binary to finish loading and print its MAXSEQ
READY=0
i=0
while [ "$i" -lt 120 ]; do
  if $ADB shell "grep -q 'SERVE ready maxseq=' $LOG 2>/dev/null" 2>/dev/null; then READY=1; break; fi
  sleep 2
  i=$((i + 1))
done
if [ "$READY" -ne 1 ]; then
  kill $SAMPLER 2>/dev/null || true
  echo "$MAXSEQ,$KVF,$ALLOOC_MIB,-1,no" >> "$OUT"
  echo "seq=$MAXSEQ kv=$KVF allocated_kv_mib=$ALLOOC_MIB min_memavailable_mib=-1 completed=no (server not ready)" >&2
  clean
  SPID=""
  exit 6
fi
# short ~200-token prompt
PROMPT=$(python -c "print(' '.join(['token']*200))")
BODY=$(mktemp)
python -c "import json,sys; p=open('/dev/stdin').read(); print(json.dumps({'prompt':p,'max_tokens':16}))" <<EOF > "$BODY"
$PROMPT
EOF
BODY_W=$(cygpath -m "$BODY" 2>/dev/null || echo "$BODY")
RESP=$(curl -sS -m 600 -H 'Content-Type: application/json' --data-binary @"$BODY_W" "http://127.0.0.1:$PORT/chat" 2>"$TMP.err")
RC=$?
sleep 4
kill $SAMPLER 2>/dev/null || true
peak_rss=$(python - "$TMPW" <<'PY'
import sys,re
peak=0
for line in open(sys.argv[1],errors='ignore'):
    m=re.match(r'\s*(\d+)\s+.*qwen4', line)
    if m: peak=max(peak,int(m.group(1)))
print(round(peak/1024,1))
PY
)
MIN_AVAIL=$(python - "$TMPW" <<'PY'
import sys
v=[]
for line in open(sys.argv[1],errors='ignore'):
    if line.startswith('MemAvailable:'): v.append(int(line.split()[1])//1024)
print(min(v) if v else -1)
PY
)
MAXSEQ_SEEN=$($ADB shell "grep -o 'maxseq=[0-9]*' $LOG 2>/dev/null | head -1 | cut -d= -f2" 2>/dev/null | tr -d '\r\n')
PROMPT_TOK=0
if [ "$RC" -eq 0 ] && [ -n "$RESP" ]; then
  PROMPT_TOK=$(python -c "import json,sys
try:
 d=json.load(sys.stdin); print(d.get('prompt_tokens',0))
except Exception: print('-1')" <<EOF
$RESP
EOF
)
fi
DONE=no
if [ "$RC" -eq 0 ] && [ "${PROMPT_TOK:-0}" -ge 100 ] && [ "$MAXSEQ_SEEN" = "$MAXSEQ" ]; then DONE=yes; fi
echo "$MAXSEQ,$KVF,$ALLOOC_MIB,$MIN_AVAIL,$DONE" >> "$OUT"
echo "seq=$MAXSEQ env=$( [ "$KVF" = q4_0 ] && echo q4_0 || echo f32 ) maxseq_seen=$MAXSEQ_SEEN allocated_kv_mib=$ALLOOC_MIB prompt_tokens=$PROMPT_TOK min_memavailable_mib=$MIN_AVAIL peak_rss_mib=$peak_rss completed=$DONE exit_code=$RC"
[ -s "$TMP.err" ] && cat "$TMP.err" >&2
rm -f "$TMP" "$TMP.err" "$BODY"
clean
SPID=""
