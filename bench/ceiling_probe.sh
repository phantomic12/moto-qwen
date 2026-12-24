#!/bin/sh
# Probe one MAXSEQ/kv-format setting on the phone using spare port 8091 only.
# Usage: bench/ceiling_probe.sh MAXSEQ f32|q4_0 [BLOOD_BIN] [OUT_CSV]
# BLOOD_BIN must be built with the requested MAXSEQ. Never touches 8080/8090.
set -u
MAXSEQ="${1:?usage: ceiling_probe.sh MAXSEQ f32|q4_0}"
KV="${2:?usage: ceiling_probe.sh MAXSEQ f32|q4_0}"
BLOOD="${3:-/data/local/tmp/q4android/qwen4_stack_gpu}"
OUT="${4:-bench/ceiling.csv}"
ADB="adb -s 192.168.1.147:5555"
PORT=8091
CHAT=/data/local/tmp/qwen4chat/qwen4-chat-server
LOG=/data/local/tmp/q4_ceiling_${MAXSEQ}_${KV}.log
PIDFILE=/data/local/tmp/q4_ceiling_${MAXSEQ}_${KV}.pid
CSV_ROW=""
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
Q4ENV="Q4_THREADS=4 Q4_EXPERT_CACHE=0 Q4_ACCEL=off Q4_PREFILL_BATCH=128"
if [ "$KV" = "q4_0" ]; then Q4ENV="$Q4ENV Q4_KV=q4_0"; fi
$ADB forward tcp:$PORT tcp:$PORT >/dev/null 2>&1 || true
SPID=$($ADB shell "cd /data/local/tmp && $Q4ENV nohup $CHAT -listen 127.0.0.1:$PORT -blood $BLOOD -shard1 /data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf -shard2 /data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf >$LOG 2>&1 </dev/null & echo \$!" 2>/dev/null | tr -d '\r')
if [ -z "$SPID" ]; then echo "failed to start chat server"; exit 5; fi
$ADB shell "echo $SPID > $PIDFILE" >/dev/null 2>&1 || true
# sampler
TMP=$(mktemp)
(
  while true; do
    $ADB shell "cat /proc/meminfo; ps -A -o RSS,NAME 2>/dev/null" 2>/dev/null | tr -d '\r'
    sleep 2
  done
) > "$TMP" &
SAMPLER=$!
PEAK_ROW=""
PROMPT=""
# synthetic prompt: repeat words to fill MAXSEQ minus reply room
N=$((MAXSEQ - 96))
[ "$N" -lt 64 ] && N=64
PROMPT=$(python -c "n=$N; print(' '.join(['token']*int(n*0.9)))")
BODY=$(mktemp)
python -c "import json,sys; p=open('/dev/stdin').read(); print(json.dumps({'prompt':p,'max_tokens':32}))" <<EOF > "$BODY"
$PROMPT
EOF
RESP=$(curl -sS -m 3600 -H 'Content-Type: application/json' --data-binary @"$BODY" "http://127.0.0.1:$PORT/chat" 2>"$TMP.err")
RC=$?
kill $SAMPLER 2>/dev/null || true
PEAK_USED=$(python - "$TMP" <<'PY'
import sys,re
peak=0
for line in open(sys.argv[1],errors='ignore'):
    m=re.match(r'\s*(\d+)\s+.*qwen4', line)
    if m: peak=max(peak,int(m.group(1)))
print(round(peak/1024,1))
PY
)
MIN_AVAIL=$(python - "$TMP" <<'PY'
import sys,re
v=[]
for line in open(sys.argv[1],errors='ignore'):
    if line.startswith('MemAvailable:'): v.append(int(line.split()[1])//1024)
print(min(v) if v else -1)
PY
)
PROMPT_TOK=0; PREFILL_MS=0
if [ "$RC" -eq 0 ] && [ -n "$RESP" ]; then
  PARSED=$(python -c "import json,sys
try:
 d=json.load(sys.stdin); print(d.get('prompt_tokens',0), round(d.get('ms',0),1))
except Exception: print('-1 0')" <<EOF
$RESP
EOF
)
  PROMPT_TOK=$(echo "$PARSED" | awk '{print $1}')
  PREFILL_MS=$(echo "$PARSED" | awk '{print $2}')
fi
if [ "$KV" = "q4_0" ]; then KVF=q4_0; else KVF=f32; fi
echo "$MAXSEQ,$KVF,$PROMPT_TOK,$PREFILL_MS,$PEAK_USED,$MIN_AVAIL,$RC" >> "$OUT"
echo "seq=$MAXSEQ kv=$KVF prompt_tokens=$PROMPT_TOK prefill_ms=$PREFILL_MS peak_used_mib=$PEAK_USED min_memavailable_mib=$MIN_AVAIL exit_code=$RC"
[ -s "$TMP.err" ] && cat "$TMP.err" >&2
rm -f "$TMP" "$TMP.err" "$BODY"
clean
SPID=""
