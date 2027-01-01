#!/bin/sh
set -u
cd /home/yoav/moto-qwen-win-test || exit 1
ADB="/home/yoav/platform-tools/adb -s 192.168.1.147:5555"
D=/data/local/tmp/q4cooltest
LOG=bench/q4cool/run_clean.log
OUT=bench/q4cool
mkdir -p "$OUT"
: > "$LOG"
echo "=== clean prepare $(date -Is) ===" >> "$LOG"
$ADB shell "rm -rf $D/kv_warm $D/kv_meas2; mkdir -p $D; ln -sf /data/local/tmp/qwen4chat/qwen4-chat-server $D/qwen4-chat-server" >> "$LOG" 2>&1
$ADB push tools/qwen4-chat/start.sh $D/start.sh >> "$LOG" 2>&1
$ADB push tools/qwen4-chat/stop.sh $D/stop.sh >> "$LOG" 2>&1
ENVV="QWEN4_CHAT_DIR=$D QWEN4_CHAT_PORT=18081 QWEN4_CHAT_LISTEN=127.0.0.1:18081 LLAMA_CTX=16384 Q4_ACCEL=off Q4_PREFILL_THREADS=7 Q4_DECODE_THREADS=5 Q4_PREFILL_BATCH=1024 Q4_KV=q8_0 Q4_GPU_TB=4 Q4_GPU_LWS=64 Q4_ATTN_NPU=0 Q4_FFN_NPU=0 Q4_FULL_ATTN_NPU=0 Q4_QKV_NPU=0 Q4_MOE_NPU=0"
phone_vals() {
  $ADB shell "printf '%s %s %s %s %s' \$(cat /sys/class/power_supply/battery/temp) \$(cat /sys/class/power_supply/battery/capacity) \$(cat /sys/class/power_supply/battery/status) \$(cat /sys/class/power_supply/battery/current_now) \$(cat /sys/class/power_supply/battery/charge_control_limit)" 2>/dev/null | tr -d '\r'
}
wait_health() {
  i=0; ok=0
  while [ "$i" -lt 60 ]; do
    if $ADB shell "curl -s -m 2 http://127.0.0.1:18081/healthz" 2>/dev/null | grep -q ok; then ok=1; break; fi
    sleep 1; i=$((i + 1))
  done
  echo "$ok"
}

# Warm server without cool-serve: keep charging active while sending real inference.
$ADB shell "cd $D && Q4_KV_DIR=$D/kv_warm env $ENVV sh $D/start.sh --no-cool" >> "$LOG" 2>&1
ok=$(wait_health)
[ "$ok" = 1 ] || { echo "warm server not healthy" >> "$LOG"; exit 1; }
$ADB forward tcp:18093 tcp:18081 >/dev/null 2>&1 || true
req=1
while [ "$req" -le 4 ]; do
  echo "warm req $req before: $(phone_vals) $(date -Is)" >> "$LOG"
  python3 - <<'PY' >> "$LOG" 2>&1
import json, urllib.request
p = "Task notes: " + " ".join("word%d" % i for i in range(700))
req = urllib.request.Request("http://127.0.0.1:18093/chat",
    data=json.dumps({"prompt": p, "max_tokens": 24}).encode(),
    headers={"Content-Type": "application/json"})
r = json.loads(urllib.request.urlopen(req, timeout=600).read().decode())
print("warm_request_done tokens=", r.get("tokens"), "ms=", r.get("ms"))
PY
  sleep 2
  vals=$(phone_vals); set -- $vals; t="${1:-}"; echo "warm req $req after: $vals $(date -Is)" >> "$LOG"
  case "$t" in ''|*[!0-9]*) ;; *) if [ "$t" -ge 375 ]; then break; fi ;; esac
  req=$((req + 1))
done
$ADB forward --remove tcp:18093 >/dev/null 2>&1 || true
$ADB shell "QWEN4_CHAT_DIR=$D sh $D/stop.sh" >> "$LOG" 2>&1
sleep 1
echo "afterwarm: $(phone_vals) $(date -Is)" >> "$LOG"

# Force the previous limit to 4 (baseline charge limit) before the measured run.
$ADB shell "rm -f $D/qwen4-chat.pid; printf '4\n' > $D/qwen4-cool.prev" >> "$LOG" 2>&1
$ADB shell "QWEN4_CHAT_DIR=$D sh $D/stop.sh" >> "$LOG" 2>&1
sleep 1
echo "before meas force4: $(phone_vals) $(date -Is)" >> "$LOG"
$ADB shell ": > $D/qwen4-cool.log; rm -f $D/qwen4-chat.log" >> "$LOG" 2>&1

# Measured run: cool-serve on (default).
$ADB shell "cd $D && Q4_KV_DIR=$D/kv_meas2 env $ENVV sh $D/start.sh" >> "$LOG" 2>&1
ok=$(wait_health)
[ "$ok" = 1 ] || { echo "measure server not healthy" >> "$LOG"; exit 1; }
sleep 3
echo "meas start: $(phone_vals) $(date -Is)" >> "$LOG"
python3 -u bench/clock_session.py --external-server --server-log $D/qwen4-chat.log \
  --setting stock_coolserve --tag stock_hot_coolserve_r2 \
  --caps 2016000,2803200,3187200 --charge 0 --session-tag clock_stock \
  --port 18091 --outdir "$OUT" >> "$LOG" 2>&1
rc=$?
echo "session rc=$rc $(date -Is)" >> "$LOG"
$ADB shell "QWEN4_CHAT_DIR=$D sh $D/stop.sh" >> "$LOG" 2>&1
sleep 2
echo "afterstop: $(phone_vals) $(date -Is)" >> "$LOG"
$ADB exec-out cat $D/qwen4-cool.log > "$OUT/session_stock_hot_coolserve_r2.cool.log" 2>>"$LOG" || true
echo "=== CLEAN DONE rc=$rc $(date -Is) ===" >> "$LOG"
exit "$rc"
