#!/bin/sh
# Step 40 phone speed: 1,024-token prefill/decode, .s38 binary, q8_0 vs turbo4.
# Usage: sh bench/s40_phone_speed.sh [rounds]
set -eu
ADB="adb -s ${PHONE_SERIAL:-ZY22JH55BV}"
QQ=/data/local/tmp/qwen4chat
BIN=$QQ/bin/qwen4_stack_16k.s38
OUT=bench/s40_phone
ROUNDS="${1:-1}"
mkdir -p "$OUT"
MSYS2_ARG_CONV_EXCL='*' $ADB shell 'sh /data/local/tmp/qwen4chat/stop.sh 2>/dev/null || true; killall qwen4-chat-server qwen4_stack_16k.s38 2>/dev/null || true'
MSYS2_ARG_CONV_EXCL='*' $ADB push bench/s40_phone/prompt_1024.json /data/local/tmp/s40_prompt_1024.json >/dev/null
cool() {
  sleep 20
}
r=1
while [ $r -le "$ROUNDS" ]; do
  if [ $((r % 2)) -eq 1 ]; then ORDER="q8_0 turbo4"; else ORDER="turbo4 q8_0"; fi
  for kv in $ORDER; do
    MSYS2_ARG_CONV_EXCL='*' $ADB shell 'sh /data/local/tmp/qwen4chat/stop.sh 2>/dev/null || true; killall qwen4-chat-server qwen4_stack_16k.s38 2>/dev/null || true'
    cool
    MSYS2_ARG_CONV_EXCL='*' $ADB shell "cd $QQ && LLAMA_CTX=16384 Q4_KV=$kv Q4_NO_PREFIX=1 QWEN4_CHAT_BLOOD=$BIN sh $QQ/start.sh" >/dev/null
    OK=0
    for n in $(seq 1 90); do
      if MSYS2_ARG_CONV_EXCL='*' $ADB shell "grep -q 'SERVE ready maxseq=16384' $QQ/qwen4-chat.log 2>/dev/null"; then OK=1; break; fi
      sleep 1
    done
    if [ "$OK" -ne 1 ]; then echo "speed start failed $kv" >&2; exit 1; fi
    RESP="$OUT/speed_r${r}_${kv}.json"
    MSYS2_ARG_CONV_EXCL='*' $ADB shell "curl -s -X POST http://127.0.0.1:8090/chat -H 'Content-Type: application/json' --data-binary @/data/local/tmp/s40_prompt_1024.json" > "$RESP"
    echo "SPEED round=$r kv=$kv $(cat "$RESP")"
    MSYS2_ARG_CONV_EXCL='*' $ADB shell 'sh /data/local/tmp/qwen4chat/stop.sh 2>/dev/null || true'
  done
  r=$((r + 1))
done
