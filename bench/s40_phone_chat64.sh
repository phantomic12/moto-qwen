#!/bin/sh
# Step 40 phone 64k-context real chat turn comparison: turbo4 vs q8_0.
set -eu
ADB="adb -s ${PHONE_SERIAL:-ZY22JH55BV}"
QQ=/data/local/tmp/qwen4chat
BIN=/data/local/tmp/q4_64k_s40
OUT=bench/s40_phone
mkdir -p "$OUT"
MSYS2_ARG_CONV_EXCL='*' $ADB push bench/s40_phone/prompt_chat64.json /data/local/tmp/s40_prompt_chat64.json >/dev/null
for kv in turbo4 q8_0; do
  MSYS2_ARG_CONV_EXCL='*' $ADB shell "sh $QQ/stop.sh 2>/dev/null || true; killall qwen4-chat-server q4_64k_s40 2>/dev/null || true"
  MSYS2_ARG_CONV_EXCL='*' $ADB shell "cd $QQ && LLAMA_CTX=65536 Q4_KV=$kv QWEN4_CHAT_BLOOD=$BIN sh $QQ/start.sh" >/dev/null
  OK=0
  for n in $(seq 1 120); do
    if MSYS2_ARG_CONV_EXCL='*' $ADB shell "grep -q 'SERVE ready maxseq=65536' $QQ/qwen4-chat.log 2>/dev/null"; then OK=1; break; fi
    sleep 1
  done
  if [ "$OK" -ne 1 ]; then echo "chat64 start failed $kv" >&2; MSYS2_ARG_CONV_EXCL='*' $ADB shell "tail -30 $QQ/qwen4-chat.log"; exit 1; fi
  MSYS2_ARG_CONV_EXCL='*' $ADB shell "curl -s -X POST http://127.0.0.1:8090/chat -H 'Content-Type: application/json' --data-binary @/data/local/tmp/s40_prompt_chat64.json" > "$OUT/chat64_${kv}.json"
  echo "CHAT64 kv=$kv $(cat "$OUT/chat64_${kv}.json")"
  MSYS2_ARG_CONV_EXCL='*' $ADB shell 'sh /data/local/tmp/qwen4chat/stop.sh 2>/dev/null || true'
done
