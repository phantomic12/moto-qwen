#!/bin/sh
# Step 42: build 32k-token turbo4 KV cache on the phone (64k build, cache-capable).
set -eu
ADB="adb -s ${PHONE_SERIAL:-ZY22JH55BV}"
QQ=/data/local/tmp/qwen4chat
BIN=/data/local/tmp/q4_64k_s40cache
OUT=bench/s42
MSYS2_ARG_CONV_EXCL='*' $ADB push "$OUT/prompt_32k.json" /data/local/tmp/s42_prompt_32k.json >/dev/null
MSYS2_ARG_CONV_EXCL='*' $ADB shell "sh $QQ/stop.sh 2>/dev/null || true; killall qwen4-chat-server q4_64k_s40cache 2>/dev/null || true; rm -f /data/local/tmp/qwen4chat/kv/docs32.kv /data/local/tmp/s42_l0.bin"
MSYS2_ARG_CONV_EXCL='*' $ADB shell "cd $QQ && LLAMA_CTX=65536 Q4_KV=turbo4 QWEN4_CHAT_BLOOD=$BIN Q4_KV_SAVE=$QQ/kv/docs32.kv Q4_DUMP_LOGITS=/data/local/tmp/s42_l0.bin Q4_THREADS=8 Q4_FULL_BATCH=8 sh $QQ/start.sh"
for i in $(seq 1 120); do
  if MSYS2_ARG_CONV_EXCL='*' $ADB shell "grep -q 'SERVE ready maxseq=65536' $QQ/qwen4-chat.log 2>/dev/null"; then break; fi
  sleep 1
done
echo "cache_build_start $(date +%s)"
MSYS2_ARG_CONV_EXCL='*' $ADB shell "curl -s -X POST http://127.0.0.1:8090/chat -H 'Content-Type: application/json' --data-binary @/data/local/tmp/s42_prompt_32k.json" > "$OUT/build_32k.json" 2> "$OUT/build_32k.err" &
CPID=$!
MIN=999999; PEAK=0; NS=0
while kill -0 $CPID 2>/dev/null; do
  S=$(MSYS2_ARG_CONV_EXCL='*' $ADB shell 'cat /proc/meminfo; ps -A -o RSS,NAME 2>/dev/null' | awk '/^MemAvailable:/{a=int($2/1024)} /q4_64k_s40cache/{r=int($1/1024); if(r>p)p=r} END{print a, p}')
  A=$(echo $S | awk '{print $1}'); R=$(echo $S | awk '{print $2}')
  if [ -n "$A" ] && [ "$A" -lt "$MIN" ]; then MIN=$A; fi
  if [ -n "$R" ] && [ "$R" -gt "$PEAK" ]; then PEAK=$R; fi
  NS=$((NS+1)); sleep 30
done
wait $CPID || true
echo "cache_build_done $(date +%s) samples=$NS min_avail_mib=$MIN peak_rss_mib=$PEAK"
cat "$OUT/build_32k.json"; echo
MSYS2_ARG_CONV_EXCL='*' $ADB shell "tail -25 $QQ/qwen4-chat.log; ls -l $QQ/kv/docs32.kv /data/local/tmp/s42_l0.bin; sha256sum /data/local/tmp/s42_l0.bin" > "$OUT/build_32k.log" 2>&1
cat "$OUT/build_32k.log"
MSYS2_ARG_CONV_EXCL='*' $ADB shell "sh $QQ/stop.sh 2>/dev/null || true; killall qwen4-chat-server q4_64k_s40cache 2>/dev/null || true"
touch /tmp/s42_build_done
