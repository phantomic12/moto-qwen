#!/bin/sh
set -eu
ADB="adb -s ${PHONE_SERIAL:-ZY22JH55BV}"
QQ=/data/local/tmp/qwen4chat
OUT=bench/s42
while true; do
  if MSYS2_ARG_CONV_EXCL='*' $ADB shell "grep -q 'kv_save_turn' $QQ/qwen4-chat.log 2>/dev/null"; then break; fi
  if ! MSYS2_ARG_CONV_EXCL='*' $ADB shell "ps -A -o NAME | grep -q q4_64k_s40cache"; then echo "server_gone_before_save"; break; fi
  sleep 20
done
echo "cache_build_finished $(date +%s)"
MSYS2_ARG_CONV_EXCL='*' $ADB shell "tail -30 $QQ/qwen4-chat.log; ls -l $QQ/kv/docs32.kv /data/local/tmp/s42_l0.bin 2>&1; sha256sum /data/local/tmp/s42_l0.bin 2>&1" > "$OUT/build_32k.log" 2>&1
cat "$OUT/build_32k.log"
MSYS2_ARG_CONV_EXCL='*' $ADB shell "sh $QQ/stop.sh 2>/dev/null || true; killall qwen4-chat-server q4_64k_s40cache 2>/dev/null || true"
echo DONE
