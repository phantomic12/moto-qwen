#!/bin/sh
# Short phone smoke test for automatic KV cache save/load on a cache binary.
# Usage: sh bench/s42_auto_smoke.sh <binary> <kv> <ctx> <tag> [port]
set -eu
ADB="adb -s ${PHONE_SERIAL:-ZY22JH55BV}"
BIN="${1:?binary}"
KV="${2:?kv}"
CTX="${3:?ctx}"
TAG="${4:?tag}"
PORT="${5:-8092}"
DIR=/data/local/tmp/qwen4chat
KDIR="$DIR/kv_smoke_$TAG"
LOG="$DIR/s42_auto_${TAG}.log"
M1=/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
M2=/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf
OUT=bench/s42
REQ=/data/local/tmp/s42_smoke_req.json
MSYS2_ARG_CONV_EXCL='*' $ADB push "$OUT/smoke_auto_req.json" "$REQ" >/dev/null
MSYS2_ARG_CONV_EXCL='*' $ADB shell "rm -rf $KDIR; mkdir -p $KDIR; rm -f /data/local/tmp/s42a_${TAG}_l0.bin /data/local/tmp/s42a_${TAG}_l1.bin $LOG"
start_srv() {
  dump="$1"
  MSYS2_ARG_CONV_EXCL='*' $ADB shell "cd $DIR && env -u Q4_KV_LOAD -u Q4_KV_SAVE Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64 Q4_PREFILL_BATCH=1024 Q4_KV=$KV LLAMA_CTX=$CTX Q4_KV_DIR=$KDIR Q4_DUMP_LOGITS=$dump nohup ./qwen4-chat-server -listen 127.0.0.1:$PORT -blood $BIN -shard1 $M1 -shard2 $M2 >$LOG 2>&1 </dev/null & echo \$!" > "$OUT/${TAG}_pid.txt"
}
wait_ready() {
  i=0
  while [ $i -lt 90 ]; do
    if MSYS2_ARG_CONV_EXCL='*' $ADB shell "grep -q 'SERVE ready' $LOG 2>/dev/null"; then return 0; fi
    sleep 1; i=$((i+1))
  done
  echo "server not ready"; MSYS2_ARG_CONV_EXCL='*' $ADB shell "cat $LOG"; return 1
}
stop_srv() {
  pid=$(tr -d '\r\n' < "$OUT/${TAG}_pid.txt")
  MSYS2_ARG_CONV_EXCL='*' $ADB shell "kill $pid 2>/dev/null || true; sleep 1; pkill -f 'qwen4-chat-server -listen 127.0.0.1:$PORT' 2>/dev/null || true"
}
# Run 1: no cache on disk; request writes the cache after prefill.
start_srv /data/local/tmp/s42a_${TAG}_l0.bin
wait_ready
MSYS2_ARG_CONV_EXCL='*' $ADB shell "curl -s -m 180 -X POST http://127.0.0.1:$PORT/chat -H 'Content-Type: application/json' --data-binary @$REQ" > "$OUT/${TAG}_run1.json"
echo "RUN1 $(cat "$OUT/${TAG}_run1.json")"
stop_srv
MSYS2_ARG_CONV_EXCL='*' $ADB shell "cp $LOG $LOG.run1; ls -l $KDIR /data/local/tmp/s42a_${TAG}_l0.bin"
# Run 2: fresh process must auto-load the cache and reuse all cached tokens.
start_srv /data/local/tmp/s42a_${TAG}_l1.bin
wait_ready
MSYS2_ARG_CONV_EXCL='*' $ADB shell "curl -s -m 180 -X POST http://127.0.0.1:$PORT/chat -H 'Content-Type: application/json' --data-binary @$REQ" > "$OUT/${TAG}_run2.json"
echo "RUN2 $(cat "$OUT/${TAG}_run2.json")"
stop_srv
echo "=== RUN1 LOG ==="
MSYS2_ARG_CONV_EXCL='*' $ADB shell "cat $LOG.run1"
echo "=== RUN2 LOG ==="
MSYS2_ARG_CONV_EXCL='*' $ADB shell "cat $LOG"
echo "=== LOGITS ==="
MSYS2_ARG_CONV_EXCL='*' $ADB shell "sha256sum /data/local/tmp/s42a_${TAG}_l0.bin /data/local/tmp/s42a_${TAG}_l1.bin; cmp /data/local/tmp/s42a_${TAG}_l0.bin /data/local/tmp/s42a_${TAG}_l1.bin && echo LOGITS_EXACT"
echo "=== CACHE DIR ==="
MSYS2_ARG_CONV_EXCL='*' $ADB shell "ls -l $KDIR"
