#!/system/bin/sh
# Start the Blood chat HTTP server on the phone, port 8090.
# Uses only its own files under /data/local/tmp/qwen4chat; does not touch
# llama-server-pager (8080) or boot-ai-proxy (8000).
# Default KV type by context length (LLAMA_CTX):
#   <= 32768: q8_0 KV (10,880 B/token; 170 MiB at 16k, 340 MiB at 32k;
#             keeps the short-prompt match equal to the q8_0 baseline)
#   >  32768: turbo4 KV (q8_0 K + turbo4 V; 8,080 B/token; 505 MiB at 64k,
#             1,010 MiB at 128k; saves 175/350 MiB vs q8_0; host 4k match
#             128/128 and PPL 7.2730 inside +2.0% gate)
# Q4_KV=q4_0 remains an explicit override (720 MiB at 128k).
# Default binary follows LLAMA_CTX: qwen4_stack_16k / qwen4_stack_64k / qwen4_stack_128k.
# Override with QWEN4_CHAT_BLOOD and/or Q4_KV (Q4_KV= keeps f32 KV on a 16k build).
set -eu
DIR=/data/local/tmp/qwen4chat
PORT="${QWEN4_CHAT_PORT:-8090}"
LISTEN="${QWEN4_CHAT_LISTEN:-0.0.0.0:$PORT}"
BIN="$DIR/qwen4-chat-server"
CTX="${LLAMA_CTX:-131072}"
if [ -n "${QWEN4_CHAT_BLOOD:-}" ]; then
  BLOOD="$QWEN4_CHAT_BLOOD"
else
  if [ "$CTX" -le 16384 ] && [ -x "$DIR/bin/qwen4_stack_16k" ]; then
    BLOOD="$DIR/bin/qwen4_stack_16k"
  elif [ "$CTX" -le 65536 ] && [ -x "$DIR/bin/qwen4_stack_64k" ]; then
    BLOOD="$DIR/bin/qwen4_stack_64k"
  else
    BLOOD="$DIR/bin/qwen4_stack_128k"
  fi
fi
M1=/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
M2=/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf
PIDFILE="$DIR/qwen4-chat.pid"
LOG="$DIR/qwen4-chat.log"
mkdir -p "$DIR"
if [ -f "$PIDFILE" ]; then
  old=$(cat "$PIDFILE" 2>/dev/null || true)
  if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
    echo "already running pid=$old port=$PORT"
    exit 0
  fi
  rm -f "$PIDFILE"
fi
if [ ! -x "$BIN" ]; then echo "missing $BIN"; exit 1; fi
if [ ! -x "$BLOOD" ]; then echo "missing $BLOOD"; exit 1; fi
# Prefill default: GPU TB=4, batch 1024 (one chunk for 1,000-token suffixes).
# Context is set by the MAXSEQ build chosen above; LLAMA_CTX selects the
# build and the default KV type.
export Q4_ACCEL="${Q4_ACCEL:-gpu}"
export Q4_GPU_TB="${Q4_GPU_TB:-4}"
export Q4_GPU_LWS="${Q4_GPU_LWS:-64}"
export Q4_PREFILL_BATCH="${Q4_PREFILL_BATCH:-1024}"
if [ -z "${Q4_KV+x}" ]; then
  if [ "$CTX" -le 32768 ]; then Q4_KV=q8_0; else Q4_KV=turbo4; fi
fi
export Q4_KV
export LLAMA_CTX="$CTX"
cd "$DIR"
nohup "$BIN" -listen "$LISTEN" -blood "$BLOOD" -shard1 "$M1" -shard2 "$M2" >"$LOG" 2>&1 </dev/null &
pid=$!
echo "$pid" >"$PIDFILE"
sleep 2
if ! kill -0 "$pid" 2>/dev/null; then
  echo "failed to start; log:"
  cat "$LOG"
  rm -f "$PIDFILE"
  exit 1
fi
echo "started pid=$pid listen=$LISTEN blood=$BLOOD ctx=$LLAMA_CTX kv=$Q4_KV log=$LOG"
