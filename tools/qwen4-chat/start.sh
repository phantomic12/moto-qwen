#!/system/bin/sh
# Start the Blood chat HTTP server on the phone, port 8090.
# Uses only its own files under /data/local/tmp/qwen4chat; does not touch
# llama-server-pager (8080) or boot-ai-proxy (8000).
# Real path: qwen4_stack_128k (MAXSEQ=131072) with q4_0 KV and GPU prefill.
# Fallback (f32, 16k MAXSEQ):
#   QWEN4_CHAT_BLOOD=$DIR/bin/qwen4_stack_16k Q4_KV= Q4_ACCEL=off \
#   Q4_PREFILL_BATCH=128 LLAMA_CTX=16384 QWEN4_CHAT_PORT=8090 sh $DIR/start.sh
set -eu
DIR=/data/local/tmp/qwen4chat
PORT="${QWEN4_CHAT_PORT:-8090}"
LISTEN="${QWEN4_CHAT_LISTEN:-0.0.0.0:$PORT}"
BIN="$DIR/qwen4-chat-server"
BLOOD="${QWEN4_CHAT_BLOOD:-$DIR/bin/qwen4_stack_128k}"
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
# Prefill default from the phone sweep (bench/prefill_sweep.csv): GPU TB=4, batch 512.
# Context is set by the MAXSEQ build (qwen4_stack_128k = 131072); LLAMA_CTX is
# exported for compatibility and matches it.
export Q4_ACCEL="${Q4_ACCEL:-gpu}"
export Q4_GPU_TB="${Q4_GPU_TB:-4}"
export Q4_GPU_LWS="${Q4_GPU_LWS:-64}"
export Q4_PREFILL_BATCH="${Q4_PREFILL_BATCH:-512}"
export Q4_KV="${Q4_KV-q4_0}"
export LLAMA_CTX="${LLAMA_CTX:-131072}"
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
