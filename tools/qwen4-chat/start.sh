#!/system/bin/sh
# Start the Blood chat HTTP server on the phone, port 8090.
# Uses only its own files under /data/local/tmp/qwen4chat; does not touch
# llama-server-pager (8080) or boot-ai-proxy (8000).
set -eu
DIR=/data/local/tmp/qwen4chat
PORT="${QWEN4_CHAT_PORT:-8090}"
LISTEN="${QWEN4_CHAT_LISTEN:-0.0.0.0:$PORT}"
BIN="$DIR/qwen4-chat-server"
BLOOD="$DIR/qwen4_chat"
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
export Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64 Q4_PREFILL_BATCH=512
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
echo "started pid=$pid listen=$LISTEN log=$LOG"
