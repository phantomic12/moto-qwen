#!/system/bin/sh
# Stop only the Blood chat HTTP server started by start.sh.
set -eu
DIR=/data/local/tmp/qwen4chat
PIDFILE="$DIR/qwen4-chat.pid"
if [ ! -f "$PIDFILE" ]; then
  echo "not running (no pidfile)"
  exit 0
fi
pid=$(cat "$PIDFILE" 2>/dev/null || true)
rm -f "$PIDFILE"
if [ -z "$pid" ]; then echo "empty pidfile"; exit 0; fi
if ! kill -0 "$pid" 2>/dev/null; then
  echo "not running (stale pid=$pid)"
  exit 0
fi
kill "$pid" 2>/dev/null || true
i=0
while [ $i -lt 20 ]; do
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "stopped pid=$pid"
    exit 0
  fi
  sleep 0.25
  i=$((i + 1))
done
kill -9 "$pid" 2>/dev/null || true
echo "stopped pid=$pid (forced)"
