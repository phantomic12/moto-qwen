#!/system/bin/sh
# Stop only the Blood chat HTTP server started by start.sh.
set -eu
DIR="${QWEN4_CHAT_DIR:-/data/local/tmp/qwen4chat}"
PIDFILE="$DIR/qwen4-chat.pid"
COOL_PID="$DIR/qwen4-cool.pid"
COOL_PREV="$DIR/qwen4-cool.prev"
LIMIT_FILE="${Q4_CHARGE_LIMIT_FILE:-/sys/class/power_supply/battery/charge_control_limit}"

finish_cool() {
  if [ -f "$COOL_PID" ]; then
    mp=$(cat "$COOL_PID" 2>/dev/null || true)
    if [ -n "$mp" ] && kill -0 "$mp" 2>/dev/null; then
      kill "$mp" 2>/dev/null || true
      i=0
      while kill -0 "$mp" 2>/dev/null && [ "$i" -lt 20 ]; do
        sleep 0.1
        i=$((i + 1))
      done
    fi
    rm -f "$COOL_PID"
  fi
  if [ -f "$COOL_PREV" ]; then
    p=$(cat "$COOL_PREV" 2>/dev/null || true)
    rm -f "$COOL_PREV"
    case "$p" in
      ''|*[!0-9]*) ;;
      *)
        if ! printf '%s\n' "$p" 2>/dev/null > "$LIMIT_FILE"; then
          if command -v su >/dev/null 2>&1; then
            su -c "printf '%s\n' '$p' > '$LIMIT_FILE'" >/dev/null 2>&1 || true
          fi
        fi
        ;;
    esac
  fi
}

if [ ! -f "$PIDFILE" ]; then
  finish_cool
  echo "not running (no pidfile)"
  exit 0
fi
pid=$(cat "$PIDFILE" 2>/dev/null || true)
rm -f "$PIDFILE"
if [ -z "$pid" ]; then finish_cool; echo "empty pidfile"; exit 0; fi
if ! kill -0 "$pid" 2>/dev/null; then finish_cool; echo "not running (stale pid=$pid)"; exit 0; fi
kill "$pid" 2>/dev/null || true
i=0
while [ "$i" -lt 20 ]; do
  if ! kill -0 "$pid" 2>/dev/null; then
    finish_cool
    echo "stopped pid=$pid"
    exit 0
  fi
  sleep 0.25
  i=$((i + 1))
done
kill -9 "$pid" 2>/dev/null || true
finish_cool
echo "stopped pid=$pid (forced)"
