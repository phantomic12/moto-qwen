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
# Cache-capable builds at /data/local/tmp/qwen4_stack_16k_cache and
# /data/local/tmp/qwen4_stack_128k_cache are preferred when present.
# Persistent KV cache is automatic for cache-capable binaries under
# $Q4_KV_DIR (default $DIR/kv): load the longest matching token prefix and
# save after each turn, keeping the 4 most recently used .kv files.
# Overrides: Q4_KV_LOAD=0 / Q4_KV_SAVE=0 disable reading/writing;
# Q4_KV_LOAD=<path> / Q4_KV_SAVE=<path> use one fixed file; Q4_KV_DIR=<dir>
# changes the cache directory.
# Override with QWEN4_CHAT_BLOOD and/or Q4_KV (Q4_KV= keeps f32 KV on a 16k build).
# Cool-serve (default OFF; Q4_COOL_SERVE=1 or --cool enables it, --no-cool
# forces it off): while the server runs on USB, a background monitor writes
# charge_control_limit=0 to pause charging, and restores the previous limit on
# stop, crash, or --no-cool. Battery guard: resume charging below 25% and
# re-pause above 35%. Each switch is logged to $DIR/qwen4-cool.log with battery
# % and temperature. The read side uses plain readable sysfs files and needs no
# root; writes try sysfs directly and fall back to su. If the limit file cannot
# be written, the monitor exits quietly and the server keeps the old charging
# behavior.
# QWEN4_CHAT_DIR overrides the state/bin directory (used for bench sessions).
set -eu
DIR="${QWEN4_CHAT_DIR:-/data/local/tmp/qwen4chat}"
PORT="${QWEN4_CHAT_PORT:-8090}"
LISTEN="${QWEN4_CHAT_LISTEN:-0.0.0.0:$PORT}"
BIN="$DIR/qwen4-chat-server"
CTX="${LLAMA_CTX:-131072}"
CACHE16=/data/local/tmp/qwen4_stack_16k_cache
CACHE128=/data/local/tmp/qwen4_stack_128k_cache
LIMIT_FILE="${Q4_CHARGE_LIMIT_FILE:-/sys/class/power_supply/battery/charge_control_limit}"
CAP_FILE="${Q4_CAPACITY_FILE:-/sys/class/power_supply/battery/capacity}"
TEMP_FILE="${Q4_TEMP_FILE:-/sys/class/power_supply/battery/temp}"
USB_ONLINE_FILE="${Q4_USB_ONLINE_FILE:-/sys/class/power_supply/usb/online}"
COOL_LOG="$DIR/qwen4-cool.log"
COOL_PID="$DIR/qwen4-cool.pid"
COOL_PREV="$DIR/qwen4-cool.prev"
case "$0" in
  /*) SELF="$0" ;;
  *) SELF="$(pwd)/$0" ;;
esac

read_trim() {
  [ -r "$1" ] || return 0
  tr -d ' \r\n' < "$1" 2>/dev/null || true
}
batt_capacity() {
  _c=$(read_trim "$CAP_FILE")
  case "$_c" in ''|*[!0-9]*) _c=0 ;; esac
  printf '%s' "$_c"
}
batt_temp_c() {
  _t=$(read_trim "$TEMP_FILE")
  case "$_t" in ''|*[!0-9]*) printf '?' ;; *) printf '%s.%s' "$((_t / 10))" "$((_t % 10))" ;; esac
}
cool_log() {
  _ts=$(date '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)
  printf '%s %s\n' "$_ts" "$*" >> "$COOL_LOG" 2>/dev/null || true
}
write_limit() {
  _v="$1"
  if printf '%s\n' "$_v" 2>/dev/null > "$LIMIT_FILE"; then
    return 0
  fi
  if command -v su >/dev/null 2>&1; then
    if su -c "printf '%s\n' '$_v' > '$LIMIT_FILE'" >/dev/null 2>&1; then
      return 0
    fi
  fi
  return 1
}
restore_cool_state() {
  if [ -f "$COOL_PID" ]; then
    _mp=$(read_trim "$COOL_PID")
    if [ -n "$_mp" ] && kill -0 "$_mp" 2>/dev/null; then
      kill "$_mp" 2>/dev/null || true
      _i=0
      while kill -0 "$_mp" 2>/dev/null && [ "$_i" -lt 20 ]; do
        sleep 0.1
        _i=$((_i + 1))
      done
    fi
    rm -f "$COOL_PID"
  fi
  if [ -f "$COOL_PREV" ]; then
    _p=$(read_trim "$COOL_PREV")
    rm -f "$COOL_PREV"
    case "$_p" in
      ''|*[!0-9]*) ;;
      *) write_limit "$_p" || true ;;
    esac
  fi
}

cool_monitor_cleanup() {
  if [ "${cs_cleaned:-0}" = 1 ]; then return; fi
  cs_cleaned=1
  if [ "${cs_touched:-0}" = 1 ]; then
    _cap=$(batt_capacity)
    _tmp=$(batt_temp_c)
    if write_limit "${cs_prev:-4}"; then
      cool_log "event=restore limit=${cs_prev:-4} battery=${_cap}% temp=${_tmp}C"
    fi
  fi
  rm -f "$COOL_PID" "$COOL_PREV" 2>/dev/null || true
}
cool_monitor_stop() {
  cool_monitor_cleanup
  exit 0
}
cool_monitor() {
  cs_spid="$1"
  cs_prev="$2"
  cs_resume="$cs_prev"
  case "$cs_resume" in ''|*[!0-9]*|0) cs_resume=4 ;; esac
  cs_paused=0
  cs_touched=0
  cs_cleaned=0
  cs_cap=$(batt_capacity)
  if [ "$cs_cap" -lt 25 ]; then cs_guard=1; else cs_guard=0; fi
  printf '%s\n' "$cs_prev" > "$COOL_PREV" 2>/dev/null || true
  cool_log "event=start server_pid=$cs_spid prev_limit=$cs_prev battery=${cs_cap}% temp=$(batt_temp_c)C"
  trap 'cool_monitor_stop' TERM INT HUP
  trap 'cool_monitor_cleanup' EXIT
  while kill -0 "$cs_spid" 2>/dev/null; do
    cs_cap=$(batt_capacity)
    cs_tmp=$(batt_temp_c)
    cs_usb=$(read_trim "$USB_ONLINE_FILE")
    cs_limit=$(read_trim "$LIMIT_FILE")
    if [ "$cs_usb" = 1 ]; then
      if [ "$cs_paused" = 0 ]; then
        if { [ "$cs_guard" = 0 ] && [ "$cs_cap" -ge 25 ]; } || { [ "$cs_guard" = 1 ] && [ "$cs_cap" -gt 35 ]; }; then
          cs_guard=0
          if write_limit 0; then
            cs_touched=1
            cs_paused=1
            cool_log "event=pause limit=0 prev_limit=$cs_prev battery=${cs_cap}% temp=${cs_tmp}C"
          else
            cool_log "event=unwritable file=$LIMIT_FILE; leaving old charging behavior"
            break
          fi
        fi
      else
        if [ "$cs_cap" -lt 25 ]; then
          if write_limit "$cs_resume"; then
            cs_touched=1
            cs_paused=0
            cs_guard=1
            cool_log "event=resume limit=$cs_resume prev_limit=$cs_prev battery=${cs_cap}% temp=${cs_tmp}C"
          else
            cool_log "event=unwritable file=$LIMIT_FILE; leaving old charging behavior"
            break
          fi
        elif [ "$cs_limit" != 0 ]; then
          if ! write_limit 0; then
            cool_log "event=unwritable file=$LIMIT_FILE; leaving old charging behavior"
            break
          fi
        fi
      fi
    else
      if [ "$cs_paused" = 1 ]; then
        if write_limit "$cs_prev"; then
          cs_touched=1
          cs_paused=0
          cool_log "event=unplug_restore limit=$cs_prev battery=${cs_cap}% temp=${cs_tmp}C"
        else
          cool_log "event=unwritable file=$LIMIT_FILE; leaving old charging behavior"
          break
        fi
      fi
    fi
    sleep 2
  done
  cool_monitor_cleanup
}

if [ "${1:-}" = "--cool-monitor" ]; then
  cool_monitor "${2:-}" "${3:-4}"
  exit 0
fi
COOL_FLAG=""
case "${1:-}" in
  --no-cool) COOL_FLAG=off ;;
  --cool) COOL_FLAG=on ;;
  "") ;;
  *) echo "usage: $0 [--cool|--no-cool]" >&2; exit 2 ;;
esac
COOL_ENV="${Q4_COOL_SERVE:-0}"
case "$COOL_ENV" in 0|off|no|false) COOL_DEFAULT=0 ;; *) COOL_DEFAULT=1 ;; esac
if [ "$COOL_FLAG" = on ]; then
  COOL=1
elif [ "$COOL_FLAG" = off ]; then
  COOL=0
else
  COOL=$COOL_DEFAULT
fi

if [ -n "${QWEN4_CHAT_BLOOD:-}" ]; then
  BLOOD="$QWEN4_CHAT_BLOOD"
else
  if [ "$CTX" -le 16384 ] && [ -x "$CACHE16" ]; then
    BLOOD="$CACHE16"
  elif [ "$CTX" -le 16384 ] && [ -x "$DIR/bin/qwen4_stack_16k" ]; then
    BLOOD="$DIR/bin/qwen4_stack_16k"
  elif [ "$CTX" -le 65536 ] && [ -x "$DIR/bin/qwen4_stack_64k" ]; then
    BLOOD="$DIR/bin/qwen4_stack_64k"
  elif [ "$CTX" -gt 65536 ] && [ -x "$CACHE128" ]; then
    BLOOD="$CACHE128"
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
    if [ "$COOL" = 0 ]; then
      restore_cool_state
      echo "already running pid=$old port=$PORT cool=off"
    else
      echo "already running pid=$old port=$PORT"
    fi
    exit 0
  fi
  rm -f "$PIDFILE"
fi
restore_cool_state
if [ ! -x "$BIN" ]; then echo "missing $BIN"; exit 1; fi
if [ ! -x "$BLOOD" ]; then echo "missing $BLOOD"; exit 1; fi
# Prefill default: GPU TB=4, batch 1024 (one chunk for 1,000-token suffixes).
# Context is set by the MAXSEQ build chosen above; LLAMA_CTX selects the
# build and the default KV type.
export Q4_ACCEL="${Q4_ACCEL:-gpu}"
export Q4_GPU_TB="${Q4_GPU_TB:-4}"
export Q4_GPU_LWS="${Q4_GPU_LWS:-64}"
export Q4_PREFILL_BATCH="${Q4_PREFILL_BATCH:-1024}"
# Long-run bench best: 4 threads (also the aarch64 Blood default).
export Q4_THREADS="${Q4_THREADS:-4}"
if [ -z "${Q4_KV+x}" ]; then
  if [ "$CTX" -le 32768 ]; then Q4_KV=q8_0; else Q4_KV=turbo4; fi
fi
export Q4_KV
Q4_KV_DIR="${Q4_KV_DIR:-$DIR/kv}"
export Q4_KV_DIR
mkdir -p "$DIR" "$Q4_KV_DIR"
export LLAMA_CTX="$CTX"
PREV_LIMIT=$(read_trim "$LIMIT_FILE")
case "$PREV_LIMIT" in ''|*[!0-9]*) PREV_LIMIT=4 ;; esac
cd "$DIR"
nohup "$BIN" -listen "$LISTEN" -blood "$BLOOD" -shard1 "$M1" -shard2 "$M2" >"$LOG" 2>&1 </dev/null &
pid=$!
echo "$pid" > "$PIDFILE"
sleep 2
if ! kill -0 "$pid" 2>/dev/null; then
  echo "failed to start; log:"
  cat "$LOG"
  rm -f "$PIDFILE"
  exit 1
fi
if [ "$COOL" = 1 ]; then
  printf '%s\n' "$PREV_LIMIT" > "$COOL_PREV" 2>/dev/null || true
  nohup sh "$SELF" --cool-monitor "$pid" "$PREV_LIMIT" >/dev/null 2>&1 </dev/null &
  mpid=$!
  echo "$mpid" > "$COOL_PID" 2>/dev/null || true
  echo "started pid=$pid listen=$LISTEN blood=$BLOOD ctx=$LLAMA_CTX kv=$Q4_KV log=$LOG cool=on cool_log=$COOL_LOG"
else
  echo "started pid=$pid listen=$LISTEN blood=$BLOOD ctx=$LLAMA_CTX kv=$Q4_KV log=$LOG cool=off"
fi
