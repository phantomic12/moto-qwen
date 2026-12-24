#!/bin/sh
# bench/decode_interleaved.sh - repeatable interleaved qwen4_stack BENCH run.
#
# Runs every configuration REPS times, interleaved per round:
#   round 1: off head gpu0 gpu128 ; round 2: off head gpu0 gpu128 ; ...
# Before each run it records MemAvailable and max thermal zone, syncs the
# phone, waits PAUSE seconds and runs with taskset ff and Q4_THREADS=4.
# Drop-caches needs root; when the shell is uid 2000 it is skipped and the
# script says so.
#
# Usage:
#   sh bench/decode_interleaved.sh [-s SERIAL] [-r REPS] [-c "off head gpu0 gpu128"]
# Environment:
#   ADB_SERIAL  adb serial (default: first device from adb devices)
#   Q4_BIN      remote binary (default /data/local/tmp/q4android/qwen4_stack_gpu)

set -u
HERE=$(cd "$(dirname "$0")" && pwd)
S="${ADB_SERIAL:-}"
REPS=3
CONFIGS="${DECODE_CONFIGS:-off head gpu0 gpu128}"
PAUSE=2
BIN=/data/local/tmp/q4android/qwen4_stack_gpu
S1=/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
S2=/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf
TOKS=/data/local/tmp/q4android/qwen4_bench_tokens.bin
NTOK="${DECODE_TOKENS:-8}"

while [ $# -gt 0 ]; do
  case "$1" in
    -s|--serial) S=$2; shift 2 ;;
    -r|--reps) REPS=$2; shift 2 ;;
    -c|--configs) CONFIGS=$2; shift 2 ;;
    -b|--binary) BIN=$2; shift 2 ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
command -v adb >/dev/null 2>&1 || { echo "adb not on PATH" >&2; exit 2; }
if [ -z "$S" ]; then
  S=$(adb devices | tr -d '\r' | awk 'NR>1 && $2=="device"{print $1; exit}')
fi
[ -n "$S" ] || { echo "no adb device" >&2; exit 2; }
[ "$(adb -s "$S" get-state 2>/dev/null | tr -d '\r')" = "device" ] || { echo "device $S not ready" >&2; exit 2; }

adbs() { MSYS_NO_PATHCONV=1 adb -s "$S" shell "$1" 2>/dev/null | tr -d '\r'; }
mkdir -p "$HERE/out"
OUT="$HERE/out/decode-interleaved-$(date +%Y%m%d-%H%M%S).csv"
printf 'round,config,ms_per_token,syncs,rss_kb,mem_avail_before_kb,mem_avail_after_kb,mem_avail_exit_kb,temp_before_mc,temp_after_mc\n' > "$OUT"

cfg_env() {
  case "$1" in
    off) echo "Q4_ACCEL=off" ;;
    head) echo "Q4_ACCEL=gpu Q4_GPU_EXPERTS=0" ;;
    gpu0) echo "Q4_ACCEL=gpu Q4_GPU_EXPERTS=1 Q4_GPU_EXPERT_CACHE_MB=0" ;;
    gpu64) echo "Q4_ACCEL=gpu Q4_GPU_EXPERTS=1 Q4_GPU_EXPERT_CACHE_MB=64" ;;
    gpu128) echo "Q4_ACCEL=gpu Q4_GPU_EXPERTS=1 Q4_GPU_EXPERT_CACHE_MB=128" ;;
    gpudense) echo "Q4_ACCEL=gpu Q4_GPU_EXPERTS=0 Q4_GPU_ASYNC=1 Q4_GPU_CACHE_MB=128" ;;
    *) echo "unknown config $1" >&2; return 1 ;;
  esac
}

tm() { adbs 'for z in /sys/class/thermal/thermal_zone*/temp; do cat $z 2>/dev/null; done | awk "\$1>0 && \$1<150000{if(\$1>m)m=\$1} END{print m+0}"'; }
memavail() { adbs "awk '/^MemAvailable:/ {print \$2; exit}' /proc/meminfo"; }

ROOT_DROP=0
if [ "$(adbs 'id -u')" = "0" ]; then ROOT_DROP=1; fi

echo "serial=$S reps=$REPS configs=$CONFIGS tokens=$NTOK drop_caches=$ROOT_DROP"
echo "csv=$OUT"
ROUND=1
while [ "$ROUND" -le "$REPS" ]; do
  for cfg in $CONFIGS; do
    ENVS=$(cfg_env "$cfg") || exit 2
    adbs 'sync'
    if [ "$ROOT_DROP" = 1 ]; then adbs 'echo 3 > /proc/sys/vm/drop_caches'; fi
    sleep "$PAUSE"
    TB=$(tm); MB=$(memavail)
    LOG=$(mktemp 2>/dev/null || echo "$HERE/out/run.$$.log")
    MSYS_NO_PATHCONV=1 adb -s "$S" shell "cd /data/local/tmp/q4android && Q4_THREADS=4 Q4_EXPERT_CACHE=0 $ENVS taskset ff $BIN $S1 $S2 BENCH $TOKS /tmp/o $NTOK" > "$LOG" 2>&1
    RC=$?
    TA=$(tm); MA=$(memavail)
    MS=$(sed -n 's/.*ms_per_token: \([0-9.]*\).*/\1/p' "$LOG" | tail -1)
    RSS=$(sed -n 's/.*rss_kb=\([0-9]*\).*/\1/p' "$LOG" | tail -1)
    SYNCS=$(sed -n 's/.*syncs=\([0-9]*\).*/\1/p' "$LOG" | tail -1)
    MEX=$(sed -n 's/.*memavail_kb=\([0-9]*\).*/\1/p' "$LOG" | tail -1)
    : "${RSS:=0}"; : "${SYNCS:=0}"; : "${MEX:=0}"
    printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' "$ROUND" "$cfg" "${MS:-NaN}" "$SYNCS" "$RSS" "$MB" "$MA" "$MEX" "$TB" "$TA" >> "$OUT"
    echo "round $ROUND $cfg rc=$RC ms_per_token=${MS:-NaN} rss_kb=$RSS syncs=$SYNCS mem_before=$MB mem_after=$MA temp=$TB->$TA"
    if [ -z "${MS:-}" ] || [ "$RC" != 0 ]; then
      echo "!! run failed or missing ms_per_token; log:" >&2
      sed 's/\r$//' "$LOG" | tail -20 >&2
    fi
    if [ "$LOG" != "$HERE/out/run.$$.log" ]; then rm -f "$LOG"; else rm -f "$LOG"; fi
  done
  ROUND=$((ROUND + 1))
done

echo
echo "== summary (mean, min, max, spread=max-min) =="
awk -F',' 'NR>1 && $3 != "NaN" {
  k=$2; n[k]++; s[k]+=$3;
  if (!(k in mn) || $3+0 < mn[k]) mn[k]=$3+0;
  if (!(k in mx) || $3+0 > mx[k]) mx[k]=$3+0;
  mem[k]=($7+0)
  if (!(k in mnm) || $7+0 < mnm[k]) mnm[k]=$7+0;
  if (!(k in mxm) || $7+0 > mxm[k]) mxm[k]=$7+0;
}
END {
  for (k in n) {
    mean=s[k]/n[k];
    printf "%-10s n=%d mean=%.2f min=%.2f max=%.2f spread=%.2f mem_after_min=%.0fMB mem_after_max=%.0fMB\n", k, n[k], mean, mn[k], mx[k], mx[k]-mn[k], mnm[k]/1024, mxm[k]/1024;
  }
}' "$OUT" | sort
echo "csv=$OUT"
