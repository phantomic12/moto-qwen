#!/bin/sh
# bench/ufs_rand.sh - driver for the queue-depth random-read benchmark.
#
# Answers the load-bearing number in the design doc: how fast this phone
# delivers ~1.6 MB *scattered* reads (one routed expert). The binary does the
# timing (O_DIRECT pread, per-op latency); this script picks the target, sweeps
# queue depth and prints one table.
#
#   adb push bench/bin/ufs_rand-aarch64 /data/local/tmp/
#   adb push bench/ufs_rand.sh          /data/local/tmp/
#   adb shell chmod 755 /data/local/tmp/ufs_rand-aarch64
#   adb shell 'sh /data/local/tmp/ufs_rand.sh /data/models/<model>.gguf'
#
# Args: <file-or-dir> [--scratch MB]
#   file   an existing file to read. Best: the 2-bit GGUF itself, so the run
#          writes nothing at all.
#   dir    a directory to create a scratch file in. Refused unless --scratch MB
#          is given, because it costs one full MB-sized pass of flash writes.
#
# Env: UFS_RAND_BIN   path to the binary (default: looked up next to this script)
#      UFS_RAND_SECS  seconds per sweep point, default 15
#
# Exit: 0 measured with O_DIRECT (trustworthy)
#       1 could not run (no binary / no file / open failed)
#       4 ran, but the numbers are not from flash: O_DIRECT was refused (page
#         cache), or the target file is sparse and its holes never reach storage
#
# Reading the output: the QD=1 row is what a naive mmap page fault costs; QD=8..32
# is what io_uring could reach, and the gap between them is the headroom
# ExpertStream Level 3 (design doc §14.4) chases. If QD=1 is within ~15% of QD=32,
# UFS latency is not the bottleneck and §14.3/14.4 are pointless.
#
# The benchmark opens the target O_RDONLY and cannot write; the only write this
# script can perform is the scratch file, and only when --scratch is asked for.

set -u

SECS="${UFS_RAND_SECS:-15}"
SCRATCH=0
MB=8192
TARGET=""

while [ $# -gt 0 ]; do
  case "$1" in
    --scratch) SCRATCH=1; MB="${2:-8192}"; shift 2 ;;
    -h|--help) awk 'NR>1 { if ($0 == "") exit; sub(/^# ?/, ""); print }' "$0"; exit 0 ;;
    -*) echo "ufs_rand.sh: unknown option $1" >&2; exit 2 ;;
    *) [ -z "$TARGET" ] && TARGET="$1" || { echo "ufs_rand.sh: one target only" >&2; exit 2; }
       shift ;;
  esac
done

[ -n "$TARGET" ] || { echo "ufs_rand.sh: give a model file (or a directory with --scratch MB)" >&2; exit 1; }
case "$MB" in ''|*[!0-9]*) echo "ufs_rand.sh: --scratch wants an integer MB count" >&2; exit 2 ;; esac

SCRIPT_DIR=$(cd "$(dirname "$0")" 2>/dev/null && pwd)

# A binary that exists is not necessarily one that runs here: an aarch64 build on
# an x86 host exits 126/127. With no arguments a working build prints usage and
# exits 2.
runnable() {
  [ -x "$1" ] || return 1
  "$1" >/dev/null 2>&1
  [ $? -lt 126 ]
}

BIN="${UFS_RAND_BIN:-}"
if [ -n "$BIN" ]; then
  runnable "$BIN" || { echo "!! UFS_RAND_BIN=$BIN is not runnable here" >&2; exit 1; }
else
  for cand in "$SCRIPT_DIR/bin/ufs_rand-aarch64" "$SCRIPT_DIR/bin/ufs_rand-host" \
              ./ufs_rand-aarch64 ./ufs_rand-host ./ufs_rand \
              "$(command -v ufs_rand 2>/dev/null || true)"; do
    if [ -n "$cand" ] && runnable "$cand"; then BIN="$cand"; break; fi
  done
fi
[ -n "$BIN" ] || {
  echo "!! no ufs_rand binary found; build it with bench/build_ufs_rand.sh" >&2
  echo "!! or set UFS_RAND_BIN=/path/to/ufs_rand (chmod 755 it after adb push:" >&2
  echo "!! a binary without the execute bit is skipped as unrunnable)" >&2
  exit 1
}
echo "== binary: $BIN"

# ---- pick or create the target -------------------------------------------
if [ -d "$TARGET" ]; then
  if [ "$SCRATCH" = 0 ]; then
    echo "!! $TARGET is a directory. Pass the GGUF to read (no writes), or" >&2
    echo "!! --scratch $MB to create a scratch file (one ${MB} MB write pass)." >&2
    exit 1
  fi
  FILE="$TARGET/ufsbench.bin"
  if [ ! -f "$FILE" ]; then
    FREE_KB=$(df -Pk "$TARGET" 2>/dev/null | awk 'NR==2 {print $4}')
    if [ -n "$FREE_KB" ] && [ "$FREE_KB" -lt $(( MB * 1024 + 262144 )) ]; then
      echo "!! $TARGET has $(( FREE_KB / 1024 )) MB free; need ${MB} MB plus margin" >&2
      exit 1
    fi
    echo "== creating ${MB} MB scratch file (once; delete it or reuse it next run)"
    dd if=/dev/zero of="$FILE" bs=1048576 count="$MB" conv=fsync 2>/dev/null || {
      echo "!! dd failed to create $FILE" >&2; exit 1; }
  else
    echo "== reusing existing $FILE"
  fi
elif [ -f "$TARGET" ]; then
  FILE="$TARGET"
  echo "== reading existing file (no writes): $FILE"
else
  echo "!! $TARGET is neither a directory nor a regular file" >&2
  exit 1
fi

SIZE=$(wc -c < "$FILE" 2>/dev/null || echo 0)
[ "$SIZE" -ge 65536 ] || { echo "!! cannot size $FILE" >&2; exit 1; }
echo "== size: $SIZE bytes"
# Which filesystem the target sits on: a tmpfs target is RAM no matter what the
# O_DIRECT column says, and the run is then a memory benchmark.
echo "== fs: $(df -P "$FILE" 2>/dev/null | awk 'NR == 2 {print $1, "on", $6}') (tmpfs/none = RAM)"

RC=0

run_one() {
  qd=$1; bs=$2; secs=$3
  out=$("$BIN" "$FILE" --bs "$bs" --qd "$qd" --seconds "$secs" 2>&1)
  if [ $? -ne 0 ]; then
    echo "!! qd=$qd bs=$bs failed:" >&2
    printf '%s\n' "$out" | sed 's/^/   /' >&2
    RC=1
    return 0
  fi
  line=$(printf '%s\n' "$out" | grep '^RESULT')
  if [ -z "$line" ]; then
    echo "!! qd=$qd bs=$bs ran but printed no RESULT line:" >&2
    printf '%s\n' "$out" | tail -3 | sed 's/^/   /' >&2
    RC=1
    return 0
  fi
  printf '%s\n' "$line" | awk '{
    for (i = 1; i <= NF; i++) { split($i, a, "="); v[a[1]] = a[2] }
    printf "%3s %9s %10.1f %9.0f %8.0f %8.0f %6s\n",
           v["qd"], v["bs"], v["mbps"], v["iops"], v["p50_us"], v["p99_us"], v["direct"]
    if (v["direct"] + 0 == 0)
      printf "   ! buffered run: this row measures RAM, not flash\n"
    if (v["sparse"] + 0 == 1)
      printf "   ! target has holes: these reads never reached storage\n"
    if (v["mbps"] + 0 > 10000)
      printf "   ! >10 GB/s is RAM-class: tmpfs target, or O_DIRECT ignored\n"
  }'
  case "$line" in
    *"direct=1"*"sparse=0"*) ;;
    *) RC=4 ;;
  esac
}

echo
printf '%3s %9s %10s %9s %8s %8s %6s\n' QD bs_bytes MB/s IOPS p50us p99us direct
printf '%3s %9s %10s %9s %8s %8s %6s\n' -- -------- ---- ---- ----- ----- ------

for qd in 1 4 8 16 32; do
  run_one "$qd" 1638400 "$SECS"
done

echo
echo "== same at the 2-bit expert size and the engram page size"
run_one 1  811008 10
run_one 32 811008 10
run_one 32 4096   10

if [ "$RC" = 4 ]; then
  echo
  echo "!! not a flash number: O_DIRECT was refused, or the target file is sparse."
  echo "!! Check the 'fs:' line above and use a file with real blocks (dd, not truncate)."
fi
echo "== done"
exit "$RC"
