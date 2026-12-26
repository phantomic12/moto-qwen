#!/bin/sh
# Resumable per-block NPU sweep on Fedora. Run from /home/yoav/npu-work/npu-expert.
# One line per block in sweep40.log. CPU baseline column comes from cpu40_ms.txt
# (lines: "<block> <cpu_ms>") when present, else NA.
set -eu
WORK=${WORK:-/home/yoav/npu-work/npu-expert}
ADB=${ADB:-/home/yoav/platform-tools/adb}
LOG="$WORK/sweep40.log"
CPU="$WORK/cpu40_ms.txt"
cd "$WORK"
touch "$LOG"
for b in $(seq 0 39); do
  if grep -q "^blk $b " "$LOG"; then continue; fi
  dense="/data/local/tmp/qnn-expert/data/l11_blk${b}_dense.bin"
  ctxdir="/data/local/tmp/qnn-expert/ctx/l11_blk${b}_b64_fix"
  ctx=$("$ADB" shell "ls $ctxdir/real_blk${b}_e*_b64.htp.bin 2>/dev/null | head -n 1" </dev/null 2>/dev/null | tr -d '\r')
  [ -n "$ctx" ] || { echo "skip blk $b no ctx in $ctxdir"; continue; }
  "$ADB" shell "[ -s $dense ] && [ -s $ctx ]" </dev/null 2>/dev/null || { echo "skip blk $b missing dense or ctx"; continue; }
  nn=$(printf '%02d' "$b")
  for e in x ids w; do
    f="dump40/blk${nn}.$e"
    [ -s "$f" ] || { echo "skip blk $b missing $f"; continue 2; }
    "$ADB" push "$f" "/data/local/tmp/qnn-expert/data/blk${b}.$e" >/dev/null
  done
  out=$("$ADB" shell "cd /data/local/tmp/qnn-expert && export LD_LIBRARY_PATH=/data/local/tmp/qnn-poc/lib ADSP_LIBRARY_PATH=/data/local/tmp/qnn-poc/dsp && ./bin/qnn_stream_dense run $ctx $dense data/blk${b}.x data/blk${b}.ids data/blk${b}.w 1024 64 data/blk${b}_out.f32" </dev/null 2>&1)
  layer=$(printf '%s\n' "$out" | grep '^\[layer\] tokscale=' | tail -1 || true)
  [ -n "$layer" ] || { echo "blk $b FAIL"; continue; }
  wall=$(printf '%s\n' "$layer" | sed -n 's/.* wall_ms=\([0-9.]*\).*/\1/p')
  execms=$(printf '%s\n' "$layer" | sed -n 's/.* exec_ms=\([0-9.]*\).*/\1/p')
  readms=$(printf '%s\n' "$layer" | sed -n 's/.* read_ms=\([0-9.]*\).*/\1/p')
  gbps=$(printf '%s\n' "$layer" | sed -n 's/.* read_GB_s=\([0-9.]*\).*/\1/p')
  rbytes=$(printf '%s\n' "$layer" | sed -n 's/.* read_bytes=\([0-9]*\).*/\1/p')
  cpu=$(awk -v b="$b" '$1==b {print $2; exit}' "$CPU" 2>/dev/null || true)
  cpu=${cpu:-NA}
  rel=$(awk -v c="$cpu" -v w="$wall" 'BEGIN { if (c != "NA" && w+0 > 0) printf "%.3f", c / w; else print "NA" }')
  echo "blk $b wall_ms=$wall exec_ms=$execms read_ms=$readms read_bytes=$rbytes read_GB_s=$gbps cpu_ms=$cpu rel=$rel" >> "$LOG"
  tail -1 "$LOG"
done
