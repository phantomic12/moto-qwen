#!/bin/bash
# Build all per-layer dense contexts on Fedora with a worker pool.
# qkv/attn: 30 recurrent layers (il % 4 != 3); ffn: all 40 layers.
set -u
cd /home/yoav/npu-work/npu-dense
LOG=build/logs/all_layers_progress.log
PAR=${PAR:-4}
echo "all_layers start $(date -u +%FT%TZ) par=$PAR" >> "$LOG"
run_one() {
  shape=$1; L=$2
  if bash build_all_layers.sh "$shape" "$L" > "build/logs/one_${shape}_l${L}.log" 2>&1; then
    echo "ok $shape $L $(date -u +%FT%TZ)" >> "$LOG"
  else
    echo "FAIL $shape $L $(date -u +%FT%TZ)" >> "$LOG"
  fi
}
export -f run_one
TASKS=""
for L in $(seq 0 39); do
  if [ $((L % 4)) -ne 3 ]; then
    TASKS="$TASKS qkv:$L attn:$L"
  fi
  TASKS="$TASKS ffn:$L"
done
for t in $TASKS; do
  echo "${t%%:*} ${t##*:}"
done | xargs -n2 -P"$PAR" bash -c 'run_one "$0" "$1"'
echo "all_layers end $(date -u +%FT%TZ)" >> "$LOG"
