#!/bin/sh
# Sweep suffix prefill batch size on the same 2-turn prompt (turn 2 has 489 new tokens).
set -u
cd "$(dirname "$0")/.."
out="${1:-bench/prefill_sweep.csv}"
ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
echo "setting,round,prompt_tokens,prefill_ms,decode_ms,total_ms" > "$out"
run_one() {
  name=$1; extra=$2; rounds=${3:-1}
  i=1
  while [ "$i" -le "$rounds" ]; do
    echo "$(ts) START $name round $i"
    Q4_EXTRA="$extra" python bench/agent_session.py --rounds 1 --targets 300,600 2>&1 | \
      awk -F, -v n="$name" -v r="$i" 'NR==3 {gsub(/\r/,"",$5); print n","r","$2","$3","$4","$5}' >> "$out"
    rc=$?
    if [ "$rc" -ne 0 ]; then
      echo "$(ts) ERROR $name round $i rc=$rc"
    else
      echo "$(ts) DONE $name round $i"
    fi
    i=$((i + 1))
  done
}
run_one cpu_b128 "Q4_ACCEL=off Q4_PREFILL_BATCH=128" 3
run_one cpu_b256 "Q4_ACCEL=off Q4_PREFILL_BATCH=256" 3
run_one cpu_b512 "Q4_ACCEL=off Q4_PREFILL_BATCH=512" 3
run_one gpu_tb4_b128 "Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64 Q4_PREFILL_BATCH=128" 3
run_one gpu_tb4_b256 "Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64 Q4_PREFILL_BATCH=256" 3
run_one gpu_tb4_b512 "Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64 Q4_PREFILL_BATCH=512" 3
echo "$(ts) ALL DONE"
cat "$out"
