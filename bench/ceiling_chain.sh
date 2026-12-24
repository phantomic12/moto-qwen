#!/bin/sh
# Wait for the prefill sweep to exit, then run bench/ceiling_probe.sh for
# MAXSEQ 4096, 8192 and 16384 with f32 and q4_0 KV.
# Spare port 8091 only. Writes six rows to bench/ceiling.csv.
# Optional per-MAXSEQ binaries: set BLOOD_BIN_4096 / BLOOD_BIN_8192 /
# BLOOD_BIN_16384 to a phone path if a build differs from the probe default.
# Usage: bench/ceiling_chain.sh [SWEEP_PID] [OUT_CSV]
set -u
cd "$(dirname "$0")/.."
SWEEP_PID="${1:-42900}"
OUT="${2:-bench/ceiling.csv}"
RUN_TIMEOUT="${RUN_TIMEOUT:-4200}"
ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
pid_alive() {
  powershell.exe -NoProfile -Command "if (Get-Process -Id $1 -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }" >/dev/null 2>&1
}
if [ ! -s "$OUT" ]; then
  echo "seq,kv_format,prompt_tokens,prefill_ms,peak_used_mib,min_memavailable_mib,exit_code" > "$OUT"
fi
echo "$(ts) CHAIN start, waiting for sweep pid $SWEEP_PID"
while pid_alive "$SWEEP_PID"; do
  echo "$(ts) CHAIN still waiting for sweep pid $SWEEP_PID"
  sleep 20
done
echo "$(ts) CHAIN sweep pid $SWEEP_PID exited"

run_probe() {
  seq=$1
  kv=$2
  bin_var="BLOOD_BIN_$seq"
  bin=$(eval "echo \"\${$bin_var:-}\"")
  if [ -n "$bin" ]; then
    set -- "$seq" "$kv" "$bin" "$OUT"
  else
    set -- "$seq" "$kv" /data/local/tmp/q4android/qwen4_stack_gpu "$OUT"
  fi
  before=$(wc -l < "$OUT" 2>/dev/null | tr -d ' ')
  echo "$(ts) CHAIN START $seq $kv bin=$3"
  timeout -k 15 "$RUN_TIMEOUT" sh bench/ceiling_probe.sh "$@"
  rc=$?
  after=$(wc -l < "$OUT" 2>/dev/null | tr -d ' ')
  if [ "$after" -le "$before" ]; then
    # probe died before it could write its row (timeout or early exit)
    echo "$seq,$kv,0,0,0,-1,$rc" >> "$OUT"
    echo "$(ts) CHAIN NO ROW $seq $kv rc=$rc, wrote failure row"
  else
    echo "$(ts) CHAIN DONE $seq $kv rc=$rc"
  fi
  echo "$(ts) CHAIN END $seq $kv"
}

for seq in 4096 8192 16384; do
  run_probe "$seq" f32
  run_probe "$seq" q4_0
done

echo "$(ts) CHAIN ALL DONE"
cat "$OUT"
