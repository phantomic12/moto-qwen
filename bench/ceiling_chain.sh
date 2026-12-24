#!/bin/sh
# Wait for the prefill sweep to exit, then run bench/ceiling_probe.sh for
# MAXSEQ 4096, 8192 and 16384 with f32 and q4_0 KV.
# Spare port 8091 only. Writes six rows to bench/ceiling.csv, then a ~1500-token
# fill test at the largest MAXSEQ per format that stayed above 1.5 GB free
# (bench/ceiling_fill.csv).
# Per-MAXSEQ binaries on the phone: qwen4_stack_4k / _8k / _16k under
# /data/local/tmp/qwen4chat/bin/. BLOOD_BIN_4096 / BLOOD_BIN_8192 /
# BLOOD_BIN_16384 override them.
# Usage: bench/ceiling_chain.sh [SWEEP_PID] [OUT_CSV]
set -u
# Keep /data/... phone paths intact through Windows timeout.exe.
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'
cd "$(dirname "$0")/.."
SWEEP_PID="${1:-42900}"
OUT="${2:-bench/ceiling.csv}"
FILL_OUT="bench/ceiling_fill.csv"
RUN_TIMEOUT="${RUN_TIMEOUT:-900}"
FILL_TIMEOUT="${FILL_TIMEOUT:-1200}"
ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
pid_alive() {
  powershell.exe -NoProfile -Command "if (Get-Process -Id $1 -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }" >/dev/null 2>&1
}
echo "seq,kv_format,allocated_kv_mib,min_memavailable_mib,completed" > "$OUT"
echo "seq,kv_format,prefix_prompt_tokens,prompt_tokens,prefill_ms,total_ms,prefix_reuse,min_memavailable_mib,completed" > "$FILL_OUT"
echo "$(ts) CHAIN start, waiting for sweep pid $SWEEP_PID"
while pid_alive "$SWEEP_PID"; do
  echo "$(ts) CHAIN still waiting for sweep pid $SWEEP_PID"
  sleep 20
done
echo "$(ts) CHAIN sweep pid $SWEEP_PID exited"

bin_for() {
  seq=$1
  case $seq in
    4096) def=/data/local/tmp/qwen4chat/bin/qwen4_stack_4k ;;
    8192) def=/data/local/tmp/qwen4chat/bin/qwen4_stack_8k ;;
    16384) def=/data/local/tmp/qwen4chat/bin/qwen4_stack_16k ;;
    *) def=/data/local/tmp/q4android/qwen4_stack_gpu ;;
  esac
  bin_var="BLOOD_BIN_$seq"
  eval "echo \"\${$bin_var:-$def}\""
}

run_probe() {
  seq=$1
  kv=$2
  bin=$(bin_for "$seq")
  before=$(wc -l < "$OUT" 2>/dev/null | tr -d ' ')
  echo "$(ts) CHAIN START $seq $kv bin=$bin"
  timeout -k 15 "$RUN_TIMEOUT" sh bench/ceiling_probe.sh "$seq" "$kv" "$bin" "$OUT"
  rc=$?
  after=$(wc -l < "$OUT" 2>/dev/null | tr -d ' ')
  if [ "$after" -le "$before" ]; then
    # probe died before it could write its row (timeout or early exit)
    echo "$seq,$kv,0,-1,no" >> "$OUT"
    echo "$(ts) CHAIN NO ROW $seq $kv rc=$rc, wrote failure row"
  else
    echo "$(ts) CHAIN DONE $seq $kv rc=$rc"
  fi
  echo "$(ts) CHAIN END $seq $kv"
}

run_fill() {
  seq=$1
  kv=$2
  bin=$(bin_for "$seq")
  before=$(wc -l < "$FILL_OUT" 2>/dev/null | tr -d ' ')
  echo "$(ts) CHAIN START fill $seq $kv bin=$bin"
  timeout -k 15 "$FILL_TIMEOUT" sh bench/ceiling_probe.sh fill "$seq" "$kv" "$bin" "$FILL_OUT"
  rc=$?
  after=$(wc -l < "$FILL_OUT" 2>/dev/null | tr -d ' ')
  if [ "$after" -le "$before" ]; then
    echo "$seq,$kv,0,0,0,0,no,-1,no" >> "$FILL_OUT"
    echo "$(ts) CHAIN NO ROW fill $seq $kv rc=$rc, wrote failure row"
  else
    echo "$(ts) CHAIN DONE fill $seq $kv rc=$rc"
  fi
  echo "$(ts) CHAIN END fill $seq $kv"
}

for seq in 4096 8192 16384; do
  run_probe "$seq" f32
  run_probe "$seq" q4_0
done

TARGETS=$(python - "$OUT" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
for kv in ("f32", "q4_0"):
    ok = []
    for r in rows:
        try:
            avail = float(r["min_memavailable_mib"])
        except Exception:
            continue
        if r["kv_format"] == kv and r["completed"] == "yes" and avail >= 1536:
            ok.append(r)
    if ok:
        r = max(ok, key=lambda x: int(x["seq"]))
        print(r["seq"], kv)
    else:
        print("CHAIN no fill target for " + kv + " above 1.5 GB free", file=sys.stderr)
PY
)
echo "$TARGETS" | while read -r seq kv; do
  [ -z "$seq" ] && continue
  run_fill "$seq" "$kv"
done

echo "$(ts) CHAIN ALL DONE"
cat "$OUT"
echo "--- fill ---"
cat "$FILL_OUT"
