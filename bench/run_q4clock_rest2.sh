#!/bin/sh
set -u
cd /home/yoav/moto-qwen-win-test || exit 1
LOG=bench/q4clock/run_rest2.log
: > "$LOG"
run_one() {
  name=$1; tag=$2; st=$3; caps=$4; expect=$5; charge=$6
  echo "=== START $name $(date -Is) ===" >> "$LOG"
  if [ -n "$expect" ]; then
    python3 -u bench/clock_session.py --setting "$name" --tag "$tag" --session-tag "$st" \
      --caps "$caps" --expect-caps "$expect" --charge "$charge" --cool-to 30.0 --outdir bench/q4clock >> "$LOG" 2>&1
  else
    python3 -u bench/clock_session.py --setting "$name" --tag "$tag" --session-tag "$st" \
      --caps "$caps" --charge "$charge" --cool-to 30.0 --outdir bench/q4clock >> "$LOG" 2>&1
  fi
  rc=$?
  echo "=== END $name rc=$rc $(date -Is) ===" >> "$LOG"
  if [ "$rc" -ne 0 ]; then
    echo "FAILED $name" >> "$LOG"
    exit 1
  fi
}
run_one cpu7_2592 cpu7_2592_r1 clock_stock 2016000,2803200,2592000 2016000,2803200,2592000 0
run_one cpu7_2400_mid2600 cpu7_2400_mid2600_r1 clock_stock 2016000,2600000,2400000 2016000,2592000,2342400 0
run_one cpu7_2208_mid2400 cpu7_2208_mid2400_r1 clock_stock 2016000,2400000,2208000 2016000,2323200,2092800 0
echo "ALL_DONE $(date -Is)" >> "$LOG"
