#!/bin/sh
set -u
cd /home/yoav/moto-qwen-win-test || exit 1
LOG=bench/q4clock/run_rest.log
: > "$LOG"
while pgrep -f "clock_session.py --setting stock --tag stock_r1" >/dev/null 2>&1; do
  sleep 10
done
run_one() {
  name=$1; tag=$2; st=$3; caps=$4; charge=$5
  echo "=== START $name $(date -Is) ===" >> "$LOG"
  python3 -u bench/clock_session.py --setting "$name" --tag "$tag" --session-tag "$st" \
    --caps "$caps" --charge "$charge" --cool-to 29.0 --outdir bench/q4clock >> "$LOG" 2>&1
  rc=$?
  echo "=== END $name rc=$rc $(date -Is) ===" >> "$LOG"
  if [ "$rc" -ne 0 ]; then
    echo "FAILED $name" >> "$LOG"
    exit 1
  fi
}
run_one cpu7_2592 cpu7_2592_r1 clock_2592 2016000,2803200,2592000 0
run_one cpu7_2400_mid2600 cpu7_2400_mid2600_r1 clock_2400 2016000,2600000,2400000 0
run_one cpu7_2208_mid2400 cpu7_2208_mid2400_r1 clock_2208 2016000,2400000,2208000 0
echo "ALL_DONE $(date -Is)" >> "$LOG"
