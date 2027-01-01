#!/bin/sh
set -u
cd /home/yoav/moto-qwen-win-test || exit 1
LOG=bench/q4clock/run_hot_d.log
: > "$LOG"
while pgrep -f "clock_session.py --setting stock --tag stock_hot_charge" >/dev/null 2>&1; do
  sleep 5
done
echo "=== START cpu7_2208_mid2400_hot_charge $(date -Is) ===" >> "$LOG"
python3 -u bench/clock_session.py --setting cpu7_2208_mid2400 \
  --tag cpu7_2208_mid2400_hot_charge --session-tag clock_stock \
  --caps 2016000,2400000,2208000 --charge 4 --no-cool --outdir bench/q4clock >> "$LOG" 2>&1
rc=$?
echo "=== END cpu7_2208_mid2400_hot_charge rc=$rc $(date -Is) ===" >> "$LOG"
if [ "$rc" -ne 0 ]; then echo "FAILED cpu7_2208_mid2400_hot_charge" >> "$LOG"; exit 1; fi
echo "HOT_D_DONE $(date -Is)" >> "$LOG"
