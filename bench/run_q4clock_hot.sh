#!/bin/sh
set -u
cd /home/yoav/moto-qwen-win-test || exit 1
LOG=bench/q4clock/run_hot.log
: > "$LOG"
while pgrep -f "clock_session.py --setting" >/dev/null 2>&1; do
  sleep 5
done
ADB=/home/yoav/platform-tools/adb
$ADB -s 192.168.1.147:5555 shell dumpsys battery reset >/dev/null 2>&1 || true
echo "=== START stock_hot_charge $(date -Is) ===" >> "$LOG"
python3 -u bench/clock_session.py --setting stock --tag stock_hot_charge --session-tag clock_stock \
  --caps 2016000,2803200,3187200 --charge 4 --no-cool --outdir bench/q4clock >> "$LOG" 2>&1
rc=$?
echo "=== END stock_hot_charge rc=$rc $(date -Is) ===" >> "$LOG"
if [ "$rc" -ne 0 ]; then echo "FAILED stock_hot_charge" >> "$LOG"; exit 1; fi
echo "HOT_DONE $(date -Is)" >> "$LOG"
