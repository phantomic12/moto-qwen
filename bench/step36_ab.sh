#!/bin/sh
set -u
cd /home/yoav/q4tmp
BIN=step36_test_16k
run() {
  name=$1; shift
  sleep 35
  sh step33_ppl256.sh "$BIN" "$name" "$@" > /dev/null 2>&1
  echo "=== $name $* ==="
  grep -E "ppl_result|prefill_phase|prefill_moe_types" "$name.log"
}
for r in 1 2 3; do
  run s36_g_off_r$r Q4_IQ1M_GUFUSE=0
  run s36_g_on_r$r Q4_IQ1M_GUFUSE=1
done
echo AB36_DONE
