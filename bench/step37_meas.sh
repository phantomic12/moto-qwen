#!/bin/sh
set -u
Q=/home/yoav/q4tmp
S1=/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
S2=/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf
PPLTXT=$Q/step29_ppl_text_4k.txt
BIN=step37_final_16k
cd "$Q"
run256() {
  name=$1; shift
  sleep 35
  sh step33_ppl256.sh "$BIN" "$name" "$@" > /dev/null 2>&1
  echo "=== $name $* ==="
  grep -E "ppl_result|prefill_phase|prefill_moe_types" "$name.log"
}
run1024() {
  name=$1; shift
  sleep 45
  sh step32_ppl1024.sh "$BIN" "$name" "$@" > /dev/null 2>&1
  echo "=== $name $* ==="
  grep -E "ppl_result|prefill_phase|prefill_moe_types" "$name.log"
}
for r in 1 2 3; do
  run256 s37_ab256_off_r$r Q4_IQ1M_LANE=0
  run256 s37_ab256_on_r$r Q4_IQ1M_LANE=1
done
echo AB37_256_DONE
for r in 1 2 3; do
  run1024 s37_ab1024_off_r$r Q4_IQ1M_LANE=0
  run1024 s37_ab1024_on_r$r Q4_IQ1M_LANE=1
done
echo AB37_1024_DONE
sleep 90
cd /home/yoav/blood/proj
/usr/bin/time -v -o "$Q/s37_ppl4k.time" env Q4_THREADS=8 Q4_ACCEL=off \
  Q4_PREFILL_BATCH=1024 Q4_PROFILE=1 Q4_PPL=1 Q4_KV=turbo4 \
  "$BIN" "$S1" "$S2" PPL "$PPLTXT" /tmp/s37_ppl4k_out 4000 \
  > "$Q/s37_ppl4k.log" 2>&1
echo "RC4K_$?" >> "$Q/s37_ppl4k.log"
cd "$Q"
sleep 90
python3 step32_host_session.py --binary /home/yoav/blood/proj/bin/step36_final_16k \
  --s1 "$S1" --s2 "$S2" --out "$Q/s37_sess_old.csv" --json "$Q/s37_sess_old.json" \
  > "$Q/s37_sess_old.log" 2>&1
grep SUMMARY "$Q/s37_sess_old.log"
sleep 90
python3 step32_host_session.py --binary /home/yoav/blood/proj/bin/step37_final_16k \
  --s1 "$S1" --s2 "$S2" --out "$Q/s37_sess_new.csv" --json "$Q/s37_sess_new.json" \
  > "$Q/s37_sess_new.log" 2>&1
grep SUMMARY "$Q/s37_sess_new.log"
echo MEAS37_DONE
