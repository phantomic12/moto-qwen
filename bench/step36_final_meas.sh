#!/bin/sh
set -u
Q=/home/yoav/q4tmp
S1=/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
S2=/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf
PPLTXT=$Q/step29_ppl_text_4k.txt
cd "$Q"
sleep 90
sh step32_ppl1024.sh step36_final_16k s36_1024
sleep 90
cd /home/yoav/blood/proj
/usr/bin/time -v -o "$Q/s36_ppl4k.time" env Q4_THREADS=8 Q4_ACCEL=off \
  Q4_PREFILL_BATCH=1024 Q4_PROFILE=1 Q4_PPL=1 Q4_KV=turbo4 \
  ./bin/step36_final_16k "$S1" "$S2" PPL "$PPLTXT" /tmp/s36_ppl4k_out 4000 \
  > "$Q/s36_ppl4k.log" 2>&1
echo "RC4K_$?" >> "$Q/s36_ppl4k.log"
cd "$Q"
sleep 90
python3 step32_host_session.py --binary /home/yoav/blood/proj/bin/step35_final_16k \
  --s1 "$S1" --s2 "$S2" --out "$Q/s36_sess_old.csv" --json "$Q/s36_sess_old.json" \
  > "$Q/s36_sess_old.log" 2>&1
grep SUMMARY "$Q/s36_sess_old.log"
sleep 90
python3 step32_host_session.py --binary /home/yoav/blood/proj/bin/step36_final_16k \
  --s1 "$S1" --s2 "$S2" --out "$Q/s36_sess_new.csv" --json "$Q/s36_sess_new.json" \
  > "$Q/s36_sess_new.log" 2>&1
grep SUMMARY "$Q/s36_sess_new.log"
echo FINAL36_MEAS_DONE
