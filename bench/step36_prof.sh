#!/bin/sh
set -u
Q=/home/yoav/q4tmp
S1=/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
S2=/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf
BIN=/home/yoav/blood/proj/bin/step36_sym_16k
PPLTXT=$Q/step29_ppl_text_4k.txt
cd /home/yoav/blood/proj
n=$1
sleep 90
( while :; do echo "$(date +%s.%N) $(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq | tr "\n" " ")" >> $Q/s36_freq_$n.log; sleep 0.25; done ) &
MP=$!
/home/yoav/perfshare/perf record -e cycles:u -F 6000 -o $Q/s36_prof$n.perf -- \
  env Q4_THREADS=8 Q4_ACCEL=off Q4_PREFILL_BATCH=1024 Q4_PROFILE=1 Q4_PPL=1 Q4_KV=turbo4 \
  $BIN "$S1" "$S2" PPL "$PPLTXT" /tmp/s36_out$n $n > $Q/s36_prof$n.log 2>&1
echo RC_$? >> $Q/s36_prof$n.log
kill $MP 2>/dev/null
wait $MP 2>/dev/null
echo PROF_${n}_DONE
