#!/bin/sh
Q=/home/yoav/q4tmp
S1=/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
S2=/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf
PPLTXT=$Q/step29_ppl_text_4k.txt
cd /home/yoav/blood/proj
/usr/bin/time -v -o "$Q/s37_ppl4k.time" env Q4_THREADS=8 Q4_ACCEL=off \
  Q4_PREFILL_BATCH=1024 Q4_PROFILE=1 Q4_PPL=1 Q4_KV=turbo4 \
  /home/yoav/blood/proj/bin/step37_final_16k "$S1" "$S2" PPL "$PPLTXT" /tmp/s37_ppl4k_out 4000 \
  > "$Q/s37_ppl4k.log" 2>&1
echo "RC4K_$?" >> "$Q/s37_ppl4k.log"
echo PPL37_4K_DONE
