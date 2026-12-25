#!/bin/sh
# Step 30 host-side turbo4 V runs (no phone).
set -u
cd /home/yoav/blood/proj
BIN=./bin/qwen4_stack_t4host16k
S1=/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
S2=/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf
SHORT=/home/yoav/q4tmp/quality_prompt256.bin
LONG=/home/yoav/q4tmp/step29_long_gen_tokens.bin
PPLTXT=/home/yoav/q4tmp/step29_ppl_text_4k.txt
OUT=/home/yoav/q4tmp
THLOG=$OUT/step30_thermal.log
: > "$THLOG"
therm() {
  echo "== $1 $(date -u +%H:%M:%S) zones=$(for f in /sys/class/thermal/thermal_zone*/temp; do cat "$f" 2>/dev/null; printf ','; done)" >> "$THLOG"
}
run_gen() {
  name=$1; kv=$2; prompt=$3; gen=$4; outids=$5
  therm "before $name"
  /usr/bin/time -v -o "$OUT/step30_${name}.time" env Q4_THREADS=8 Q4_ACCEL=off \
    Q4_PREFILL_BATCH=1024 Q4_PROFILE=1 Q4_GREEDY=1 Q4_KV="$kv" \
    "$BIN" "$S1" "$S2" GEN "$prompt" "$OUT/$outids" "$gen" \
    > "$OUT/step30_${name}.log" 2>&1
  echo "RC_$? $name" >> "$OUT/step30_${name}.log"
  therm "after $name"
}
run_ppl() {
  name=$1; kv=$2
  therm "before $name"
  /usr/bin/time -v -o "$OUT/step30_${name}.time" env Q4_THREADS=8 Q4_ACCEL=off \
    Q4_PREFILL_BATCH=1024 Q4_PROFILE=1 Q4_PPL=1 Q4_KV="$kv" \
    "$BIN" "$S1" "$S2" PPL "$PPLTXT" /tmp/step30_ppl_out 4000 \
    > "$OUT/step30_${name}.log" 2>&1
  echo "RC_$? $name" >> "$OUT/step30_${name}.log"
  therm "after $name"
}

echo "START $(date -u +%H:%M:%S)" > "$OUT/step30_progress.log"
sleep 30
run_gen short_q8_0 q8_0 "$SHORT" 220 step30_short_q8_0_ids.txt
echo "DONE short_q8_0 $(date -u +%H:%M:%S)" >> "$OUT/step30_progress.log"
sleep 30
run_gen short_turbo4 turbo4 "$SHORT" 220 step30_short_turbo4_ids.txt
echo "DONE short_turbo4 $(date -u +%H:%M:%S)" >> "$OUT/step30_progress.log"
sleep 30
run_gen long_q8_0 q8_0 "$LONG" 128 step30_long_q8_0_ids.txt
echo "DONE long_q8_0 $(date -u +%H:%M:%S)" >> "$OUT/step30_progress.log"
sleep 30
run_gen long_turbo4 turbo4 "$LONG" 128 step30_long_turbo4_ids.txt
echo "DONE long_turbo4 $(date -u +%H:%M:%S)" >> "$OUT/step30_progress.log"
sleep 30
run_ppl ppl4k_q8_0 q8_0
echo "DONE ppl4k_q8_0 $(date -u +%H:%M:%S)" >> "$OUT/step30_progress.log"
sleep 30
run_ppl ppl4k_turbo4 turbo4
echo "DONE ppl4k_turbo4 $(date -u +%H:%M:%S)" >> "$OUT/step30_progress.log"
echo "ALL_DONE $(date -u +%H:%M:%S)" >> "$OUT/step30_progress.log"
