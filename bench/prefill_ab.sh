#!/system/bin/sh
# Interleaved A/B prefill harness for the 719-token turn on rtwo.
# Runs on the phone. Uses spare ports only; does not stop :8090.
# Env:
#   AB_LABEL_A, AB_BIN_A, AB_FLAGS_A
#   AB_LABEL_B, AB_BIN_B, AB_FLAGS_B
#   AB_PAIRS (default 3)
#   AB_PORT_BASE (default 18300)
#   AB_RESULTS (default /data/local/tmp/qwen4chat/ab_results.tsv)
set -u
DIR=/data/local/tmp/qwen4chat
REQ=$DIR/e2e_req2.json
M1=/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
M2=/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf
PAIRS=${AB_PAIRS:-3}
PORT_BASE=${AB_PORT_BASE:-18300}
RESULTS=${AB_RESULTS:-$DIR/ab_results.tsv}
TAG=${AB_TAG:-ab}
BASE_ENV="Q4_ACCEL=off Q4_QKV_NPU=0 Q4_ATTN_NPU=0 Q4_FFN_NPU=0 Q4_MOE_NPU=0 Q4_FULL_ATTN_NPU=0 Q4_KV=q8_0 Q4_KV_DIR=$DIR/kv_final_s54 Q4_PREFILL_BATCH=1024 Q4_GPU_TB=4 Q4_GPU_LWS=64 LLAMA_CTX=16384 Q4_PROFILE=1 Q4_CHUNK_PROFILE=1"

btemp() { cat /sys/class/power_supply/battery/temp 2>/dev/null | tr -d '\r'; }
ztemp() { cat /sys/class/thermal/thermal_zone$1/temp 2>/dev/null | tr -d '\r'; }

cool_run() {
  tag=$1
  # Screen off, no fan, room air, USB connected (charging, Full/Charging).
  # Cool before every run so both runs in a pair start from the same state:
  # wait until battery is 30.0-31.0 C and stays there for 10 s (max 600 s wait).
  input keyevent KEYCODE_SLEEP >/dev/null 2>&1 || true
  waited=0; stable=0
  while [ $waited -lt 600 ]; do
    bt=$(btemp)
    if [ -n "$bt" ] && [ "$bt" -ge 300 ] && [ "$bt" -le 310 ]; then
      stable=$((stable + 1))
      if [ $stable -ge 2 ]; then break; fi
    else
      stable=0
    fi
    sleep 5; waited=$((waited + 5))
  done
  echo "COOL $tag waited_s=$waited battery_temp=$(btemp) battery_status=$(cat /sys/class/power_supply/battery/status 2>/dev/null | tr -d '\r')"
}

run_one() {
  pair=$1; slot=$2; label=$3; bin=$4; flags=$5
  port=$((PORT_BASE + slot))
  log=$DIR/${TAG}_p${pair}_${slot}_${label}.log
  resp=$DIR/${TAG}_p${pair}_${slot}_${label}.json
  bt=$(btemp); z50=$(ztemp 50); z76=$(ztemp 76)
  # shellcheck disable=SC2086
  env $BASE_ENV $flags nohup $DIR/qwen4-chat-server -listen 127.0.0.1:$port \
    -blood $bin -shard1 $M1 -shard2 $M2 > $log 2>&1 < /dev/null &
  sp=$!
  ok=0
  for i in $(seq 1 40); do
    if curl -s http://127.0.0.1:$port/healthz | grep -q ok; then ok=1; break; fi
    sleep 2
  done
  if [ $ok -ne 1 ]; then echo "ERROR health pair=$pair slot=$slot label=$label"; kill $sp 2>/dev/null; return 1; fi
  curl -s -X POST http://127.0.0.1:$port/chat -H "Content-Type: application/json" \
    --data-binary @$REQ > $resp
  cp=$(pgrep -P $sp | head -1)
  kill $sp $cp 2>/dev/null
  sleep 2
  ft=$(sed -n 's/.*"first_token_ms":\([0-9.]*\).*/\1/p' $resp | tail -1)
  if [ -z "$ft" ]; then
    echo "ERROR response pair=$pair slot=$slot label=$label resp=$(head -c 120 $resp)"
    printf '%s\t%s\t%s\tFAIL\tFAIL\tFAIL\tFAIL\tFAIL\tFAIL\tFAIL\tFAIL\tFAIL\tFAIL\tFAIL\t%s\t%s\n' \
      "$pair" "$slot" "$label" "$bt" "$z50/$z76" >> $RESULTS
    return 1
  fi
  ms=$(sed -n 's/.*"tokens":[0-9]*,"ms":\([0-9.]*\).*/\1/p' $resp | tail -1)
  toks=$(sed -n 's/.*"tokens":\([0-9]*\),"ms":.*/\1/p' $resp | tail -1)
  dec=$(awk -v a="$ms" -v b="$ft" 'BEGIN { if (a == "" || b == "") print "FAIL"; else printf "%.3f", (a - b) / 1000.0 }')
  ptot=$(sed -n 's/.*prefill_phase:.* tot_ms=\([0-9.]*\).*/\1/p' $log | tail -1)
  recr=$(sed -n 's/.*prefill_phase:.* attn_recr_ms=\([0-9.]*\).*/\1/p' $log | tail -1)
  ffn=$(sed -n 's/.*prefill_phase:.* ffn_ms=\([0-9.]*\).*/\1/p' $log | tail -1)
  moe=$(sed -n 's/.*prefill_moe_profile:.* moe_ms=\([0-9.]*\).*/\1/p' $log | tail -1)
  qkv=$(sed -n 's/.*q4_kernel_prof: kind=qkv path=batched type=Q4_K .* total_ms=\([0-9.]*\).*/\1/p' $log | tail -1)
  iq1s=$(awk -F'|' '/prefill_moe_types:/ {for(i=1;i<=NF;i++) if($i ~ /IQ1S gate_ms/){gsub(/.*gate_ms=/,"",$i); split($i,x," "); printf "%s", x[1]}}' $log | tail -1)
  iq1sr=$(awk -F'|' '/prefill_moe_types:/ {for(i=1;i<=NF;i++) if($i ~ /IQ1S gate_ms/){gsub(/.*gmac_s=/,"",$i); printf "%s", $i}}' $log | tail -1)
  spin=$(sed -n 's/.*prefill_moe_detail:.* gate_spin_ms=\([0-9.]*\) down_spin_ms=\([0-9.]*\).*/\1\/\2/p' $log | tail -1)
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$pair" "$slot" "$label" "$ptot" "$recr" "$ffn" "$moe" "$qkv" "$iq1s" "$iq1sr" "$spin" "$ft" "$ms" "$dec" "$bt" "$z50/$z76" >> $RESULTS
  echo "RESULT pair=$pair slot=$slot label=$label prefill=$ptot recr=$recr moe=$moe qkv=$qkv iq1s_ms=$iq1s iq1s_gmac_s=$iq1sr spin=$spin first=$ft total=$ms decode_s=$dec tokens=$toks bt=$bt z=$z50/$z76"
}

mkdir -p $DIR
printf 'pair\tslot\tlabel\tprefill_ms\trecr_ms\tffn_ms\tmoe_ms\tqkv_ms\tiq1s_ms\tiq1s_gmac_s\tspin_gate_down\tfirst_token_ms\ttotal_ms\tdecode_s\tbat_temp\tz50_z76\n' > $RESULTS
echo "HARNESS start tag=$TAG pairs=$PAIRS A=$AB_LABEL_A:$AB_BIN_A:$AB_FLAGS_A B=$AB_LABEL_B:$AB_BIN_B:$AB_FLAGS_B"
p=1
while [ $p -le $PAIRS ]; do
  if [ $((p % 2)) -eq 1 ]; then
    cool_run "p${p}_s0"
    run_one $p 0 "$AB_LABEL_A" "$AB_BIN_A" "$AB_FLAGS_A"
    cool_run "p${p}_s1"
    run_one $p 1 "$AB_LABEL_B" "$AB_BIN_B" "$AB_FLAGS_B"
  else
    cool_run "p${p}_s0"
    run_one $p 0 "$AB_LABEL_B" "$AB_BIN_B" "$AB_FLAGS_B"
    cool_run "p${p}_s1"
    run_one $p 1 "$AB_LABEL_A" "$AB_BIN_A" "$AB_FLAGS_A"
  fi
  p=$((p + 1))
done
echo "HARNESS done"
