#!/system/bin/sh
# One cooled off/npu pair for NPU memory-pressure experiments.
# Usage: LABEL=name [env options] sh npu_pair.sh
cd /data/local/tmp/q4android || exit 1
S1=/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
S2=/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf
B=/data/local/tmp/q4android/qwen4_bench_tokens.bin
NPUDIR=/data/local/tmp/qnn-poc
CTX=${CTX:-/data/local/tmp/qnn-poc/ctx/head_w8a16r.bin}
BIN=${BIN:-/data/local/tmp/q4android/qwen4_stack_npuprof}
LABEL=${LABEL:-pair}
OUT=/data/local/tmp/q4android/npu_pairs.log
memline() {
  awk '/^(MemFree|MemAvailable|Cached|KReclaimable|Mlocked):/{printf "%s=%s ", $1, $2}' /proc/meminfo
}
check_batt() {
  cap=$(cat /sys/class/power_supply/battery/capacity 2>/dev/null)
  echo "battery=$cap status=$(cat /sys/class/power_supply/battery/status 2>/dev/null)" >> "$OUT"
  if [ -z "$cap" ] || [ "$cap" -lt 50 ]; then echo "STOP_BATTERY cap=$cap" >> "$OUT"; exit 3; fi
}
run_one() {
  label=$1
  accel=$2
  check_batt
  echo "=== PAIR $LABEL RUN $label accel=$accel start=$(date +%H:%M:%S) ===" >> "$OUT"
  echo "mem_before $(memline)" >> "$OUT"
  log=/data/local/tmp/q4android/pair_${LABEL}_${label}.log
  if [ "$accel" = npu ]; then
    Q4_THREADS=4 Q4_EXPERT_CACHE=0 Q4_PROFILE=1 Q4_ACCEL=npu \
      Q4_ACCEL_NPU_DIR="$NPUDIR" Q4_ACCEL_BIN="$CTX" \
      taskset ff "$BIN" "$S1" "$S2" BENCH "$B" /tmp/unused 8 > "$log" 2>&1 &
  else
    Q4_THREADS=4 Q4_EXPERT_CACHE=0 Q4_PROFILE=1 Q4_ACCEL=off \
      taskset ff "$BIN" "$S1" "$S2" BENCH "$B" /tmp/unused 8 > "$log" 2>&1 &
  fi
  pid=$!
  min_free=999999999; min_avail=999999999; max_cached=0; min_cached=999999999
  max_rssfile=0; max_majflt=0; samples=0
  while kill -0 "$pid" 2>/dev/null; do
    mi=$(awk '/^(MemFree|MemAvailable|Cached):/{print $2}' /proc/meminfo)
    set -- $mi
    [ "$1" -lt "$min_free" ] && min_free=$1
    [ "$2" -lt "$min_avail" ] && min_avail=$2
    [ "$3" -gt "$max_cached" ] && max_cached=$3
    [ "$3" -lt "$min_cached" ] && min_cached=$3
    if [ -r "/proc/$pid/status" ]; then
      rf=$(awk '/^RssFile:/{print $2}' "/proc/$pid/status" 2>/dev/null)
      [ -n "$rf" ] && [ "$rf" -gt "$max_rssfile" ] && max_rssfile=$rf
      stt=$(cat "/proc/$pid/stat" 2>/dev/null)
      if [ -n "$stt" ]; then
        mj=$(echo "$stt" | awk '{print $12}')
        [ -n "$mj" ] && [ "$mj" -gt "$max_majflt" ] && max_majflt=$mj
      fi
    fi
    samples=$((samples + 1))
    sleep 0.25
  done
  wait "$pid"; rc=$?
  echo "rc=$rc samples=$samples" >> "$OUT"
  echo "min_free_kb=$min_free min_avail_kb=$min_avail max_cached_kb=$max_cached min_cached_kb=$min_cached max_rssfile_kb=$max_rssfile max_majflt=$max_majflt" >> "$OUT"
  echo "mem_after $(memline)" >> "$OUT"
  grep -E 'bench threads|q4_accel:|decode_profile (tokens|sampling_head|routed_experts|dense_qkvz|other_dense)|^STOP' "$log" >> "$OUT"
  sleep 30
}
run_one off off
run_one npu npu
echo "PAIR_DONE $LABEL $(date +%H:%M:%S)" >> "$OUT"
