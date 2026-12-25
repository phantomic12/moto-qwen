#!/system/bin/sh
# Step 31 NPU page-cache fault measurement (phone, 8-token BENCH).
# Runs off/npu pairs, cooled 30 s, samples meminfo and /proc/<pid>/stat.
cd /data/local/tmp/q4android || exit 1
S1=/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
S2=/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf
B=/data/local/tmp/q4android/qwen4_bench_tokens.bin
NPUDIR=/data/local/tmp/qnn-poc
CTX=/data/local/tmp/qnn-poc/ctx/head_w8a16r.bin
BIN=/data/local/tmp/q4android/qwen4_stack_npuprof
OUT=/data/local/tmp/q4android/npu_step1.log
: > "$OUT"

memline() {
  awk '/^(MemFree|MemAvailable|Cached|Active\(file\)|Inactive\(file\)|Mlocked|SwapFree|KReclaimable|SReclaimable|Slab|SUnreclaim):/{printf "%s=%s ", $1, $2}' /proc/meminfo
}
temps() {
  printf "temps "
  for z in /sys/class/thermal/thermal_zone*/type; do
    t=$(cat "$z" 2>/dev/null) || continue
    case "$t" in *nspss*|*npu*|*cpu*|*gpu*) p=${z%type}temp; echo -n "$t=$(cat "$p" 2>/dev/null) ";; esac
  done
  echo
}
check_batt() {
  cap=$(cat /sys/class/power_supply/battery/capacity 2>/dev/null)
  st=$(cat /sys/class/power_supply/battery/status 2>/dev/null)
  echo "battery=$cap status=$st" >> "$OUT"
  if [ -z "$cap" ] || [ "$cap" -lt 50 ]; then echo "STOP_BATTERY cap=$cap" >> "$OUT"; exit 3; fi
}
run_one() {
  label=$1
  accel=$2
  check_batt
  echo "=== RUN $label accel=$accel start=$(date +%H:%M:%S) ===" >> "$OUT"
  echo "mem_before $(memline)" >> "$OUT"
  temps >> "$OUT"
  log=/data/local/tmp/q4android/npu_run_${label}.log
  if [ "$accel" = npu ]; then
    Q4_THREADS=4 Q4_EXPERT_CACHE=0 Q4_PROFILE=1 Q4_ACCEL=npu \
      Q4_ACCEL_NPU_DIR="$NPUDIR" Q4_ACCEL_BIN="$CTX" \
      Q4_LOGITS_OUT="/data/local/tmp/q4android/npu_logits_${label}.f32" \
      taskset ff "$BIN" "$S1" "$S2" BENCH "$B" /tmp/unused 8 > "$log" 2>&1 &
  else
    Q4_THREADS=4 Q4_EXPERT_CACHE=0 Q4_PROFILE=1 Q4_ACCEL=off \
      Q4_LOGITS_OUT="/data/local/tmp/q4android/npu_logits_${label}.f32" \
      taskset ff "$BIN" "$S1" "$S2" BENCH "$B" /tmp/unused 8 > "$log" 2>&1 &
  fi
  pid=$!
  min_free=999999999; min_avail=999999999; max_cached=0; min_cached=999999999
  max_rss=0; max_rssfile=0; end_rssfile=0; max_minflt=0; max_majflt=0; max_rchar=0; max_readb=0; samples=0
  while kill -0 "$pid" 2>/dev/null; do
    mi=$(awk '/^(MemFree|MemAvailable|Cached):/{print $2}' /proc/meminfo)
    set -- $mi
    [ "$1" -lt "$min_free" ] && min_free=$1
    [ "$2" -lt "$min_avail" ] && min_avail=$2
    [ "$3" -gt "$max_cached" ] && max_cached=$3
    [ "$3" -lt "$min_cached" ] && min_cached=$3
    if [ -r "/proc/$pid/status" ]; then
      rss=$(awk '/^VmRSS:/{print $2}' "/proc/$pid/status" 2>/dev/null)
      rf=$(awk '/^RssFile:/{print $2}' "/proc/$pid/status" 2>/dev/null)
      [ -n "$rss" ] && [ "$rss" -gt "$max_rss" ] && max_rss=$rss
      if [ -n "$rf" ]; then
        [ "$rf" -gt "$max_rssfile" ] && max_rssfile=$rf
        end_rssfile=$rf
      fi
      stt=$(cat "/proc/$pid/stat" 2>/dev/null)
      if [ -n "$stt" ]; then
        mf=$(echo "$stt" | awk '{print $10}')
        mj=$(echo "$stt" | awk '{print $12}')
        [ -n "$mf" ] && [ "$mf" -gt "$max_minflt" ] && max_minflt=$mf
        [ -n "$mj" ] && [ "$mj" -gt "$max_majflt" ] && max_majflt=$mj
      fi
    fi
    io=$(cat "/proc/$pid/io" 2>/dev/null)
    if [ -n "$io" ]; then
      rc=$(echo "$io" | awk '/^rchar:/{print $2}')
      rb=$(echo "$io" | awk '/^read_bytes:/{print $2}')
      [ -n "$rc" ] && [ "$rc" -gt "$max_rchar" ] && max_rchar=$rc
      [ -n "$rb" ] && [ "$rb" -gt "$max_readb" ] && max_readb=$rb
    fi
    samples=$((samples + 1))
    sleep 0.25
  done
  wait "$pid"; rc=$?
  echo "rc=$rc samples=$samples" >> "$OUT"
  echo "min_free_kb=$min_free min_avail_kb=$min_avail max_cached_kb=$max_cached min_cached_kb=$min_cached max_rss_kb=$max_rss max_rssfile_kb=$max_rssfile end_rssfile_kb=$end_rssfile max_minflt=$max_minflt max_majflt=$max_majflt max_rchar=$max_rchar max_read_bytes=$max_readb" >> "$OUT"
  echo "mem_after $(memline)" >> "$OUT"
  temps >> "$OUT"
  grep -E 'bench threads|q4_accel:|q4_expert_cache|decode_profile|^\[' "$log" >> "$OUT"
  grep -E 'numa|MemAvailable' "$log" >> "$OUT" 2>/dev/null || true
  sleep 30
}
run_one off1 off
run_one npu1 npu
run_one off2 off
run_one npu2 npu
run_one off3 off
run_one npu3 npu
echo "ALL_DONE $(date +%H:%M:%S)" >> "$OUT"
