#!/system/bin/sh
# Run one prompt with the patched pager and optional paged-KV env switches.
# Usage: run_paged.sh NAME CACHE POLICY THREADS TOKENS CTX PROMPT KV_TYPE EXTRA_ENV
NAME=$1
CACHE=$2
POLICY=$3
THREADS=${4:-4}
TOKENS=${5:-16}
CTX=${6:-512}
PROMPT=${7:-short.txt}
KV=${8:-f16}
EXTRA=${9:-}
cd /data/local/tmp/qwen4 || exit 1
mkdir -p runs/phonekv
case "$PROMPT" in
  /*) PFILE="$PROMPT" ;;
  *)  PFILE="runs/$PROMPT" ;;
esac
rm -f "runs/phonekv/$NAME.log" "runs/phonekv/$NAME.csv" "runs/phonekv/$NAME.exit" "runs/phonekv/$NAME.oom" "runs/phonekv/$NAME.swap" "runs/phonekv/$NAME.mem"
export LLAMA_MMAP_ADVICE=random
export LLAMA_EXPERT_PAGER_MB="$CACHE"
export LLAMA_EXPERT_PAGER_POLICY="$POLICY"
if [ -n "$EXTRA" ]; then eval "export $EXTRA"; fi
env | grep -E '^LLAMA_' | sort > "runs/phonekv/$NAME.env"
./bin/llama-cli-pager -m models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --perf -lv "${LLAMA_RUN_LV:-4}" \
  -c "$CTX" -t "$THREADS" -ngl 0 --fit off --no-mmproj --no-warmup --reasoning off --temp 0 --seed 1 \
  -ctk "$KV" -ctv "$KV" \
  -n "$TOKENS" --ignore-eos -f "$PFILE" > "runs/phonekv/$NAME.log" 2>&1 &
LPID=$!
su -c "echo -1000 > /proc/$LPID/oom_score_adj" 2>/dev/null
cat "/proc/$LPID/oom_score_adj" > "runs/phonekv/$NAME.oom" 2>/dev/null
./bin/monitor "$LPID" "runs/phonekv/$NAME.csv" &
MPID=$!
( while kill -0 "$LPID" 2>/dev/null; do awk '/VmSwap/{print $2}' "/proc/$LPID/status" 2>/dev/null; sleep 1; done ) > "runs/phonekv/$NAME.swap" &
SPID=$!
wait "$LPID"
RC=$?
kill "$MPID" "$SPID" 2>/dev/null
wait "$MPID" 2>/dev/null
wait "$SPID" 2>/dev/null
echo "$RC" > "runs/phonekv/$NAME.exit"
grep -E 'MemFree|MemAvailable|SwapFree|SwapTotal' /proc/meminfo > "runs/phonekv/$NAME.mem" 2>/dev/null
