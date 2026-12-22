#!/system/bin/sh
NAME=$1
CACHE=$2
POLICY=$3
TOKENS=${4:-16}
TRACE=${5:-}
EXTRA=${6:-}
THREADS=${7:-6}
cd /data/local/tmp/qwen4 || exit 1
mkdir -p runs
rm -f "runs/$NAME.log" "runs/$NAME.csv" "runs/$NAME.exit" "runs/$NAME.oom"
if [ -n "$TRACE" ]; then rm -f "runs/$TRACE"; fi
export LLAMA_MMAP_ADVICE=random
export LLAMA_EXPERT_PAGER_MB="$CACHE"
export LLAMA_EXPERT_PAGER_POLICY="$POLICY"
if [ -n "$TRACE" ]; then export LLAMA_EXPERT_PAGER_TRACE="/data/local/tmp/qwen4/runs/$TRACE"; fi
if [ -n "$EXTRA" ]; then eval "export $EXTRA"; fi
./bin/llama-cli-pager -m models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --perf \
  -c 512 -t "$THREADS" -ngl 0 --fit off --no-mmproj --no-warmup --reasoning off --temp 0 --seed 1 -st -n "$TOKENS" \
  -p 'Write a Python function is_palindrome.' > "runs/$NAME.log" 2>&1 &
LPID=$!
# Protect the model process from lmkd: highest oom score priority via Magisk root.
su -c "echo -1000 > /proc/$LPID/oom_score_adj" 2>/dev/null
cat "/proc/$LPID/oom_score_adj" > "runs/$NAME.oom" 2>/dev/null
./bin/monitor "$LPID" "runs/$NAME.csv" &
MPID=$!
wait "$LPID"
RC=$?
kill "$MPID" 2>/dev/null
wait "$MPID" 2>/dev/null
echo "$RC" > "runs/$NAME.exit"
