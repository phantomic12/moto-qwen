#!/system/bin/sh
NAME=$1
BIN=$2
TOKENS=${3:-4}
EXTRA=${4:-}
cd /data/local/tmp/qwen4 || exit 1
rm -f "runs/$NAME.log" "runs/$NAME.csv" "runs/$NAME.exit"
export LLAMA_MMAP_ADVICE=random
export LLAMA_EXPERT_POPULATE=1
if [ -n "$EXTRA" ]; then eval "export $EXTRA"; fi
"$BIN" -m models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --perf \
  -c 512 -t 6 -ngl 0 --fit off --no-mmproj --reasoning off --temp 0 --seed 1 -st -n "$TOKENS" \
  -p 'Write a Python function is_palindrome.' > "runs/$NAME.log" 2>&1 &
LPID=$!
./bin/monitor "$LPID" "runs/$NAME.csv" &
MPID=$!
wait "$LPID"
RC=$?
kill "$MPID" 2>/dev/null
wait "$MPID" 2>/dev/null
echo "$RC" > "runs/$NAME.exit"
