#!/system/bin/sh
# Run one prompt with plain llama-cli (no pager) on Maple-Preview.
# Usage: maple_run.sh NAME TOKENS CTX PROMPT KV_TYPE THREADS [EXTRA_ARGS]
NAME=$1
TOKENS=${2:-16}
CTX=${3:-4096}
PROMPT=${4:-short_session.txt}
KV=${5:-q4_0}
THREADS=${6:-4}
EXTRA=${7:-}
MODEL=${MAPLE_MODEL:-/data/local/tmp/models/maple-preview-TQ1_0-head-Q4_K.gguf}
cd /data/local/tmp/qwen4 || exit 1
mkdir -p runs
rm -f "runs/$NAME.log" "runs/$NAME.csv" "runs/$NAME.exit" "runs/$NAME.oom" "runs/$NAME.swap"
./bin/llama-cli -m "$MODEL" \
  --perf -c "$CTX" -t "$THREADS" -ngl 0 --fit off --no-mmproj --no-warmup --reasoning off --temp 0 --top-p 0.8 --top-k 20 --presence-penalty 1.5 --seed 1 \
  $EXTRA -ctk "$KV" -ctv "$KV" \
  -n "$TOKENS" --ignore-eos -f "runs/$PROMPT" > "runs/$NAME.log" 2>&1 &
LPID=$!
# Highest oom priority via Magisk root, same as the pager runs.
su -c "echo -1000 > /proc/$LPID/oom_score_adj" 2>/dev/null
cat "/proc/$LPID/oom_score_adj" > "runs/$NAME.oom" 2>/dev/null
./bin/monitor "$LPID" "runs/$NAME.csv" &
MPID=$!
( while kill -0 "$LPID" 2>/dev/null; do awk '/VmSwap/{print $2}' "/proc/$LPID/status" 2>/dev/null; sleep 1; done ) > "runs/$NAME.swap" &
SPID=$!
wait "$LPID"
RC=$?
kill "$MPID" "$SPID" 2>/dev/null
wait "$MPID" 2>/dev/null
wait "$SPID" 2>/dev/null
echo "$RC" > "runs/$NAME.exit"
