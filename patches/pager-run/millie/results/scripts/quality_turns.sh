#!/system/bin/sh
# Two-turn output-control test with plain llama-cli (Millie runtime fork).
# Feeds two user turns through stdin, then /exit. No --ignore-eos, no -st.
# Usage: quality_turns.sh NAME [THREADS]
NAME=$1
THREADS=${2:-4}
MODEL=${MILLIE_MODEL:-/data/local/tmp/models/Millie-1.1-35B-A3B-Ternary.gguf}
cd /data/local/tmp/qwen4 || exit 1
mkdir -p runs
rm -f "runs/$NAME.log" "runs/$NAME.csv" "runs/$NAME.exit" "runs/$NAME.oom" "runs/$NAME.swap"
printf '%s\n%s\n%s\n' \
  'What is 17 * 23? Reply with only the number.' \
  'Now multiply that answer by 2. Reply with only the number.' \
  '/exit' | ./bin/llama-cli-millie -m "$MODEL" \
  --perf -c 4096 -t "$THREADS" -ngl 0 --fit off --no-mmproj --no-warmup --jinja --reasoning off \
  --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty 1.5 --repeat-penalty 1 --seed 1 \
  -ctk q4_0 -ctv q4_0 -n 128 > "runs/$NAME.log" 2>&1 &
LPID=$!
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
