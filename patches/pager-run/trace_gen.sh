#!/system/bin/sh
# Generate a long coding-workload routing trace with four tasks.
cd /data/local/tmp/qwen4 || exit 1
mkdir -p runs
export LLAMA_MMAP_ADVICE=random
export LLAMA_EXPERT_PAGER_MB=2000
export LLAMA_EXPERT_PAGER_POLICY=lru
export LLAMA_EXPERT_PAGER_DEBUG=1
run_task() {
  ID=$1; PROMPT=$2; TOK=$3
  rm -f "runs/code_trace_$ID.txt" "runs/trace_$ID.log"
  LLAMA_EXPERT_PAGER_TRACE="/data/local/tmp/qwen4/runs/code_trace_$ID.txt" \
  ./bin/llama-cli-pager -m models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf \
    --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --perf \
    -c 2048 -t 4 -ngl 0 --fit off --no-mmproj --no-warmup --reasoning off --temp 0 --seed 1 -st -n "$TOK" \
    -f "runs/$PROMPT" > "runs/trace_$ID.log" 2>&1 &
  LPID=$!
  su -c "echo -1000 > /proc/$LPID/oom_score_adj" 2>/dev/null
  OOM=$(cat "/proc/$LPID/oom_score_adj" 2>/dev/null)
  echo "TASK_START $ID pid=$LPID oom=$OOM"
  wait "$LPID"
  RC=$?
  echo "TASK_DONE $ID rc=$RC"
}
run_task 1 prompt_python.txt 700
run_task 2 prompt_go.txt 700
run_task 3 prompt_shell.txt 700
run_task 4 prompt_review.txt 700
echo TRACE_GEN_DONE
