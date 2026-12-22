#!/bin/sh
cd /tmp
run() {
  NAME=$1; CACHE=$2; POLICY=$3; THREADS=$4; TOKENS=$5; EXTRA=$6
  echo "=== $NAME"
  python3 /tmp/quiet_run.py "$NAME" "$CACHE" "$POLICY" "$THREADS" 1 "$TOKENS" "$EXTRA" 47
  echo "RC=$?"
}
run pref_prev_pin 2500 pinned 4 16 "LLAMA_EXPERT_PAGER_DEBUG=1 LLAMA_EXPERT_PAGER_PREFETCH_PREV=1 LLAMA_EXPERT_PAGER_PIN_TRACE=/data/local/tmp/qwen4/runs/pin_trace.txt"
run w12_pin 2500 pinned 4 16 "LLAMA_EXPERT_PAGER_DEBUG=1 LLAMA_EXPERT_PAGER_WORKERS=12 LLAMA_EXPERT_PAGER_PIN_TRACE=/data/local/tmp/qwen4/runs/pin_trace.txt"
run w16_pin 2500 pinned 4 16 "LLAMA_EXPERT_PAGER_DEBUG=1 LLAMA_EXPERT_PAGER_WORKERS=16 LLAMA_EXPERT_PAGER_PIN_TRACE=/data/local/tmp/qwen4/runs/pin_trace.txt"
echo SCREEN3_DONE
