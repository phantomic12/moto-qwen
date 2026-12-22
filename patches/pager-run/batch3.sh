#!/bin/sh
cd /tmp
run() {
  NAME=$1; CACHE=$2; POLICY=$3; THREADS=$4; NREP=$5; TOKENS=$6; EXTRA=$7; START=${8:-1}
  echo "=== $NAME start=$START n=$NREP tokens=$TOKENS"
  python3 /tmp/quiet_run.py "$NAME" "$CACHE" "$POLICY" "$THREADS" "$NREP" "$TOKENS" "$EXTRA" 47 "$START"
  echo "RC=$?"
}
PIN="LLAMA_EXPERT_PAGER_DEBUG=1 LLAMA_EXPERT_PAGER_PIN_TRACE=/data/local/tmp/qwen4/runs/pin_trace.txt"
run long64_pin 2500 pinned 4 5 64 "$PIN" 1
run long128_pin 2500 pinned 4 5 128 "$PIN" 1
run pref_prev_pin 2500 pinned 4 4 16 "LLAMA_EXPERT_PAGER_DEBUG=1 LLAMA_EXPERT_PAGER_PREFETCH_PREV=1 LLAMA_EXPERT_PAGER_PIN_TRACE=/data/local/tmp/qwen4/runs/pin_trace.txt" 2
run w12_pin 2500 pinned 4 4 16 "LLAMA_EXPERT_PAGER_DEBUG=1 LLAMA_EXPERT_PAGER_WORKERS=12 LLAMA_EXPERT_PAGER_PIN_TRACE=/data/local/tmp/qwen4/runs/pin_trace.txt" 2
echo BATCH3_DONE
