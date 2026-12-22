#!/bin/sh
cd /tmp
run() {
  echo "=== $*"
  python3 /tmp/quiet_run.py "$@" 47
  echo "RC=$?"
}
run w4_2500 2500 lru 4 1 16 "LLAMA_EXPERT_PAGER_DEBUG=1 LLAMA_EXPERT_PAGER_WORKERS=4"
run w6_2500 2500 lru 4 1 16 "LLAMA_EXPERT_PAGER_DEBUG=1 LLAMA_EXPERT_PAGER_WORKERS=6"
run pin2500 2500 pinned 4 1 16 "LLAMA_EXPERT_PAGER_DEBUG=1 LLAMA_EXPERT_PAGER_PIN_TRACE=/data/local/tmp/qwen4/runs/pin_trace.txt"
run c3000 3000 lru 4 1 16 "LLAMA_EXPERT_PAGER_DEBUG=1"
echo SCREEN_DONE
