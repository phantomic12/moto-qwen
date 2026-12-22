#!/bin/sh
cd /tmp
run() {
  echo "=== $*"
  python3 /tmp/quiet_run.py "$@" 47
  echo "RC=$?"
}
run b1500_t6 1500 lru 6 5 16 "LLAMA_EXPERT_PAGER_DEBUG=1"
run b1500_t4 1500 lru 4 5 16 "LLAMA_EXPERT_PAGER_DEBUG=1"
run b1500_t8 1500 lru 8 5 16 "LLAMA_EXPERT_PAGER_DEBUG=1"
run c2000_t4 2000 lru 4 5 16 "LLAMA_EXPERT_PAGER_DEBUG=1"
run c2500_t4 2500 lru 4 5 16 "LLAMA_EXPERT_PAGER_DEBUG=1"
run pin1500_t4 1500 pinned 4 5 16 "LLAMA_EXPERT_PAGER_DEBUG=1 LLAMA_EXPERT_PAGER_PIN_TRACE=/data/local/tmp/qwen4/runs/pin_trace.txt"
echo ALL_DONE
