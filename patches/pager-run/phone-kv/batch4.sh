#!/bin/sh
set -x
cd /tmp/phonekv
BASE="LLAMA_KV_PAGED=1 LLAMA_KV_PAGED_DIR=/data/local/tmp/qwen4/kvspill LLAMA_KV_PAGED_HOT_MB=32 LLAMA_KV_PAGED_INDEXER_HOT_MB=16 LLAMA_KV_PAGED_SINK=4 LLAMA_KV_PAGED_TOPK=64 LLAMA_KV_PAGED_INDEXER_COMPACT=1"
LFU="$BASE LLAMA_PAGER_LFU=1"
for r in 1 2 3; do
  python3 quiet_paged.py lru_s64_16k_r$r 2500 lru 4 64 16384 phonekv/short.txt q4_0 "$BASE" 47 5
  python3 quiet_paged.py lfu_s64_16k_r$r 2500 lru 4 64 16384 phonekv/short.txt q4_0 "$LFU" 47 5
done
echo BATCH4_DONE
