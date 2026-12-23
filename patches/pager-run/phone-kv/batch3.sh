#!/bin/sh
set -x
cd /tmp/phonekv
BASE="LLAMA_KV_PAGED=1 LLAMA_KV_PAGED_DIR=/data/local/tmp/qwen4/kvspill LLAMA_KV_PAGED_HOT_MB=32 LLAMA_KV_PAGED_INDEXER_HOT_MB=16 LLAMA_KV_PAGED_SINK=4 LLAMA_KV_PAGED_INDEXER_COMPACT=1"
E128="$BASE LLAMA_KV_PAGED_TOPK=128"
E256="$BASE LLAMA_KV_PAGED_TOPK=256"
E2048="$BASE LLAMA_KV_PAGED_TOPK=2048"
python3 quiet_paged.py fit32_k128_q4_0 2500 lru 4 16 32768 short_session.txt q4_0 "$E128" 47 5
python3 quiet_paged.py fit32_k256_q4_0 2500 lru 4 16 32768 short_session.txt q4_0 "$E256" 47 5
python3 quiet_paged.py fit32_k2048_q4_0 2500 lru 4 16 32768 short_session.txt q4_0 "$E2048" 47 5
echo BATCH3_DONE
