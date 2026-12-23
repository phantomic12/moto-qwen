#!/bin/sh
set -x
cd /tmp/phonekv
E64="LLAMA_KV_PAGED=1 LLAMA_KV_PAGED_DIR=/data/local/tmp/qwen4/kvspill LLAMA_KV_PAGED_HOT_MB=32 LLAMA_KV_PAGED_INDEXER_HOT_MB=16 LLAMA_KV_PAGED_SINK=4 LLAMA_KV_PAGED_TOPK=64 LLAMA_KV_PAGED_INDEXER_COMPACT=1"
python3 quiet_paged.py base32_dense_q4_0 2500 lru 4 16 32768 short_session.txt q4_0 "" 47 5
python3 quiet_paged.py base32_paged_k64_q4_0 2500 lru 4 16 32768 short_session.txt q4_0 "$E64" 47 5
python3 quiet_paged.py fit65_paged_k64_q4_0 2500 lru 4 16 65536 short_session.txt q4_0 "$E64" 47 5
python3 quiet_paged.py fit128_paged_k64_q4_0 2500 lru 4 16 131072 short_session.txt q4_0 "$E64" 47 5
echo BATCH2_DONE
