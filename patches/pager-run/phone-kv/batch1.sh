#!/bin/sh
set -x
cd /tmp/phonekv
E="LLAMA_KV_PAGED=1 LLAMA_KV_PAGED_DIR=/data/local/tmp/qwen4/kvspill LLAMA_KV_PAGED_HOT_MB=32 LLAMA_KV_PAGED_INDEXER_HOT_MB=16 LLAMA_KV_PAGED_SINK=4 LLAMA_KV_PAGED_TOPK=64 LLAMA_KV_PAGED_INDEXER_COMPACT=1"
for r in 1 2 3; do
  python3 quiet_paged.py "s16_f16_k64_r$r" 2500 lru 4 16 512 phonekv/short.txt f16 "$E" 47 5
done
for r in 1 2 3; do
  python3 quiet_paged.py "s64_f16_k64_r$r" 2500 lru 4 64 512 phonekv/short.txt f16 "$E" 47 5
done
for r in 1 2 3; do
  python3 quiet_paged.py "s128_f16_k64_r$r" 2500 lru 4 128 512 phonekv/short.txt f16 "$E" 47 5
done
python3 quiet_paged.py d4k_q4_0_k64 2500 lru 4 16 16384 agent_4k.txt q4_0 "$E" 47 5
python3 quiet_paged.py d16k_q4_0_k64 2500 lru 4 16 16384 agent_16k.txt q4_0 "$E" 47 5
python3 quiet_paged.py d32k_q4_0_k64 2500 lru 4 16 32768 agent_32k.txt q4_0 "$E" 47 5
echo BATCH1_DONE
