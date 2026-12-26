#!/bin/bash
# Dump real layer-11 256-token batch (x, top-8 ids, gate weights) on Fedora.
set -eu
cd /home/yoav/npu-work/npu-expert
source /home/yoav/npu-work/env.sh
Q4_THREADS=8 Q4_ACCEL=off Q4_PREFILL_BATCH=256 Q4_PROFILE=1 Q4_PPL=1 Q4_KV=turbo4 \
  Q4_MOE_ROUTE_STATS=1 Q4_MOE_DUMP_PREFIX=/home/yoav/npu-work/npu-expert/moe_l11_256 \
  Q4_MOE_DUMP_LAYER=11 \
  /home/yoav/blood/proj/bin/step38_final_16k \
  /home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf \
  /home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf \
  PPL /home/yoav/q4tmp/step29_ppl_text_4k.txt /tmp/l11_256_out 256 \
  > logs/dump_l11_256.log 2>&1
ls -la moe_l11_256.x moe_l11_256.ids moe_l11_256.w
echo DUMP_DONE
