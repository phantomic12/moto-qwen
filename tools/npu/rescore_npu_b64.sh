#!/bin/bash
# Re-score NPU dense on all 24 passages with the block-64 QKV layer 0-1 contexts.
set -u
cd "$(dirname "$0")/../.."
for spec in \
  "01 399" "02 424" "03 443" "04 421" "05 526" "06 479" "07 434" "08 441" "09 456" "10 427" "11 441" "12 423" \
  "13 502" "14 517" "15 515" "16 471" "17 537" "18 437" "19 584" "20 449" "21 513" "22 475" "23 482" "24 482"; do
  set -- $spec
  n=$1
  B=$2
  txt=/data/local/tmp/qwen4chat/npu_corpus/passage${n}.txt
  [ -f "$txt" ] || txt=/data/local/tmp/qwen4chat/npu_corpus/passage${n}.txt
  out=/data/local/tmp/npu_corpus_out/passage${n}_npu_b64.log
  MSYS_NO_PATHCONV=1 adb shell "ls $out >/dev/null 2>&1" && continue
  MSYS_NO_PATHCONV=1 adb shell "env LD_LIBRARY_PATH=/data/local/tmp/qnn-poc/lib ADSP_LIBRARY_PATH=/data/local/tmp/qnn-poc/dsp Q4_THREADS=8 Q4_ACCEL=off Q4_PREFILL_BATCH=1024 Q4_PROFILE=0 Q4_PPL=1 Q4_CHUNK_PROFILE=0 Q4_KV=q8_0 Q4_KV_DIR=/data/local/tmp/npu_corpus_kv2_b64 Q4_QKV_NPU_VERBOSE=0 Q4_ATTN_NPU_VERBOSE=0 Q4_FFN_NPU_VERBOSE=0 Q4_QKV_NPU=1 Q4_ATTN_NPU=1 Q4_FFN_NPU=1 /data/local/tmp/npu-dense/qwen4_stack_qkv19 /data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf /data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf PPL $txt /data/local/tmp/npu_corpus_out/out_${n}_npu_b64 $B > $out 2>&1"
  echo "done passage$n npu_b64 rc=$? $(MSYS_NO_PATHCONV=1 adb shell "grep -ao 'ppl_result: count=[0-9]* sum_nll=[0-9.eE+-]*' $out | head -1")" >> /tmp/rescore_b64_progress.log
done
echo complete >> /tmp/rescore_b64_progress.log
