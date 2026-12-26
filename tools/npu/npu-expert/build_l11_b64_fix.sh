#!/bin/bash
# Rebuild all 192 layer-11 W8 B64 contexts/blobs with fixed dequantization.
# Resumable: skips experts whose blob exists on phone. PAR=6 default.
set -u
SDK=/home/yoav/qairt-sdk/qairt/2.53.0.261127
WORK=/home/yoav/npu-work/npu-expert
cd "$WORK" || exit 1
source /home/yoav/npu-work/env.sh
export PATH=/home/yoav/platform-tools:$PATH
PAR=${PAR:-6}
mkdir -p l11_b64_fix_work/ctx l11_b64_fix_work/logs l11_b64_fix_work/libs
D=/data/local/tmp/qnn-expert
adb shell "mkdir -p $D/data/l11_w8_b64_fix $D/ctx/l11_w8_b64_fix $D/results/l11_w8_b64_fix" >/dev/null
python3 - <<'EOF'
import numpy as np
ids = np.fromfile("/home/yoav/npu-work/npu-expert/moe_l11_1024.ids", dtype="<u2")
ex = sorted(set(int(v) for v in ids))
open("/home/yoav/npu-work/npu-expert/l11_b64_fix_work/experts.txt", "w").write("\n".join(str(e) for e in ex) + "\n")
print("distinct experts", len(ex))
EOF
build_one() {
  exec </dev/null
  e="$1"
  blob="$D/data/l11_w8_b64_fix/e${e}.bin"
  if adb shell "[ -s $blob ]" </dev/null >/dev/null 2>&1; then
    echo "skip $e"
    return 0
  fi
  cd "$WORK" || return 1
  NAME="real_l11_e${e}_b64"
  rm -f "l11_b64_fix_work/${NAME}.cpp" "l11_b64_fix_work/${NAME}.bin" "l11_b64_fix_work/ctx/${NAME}.htp.bin" "l11_b64_fix_work/libs/lib${NAME}.so"
  python3 make_real_l11_b64_fix.py "$e" > "l11_b64_fix_work/logs/${e}.onnx.log" 2>&1 || { echo "FAIL_ONNX $e"; return 1; }
  qnn-onnx-converter -i "l11_b64_fix_work/real_l11_e${e}_b64.onnx" --input_list calib_x64.txt --float_bitwidth 16 --weights_bitwidth 8 --act_bitwidth 16 --use_per_row_quantization --restrict_quantization_steps "-0x8000 0x7F7F" --quantization_overrides enc_l11_b64_fix.json -o "l11_b64_fix_work/${NAME}.cpp" > "l11_b64_fix_work/logs/${e}.conv.log" 2>&1 || { echo "FAIL_CONV $e"; return 1; }
  rm -f "l11_b64_fix_work/real_l11_e${e}_b64.onnx"
  podman run --rm --security-opt label=disable --userns=keep-id -v /home/yoav:/home/yoav -e HOME=/home/yoav -w /home/yoav/npu-work d4f828389f8a sh /home/yoav/npu-work/build_modellib.sh "$SDK" "$WORK/l11_b64_fix_work/${NAME}.cpp" "$WORK/l11_b64_fix_work/${NAME}.bin" "$NAME" "$WORK/l11_b64_fix_work/libs" > "l11_b64_fix_work/logs/${e}.modellib.log" 2>&1 || { echo "FAIL_MODEL $e"; return 1; }
  echo "{\"graphs\": [{\"graph_names\": [\"${NAME}\"], \"vtcm_mb\": 8, \"O\": 3}], \"devices\": [{\"dsp_arch\": \"v73\", \"soc_id\": 43, \"pd_session\": \"unsigned\", \"device_id\": 0}]}" > "l11_b64_fix_work/htp_inner_${NAME}.conf"
  echo "{\"backend_extensions\": {\"shared_library_path\": \"${SDK}/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so\", \"config_file_path\": \"${WORK}/l11_b64_fix_work/htp_inner_${NAME}.conf\"}}" > "l11_b64_fix_work/htp_wrapper_${NAME}.json"
  qnn-context-binary-generator --model "$WORK/l11_b64_fix_work/libs/lib${NAME}.so" --backend "$SDK/lib/x86_64-linux-clang/libQnnHtp.so" --binary_file "$WORK/l11_b64_fix_work/ctx/${NAME}.htp" --output_dir "$WORK/l11_b64_fix_work/ctx" --config_file "$WORK/l11_b64_fix_work/htp_wrapper_${NAME}.json" --log_level info > "l11_b64_fix_work/logs/${e}.ctx.log" 2>&1 || { echo "FAIL_CTX $e"; return 1; }
  adb push "l11_b64_fix_work/ctx/${NAME}.htp.bin" "$D/ctx/l11_w8_b64_fix/" >/dev/null 2>&1 || { echo "FAIL_PUSH $e"; return 1; }
  adb shell "cd $D && export LD_LIBRARY_PATH=/data/local/tmp/qnn-poc/lib ADSP_LIBRARY_PATH=/data/local/tmp/qnn-poc/dsp && ./bin/qnn_layer genblob ctx/l11_w8_b64_fix/${NAME}.htp.bin data/l11_w8_b64_fix/e${e}.bin > results/l11_w8_b64_fix/gen_${e}.txt 2>&1 && test -s data/l11_w8_b64_fix/e${e}.bin" || { echo "FAIL_GEN $e"; return 1; }
  rm -f "l11_b64_fix_work/${NAME}.cpp" "l11_b64_fix_work/${NAME}.bin" "l11_b64_fix_work/libs/lib${NAME}.so" "l11_b64_fix_work/ctx/${NAME}.htp.bin"
  echo "done $e"
}
N=0
PIDS=()
while read -r e; do
  [ -z "$e" ] && continue
  N=$((N+1))
  build_one "$e" > "l11_b64_fix_work/logs/worker_${e}.txt" 2>&1 &
  PIDS+=($!)
  if [ "${#PIDS[@]}" -ge "$PAR" ]; then
    wait "${PIDS[0]}"
    PIDS=("${PIDS[@]:1}")
  fi
  if [ $((N % 10)) -eq 0 ]; then
    built=$(adb shell "ls $D/data/l11_w8_b64_fix/e*.bin 2>/dev/null | wc -l" </dev/null | tr -d '\r')
    echo "progress $N/192 built=$built"
  fi
done < l11_b64_fix_work/experts.txt
wait
built=$(adb shell "ls $D/data/l11_w8_b64_fix/e*.bin 2>/dev/null | wc -l" </dev/null | tr -d '\r')
fails=$(grep -l "^FAIL" l11_b64_fix_work/logs/worker_*.txt 2>/dev/null | wc -l)
echo "FINAL built=$built fail_workers=$fails of $N"
