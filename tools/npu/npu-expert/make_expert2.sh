#!/bin/bash
# Build a second ternary expert graph (different seed) W4A16 context for the
# cross-expert prepared-buffer refill test. Run on Fedora.
set -eu
SDK=/home/yoav/qairt-sdk/qairt/2.53.0.261127
WORK=/home/yoav/npu-work/npu-expert
cd "$WORK"
mkdir -p libs ctx logs
source /home/yoav/npu-work/env.sh
for B in 256 512; do
  python3 make_expert_onnx.py --batch "$B" --seed 5678 --out "expert2_b${B}" > "logs/onnx2_b${B}.log" 2>&1
  NAME="expert2_b${B}_w4"
  qnn-onnx-converter -i "expert2_b${B}.onnx" --input_list "expert2_b${B}_calib.txt" \
    --weights_bitwidth 4 --act_bitwidth 16 \
    --restrict_quantization_steps "-0x8000 0x7F7F" \
    --use_per_row_quantization --float_bitwidth 16 \
    -o "${NAME}.cpp" > "logs/conv_${NAME}.log" 2>&1
  podman run --rm --security-opt label=disable --userns=keep-id \
    -v /home/yoav:/home/yoav -e HOME=/home/yoav -w /home/yoav/npu-work d4f828389f8a \
    sh /home/yoav/npu-work/build_modellib.sh "$SDK" "$WORK/${NAME}.cpp" "$WORK/${NAME}.bin" \
    "$NAME" "$WORK/libs" > "logs/modellib_${NAME}.log" 2>&1
  cat > "htp_inner_${NAME}.conf" <<EOF
{"graphs": [{"graph_names": ["${NAME}"], "vtcm_mb": 8, "O": 3}], "devices": [{"dsp_arch": "v73", "soc_id": 43, "pd_session": "unsigned", "device_id": 0}]}
EOF
  cat > "htp_wrapper_${NAME}.json" <<EOF
{"backend_extensions": {"shared_library_path": "${SDK}/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so", "config_file_path": "${WORK}/htp_inner_${NAME}.conf"}}
EOF
  qnn-context-binary-generator --model "$WORK/libs/lib${NAME}.so" \
    --backend "$SDK/lib/x86_64-linux-clang/libQnnHtp.so" \
    --binary_file "$WORK/ctx/${NAME}.htp" --output_dir "$WORK/ctx" \
    --config_file "$WORK/htp_wrapper_${NAME}.json" --log_level info \
    > "logs/ctx_${NAME}.log" 2>&1
  echo "ctx ${NAME} done: $(ls -l ctx/${NAME}* | awk '{print $9, $5}')"
done
echo EXPERT2_DONE
