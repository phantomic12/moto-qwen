#!/bin/bash
# Build W4A16 small expert graphs (batch 8,16,32,64): single-shape contexts
# and one multi-shape context with weight_sharing_enabled (plus one without
# sharing to compare binary size). Run on Fedora.
set -eu
SDK=/home/yoav/qairt-sdk/qairt/2.53.0.261127
WORK=/home/yoav/npu-work/npu-expert
cd "$WORK"
mkdir -p libs ctx logs
source /home/yoav/npu-work/env.sh

for B in 8 16 32 64; do
  python3 make_expert_onnx.py --batch "$B" --out "expert_b${B}" > "logs/onnx_b${B}.log" 2>&1
done
python3 make_small_inputs.py

NAMES=""
for B in 8 16 32 64; do
  NAME="expert_b${B}_w4"
  qnn-onnx-converter -i "expert_b${B}.onnx" --input_list "expert_b${B}_calib.txt" \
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
  NAMES="${NAMES}${WORK}/libs/lib${NAME}.so,"
  echo "single ${NAME} done: $(ls -l ctx/${NAME}* | awk '{print $5}')"
done
MODELS="${NAMES%,}"

for VARIANT in ws noshare; do
  CONF="htp_inner_multi_${VARIANT}.conf"
  WRAP="htp_wrapper_multi_${VARIANT}.json"
  GJSON='[{"graph_names": ["expert_b8_w4"], "vtcm_mb": 8, "O": 3, "finalize_config": {"weight_sharing_channel_tile_size": 128}}, {"graph_names": ["expert_b16_w4"], "vtcm_mb": 8, "O": 3, "finalize_config": {"weight_sharing_channel_tile_size": 128}}, {"graph_names": ["expert_b32_w4"], "vtcm_mb": 8, "O": 3, "finalize_config": {"weight_sharing_channel_tile_size": 128}}, {"graph_names": ["expert_b64_w4"], "vtcm_mb": 8, "O": 3, "finalize_config": {"weight_sharing_channel_tile_size": 128}}]'
  if [ "$VARIANT" = ws ]; then
    echo "{\"graphs\": ${GJSON}, \"context\": {\"weight_sharing_enabled\": true}, \"devices\": [{\"dsp_arch\": \"v73\", \"soc_id\": 43, \"pd_session\": \"unsigned\", \"device_id\": 0}]}" > "$CONF"
  else
    echo "{\"graphs\": ${GJSON}, \"devices\": [{\"dsp_arch\": \"v73\", \"soc_id\": 43, \"pd_session\": \"unsigned\", \"device_id\": 0}]}" > "$CONF"
  fi
  echo "{\"backend_extensions\": {\"shared_library_path\": \"${SDK}/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so\", \"config_file_path\": \"${WORK}/${CONF}\"}}" > "$WRAP"
  qnn-context-binary-generator --model "$MODELS" \
    --backend "$SDK/lib/x86_64-linux-clang/libQnnHtp.so" \
    --binary_file "$WORK/ctx/multi_w4_${VARIANT}.htp" --output_dir "$WORK/ctx" \
    --config_file "$WORK/${WRAP}" --log_level info \
    > "logs/ctx_multi_${VARIANT}.log" 2>&1
  echo "multi ${VARIANT} done: $(ls -l ctx/multi_w4_${VARIANT}* | awk '{print $5}')"
done
echo SMALL_DONE
