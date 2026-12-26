#!/bin/bash
# Build expert MLP ONNX, quantize W4A16/W8A16, make model libs and HTP context
# binaries (embedded weights + weight_sharing_enabled variant). Run on Fedora.
set -eu
SDK=/home/yoav/qairt-sdk/qairt/2.53.0.261127
WORK=/home/yoav/npu-work/npu-expert
cd "$WORK"
mkdir -p libs ctx logs
source /home/yoav/npu-work/env.sh

for B in 256 512; do
  python3 make_expert_onnx.py --batch "$B" --out "expert_b${B}" \
    > "logs/onnx_b${B}.log" 2>&1
  echo "onnx b${B} done"
done

for B in 256 512; do
  for BITS in 4 8; do
    NAME="expert_b${B}_w${BITS}"
    qnn-onnx-converter -i "expert_b${B}.onnx" \
      --input_list "expert_b${B}_calib.txt" \
      --weights_bitwidth "$BITS" --act_bitwidth 16 \
      --restrict_quantization_steps "-0x8000 0x7F7F" \
      --use_per_row_quantization --float_bitwidth 16 \
      -o "${NAME}.cpp" > "logs/conv_${NAME}.log" 2>&1
    echo "convert ${NAME} done"
    podman run --rm --security-opt label=disable --userns=keep-id \
      -v /home/yoav:/home/yoav -e HOME=/home/yoav -w /home/yoav/npu-work d4f828389f8a \
      sh /home/yoav/npu-work/build_modellib.sh "$SDK" "$WORK/${NAME}.cpp" "$WORK/${NAME}.bin" \
      "$NAME" "$WORK/libs" > "logs/modellib_${NAME}.log" 2>&1
    echo "modellib ${NAME} done"

    TILE=64
    if [ "$BITS" = 4 ]; then TILE=128; fi
    for VARIANT in plain ws; do
      BINNAME="${NAME}"
      CONF="htp_inner_${NAME}.conf"
      WRAP="htp_wrapper_${NAME}.json"
      if [ "$VARIANT" = ws ]; then
        BINNAME="${NAME}_ws"
        CONF="htp_inner_${NAME}_ws.conf"
        WRAP="htp_wrapper_${NAME}_ws.json"
        cat > "$CONF" <<EOF
{"graphs": [{"graph_names": ["${NAME}"], "vtcm_mb": 8, "O": 3, "finalize_config": {"weight_sharing_channel_tile_size": ${TILE}}}], "context": {"weight_sharing_enabled": true}, "devices": [{"dsp_arch": "v73", "soc_id": 43, "pd_session": "unsigned", "device_id": 0}]}
EOF
      else
        cat > "$CONF" <<EOF
{"graphs": [{"graph_names": ["${NAME}"], "vtcm_mb": 8, "O": 3}], "devices": [{"dsp_arch": "v73", "soc_id": 43, "pd_session": "unsigned", "device_id": 0}]}
EOF
      fi
      cat > "$WRAP" <<EOF
{"backend_extensions": {"shared_library_path": "${SDK}/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so", "config_file_path": "${WORK}/${CONF}"}}
EOF
      qnn-context-binary-generator \
        --model "$WORK/libs/lib${NAME}.so" \
        --backend "$SDK/lib/x86_64-linux-clang/libQnnHtp.so" \
        --binary_file "$WORK/ctx/${BINNAME}.htp" \
        --output_dir "$WORK/ctx" \
        --config_file "$WORK/${WRAP}" --log_level info \
        > "logs/ctx_${BINNAME}.log" 2>&1
      echo "ctx ${BINNAME} done: $(ls -l ctx/${BINNAME}* 2>/dev/null | awk '{print $9, $5}' | tr '\n' ' ')"
    done
  done
done
echo ALL_DONE
