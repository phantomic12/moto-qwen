#!/bin/bash
# Build one dense block-32 W8 QNN context on the Fedora host.
# usage: build_dense.sh <shape qkv|ffn> <batch> <act_bw 8|16> [name]
# Run on Fedora: bash tools/npu/build_dense.sh ... (copied under npu-work/npu-dense)
set -eu
SHAPE=${1:?shape}
B=${2:?batch}
ACT=${3:?act_bw}
NAME=${4:-${SHAPE}_b${B}_a${ACT}}
SDK=/home/yoav/qairt-sdk/qairt/2.53.0.261127
WORK=/home/yoav/npu-work/npu-dense
source /home/yoav/npu-work/env.sh
cd "$WORK"
mkdir -p build/ctx build/libs build/logs
PREFIX="$WORK/build/${NAME}"
if [ ! -f "${PREFIX}.onnx" ]; then
  python3 make_dense_onnx.py --shape "$SHAPE" --batch "$B" --out "$PREFIX" > "build/logs/${NAME}.onnx.log" 2>&1
fi
if [ ! -f "build/${NAME}.cpp" ]; then
  EXTRA=()
  if [ "$ACT" = 16 ]; then EXTRA=(--restrict_quantization_steps "-0x8000 0x7F7F" --float_bitwidth 16); fi
  qnn-onnx-converter -i "${PREFIX}.onnx" --input_list "${PREFIX}_calib.txt" \
    --weights_bitwidth 8 --act_bitwidth "$ACT" --use_per_row_quantization "${EXTRA[@]}" \
    -o "build/${NAME}.cpp" > "build/logs/${NAME}.conv.log" 2>&1 || { tail -20 "build/logs/${NAME}.conv.log"; exit 1; }
fi
if [ ! -f "build/libs/lib${NAME}.so" ]; then
  podman run --rm --security-opt label=disable --userns=keep-id \
    -v /home/yoav:/home/yoav -e HOME=/home/yoav -w "$WORK" d4f828389f8a \
    sh /home/yoav/npu-work/build_modellib.sh "$SDK" "$WORK/build/${NAME}.cpp" "$WORK/build/${NAME}.bin" \
    "$NAME" "$WORK/build/libs" > "build/logs/${NAME}.modellib.log" 2>&1 || { tail -20 "build/logs/${NAME}.modellib.log"; exit 1; }
fi
if [ ! -f "build/ctx/${NAME}.htp.bin" ]; then
  cat > "build/htp_inner_${NAME}.conf" <<EOF
{"graphs": [{"graph_names": ["${NAME}"], "vtcm_mb": 8, "O": 3}], "devices": [{"dsp_arch": "v73", "soc_id": 43, "pd_session": "unsigned", "device_id": 0}]}
EOF
  cat > "build/htp_wrapper_${NAME}.json" <<EOF
{"backend_extensions": {"shared_library_path": "${SDK}/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so", "config_file_path": "${WORK}/build/htp_inner_${NAME}.conf"}}
EOF
  qnn-context-binary-generator --model "$WORK/build/libs/lib${NAME}.so" \
    --backend "$SDK/lib/x86_64-linux-clang/libQnnHtp.so" \
    --binary_file "$WORK/build/ctx/${NAME}.htp" --output_dir "$WORK/build/ctx" \
    --config_file "$WORK/build/htp_wrapper_${NAME}.json" --log_level info > "build/logs/${NAME}.ctx.log" 2>&1 || { tail -30 "build/logs/${NAME}.ctx.log"; exit 1; }
fi
test -s "build/ctx/${NAME}.htp.bin"
echo "built $NAME: ctx=$(stat -c%s build/ctx/${NAME}.htp.bin) bytes"
