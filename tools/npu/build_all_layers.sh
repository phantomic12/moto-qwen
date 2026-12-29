#!/bin/bash
# Build one dense real-weight context per applicable layer for B=1024 A16.
# Runs on the Fedora build host under /home/yoav/npu-work/npu-dense.
# usage: build_all_layers.sh <qkv|attn|ffn> <layer>
set -eu
SHAPE=${1:?shape}
L=${2:?layer}
SDK=/home/yoav/qairt-sdk/qairt/2.53.0.261127
WORK=/home/yoav/npu-work/npu-dense
source /home/yoav/npu-work/env.sh
cd "$WORK"
mkdir -p build/ctx build/libs build/logs
case "$SHAPE" in
  qkv)
    NAME="qkv_l${L}_b1024_a16"
    if [ -f "build/calib_qkv_l${L}.raw" ]; then CALIB="build/calib_qkv_l${L}.raw"; else CALIB="build/qkv_l0_b1024_a16_calib.raw"; fi
    ;;
  attn)
    NAME="attn_out_tree_l${L}_b1024_a16"
    if [ -f "build/calib_attn_l${L}.raw" ]; then CALIB="build/calib_attn_l${L}.raw"; else CALIB="build/attn_out_tree_l0_b1024_a16_calib.raw"; fi
    ;;
  ffn)
    NAME="ffn_shx_tree_l${L}_b1024_a16"
    if [ -f "build/calib_ffn_l${L}.raw" ]; then CALIB="build/calib_ffn_l${L}.raw"; else CALIB="build/ffn_shx_tree_l0_b1024_a16_calib.raw"; fi
    ;;
  *) echo "bad shape $SHAPE"; exit 2;;
esac
if [ -s "build/ctx/${NAME}.htp.bin" ]; then
  echo "skip $NAME"
  exit 0
fi
PREFIX="$WORK/build/${NAME}"
if [ ! -f "${PREFIX}.onnx" ]; then
  if [ "$SHAPE" = qkv ]; then
    python3 make_real_qkv_onnx.py --layer "$L" --batch 1024 --calib "$CALIB" --out "$PREFIX" > "build/logs/${NAME}.onnx.log" 2>&1 || { tail -20 "build/logs/${NAME}.onnx.log"; exit 1; }
  else
    python3 make_real_out_ffn_onnx.py --shape "$SHAPE" --layer "$L" --batch 1024 --calib "$CALIB" --out "$PREFIX" > "build/logs/${NAME}.onnx.log" 2>&1 || { tail -20 "build/logs/${NAME}.onnx.log"; exit 1; }
  fi
fi
if [ ! -f "build/${NAME}.cpp" ]; then
  qnn-onnx-converter -i "${PREFIX}.onnx" --input_list "${PREFIX}_calib.txt" \
    --weights_bitwidth 8 --act_bitwidth 16 --use_per_row_quantization \
    --restrict_quantization_steps "-0x8000 0x7F7F" --float_bitwidth 16 \
    -o "build/${NAME}.cpp" > "build/logs/${NAME}.conv.log" 2>&1 || { tail -30 "build/logs/${NAME}.conv.log"; exit 1; }
  rm -f "${PREFIX}.onnx"
fi
if [ ! -f "build/libs/lib${NAME}.so" ]; then
  podman run --rm --security-opt label=disable --userns=keep-id \
    -v /home/yoav:/home/yoav -e HOME=/home/yoav -w "$WORK" d4f828389f8a \
    sh /home/yoav/npu-work/build_modellib.sh "$SDK" "$WORK/build/${NAME}.cpp" "$WORK/build/${NAME}.bin" \
    "$NAME" "$WORK/build/libs" > "build/logs/${NAME}.modellib.log" 2>&1 || { tail -30 "build/logs/${NAME}.modellib.log"; exit 1; }
  rm -f "build/${NAME}.cpp" "build/${NAME}.bin"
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
    --config_file "$WORK/build/htp_wrapper_${NAME}.json" --log_level info \
    > "build/logs/${NAME}.ctx.log" 2>&1 || { tail -40 "build/logs/${NAME}.ctx.log"; exit 1; }
  rm -f "build/libs/lib${NAME}.so" "build/${NAME}.bin"
fi
test -s "build/ctx/${NAME}.htp.bin"
echo "built $NAME: ctx=$(stat -c%s build/ctx/${NAME}.htp.bin) bytes"
