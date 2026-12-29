#!/bin/bash
# Build a single-custom-op QKV context (B=1024, act 8 or 16).
# usage: build_custom_qkv.sh <act 8|16> [name]
set -eu
ACT=${1:?act}
NAME=${2:-qkv_native_b1024_a${ACT}}
SDK=/home/yoav/qairt-sdk/qairt/2.53.0.261127
WORK=/home/yoav/npu-work/npu-dense
NATIVE=/home/yoav/npu-work/native-test
OPPKG=/home/yoav/npu-work/op-pkg
source /home/yoav/npu-work/env.sh
cd "$WORK"
mkdir -p build/ctx build/libs build/logs
PREFIX="$NATIVE/${NAME}"
if [ ! -f "${PREFIX}.onnx" ]; then
  python3 /home/yoav/npu-work/npu-dense/make_native_onnx.py --shape qkv --batch 1024 --out "$PREFIX" > "build/logs/${NAME}.onnx.log" 2>&1
fi
if [ ! -f "${PREFIX}.cpp" ]; then
  EXTRA=()
  if [ "$ACT" = 16 ]; then EXTRA=(--restrict_quantization_steps "-0x8000 0x7F7F" --float_bitwidth 16); fi
  qnn-onnx-converter -i "${PREFIX}.onnx" --input_list "${PREFIX}_calib.txt" \
    --weights_bitwidth 8 --act_bitwidth "$ACT" --use_per_row_quantization "${EXTRA[@]}" \
    -o "${PREFIX}.cpp" > "build/logs/${NAME}.conv.log" 2>&1 || { tail -20 "build/logs/${NAME}.conv.log"; exit 1; }
fi
python3 "$OPPKG/patch_blockop_cpp.py" "${PREFIX}.cpp" "build/${NAME}_op.cpp" --n 12288 --k 2048 > "build/logs/${NAME}.patch.log" 2>&1
# Build model binary tar: W.raw from converter tar + S.raw from generator.
rm -rf "build/${NAME}_tar" && mkdir -p "build/${NAME}_tar"
tar xf "${PREFIX}.bin" -C "build/${NAME}_tar"
cp "${PREFIX}_S.raw" "build/${NAME}_tar/S.raw"
(cd "build/${NAME}_tar" && tar cf "../${NAME}_op.bin" W.raw S.raw)
podman run --rm --security-opt label=disable --userns=keep-id \
  -v /home/yoav:/home/yoav -e HOME=/home/yoav -w "$WORK" d4f828389f8a \
  sh /home/yoav/npu-work/build_modellib.sh "$SDK" "$WORK/build/${NAME}_op.cpp" "$WORK/build/${NAME}_op.bin" \
  "${NAME}_op" "$WORK/build/libs" > "build/logs/${NAME}.modellib.log" 2>&1 || { tail -25 "build/logs/${NAME}.modellib.log"; exit 1; }
cat > "build/htp_inner_${NAME}_op.conf" <<EOF
{"graphs": [{"graph_names": ["${NAME}"], "vtcm_mb": 8, "O": 3}], "devices": [{"dsp_arch": "v73", "soc_id": 43, "pd_session": "unsigned", "device_id": 0}]}
EOF
cat > "build/htp_wrapper_${NAME}_op.json" <<EOF
{"backend_extensions": {"shared_library_path": "${SDK}/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so", "config_file_path": "${WORK}/build/htp_inner_${NAME}_op.conf"}}
EOF
qnn-context-binary-generator --model "$WORK/build/libs/lib${NAME}_op.so" \
  --backend "$SDK/lib/x86_64-linux-clang/libQnnHtp.so" \
  --op_packages "$OPPKG/build/x86_64/libbloodOpPackage.so:bloodInterfaceProvider" \
  --binary_file "$WORK/build/ctx/${NAME}.htp" --output_dir "$WORK/build/ctx" \
  --config_file "$WORK/build/htp_wrapper_${NAME}_op.json" --log_level info > "build/logs/${NAME}.ctx.log" 2>&1 || { tail -35 "build/logs/${NAME}.ctx.log"; exit 1; }
test -s "build/ctx/${NAME}.htp.bin"
echo "built $NAME: ctx=$(stat -c%s build/ctx/${NAME}.htp.bin) bytes"
