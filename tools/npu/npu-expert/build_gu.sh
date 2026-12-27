#!/bin/bash
set -eu
SDK=/home/yoav/qairt-sdk/qairt/2.53.0.261127
WORK=/home/yoav/npu-work/npu-expert
CC=/home/yoav/blood/ndk/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/clang
SYS=/home/yoav/blood/ndk/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/sysroot
source /home/yoav/npu-work/env.sh
cd "$WORK"
podman run --rm --security-opt label=disable --userns=keep-id \
  -v /home/yoav:/home/yoav -e HOME=/home/yoav -w "$WORK" d4f828389f8a \
  $CC --target=aarch64-linux-android21 --sysroot=$SYS -O2 \
  -I"$SDK/include/QNN" -I"$SDK/include" qnn_gu.c -ldl -lm -o qnn_gu
mkdir -p gu_work/ctx
for B in 16 64 256; do
  python3 make_real_gu_b.py "$B" "$WORK/gu_work"
  for W in 4 8; do
    NAME="gu_b${B}_w${W}"
    qnn-onnx-converter -i "$WORK/gu_work/gu_b${B}.onnx" --input_list "$WORK/gu_work/calib_gu.txt" \
      --float_bitwidth 16 --weights_bitwidth "$W" --act_bitwidth 16 --use_per_row_quantization \
      --restrict_quantization_steps "-0x8000 0x7F7F" \
      --quantization_overrides "$WORK/gu_work/enc_gu.json" \
      -o "$WORK/gu_work/${NAME}.cpp" > "$WORK/gu_work/conv_${NAME}.log" 2>&1
    podman run --rm --security-opt label=disable --userns=keep-id \
      -v /home/yoav:/home/yoav -e HOME=/home/yoav -w /home/yoav/npu-work d4f828389f8a \
      sh /home/yoav/npu-work/build_modellib.sh "$SDK" "$WORK/gu_work/${NAME}.cpp" \
      "$WORK/gu_work/${NAME}.bin" "$NAME" "$WORK/gu_work/libs" > "$WORK/gu_work/modellib_${NAME}.log" 2>&1
    echo "{\"graphs\": [{\"graph_names\": [\"${NAME}\"], \"vtcm_mb\": 8, \"O\": 3}], \"devices\": [{\"dsp_arch\": \"v73\", \"soc_id\": 43, \"pd_session\": \"unsigned\", \"device_id\": 0}]}" > "$WORK/gu_work/htp_inner_${NAME}.conf"
    echo "{\"backend_extensions\": {\"shared_library_path\": \"${SDK}/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so\", \"config_file_path\": \"$WORK/gu_work/htp_inner_${NAME}.conf\"}}" > "$WORK/gu_work/htp_wrapper_${NAME}.json"
    qnn-context-binary-generator --model "$WORK/gu_work/libs/lib${NAME}.so" \
      --backend "$SDK/lib/x86_64-linux-clang/libQnnHtp.so" \
      --binary_file "$WORK/gu_work/${NAME}.htp" --output_dir "$WORK/gu_work/ctx" \
      --config_file "$WORK/gu_work/htp_wrapper_${NAME}.json" --log_level info > "$WORK/gu_work/ctx_${NAME}.log" 2>&1
    cp "$WORK/gu_work/libs/lib${NAME}.so" "$WORK/gu_work/ctx/" 2>/dev/null || true
    echo "done $NAME $(stat -c%s $WORK/gu_work/ctx/${NAME}.htp.bin) bytes"
  done
done
