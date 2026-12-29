#!/bin/bash
# Build QKV contexts for the given layers with a chosen K-split block size,
# writing them under build/variants/b<block>/ctx without touching the main set.
# usage: build_qkv_variant.sh <block> <layer> [<layer> ...]
set -eu
BLOCK=${1:?block}
shift
[ "$#" -ge 1 ] || { echo "usage: build_qkv_variant.sh <block> <layer> [...]"; exit 2; }
SDK=/home/yoav/qairt-sdk/qairt/2.53.0.261127
WORK=/home/yoav/npu-work/npu-dense
source /home/yoav/npu-work/env.sh
cd "$WORK"
TAG="b${BLOCK}"
OUT="build/variants/$TAG"
OUT_ABS="$WORK/$OUT"
mkdir -p "$OUT/ctx" "$OUT/libs" "$OUT/logs"
for L in "$@"; do
  NAME="qkv_l${L}_b1024_a16"
  CALIB="build/calib_qkv_l${L}.raw"
  [ -f "$CALIB" ] || CALIB="build/qkv_l0_b1024_a16_calib.raw"
  PREFIX="$OUT/${NAME}"
  if [ ! -s "$OUT/ctx/${NAME}.htp.bin" ]; then
    python3 make_real_qkv_onnx.py --layer "$L" --batch 1024 --block "$BLOCK" \
      --calib "$CALIB" --out "$PREFIX" > "$OUT/logs/${NAME}.onnx.log" 2>&1 || { tail -30 "$OUT/logs/${NAME}.onnx.log"; exit 1; }
    qnn-onnx-converter -i "${PREFIX}.onnx" --input_list "${PREFIX}_calib.txt" \
      --weights_bitwidth 8 --act_bitwidth 16 --use_per_row_quantization \
      --restrict_quantization_steps "-0x8000 0x7F7F" --float_bitwidth 16 \
      -o "${PREFIX}.cpp" > "$OUT/logs/${NAME}.conv.log" 2>&1 || { tail -30 "$OUT/logs/${NAME}.conv.log"; exit 1; }
    rm -f "${PREFIX}.onnx"
    if [ ! -s "$OUT/libs/lib${NAME}.so" ]; then
      podman run --rm --security-opt label=disable --userns=keep-id \
        -v /home/yoav:/home/yoav -e HOME=/home/yoav -w "$WORK" d4f828389f8a \
        sh /home/yoav/npu-work/build_modellib.sh "$SDK" "${PREFIX}.cpp" "${PREFIX}.bin" \
        "$NAME" "$OUT/libs" > "$OUT/logs/${NAME}.modellib.log" 2>&1 || { tail -30 "$OUT/logs/${NAME}.modellib.log"; exit 1; }
      rm -f "${PREFIX}.cpp" "${PREFIX}.bin"
    fi
    cat > "$OUT/htp_inner_${NAME}.conf" <<EOF
{"graphs": [{"graph_names": ["${NAME}"], "vtcm_mb": 8, "O": 3}], "devices": [{"dsp_arch": "v73", "soc_id": 43, "pd_session": "unsigned", "device_id": 0}]}
EOF
    cat > "$OUT/htp_wrapper_${NAME}.json" <<EOF
{"backend_extensions": {"shared_library_path": "${SDK}/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so", "config_file_path": "${OUT_ABS}/htp_inner_${NAME}.conf"}}
EOF
    qnn-context-binary-generator --model "$OUT_ABS/libs/lib${NAME}.so" \
      --backend "$SDK/lib/x86_64-linux-clang/libQnnHtp.so" \
      --binary_file "$OUT_ABS/ctx/${NAME}.htp" --output_dir "$OUT_ABS/ctx" \
      --config_file "$OUT/htp_wrapper_${NAME}.json" --log_level info \
      > "$OUT/logs/${NAME}.ctx.log" 2>&1 || { tail -40 "$OUT/logs/${NAME}.ctx.log"; exit 1; }
    rm -f "$OUT/libs/lib${NAME}.so"
  fi
  test -s "$OUT/ctx/${NAME}.htp.bin"
  echo "built $TAG $NAME: ctx=$(stat -c%s "$OUT/ctx/${NAME}.htp.bin") bytes"
done
