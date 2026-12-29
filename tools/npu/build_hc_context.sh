#!/bin/bash
# Build one HC low-rank context for B=1024 A16.
# usage: build_hc_context.sh <attn|ffn> <down|up> <layer>
set -eu
STAG=${1:?branch}
PART=${2:?part}
L=${3:?layer}
SDK=/home/yoav/qairt-sdk/qairt/2.53.0.261127
WORK=/home/yoav/npu-work/npu-dense
source /home/yoav/npu-work/env.sh
cd "$WORK"
OUT="$WORK/build/hc_ctx"
mkdir -p "$OUT" "$WORK/build/hc_logs" "$WORK/build/hc_libs" "$WORK/build/hc_tmp"
NAME="hc_${STAG}_${PART}_l${L}_b1024_a16"
if [ -s "$OUT/${NAME}.htp.bin" ]; then
  echo "skip $NAME"
  exit 0
fi
CALIB="$WORK/build/hc_calib/hc_${STAG}_${PART}_l${L}.f32"
[ -s "$CALIB" ] || { echo "missing calib $CALIB"; exit 1; }
TMP="$WORK/build/hc_tmp/${NAME}"
if [ ! -s "${TMP}.cpp" ]; then
  python3 make_real_hc_onnx.py --layer "$L" --branch "$STAG" --part "$PART" \
    --calib "$CALIB" --out "$TMP" > "$WORK/build/hc_logs/${NAME}.onnx.log" 2>&1 || { tail -20 "$WORK/build/hc_logs/${NAME}.onnx.log"; exit 1; }
  qnn-onnx-converter -i "${TMP}.onnx" --input_list "${TMP}_calib.txt" \
    --weights_bitwidth 8 --act_bitwidth 16 --use_per_row_quantization \
    --restrict_quantization_steps "-0x8000 0x7F7F" --float_bitwidth 16 \
    -o "${TMP}.cpp" > "$WORK/build/hc_logs/${NAME}.conv.log" 2>&1 || { tail -30 "$WORK/build/hc_logs/${NAME}.conv.log"; exit 1; }
  rm -f "${TMP}.onnx" "${TMP}_calib.raw"
fi
if [ ! -s "$WORK/build/hc_libs/lib${NAME}.so" ]; then
  podman run --rm --security-opt label=disable --userns=keep-id \
    -v /home/yoav:/home/yoav -e HOME=/home/yoav -w "$WORK" d4f828389f8a \
    sh /home/yoav/npu-work/build_modellib.sh "$SDK" "${TMP}.cpp" "${TMP}.bin" \
    "$NAME" "$WORK/build/hc_libs" > "$WORK/build/hc_logs/${NAME}.modellib.log" 2>&1 || { tail -30 "$WORK/build/hc_logs/${NAME}.modellib.log"; exit 1; }
fi
cat > "$WORK/build/hc_tmp/inner_${NAME}.conf" <<EOF
{"graphs": [{"graph_names": ["${NAME}"], "vtcm_mb": 8, "O": 3}], "devices": [{"dsp_arch": "v73", "soc_id": 43, "pd_session": "unsigned", "device_id": 0}]}
EOF
cat > "$WORK/build/hc_tmp/wrap_${NAME}.json" <<EOF
{"backend_extensions": {"shared_library_path": "${SDK}/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so", "config_file_path": "${WORK}/build/hc_tmp/inner_${NAME}.conf"}}
EOF
qnn-context-binary-generator --model "$WORK/build/hc_libs/lib${NAME}.so" \
  --backend "$SDK/lib/x86_64-linux-clang/libQnnHtp.so" \
  --binary_file "${NAME}.htp" --output_dir "$OUT" \
  --config_file "$WORK/build/hc_tmp/wrap_${NAME}.json" --log_level info \
  > "$WORK/build/hc_logs/${NAME}.ctx.log" 2>&1 || { tail -40 "$WORK/build/hc_logs/${NAME}.ctx.log"; exit 1; }
test -s "$OUT/${NAME}.htp.bin"
rm -f "${TMP}.cpp" "${TMP}.bin" "${TMP}_calib.txt" "${TMP}_net.json"
echo "built $NAME: $(stat -c%s "$OUT/${NAME}.htp.bin") bytes"
