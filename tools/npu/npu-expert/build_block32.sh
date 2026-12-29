#!/bin/bash
# Build block-32 W4 expert artifacts on Fedora, PC only (no phone/adb).
# Produces:
#   b32_work/payload_e<e>_b<B>.bin        1,966,080 B affine payload (stock at rest)
#   b32_work/ctx/b32_e<e>_b<B>.htp.bin    QNN v73 context (K-split symmetric fallback)
#   b32_work/wbuf_e<e>_b<B>.txt           host x86 weights buffer size query
set -eu
SDK=/home/yoav/qairt-sdk/qairt/2.53.0.261127
WORK=/home/yoav/npu-work/npu-expert
E=${1:-45}
B=${2:-64}
NAME="b32_e${E}_b${B}"
WD="$WORK/b32_work"
source /home/yoav/npu-work/env.sh
cd "$WORK"
mkdir -p "$WD/ctx" "$WD/libs" "$WD/logs"

T0=$(date +%s)
python3 block32_w4.py encode "$E" "$WD/payload_e${E}_b${B}.bin" > "$WD/logs/${E}.payload.log" 2>&1
tail -4 "$WD/logs/${E}.payload.log"

python3 make_ksplit_expert.py "$E" "$B" "$WD" > "$WD/logs/${E}.kmeta.log" 2>&1
tail -1 "$WD/logs/${E}.kmeta.log"

qnn-onnx-converter -i "$WD/ksplit_e${E}_b${B}.onnx" \
  --input_list "$WD/calib_ksplit.txt" \
  --float_bitwidth 16 --weights_bitwidth 4 --act_bitwidth 16 \
  --use_per_row_quantization \
  --restrict_quantization_steps "-0x8000 0x7F7F" \
  --quantization_overrides "$WD/enc_ksplit_e${E}_b${B}.json" \
  -o "$WD/${NAME}.cpp" > "$WD/logs/${E}.conv.log" 2>&1
echo "converter done: $(stat -c%s "$WD/${NAME}.cpp") B cpp, $(stat -c%s "$WD/${NAME}.bin") B bin"

podman run --rm --security-opt label=disable --userns=keep-id \
  -v /home/yoav:/home/yoav -e HOME=/home/yoav -w /home/yoav/npu-work \
  d4f828389f8a sh /home/yoav/npu-work/build_modellib.sh "$SDK" \
  "$WD/${NAME}.cpp" "$WD/${NAME}.bin" "$NAME" "$WD/libs" \
  > "$WD/logs/${E}.modellib.log" 2>&1
echo "modellib done: $(stat -c%s "$WD/libs/lib${NAME}.so") B so"

echo "{\"graphs\": [{\"graph_names\": [\"${NAME}\"], \"vtcm_mb\": 8, \"O\": 3}], \"devices\": [{\"dsp_arch\": \"v73\", \"soc_id\": 43, \"pd_session\": \"unsigned\", \"device_id\": 0}]}" \
  > "$WD/htp_inner_${NAME}.conf"
echo "{\"backend_extensions\": {\"shared_library_path\": \"${SDK}/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so\", \"config_file_path\": \"${WD}/htp_inner_${NAME}.conf\"}}" \
  > "$WD/htp_wrapper_${NAME}.json"
qnn-context-binary-generator --model "$WD/libs/lib${NAME}.so" \
  --backend "$SDK/lib/x86_64-linux-clang/libQnnHtp.so" \
  --binary_file "$WD/ctx/${NAME}.htp" --output_dir "$WD/ctx" \
  --config_file "$WD/htp_wrapper_${NAME}.json" \
  --log_level info > "$WD/logs/${E}.ctx.log" 2>&1
echo "context done: $(stat -c%s "$WD/ctx/${NAME}.htp.bin") B ctx"

# Compile and run the host x86 weights-buffer probe (no device needed for defer query).
if [ ! -x "$WD/qnn_wbuf_probe" ]; then
  podman run --rm --security-opt label=disable --userns=keep-id \
    -v /home/yoav:/home/yoav -e HOME=/home/yoav -w "$WD" \
    d4f828389f8a clang -O2 -I"$SDK/include/QNN" -I"$SDK/include" \
    "$WORK/qnn_wbuf_probe.c" -ldl -o "$WD/qnn_wbuf_probe" \
    > "$WD/logs/probe_build.log" 2>&1
fi
./qnn_wbuf_probe "$WD/ctx/${NAME}.htp.bin" > "$WD/wbuf_e${E}_b${B}.txt" 2>&1
grep -E "weightsBufferSize|contextCreate" "$WD/wbuf_e${E}_b${B}.txt" | tail -3

python3 - "$WD/${NAME}_net.json" > "$WD/logs/${E}.netcounts.log" 2>&1 <<'PY'
import json,sys,collections
j=json.load(open(sys.argv[1])); g=j["graph"]
print("tensors",len(g["tensors"]),"nodes",len(g["nodes"]))
print("node types",dict(collections.Counter(n["type"] for n in g["nodes"].values())))
print("conv node types",j.get("op_types"))
PY
cat "$WD/logs/${E}.netcounts.log"
T1=$(date +%s)
echo "build_seconds $((T1-T0))"
