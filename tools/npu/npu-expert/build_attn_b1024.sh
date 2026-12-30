#!/bin/bash
# Build the reusable B=1024 fused full-attention context on Fedora (no adb).
set -eu
SDK=/home/yoav/qairt-sdk/qairt/2.53.0.261127
WORK=/home/yoav/npu-work/npu-expert
OUT=$WORK/attn_b1024
source /home/yoav/npu-work/env.sh
mkdir -p "$OUT"
cd "$WORK"
python3 make_attn_b1024_onnx.py
qnn-onnx-converter -i "$OUT/attn_b1024.onnx" --input_list "$OUT/calib.txt" \
  --float_bitwidth 16 --weights_bitwidth 8 --act_bitwidth 16 \
  --quantization_overrides "$OUT/attn_b1024_enc.json" \
  -o "$OUT/attn_b1024.cpp" > "$OUT/conv.log" 2>&1 || { tail -40 "$OUT/conv.log"; exit 1; }
rm -f "$OUT/attn_b1024.onnx" "$OUT/attn_b1024_enc.json" "$OUT"/calib_*.raw "$OUT/calib.txt"
podman run --rm --security-opt label=disable --userns=keep-id \
  -v /home/yoav:/home/yoav -e HOME=/home/yoav -w /home/yoav/npu-work \
  d4f828389f8a sh /home/yoav/npu-work/build_modellib.sh "$SDK" \
  "$OUT/attn_b1024.cpp" "$OUT/attn_b1024.bin" "attn_b1024" "$OUT/libs" \
  > "$OUT/modellib.log" 2>&1 || { tail -40 "$OUT/modellib.log"; exit 1; }
echo '{"graphs": [{"graph_names": ["attn_b1024"], "vtcm_mb": 8, "O": 3}], "devices": [{"dsp_arch": "v73", "soc_id": 43, "pd_session": "unsigned", "device_id": 0}]}' > "$OUT/inner.conf"
echo "{\"backend_extensions\": {\"shared_library_path\": \"$SDK/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so\", \"config_file_path\": \"$OUT/inner.conf\"}}" > "$OUT/wrap.json"
qnn-context-binary-generator --model "$OUT/libs/libattn_b1024.so" \
  --backend "$SDK/lib/x86_64-linux-clang/libQnnHtp.so" \
  --binary_file "$OUT/attn_b1024.htp" --output_dir "$OUT" \
  --config_file "$OUT/wrap.json" --log_level info > "$OUT/ctx.log" 2>&1 || { tail -40 "$OUT/ctx.log"; exit 1; }
ls -la "$OUT/attn_b1024.htp.bin"
