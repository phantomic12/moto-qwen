#!/bin/bash
# Rebuild expert_b16_w4 with broader real calibration (moe_l11_x, 128 rows -> 8x16)
# and fresh test input is still moe_l11_256 (separate real 256-token run).
set -eu
SDK=/home/yoav/qairt-sdk/qairt/2.53.0.261127
WORK=/home/yoav/npu-work/npu-expert
cd "$WORK"
source /home/yoav/npu-work/env.sh
python3 - <<'EOF'
raw = open("/home/yoav/npu-work/moe_l11_x.bin", "rb").read()
row = 2048 * 4
assert len(raw) == 128 * row
lines = []
for i in range(8):
    p = f"/home/yoav/npu-work/npu-expert/calib_x16_{i}.raw"
    open(p, "wb").write(raw[i * 16 * row:(i + 1) * 16 * row])
    lines.append(p)
open("/home/yoav/npu-work/npu-expert/calib_x16.txt", "w").write("\n".join(lines) + "\n")
print("calib files", len(lines))
EOF
NAME=expert_b16_w4
qnn-onnx-converter -i expert_b16.onnx --input_list calib_x16.txt \
  --weights_bitwidth 4 --act_bitwidth 16 \
  --restrict_quantization_steps "-0x8000 0x7F7F" \
  --use_per_row_quantization --float_bitwidth 16 \
  -o "${NAME}.cpp" > logs/conv_b16_recal.log 2>&1
podman run --rm --security-opt label=disable --userns=keep-id \
  -v /home/yoav:/home/yoav -e HOME=/home/yoav -w /home/yoav/npu-work d4f828389f8a \
  sh /home/yoav/npu-work/build_modellib.sh "$SDK" "$WORK/${NAME}.cpp" "$WORK/${NAME}.bin" \
  "$NAME" "$WORK/libs" > logs/modellib_b16_recal.log 2>&1
cat > htp_inner_${NAME}.conf <<EOF
{"graphs": [{"graph_names": ["${NAME}"], "vtcm_mb": 8, "O": 3}], "devices": [{"dsp_arch": "v73", "soc_id": 43, "pd_session": "unsigned", "device_id": 0}]}
EOF
cat > htp_wrapper_${NAME}.json <<EOF
{"backend_extensions": {"shared_library_path": "${SDK}/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so", "config_file_path": "${WORK}/htp_inner_${NAME}.conf"}}
EOF
qnn-context-binary-generator --model "$WORK/libs/lib${NAME}.so" \
  --backend "$SDK/lib/x86_64-linux-clang/libQnnHtp.so" \
  --binary_file "$WORK/ctx/${NAME}.htp" --output_dir "$WORK/ctx" \
  --config_file "$WORK/htp_wrapper_${NAME}.json" --log_level info \
  > logs/ctx_b16_recal.log 2>&1
ls -l ctx/expert_b16_w4.htp.bin
echo RECAL_DONE
