#!/bin/bash
# Build block-64 W4 contexts for one block's routed experts (no adb).
# usage: build_block_w4.sh <block> <outdir> [par]
set -u
B=${1:?block}
OUT=${2:?outdir}
PAR=${3:-8}
SDK=/home/yoav/qairt-sdk/qairt/2.53.0.261127
WORK=/home/yoav/npu-work/npu-expert
source /home/yoav/npu-work/env.sh
cd "$WORK" || exit 1
mkdir -p "$OUT/ctx" "$OUT/logs" "$OUT/libs"
python3 - "$B" "$OUT/experts.txt" <<'PYEOF'
import sys, numpy as np
b=int(sys.argv[1]); out=sys.argv[2]
x=np.fromfile(f"/home/yoav/npu-work/npu-expert/dump40/blk{b:02d}.ids",dtype="<u2")
ex=sorted(set(int(v) for v in x.ravel()))
open(out,"w").write("\n".join(map(str,ex))+"\n")
print("experts",len(ex))
PYEOF
one() {
  e="$1"; b="$2"
  exec </dev/null
  NAME="w4_blk${b}_e${e}_b64"
  WD="$OUT/work/e${e}"
  mkdir -p "$WD/logs" "$WD/libs"
  ctx="$OUT/ctx/${NAME}.htp.bin"
  if [ -s "$ctx" ]; then echo "skip $e"; return 0; fi
  cd "$WORK" || return 1
  python3 make_block_b64_w4_expert.py "$b" "$e" "$WD" "$NAME" > "$OUT/logs/e${e}.onnx.log" 2>&1 || { echo "FAIL_ONNX $e"; return 1; }
  qnn-onnx-converter -i "$WD/${NAME}.onnx" --input_list calib_x64.txt \
    --float_bitwidth 16 --weights_bitwidth 4 --act_bitwidth 16 \
    --use_per_row_quantization --restrict_quantization_steps "-0x8000 0x7F7F" \
    --quantization_overrides "$WD/${NAME}_enc.json" -o "$WD/${NAME}.cpp" \
    > "$OUT/logs/e${e}.conv.log" 2>&1 || { echo "FAIL_CONV $e"; tail -5 "$OUT/logs/e${e}.conv.log" >> "$OUT/logs/fail.log"; return 1; }
  rm -f "$WD/${NAME}.onnx" "$WD/${NAME}_enc.json"
  podman run --rm --security-opt label=disable --userns=keep-id \
    -v /home/yoav:/home/yoav -e HOME=/home/yoav -w /home/yoav/npu-work \
    d4f828389f8a sh /home/yoav/npu-work/build_modellib.sh "$SDK" "$WD/${NAME}.cpp" "$WD/${NAME}.bin" "$NAME" "$WD/libs" \
    > "$OUT/logs/e${e}.modellib.log" 2>&1 || { echo "FAIL_MODEL $e"; tail -5 "$OUT/logs/e${e}.modellib.log" >> "$OUT/logs/fail.log"; return 1; }
  rm -f "$WD/${NAME}.cpp" "$WD/${NAME}.bin"
  echo "{\"graphs\": [{\"graph_names\": [\"${NAME}\"], \"vtcm_mb\": 8, \"O\": 3}], \"devices\": [{\"dsp_arch\": \"v73\", \"soc_id\": 43, \"pd_session\": \"unsigned\", \"device_id\": 0}]}" > "$WD/inner.conf"
  echo "{\"backend_extensions\": {\"shared_library_path\": \"${SDK}/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so\", \"config_file_path\": \"${WD}/inner.conf\"}}" > "$WD/wrap.json"
  qnn-context-binary-generator --model "$WD/libs/lib${NAME}.so" \
    --backend "$SDK/lib/x86_64-linux-clang/libQnnHtp.so" \
    --binary_file "$WD/${NAME}.htp" --output_dir "$WD" \
    --config_file "$WD/wrap.json" --log_level info \
    > "$OUT/logs/e${e}.ctx.log" 2>&1 || { echo "FAIL_CTX $e"; tail -5 "$OUT/logs/e${e}.ctx.log" >> "$OUT/logs/fail.log"; return 1; }
  cp "$WD/${NAME}.htp.bin" "$ctx" || return 1
  rm -rf "$WD"
  echo "done $e"
}
PIDS=()
while read -r e; do
  [ -z "$e" ] && continue
  one "$e" "$B" >> "$OUT/logs/worker_${e}.txt" 2>&1 &
  PIDS+=($!)
  if [ "${#PIDS[@]}" -ge "$PAR" ]; then wait "${PIDS[0]}"; PIDS=("${PIDS[@]:1}"); fi
done < "$OUT/experts.txt"
wait
echo "built $(ls "$OUT"/ctx/*.htp.bin 2>/dev/null | wc -l) ctx, fails $(grep -l '^FAIL' "$OUT"/logs/worker_*.txt 2>/dev/null | wc -l)"
