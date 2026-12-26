#!/bin/bash
# Resumable 40-block fixed-weight B64 build, one block at a time.
set -u
SDK=/home/yoav/qairt-sdk/qairt/2.53.0.261127
WORK=/home/yoav/npu-work/npu-expert
cd "$WORK" || exit 1
source /home/yoav/npu-work/env.sh
export PATH=/home/yoav/platform-tools:$PATH
D=/data/local/tmp/qnn-expert
PAR=${PAR:-6}
LOG="$WORK/build40_progress.log"
echo "build40 start $(date -u +%FT%TZ)" >> "$LOG"
for b in $(seq 0 39); do
  t0=$(date +%s)
  done_marker="$D/data/l11_blk${b}_dense.bin"
  if adb shell "[ -s $done_marker ]" </dev/null >/dev/null 2>&1; then
    echo "block $b skip already-done elapsed=0 bytes=0 $(date -u +%FT%TZ)" >> "$LOG"
    continue
  fi
  BB=$(printf "%02d" "$b")
  WD="$WORK/blk_build_work/blk${b}"
  mkdir -p "$WD/ctx" "$WD/logs" "$WD/libs"
  adb shell "mkdir -p $D/data/l11_blk${b}_b64_fix $D/ctx/l11_blk${b}_b64_fix $D/results/l11_blk${b}_b64_fix" </dev/null >/dev/null
  python3 block_ranges.py "$b" > "$WD/logs/ranges.log" 2>&1 || { echo "block $b FAIL ranges elapsed=$(($(date +%s)-t0))" >> "$LOG"; continue; }
  python3 - "$b" <<'PYEOF'
import sys, numpy as np
b=int(sys.argv[1]); W="/home/yoav/npu-work/npu-expert"
ids=np.fromfile(f"{W}/dump40/blk{b:02d}.ids",dtype="<u2")
ex=sorted(set(int(v) for v in ids.ravel()))
open(f"{W}/blk_build_work/blk{b}/experts.txt","w").write("\n".join(map(str,ex))+"\n")
print(len(ex))
PYEOF
  build_one() {
    e="$1"; b="$2"; BB="$3"
    exec </dev/null
    blob="$D/data/l11_blk${b}_b64_fix/e${e}.bin"
    if adb shell "[ -s $blob ]" </dev/null >/dev/null 2>&1; then echo "skip $e"; return 0; fi
    cd "$WORK" || return 1
    NAME="real_blk${b}_e${e}_b64"; WD="$WORK/blk_build_work/blk${b}"
    rm -f "$WD/${NAME}.cpp" "$WD/${NAME}.bin" "$WD/ctx/${NAME}.htp.bin" "$WD/libs/lib${NAME}.so"
    python3 make_block_b64_expert.py "$b" "$e" > "$WD/logs/e${e}.onnx.log" 2>&1 || { echo "FAIL_ONNX $e"; return 1; }
    qnn-onnx-converter -i "$WD/real_blk${e}_b64.onnx" --input_list calib_x64.txt --float_bitwidth 16 --weights_bitwidth 8 --act_bitwidth 16 --use_per_row_quantization --restrict_quantization_steps "-0x8000 0x7F7F" --quantization_overrides "$WORK/enc_blk${b}.json" -o "$WD/${NAME}.cpp" > "$WD/logs/e${e}.conv.log" 2>&1 || { echo "FAIL_CONV $e"; return 1; }
    rm -f "$WD/real_blk${e}_b64.onnx"
    podman run --rm --security-opt label=disable --userns=keep-id -v /home/yoav:/home/yoav -e HOME=/home/yoav -w /home/yoav/npu-work d4f828389f8a sh /home/yoav/npu-work/build_modellib.sh "$SDK" "$WD/${NAME}.cpp" "$WD/${NAME}.bin" "$NAME" "$WD/libs" > "$WD/logs/e${e}.modellib.log" 2>&1 || { echo "FAIL_MODEL $e"; return 1; }
    echo "{\"graphs\": [{\"graph_names\": [\"${NAME}\"], \"vtcm_mb\": 8, \"O\": 3}], \"devices\": [{\"dsp_arch\": \"v73\", \"soc_id\": 43, \"pd_session\": \"unsigned\", \"device_id\": 0}]}" > "$WD/htp_inner_${NAME}.conf"
    echo "{\"backend_extensions\": {\"shared_library_path\": \"${SDK}/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so\", \"config_file_path\": \"${WD}/htp_inner_${NAME}.conf\"}}" > "$WD/htp_wrapper_${NAME}.json"
    qnn-context-binary-generator --model "$WD/libs/lib${NAME}.so" --backend "$SDK/lib/x86_64-linux-clang/libQnnHtp.so" --binary_file "$WD/ctx/${NAME}.htp" --output_dir "$WD/ctx" --config_file "$WD/htp_wrapper_${NAME}.json" --log_level info > "$WD/logs/e${e}.ctx.log" 2>&1 || { echo "FAIL_CTX $e"; return 1; }
    adb push "$WD/ctx/${NAME}.htp.bin" "$D/ctx/l11_blk${b}_b64_fix/" >/dev/null 2>&1 || { echo "FAIL_PUSH $e"; return 1; }
    adb shell "cd $D && export LD_LIBRARY_PATH=/data/local/tmp/qnn-poc/lib ADSP_LIBRARY_PATH=/data/local/tmp/qnn-poc/dsp && ./bin/qnn_layer genblob ctx/l11_blk${b}_b64_fix/${NAME}.htp.bin data/l11_blk${b}_b64_fix/e${e}.bin > results/l11_blk${b}_b64_fix/gen_${e}.txt 2>&1 && test -s data/l11_blk${b}_b64_fix/e${e}.bin" || { echo "FAIL_GEN $e"; return 1; }
    rm -f "$WD/${NAME}.cpp" "$WD/${NAME}.bin" "$WD/libs/lib${NAME}.so" "$WD/ctx/${NAME}.htp.bin"
    echo "done $e"
  }
  PIDS=(); N=0; FAILED=0
  while read -r e; do
    [ -z "$e" ] && continue
    N=$((N+1))
    build_one "$e" "$b" "$BB" > "$WD/logs/worker_${e}.txt" 2>&1 &
    PIDS+=($!)
    if [ "${#PIDS[@]}" -ge "$PAR" ]; then wait "${PIDS[0]}" || FAILED=1; PIDS=("${PIDS[@]:1}"); fi
  done < "$WD/experts.txt"
  wait || FAILED=1
  fails=$(grep -l "^FAIL" "$WD/logs"/worker_*.txt 2>/dev/null | wc -l)
  if [ "$fails" -ne 0 ]; then echo "block $b FAIL workers=$fails elapsed=$(($(date +%s)-t0))" >> "$LOG"; continue; fi
  nbuilt=$(adb shell "ls $D/data/l11_blk${b}_b64_fix/e*.bin 2>/dev/null | wc -l" </dev/null | tr -d '\r')
  rm -rf "$WD/blobs"; mkdir -p "$WD/blobs"
  adb pull "$D/data/l11_blk${b}_b64_fix/." "$WD/blobs/" > /dev/null 2>&1
  if ! python3 build_dense_block.py "$b" "$WD/blobs" "$WD/l11_blk${b}_dense.bin" > "$WD/logs/dense.log" 2>&1; then echo "block $b FAIL dense elapsed=$(($(date +%s)-t0))" >> "$LOG"; continue; fi
  bytes=$(stat -c%s "$WD/l11_blk${b}_dense.bin")
  if ! adb push "$WD/l11_blk${b}_dense.bin" "$done_marker" > /dev/null 2>&1; then echo "block $b FAIL push elapsed=$(($(date +%s)-t0))" >> "$LOG"; continue; fi
  rm -rf "$WD/blobs" "$WD/l11_blk${b}_dense.bin"
  echo "block $b done experts=$nbuilt built=$nbuilt/$N elapsed=$(($(date +%s)-t0)) bytes=$bytes $(date -u +%FT%TZ)" >> "$LOG"
done
echo "build40 end $(date -u +%FT%TZ)" >> "$LOG"
