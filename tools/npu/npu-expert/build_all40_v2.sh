#!/bin/bash
# Resumable fixed-weight 40-block B64 build. One block at a time, 12 workers.
set -u
LOCK=/tmp/build_all40_v2.lock
exec 9>"$LOCK" || exit 1
if ! flock -n 9; then echo "build_all40_v2 already running (lock $LOCK); exit"; exit 1; fi
for p in $(ps -eo pid,args | awk '$2=="bash" && $3=="build_all40_v2.sh"{print $1}'); do
  [ "$p" != "$$" ] && kill -9 "$p" 2>/dev/null || true
done
pkill -9 -f "[m]ake_block_b64_expert.py" 2>/dev/null || true
pkill -9 -f "[q]nn-onnx-converter" 2>/dev/null || true
SDK=/home/yoav/qairt-sdk/qairt/2.53.0.261127
WORK=/home/yoav/npu-work/npu-expert
cd "$WORK" || exit 1
source /home/yoav/npu-work/env.sh
export PATH=/home/yoav/platform-tools:$PATH
D=/data/local/tmp/qnn-expert
PAR=${PAR:-12}
LOG="$WORK/build40_v2_progress.log"
echo "build40_v2 start $(date -u +%FT%TZ) par=$PAR" >> "$LOG"
for b in $(seq 0 39); do
  t0=$(date +%s)
  BB=$(printf "%02d" "$b")
  marker="$D/data/l11_blk${b}_dense.bin"
  if adb shell "[ -s $marker ]" </dev/null >/dev/null 2>&1; then
    echo "block $b skip done elapsed=0 bytes=0 $(date -u +%FT%TZ)" >> "$LOG"; continue
  fi
  WD="$WORK/blk_build_work/blk${b}"
  mkdir -p "$WD/ctx" "$WD/logs" "$WD/libs" "$WD/ctx_stage"
  rm -rf "$WD/ctx_stage"; mkdir -p "$WD/ctx_stage"
  adb shell "mkdir -p $D/data/l11_blk${b}_b64_fix $D/ctx/l11_blk${b}_b64_fix $D/results/l11_blk${b}_b64_fix" </dev/null >/dev/null
  python3 block_ranges.py "$b" > "$WD/logs/ranges.log" 2>&1 || { echo "block $b FAIL ranges elapsed=$(($(date +%s)-t0))" >> "$LOG"; continue; }
  python3 - "$b" <<'PYEOF'
import sys, numpy as np
b=int(sys.argv[1]); W="/home/yoav/npu-work/npu-expert"
ids=np.fromfile(f"{W}/dump40/blk{b:02d}.ids",dtype="<u2")
ex=sorted(set(int(v) for v in ids.ravel()))
open(f"{W}/blk_build_work/blk{b}/experts.txt","w").write("\n".join(map(str,ex))+"\n")
PYEOF
  build_one() {
    e="$1"; b="$2"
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
    cp "$WD/ctx/${NAME}.htp.bin" "$WD/ctx_stage/${NAME}.htp.bin" || { echo "FAIL_STAGE $e"; return 1; }
    rm -f "$WD/${NAME}.cpp" "$WD/${NAME}.bin" "$WD/libs/lib${NAME}.so" "$WD/ctx/${NAME}.htp.bin"
    echo "done $e"
  }
  PIDS=(); N=0
  while read -r e; do
    [ -z "$e" ] && continue
    N=$((N+1))
    build_one "$e" "$b" > "$WD/logs/worker_${e}.txt" 2>&1 &
    PIDS+=($!)
    if [ "${#PIDS[@]}" -ge "$PAR" ]; then wait "${PIDS[0]}"; PIDS=("${PIDS[@]:1}"); fi
  done < "$WD/experts.txt"
  wait
  fails=$(grep -l "^FAIL" "$WD/logs"/worker_*.txt 2>/dev/null | wc -l)
  if [ "$fails" -ne 0 ]; then
    echo "block $b FAIL workers=$fails elapsed=$(($(date +%s)-t0))" >> "$LOG"; continue
  fi
  if [ "$(ls -A "$WD/ctx_stage")" ]; then
    tar -C "$WD/ctx_stage" -cf "$WD/ctx_stage.tar" . || { echo "block $b FAIL tarctx elapsed=$(($(date +%s)-t0))" >> "$LOG"; continue; }
    adb push "$WD/ctx_stage.tar" "$D/ctx/l11_blk${b}_b64_fix/ctx_stage.tar" >/dev/null 2>&1 || { echo "block $b FAIL pushctx elapsed=$(($(date +%s)-t0))" >> "$LOG"; continue; }
    adb shell "cd $D/ctx/l11_blk${b}_b64_fix && tar -xf ctx_stage.tar && rm -f ctx_stage.tar; cd $D; export LD_LIBRARY_PATH=/data/local/tmp/qnn-poc/lib ADSP_LIBRARY_PATH=/data/local/tmp/qnn-poc/dsp; for f in ctx/l11_blk${b}_b64_fix/real_blk${b}_e*_b64.htp.bin; do e=\${f##*_e}; e=\${e%_b64.htp.bin}; if [ ! -s data/l11_blk${b}_b64_fix/e\${e}.bin ]; then ./bin/qnn_layer genblob \"\$f\" data/l11_blk${b}_b64_fix/e\${e}.bin > results/l11_blk${b}_b64_fix/gen_\${e}.txt 2>&1 || exit 1; fi; done" </dev/null || { echo "block $b FAIL genblob elapsed=$(($(date +%s)-t0))" >> "$LOG"; continue; }
  fi
  rm -rf "$WD/ctx_stage" "$WD/ctx_stage.tar"
  nbuilt=$(adb shell "ls $D/data/l11_blk${b}_b64_fix/e*.bin 2>/dev/null | wc -l" </dev/null | tr -d '\r')
  if [ "$nbuilt" -ne "$N" ]; then echo "block $b FAIL built=$nbuilt/$N elapsed=$(($(date +%s)-t0))" >> "$LOG"; continue; fi
  rm -rf "$WD/blobs"; mkdir -p "$WD/blobs"
  adb pull "$D/data/l11_blk${b}_b64_fix/." "$WD/blobs/" >/dev/null 2>&1
  if ! python3 build_dense_block.py "$b" "$WD/blobs" "$WD/l11_blk${b}_dense.bin" > "$WD/logs/dense.log" 2>&1; then echo "block $b FAIL dense elapsed=$(($(date +%s)-t0))" >> "$LOG"; continue; fi
  bytes=$(stat -c%s "$WD/l11_blk${b}_dense.bin")
  if ! adb push "$WD/l11_blk${b}_dense.bin" "$marker" >/dev/null 2>&1; then echo "block $b FAIL push elapsed=$(($(date +%s)-t0))" >> "$LOG"; continue; fi
  rm -rf "$WD/blobs" "$WD/l11_blk${b}_dense.bin"
  echo "block $b done experts=$N elapsed=$(($(date +%s)-t0)) bytes=$bytes $(date -u +%FT%TZ)" >> "$LOG"
done
echo "build40_v2 end $(date -u +%FT%TZ)" >> "$LOG"
