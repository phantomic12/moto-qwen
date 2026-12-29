#!/system/bin/sh
D=/data/local/tmp/qnn-expert
export LD_LIBRARY_PATH=/data/local/tmp/qnn-poc/lib
export ADSP_LIBRARY_PATH=/data/local/tmp/qnn-poc/dsp
mkdir -p "$D/data/w4_blk24" "$D/results/w4_blk24"
cd "$D" || exit 1
for f in ctx/w4_blk24/w4_blk24_e*_b64.htp.bin; do
  [ -f "$f" ] || continue
  n=$(basename "$f")
  e=${n#w4_blk24_e}
  e=${e%_b64.htp.bin}
  if [ -s "data/w4_blk24/e${e}.bin" ]; then continue; fi
  ./bin/qnn_layer genblob "$f" "data/w4_blk24/e${e}.bin" > "results/w4_blk24/gen_${e}.txt" 2>&1 || exit 1
done
echo done
