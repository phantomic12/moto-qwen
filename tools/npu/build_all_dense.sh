#!/bin/bash
# Build every dense probe context: qkv and shared ffn, B=8/32/256/1024,
# activation A8 (int8) and A16 (int16). Run on Fedora.
set -u
cd /home/yoav/npu-work/npu-dense
for SHAPE in qkv ffn; do
  for B in 8 32 256 1024; do
    for ACT in 8 16; do
      NAME="${SHAPE}_b${B}_a${ACT}"
      if [ -s "build/ctx/${NAME}.htp.bin" ]; then echo "skip $NAME"; continue; fi
      echo "=== build $NAME $(date +%T)"
      bash build_dense.sh "$SHAPE" "$B" "$ACT" "$NAME" || echo "FAIL $NAME"
    done
  done
done
echo ALL_DENSE_DONE
