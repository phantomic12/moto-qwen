#!/bin/sh
# Run on Fedora: push readbench, create 256 MiB / 862 MiB / 16 GiB files under
# /data/local/tmp/qnn-expert/data, measure cold sequential reads 3 times each.
set -eu
ADB=/home/yoav/platform-tools/adb
W=/home/yoav/npu-work/npu-expert
$ADB push "$W/readbench" /data/local/tmp/qnn-expert/bin/ >/dev/null
$ADB shell 'cd /data/local/tmp/qnn-expert && export LD_LIBRARY_PATH=/data/local/tmp/qnn-poc/lib ADSP_LIBRARY_PATH=/data/local/tmp/qnn-poc/dsp
for SZ in 256 862 16384; do
  F=data/bw_${SZ}MiB.bin
  echo "=== create $F"
  dd if=/dev/zero of=$F bs=1048576 count=$SZ 2>&1 | tail -1
  sync
  ./bin/readbench $F 3 8
done
rm -f data/bw_256MiB.bin data/bw_862MiB.bin data/bw_16384MiB.bin
df -h /data | tail -1'
