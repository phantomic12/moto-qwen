#!/bin/sh
# Build qnn_dense_probe on Fedora with the podman NDK container.
# Run from tools/npu after copying the directory to /home/yoav/npu-work/npu-dense.
set -eu
SDK=/home/yoav/qairt-sdk/qairt/2.53.0.261127
WORK=/home/yoav/npu-work/npu-dense
CC=/home/yoav/blood/ndk/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/clang
SYS=/home/yoav/blood/ndk/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/sysroot
podman run --rm --security-opt label=disable --userns=keep-id \
  -v /home/yoav:/home/yoav -e HOME=/home/yoav -w "$WORK" d4f828389f8a \
  $CC --target=aarch64-linux-android21 --sysroot=$SYS -O2 \
  -I"$SDK/include/QNN" -I"$SDK/include" qnn_dense_probe.c -ldl -lm -pthread -o qnn_dense_probe
ls -la "$WORK/qnn_dense_probe"
