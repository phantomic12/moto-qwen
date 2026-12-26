#!/bin/sh
# Build qnn_layer and layer_ref on Fedora with the podman NDK container.
set -eu
SDK=/home/yoav/qairt-sdk/qairt/2.53.0.261127
WORK=/home/yoav/npu-work/npu-expert
CC=/home/yoav/blood/ndk/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/clang
SYS=/home/yoav/blood/ndk/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/sysroot
podman run --rm --security-opt label=disable --userns=keep-id \
  -v /home/yoav:/home/yoav -e HOME=/home/yoav -w "$WORK" d4f828389f8a \
  $CC --target=aarch64-linux-android21 --sysroot=$SYS -O2 \
  -I"$SDK/include/QNN" -I"$SDK/include" \
  qnn_layer.c -ldl -lm -o qnn_layer
podman run --rm --security-opt label=disable --userns=keep-id \
  -v /home/yoav:/home/yoav -e HOME=/home/yoav -w "$WORK" d4f828389f8a \
  $CC --target=aarch64-linux-android21 --sysroot=$SYS -O3 \
  layer_ref.c -lm -o layer_ref
ls -la "$WORK/qnn_layer" "$WORK/layer_ref"
