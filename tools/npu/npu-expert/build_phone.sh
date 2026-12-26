#!/bin/sh
# Build the phone evaluator and NEON CPU reference on the Fedora host with the
# existing podman NDK container. usage: sh build_phone.sh
set -eu
SDK=/home/yoav/qairt-sdk/qairt/2.53.0.261127
WORK=/home/yoav/npu-work/npu-expert
CC=/home/yoav/blood/ndk/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/clang
SYS=/home/yoav/blood/ndk/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/sysroot
podman run --rm --security-opt label=disable --userns=keep-id \
  -v /home/yoav:/home/yoav -e HOME=/home/yoav -w "$WORK" d4f828389f8a \
  $CC --target=aarch64-linux-android21 --sysroot=$SYS -O2 \
  -I"$SDK/include/QNN" -I"$SDK/include" \
  qnn_expert_main.c -ldl -lm -o qnn_expert
podman run --rm --security-opt label=disable --userns=keep-id \
  -v /home/yoav:/home/yoav -e HOME=/home/yoav -w "$WORK" d4f828389f8a \
  $CC --target=aarch64-linux-android21 --sysroot=$SYS -O3 \
  expert_ref_neon.c -lm -o expert_ref_neon
ls -la "$WORK/qnn_expert" "$WORK/expert_ref_neon"
