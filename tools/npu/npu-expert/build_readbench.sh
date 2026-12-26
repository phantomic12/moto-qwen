#!/bin/sh
# Build readbench with the podman NDK container on Fedora.
set -eu
CC=/home/yoav/blood/ndk/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/clang
SYS=/home/yoav/blood/ndk/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/sysroot
WORK=/home/yoav/npu-work/npu-expert
podman run --rm --security-opt label=disable --userns=keep-id \
  -v /home/yoav:/home/yoav -e HOME=/home/yoav -w "$WORK" d4f828389f8a \
  $CC --target=aarch64-linux-android21 --sysroot=$SYS -O2 \
  readbench.c -o readbench
ls -la "$WORK/readbench"
