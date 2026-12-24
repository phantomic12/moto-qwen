#!/bin/sh
# Build the Adreno GPU dense-matvec benchmark for Android arm64.
# Run inside a container (or host) that has the Android NDK clang and the
# Blood CPU kernel source next to this folder.
set -e
CC="${CC:-/opt/android-ndk-r29/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang}"
python3 embed.py kernels.cl kernels_cl.h
"$CC" -O3 -Wall -fPIE -pie -I. -o gpu_gemv gpu_gemv.c qwen4_simd.c -ldl -lm -pthread
echo "built gpu_gemv"
