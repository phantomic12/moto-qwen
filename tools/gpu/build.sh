#!/bin/sh
# Build the standalone Adreno Vulkan GEMM probe (run on Fedora inside the
# existing NDK container, or any host with NDK r29 and glslc).
set -eu
CC="${CC:-/opt/android-ndk-r29/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang}"
GLSLC="${GLSLC:-/opt/android-ndk-r29/shader-tools/linux-x86_64/glslc}"
"$GLSLC" gemm_i8.comp -o gemm_i8.spv
"$GLSLC" gemm_f16.comp -o gemm_f16.spv
python3 embed_spv.py spv_probe.h gemm_i8.spv gemm_f16.spv
"$CC" -O2 -Wall -fPIE -pie -I. -o vk_gemm vk_gemm.c -lvulkan
echo "built vk_gemm"
