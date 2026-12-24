#!/bin/sh
set -e
CC="${CC:-/opt/android-ndk-r29/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang}"
"$CC" -O2 -Wall -fPIE -pie -I. -o probe probe.c -ldl
