#!/bin/sh
# bench/build_ufs_rand.sh - build the random-read benchmark.
#
#   bench/build_ufs_rand.sh              aarch64 static (phone) + host binary
#   bench/build_ufs_rand.sh --host-only  host binary only, no NDK needed
#   ANDROID_NDK_ROOT=/path bench/build_ufs_rand.sh
#
# Produces bench/bin/ufs_rand-aarch64 (static, push it and go: no NDK or shared
# libraries needed on the phone) and bench/bin/ufs_rand-host for smoke tests.

set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
OUT="$HERE/bin"
SRC="$HERE/ufs_rand.c"
HOST_ONLY=0
[ "${1:-}" = "--host-only" ] && HOST_ONLY=1
mkdir -p "$OUT"

echo "== host build"
cc -O2 -Wall -Wextra -pthread -o "$OUT/ufs_rand-host" "$SRC"
echo "   $OUT/ufs_rand-host"

[ "$HOST_ONLY" = 1 ] && exit 0

NDK="${ANDROID_NDK_ROOT:-/opt/android-sdk/ndk/30.0.16248370}"
CC_AARCH64="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android34-clang"
if [ ! -x "$CC_AARCH64" ]; then
  echo "!! no NDK clang at $CC_AARCH64" >&2
  echo "!! set ANDROID_NDK_ROOT, or use --host-only for just the host binary" >&2
  exit 1
fi

echo "== aarch64 build (static)"
"$CC_AARCH64" -O2 -Wall -Wextra -static -s -pthread -o "$OUT/ufs_rand-aarch64" "$SRC"
echo "   $OUT/ufs_rand-aarch64 ($(wc -c < "$OUT/ufs_rand-aarch64") bytes)"
