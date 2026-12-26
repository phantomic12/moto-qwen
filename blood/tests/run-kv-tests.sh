#!/bin/sh
# Build and run the standalone q4_kv C tests on the host (x86 or ARM).
# Usage: sh blood/tests/run-kv-tests.sh [cc]
set -eu
CC="${1:-cc}"
HERE=$(cd "$(dirname "$0")" && pwd)
OUT="${TMPDIR:-/tmp}/q4_kv_tests.$$"
mkdir -p "$OUT"
trap 'rm -rf "$OUT"' EXIT
"$CC" -O3 -pthread "$HERE/q4_kv_test.c" -o "$OUT/q4_kv_test" -lm
"$OUT/q4_kv_test"
"$CC" -O3 -pthread "$HERE/q4_turbo4_block_test.c" -o "$OUT/q4_turbo4_block_test" -lm
"$OUT/q4_turbo4_block_test" | grep -E '^(BLOCK|ARM_RESULT|HOST)'
"$CC" -O3 -pthread "$HERE/q4_turbo4_attn_test.c" -o "$OUT/q4_turbo4_attn_test" -lm
"$OUT/q4_turbo4_attn_test" | grep -E '^(SCALAR|NEON|RESULT|HOST_SCALAR)'
