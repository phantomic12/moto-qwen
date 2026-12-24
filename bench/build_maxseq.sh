#!/bin/sh
# Build one android-arm64 qwen4_stack binary for a MAXSEQ value.
# Run on the build host from the blood project directory (where package.blood is).
# Blood array sizes must be literals, so this sets MAXSEQ and both `scores`
# scratch arrays together, then restores the source file.
# Usage: bench/build_maxseq.sh <seq> <name>   e.g. build_maxseq.sh 131072 128k
set -eu
seq="${1:?usage: build_maxseq.sh <seq> <name>}"
name="${2:?usage: build_maxseq.sh <seq> <name>}"
src=src/qwen4_stack.blood
cp "$src" "/tmp/qwen4_stack_${seq}.blood.bak"
trap 'cp "/tmp/qwen4_stack_${seq}.blood.bak" "$src"' EXIT
sed -i "s/^const MAXSEQ: u64 = .*/const MAXSEQ: u64 = ${seq}u64/" "$src"
sed -i "s/let scores: \[f32; 4096u64\] = \[0.0f32; 4096u64\]/let scores: [f32; ${seq}u64] = [0.0f32; ${seq}u64]/g" "$src"
grep -n '^const MAXSEQ\|scores: \[' "$src"
podman run --rm --security-opt label=disable --userns=keep-id \
  -v /home/yoav:/home/yoav -e HOME=/home/yoav \
  -e ANDROID_NDK_HOME=/home/yoav/blood/ndk/android-ndk-r27c \
  -w /home/yoav/blood/proj d4f828389f8a \
  sh -c "BLOOD_STD_STORE=/home/yoav/blood/dev-std-store /home/yoav/blood/blood-stage1 build bl.qwen4stack.main --target android-arm64 --release -o bin/qwen4_stack_${name}"
