#!/bin/sh
set -eu
cd /home/yoav/blood/proj
name="${1:?name}"
cp src/qwen4_stack.blood /tmp/qwen4_stack_step32.bak
trap 'cp /tmp/qwen4_stack_step32.bak src/qwen4_stack.blood' EXIT
sed -i 's/^const MAXSEQ: u64 = .*/const MAXSEQ: u64 = 16384u64/' src/qwen4_stack.blood
sed -i 's/let scores: \[f32; 4096u64\] = \[0.0f32; 4096u64\]/let scores: [f32; 16384u64] = [0.0f32; 16384u64]/g' src/qwen4_stack.blood
grep -n '^const MAXSEQ\|scores: \[' src/qwen4_stack.blood | head -4
podman run --rm --security-opt label=disable --userns=keep-id \
  -v /home/yoav:/home/yoav -e HOME=/home/yoav \
  -e BLOOD_STD_STORE=/home/yoav/blood/dev-std-store \
  -w /home/yoav/blood/proj d4f828389f8a \
  /home/yoav/blood/blood-stage1 build bl.qwen4stack.main --release --symbols -o "bin/$name"
ls -la "bin/$name"
sha256sum "bin/$name"
