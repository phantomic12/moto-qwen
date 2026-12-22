#!/bin/sh
# bench/test/gate1_test.sh - exercise gate1.sh against the stub.
#
# Four cases: a normal sweep, a CSV with no avg_ts column (exit 3), a failing run
# (exit 2), and a dry run (exit 0, no file written). The model path deliberately
# contains a space, which is the quoting bug the old string-command version had.
#
# This proves the harness, not llama-bench: see the stub's header for what it
# cannot say about the real binary.

set -u

HERE=$(cd "$(dirname "$0")" && pwd)
GATE="$HERE/../gate1.sh"
STUB="$HERE/stub_llama_bench.sh"

W=$(mktemp -d 2>/dev/null) || { echo "gate1_test: mktemp failed" >&2; exit 1; }
trap 'rm -rf "$W"' EXIT INT TERM

cp "$STUB" "$W/llama-bench" || exit 1
chmod 755 "$W/llama-bench"
: > "$W/model with space.gguf"

PASS=0
FAIL=0
ck() {
  if [ "$2" = "$3" ]; then
    PASS=$(( PASS + 1 )); printf 'PASS %s\n' "$1"
  else
    FAIL=$(( FAIL + 1 )); printf 'FAIL %s (want %s, got %s)\n' "$1" "$3" "$2"
  fi
}

# 1. normal sweep
LLAMA_BENCH="$W/llama-bench" STUB_MODE=ok sh "$GATE" -m "$W/model with space.gguf" \
  -ub "128 512" -o "$W/ok.csv" > "$W/ok.log" 2>&1
ck "sweep exit" "$?" 0
ck "csv header" "$(head -1 "$W/ok.csv")" \
  "model,ubatch,threads,test,avg_ts,mem_min_kb,temp_max_c,read_mb,write_kb"
ck "csv rows" "$(awk 'NR > 1' "$W/ok.csv" | grep -c .)" 4
ck "path with space kept whole" "$(awk -F',' 'NR == 2 {print $1}' "$W/ok.csv")" \
  "model with space.gguf"
ck "test names come from -p/-n" "$(awk -F',' 'NR > 1 {print $4}' "$W/ok.csv" | sort -u | tr '\n' ' ')" \
  "pp512 tg128 "
grep -q 'best 1.72' "$W/ok.log"; ck "summary picks best tg" "$?" 0

# 2. header without avg_ts
LLAMA_BENCH="$W/llama-bench" STUB_MODE=nocol sh "$GATE" -m "$W/model with space.gguf" \
  -o "$W/nocol.csv" > "$W/nocol.log" 2>&1
ck "nocol exit" "$?" 3
grep -q 'no test/avg_ts column' "$W/nocol.log"; ck "nocol message" "$?" 0

# 3. failing run
LLAMA_BENCH="$W/llama-bench" STUB_MODE=fail sh "$GATE" -m "$W/model with space.gguf" \
  -o "$W/fail.csv" > "$W/fail.log" 2>&1
ck "fail exit" "$?" 2
grep -q 'run failed' "$W/fail.log"; ck "fail message" "$?" 0

# 4. dry run writes nothing
rm -f "$W/dry.csv"
LLAMA_BENCH="$W/llama-bench" sh "$GATE" -m "$W/model with space.gguf" \
  -o "$W/dry.csv" --dry-run > "$W/dry.log" 2>&1
ck "dry exit" "$?" 0
ck "dry wrote no csv" "$([ -e "$W/dry.csv" ] && echo yes || echo no)" "no"

echo
echo "$PASS passed, $FAIL failed"
[ "$FAIL" = 0 ]
