#!/bin/sh
# bench/test/stub_llama_bench.sh - fake llama-bench for testing gate1.sh.
#
# Writes a CSV to stdout shaped like this build's llama-bench: a header carrying
# test/avg_ts, one pp<NNN> row and one tg<NNN> row per invocation, named from
# -p/-n. The numbers are invented.
#
# It tests the harness and nothing else: argv quoting, column lookup by name,
# CSV assembly, per-run sampling fields and the error paths.
#
# What it CANNOT prove about the real binary:
#   * the column set. This header is a guess from grepping the packaged
#     libllama-bench-impl.so. If the real one renames avg_ts or drops `test`,
#     gate1 exits 3 - that is the behaviour to confirm on the phone.
#   * where -o csv goes. The stub always writes to stdout. If the real build
#     writes a file, gate1 reports "no pp/tg rows" instead of silently passing.
#   * quoting. Real llama-bench quotes string fields; a model path containing a
#     comma may be escaped differently from the stub's bare fields.
#   * test naming when -r > 1, when -p/-n take lists, or when a build emits
#     extra tests (kqv, batched) that gate1's /^(pp|tg)/ filter would drop.
#   * timing: avg_ts is invented, so no sampling, thermal or io behaviour on
#     f2fs is exercised.
#   * real failure modes: OOM, a corrupt GGUF, a thermally throttled run.
#
# STUB_MODE=ok|fail|nocol|empty  (default ok)
#   fail   exit 1 with a message on stderr
#   nocol  header without avg_ts/stddev_ts
#   empty  exit 0 with no output at all

UB=128
NP=512
NG=128
MODEL=model.gguf

while [ $# -gt 0 ]; do
  case "$1" in
    -m) MODEL=$(basename "$2"); shift 2 ;;
    -ub) UB="$2"; shift 2 ;;
    -p) NP="$2"; shift 2 ;;
    -n) NG="$2"; shift 2 ;;
    *) shift ;;
  esac
done

case "${STUB_MODE:-ok}" in
  fail) echo "stub_llama_bench: simulated load failure" >&2; exit 1 ;;
  empty) exit 0 ;;
esac

case "$UB" in
  128) TG=1.50 ;;
  512) TG=1.72 ;;
  *)   TG=1.60 ;;
esac
PP=$(awk -v ub="$UB" 'BEGIN { printf "%.1f", 4200 / ub * 12 }')
TGN=$(awk -v t="$TG" 'BEGIN { printf "%.0f", 1000000000 / t }')
PPN=$(awk -v t="$PP" 'BEGIN { printf "%.0f", 1000000000 / t }')

NCOL=0
[ "${STUB_MODE:-ok}" = nocol ] && NCOL=1

mkrow() {  # test, n_prompt, n_gen, avg_ns, avg_ts
  printf 'stub,0,AArch64,,CPU,%s,35B,9.5 GiB,35B,2048,%s,6,0,0,0,0,1.20,3,3,%s,%s,%s,%s,0' \
    "$MODEL" "$UB" "$2" "$3" "$1" "$4"
  [ "$NCOL" = 0 ] && printf ',%s,0.05' "$5"
  printf '\n'
}

printf 'build_commit,build_number,cpu_info,gpu_info,backends,model_filename,model_type,model_size,model_n_params,n_batch,n_ubatch,n_threads,n_gpu_layers,main_gpu,no_kv_offload,flash_attn,test_time,samples_ts,samples_ns,n_prompt,n_gen,test,avg_ns,stddev_ns'
[ "$NCOL" = 0 ] && printf ',avg_ts,stddev_ts'
printf '\n'

mkrow "pp$NP" "$NP" 0   "$PPN" "$PP"
mkrow "tg$NG" 0   "$NG" "$TGN" "$TG"
