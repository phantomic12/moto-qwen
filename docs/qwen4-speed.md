# Qwen4 speed work (2026-12-24)

Goal: make one Qwen4 token faster. Quality bar is unchanged; no quality or
token-id hunt here.

## Harness and baseline (step 0)

`qwen4_stack` has a `BENCH` mode. It reads a token file, runs the first
`N` tokens through the full 40-block Qwen4 stack with fresh state, and prints
`total_ms` and `ms_per_token` (model load and mmap are outside the timer).

Fixed token file: `tools/qwen4_bench_tokens.bin` (8 tokens, first 8 ids of the
phone short prompt: `248045 8678 198 24342 286 4879 369 716`).

Exact command on the remote host (`192.168.1.144`), run from
`/home/yoav/blood/proj`:

```
S1=/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
S2=/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf
B=/home/yoav/blood/qwen4-dump/quality/qwen4_bench_tokens.bin
Q4_THREADS=1 ./bin/qwen4_stack_base $S1 $S2 BENCH $B /tmp/unused 8
```

Baseline build: `bl.qwen4stack.main --release`, pure Blood scalar, no FFI,
no worker threads. `Q4_THREADS` is read and printed but has no effect in this
scalar baseline. Four runs were made side by side on the 8-thread host.

| Threads setting | total_ms (8 tokens) | ms/token | s/token |
|---:|---:|---:|---:|
| 1 | 48283.5 | 6035.4 | 6.035 |
| 2 | 48289.0 | 6036.1 | 6.036 |
| 4 | 48294.0 | 6036.7 | 6.037 |
| 8 | 48283.0 | 6035.4 | 6.035 |

Baseline: **6.035 s/token** (all thread settings use the same scalar path).
