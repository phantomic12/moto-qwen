# Qwen4 llama.cpp self-noise floor (1 thread vs 8 threads)

Date: 2026-12-23.

Tool: `tools/qwen4_noise_ref.cpp` runs the short phone prompt with the model,
flash attention off, F32 KV cache, and sets both `n_threads` and
`n_threads_batch` to the requested count. It saves prompt/gen logits, 8 greedy
ids, and per-layer `l_last` hidden tensors for the prompt batch and decode
steps. Analysis: `tools/qwen4_noise_compare.py`.

Commands on the remote host:
```
./bin/qwen4_noise_ref SHARD1 1 /home/yoav/blood/qwen4-dump/noise/t1
./bin/qwen4_noise_ref SHARD1 8 /home/yoav/blood/qwen4-dump/noise/t8
python3 qwen4_noise_compare.py .../noise/t1 .../noise/t8
diff -rq .../noise/t1 .../noise/t8
```

## 1. llama.cpp 1T vs 8T

- `diff -rq` reports only `manifest.txt` differs (it contains the output path);
  every hidden tensor and every logits file is byte-identical.
- Prompt last-token hidden error for all 40 layers: max abs diff `0`, relative
  error `0`. Layer 39 hidden max abs value `23.245`, mean hidden vector norm
  (RMS over 8192 elements) `1.69144`.
- Logits prompt and gen1..gen7: max abs diff `0`, relative error `0`. Prompt
  logits max abs value `18.2753`, mean logit norm `1.6725`.
- Generated ids match `8/8`: `17 478 220 17 283 220 19 248046`.

The same 1T vs 8T check on the 9419/11 hidden dump also gives byte-identical
files (all 40 layers for both tokens). On this CPU build, changing thread count
does not change the reduction order: each output row is still computed by one
thread in the same order. The measured llama.cpp self-noise floor is `0`.

## 2. Blood against the noise floor

Short prompt logits/ids with Blood against the flash-off reference (same
reference as 1T/8T since they are byte-identical):

- Max logit diff: `2.5811162`; relative to prompt max abs logit `18.2753`:
  `0.1412` (14.1%).
- Prompt argmax: both `17`; ids match `1/8`:
  Blood `17 10 17 283 220 19 13 271`
  llama.cpp `17 478 220 17 283 220 19 248046`.
- First flip at generated index 1: reference margin `0.7135887`, Blood margin
  `0.25201988`.

Per-layer hidden error on the 9419/11 check (flash-off reference; 1T/8T dumps
for these tokens are also byte-identical) with reference max abs and mean
hidden norm (RMS over 8192 elements):

| layer | Blood max err | ref max abs | rel err | mean hidden norm |
|---:|---:|---:|---:|---:|
| 0 | 8.34e-7 | 1.474 | 5.66e-7 | 0.0780 |
| 1 | 7.14e-4 | 1.472 | 4.85e-4 | 0.0846 |
| 2 | 3.31e-3 | 2.005 | 1.65e-3 | 0.1008 |
| 3 | 3.62e-3 | 1.596 | 2.27e-3 | 0.1053 |
| 4 | 8.10e-3 | 1.629 | 4.97e-3 | 0.1365 |
| 5 | 8.65e-3 | 5.327 | 1.62e-3 | 0.1545 |
| 6 | 1.99e-2 | 8.323 | 2.39e-3 | 0.1907 |
| 7 | 2.15e-2 | 8.271 | 2.60e-3 | 0.1948 |
| 8 | 2.17e-2 | 8.286 | 2.62e-3 | 0.1985 |
| 9 | 2.08e-2 | 9.539 | 2.19e-3 | 0.2082 |
| 10 | 7.52e-2 | 9.596 | 7.84e-3 | 0.2327 |
| 11 | 6.16e-2 | 18.61 | 3.31e-3 | 0.4795 |
| 12 | 6.30e-2 | 22.25 | 2.83e-3 | 0.5524 |
| 13 | 5.96e-2 | 22.20 | 2.69e-3 | 0.5582 |
| 14 | 6.08e-2 | 22.18 | 2.74e-3 | 0.5727 |
| 15 | 6.44e-2 | 21.34 | 3.02e-3 | 0.5823 |
| 16 | 6.58e-2 | 21.19 | 3.11e-3 | 0.5818 |
| 17 | 7.20e-2 | 20.68 | 3.48e-3 | 0.5873 |
| 18 | 7.01e-2 | 19.88 | 3.52e-3 | 0.5942 |
| 19 | 6.97e-2 | 19.89 | 3.50e-3 | 0.6046 |
| 20 | 7.36e-2 | 19.89 | 3.70e-3 | 0.6064 |
| 21 | 7.76e-2 | 19.92 | 3.90e-3 | 0.6073 |
| 22 | 2.29e-1 | 20.71 | 1.11e-2 | 0.8314 |
| 23 | 2.11e-1 | 20.94 | 1.01e-2 | 0.8726 |
| 24 | 3.25e-1 | 20.99 | 1.55e-2 | 0.9008 |
| 25 | 3.54e-1 | 28.13 | 1.26e-2 | 1.053 |
| 26 | 5.38e-1 | 28.73 | 1.87e-2 | 1.109 |
| 27 | 5.41e-1 | 28.72 | 1.88e-2 | 1.123 |
| 28 | 5.53e-1 | 28.72 | 1.92e-2 | 1.141 |
| 29 | 5.73e-1 | 31.65 | 1.81e-2 | 1.303 |
| 30 | 5.76e-1 | 31.68 | 1.82e-2 | 1.311 |
| 31 | 9.13e-1 | 31.68 | 2.88e-2 | 1.337 |
| 32 | 8.82e-1 | 31.62 | 2.79e-2 | 1.352 |
| 33 | 8.37e-1 | 45.40 | 1.84e-2 | 1.699 |
| 34 | 9.82e-1 | 45.12 | 2.18e-2 | 1.704 |
| 35 | 9.46e-1 | 45.06 | 2.10e-2 | 1.710 |
| 36 | 1.16e+0 | 45.90 | 2.53e-2 | 1.888 |
| 37 | 1.18e+0 | 44.85 | 2.63e-2 | 1.942 |
| 38 | 1.18e+0 | 45.51 | 2.59e-2 | 1.977 |
| 39 | 1.25e+0 | 43.64 | 2.86e-2 | 2.167 |

Layer 39 final hidden error `1.25` is `2.86%` of the max hidden value and
`57.6%` of the mean hidden vector norm (`2.167`). It is far above the `0`
thread-change noise floor.

## 3. Call

The measured llama.cpp self-noise floor is exactly zero for 1T vs 8T on this
build. Blood's `2.58` logit difference (14.1% of max logit, `1/8` ids) and
`1.25` final hidden error (2.86% of max hidden, 58% of mean hidden norm) are
far outside thread-order noise, so this cannot be dismissed as thread
accumulation noise. Exact bit identity between two independent
implementations is still a high bar, but the bar is not "2.7 logits"; keep
hunting for a real numerical difference before accepting a near-tie-only
target.
