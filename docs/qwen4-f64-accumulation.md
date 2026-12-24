# Qwen4 f64 accumulation check

Date: 2026-12-23.

## What changed

Added an f64-accumulation Blood variant without changing the f32 path:

- `blood/src/qwen4_stack_f64.blood` (namespace `bl.qwen4stackf64`) keeps
  activations, weights, KV/cache and recurrent state storage in f32, but uses
  f64 accumulators for dot products and state updates: Q/K norms, RMS norms,
  PLE gate and conv sums, hyper-connection mix/combine, recurrent-attention
  delta/read sums and state decay/update, full-attention QK/value sums, MoE
  expert sum, and output-head dots.
- `blood/src/qwen4_kern.blood` keeps the existing f32 kernels and adds `_f64`
  scalar matvec/dot kernels for BF16, f32, Q8_0, Q4_K, Q5_K, IQ1_S, IQ1_M,
  IQ2_XXS and IQ2_XS. Quantizers and softmax reductions are unchanged.
- Both stacks gain dump-only env hooks: `Q4_PROMPT_HIDDEN` writes the layer-39
  hidden state of the last prompt token, and `Q4_LOGITS_OUT` writes the prompt
  logits. These do not affect the forward pass.

Commands on the remote host:

```
podman run ... /home/yoav/blood/blood-stage1 build bl.qwen4stack.main --release -o bin/qwen4_stack_f32
podman run ... /home/yoav/blood/blood-stage1 build bl.qwen4stackf64.main --release -o bin/qwen4_stack_f64
Q4_PROMPT_HIDDEN=.../short_f32/prompt_l_last-39.bin Q4_LOGITS_OUT=.../short_f32/logits_prompt.bin ./bin/qwen4_stack_f32 S1 S2 SHORT ref_noflash/short /tmp/unused 7
Q4_PROMPT_HIDDEN=.../short_f64/prompt_l_last-39.bin Q4_LOGITS_OUT=.../short_f64/logits_prompt.bin ./bin/qwen4_stack_f64 S1 S2 SHORT ref_noflash/short /tmp/unused 7
Q4_STAGE_DIR=/tmp/q4stage_layers ./bin/qwen4_stack_f64 S1 S2 LAYERS layers_noflash /tmp/unused 0
```

`Q4_STAGE_DIR` is set non-empty only to bypass the block-3 stage-compare dump
inside `LAYERS` mode; it does not change the maths.

## 1. Short prompt: Blood f32 against Blood f64

Last prompt token hidden state (8192 values, after layer 39):

- max abs hidden error: `2.79580498`
- max abs prompt logit diff over 248,320 logits: `2.0089615`

Generated ids (8):

- Blood f32: `17 10 17 283 220 19 13 271`
- Blood f64: `17 10 17 283 220 19 248046 198`

## 2. Short prompt: Blood f64 against llama.cpp

llama.cpp reference is the flash-off run matching the per-layer dumps
(`noise/t1`, byte-identical to `ref_noflash`).

- final hidden max abs error: `3.35110426` (f32 vs llama.cpp: `3.10472858`)
- prompt max abs logit diff: `2.56988668` (f32 vs llama.cpp: `2.58111632`)
- against the older `ref2` reference: f64 `2.90246624`, f32 `2.70635891`
- generated ids: f64 `17 10 17 283 220 19 248046 198`
- llama.cpp ids: `17 478 220 17 283 220 19 248046` (match `1/8`; first flip
  remains generated index 1, Blood `10` vs llama.cpp `478`)

## 3. Per-layer hidden error vs llama.cpp (tokens 9419 then 11)

Max abs hidden error per layer, f32 and f64 against the flash-off
`layers_noflash` reference:

| layer | f32 token0 | f32 token1 | f64 token0 | f64 token1 |
|---:|---:|---:|---:|---:|
| 0 | 5.662441e-7 | 8.34465e-7 | 3.5762787e-7 | 2.849102e-5 |
| 1 | 5.7261437e-5 | 0.0007143356 | 5.722046e-5 | 0.0007157326 |
| 2 | 0.0033111349 | 0.0032327473 | 0.0033105388 | 0.0030923635 |
| 3 | 0.00362154 | 0.0031829625 | 0.0036272798 | 0.003179431 |
| 4 | 0.007245362 | 0.008098656 | 0.008023381 | 0.010179386 |
| 5 | 0.008651346 | 0.008033771 | 0.017298315 | 0.010337144 |
| 6 | 0.019928098 | 0.008074407 | 0.029559135 | 0.01014778 |
| 7 | 0.021541715 | 0.007925868 | 0.027791977 | 0.010206997 |
| 8 | 0.021710157 | 0.0080041215 | 0.027754784 | 0.010262925 |
| 9 | 0.020846725 | 0.007947609 | 0.033373833 | 0.010281563 |
| 10 | 0.075214386 | 0.007961519 | 0.06390381 | 0.014342462 |
| 11 | 0.061612606 | 0.010952674 | 0.08726311 | 0.13998485 |
| 12 | 0.06299591 | 0.00982558 | 0.118076324 | 0.13766289 |
| 13 | 0.059597015 | 0.029243946 | 0.11636925 | 0.06911564 |
| 14 | 0.060839653 | 0.026705742 | 0.1184845 | 0.057956696 |
| 15 | 0.06437111 | 0.023449898 | 0.11400986 | 0.057730675 |
| 16 | 0.065849304 | 0.021941662 | 0.11621475 | 0.05728134 |
| 17 | 0.071969986 | 0.02664709 | 0.12249184 | 0.059216827 |
| 18 | 0.07007408 | 0.027310073 | 0.117118835 | 0.066339195 |
| 19 | 0.069664 | 0.027311921 | 0.11698341 | 0.06633681 |
| 20 | 0.07364321 | 0.059985634 | 0.116306305 | 0.06584315 |
| 21 | 0.07760143 | 0.055775657 | 0.11815071 | 0.11924146 |
| 22 | 0.2294712 | 0.14997244 | 0.16081429 | 0.22024012 |
| 23 | 0.21107864 | 0.11333275 | 0.15678787 | 0.16564274 |
| 24 | 0.3248368 | 0.28273368 | 0.31088966 | 0.3147514 |
| 25 | 0.3535226 | 0.3074898 | 0.34226167 | 0.32920307 |
| 26 | 0.43046427 | 0.53825605 | 0.49034432 | 0.5314 |
| 27 | 0.43093157 | 0.5411068 | 0.49362263 | 0.5397548 |
| 28 | 0.4761572 | 0.552709 | 0.50011003 | 0.5407319 |
| 29 | 0.48662746 | 0.57276654 | 0.6041353 | 0.56860816 |
| 30 | 0.51898855 | 0.5756669 | 0.6082268 | 0.5729748 |
| 31 | 0.91290855 | 0.57534885 | 1.0118432 | 0.572572 |
| 32 | 0.8823763 | 0.5823463 | 0.92443466 | 0.57902515 |
| 33 | 0.8366399 | 0.78622925 | 0.93292475 | 1.0236536 |
| 34 | 0.9822117 | 0.7718735 | 0.927618 | 1.0056608 |
| 35 | 0.9463111 | 0.81599224 | 0.93391466 | 1.0630046 |
| 36 | 1.0814329 | 1.1594307 | 0.9839932 | 1.2634621 |
| 37 | 1.1503687 | 1.1792397 | 1.0429325 | 1.3536167 |
| 38 | 1.1664351 | 1.1789633 | 1.0534973 | 1.3216648 |
| 39 | 1.2487736 | 1.1917772 | 1.1875517 | 1.3848357 |

First layer past `1e-2`: f32 layer 6 (max column), f64 layer 4. Growth does
not flatten under f64; layer 39 is `1.35` (max of token0/token1) versus
`1.25` for f32.

## 4. Amplification per layer

Ratio of each layer's error to the previous layer, over 39 transitions:

| series | arithmetic mean | geometric mean | geometric mean, layers 3..39 |
|---|---:|---:|---:|
| f32 token0 | 5.2636 | 1.4543 | 1.1739 |
| f32 token1 | 23.2593 | 1.4382 | 1.1732 |
| f32 max column | 23.2597 | 1.4399 | 1.1739 |
| f64 token0 | 6.7367 | 1.4696 | 1.1723 |
| f64 token1 | 2.0883 | 1.3188 | 1.1794 |
| f64 max column | 1.9346 | 1.3188 | 1.1772 |

The arithmetic means are dominated by the layer 0 -> 1 jump (the first
quantization error appears at layer 1; f32 token1 ratio is `856`, f64 token1
ratio is `25`). The stable per-layer geometric amplification after layer 2 is
about `1.17x` for both. Combined over both tokens/39 steps the geometric mean
is `1.45x` for f32 and `1.39x` for f64.

## 5. Call

Blood's own f32 accumulation noise on the 31-token short prompt is large:
f32 vs f64 final hidden `2.80` and prompt logits `2.01`. But switching Blood to
f64 does **not** move it far closer to llama.cpp: f64 vs llama.cpp logits stay
at `2.57` (flash-off) / `2.90` (`ref2`), versus f32 `2.58` / `2.71`, and the
final hidden error is slightly larger (`3.35` vs `3.10`). The per-layer f64
growth is also not flattened (`1.35` at layer 39 vs `1.25` for f32).

So by the stated test this went the second way: the gap is not explained by
summation order alone. A real difference remains; keep hunting with f64 as the
reference.
