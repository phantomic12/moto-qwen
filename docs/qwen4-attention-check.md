# Qwen4 attention check: full-attention layers, flash attention, block 3 stages

Date: 2026-12-23.

## 1. Full-attention block list against the error jumps

The model has 40 main blocks `0..39` and `full_attention_interval = 4`.
Full attention is at blocks where `(il + 1) % 4 == 0`:

`3, 7, 11, 15, 19, 23, 27, 31, 35, 39` (10 layers, not 11).
The other 30 blocks are recurrent delta-net layers.

| block | kind | max hidden error (flash on, from previous table) | step vs block-1 |
|---:|---|---:|---:|
| 3 | full attn | 0.004042 | +0.00073 |
| 4 | recurrent | 0.014231 | +0.01019 |
| 10 | recurrent | 0.057670 | +0.03807 |
| 11 | full attn | 0.060112 | +0.00244 |
| 22 | recurrent | 0.208788 | +0.12144 |
| 23 | full attn | 0.185236 | -0.02355 |
| 24 | recurrent | 0.316428 | +0.13119 |
| 26 | recurrent | 0.565964 | +0.20072 |
| 27 | full attn | 0.567121 | +0.00116 |
| 31 | full attn | 0.965448 | +0.41908 |
| 35 | full attn | 0.922938 | -0.04230 |
| 39 | full attn | 1.306297 | +0.17037 |

Only block 31 has a large upward jump and is a full-attention block. The
jumps at 4, 10, 22, 24, 26 and 35 are on recurrent blocks (or before the next
attention block). Attention block indices do not line up with the jumps.

## 2. Flash attention off

`tools/qwen4_dump_layers.cpp` now sets
`cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED` with F32 KV cache.
Regenerated dumps: `/home/yoav/blood/qwen4-dump/layers_noflash` for tokens
9419 then 11.

Max hidden error with flash off (selected layers and all attention layers):

| layer | flash on | flash off |
|---:|---:|---:|
| 0 | 8.34e-7 | 8.34e-7 |
| 1 | 7.14e-4 | 7.14e-4 |
| 2 | 3.31e-3 | 3.31e-3 |
| 3 (attn) | 4.04e-3 | 3.62e-3 |
| 4 | 1.42e-2 | 7.25e-3 (max token 1 8.10e-3) |
| 7 (attn) | 1.96e-2 | 2.15e-2 |
| 11 (attn) | 6.01e-2 | 6.16e-2 |
| 19 (attn) | 8.62e-2 | 6.97e-2 |
| 23 (attn) | 1.85e-1 | 2.11e-1 |
| 27 (attn) | 5.67e-1 | 4.31e-1 |
| 31 (attn) | 9.65e-1 | 9.13e-1 |
| 35 (attn) | 9.23e-1 | 9.46e-1 |
| 39 (attn) | 1.306 | 1.249 |

Flash off reduces the final layer error by only 4.4% (1.306 -> 1.249), not
an order of magnitude. First layer over `1e-2` moves from 4 to 6. Flash
attention is not the main source.

Built `bin/qwen4_ref_noflash` with flash disabled as well. Short prompt
reference prompt top-5 with flash off:
`17:18.27528 19:17.2196331 760:17.2088623 332:16.4811802 2:15.0322084`
(argmax 17, ids8 remain `17 478 220 17 283 220 19 248046`).
With flash on the reference top-5 was
`17:17.9724 760:17.03743 19:16.892078 332:16.316364 2:15.330969`.
Flash changes the llama.cpp logits noticeably because the flash path casts
F32 K/V to F16 before the fused kernel; plain attention uses F32 K/V.

Short prompt Blood run against the flash-off reference: max abs logit diff
`2.5811162` (was `2.706359` with flash on), prompt argmax `17` matches,
ids8 still `17 10 17 283 220 19 13 271` vs reference
`17 478 220 17 283 220 19 248046`, matches `1/8`. First flip at generated
index 1: reference margin `0.7135887`, Blood margin `0.25201988`.

## 3. Block 3 attention stage errors

Reference tensors for block 3 were dumped with flash off and F32 KV by
`tools/qwen4_dump_attn.cpp` to `/home/yoav/blood/qwen4-dump/attn3`.
Blood mode `ATTN3` runs tokens 9419, 11 and compares every stage:

| stage | token 0 | token 1 |
|---|---:|---:|
| input `hc_mixed-3` | 3.04e-3 | 2.61e-2 |
| q_proj (`Qcur_full`) | 2.05e-3 | 4.82e-2 |
| k_proj (`Kcur` raw) | 1.69e-3 | 2.01e-2 |
| v_proj (`Vcur` raw) | 1.65e-3 | 2.47e-2 |
| q_norm (`Qcur_normed`) | 8.14e-3 | 6.95e-2 |
| k_norm (`Kcur_normed`) | 4.98e-3 | 4.91e-2 |
| q_rope (`Qcur`) | 8.14e-3 | 6.95e-2 |
| k_rope (`Kcur`) | 4.98e-3 | 4.91e-2 |
| kq raw scores | 1.15e-1 | 9.04e-1 |
| softmax probabilities | 0.0 | 3.64e-3 |
| softmax denominator | 0.0 | 6.49e-3 |
| weighted value sum (`kqv`) | 1.65e-3 | 7.75e-3 |
| gate sigmoid | 3.64e-4 | 5.71e-3 |
| gated attention | 8.08e-4 | 5.82e-3 |
| output projection | 8.02e-3 | 8.40e-3 |

The input to block 3 (`hc_mixed-3`, produced by layers 0-2) is already above
`1e-3` on token 0 (`3.04e-3`) and token 1 (`2.61e-2`). The first attention
stage above `1e-3` is `q_proj` (`2.05e-3` token 0, `4.82e-2` token 1).
`q_norm`, `k_norm`, rope, scores, softmax, weighted value sum and output
projection all stay consistent with that input error. Token 0 has one visible
token, so its softmax probability and denominator are exactly 1/1 (error 0).
No separate layout or formula error appears in block 3 attention.

## 4. Delta-net precision

Blood stores the delta-net state as F32 and does the decay, read dot, write
and outer-product add in scalar F32. llama.cpp also stores the recurrent state
as F32 and runs `ggml_compute_forward_gated_delta_net_t<float>`, but uses SIMD
F32 helpers (`ggml_vec_dot_f32`, `ggml_vec_mad_f32`) with a different
accumulation/FMA order. Both sides keep the state in F32; there is no lower
precision state on either side.
