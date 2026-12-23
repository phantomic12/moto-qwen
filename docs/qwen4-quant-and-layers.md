# Qwen4 quantizer harness and per-layer error check

Date: 2026-12-23.

## 1. Quantizer byte comparison

Harness:
- `blood/src/qwen4_quant_check.blood` reads f32 vectors and prints packed
  llama.cpp blocks (q8_0 34 bytes/block, q8_K 292 bytes/block).
- `tools/qwen4_quant_ref.cpp` calls llama.cpp's own functions:
  `quantize_row_q8_0_ref`, `quantize_row_q8_0` (x86 inference symbol from
  `libggml-cpu.so`), `quantize_row_q8_K_ref`, `quantize_row_q8_K`.
- `tools/qwen4_quant_harness.py` generates random blocks with random scales,
  exact-half tie blocks, near-tie neighbours, zero blocks, and compares every
  byte.

Command and result on the remote host:

```
python3 qwen4_quant_harness.py bin/qwen4_quant_check bin/qwen4_quant_ref
inputs: q8_0 floats=3008 blocks=94; q8_K floats=6656 blocks=26
blood vs q80_ref: blocks=94 differing_blocks=4 differing_bytes=54
  block=80 bytes_diff=16 first_byte=4 blood=0 ref=1
  block=88 bytes_diff=15 first_byte=4 blood=0 ref=1
  block=89 bytes_diff=15 first_byte=4 blood=0 ref=1
  block=90 bytes_diff=8 first_byte=3 blood=0 ref=1
blood vs q80_x86: blocks=94 differing_blocks=0 differing_bytes=0
blood vs q8k_ref: blocks=26 differing_blocks=0 differing_bytes=0
blood vs q8k_x86: blocks=26 differing_blocks=0 differing_bytes=0
```

Findings:
- `q8_K`: Blood is bit-identical to both llama.cpp reference and inference
  functions (0 byte differences in 26 blocks with ties included).
- `q8_0`: llama.cpp has two different quantizers. The reference
  `quantize_row_q8_0_ref` uses `roundf` (half away from zero); the x86
  inference `quantize_row_q8_0` in this build uses `vroundps $0x0`
  (nearest-even) and `id = 127 / amax`. Blood was already bit-identical to the
  inference quantizer used by llama.cpp for the model forward pass
  (0 differences in all 94 blocks). It differs from `quantize_row_q8_0_ref`
  only in exact-half tie blocks: 4 of 94 blocks, 54 bytes.
- Tested the requested `roundf` change in Blood. With `roundf`, Blood matches
  `q8_0_ref` byte for byte and differs from the x86 inference quantizer in the
  same 4 tie blocks. Layer 1 vs the llama.cpp forward dumps got worse:
  - token 0 `l1_ffn_hc_gate`: `0.00033855438` -> `0.00044059753`
  - token 1 `l1_ffn_hc_gate`: `0.093375206` -> `0.17758751`
  - token 1 `l1_ffn_norm_hc_in`: `7.176399e-5` -> `0.0047357082`
  - token 1 `l1_l_last`: `0.0007143244` -> `0.0012865886`
  Blood was reverted to nearest-even to match llama.cpp's actual inference
  path. The quantizer is not the cause of the 2.7 logit difference.

## 2. Per-layer hidden error

Ran the full 40 main blocks for tokens 9419 then 11 and compared the hidden
state after each block (`l_last-N`) against llama.cpp dumps generated with F32
KV cache (`tools/qwen4_dump_layers.cpp`). Command:

```
./bin/qwen4_stack SHARD1 SHARD2 LAYERS /home/yoav/blood/qwen4-dump/layers_f32 /tmp/qwout 0
```

Max absolute hidden-state error per layer (token 0 = 9419, token 1 = 11):

| layer | token 0 | token 1 |
|---:|---:|---:|
| 0 | 5.662441e-7 | 8.34465e-7 |
| 1 | 5.7261437e-5 | 0.0007143356 |
| 2 | 0.0033111349 | 0.0032327473 |
| 3 | 0.004042499 | 0.003292933 |
| 4 | 0.014230758 | 0.008702427 |
| 5 | 0.018455029 | 0.00792253 |
| 6 | 0.020777464 | 0.007847995 |
| 7 | 0.019619942 | 0.008048713 |
| 8 | 0.020150661 | 0.008244008 |
| 9 | 0.019601345 | 0.008205354 |
| 10 | 0.05766964 | 0.0136322975 |
| 11 | 0.060112 | 0.012434468 |
| 12 | 0.059807777 | 0.013855256 |
| 13 | 0.05982113 | 0.017762482 |
| 14 | 0.059804916 | 0.019944727 |
| 15 | 0.067985535 | 0.023570552 |
| 16 | 0.06806278 | 0.024216682 |
| 17 | 0.06869602 | 0.028591745 |
| 18 | 0.068502426 | 0.028046802 |
| 19 | 0.086164474 | 0.04503703 |
| 20 | 0.08661556 | 0.06397551 |
| 21 | 0.087343216 | 0.06344223 |
| 22 | 0.20878792 | 0.07060909 |
| 23 | 0.18523598 | 0.091652006 |
| 24 | 0.3164277 | 0.26522836 |
| 25 | 0.36524057 | 0.31286395 |
| 26 | 0.5659641 | 0.49856555 |
| 27 | 0.5671209 | 0.49914166 |
| 28 | 0.5623301 | 0.5097034 |
| 29 | 0.55242074 | 0.58419615 |
| 30 | 0.54636776 | 0.5864134 |
| 31 | 0.9654484 | 0.5861649 |
| 32 | 0.92464167 | 0.59614676 |
| 33 | 0.911572 | 0.7201462 |
| 34 | 0.95989907 | 0.7088289 |
| 35 | 0.92293787 | 0.7133399 |
| 36 | 1.094426 | 1.1308231 |
| 37 | 1.1136806 | 1.1910701 |
| 38 | 1.1359304 | 1.1825166 |
| 39 | 1.3062973 | 1.2178049 |

First layer past `1e-2`: layer 4 (`0.014230758` on token 0). Token 1 crosses
`1e-2` at layer 10 (`0.0136322975`). The growth is gradual: `8e-7` at layer 0,
`7e-4` at layer 1, `3.3e-3` at layer 2, `4.0e-3` at layer 3, then `1.4e-2` at
layer 4. No single layer shows an isolated jump of order 1 at that point;
layer 24 (first IQ1_M experts) and later layers grow faster, but the error was
already 0.09-0.21 before layer 24.

Layer 1 stage error after restoring the inference-matching quantizer:
- token 0 `l1_ffn_hc_gate`: `0.00033855438`
- token 1 `l1_ffn_hc_gate`: `0.093375206`
- token 1 `l1_l_last`: `0.0007143244`

## 3. Short prompt logit and id check after revert

Full short prompt run with the restored quantizer (same binary path, `SHORT`,
7 decode steps):

- Blood prompt top-5: `17:17.954544 332:17.326206 19:17.172096 760:16.902845 2:14.045914`
- llama.cpp prompt top-5: `17:17.9724 760:17.03743 19:16.892078 332:16.316364 2:15.330969`
- argmax: both `17`; max abs logit diff `2.706359`.
- ids Blood: `17 10 17 283 220 19 13 271`
- ids llama.cpp: `17 478 220 17 283 220 19 248046`
- matched `1/8`. First flip at generated index 1: Blood `10` vs llama.cpp
  `478`; llama.cpp margin `0.60915565`, Blood margin `0.25201988`, max abs
  logit diff at that step `3.3946543`.
- Run time 3:21.71, peak RSS 4,900,744 kB.
