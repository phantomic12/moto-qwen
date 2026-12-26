# KV cache quantization research for Blood (design note)

Date: 2026-12-25. Scope: research and design only. This note does not change engine
code. It reads `blood/src/q4_kv.c`, `blood/tests/q4_kv_test.c`, and the existing
repo measurements, then picks a near-lossless KV representation for the Blood
engine on Qwen4-35B-A3B.

## 0. Short answer

Use **existing `q8_0` for K** and add **one new type, TurboQuant `turbo4`
(WHT + 16-level Lloyd-Max codebook, 128-value blocks), for V**.

- K vector (256 values): existing `q8_0`, 8 blocks of 34 B = **272 B**.
- V vector (256 values): `turbo4`, 2 blocks of 128 values, **66 B/block = 132 B**.
- Qwen4 per token (10 full-attention blocks, 2 KV heads, K+V):
  `10 x 2 x 272` K + `10 x 2 x 132` V = **8,080 B = 7.89 KiB/token**.
- At 128k tokens: `8,080 x 131,072 = 1,059,061,760 B = 0.986 GiB`, under 1 GiB.
- Why this split: K is more sensitive to quantization than V, and the fork
  auto-rewrites K to `q8_0` on models with GQA ratio 6 or more (Qwen4 is 8:1)
  ([TheTom fork KV doc](https://github.com/TheTom/llama-cpp-turboquant/blob/feature/turboquant-kv-cache/docs/KV-cache-quantization.md),
  [vLLM TurboQuant study](https://vllm.ai/blog/2026-05-11-turboquant)).
- `turbo4` is one new format to implement in `q4_kv.c`. `q8_0` already exists.
  The fallback, if phone tests show K is not the weak side, is `turbo4` on both
  K and V with `q8_0` on the first and last full-attention blocks (block 3 and
  block 39): **6,400 B = 6.25 KiB/token = 0.78 GiB at 128k**.

## 1. Engine facts read from the code

From `blood/src/q4_kv.c` and `blood/src/qwen4_stack.blood`:

| Item | Value in Blood | Source |
|---|---:|---|
| Query heads | 16 (8 Q heads per KV head) | `q4_kv.c` scores loop `16` heads, `base_head = kvh*8`, `qn` stride `4096 = 16*256` |
| KV heads | 2 | `q4_kv.c`: `for kvh = 0..2`, `stride = 2 * 8 * bpb` |
| Head dim | 256 | `q4_kv.c`: `qp0..qp7` offsets of `256`, `row_blocks = 8` blocks of 32 |
| Full-attention blocks | 10: 3,7,...,39 | [qwen4-attention-check.md](qwen4-attention-check.md) |
| Values per token | `10 x 2 x (256 K + 256 V) = 10,240` | arithmetic |
| Existing `q4_0` block | 32 values in **18 B**: fp16 scale + 16 nibbles; dequant `d*(q-8)` | `q4_kv_pack_q4_0` / `q4_kv_unpack_q4_0` |
| Existing `q8_0` block | 32 values in **34 B**: fp16 scale + 32 int8; dequant `d*q` | `q4_kv_pack_q8_0` / `q4_kv_unpack_q8_0` |
| Existing cache stride | `2 kvh * 8 blocks/head * bpb` bytes per token per layer | `q4_kv_cache_init` / `kv_ptr` |
| Existing modes | `Q4_KV=q4_0` (default), `q8_0`, `mix_ends` (q8_0 on first/last slot), `mix_even` | `q4kv_fmt_for_slot` |

Bytes per token for the 10 attention blocks, computed from those block sizes:

| Format | K bytes/token | V bytes/token | Total | 128k KV | Note |
|---|---:|---:|---:|---:|---|
| f32 | 20,480 | 20,480 | 40,960 B = 40 KiB | 5.00 GiB | matches prompt |
| `q8_0` | 5,440 | 5,440 | 10,880 B = 10.625 KiB | 1.33 GiB | code math |
| `q4_0` | 2,880 | 2,880 | 5,760 B = 5.625 KiB | 0.70 GiB | matches prompt |
| `q8_0` K + `turbo4` V | 5,440 | 2,640 | **8,080 B = 7.89 KiB** | **0.986 GiB** | proposed |
| `turbo4` K+V, q8_0 edge layers | 3,424 | 2,976 | 6,400 B = 6.25 KiB | 0.78 GiB | fallback |

> Note on the prompt's "q8_0 ~20 KiB/token": the block math in `q4_kv.c`
> (34 B per 32 values) gives 10,625 B/token for 10 blocks, and 20 KiB/token is
> f16 (2 B/value). The repo doc [qwen4-in-blood.md](qwen4-in-blood.md) also
> computes q8_0 for 11 layers (including MTP) as 12,672 B/token with an f32 scale
> per 32 values. I could not find a measured 20 KiB q8_0 figure in the repo.
> The 128k KV totals below use the code layout (34 B/32, fp16 scale).

Existing measurements on Qwen4 (256-token prompt, greedy, 220 generated tokens):

- f32 KV: **18** matching tokens vs llama.cpp; first difference at index 18.
- `q4_0` KV: **11** matching tokens; first difference at index 11. This isolates
  `q4_0` KV as the early quality leak.
- PPL gate: llama.cpp same-window reference **15.9122**; ceiling **16.2304**
  (+2.0%). Current `q4_0` default **16.1508** (PASS); f32-KV diagnostic 16.1966.
- `q8_0` short and 4k-context measurement is in progress and is not in this
  note. Sources: [blood-agent.md](blood-agent.md), [qwen4-speed.md](qwen4-speed.md).

## 2. TurboQuant (arXiv 2504.19874, ICLR 2026)

Sources: [paper HTML](https://arxiv.org/html/2504.19874v1),
[ICLR 2026 OpenReview](https://openreview.net/forum?id=tO3ASKZlok).

### 2.1 Exact math

Input `x` is a unit vector in `R^d` (`||x||_2 = 1`).

1. **Rotate:** `y = Pi * x`, where `Pi` is a random orthogonal matrix (the paper
   builds it by QR on an i.i.d. Gaussian matrix). The paper's analysis uses `y`.
2. **Post-rotation coordinate distribution:** every coordinate of `y` follows
   `f_X(x) = Gamma(d/2) / (sqrt(pi) * Gamma((d-1)/2)) * (1 - x^2)^((d-3)/2)`
   for `x in [-1,1]` (a Beta distribution), and converges to `N(0, 1/d)` in
   high `d`. Coordinates are nearly independent, so each coordinate gets its own
   optimal scalar quantizer.
3. **Codebook:** for bit width `b`, solve the 1-D continuous k-means (Lloyd-Max)
   problem for `f_X` and store `2^b` centroids `c_1..c_{2^b}`. Paper centroids:
   - `b=1`: `{ ±sqrt(2/pi) / sqrt(d) }`
   - `b=2`: `{ ±0.453/sqrt(d), ±1.51/sqrt(d) }`
4. **MSE encode (`Q_mse`):** `idx_i = argmin_k |y_i - c_k|` for each coordinate;
   output `b` bits per value (plus one norm scalar per vector).
5. **MSE decode (`Q_mse^-1`):** `y_hat_i = c_{idx_i}`, then `x_hat = Pi^T * y_hat`.
6. **Inner-product encode (`Q_prod`):** use `Q_mse` at `b-1` bits. Residual
   `r = x - x_hat_mse`. QJL map: `qjl = sign(S * r)` with `S` a `d x d` matrix of
   i.i.d. `N(0,1)` entries (a random rotation/RHT can be used in practice).
   Store `gamma = ||r||_2` as a second scalar.
7. **Inner-product decode:** `x_hat = x_hat_mse + (sqrt(pi/2) / d) * gamma * S^T * qjl`.
   This is unbiased: `E[<y, Q_qjl^-1(Q_qjl(r))>] = <y, r>`; variance bound
   `<= (pi / (2d)) * ||y||^2`. The decode needs no further rotation for a query
   if the query is rotated into the same basis.

Bit accounting:

- `Q_mse` at `b` bits: `b` bits/value + one norm scalar per vector.
- `Q_prod` at `b` bits: `(b-1)` index bits + `1` QJL sign bit = `b` bits/value,
  plus **two** scalars per vector (residual norm `gamma`; the MSE norm is also
  needed). The paper counts `B = b*d` bits and treats the scalars separately.
- With f16 scalars, two scalars per 128-value block add `32/128 = 0.25` bits/value;
  per 256-value head vector they add `32/256 = 0.125` bits/value. The fork stores
  one f16 corrected norm per 128-value block (0.125 bits/value, see 2.3).

Theoretical distortion bounds from the paper (`x` unit norm):

| b | `D_mse` (b=1..4) | `D_prod` (b=1..4) |
|---:|---|---|
| 1 | 0.36 | 1.57 / d |
| 2 | 0.117 | 0.56 / d |
| 3 | 0.03 | 0.18 / d |
| 4 | 0.009 | 0.047 / d |

`D_mse <= sqrt(3)*pi/2 * 4^-b`; at `b=1` the paper says the gap to the lower
bound is about 1.45x, and about 2.7x asymptotically.

Published codebook values for the fork's `N(0, 1/128)` (unit vector in `d=128`)
that match the paper's scaling: 2-bit `{-0.133462, -0.039994, +0.039994,
+0.133462}`; 3-bit `{-0.190207, -0.118786, -0.066822, -0.021663, ...}`; 4-bit
`±{0.011349, 0.034299, 0.058050, 0.083292, 0.111036, 0.143016, 0.182877,
0.241529}` ([RustingStrata port](https://github.com/RustingStudio/RustingStrata/blob/main/src/kv_turbo.rs),
[TheTom CUDA constants](https://github.com/mjwsolo/localcode/blob/main/llama-cpp-turboquant/ggml/src/ggml-cuda/turbo-quant.cuh)).
For `N(0,1)` (Qdrant's table, divide by `sqrt(d)` for `N(0,1/d)`): 2-bit
`±0.4528, ±1.510`; 4-bit `±0.1284, ±0.3881, ±0.6568, ±0.9424, ±1.256, ±1.618,
±2.069, ±2.733` ([qdrant lloyd_max.rs](https://github.com/qdrant/qdrant/blob/master/lib/quantization/src/turboquant/lloyd_max.rs)).
The exact fork constants are in `ggml/src/ggml-turbo-quant.c`; copy those, do not
re-derive by hand.

### 2.2 Accuracy results in the paper

- Paper claim: for KV cache quantization, **absolute quality neutrality at
  3.5 bits/channel** and **marginal degradation at 2.5 bits/channel**
  ([abstract / OpenReview](https://openreview.net/forum?id=tO3ASKZlok)).
- LongBench average on Llama-3.1-8B-Instruct: full cache 50.06; TurboQuant
  3.5-bit **50.06**; TurboQuant 2.5-bit **49.44** (-1.2% relative); KIVI 3-bit
  48.50; KIVI 5-bit 50.16; PolarQuant 3.9-bit 49.78
  ([paper Table 1](https://arxiv.org/html/2504.19874v1)).
- The 2.5-bit setting in the paper is a mixed allocation: 32 outlier channels at
  3 bits and 96 channels at 2 bits (`(32*3+96*2)/128 = 2.5`); 3.5 bits uses a
  different ratio.
- Independent/community results are less rosy, so treat "near-lossless" as
  model- and length-dependent:
  - vLLM study on Qwen3-30B-A3B up to 256k: `FP8` 43.1, TurboQuant `k8v4` 43.0
    (near BF16 45.8), `4bit-nc` 42.3, but `3bit-nc` 31.2 and `k3v4-nc` 33.5
    ([vLLM blog](https://vllm.ai/blog/2026-05-11-turboquant)).
  - llama.cpp PR #21307 community test on Qwen2.5-3B: `turbo4_0` PPL +7.9% vs
    f16; `turbo3_0` +42.5%; `turbo2_0` +349%; QJL hurt Top-1 (80.4% -> 69.6%);
    per-block norm correction and block 32 helped
    ([PR #21307](https://github.com/ggml-org/llama.cpp/pull/21307)).
  - Independent scratch test reports 3-bit keys/values at +10% PPL on Qwen3-8B
    and +34% on Llama-3.2-1B with one norm per head vector; giving each
    32-value block its own norm cuts the 3-bit penalty from +10.3% to +6.3%
    ([SOTAAZ](https://sotaaz.com/post/turboquant-scratch-en)).
- There is **no published Qwen4-35B-A3B TurboQuant result** I could find. The
  closest published evidence is Qwen3-30B-A3B (vLLM) and Qwen3-4B/2.5-3B forks.

### 2.3 llama.cpp fork: `turbo2`..`turbo6` KV-only types

Source: [TheTom/llama-cpp-turboquant KV doc](https://github.com/TheTom/llama-cpp-turboquant/blob/feature/turboquant-kv-cache/docs/KV-cache-quantization.md)
and [repo README](https://github.com/TheTom/llama-cpp-turboquant).

All five types hold **128 values per block** (head dims not a multiple of 128
are zero-padded; MLA skips V rotation because V is a view of K). They are
runtime-only KV cache types, never stored in model files. Mainline llama.cpp
does not have them (the upstream PRs were closed;
[SOTAAZ status](https://sotaaz.com/post/turboquant-practical-en)).

| Type | Enum | Block bytes | bits/value | Layout (128 values) | Compression vs f16 |
|---|---|---:|---:|---|---:|
| `turbo2` | 43 | 34 | 2.125 | `f16 norm[2]` + 2-bit indices `qs[32]` (4/byte) | 7.5x |
| `turbo3` | 44 | 50 | 3.125 | `f16 norm[2]` + low2 `qs[32]` + high bits `signs[16]` | 5.1x |
| `turbo4` | 47 | 66 | 4.125 | `f16 norm[2]` + 4-bit indices `qs[64]` (2/byte) | 3.9x |
| `turbo5` | 51 | 82 | 5.125 | `f16 norm[2]` + 4-bit magnitudes `mag[64]` + signs `sign[16]` | 3.1x |
| `turbo6` | 52 | 98 | 6.125 | `f16 norm[2]` + 4-bit low plane `low[64]` + 2-bit high plane `high[32]` | 2.6x |

- `turbo5` has 32 antisymmetric centroids (sign-magnitude layout); `turbo6` has
  64 centroids; `turbo2/3/4` have 4/8/16 centroids.
- Rotation is a fixed 128x128 orthonormal Walsh-Hadamard transform (fixed ±1
  sign flips, shared across blocks) applied before quantization and inverted
  after dequantization.
- **Why there is no per-value scale overhead:** the codebook is already tuned
  for the rotated distribution `N(0, 1/128)` (values in the unit-norm rotated
  domain), so decode is `norm * centroid[idx]`. Only one `f16` corrected L2 norm
  is stored per 128-value block: `16 / 128 = 0.125` bits/value, already included
  in the total (`4 bits + 0.125 = 4.125` for `turbo4`). The stored norm is the
  corrected one, `original_norm / ||reconstruction||` (or unbiased
  `||x|| / <x_unit, c>` in some forks), so the decoded vector keeps the original
  norm direction. No zero point is stored.
- **Sink-heavy caveat:** GPT-OSS is a known case where even `q8_0` K changes the
  output distribution badly: median KLD 0.055 vs f16 K/V, same-top 74.9%;
  `turbo3` K 0.735 / 32.1%; `turbo4` K 0.233 / 65.9%. Mechanism: K has
  sink-style bias outliers (values up to ~23 vs ~2 typical; row norms ~30 vs Q
  ~10). The fork docs say to use f16 K for GPT-OSS and other sink-heavy models
  ([issue #305](https://github.com/TheTom/llama-cpp-turboquant/issues/305),
  [KV doc](https://github.com/TheTom/llama-cpp-turboquant/blob/feature/turboquant-kv-cache/docs/KV-cache-quantization.md)).
- **GQA auto-asymmetric rule:** on models with GQA ratio >= 6, a symmetric
  turbo K cache is rewritten to `q8_0` K. On Qwen2.5-0.5B (GQA 7:1), `turbo6` K
  gave ~22 PPL and `turbo5` K ~32 vs 8.0 for f16, while `turbo6` V stayed within
  noise of f16. Qwen4 is 16 Q heads / 2 KV heads = 8:1, so the fork would also
  force `q8_0` K here.
- **Layer-adaptive precision:** env `TURBO_LAYER_ADAPTIVE`; auto mode 7 (when V
  is `turbo2` and layers >= 8) makes the first two and last two V layers `q8_0`
  and the rest `turbo2`. On Qwen4 (10 full-attention blocks), the equivalent is
  `q8_0` on blocks 3 and 39 and the lower-bit type on the middle 8 blocks.
- QJL is not used in the Tom fork; the `llama-tq` fork says QJL was used in
  v1-v4 and removed in v5 ([llama-tq doc](https://github.com/LL4nc33/llama-tq/blob/main/docs/turboquant.md)).
  Community tests at 4 bits found QJL not worth its cost (PR #21307); at 2-3
  bits it buys back 1-17 PPL points ([SOTAAZ](https://sotaaz.com/post/turboquant-scratch-en)).

## 3. Other strong techniques and their cost

| Technique | What it does | Reported result | Fit for Blood |
|---|---|---|---|
| **KIVI** ([paper](https://arxiv.org/html/2402.02750), [ICML 2024](https://proceedings.mlr.press/v235/liu24bz.html)) | Keys quantized **per-channel** in groups of `G=32` tokens; Values **per-token** in groups of `G=32` channels; most recent `R=128` tokens/values stay fp16 (residual window). 2-bit. | 2.6x peak memory reduction, near-full quality on Llama-2/Falcon/Mistral; overhead per group: 16+16 bits of scale/zero point per channel per G tokens = +32/G bits/value (1 bit at G=32, 0.25 at G=128) ([PolarQuant paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/48aa1c882f99f5cdd3c76f7c0ede44a7-Paper-Conference.pdf)). | Per-token V grouping fits cheaply (it is close to our per-vector norm). Per-channel K needs a 32-token staging buffer before writing K, extra per-channel scales per group, a second attention path for the residual window, and K quantized after RoPE (our engine RoPEs K before the cache). Not cheap for K. |
| **KVQuant** ([NeurIPS 2024 paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf)) | Four parts: per-channel K; **pre-RoPE** K quantization (outlier channels are clearer before RoPE); per-layer sensitivity-weighted **non-uniform** datatype (NUQ, calibrated offline); **per-vector dense-and-sparse** outliers (e.g. 1% stored separately in CSR/CSC, fp16). Keeps the first token fp16 for attention sinks. | LLaMA-2-7B WikiText-2 PPL: fp16 5.68; nuq4-1% 5.69 (avg 4.33 bits); nuq3-1% 5.75 (3.33 bits); nuq2-1% 6.05 (2.33 bits). Pre-RoPE K beats post-RoPE (int3 6.23 vs 7.05). | Not cheap. Needs offline per-layer calibration and codebooks, pre-RoPE K storage + on-the-fly RoPE, and irregular sparse outlier lists that break a simple fixed-stride SIMD block format. The useful idea, non-uniform per-block codebook, is what TurboQuant provides data-obliviously. |
| **PolarQuant** ([ACL/NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/48aa1c882f99f5cdd3c76f7c0ede44a7-Paper-Conference.pdf), [arXiv 2502.02617](https://arxiv.org/html/2502.02617)) | Split K vectors into 2-D sub-vectors; encode each as radius `rho` and angle `theta`, with asymmetric bits. One variant recurses `L=4` polar levels: 4-bit for level 1, 2-bit for the rest; `d/16` radii and `15d/16` angles. | TurboQuant paper Table 1: PolarQuant 3.9-bit average 49.78 vs full 50.06. | Medium cost for little gain over TurboQuant: custom polar transform, angle quantization and LUT decode for K, and the accuracy is below TurboQuant at fewer bits. Skip unless a specific phone test needs it. |
| **QJL** ([arXiv 2406.03482](https://arxiv.org/abs/2406.03482), [repo](https://github.com/amirzandieh/QJL)) | Random JL projection `sign(Sx)`; every value becomes 1 sign bit; unbiased inner-product estimator `(sqrt(pi/2)/d) * ||r|| * S^T sign`; no stored scale beyond the residual norm. | 3-bit-class KV cache vs 16-bit with zero scale overhead; TurboQuant adds QJL as a 1-bit residual stage. | Fits as an optional residual stage inside TurboQuant, not as a standalone format: it needs a dense random projection `S` and extra decode math. Only worth it at 2-3 bits; fork dropped it at 4 bits. |
| **MixKVQ** ([ACL 2026](https://aclanthology.org/2026.acl-long.326.pdf), [code](https://github.com/ZeroNLP/MixKVQ)) | Query-aware mixed precision per K channel: rank channels by intrinsic scale and dynamic query salience every `R` tokens; keep top channels in BF16, medium in UINT4, rest UINT2. V stays per-token. Effective 2.3-3.4 bits. | Reasoning benchmarks: MixKVQ-C2.3 63.10 vs BF16 64.73 (R1-Distill-Qwen-14B); C2.7 51.89 vs BF16 53.77 (R1-Llama-8B). | Not cheap: needs query statistics, periodic channel selection, sparse BF16 storage and a compact low-bit matrix. Channel selection is only ~2% of layer time in the paper, but layout and decode complexity in plain C are high. |
| **Layer-adaptive precision** (fork `TURBO_LAYER_ADAPTIVE`; [AsymKV](https://aclanthology.org/2025.coling-main.158.pdf)) | Use higher bits on sensitive layers, lower bits on the rest. Fork boundary mode 7 uses `q8_0` on first two and last two V layers; llama-tq recommends protecting first and last layers; AsymKV uses higher precision on the first `l` layers. | Fork: layer-adaptive is default auto for `turbo2` V on >=8-layer models. AsymKV keeps 90%+ of full precision with 1-bit on 75% of layers. | **Cheap and already possible in Blood**: `q4_kv.c` has `mix_ends` (q8_0 on first/last slot). With 10 full-attention blocks it maps to q8_0 on blocks 3 and 39 and the small type on the middle 8. |
| **Recent-token high-precision window** (KIVI residual `R=128`; llama.cpp `residual_length`; StreamingLLM) | Keep the newest `R` tokens (or K/V rows) in f16/f32 and quantize older tokens; run attention over quantized history + exact window. | KIVI `G=32, R=128` is the reference config; KIVI ablation `R=32/64/96/128` on GSM8K was 20.62/19.86/20.55/20.77, no strong trend. | Cheap memory (128 tokens x 10 layers x 2 KV heads x 256 x 2 sides x 2 B f16 = 2.5 MiB), moderate code: needs a ring buffer plus two attention passes (exact window + quantized history). Useful if early decoded tokens matter. |
| **Attention-sink tokens in high precision** (KVQuant keeps first token fp16; [KVSink](https://arxiv.org/html/2508.04257); [StreamingLLM](https://github.com/mit-han-lab/streaming-llm)) | Keep the first token (or first few tokens) at f16/f32/q8 and quantize the rest. KVQuant reports this helps PPL especially at 2-bit; KVSink predicts sink tokens beyond token 0. | KVQuant Table 13: attention-sink-aware quantization improves PPL at 4/3/2 bits, more at low bits. | **Cheap** special case in Blood: store position 0 (or positions 0..3) in q8_0/f32 and the rest in the low-bit type. Cost is a few vectors, not per-token bytes. Must test whether Qwen4 has strong sinks. |

## 4. Recommendation for Blood

### 4.1 Primary choice: `q8_0` K + `turbo4` V

Implement **one new KV type: `turbo4`** (4-bit index, 128-value block,
Walsh-Hadamard rotation + 16-level Lloyd-Max codebook, f16 corrected norm).
Keep existing `q8_0` for K.

Per-block / per-vector layout for Qwen4 (head_dim 256, 2 KV heads, 10 blocks):

- **K, `q8_0`:** a 256-value head vector is 8 existing blocks of 32 values:
  `[f16 d][int8 qs[32]]` x 8 = **272 B** (already in `q4_kv.c`).
- **V, `turbo4`:** a 256-value head vector is 2 rotated blocks of 128 values.
  Each block is **66 B**:
  ```
  offset 0:  uint16_t norm_f16     // corrected L2 norm, little-endian
  offset 2:  uint8_t  qs[64]       // nibble 2*j = index of value 2*j (low 4 bits)
                                   // nibble 2*j+1 = index of value 2*j+1 (high 4 bits)
  ```
  Total per head vector = 2 x 66 = **132 B** (no padding). If 16-byte alignment
  is needed, pad per whole cache or per slot, not per vector: padding each V
  vector to 144 B would raise the total from 8,080 to 8,320 B/token and push
  128k to 1.02 GiB, above 1 GiB.
- **Cache indexing:** `g_kv_bpb[slot]` cannot stay one number for both K and V.
  Add a per-`(slot, is_v)` format id. For `q8_0`: `nb = n/32 = 8` blocks, bytes
  `8*34 = 272`. For `turbo4`: `nb = n/128 = 2` blocks, bytes `2*66 = 132`.
  `kv_ptr` size for a token is `bytes_per_vector(is_v)`.
- **Per token:** K `10 layers * 2 kvh * 272 = 5,440 B`; V
  `10 * 2 * 132 = 2,640 B`; total **8,080 B (7.89 KiB/token)**.
  **128k:** `8,080 * 131,072 = 1,059,061,760 B (0.986 GiB)`. (This covers the 10
  attention blocks only. The QSA indexer K cache is separate and is not in
  `q4_kv.c`; see [qwen4-35b-phone.md](qwen4-35b-phone.md) and
  [sota-optimization.md](sota-optimization.md).)

Why not `turbo4` K too: Qwen4 is 8:1 GQA, and both the fork's auto-asymmetric
rule and the vLLM study keep K at 8-bit (`k8v4`) for near-lossless long-context
quality while V can take 4-bit. `turbo4` K remains the fallback to test after
`q8_0` K results are in (section 4.4).

### 4.2 Encode path (plain C, in `q4_kv.c`)

For each 128-value V block in f32:

1. Compute `norm = sqrt(sum_i x[i]^2)` with NEON (`vmlaq_f32`, `vaddvq_f32`).
   If `norm == 0`, write a zero block (`norm_f16 = 0`, `qs = 0`).
2. `u[i] = x[i] * (1/norm)`. Multiply by the fixed ±1 sign array `s[i]`
   (shared for all blocks, same as fork), then apply 128-point FWHT: 7 butterfly
   stages (`h = 1,2,4,8,16,32,64`), each `a' = a+b`, `b' = a-b`; multiply all
   outputs by `1/sqrt(128)`. This is `y = H D u / sqrt(128)`; orthonormal and
   self-inverse (`R^T = R`).
3. Quantize each `y[i]` to the nearest of 16 centroids (compare against the 15
   midpoints; branchless compare or binary search on a 15-entry table). Store
   the 4-bit index in `qs` nibble `i` (low nibble for even `i`, high for odd).
4. Compute reconstruction `c[i] = centroid[idx[i]]` in the rotated domain, and
   `recon_norm = sqrt(sum_i c[i]^2)`. Store `norm_f16 = f16(norm / recon_norm)`
   (fork's corrected norm) or `norm / dot(u, c)` (unbiased norm). The first is
   simpler and matches the fork's layout. Existing `f32_to_fp16` / `fp16_to_f32`
   helpers can be reused.
5. Optional: sink/edge layers use existing `q4_kv_pack_q8_0` directly.

Encode runs once per new token per layer on 2 blocks per KV head (`20` blocks
per token for V): 7 FWHT stages + 128 4-bit lookups. That is small compared to
the MoE and attention work.

### 4.3 Decode and attention dot path (NEON)

K (existing `q8_0`): keep the current per-block dot, or upgrade to int8 `sdot`
(see below for the same pattern). For each 256-value query head, split into
8 blocks of 32 and use `vdotq_s32` against the int8 K payload, then multiply
by `d_k * (query block scale)`.

V (`turbo4`): two options.

- **Simple first implementation:** for each V `turbo4` block, unpack 64 bytes
  into 128 nibbles (`vandq_u8`, `vshrq_n_u8`, zip), map each index to its
  centroid with `vqtbl1q_u8` (16-entry table split across two 16-byte vectors)
  and convert to four `float32x4_t` vectors per 16 values, multiply by the f16
  stored norm, apply the inverse rotation (sign array + 7-stage FWHT + scale),
  then `q4kv_axpy32_regs` into the 8 head accumulators. This reuses the current
  accumulator structure but pays one inverse FWHT per token per block.
- **Faster rotated-domain accumulation (recommended):** since
  `x_hat = R^T (norm * c)`, and `R` is orthonormal, accumulate in the rotated
  domain:
  `acc_rot[h][block*128 + i] += p_h[j] * norm_j * centroid[idx_j[i]]`
  for the 8 query heads sharing the KV head. After the token loop, apply the
  inverse RHT (signs + FWHT, same function) once per query head (8 heads x 10
  layers = 80 inverse transforms per generated token) before the gate sigmoid
  and output projection. This removes the per-token inverse WHT.

NEON int8 dot for turbo4 K (if the fallback uses `turbo4` K, or for V when a
scalar score is needed):

1. Rotate the query block once per query head per layer: `q_rot = R q`
   (signs + 7-stage FWHT / `sqrt(128)`), then quantize the 128 rotated query
   values to int8 with `qd = max|q_rot| / 127` and a signed int8 array.
2. Store/derive a fixed **int8 centroid table** `C8[16] = round(c[k] / CS)`,
   where `CS = max|c| / 127` (or keep f32 centroids if using `vqtbl` with a f32
   lookup, and convert to f32 after the lookup).
3. Per token and block: load `qs[64]`, expand nibbles to 128 byte indices, look
   up `C8` with `vqtbl1q_s8` (two 16-entry tables, select by index bit 4 using
   `vbslq_s8`), then accumulate with `vdotq_s32` (8 instructions for 128 values)
   against the int8 query. Multiply the horizontal sum (`vaddvq_s32`) by
   `stored_norm * qd * CS`.
4. For `q8_0` K, the same `vdotq_s32` path works directly with K's int8 bytes
   and fp16 block scale.

SM8550 supports the dotprod extension; the existing Android build already uses
`-march=armv8.7a+fp16+dotprod+i8mm`
([qwen4-35b-phone.md](qwen4-35b-phone.md) section 8). Unaligned 132-byte
vectors are fine on AArch64; keep the 66-byte block fields packed and use
`vld1q_u8` / unaligned loads.

### 4.4 What tests prove it

1. **Unit math test in `blood/tests/q4_kv_test.c`:**
   - FWHT roundtrip: `R(R(x)) == x` (max abs error < 1e-5).
   - Pack/unpack turbo4 on fixed N=256 inputs: max abs error bounded like the
     existing `q4_0` test, dot relative error small, axpy max abs diff small,
     softmax probability in `[0,1]`, print `PASS turbo4 KV math check`.
   - Check the stored byte count: `q4_kv` allocates 132 B per V head vector and
     272 B per K head vector (8,080 B/token for Qwen4's 10 blocks).
   - Build with the arm64 NDK flags above and run; compare the printed numbers
     with the existing `q4_0` test result.
2. **Token match vs f32 KV and vs llama.cpp** on the existing 256-token prompt,
   greedy, 220 generated tokens, same prompt:
   - Current baseline: f32 matches llama.cpp **18/220** (first diff index 18);
     `q4_0` matches **11/220** (first diff index 11).
   - Pass: `q8_0` K + `turbo4` V matches f32's index/first-diff or better vs
     llama.cpp (>= 18/220), and agreement against f32 KV is high (ideally the
     full 220 tokens, at minimum first difference after index 18). It must beat
     `q4_0`'s 11/220.
3. **PPL window at the 16.2304 ceiling:** run `bench/accuracy_gate.py` with the
   same-window llama.cpp reference 15.9122 and gate <= **16.2304** (+2.0%):
   current `q4_0` default is 16.1508 (PASS), f32 diagnostic 16.1966. The new KV
   must be <= 16.2304 and should be close to 16.1966 (ideally <= 16.20).
4. **Memory/context check:** at 128k the KV buffers must be 131,072 x 8,080 B =
   0.986 GiB (K 680 MiB, V 330 MiB); verify with `Q4_KV` build and phone
   `MemAvailable` that no LMK kills occur, like the existing 128k q4_0 row
   (720.0 MiB allocated, 2264 MiB free; [blood-agent.md](blood-agent.md)).

## 5. What to measure first on the phone (one line per experiment)

1. Finish the current `q8_0` (K+V) short-context greedy token match vs llama.cpp on the 256/220 prompt and record the count.
2. Run the same `q8_0` (K+V) greedy token match at 4k context and record the count.
3. Run `q8_0` (K+V) PPL at the 16.2304 ceiling and compare with 16.1508 (`q4_0`) and 16.1966 (f32).
4. Measure `q8_0` K + `q4_0` V token match at 256/220 to split the K vs V quality leak.
5. Measure `q8_0` K + `turbo4` V token match at 256/220 after the new type builds.
6. Measure `q8_0` K + `turbo4` V PPL at the 16.2304 ceiling.
7. Measure `turbo4` K + `turbo4` V with `q8_0` on blocks 3 and 39 token match at 256/220 as the fallback.
8. Measure `turbo4` K + `turbo4` V (with edge q8_0) PPL at the 16.2304 ceiling.
9. Measure first-token (sink) q8_0/f32 protection with the chosen K/V format at 256/220.
10. Measure a 128-token recent-token f32/f16 window with the chosen K/V format at 256/220.
11. Measure 128k context fill with the chosen K/V format and record allocated KV bytes and minimum `MemAvailable`.
12. Measure prefill and decode ms/token for the NEON `turbo4` V path vs the current `q4_0` path on the phone.

## 6. What I wrote and what I could not find

I wrote this one new file, `docs/kv-quant-research.md`. I did not edit engine
code. The recommendation is `q8_0` K + `turbo4` V at 8,080 B/token (0.986 GiB
at 128k), with a fallback of `turbo4` K+V + `q8_0` on blocks 3 and 39
(6,400 B/token, 0.78 GiB).

Numbers I could not find or that remain unproven:

- The current `q8_0` short and 4k-context token-match and PPL results (the
  prompt says they are being measured now; not in the repo).
- Any published TurboQuant/`turbo4` token-match, PPL or LongBench result for
  Qwen4-35B-A3B specifically. Published results are for Qwen2.5-0.5B/3B,
  Qwen3-4B and Qwen3-30B-A3B.
- Whether Qwen4 has GPT-OSS-style K sinks that break even `q8_0` K. That is
  unknown and must be tested; the GPT-OSS result is only a warning.
- The exact `turbo4` centroid constants in the Tom fork's
  `ggml-turbo-quant.c`: I used the published `N(0,1/128)` tables from two
  port/reference sources. Copy the fork's actual constants before implementing.
- The exact per-layer bit allocation for Qwen4 (which blocks are sensitive) is
  not measured; layer-adaptive edge `q8_0` is a reasonable first guess from the
  fork and llama-tq, not a Qwen4 measurement.
- The prompt's "`q8_0` ~20 KiB/token" does not match the `34 B / 32 values`
  block math in `q4_kv.c` (10.625 KiB/token for 10 blocks); 20 KiB is the f16
  number. Please confirm the measured q8_0 allocation before using the 128k
  table above.

Note (Step 39/40): the sign of the small phone-vs-host turbo4 NLL gap (phone
turbo4 below `f32c` at 256/1,024 tokens while host turbo4 is above) is not a
turbo4/NEON bug. The fixed-block test matches host scalar bit-for-bit, NEON
attention differs only by FMA rounding (`~2e-7`), and a phone scalar-attention
build also lands below `f32c`. The sign difference comes from upstream non-KV
SIMD/FMA rounding, not from `q4_kv.c`. The phone gate is now 4k PPL within +2%
of `f32c`, not cross-platform NLL sign matching.

Step 40/41 verdict: turbo4 passes the new phone gate. 4k phone PPL: f32c
`7.270213926090`, q8_0 `7.245463483800`, turbo4 `7.230485358591` (-0.55% vs
f32c). The largest working context on the phone is **128k** with turbo4:
measured full-touch KV RSS 1,010.0 MiB vs q8_0 1,360.1 MiB; a real 4,245-token
docs chat turn at 128k took 625.6 s prefill (6.785 tok/s), 92.1 s decode for
112 tokens (1.216 tok/s), min MemAvailable 1496 MiB, and gave an on-topic
reply. A 109k-token prompt was not completed; extrapolated prefill is about a
day of phone compute. Turbo4's ~5% phone decode loss comes from the turbo4 V
de-quant WHT in the decode attention path: host same-shape benchmark shows the
7-stage WHT is ~75% of turbo4 dequant cost, centroid lookup ~14%, and the sign
tables only ~7%; no engine code was changed because a bit-exact faster WHT is
real work.
