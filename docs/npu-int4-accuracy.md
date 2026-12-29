# Making a 4-bit expert payload accurate enough for the NPU MoE path

Date: 2026-12-29. PC only: no phone, no `:8090` server, no Fedora SSH, no
`blood/src` edit. Addendum 2026-12-29: offline build done on Fedora; see
section 6 for built artifacts, real accuracy, and the MatMul support answer.
Existing measured data from `docs/npu-accel.md`,
`docs/npu-prefill-throughput.md`, `tools/npu/npu-expert/STREAMING.md` and
`tools/npu/npu-expert/sweep40_results.md`; new offline simulation on
`tools/npu/npu-expert/dump40/` and `bench/out/tiny_qwen4.gguf`.

## 0. Short answer

- **The 0.135 error is weight rounding from one scale per row.** IQ1_S and
  IQ2_XXS already have an independent scale for every **32 consecutive K
  weights**. A per-row W4 scale over 2,048 values cannot represent them.
  Activations are not the cause (A16 error is about 0.0001 relative).
- **Best candidate that stays close to the current MatMul path:** W4 with one
  affine (scale + zero-point) per 32-value group along K, block size 32,
  all three tensors. Offline estimate: gate+up rel_L2 **0.0535**, full expert
  rel_L2 **0.0835** (surrogate weights; the shipped real payload measures
  **0.0627 / 0.0987** in section 6, so quote those, not 0.0535). Payload **1,966,080 B/expert (1.97 MB, 5.00 bits/weight,
  61.4% of the current 3.20 MB W8 payload)**; the QNN weights buffer still
  rounds it to **2 MiB** (same as the current W4 per-row blob).
  - Symmetric-only (scale, no zero point): gate+up **0.0576**, full expert
    **0.1147**, payload **1,769,472 B (1.77 MB, 4.50 bits/weight, 55.2%)**,
    also a 2 MiB buffer.
  - Mixed gate/up W4 block-32 affine + down W8: gate+up **0.0535**, full expert
    **0.0776**, payload **2,367,488 B (2.37 MB, 73.9%)**. Symmetric gate/up W4
    block-32 + W8 down: gate+up **0.0576**, full **0.0892**, **2,236,416 B
    (2.24 MB, 69.8%)**.
- **Best candidate if a new weight op is allowed:** a shared 16-entry 4-bit
  codebook (LUT) plus one fp16 block scale per 32 values. Because the IQ1_S
  and IQ2_XXS grids have only 3 magnitudes each, one shared codebook represents
  every 32-value subblock almost exactly: offline gate+up **0.00001**, full
  expert **0.00017**, payload **1,966,080 B (1.97 MB, 5.00 bits/weight)** with
  fp16 scale only (the codebook adds 32 bytes total per layer). This needs a
  4-bit LUT-weight MatMul op that QNN does not have in the current path.
- **Hadamard rotation does not help scalar 4-bit here.** It changes the error
  only from 0.150 to 0.150 for per-row W4, and makes block-32 worse (0.058 ->
  0.097). Reject it.
- **PPL is not measured for any new format.** Estimate only: the affine
  block-32 gate+up error is 0.40x of W4 per-row, so block-11 PPL should land
  between the W8 result (2275.09) and the W4 result (no PPL run); a small
  delta like the W8 delta (-1.68 on sum_nll) is plausible but unproven. One
  engine run is the only proof (section 5).

## 1. What the W4 test used, and where 0.135 comes from

### 1.1 The current W4 test path

`tools/npu/npu-expert/make_real_gu_b.py` reads the dequantized expert-45
gate/up weights (float32), builds one MatMul `x[B,2048] @ Wgu[2048,1024]`, and
`tools/npu/npu-expert/build_gu.sh` converts it with:

```
qnn-onnx-converter -i gu_b<B>.onnx --input_list calib_gu.txt \
  --float_bitwidth 16 --weights_bitwidth 4 --act_bitwidth 16 \
  --use_per_row_quantization --restrict_quantization_steps "-0x8000 0x7F7F" \
  --quantization_overrides enc_gu.json
```

The same flags are used for the expert MLP in `make_one_real.py` /
`make_block_b64_expert.py` (`STREAMING.md` sections 10-10d). What this gives:

- **Weights:** one symmetric INT4 scale per row (`--weights_bitwidth 4`,
  `--use_per_row_quantization`). For a 512x2048 gate matrix that is 512 scales,
  one for all 2,048 values in the row. SIMD simulation in `STREAMING.md` 10b
  uses `scale = row absmax / 7`, clamp `[-8, 7]` and matches the phone to 6
  digits (`rel_L2 0.220817` sim vs `0.220811` phone on expert 45).
- **Activations:** INT16 `UFIXED_POINT_16` with one scale/offset per tensor,
  calibrated from real activation ranges (`enc_gu.json`, `make_real_gu_b.py`:
  x `[-6.3345, 2.3063]`, y `[-2.2625, 1.9344]`; block-11 fixed envelope in
  `STREAMING.md` 11d). Outputs are INT16 too.
- **What is NOT in the test:** no per-channel scale in the other direction, no
  per-group/block scale along K, no asymmetric zero point, no percentile or
  MSE clipping, no mixed precision in the W4 gate+up graph.

### 1.2 Why the error is 0.135, not activations

`npu-prefill-throughput.md` section 1 measured on expert 45:

| B | W4 max_abs | W4 rel_L2 | W8 max_abs | W8 rel_L2 |
|---:|---:|---:|---:|---:|
| 16 | 0.3868 | 0.1469 | 0.0182 | 0.00710 |
| 64 | 0.3868 | 0.1389 | 0.0240 | 0.00663 |
| 256 | 0.3958 | 0.1345 | 0.0277 | 0.00651 |

W8 uses the same activations, the same graph and only 8-bit per-row weights,
and its error is **20x smaller**. `STREAMING.md` 10 proved the same thing
another way: a NumPy per-row W4 simulation gives the same `rel_L2` as the NPU.

The root cause is the block structure of the source types:

- **IQ1_S (gate/up of layers 0-23, and 32-39 gate/up are IQ2_XXS):** one
  256-weight GGUF block (50 B) holds 8 subblocks of **32 values**. Each 32-value
  subblock has its own scale `dl = d * (2*m + 1)`, `m` in 0..7, so scales in
  one 256 block span **1x to 15x**. Inside the 32 values, the grid values are
  only `{-1, 0, +1}` plus a `+/-0.125` delta (six levels:
  `+/-0.125, +/-0.875, +/-1.125` times `dl`). A single scale for a 2,048-value
  row must cover the largest subblock; the small subblocks get very coarse
  steps and lose most of their 4 bits. The measured row absmax medians are
  0.0837 (gate) and 0.0809 (up), but that is a median of a wide per-subblock
  distribution.
- **IQ2_XXS (down of layers 0-31):** the same 8 subblocks of 32 values, each
  with `db = d * (0.5..2.0) * 0.25` and values `+/-db * {8, 25, 43}`. Again
  the per-subblock scale changes every 32 values; a per-row scale wastes
  levels. Down row absmax median is 0.00250.
- **Per-row W4 0.135 vs W8 0.0065:** with a uniform 16-level grid, per-row W4
  on a Gaussian-like row has a theoretical rel_L2 near 0.13-0.15; per-row W8
  has 16x smaller step. The numbers match that model.

### 1.3 Activation range, clipping, and per-tensor vs per-channel are not the cause

Offline check on the real 1,024x2,048 block activation dumps
(`tools/npu/npu-expert/dump40/blk00.x`, `blk11.x`, `blk22.x`):

| Block | A16 static per-tensor rel_L2 | A16 per-token scale rel_L2 | max abs (static) |
|---:|---:|---:|---:|
| 0 | 0.000106 | 0.000056 | 3.9e-5 |
| 11 | 0.000133 | 0.000034 | 6.6e-5 |
| 22 | 0.000160 | 0.000037 | 1.4e-4 |

A16 is two to three orders of magnitude below the weight error. Per-token
activation scales would not help the 0.135 number. What activation calibration
must do is **not clip**: real block envelopes differ a lot (block 22 has
`h` up to 7202 and `y` to 861 in `STREAMING.md` 11b addendum), so each block
needs its own real-prompt envelope, which the current path already uses.
Activation calibration on real prompts is required for clipping safety, not
for the 0.135 gap.

## 2. Offline method and validation

No real model shard is on this PC. The simulation uses:

- **Real activations:** first 256 rows of block 11 (`dump40/blk11.x`, already
  a real layer input from the 1,024-token dump).
- **Representative weights:** the IQ1_S and IQ2_XXS blocks already in
  `bench/out/tiny_qwen4.gguf` (4 experts of block layer 3: IQ1_S gate/up,
  IQ2_XXS down), dequantized with the real llama.cpp layouts and grids
  (`blood/src/qwen4_grids.inc`), then row-rescaled so the median row absmax
  matches the measured real medians (0.0837 gate, 0.0809 up, 0.00250 down).
  The grid values, the 32-value subblock scale layout and the `{8,25,43}`
  ratios are exact; only the trained weight values are random.

Validation against the measured phone/sim numbers from `STREAMING.md`:

| Metric | Measured (real weights) | Surrogate simulation |
|---|---:|---:|
| W8 per-row gate+up rel_L2 | 0.0065-0.0071 | 0.0092-0.0093 |
| W4 per-row gate+up rel_L2 | 0.1345-0.1469 | 0.150-0.156 |
| W4 per-row full expert rel_L2 | 0.2208 (expert 45) | 0.25-0.26 |
| W8 per-row full expert rel_L2 | 0.0120 (expert 45) | 0.0155-0.0157 |

The surrogate is about 10% pessimistic on absolute values but reproduces the
measured ranking and magnitude. Treat the numbers below as estimates, not
phone results. Real trained weights can shift them by a few percent.

Schemes evaluated (`d` is the K dimension, weights stored as `[rows, K]`):

- **W4 per-row sym:** `s = max|row|/7`, clamp `[-8, 7]`.
- **W4 block-B sym:** one `s = max|block|/7` per `B` consecutive K weights.
- **W4 block-B asym:** one affine `(lo, hi)` per block, `s=(hi-lo)/15`,
  `q=round((w-lo)/s)`, clamp `[0, 15]` (scale + zero-point).
- **W8 per-row:** `s = max|row|/127`, clamp `[-128, 127]`.
- **Hadamard + W4:** fixed orthogonal randomized Walsh-Hadamard on K
  (`W' = W H`, `x' = H^T x`), then the same W4 quantizer.
- **LUT4 + block-32 scale:** shared 16-entry float codebook plus one scale per
  32 values, 4-bit index per weight.

## 3. Results

### 3.1 Weight and output error (4 surrogate experts, real block-11 x)

| Scheme | gate+up rel_L2 | full expert rel_L2 | W gate weight rel | W down weight rel |
|---|---:|---:|---:|---:|
| W8 per-row (baseline) | 0.0092 | 0.0156 | 0.0091 | 0.0084 |
| W4 per-row sym (current test) | 0.150 | 0.254 | 0.152 | 0.142 |
| W4 per-row sym, clip alpha=0.8 | 0.134 | 0.233 | - | - |
| W4 per-row asym | 0.150 | - | - | - |
| W4 block-16 sym | 0.0574 | 0.1139 | 0.0574 | 0.0600 |
| W4 block-16 asym | 0.0537 | 0.0829 | 0.0539 | 0.0314 |
| **W4 block-32 sym** | **0.0576** | **0.1147** | **0.0576** | **0.0605** |
| **W4 block-32 asym** | **0.0535** | **0.0835** | **0.0542** | **0.0277** |
| W4 block-64 sym | 0.0744 | 0.1384 | 0.0740 | 0.0828 |
| W4 block-64 asym | 0.0618 | 0.1100 | 0.0615 | 0.0668 |
| W4 block-128 asym | 0.0694 | 0.1332 | 0.0696 | 0.0914 |
| W4 block-256 asym | 0.0765 | 0.1508 | 0.0766 | 0.1062 |
| Hadamard + W4 per-row sym | 0.1495 | 0.2515 | 0.1511 | 0.1350 |
| Hadamard + W4 block-32 sym | 0.0965 | 0.1678 | - | - |
| LUT4 + block-32 scale | **0.00001** | **0.00017** | **0.00002** | **0.00017** |

Key readings:

1. **The block boundary matters, not the size below 32.** Block 16 is the
   same as block 32 for IQ1_S gate/up (0.0535 vs 0.0542) because IQ1_S already
   has one scale per 32 values. Going below 32 gains nothing and costs more
   metadata. Block 64, 128, 256 lose accuracy because they mix subblocks.
2. **Asymmetric helps, most on down.** IQ2_XXS has 3 magnitudes `{8,25,43}`
   with an uneven ratio; an affine half-step grid cuts down weight error from
   0.0605 to 0.0277, and full expert from 0.115 to 0.0835.
3. **Clipping/MSE tuning does not get W4 per-row under 0.12.** Best per-row
   alpha is about 0.8 (0.150 -> 0.134, ~11% better). For block-32, clipping
   (`alpha<1`) makes error worse; keep full block absmax. Percentile/MSE
   clipping is not the fix.
4. **Mixed precision with per-row W4 fails** (`STREAMING.md` 10d addendum:
   any one matmul W4 gives full rel 0.123-0.130). With block-32 it works:
   - gate/up W4 block-32 sym + down W8: gate+up 0.0576, full **0.0892**
   - gate/up W4 block-32 asym + down W8: gate+up 0.0535, full **0.0776**
   - gate/up W8 + down W4 block-32 asym: gate+up 0.0093, full **0.0305**
     (best full accuracy, but only 14% smaller payload: 2.76 MB; not a
     read-bandwidth win)
   - gate/up W8 + down W4 block-32 sym: full **0.0620**, 2.69 MB (16% cut)
5. **Hadamard is rejected.** For scalar 4-bit per-row, rotation makes the row
   Gaussian and the uniform 4-bit error stays about 0.15 (theory: step
   `2*4*sigma/15`, `rel = step/sqrt(12)/sigma ~= 0.15`). It also destroys the
   exact 6-level 32-value subblock structure, so block-32 gets worse
   (0.058 -> 0.096). Incoherence processing helps 2/3-bit or vector/codebook
   quantizers, not scalar 4-bit with block scales.
6. **LUT4 + block-32 scale is near lossless.** IQ1_S's 32-value subblock has
   six levels `+/-{0.125, 0.875, 1.125}`; IQ2_XXS's has six levels
   `+/-{8, 25, 43}`. Normalised by block max, both fit in one shared
   **16-entry codebook**:
   `{0, +/-0.1111, +/-0.7778, +/-1.0, +/-0.1860, +/-0.5814, +/-0.5, +/-0.3333, 0.9}`.
   With one scale per 32 values the reconstruction is the dequantized value
   to fp16 scale precision, so gate+up error drops to `1e-5`. This is the only
   offline scheme that lands well under 0.05 for gate+up without W8.

### 3.2 Payload size per expert

All three tensors are `3 * 512 * 2048 = 3,145,728` weights. Current measured
W8 dense payload is **3,203,840 B/expert** (3,145,728 weights + 58,112 B scales
and metadata, 8.148 bits/weight); the prepared QNN blob is 4 MiB.

| Format | Weights | Scale metadata | Dense payload/expert | bits/weight | vs W8 3.20 MB | QNN weights buffer |
|---|---:|---:|---:|---:|---:|---:|
| W8 per-row | 3,145,728 | 12,288 (+46 KB metadata) | 3,203,840 B (measured) | 8.15 | 100% | 4 MiB |
| W4 per-row (current test) | 1,572,864 | 12,288 | 1,585,152 B | 4.03 | 49.5% | 2 MiB |
| **W4 block-32 sym (fp16 scale)** | 1,572,864 | 196,608 | **1,769,472 B (1.77 MB)** | **4.50** | **55.2%** | **2 MiB** |
| **W4 block-32 asym (fp16 s + 16-bit zp)** | 1,572,864 | 393,216 | **1,966,080 B (1.97 MB)** | **5.00** | **61.4%** | **2 MiB** |
| W4 block-64 sym | 1,572,864 | 98,304 | 1,671,168 B | 4.25 | 52.2% | 2 MiB |
| W4 block-64 asym | 1,572,864 | 196,608 | 1,769,472 B | 4.50 | 55.2% | 2 MiB |
| Mixed: gate/up W4 block-32 sym + down W8 | 2,097,152 | 131,072 + 8,192 + metadata | **2,236,416 B (2.24 MB)** | 5.69 | **69.8%** | 3 MiB |
| Mixed: gate/up W4 block-32 asym + down W8 | 2,097,152 | 262,144 + 8,192 + metadata | **2,367,488 B (2.37 MB)** | 6.02 | **73.9%** | 3 MiB |
| Mixed: gate/up W8 + down W4 block-32 asym | 2,621,440 | 8,192 + 131,072 | **2,756,608 B (2.76 MB)** | 7.01 | **86.0%** | 3 MiB |
| LUT4 + block-32 scale (fp16) | 1,572,864 | 196,608 (+32 B codebook) | **1,966,080 B (1.97 MB)** | 5.00 | **61.4%** | 2 MiB |

Notes: scale metadata assumes 2 B per block for symmetric (one fp16 scale) and
4 B per block for asymmetric (fp16 scale + 16-bit zero point) in the dense
payload. This matches the built 1,966,080 B payload exactly. QNN's own
`Qnn_FloatScaleOffset_t` block encoding is two float32 values = 8 B/block:
direct `BW_FLOAT_BLOCK` would be 2,359,296 B raw for symmetric block-32 (6.00
bits/weight, 73.6% of W8), so its weights buffer is likely 3 MiB, not 2 MiB.
The 2 MiB weights-buffer column applies only to a single-op per-row format;
the built 80-FC K-split fallback measures 6 MiB (section 6).

Read effect if the engine stream stays read-bound: payload ratio 0.55-0.61 of
W8 means the read part falls by about 39-45%. The best engine run was 27.24 s
for 40 blocks against 21.81 s CPU at 1.3 GB/s. If it scaled only with payload,
1.77 MB would project about 15 s and 1.97 MB about 17 s; this is a projection,
not a measurement. Fixed per-block setup/context work does not shrink.

## 4. What the NPU needs that the current path does not have

Current proven path: one MatMul per tensor, one weight scale per row
(`--use_per_row_quantization`), INT16 activation with per-tensor scale/offset,
one context per block with a prepared weights blob.

1. **Per-group (block-32) weight scales along K are in the SDK and op set,
   but only for FP16 activations and not in the stock converter path.**
   `QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK` (enum 11,
   `Qnn_BwFloatBlockEncoding_t`, support property
   `QNN_PROPERTY_TENSOR_SUPPORT_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK`) exists
   in QAIRT 2.53. `HtpOpDefSupplement.html` lists it for **FP16-activation**
   Conv2d, FullyConnected and MatMul, min arch V69, weight bitwidth 2/4/8,
   weight dtype `QNN_DATATYPE_SFIXED_POINT_8`; FC weight `[m,n]` blockSize
   `[1,32]`, MatMul weight rank-4 `[1,1,M,N]` blockSize `[1,1,32,1]`, and
   4-bit block size multiple of 8. It is **not** in the INT16-activation
   MatMul/FullyConnected quantization configs used by the current A16 path.
   `Qnn_FloatScaleOffset_t` is `{float scale; float offset;}` = **8 B per
   block** (not 4 B). Stock `qnn-onnx-converter` 2.53 cannot emit W4
   `BW_FLOAT_BLOCK`: a W4 override maps to `s4` and falls back to f16, `int8`
   crashes model save, and a 2D float offset crashes the v2 handler. So the
   direct FP16-activation block-scale context was not built; the A16 K-split
   fallback was built instead. It splits K into blocks:
   64 MatMuls + Add for gate/up (K=2048), 16 for down (K=512). Head blockwise
   work in `docs/npu-accel.md` 8.2 showed the multi-MatMul cost: block-32 head
   context was 780 MB and 127.5 ms vs 23 ms single, and each extra MatMul adds
   QNN per-block scale/weight overhead. Section 6 has the measured K-split
   sizes. Block-64 (32 MatMuls) or block-128 (16) is the fallback if block-32
   MatMul is too slow, at the accuracy shown above.
2. **Zero point per block** (asymmetric): needs the block encoding to carry an
   offset as well as a scale. If it only carries a symmetric scale, use the
   symmetric row of the table (gate+up 0.058, full 0.115; with down W8 full
   0.089).
3. **LUT4 codebook** (the near-lossless option): needs a 4-bit weight LUT
   (codebook lookup + per-block scale) inside the MatMul op. QNN's converter
   and HTP MatMul path have no such weight op. This is a new op, not a config
   change. If the team can add one custom HTP op, this is the smallest and
   most accurate option: 1.97 MB, gate+up error ~1e-5, full ~1.7e-4.
4. **Hadamard** would fit the op set as fixed MatMuls on x and h, but needs
   about +25% MAC per token and does not reduce error. Do not add it.

## 5. Recommendation

**Format:** W4 symmetric (scale-only) or asymmetric (scale + zero-point) with
one scale per 32 consecutive K weights (`blockSize = [1, 1, 32, 1]`), applied
to all three expert tensors (gate, up, down). If asymmetric does not fit the
SDK encoding, use symmetric; if accuracy margin matters more than the last 25%
of payload, use W4 block-32 affine for gate/up + W8 per-row for down.

**Scale layout:** one scale per 32 weights along the K (input) dimension:
- gate/up: 512 rows x (2048/32) = 512 x 64 = 32,768 scales each; down:
  2,048 rows x (512/32) = 2,048 x 16 = 32,768 scales; 98,304 scales total.
- Symmetric fp16: 196,608 B total metadata; asymmetric fp16 scale + 16-bit
  zero point: 393,216 B total.
- No per-row scale on top of the block scale: the block scale already sets
  the level; adding a per-row scale is redundant.

**Expected size:** 1.77 MB/expert symmetric (4.50 bits/weight, 55.2% of the
3.20 MB W8 dense payload) or 1.97 MB/expert asymmetric (5.00 bits/weight,
61.4%); QNN weights buffer 2 MiB. Mixed gate/up block-32 + down W8: 2.24-2.37
MB (70-74%), 3 MiB buffer.

**Expected accuracy (offline estimate, surrogate weights, real block-11 x):**
- gate+up rel_L2: **0.054 asym / 0.058 sym** (target <0.135 and about the
  0.05 ideal; 2.4-2.5x better than W4 per-row 0.135; 6-8x worse than W8
  0.0065).
- full expert rel_L2: **0.084 asym all / 0.115 sym all / 0.078-0.089 mixed
  block-32 gate/up + W8 down**.
- If a LUT4 op is available: gate+up **0.00001**, full **0.00017** at 1.97 MB.

**Block-11 PPL estimate:** the W8 block-11 gate (gate+up rel_L2 ~0.007) gave
sum_nll 2275.0857 vs CPU 2276.7647 (`PPL 9.2236 vs 9.2387`, delta -1.679,
-0.164%). W4 per-row gate+up (rel 0.135) changed the layer-12 input by 3.27%
rms and 18/128 top-8 sets in the 128-token test (`STREAMING.md` 9.3), but no
PPL was run for W4. At 0.054, linear scaling puts the layer-12 input error
near 1.3% (between W8 0.90% and W4 3.27%). A small PPL delta of the same order
as W8 (roughly -1 to -4 on sum_nll, under 0.2% PPL) is plausible; it is not
measured and cannot be claimed without a run.

**Single experiment that would prove it:**
1. Build one layer-11 B64 context for expert 45 (or 8 hot experts) with the
   new encoding: block-32 affine W4 gate/up, block-32 W8 down, or the mixed
   W4 block-32 + W8 down variant. On the host, check first whether
   `QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK` on MatMul needs a DLC/API patch;
   if not supported, build the K-split block-32 graph and record graph execute
   time.
2. Run `qnn_layer` / `qnn_stream` on the same 1,024-token block-11 routing dump
   against the float32 CPU reference and compare gate+up rel_L2 and full
   expert rel_L2 to the offline numbers (0.054 / 0.084). If it matches, run the
   block-11 1,024-token PPL test with `Q4_MOE_NPU_BLOCK=11` and compare
   sum_nll to CPU 2276.7647 and W8 2275.0857. Then run the 40-block read test
   to see whether the ~40% smaller payload meets the 21.8 s CPU wall.

That one layer-11 run at the 1,024-token PPL prompt answers both questions:
accuracy near 0.054 (and PPL delta), and whether block-32 W4 actually streams
faster than the current 27.24 s W8 engine path.

## Files and limits

- Simulation scripts were temporary under the system temp folder (removed).
  No code under `blood/src` was changed. No phone, `:8090` server, or Fedora
  host was touched.
- Surrogate weights are random valid IQ1_S/IQ2_XXS blocks from
  `bench/out/tiny_qwen4.gguf` scaled to measured row absmax medians. The real
  trained shard and the 40-block envelopes are on Fedora. A few-percent shift
  in the offline error estimates is possible; the grid/level structure that
  drives the block-32 and LUT4 results is exact.
- `BW_FLOAT_BLOCK` on MatMul and the asymmetric zero-point field are not
  proven on HTP v73 here; they are SDK-header items to check before building.

## 6. Offline proof built on Fedora (2026-12-29)

Built PC only on Fedora with QAIRT 2.53.0.261127; no phone, no adb, no server,
no `blood/src` change. Code is in `tools/npu/npu-expert/`: `block32_w4.py`
(quantizer + payload), `check_block32_accuracy.py` (shipped-file accuracy),
`make_ksplit_expert.py` (K-split ONNX + overrides), `build_block32.sh` (build
chain), `qnn_wbuf_probe.c` (host x86 weights-buffer query). Artifacts are in
`/home/yoav/npu-work/npu-expert/b32_work/`.

### 6.1 MatMul block-scale answer and converter limit

- **Block scales are supported on MatMul/FullyConnected, but only with FP16
  activations.** The QAIRT 2.53 headers and `HtpOpDefSupplement.html` list
  `BW_FLOAT_BLOCK` for FP16-activation Conv2d/FullyConnected/MatMul, min arch
  V69, weight bitwidth 2/4/8, weight dtype `QNN_DATATYPE_SFIXED_POINT_8`.
  MatMul needs rank-4 weight `[1,1,M,N]` and blockSize `[1,1,32,1]`; FC uses
  `[m,n]` and `[1,32]`. It is not present in the INT16-activation configs
  used by the current A16 test path.
- `Qnn_FloatScaleOffset_t` is `{float scale; float offset;}` = 8 B/block. The
  direct symmetric block-32 metadata is 98,304 x 8 = 786,432 B; with 1,572,864
  B weights that is 2,359,296 B raw, so likely a 3 MiB buffer. A direct
  block-scale context was not built because stock `qnn-onnx-converter` 2.53
  cannot emit W4 `BW_FLOAT_BLOCK` (W4 override maps to `s4` and falls back to
  f16; `int8` crashes save; 2D float offset crashes the handler).
- **K-split fallback is needed for the current A16 path.** Built graph: 64 FC
  MatMuls for gate+up (`[64,32] @ [32,1024]`), 16 FC for down
  (`[64,32] @ [32,2048]`), Add chains, StridedSlice for the gate/up split and
  slices. QNN per-row scales on each slice are symmetric only; the fallback
  context is quantized from the same float weights as symmetric block-32.
- **K-split cost:** build ~15 s on PC; context 4,984,832 B; converter cpp
  5,264,835 B, bin 3,194,880 B, model lib 4,012,968 B; graph has 324 tensors /
  243 nodes (82 StridedSlice, 80 FullyConnected, 80 Eltwise_Binary,
  1 ElementWiseNeuron). Host probe: `contextCreateFromBinary(defer) rc=0x0`,
  `contextGetProperty rc=0x0`, `weightsBufferSize=6291456` = **6 MiB**, not
  2 MiB, because 80 FC ops each add weights-buffer overhead/alignment. Each
  expert call also runs 80 MatMuls; the single W4 B64 gate+up was 0.937 ms and
  the block-32 head context in `npu-accel.md` 8.2 was 127.5 ms vs 23 ms single
  (5.5x). HTP execute time for this 80-FC context was not measured (no phone).
  This split is a correctness/proof fallback, not a throughput win.

### 6.2 Real payload and context sizes (expert 45, layer 11, B64)

- `payload_e45_b64.bin` = **1,966,080 B exact**: 1,572,864 weights + 196,608
  scales + 196,608 offsets (98,304 blocks x 2 B fp16 scale + 2 B fp16 offset,
  packed unsigned 4-bit low-nibble-first, `w = (q + offset) * scale`). Matches
  the section 3.2 asymmetric estimate. Weight rel_L2: gate 0.076293, up
  0.076027, down 0.036465.
- K-split context `ctx/b32_e45_b64.htp.bin` = **4,984,832 B**. `net.json`
  confirms 64 FC `(1024,32)` with 1,024 symmetric 4-bit scales each (axis 0)
  and 16 FC `(2048,32)` with 2,048 scales each: 98,304 scales total.

### 6.3 Real accuracy from shipped payload bytes

`check_block32_accuracy.py --expert 45 --sym` reads the payload file from disk,
dequantizes it, and compares against float32 GGUF weights from the real Fedora
shards on real block-11 1,024-token routed rows (183 rows hit expert 45):

| Variant | rows | gate+up rel_L2 | gate_up max_abs | gate rel | up rel | full rel_L2 | full max_abs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shipped affine block-32 | 183 | **0.062720** | 0.132219 | 0.059821 | 0.066262 | **0.098724** | 0.032350 |
| Shipped affine block-32 | first 64 routed | 0.063969 | - | - | - | - | - |
| Shipped affine block-32 | all 1024 | 0.066622 | - | - | - | - | - |
| Symmetric block-32 (K-split context) | 183 | 0.059418 | 0.118040 | 0.057124 | 0.062244 | 0.127413 | 0.047050 |

Result: the **0.054 gate+up figure is not confirmed** from shipped files. The
real payload gives **0.0627 gate+up** (about 17% higher than the surrogate
0.0535) and **0.0987 full expert** (vs surrogate 0.0835). The symmetric
fallback that the QNN K-split context actually uses gives 0.0594 gate+up and
0.1274 full. Affine helps full expert mostly through down (weight rel 0.0365
vs sym 0.0605); gate+up is only slightly better. The payload format and sizes
are exact; the surrogate was optimistic.

### 6.4 Next phone command for block-11 PPL

The existing block-11 W8 PPL gate (prebuilt W8 contexts; the new one-expert
block-32 context is not wired into the engine and all-192 deployment is not
done yet):

```
adb -s ZY22JH55BV shell 'cd /data/local/tmp && env Q4_THREADS=8 Q4_ACCEL=off Q4_PREFILL_BATCH=1024 Q4_PROFILE=0 Q4_PPL=1 Q4_KV=q8_0 Q4_MOE_NPU_BLOCK=11 /data/local/tmp/q4_16k_npub11 /data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf /data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf PPL /data/local/tmp/qwen4chat/step29_ppl_text_4k.txt /tmp/npub11_block11_out 1024 2>&1 | tee /data/local/tmp/npub11_block11_ppl.log'
```

Expected gate: `count=1024 sum_nll=2275.0857162333823` (W8; CPU is
2276.7647116676585). A block-32 PPL run first needs the block-32 contexts
built for all selected experts and the engine hook changed to load them.

## 7. W4 go/no-go: drop it (2026-12-29, PC estimate)

Target: beat the measured 21.8 s CPU time for the 40-block routed-expert
section. Current W8 engine path is 27.2 s because it reads the dense payload at
about 1.3 GB/s. All numbers below are offline estimates from measured pieces;
no phone run was made this turn.

### 7.1 A16 K-split fallback: no-go

- **Graph executions:** the 80 MatMuls are inside one QNN graph, so one
  `graphExecute` per expert pass, not 80 calls. The layer-11 B64 routing has
  192 experts and 259 passes (1.35 passes/expert; 43 overflow experts need a
  second pass). At the 40-block average (202.4 experts/layer x 1.35) that is
  about 273 passes/block and 10,930 graph executions over 40 blocks. Each
  execution still runs 80 FullyConnected ops, 78 Adds + 2 Muls, and 82
  StridedSlices.
- **Per-call cost:** one W8 full-expert B64 graph executes in 0.97-1.10 ms and
  the measured fixed HTP call floor is 0.87-0.99 ms. The only measured HTP
  blockwise comparison is the 64-MatMul head: 127.5 ms vs 23.3 ms for one
  MatMul (5.5x). Scaled to a 1.1 ms expert call that is about 6.0 ms/call;
  even an optimistic 2.6 ms/call gives 28.4 s execution over 10,930 calls.
  At 6.0 ms/call it is 65.6 s. This excludes weight transfer.
- **Per-block time:** layer 11 is 259 calls x 2.6-6.0 ms = 0.67-1.55 s exec,
  plus 192 expert loads x 6 MiB / 1.3 GB/s = 0.93 s read. Overlapped, that is
  about 0.9-1.6 s/block (36-64 s over 40 blocks) before 150-200 ms/block setup
  (another 6-8 s), against 21.8 s target (0.545 s/block) and W8 27.2 s
  (0.68 s/block).
- **Read alone kills it:** the 40-block sweep read 25,992,753,920 B, which is
  8,113 expert uses of the 3,203,840 B W8 payload. With a 6 MiB prepared blob
  per expert, 8,113 x 6 MiB = 51.0 GB, or **39.3 s at 1.3 GB/s** for read only.
- **Memory:** one 6 MiB buffer fits easily (phone had about 3.17 GB
  `MemAvailable` in the pipeline test); two in flight cost 12 MiB and fit.
  Forty live contexts need 40 x 6 MiB = 240 MiB of weights buffers plus
  40 x 4,984,832 B = 199 MiB of context binaries/graph state, about 440 MiB.
  That fits 7 GB RAM in theory but breaks the measured ~250 MB resident rule
  (a 288 MB context dropped `MemAvailable` by 300-360 MiB and lost end to end
  to page-cache eviction). The streaming design only needs 2-4 live contexts,
  so memory is not the main blocker; the 6 MiB read and 80-MatMul time are.

### 7.2 F16-activation `BW_FLOAT_BLOCK`: no-go

- **Mixed graph is allowed:** QNN is mixed precision per tensor; one context
  can hold A16 `UFIXED_POINT_16` input, a `Convert` to FP16, FP16 MatMul/FC
  with `SFIXED_POINT_8` block-32 weights, SwiGLU in FP16, then `Convert` back
  to `UFIXED_POINT_16` output. `HtpOpDefSupplement.html` lists Convert
  `UFIXED_POINT_16 -> FLOAT_16` and `FLOAT_16 -> UFIXED_POINT_16`, and
  FP16 MatMul/FC with `BW_FLOAT_BLOCK`. So the rest of the engine can stay
  A16. Stock `qnn-onnx-converter` 2.53 still cannot emit W4
  `BW_FLOAT_BLOCK`; this needs a converter fix or a hand-built QNN model.
- **Payload/read:** symmetric block-32 raw bytes = 1,572,864 weights +
  98,304 x 8 B metadata = **2,359,296 B** (26.4% less than W8 3,203,840 B).
  At 1.3 GB/s raw read over 8,113 expert loads is 14.7 s; if QNN pads the
  dense payload to a 3 MiB buffer it is 19.6 s, vs 20.0 s for the W8 dense
  payload. The measured W8 total 27.2 s = about 20 s read + 7.2 s setup/copy/
  exec. Keeping that 7.2 s gives a floor of **21.9 s** (raw 2.36 MB) or
  **26.8 s** (3 MiB padded). Even the raw case is already at the 21.8 s target
  before conversion and FP16 exec differences.
- **Convert cost:** per B64 call, A16->FP16 input and FP16->A16 output each
  read+write 64 x 2,048 x 2 B = 524,288 B, so 1,048,576 B/call. Over 10,930
  calls that is 11.5 GB on-chip, which is more bytes than the 0.845 MB x 8,113
  = 6.85 GB of storage read saved. On HTP on-chip at ~20 GB/s this is ~0.6 s,
  not the whole gain, but it adds two Convert op dispatches per call. If done
  on the host with a scalar loop it is similar to the measured ~1 ms/call
  prep (10.7 s over 40 blocks) and does eat the 5.3 s best-case read saving.
  Either way the 5.3 s raw-read saving is gone once the ~7.2 s fixed cost is
  kept; the 3 MiB case is already 5 s over target.

### 7.3 Recommendation

**Drop W4 for the 21.8 s target.** The A16 K-split fallback is far worse: a
6 MiB prepared blob per expert reads 39.3 s over 40 blocks at 1.3 GB/s before
the 80-FC execution, and the 80-MatMul graph adds an estimated 28-66 s of
execution. The F16 `BW_FLOAT_BLOCK` route is the only one close enough to
test: raw 2.36 MB removes about 5.3 s of read, but QNN's 8 B/block metadata,
likely 3 MiB buffer padding, ~7.2 s fixed setup, and 1.05 MB/call boundary
convert leave a floor of 21.9-26.8 s before convert, at or over the 21.8 s
target, and it needs a converter/model-build change first. Spend the next run
on the W8 path or on reducing engine read overhead, not on W4. The deciding
number is **39.3 s**: the 6 MiB per-expert blob read alone for the A16
K-split fallback over the 40-block sweep at 1.3 GB/s.
