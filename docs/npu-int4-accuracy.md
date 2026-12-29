# Making a 4-bit expert payload accurate enough for the NPU MoE path

Date: 2026-12-29. PC only: no phone, no `:8090` server, no Fedora SSH, no
`blood/src` edit. Existing measured data from `docs/npu-accel.md`,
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
  rel_L2 **0.0835**. Payload **1,966,080 B/expert (1.97 MB, 5.00 bits/weight,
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
4 B per block for asymmetric (fp16 scale + 16-bit zero point). If QNN's block
encoding stores two float32 values per block, add 8 B/block: block-32
symmetric becomes 2,359,296 B (6.00 bits/weight, 73.6% of W8) and asymmetric
becomes 3,145,728 B (8.00 bits/weight, no win). Verify the SDK header before
choosing asymmetric.

Read effect if the engine stream stays read-bound: payload ratio 0.55-0.61 of
W8 means the read part falls by about 39-45%. The best engine run was 27.24 s
for 40 blocks against 21.81 s CPU at 1.3 GB/s. If it scaled only with payload,
1.77 MB would project about 15 s and 1.97 MB about 17 s; this is a projection,
not a measurement. Fixed per-block setup/context work does not shrink.

## 4. What the NPU needs that the current path does not have

Current proven path: one MatMul per tensor, one weight scale per row
(`--use_per_row_quantization`), INT16 activation with per-tensor scale/offset,
one context per block with a prepared weights blob.

1. **Per-group (block-32) weight scales along K are not in the converter
   path.** `STREAMING.md` 10b found the QNN encoding
   `QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK` (enum 11,
   `Qnn_BwFloatBlockEncoding_t`: bitwidth, blockSize[rank], floatScaleOffset),
   documented for Conv-style weights, min arch V69, 4-bit block sizes
   multiple of 8, form `[1,1,block,1]`. It is **not documented for MatMul /
   FullyConnected**, and `qnn-onnx-converter` has only per-tensor / per-channel
   / per-row flags. This is the single op/encoding to verify:
   - If `BW_FLOAT_BLOCK` works on MatMul on HTP v73, block-32 needs almost no
     graph change (same MatMul, extra scale metadata).
   - If it does not, block-32 must be emulated by splitting K into blocks:
     64 MatMuls + Add for gate/up (K=2048), 16 for down (K=512). Head
     blockwise work in `docs/npu-accel.md` 8.2 showed the multi-MatMul cost:
     block-32 head context was 780 MB and 127.5 ms vs 23 ms single, and each
     extra MatMul adds QNN per-block scale/weight overhead. For a small
     expert matrix the overhead is smaller in bytes but 64 MatMuls per expert
     call will cost fixed graph time and set back the throughput win. Block-64
     (32 MatMuls) or block-128 (16) is the fallback if block-32 MatMul is too
     slow, at the accuracy shown above.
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
