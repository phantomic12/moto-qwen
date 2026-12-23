# Qwen4 block 1 ffn_hc_gate activation check

Date: 2026-12-23. This check follows the block 1/2 stage comparison
(`docs/qwen4-block1-2-stages.md`), where block 1 `ffn_hc_gate` at token 1 had
max abs error `9.34e-2` (relative error `6.1e-3`). The goal was to compare the
exact f32 activation handed to that matvec against llama.cpp, then compare the
q8_K activation bytes.

## What was dumped

- Blood (`blood/src/qwen4_stack.blood`, `Q4_STAGE_DIR` set, no maths change):
  - `l1_ffn_hc_gate_in.bin`: the 256 f32 values of `lo = silu(lo_inject * 0.25)`
    immediately before `quant_q8_k`.
  - `l1_ffn_hc_gate_q8k.bin`: the 292-byte q8_K block in llama.cpp
    `block_q8_K` layout (`f32 d`, 256 `int8 qs`, 16 `int16 bsums`).
- llama.cpp:
  - `cb(lo, "hc_lo", il)` added after `ggml_silu` in `qwen4exp.cpp`, so the
    callback dump includes the f32 activation (`t1_044_hc_lo-1.bin` matches the
    q8 dump input with max abs difference 0).
  - The Q4_K weights in this build are repacked (`GGML_CPU_REPACK=ON`, AVX2
    selects `tensor_traits<block_q4_K, 8, 8, GGML_TYPE_Q8_K>`). The matvec is
    therefore executed by the repack path, not the generic mul_mat path.
  - Dumped from `ggml/src/ggml-cpu/repack.cpp` in `forward_mul_mat` (after the
    `from_float` activation conversion and before the barrier): the exact f32
    `src1` row and the 292-byte `wdata` q8_K row for
    `blk.1.hc_ffn_up.weight`, one file per token.
  - Token 1 was verified against the llama stage manifest:
    `t1_044_hc_lo-1.bin` equals `llama_l1_ffn_hc_gate_t1_f32.bin` (max abs 0).

## Results, token 1

### 1. f32 vector before activation quantisation

| item | value |
| --- | --- |
| length | 256 vs 256 |
| max abs error | `0.00199627876` |
| relative error (max abs error / ref max abs) | `1.48848e-4` |
| max elementwise relative error | `8.0724e-2` |
| worst index | 170 |
| Blood value at index 170 | `3.325315` |
| llama.cpp value at index 170 | `3.32731128` |
| max ref abs | `13.4115286` |
| max Blood abs | `13.4111681` |

The f32 vectors already differ by `1.996e-3`, which is greater than the
`1e-5` stop threshold. Upstream of this matvec, `ffn_hc_norm` at token 1
already differs by `4.17232513e-5` (max abs, index 1812: Blood
`2.08189011`, llama.cpp `2.08184838`). Therefore the gate output error is
not caused by a different quantiser rule; by the requested rule, the cause
is upstream of the matvec. (Token 0 is the same: f32 max abs error
`4.83512878e-4`, relative `5.042e-5`.)

### 2. Quantised activation bytes

Both sides use q8_K blocks of size **256** (not q8_0 blocks of 32) for this
matvec.

| item | Blood | llama.cpp | delta |
| --- | --- | --- | --- |
| block scale `d` | `-0.105599746` | `-0.105602585` | `2.83867121e-6` |
| `d` bytes (hex) | `ae 44 d8 bd` | `2b 46 d8 bd` | offsets 0, 1 differ |
| `qs[170]` | `-31` | `-32` | one q8 step |
| `qs[170]` byte offset 174 | `0xe1` | `0xe0` | differs |
| `bsums[10]` | `-82` | `-83` | differs |
| `bsums[10]` byte offset 280 | `0xae` | `0xad` | differs |

Element-by-element q8 diff:

- total differing bytes: **4 / 292**
- `qs`: **1 / 256** differs, index 170 (`-31` vs `-32`); max q value diff 1
- `bsums`: **1 / 16** differs, group 10 (`-82` vs `-83`)
- `d`: bytes 0 and 1 differ

All other 288 bytes are identical. Token 0 also has f32 input difference
above `1e-5`; its q8 block differs only in the 2 scale bytes (0 qs values,
0 bsums differ).

### 3. Quantiser, amax and scale conversion

- llama.cpp actual path: `repack.cpp`, `PARAM_TYPE = GGML_TYPE_Q8_K`,
  `from_float = quantize_row_q8_K`, which calls `quantize_row_q8_K_ref`.
  With `ne11 = 1` (single token), `forward_mul_mat` takes the single-row
  `from_float` branch, not the 4-row interleaved `ggml_quantize_mat_q8_K_4x1`
  branch. Block size is `QK_K = 256`.
- Blood path: `bl.qwen4kern.quant_q8_k` then `bl.qwen4kern.matvec_q4k_q8`.
  Block size is 256.
- Both take amax over the same **256-element block**:
  - loop over all 256 values, `ax = abs(x[j])`, update only on strict
    `ax > amax`, keep the signed `max = x[j]` at the first maximum;
  - if `amax == 0`, emit zero block;
  - `iscale = -127.0f / max`;
  - for each value `v = nearest_int(iscale * x[j])`, clamp `v > 127` to 127
    (the negative side reaches `-127` from the signed max);
  - `d = 1 / iscale`;
  - `bsums` are sums of `qs` over 16-element groups.
  - `nearest_int` is the same magic-add method on both sides:
    add `12582912.0f`, extract the low mantissa bits and subtract `0x400000`.
- So the amax span, scale formula and rounding are the same; the 4 differing
  bytes are caused by the different f32 input row. The index 170 value sits at
  the q8 half-step boundary, so the small f32 difference flips its q8 value
  from `-31` to `-32`.

### 4. Quantised once or twice

- Blood `hc_mix`: `lo` is quantised **once** with `quant_q8_k` into
  `qd1/q81/bs1`, then a single `mv_q8k` uses that buffer for the
  `blk.$il.hc_ffn_up.weight` matvec. There is no second quantisation of `lo`.
  (The down/inject matvec uses a different input row `hc_norm` and the q8_0
  quantiser, which is a separate matvec.)
- llama.cpp: `lo` is `src1` of one `ggml_mul_mat` for `w_up`; the repack
  `forward_mul_mat` quantises that `src1` row once per op. There is no
  gate/up reuse for this hyper-connection projection.
- In the MoE FFN path (`run_ffn` in Blood), the input `xv` is also quantised
  once (`q8_r`) and reused for both expert gate and expert up, and for the
  shared expert gate and up.

## Conclusion

By the requested step-1 rule, the block 1 `ffn_hc_gate` matvec input f32
vectors already differ by `1.996e-3` (> `1e-5`), so the divergence is
upstream of the matvec. The quantiser itself is the same q8_K (256-block)
quantiser on both sides with the same amax/scale rule; only 4 of 292
activation bytes differ, and the row is quantised once on both sides.

## Files and commands

- `tools/qwen4_gate_quant_compare.py`: compares the Blood f32/q8_K dumps with
  the llama.cpp f32/q8_K dumps and the llama manifest `hc_lo` tensor.
- Blood dump command (inside the build container):
  `Q4_STAGE_DIR=/home/yoav/blood/qwen4-dump/blood_gate_q8 ./bin/qwen4_stack_stage SHARD1 SHARD2 LAYERS /home/yoav/blood/qwen4-dump/layers_noflash /tmp/unused 0`
- llama.cpp dump command:
  `Q4_LLAMA_Q8_DUMP_DIR=/home/yoav/blood/qwen4-dump/llama_gate_q8 qwen4_dump_block_stages SHARD1 /home/yoav/blood/qwen4-dump/blocks12_lo 9419 11`
- Comparison:
  `python3 qwen4_gate_quant_compare.py /home/yoav/blood/qwen4-dump/blood_gate_q8 /home/yoav/blood/qwen4-dump/llama_gate_q8 /home/yoav/blood/qwen4-dump/blocks12_lo 1`
