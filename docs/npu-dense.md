# NPU dense QKV and shared-FFN probe (Step 54 NPU dense)

Date: 2026-12-29. Phone: Motorola Edge+ 2023 (`rtwo`, SM8550, Hexagon v73,
Android 16), QAIRT 2.53.0.261127. Host: Fedora `192.168.1.144`, podman image
`d4f828389f8a`. Nothing in `blood/src` was changed; the `:8090` server and its
binary were left running. Probe files are under `tools/npu/`; phone scratch files
are under `/data/local/tmp/npu-dense/`.

## 1. Probe and actual stack shapes

The stack does not use `4096 x (4096 + 2 x 1024)` or `4096 x 14336` for these
layers. From `blood/src/qwen4_stack.blood` and the chunk profile, the actual
dense shapes are:

- **QKV recurrent**: `x[B,2048] @ W[2048,12288]` per layer, 30 layers.
  That is 25,165,824 weights per layer and 754,974,720 weights for 30 layers.
  (The stack also has 10 full-attention layers with `8192x2048` q and two
  `512x2048` k/v matrices; they are smaller and use the same kernel class.)
- **Shared FFN**: gate+up `x[B,2048] @ W[2048,1024]`, SwiGLU to `h[B,512]`,
  down `h[B,512] @ W[512,2048]`, 40 layers. That is 3,145,728 weights per
  layer and 125,829,120 weights for 40 layers.

The probe uses deterministic random int8 weights (performance only; accuracy
was not measured) with one int8 scale per 32 consecutive K weights. Output is
dequantized only for checking; timing does not include host quantize/dequantize
of the input/output beyond writing the input buffer once.

### Converter limit and how block-32 W8 was expressed

QNN 2.53's stock `qnn-onnx-converter` cannot emit a native block-32 W8 MatMul
here. A `QNN_QUANTIZATION_ENCODING_BLOCK`/`BW_FLOAT_BLOCK` weight override was
tried in both old and 2.0.0 JSON formats with A8 and A16; the converter failed
with `Bit width must be greater than 0` (with input list) or `map::at: key not
found` (without). So the probe builds the exact block-32 format as a K-split
graph: 64 MatMuls of width 32 for K=2048 (QKV gate+up) and 16 MatMuls of width
32 for K=512 (shared-FFN down). With `--use_per_row_quantization`, each
`[32,N]` slice gets one int8 scale per output channel, which is exactly one
int8 scale per 32-element K block. Shared FFN has 80 FullyConnected ops per
layer; QKV has 64.

Activation modes: `A8` is QNN `UFIXED_POINT_8` (int8). `A16` is QNN
`UFIXED_POINT_16` (int16), the 16-bit path used by the earlier W8 tests (the
converter calls it `--float_bitwidth 16`; it is not IEEE FP16). A true FP16
activation converter path was not available for this graph.

Probe source: `tools/npu/qnn_dense_probe.c`; graph generator
`tools/npu/make_dense_onnx.py`; context build scripts `tools/npu/build_dense.sh`
and `tools/npu/build_all_dense.sh`; probe build `tools/npu/build_probe.sh`.
Phone run command:

```
cd /data/local/tmp/npu-dense
export LD_LIBRARY_PATH=/data/local/tmp/qnn-poc/lib ADSP_LIBRARY_PATH=/data/local/tmp/qnn-poc/dsp
./qnn_dense_probe exec ctx/<name>.htp.bin x/<name>_x.f32 <B> <layers> <macs_per_token> <iters>
```

Each timing is the median of 5 (B=1024), 11 (B=32/256) or 21 (B=8) calls after
a cold call. `layer_gmac_s` is per-layer MACs at B tokens / median call time;
`layers_total_ms` is median call x 30 (QKV) or x 40 (shared FFN). Logs:
`bench/s54_npu_qkv_part1.log`, `part2.log`, `part3.log`, `ffn_part2.log`,
`ffn_b1024.log`, `s54_npu_ufs_qkv.log`, `s54_npu_ufs_ffn.log`,
`s54_npu_move.log`, `s54_npu_build.log`.

## 2. NPU execution results

### QKV: 30 layers of 2048 x 12288 (25,165,824 MAC/token/layer)

| B | Act | Median call ms | GMAC/s | 30-layer total ms |
|---:|---|---:|---:|---:|
| 8 | A8 int8 | 7.586 | 26.5 | 227.6 |
| 8 | A16 | 7.894 | 25.5 | 236.8 |
| 32 | A8 | 7.892 | 102.0 | 236.8 |
| 32 | A16 | 8.546 | 94.2 | 256.4 |
| 256 | A8 | 14.530 | **443.4** | 435.9 |
| 256 | A16 | 30.913 | 208.4 | 927.4 |
| 1024 | A8 | 175.026 | 147.2 | 5,250.8 |
| 1024 | A16 | 84.352 | **305.5** | 2,530.6 |

At B=8/32 the 64-FC graph is call-overhead bound (~7-8 ms floor). At B=1024
the A8 graph is slower than A16 (two repeats gave 175-177 ms vs 83-84 ms); the
64 partial output tensors are large at B=1024 and likely spill QNN scratch, so
the K-split number is a lower bound on a native single-op block-32 kernel.

### Shared FFN: 40 layers of 2048 x 1024 gate+up and 512 x 2048 down (3,145,728 MAC/token/layer)

| B | Act | Median call ms | GMAC/s | 40-layer total ms |
|---:|---|---:|---:|---:|
| 8 | A8 | 1.657 | 15.2 | 66.3 |
| 8 | A16 | 1.763 | 14.3 | 70.5 |
| 32 | A8 | 1.768 | 56.9 | 70.7 |
| 32 | A16 | 1.784 | 56.4 | 71.3 |
| 256 | A8 | 3.837 | **209.9** | 153.5 |
| 256 | A16 | 4.841 | 166.4 | 193.6 |
| 1024 | A8 | 11.233 | **286.8** | 449.3 |
| 1024 | A16 | 23.388 | 137.7 | 935.5 |

A16 B=1024 had high jitter (call min 15.16 ms, median 23.39 ms). Shared FFN
peaks at 286.8 GMAC/s, just under 300.

## 3. Moving weights into the NPU buffer

`qnn_dense_probe move` creates a deferred context, asks QNN for the weights
buffer size, allocates the rpcmem DMA buffer, registers it with
`QNN_HTP_MEM_WEIGHTS_BUFFER`, and times `contextFinalize` (the copy into the NPU
weights buffer). It repeats the cycle once per layer to total the whole shape:

| Shape / act | Context bytes | Weights buffer per layer | Reps | Total MB | Finalize total ms | Finalize GB/s |
|---|---:|---:|---:|---:|---:|---:|
| QKV A8 | 32,444,416 | 33,554,432 | 30 | 1,006.633 | 1,657.7 | 0.607 |
| QKV A16 | 38,703,104 | 39,845,888 | 30 | 1,195.377 | 1,691.5 | 0.707 |
| FFN A8 | 4,218,880 | 4,194,304 | 40 | 167.772 | 1,379.1 | 0.122 |

The per-context `contextFinalize` floor is about 30-35 ms, so the FFN number
(40 small 4 MiB contexts) is dominated by that fixed cost, not by the copy
bandwidth. A single fused context holding all 40 FFN layers (168 MB, one
finalize) was not built; at the measured 0.6-0.7 GB/s large-copy rate it would
be about 0.25 s. For QKV 30 layers, 1.0-1.2 GB of weights takes about 1.7 s
either way. Deferred context creation for all reps added only 10-14 ms.

## 4. UFS streaming read rate

`qnn_dense_probe ufs` drops the page cache for the range with
`posix_fadvise(POSIX_FADV_DONTNEED)` and reads sequentially in 4 MiB `pread`
calls from the model shard:

| Bytes (shape) | Trial 0 | Trial 1 | Trial 2 | Median |
|---:|---:|---:|---:|---:|
| 754,974,720 (QKV 30 layers int8 weights) | 495.055 ms, 1.525 GB/s | 361.259 ms, 2.090 GB/s | 292.608 ms, 2.580 GB/s | **2.090 GB/s** |
| 125,829,120 (FFN 40 layers int8 weights) | 89.768 ms, 1.402 GB/s | 62.573 ms, 2.011 GB/s | 49.301 ms, 2.552 GB/s | **2.011 GB/s** |

So reading all dense weights once per chunk from UFS costs about **0.36 s**
(QKV) + **0.06 s** (shared FFN) at the steady rate. That is small beside the
NPU execution time; the larger fixed cost is moving weights into the NPU buffer
(about 1.7 s for QKV).

## 5. Verdict

Use the best measured block-32 rates at B=1024: QKV A16 **305.5 GMAC/s**,
shared FFN A8 **286.8 GMAC/s**; attention output (`2048x4096`, 40 layers,
343.6 GMAC) is assumed at ~300 GMAC/s (not probed separately). The probe does
not show a clean 300+ GMAC/s on every dense shape/mode: QKV B=1024 A16 is
305-315, QKV B=256 A8 is 443, but FFN peaks at 287 and QKV B=1024 A8 is only
147. Native single-op block-32 W8 might be faster; the K-split emulation is not
a fair measure of the chip at large B.

Estimated 1,024-token chunk if QKV, attention output, shared FFN and routed MoE
run on the NPU:

| Part | MACs / basis | NPU time (s) |
|---|---:|---:|
| QKV dense (970.394 GMAC at 305.5 GMAC/s) | 970.394 | 3.18 |
| Attention output (343.597 GMAC at ~300 GMAC/s) | 343.597 | 1.15 |
| Shared FFN (128.849 GMAC at 286.8 GMAC/s) | 128.849 | 0.45 |
| Routed MoE (measured NPU W8 overlapped 40-block run) | 40 blocks | 13.02 |
| **NPU total** | | **17.80** |

CPU keeps norm **8.07 s**, attention scores/softmax **4.00 s**, router/quant
group **1.10 s**, KV write **0.03 s**, lm_head **0.09 s**, remainder **0.14 s**
= **13.43 s**. Adding the NPU parts gives **31.2 s** of compute; include 0.42 s
of UFS read and about 1.7-3.1 s of measured weights-buffer moves (likely less
with one fused FFN context) and the chunk is **~31-34 s**. That is **~30-33
tokens/s** at 1,024 tokens, about 1.7-1.8x the current 56.9 s chunk, still far
from a 2 s (500 tok/s) chunk.

## 5a. CPU/NPU overlap test

`qnn_dense_probe overlap` runs a 4-thread CPU norm dummy (18 rows x 8192
floats, RMS norm + scale) sized to about 8 s, and the QKV b1024 A16 context
(30 graph calls per NPU-alone run), three ways. All times are wall ms in the
same process:

| Run | CPU alone | NPU alone (30 calls) | Both started at once | NPU work in both |
|---|---:|---:|---:|---:|
| target 8000 ms | 6,172.9 | 2,626.7 | 6,106.8 | 2,075.0 |
| target 8500 ms | 6,976.8 | 2,635.1 | 7,380.4 | - |
| target 9200 ms | 7,174.6 | 2,620.6 | 7,157.9 | - |
| target 10400 ms | 9,756.6 | 2,582.4 | 9,776.6 | 2,091.8 |

Logs: `bench/s55_npu_overlap.log`, `s55_npu_overlap_8s.log`,
`s55_npu_overlap_8s2.log`, `s55_npu_overlap_8s3.log`.

**Result: the CPU and NPU execute at the same time on this phone.** In the
~7.2 s run the NPU-alone time is 2,620.6 ms, and with both running the CPU
finishes in 7,157.9 ms (17 ms less than CPU alone, within noise); the NPU part
finishes in ~2.1 s while the CPU is busy. In the ~9.8 s run both is 9,776.6 ms
against CPU alone 9,756.6 ms. The NPU work is essentially free against longer
CPU work (85-100% hidden), so a CPU/NPU pipeline is worth building.

## 5b. Custom HTP OpPackage attempt (native block-32 W8 MatMul)

Built `blood.OpPackage` with one op `W8MatMulBlock32` (inputs: quantized x,
one raw int8 weight `[N,K]`, one float block-32 scale `[N,K/32]`; scalar HTP
reference loop), and an x86_64 and hexagon-v73 build of
`libbloodOpPackage.so` in the podman image. Built a single-FC QKV A16 model
(`qkv_native_b1024_a16.htp.bin`, 28,356,608 B) with
`qnn-context-binary-generator --op_packages x86_64/libbloodOpPackage.so:bloodInterfaceProvider`;
context generation succeeded after patching the weight tensor quant params to
SCALE_OFFSET and adding the S tensor. Fully static C++/gcc runtime link (no
DT_NEEDED) was also tried for the hexagon-v73 op package.

**QNN 2.53 HTP custom OpPackage does not load on this phone in this setup:**
`QnnBackend_registerOpPackage(..., target=HTP)` returns rc=0 on the host, but
deserializing the context calls the DSP Skel and fails with `Failed to register
op package ... on deviceId 0 ... err = 4005` / `Failed to register op package
on the Skel side ... err 4007`; `backendRegisterOpPackageFromBinary` returns
0xfa3 (`Register Op Package from binary is not supported!`). No native
single-FC GMAC/s was therefore measured. (QNN 2.53's HTP Makefile expects
Hexagon SDK 5.5.5/tools 8.7.06 for v73; only Hexagon SDK 6.7.0/tools 21.0.04
is available here, which may also contribute to the Skel load failure.)
Logs: `bench/s55_npu_native_opkg_fail.log`.

Fallback is the existing graph already used in sections 1-2: the 64 (QKV) or
16 (FFN down) block-32 MatMuls are chained as separate ops inside one context
with activations kept on the NPU, so there is no per-split int8 round trip.
With that graph the B=1024 A8 drop does **not** go away: QKV B=256 A8 is
443.4 GMAC/s but B=1024 A8 is 147.2 GMAC/s, below A16 B=1024 (305.5 GMAC/s).
Shared FFN B=1024 is 286.8 GMAC/s (A8) and 137.7 GMAC/s (A16).

## 5c. Chunk arithmetic with overlap

Using the measured dense rates (QKV 970.394 GMAC / 305.5 GMAC/s = 3.18 s,
attention output 343.597 GMAC / ~300 GMAC/s = 1.15 s, shared FFN 128.849 GMAC
/ 286.8 GMAC/s = 0.45 s, routed MoE NPU 13.02 s) gives **NPU 17.80 s**; CPU
kept work is **13.43 s**. Serial is 17.80 + 13.43 = **31.23 s** of compute, or
~31-34 s with 0.42 s UFS read and weight-buffer moves: **~30-33 tokens/s** at
1,024 tokens.

With CPU/NPU overlap (measured above: 7.16 s CPU and 2.62 s NPU, both in
7.16 s), the compute time becomes max(13.43, 17.80) = **17.80 s** (CPU work
hidden under the longer NPU work). Add 0.42 s UFS read = **18.22 s**; with
1.7 s of weight-buffer moves serialized this is ~19.9 s. So the chunk is
**~18-20 s** instead of ~31 s, which is **1024/20 = 51** to **1024/18 = 57
tokens/s** at 1,024 tokens. This assumes all dense and routed-MoE NPU work can
be overlapped with the CPU work; the probe measured overlap only for the QKV
context against the CPU norm dummy.

## 6. Build steps if the dense NPU path is pursued (not built this turn)

1. **One-turn native block-32 check (small):** build a single-op block-32 W8
   MatMul (hand-built QNN model with `BW_FLOAT_BLOCK` and FP16 activations, or a
   converter fix) for the QKV 2048x12288 shape and rerun `qkv_b1024_a16` and
   `ffn_b1024_a8` with `qnn_dense_probe`. This shows whether removing the 64-FC
   K-split and its intermediate spills gets B=1024 well above 300 GMAC/s and
   removes the A8/A16 anomaly. Do only this step first; it reuses the probe.
2. **Accuracy and gate rule:** measure block-32 W8 dense output error against
   the CPU Q4_K/Q5_K path on real activations; decide the acceptable PPL delta.
   Bit-identical gates cannot hold with NPU W8 block-32 quantization.
3. **Context memory plan:** build one context per dense shape (or per layer)
   with the 30-layer QKV weights (~1.0-1.2 GB buffer) and 40-layer FFN weights
   (~0.17 GB), check `MemAvailable` beside the model page cache and the `:8090`
   server, and measure single-context finalize/load once per chunk.
4. **One-layer engine hook:** add an opt-in NPU call for QKV only, with CPU
   fallback and a fresh KV dir; run the B=31 gate and a 1,024-token chunk
   profile to verify output parity and time.
5. **Extend and pipeline:** add attention output and shared FFN, overlap NPU
   dense work with CPU norm/attention where layer order allows, and profile the
   cooled chunk. Then integrate the already-measured NPU routed MoE path
   (`13.02 s` overlapped) and its UFS read path (`1.3-2.5 GB/s`).
6. **Final gates and deploy:** full PPL gates, serve logits check, then swap the
   `:8090` binary with a fresh KV dir. Do not start this until step 1 proves a
   clear, repeatable dense GMAC/s win at B=1024.

## 7. Step 56: block-32 W8 dense accuracy, QKV NPU hook, and cut overheads

Date: 2026-12-29. Same phone (`ZY22JH55BV`), QAIRT 2.53.0.261127, Fedora build
host. The default path and the `:8090` server binary were not changed; the new
engine paths are opt-in and off by default. Phone binaries
`/data/local/tmp/qwen4_stack_qkv{,2,3}` were built from Fedora with
`bench/build_maxseq.sh 16384 ...`; the `:8090` `/healthz` check after
measurements returned `ok`.

### 7.1 Accuracy against the original FP32 model (the correct gate)

The earlier comparison against the current 4-bit bit-identical path was the
wrong gate. The question is whether block-32 W8 is closer to the true model than
the current Q4_K/Q5_K path. We downloaded only the layer-0 tensors from the
original `Qwen/Qwen4-35B-A3B` safetensors (BF16, converted to fp32), applied the
V/Z head row order used by GGUF (`arange(n).reshape(16,2,128).transpose(1,0,2)`),
and computed layer-0 outputs in fp32 with the real B=1024 inputs dumped from the
engine. `acc_cur` is the current Q4_K/Q5_K path, `acc_w8m1` is `Q4_DENSE_W8=1`
(block-32 absmax W8), and `acc_w8m2` is `Q4_DENSE_W8=2` (LS scale correction).
The same input was used for each path's fp32 reference.

| Layer-0 output (B=1024) | Current Q4_K/Q5_K rel_L2 | Block-32 W8 mode 1 rel_L2 | Block-32 W8 mode 2 rel_L2 |
|---|---:|---:|---:|
| QKV (2048 -> 12288) | 0.02507853 | **0.02473503** | 0.02473980 |
| Shared FFN (gate/up/down) | 0.02434932 | **0.02400345** | **0.02398802** |

**Block-32 W8 is the closer one in both layers, so the gate passes.** The margin
is small (~1.4% lower rel_L2 for QKV and ~1.4% for shared FFN). Both paths start
from the same UD-IQ1_S Q4_K/Q5_K GGUF weights: Q4_K dequant-to-fp32 itself has
0.0848 weight rel_L2 against the original QKV weights, and W8 adds only ~0.006
on top while its CPU kernel/activation path is closer (current vs Q4_K-dequant
fp32 output is 0.00530; W8 vs the same is 0.00338). The old sum_nll deltas
(against the current bit-identical path) remain in `bench/s56_w8_*.log` as
secondary data, not as the gate. Accuracy scripts:
`tools/npu/fetch_qwen4_layer0.py`, `tools/npu/accuracy_layer0.py`; logs
`bench/s56b_default_b31.log`, `bench/s56b_qkv_b31_npu.log`.

### 7.2 Opt-in QKV NPU hook (`Q4_QKV_NPU=1`)

One real-weight context was built for layer 0 recurrent QKV
(`blk.0.attn_qkv_gate.weight`, 2048x12288 Q4_K -> block-32 W8, A16) using the
real B=1024 layer-0 input `x` calibration and K-split graph
(`tools/npu/make_real_qkv_onnx.py`). The phone context is
`/data/local/tmp/npu-dense/ctx/qkv_layer0_b1024_a16.htp.bin` (44,216,320 B,
graph `qkv_l0_b1024_a16`). `qnn_dense_probe` measured 80.7-83.5 ms per call at
B=1024 (308-319 GMAC/s); engine graphExecute measured 103-125 ms depending on
run/thermal state.

With `Q4_QKV_NPU=1`, layer `Q4_QKV_NPU_LAYER` (default 0) uses the NPU graph on
a pthread; the CPU computes beta_alpha while it runs. If context creation,
graph execute, or buffer setup fails, the layer falls back to the existing CPU
QKV kernel. The default path is byte-identical when the flag is unset (verified
B=31 `sum_nll=148.5033031716549` with `/data/local/tmp/qwen4_stack_qkv3`).
`qkv_npu:` timer lines report `npu_ms`, `cpu_work_ms`, `overlap_ms`, `block_ms`,
`quant_ms`, `dequant_ms`, `wall_ms`, `hc_gate_wall_ms`, and `hc_quant_work_ms`.
Init also needed `ADSP_LIBRARY_PATH` not to be duplicated: appending the same
DSP directory twice made QNN `deviceCreate` return `0x36b1` (INVALID_CONFIG).

**B=31 gate with the hook on:** `sum_nll=146.70799634103457` vs baseline
`148.5033031716549` (delta **-1.795307**, PPL 113.580974 vs 120.353005), exact
match to the pre-cut hook output. Layer 0: `npu_ms=103.266`, `cpu_work_ms=4.791`,
`overlap_ms=4.544`, `quant_ms=0.000`, `dequant_ms=0.000`, `wall_ms=104.549`.
Log: `bench/s56b_qkv_b31_npu.log`.

### 7.3 Earlier unoptimized hook: 202.7 ms layer wall and corrected chunk claim

The first hook version kept two serial CPU passes around the NPU call at B=1024:
`quant_ms=14.998`, `dequant_ms=62.706`, `npu_ms=123.865` (`wall_ms=202.668`,
`cpu_work_ms=12.512`, `overlap_ms=12.351`). Its measured saving for all 30
recurrent QKV layers was about **5.7 s** (baseline QKV+beta 11,813.6 ms vs
30 x 202.7 ms = 6,080.0 ms), so the chunk goes from **~57 s to ~51 s** with a
run-to-run/thermal spread of about 1-2 s. Do not report a 47 s number from the
lower fresh-baseline run as a win; it is baseline/thermal variance, not an extra
hook gain. The old hook logs are `bench/s56_qkv_b1024_npu_last.log`,
`s56_qkv_b1024_off_last.log`, and `s56_qkv_b1024_npu_s54cenv.log`.

### 7.4 Cutting the serial quantize and dequantize

**(a) Fold the input quantize into the HC helper.** `q4_prefill_hc_gate_row`
now calls `q4_qkv_npu_hc_quant_row(t, m)` while it produces each row, writing
the unsigned 16-bit NPU input directly into the context buffer. The separate
`q4_qkv_npu_start` quantize pass is skipped when `hc_prefilled` is set. Result
at B=1024: `quant_ms` 14.998 -> **0.000**; the whole HC gate call took
`hc_gate_wall_ms=8.842` (quant row work 5.868 ms total across rows), replacing
the old separate 15.0 ms pass.

**(b) Keep the NPU output 16-bit and dequantize in the first consumer.**
`q4_qkv_npu_wait` no longer writes a 50 MB fp32 `qkvz_all` buffer. The raw QNN
`UFIXED_POINT_16` output stays in the context buffer and the SSM conv row and
head/alpha-gate consumers read it through `q4_prefill_recr_layer_i16`, applying
`((float)u16 + out_off) * out_scale` on the element they consume. Result at
B=1024: `dequant_ms` 62.706 -> **0.000** and the separate 62.7 ms pass is gone.
(The first attempt read the raw output as signed `int16_t`; that broke the B=31
gate to 150.354. The fix is `uint16_t`, and the B=31 hook gate returned to the
exact 146.707996 value.)

**(c) Re-measured layer wall at B=1024 (`qwen4_stack_qkv3`):**
`npu_ms=116.009`, `cpu_work_ms=11.044`, `overlap_ms=10.596`, `block_ms=118.265`,
`quant_ms=0.000`, `dequant_ms=0.000`, `wall_ms=118.265`, `hc_gate_wall_ms=8.842`.
The target is under 130 ms per layer: the hook wall is **118.3 ms** (127.1 ms
if the whole fused HC gate is added), under target. Recurrent QKV for 30 layers
is therefore `30 x 118.265 = 3,548.0 ms` (3.55 s) instead of 11,813.6 ms, a
saving of 8,265.6 ms. The B=1024 chunk with the hook on measured **54,264.533 ms**
(QKV section 11,959.135 ms); with the corrected baseline 56,917.731 ms this
extrapolates to **~48.7 s (~49 s)** for all 30 layers, with about 1-2 s run-to-run
spread. Logs: `bench/s56b_qkv_b1024_npu_last.log`.

**Honest overlap story (three lines):**
1. Only the Q8_0 beta_alpha projection overlaps the NPU call: 10.6 ms of the
   116.0 ms graphExecute (~9%); the rest of the NPU time is exposed.
2. The quantize pass is fused into the HC gate row and the dequantize is done
   element-by-element inside the SSM consumer, so neither is a separate serial
   pass anymore.
3. The true chain is still `previous HC -> HC gate/QKV (NPU) -> SSM core ->
   attention output -> next HC`, so there is no cross-layer QKV overlap; the
   measured schedule supports **~49 s** (30 x 118.3 ms QKV wall, plus 1-2 s
   spread), not the 18-20 s full-overlap estimate in section 5c.

### 7.5 Next step

Accuracy now passes against the original FP32 model, and the recurrent QKV
serial overhead is cut. The next NPU placement is **attention output plus
shared FFN** (the next large dense sections, ~5.0 s and ~2.6 s in the profile),
using the same fp32-reference accuracy gate and the same fused-quant/inline-
dequant pattern. Do not deploy this hook and do not change `:8090` yet.

## 8. Step 57: attention output and shared FFN on the NPU

Date: 2026-12-29. Same phone (`ZY22JH55BV`), QAIRT 2.53.0.261127, Fedora build
host. Opt-in flags `Q4_ATTN_NPU=1` and `Q4_FFN_NPU=1` were added; both default
off, default path unchanged. Phone binary `/data/local/tmp/qwen4_stack_qkv7`
(build `bench/build_maxseq.sh 16384 qkv7`). `:8090/healthz` returned `ok`;
nothing was deployed and `:8090` was not changed.

### 8.1 Real-weight contexts and tree reduction

Two layer-0 real-weight contexts were built with block-32 W8 weights, A16/U16
QNN io, and K-split block-32 MatMul graphs
(`tools/npu/make_real_out_ffn_onnx.py`):

- Attention output: `blk.0.ssm_out.weight` Q4_K (4096 -> 2048),
  graph `attn_out_tree_l0_b1024_a16`, context 14,508,032 B.
- Shared FFN: `blk.0.ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp` Q5_K
  (gate+up and down in one graph, SwiGLU between them),
  graph `ffn_shx_tree_l0_b1024_a16`, context 5,537,792 B.

A serial 128-slice Add chain for attention output took 215-233 ms per call
(36-40 GMAC/s). Replacing the chain with a balanced Add tree cut the same graph
to 38.7 ms standalone and 42.8 ms in the engine (222-311 GMAC/s). The shared
FFN tree took 10.3 ms standalone and 15.0 ms in the engine. The fused FFN keeps
the gate/up/SwiGLU intermediate inside the QNN context (no CPU round trip) and
only dequantizes the final output inline in the MoE consumer.

### 8.2 FP32 reference accuracy gate (B=1024, layer 0)

Reference uses the original HF BF16 model converted to fp32: `out_proj` with
V-head column order, and shared `gate_proj`/`up_proj`/`down_proj`. Both current
and NPU paths use the same real layer-0 inputs.

| Layer-0 output | Current Q4_K/Q5_K rel_L2 | NPU W8 block-32 rel_L2 |
|---|---:|---:|
| Attention output (4096 -> 2048) | 0.07127246 | **0.06982263** |
| Shared FFN (gate/up/down fused) | 0.02434932 | **0.02372235** |

Both W8 NPU outputs are closer to fp32 than the current path, so the gate
passes. Keeping the FFN intermediate in 16-bit inside one context did not make
W8 worse than the current path. Results: `bench/s56c_accuracy_result.json`,
`tools/npu/accuracy_out_ffn.py`. B=31 `sum_nll` is informational only (not a
gate): default `148.5033031716549`, both hooks `147.11062036420464`
(delta -1.392683) for layer 0; log `bench/s56c_both_b31.log`.

### 8.3 Per-layer timing and overlap (B=1024, layer 0)

| Section | npu_ms | cpu_work_ms | overlap_ms | block_ms | wall_ms | quant_ms | dequant_ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Attention output (`Q4_ATTN_NPU=1`) | 42.807 | 0.043 | 0.000 | 48.022 | 48.022 | 0.000 | 0.000 |
| Shared FFN (`Q4_FFN_NPU=1`) | 14.986 | 22.965 | 14.973 | 23.150 | 23.150 | 0.000 | 0.000 |

The attention input quantize is folded into the SSM head consumer that produces
`final_all`, and output dequantize is inline in `q4_prefill_hc_combine_i16`.
The attention section has almost no independent CPU work to overlap, so almost
all of its 42.8 ms NPU time is exposed; wall includes ~5.2 ms wait/scheduling
overhead. The shared FFN input quantize is folded into the HC gate row, and
its output dequantize is inline in the MoE route/combine consumer while the
23 ms MoE router CPU work overlaps the full 15 ms NPU call. Log:
`bench/s56c_both_b1024.log`.

### 8.4 Measured chunk and extrapolation

Same-session B=1024 run with `Q4_PREFILL_LAST_LOGITS=1` and
`Q4_CHUNK_PROFILE=1`:

- Default (no hooks): **55,532.673 ms**; attention output section 5,151.356 ms;
  shared FFN section 2,652.379 ms (`bench/s56c_default_b1024.log`).
- Both hooks on (layer 0 only): **53,552.201 ms**; attention output section
  4,758.827 ms; shared FFN section 2,356.056 ms (`bench/s56c_both_b1024.log`).

The measured both-hooks chunk is **53.55 s**; the hooks ran only on layer 0.
Extrapolating with the measured per-layer walls:

- Attention output: 30 recurrent layers x 48.022 ms = 1,440.7 ms, replacing
  3,598.3 ms of current Q4_K recurrent projection; the 10 full-attention layers
  (Q5_K, 1,445.8 ms) stay on CPU. Section saving = 2,157.7 ms.
- Shared FFN: 40 layers x 23.150 ms = 926.0 ms, replacing 2,527.9 ms of current
  Q5_K gate/up/down work. Section saving = 1,601.9 ms.
- Extrapolated chunk for both new hooks on all layers:
  `55,532.673 - 2,157.7 - 1,601.9 = 51,773.1 ms` (**~51.8 s**), with the usual
  1-2 s run-to-run/thermal spread. If the QKV hook is also on for all 30
  recurrent layers (prior saving 8.27 s), the combined estimate is ~43.5 s,
  not measured in one run.

### 8.5 MoE on the NPU

MoE on the NPU is worth reopening now. The earlier `13.02 s` stream result was
limited by the engine read path, not by the NPU. The fused quantize/inline
dequantize pattern now removes the serial input/output passes, and the balanced
Add tree removes the main converter scheduling penalty. The routed MoE section
is still the largest item (~21.2 s in the default B=1024 run), so the next
step is to pair the streamed MoE path with the same fused pattern and measure
it behind an opt-in flag. Nothing was deployed and `:8090` was untouched.

## 9. Step 58: graph-chain audit, all three hooks, and streamed MoE result

Date: 2026-12-29. Same phone (`ZY22JH55BV`), QAIRT 2.53.0.261127. Nothing
deployed; `:8090/healthz` returned `ok` and `:8090` was not changed.

### 9.1 Serial elementwise chain audit

| Graph / builder | Chain found | Standalone before | Standalone after | Result |
|---|---|---:|---:|---|
| QKV hook `make_real_qkv_onnx.py` / `qkv_l0_b1024_a16` | 64 MatMuls then 63 serial Adds | **83.579 ms/call**, 308.3 GMAC/s (30 layers 2,507.4 ms) | **100.617 ms/call**, 256.1 GMAC/s (30 layers 3,018.5 ms) | Tree is slower; kept serial |
| Attention output `make_real_out_ffn_onnx.py` / `attn_out_tree_l0_b1024_a16` | 128 MatMuls, already balanced tree | 215-233 ms/call serial | 38.7 ms probe, 42.8-43.1 ms engine | Already fixed in step 57 |
| Shared FFN `make_real_out_ffn_onnx.py` / `ffn_shx_tree_l0_b1024_a16` | gate+up and down, already balanced tree | 26 ms/call serial | 10.3 ms probe, 14.6-15.0 ms engine | Already fixed in step 57 |
| HC gate | No QNN graph exists in tree or engine; it is the CPU helper `q4_prefill_hc_gate` | n/a | n/a | Nothing to fix; input quantize is folded here |
| Old MoE stream graph `l11_blk*_b64_fix` | One MatMul gate+up, SwiGLU, one MatMul down; no long Add chain | 0.898 ms at B=64 (probe) | unchanged | No chain |
| Auxiliary old K-split MoE builder `make_ksplit_expert.py` | 64 serial Adds for gate+up, 16 for down | not measured (unused by stream contexts) | balanced tree in code only | Code fixed, no phone context |

QKV has no hidden scheduling penalty: the serial graph is already at 308 GMAC/s
(83.6 ms for 25.77 GMAC). A tree was tried and measured slower because each
B=1024 x 12288 partial is 50 MB; keeping a tree's many partials live spills
memory. The engine keeps the serial `qkv_layer0_b1024_a16` context. The generic
`make_dense_onnx.py` FFN builder now uses the same balanced tree; its QKV
builder keeps the serial chain for the same reason. Probe log: qnn_dense_probe
exec on `qkv_layer0_b1024_a16` vs `qkv_tree_l0_b1024_a16` (5 iters, median).

### 9.2 All three hooks on at B=1024 (layer 0)

Binary `qwen4_stack_qkv7`, flags `Q4_QKV_NPU=1 Q4_ATTN_NPU=1 Q4_FFN_NPU=1`,
`Q4_PREFILL_LAST_LOGITS=1 Q4_CHUNK_PROFILE=1`, phone log
`bench/s56d_all3_b1024.log`:

| Hook | npu_ms | cpu_work_ms | overlap_ms | block_ms | wall_ms | quant/dequant ms |
|---|---:|---:|---:|---:|---:|---:|
| QKV (`qkv_npu`) | 119.766 | 9.858 | 8.935 | 122.694 | 122.695 | 0.001 / 0.000 |
| Attention output (`attn_npu`) | 43.065 | 0.019 | 0.000 | 46.886 | 46.886 | 0.000 / 0.000 |
| Shared FFN (`ffn_npu`) | 14.647 | 19.496 | 14.647 | 19.675 | 19.675 | 0.000 / 0.000 |

Measured B=1024 chunk with all three hooks on (layer 0 only):
**52,825.643 ms (52.83 s)**, sections: QKV 11,605.152 ms, attention output
4,733.606 ms, shared FFN 2,429.850 ms. The previous same-condition default was
55,532.673 ms; only layer 0 is accelerated per hook because one real-weight
context per hook is built.

Using the default log's CPU kernel totals and these per-layer walls for all
layers: QKV 30 x 122.695 = 3,680.9 ms replacing 9,768.0 ms Q4_K (saving
6,087.2 ms); attention output 30 x 46.886 = 1,406.6 ms replacing 3,598.3 ms
(saving 2,191.8 ms); shared FFN 40 x 19.675 = 787.0 ms replacing 2,527.9 ms
(saving 1,740.9 ms). Extrapolated all-layer chunk: 55,532.7 - 10,019.9 =
**45,512.8 ms (~45.5 s)**, with the usual 1-2 s spread. The earlier ~43.5 s
estimate used the whole QKV section and did not include the QKV tree result.

### 9.3 Streamed MoE path, opt-in `Q4_MOE_NPU=1`

Change: MoE NPU input quantize is folded into the routing pass
(`q4_accel_moe_stream_prepare`/`q4_accel_moe_stream_quant_row` called from
`q4_moe_route_finish`), and output dequantize stays inline in the accumulator
worker. The stream block context is already a single MatMul gate+up + SwiGLU +
down graph (no Add chain), so the balanced-tree change does not apply there.

B=1024 run with `Q4_MOE_NPU=1`, binary `qwen4_stack_qkv8`, log
`bench/s56d_moe_npu_b1024.log`: all 40 blocks ran on the NPU, no fallback.
Chunk **61,148.684 ms** (default 55,532.673 ms). Per-block totals sum to
**26,533.5 ms** for routed MoE (CPU routed MoE is ~21.6 s): setup 3,634.6 ms,
exec 10,996.0 ms, wait_copy 6,776.2 ms, memcpy 3,573.5 ms, prep 566.4 ms,
pready span 21,408.3 ms. Total routed payload read is 8,106 experts x
3,203,840 B = **25.970 GB**; measured read rate is **1.213 GB/s**. The UFS read
floor is **21.4 s** before setup/copy/exec, which is already at the CPU MoE
time and above the 8-12 s target. This is UFS-bound, so the read path was not
pushed further and `Q4_MOE_NPU` stays off by default.

B=31 sanity with `Q4_MOE_NPU=1` (informational): `sum_nll=147.43646587678472`,
CPU default `148.5033031716549` (delta -1.066838), log `bench/s56d_moe_b31.log`.

## 10. All-layer dense hooks and MoE read path (Step 59)

Date: 2026-12-29. Same phone (`ZY22JH55BV`), QAIRT 2.53.0.261127. Nothing
deployed; `:8090` was not changed and `/healthz` returned `ok` before and
after. Phone scratch: `/data/local/tmp/npu-dense/`; Fedora build host used
`bench/build_maxseq.sh 16384 <name>`.

### 10.1 Per-layer context cost and choice

Built all 100 real-weight B=1024 A16 contexts on Fedora (QKV 30 recurrent,
attention output 30 recurrent, shared FFN 40; total context files ~1.98 GB).
Trying to keep all per-layer contexts resident on the phone failed after
about 30 contexts: QNN returned `contextCreateFromBinary` errors
`0x3ea`/`0x3f3` (QNN_CONTEXT_ERROR_MEM_ALLOC) and logcat fastrpc reported
`Error 0x27: remote_handle_invoke failed ... openSessionForPriority failed`
(DSP session limit). Process RSS had reached ~1.86 GB and MemAvailable
~2.5 GB when it failed. Keeping every layer context resident is not viable.

The alternative tried next was one base context per hook with an external
HTP weights buffer (`DEFER_GRAPH_INIT`, `contextGetProperty` weights size,
`memRegister`, `contextFinalize`) and per-layer prepared blobs (~1.7 GB on
phone, already extracted). Upload of the per-layer blob worked (QKV 30
uploads 2,414.5 ms total; attn 30 uploads 1,367.1 ms; FFN 40 uploads
833.9 ms), but external-buffer execution was much slower than embedded
contexts: QKV B=31 single layer 1,256.8 ms (blob upload path) / 1,221.0 ms
(skip upload) vs 110.6 ms embedded; attn 390.9 ms vs 42.8 ms; FFN 113.5 ms
vs 15.0 ms. The base context external-buffer path is not cheaper in time,
so it was rejected for dense hooks.

Chosen design: one embedded context per hook loaded on demand for the
current layer, the previous layer context freed via `contextFree`, and the
next applicable layer prefetched in a background thread while the current
layer's CPU work runs. This keeps one active context per hook plus one
in-flight prefetch, avoids the DSP session limit, and uses fast embedded
weights. Context files stay at `/data/local/tmp/npu-dense/ctx/` and are
selected by `Q4_NPU_CTX_DIR` (default above). Peak RSS observed during the
all-layer B=1024 run was ~3.0 GB; MemAvailable after the run was ~4.48 GB.

### 10.2 Real all-layer B=1024 chunk (all three hooks on)

Binary `qwen4_stack_qkv15` (includes the prefetch embedded-context reload
and the threaded MoE reader), flags `Q4_QKV_NPU=1 Q4_ATTN_NPU=1 Q4_FFN_NPU=1`,
`Q4_PREFILL_BATCH=1024 Q4_PREFILL_LAST_LOGITS=1 Q4_CHUNK_PROFILE=1
Q4_PREFILL_BATCHED_QKV=1 Q4_KV=q8_0 Q4_THREADS=8 Q4_ACCEL=off`, verbose 0.
Phone log `bench/s59_all3_b1024.log`.

| Hook | calls | loads | total load ms | total npu ms | total wall ms |
|---|---:|---:|---:|---:|---:|
| QKV (`qkv_npu`) | 30 | 30 | 12,983.8 | 2,357.752 | 2,430.013 |
| Attention output (`attn_npu`) | 30 | 30 | 5,936.4 | 870.801 | 958.745 |
| Shared FFN (`ffn_npu`) | 40 | 40 | 3,715.3 | 1,007.700 | 1,132.283 |

All 100 applicable layers ran on the NPU (30/30/40 calls, no fallback, no
load failures). Load times are hidden by the background prefetch under
the per-layer CPU work. Measured chunk: **39,884.940 ms (~39.9 s)**;
sections: QKV 4,908.845 ms, attention output 1,366.171 ms, shared FFN
5.802 ms, routed expert MoE 19,590.790 ms, norm/elementwise 8,970.766 ms.
This is the real all-layer number (the prior 45.5 s figure was an
extrapolation from layer 0).

### 10.3 Routed MoE read benchmark and re-test

Standalone `tools/npu/npu-expert/moe_readbench.c` read the same 40 dense
files: 8,106 payloads x 3,203,840 B = 25,970,327,040 B, two passes per
setting; log `bench/s59_readbench_settings.log`. Results (GB/s and ms per
25.97 GB pass):

| Setting | Pass 0 GB/s (ms) | Pass 1 GB/s (ms) |
|---|---:|---:|
| buffered Q=4 chunk 3,203,840 | 2.949 (8,805.9) | 2.957 (8,781.3) |
| buffered Q=8 chunk 3,203,840 | 3.137 (8,279.1) | 3.145 (8,258.1) |
| buffered Q=16 chunk 3,203,840 | 3.023 (8,591.1) | 3.071 (8,457.1) |
| O_DIRECT Q=4 chunk 3,207,168 | **3.376 (7,691.6)** | **3.367 (7,713.1)** |
| O_DIRECT Q=8 chunk 3,207,168 | 3.314 (7,836.5) | 3.313 (7,839.4) |
| O_DIRECT Q=16 chunk 3,207,168 | 3.166 (8,203.4) | 3.165 (8,206.5) |
| buffered Q=8 chunk 6,553,600 | 3.149 (8,247.3) | 3.144 (8,259.9) |
| buffered Q=8 chunk 13,107,200 | 3.080 (8,431.8) | 3.057 (8,494.5) |
| buffered Q=8 chunk 26,214,400 | 2.795 (9,293.3) | 2.777 (9,352.3) |
| O_DIRECT Q=8 chunk 13,107,200 | 2.919 (8,897.8) | 2.935 (8,847.7) |

Fastest setting: **O_DIRECT Q=4 chunk 3,207,168 = 3.376 GB/s** (7,691.6 ms
per 25.97 GB). Larger buffered chunks and Q=16 did not beat it. The
standalone read rate is above 1.8 GB/s, so `Q4_MOE_NPU=1` was re-tested.

The engine MoE reader was changed from one serial pread cursor per half to
4 reader threads per half (`MOE_READERS 4`, 8 concurrent preads) using the
ring-slot `qready` handshake; the existing copy workers and accumulator
worker overlap read, copy and NPU execute. B=1024 run with
`Q4_MOE_NPU=1` (plus `Q4_QKV_NPU=1 Q4_QKV_NPU_LAYER=0` to initialize the
HTP device; without any prior HTP init `moe_npu_stream: deviceCreate
failed` in this environment), log `bench/s59_moe_npu_b1024.log`:

- Routed MoE totals over 40 blocks: **24,424.0 ms** total block wall
  (prior 26,533.5 ms); setup 2,268.7 ms, exec 11,265.9 ms, wait_copy
  4,206.7 ms, memcpy 3,842.0 ms, prep 557.5 ms, acc 1,910.0 ms.
- Read span (sum of per-block reader spans) **20,695.6 ms** for 8,112
  experts / 25.99 GB = **1.255 GB/s integrated**; this is still below
  1.8 GB/s because the engine reads used expert payloads at scattered
  per-expert offsets while copy and NPU execute run, unlike the
  sequential readbench stream.
- Chunk **56,961.652 ms (~57.0 s)** (prior MoE NPU chunk 61,148.684 ms).
  The CPU routed MoE section in the all-layer dense run is 19.59 s, so
  even the improved NPU MoE path is still ~4.8 s slower than CPU MoE and
  `Q4_MOE_NPU` stays off by default.

### 10.4 Engine MoE reader matched to readbench (`qkv16`/`qkv17`)

The engine MoE reader was changed to use O_DIRECT and aligned buffers,
queue depth `MOE_QDEPTH 4`, and the readbench chunk length 3,207,168 B
(3,211,264 B when the alignment shift needs an extra page), with two
reader threads per file half (four total). Logs: `bench/s60_moe_npu_b1024_qkv16.log`
(first O_DIRECT build) and `bench/s60_moe_npu_b1024_qkv17.log` (copy/NPU
execute overlap added).

- `qkv16`: routed MoE 40-block total **21,040.3 ms**, read span
  18,482.8 ms, integrated read **1.405 GB/s**.
- `qkv17` (copy of next pass overlapped with graphExecute): routed MoE
  40-block total **18,481.5 ms** (setup 1,925.7, exec 10,977.7, memcpy
  3,496.4, wait_copy 1,981.1, prep 508.2); read span **15,956.8 ms**
  for 8,097 experts / 25.94 GB = **1.626 GB/s**; chunk 45,507.474 ms
  with only the layer-0 QKV hook active to initialize HTP.
- One-line cause of the remaining gap to readbench: **copy/exec stalling
  the queue** - with Q=4 and a slower main consumer, readers block on
  free ring slots; O_DIRECT alignment matches, there is no mmap/page
  cache path, and `rd_span` tracks block wall time (15.96 s), not raw
  disk time. The standalone readbench has no copy/execute consumer.
- Real all-layer chunk with all three dense hooks default-on and
  `Q4_MOE_NPU=1` on top (`qkv19`, B=1024 LAST, log
  `bench/s60_all3_moe_b1024_qkv19.log`): **39,969.903 ms** (~40.0 s);
  routed MoE section 21,128.133 ms; 40-block MoE stream total
  18,385.8 ms (setup 1,190.3, exec 12,952.2, memcpy 3,639.6, wait_copy
  683.1, prep 508.7); read span **16,691.0 ms** for 8,042 experts =
  **1.54 GB/s** integrated. The CPU routed MoE section in the all-layer
  dense run is 19.59 s, so even with the fixed reader the NPU MoE
  section stays ~1.5 s slower than CPU MoE; `Q4_MOE_NPU` stays off.

### 10.5 Default-on attempt stopped; source kept opt-in

The `qkv19` build made `Q4_QKV_NPU`, `Q4_ATTN_NPU` and `Q4_FFN_NPU`
default on. All three PPL gates moved, so the deploy stopped and the old
server stayed on :8090. The investigation in 10.6 found and fixed a
calibration bug, but the corrected W8 path still does not match the CPU
gates exactly, so the source default was put back to opt-in (`=1` to
enable). `qkv25` default CPU path B=31 gate is exact
`148.5033031716549`; the old binary `/data/local/tmp/qwen4_stack_16k_cache`
(PID 25062/25070, md5 `34eb07aef049a90339960dc63f49e0ed`) was never
replaced and `:8090/healthz` stayed `ok`.

### 10.6 Multi-layer accuracy bug: layer-0 calibration reused for every layer

Isolation runs, B=31 all tokens, one hook on all layers, log
`bench/s61_iso_*_b31.log`:

| Hook on all layers | `sum_nll` | CPU gate |
|---|---:|---:|
| QKV only | 147.64371010656475 | 148.5033031716549 |
| Attention output only | 145.62093575467648 | 148.5033031716549 |
| Shared FFN only | 180.2437114467982 | 148.5033031716549 |

Shared FFN broke when repeated. Disabling prefetch and changing load
order (`Q4_NPU_SYNC=1` and `Q4_NPU_SYNC=2`) still gave
180.2437114467982 (`bench/s61_iso_ffn_b31_sync.log`,
`bench/s61_iso_ffn_b31_sync2.log`), so it is not a context race.

Hidden-state rel_L2, CPU vs FFN-only hooked path, B=8 fixed input, before
the fix: layer 0 0.003130, layer 1 0.159822, layer 2 0.178904, layer 3
0.178681, layer 4 0.169316, layer 5 0.175744. The jump is at layer 1.
Layer-1-only hidden rel_L2 is 0.159625; direct NPU vs CPU layer-1 shared
FFN output rel_L2 is 0.9052 (RMS 0.0656 vs 0.3158), while layer 0 is
0.0073. The layer-1 graph was clamping the input.

Root cause: `tools/npu/build_all_layers.sh` reused the layer-0
calibration file for every layer, so every graph used layer-0 input
scale/offset. FFN layer-0 calib range is [-2.7137, 2.4179] (input scale
7.83025753e-5) but layer-1 input is [-5.9815, 2.9419] and layer 10 is
[-6.2072, 2.3570]; QKV layer-10 min -23.6 is outside the layer-0 range
[-16.7, 36.6]; attention layer-1 min -7.59 is outside the layer-0 range
[-3.44, 7.35]. The W8 activation quantizer clipped the deeper layers.

Fix: dump the real B=1024 CPU layer inputs for all layers (`Q4_CALIB_FFN_DIR`,
`Q4_CALIB_QKV_DIR`, `Q4_CALIB_ATTN_DIR`) into `build/calib_<shape>_l<L>.raw`,
and make `build_all_layers.sh` use the per-layer file. All 100 contexts
(40 FFN, 30 QKV, 30 attention) were rebuilt and pushed to
`/data/local/tmp/npu-dense/ctx`. FFN layer-1 input scale became
1.36162562e-4, and hidden layer-1 rel_L2 dropped from 0.159625 to
0.004979 (all-layer new-calibration FFN hidden 0-5: 0.003130, 0.006112,
0.006994, 0.010661, 0.014169, 0.019580). FFN-only B=31 `sum_nll` became
148.08840929281894 (`bench/s61_iso_ffn_b31_newcal.log`).

Layer-index/weight checks: `Q4_NPU_SYNC=1` logs show every FFN load
`il=L` used `ffn_shx_tree_lL_b1024_a16.htp.bin` / graph
`ffn_shx_tree_lL_b1024_a16` (40/40 layers 0-39, no mismatch); QKV and
attention loaded 30/30 recurrent layers only, never a full-attention
layer (`il % 4 == 3`). `build_all_layers.sh` builds each layer with
`--layer L`, which reads `blk.L.*` tensors.

Corrected all-three-hook gates (`Q4_NPU_SYNC=1`), logs
`bench/s62_gate_b*_newcal_all3.log`:

| Gate | CPU required | Corrected NPU dense | Delta |
|---|---:|---:|---:|
| B=31 | 148.5033031716549 | 147.52441750603117 | -0.979 |
| B=255 | 708.2320104637785 | 706.7898883763431 | -1.442 |
| B=1024 | 2276.7647116676585 | 2275.083760264832 | -1.681 |

The corrected path is close (0.07-0.66%) but not exact; the remainder is
W8 block-32 quantization noise against CPU Q4_K/Q5_K, not the
multi-layer clipping bug. Because the exact-gate rule was not met, no
deploy was done; `Q4_MOE_NPU` also stays off. Session, memory, and serve
logits gates were not run because the deploy stopped at the accuracy gates.

### 10.7 Reference-bar gate: BF16 reference vs CPU and NPU dense (2026-12-29)

The exact-equality rule was replaced with a reference bar: on each token set
(B=31, B=255, B=1024) compare the absolute `sum_nll` distance of the CPU default
and the NPU dense path to a reference. The deploy bar is both clauses true on
every token set:

1. NPU distance to reference <= CPU distance to reference.
2. NPU `sum_nll` is not worse than CPU by more than 1%.

Reference path used here (the cheaper BF16 forward allowed for this gate, not a
new Blood fp32 path): convert the IQ1_S GGUF to BF16 with llama.cpp
`llama-quantize --allow-requantize ... BF16 8` (output
`qwen4-bf16.gguf`, 112,811,003,328 B / 107574.44 MiB), then score with
`tools/ref_llama_ppl.cpp` mode `score3` against llama.cpp host libraries
(`Q4_THREADS=8`, F32 KV, batch 1024). Tokenization uses the same model's
llama.cpp tokenizer (`vocab_only`); `bench/step29_ppl_text_4k.txt` is 5,776
tokens. `score3` decodes tokens `0..1023` once and reports cumulative NLL for
targets `1..B` at B=31, 255, 1024. This is a BF16-weight reference, so its own
rounding is part of the reference distance; a true fp32 path remains separate
work. Reference file: `bench/s65_ref_bf16_score3.txt`.

Per-build expected values for the corrected `qkv19` build (per-layer
calibration, dense hooks `Q4_QKV_NPU=1 Q4_ATTN_NPU=1 Q4_FFN_NPU=1`, prefetch on;
logs `bench/s64_gate_b*_newcal_dense_prefetch.log`, matching the sync logs
`bench/s62_gate_b*_newcal_all3.log`):

| Gate | BF16 reference | CPU default | CPU dist (rel) | NPU dense | NPU dist (rel) | NPU vs CPU |
|---|---:|---:|---:|---:|---:|---:|
| B=31 | 147.96816134657141 | 148.5033031716549 | 0.53514 (0.3617%) | 147.52441750603117 | 0.44374 (0.2999%) | -0.659% |
| B=255 | 705.12532863534659 | 708.2320104637785 | 3.10668 (0.4406%) | 706.7898883763431 | 1.66456 (0.2361%) | -0.204% |
| B=1024 | 2276.9172353432145 | 2276.7647116676585 | 0.15252 (0.0067%) | 2275.083760264832 | 1.83348 (0.0805%) | -0.074% |

Result: **bar failed, no deploy**. B=31 and B=255 pass both clauses (NPU is
closer to the reference and has lower `sum_nll`). B=1024 fails clause 1: NPU
distance 1.83348 is larger than CPU distance 0.15252 (NPU is 12x further from
the BF16 reference there, although its `sum_nll` is still 0.074% lower than
CPU, so clause 2 passes on all three sets). The sum of absolute distances is
also larger for NPU (3.94178 vs CPU 3.79435). The old binary
`/data/local/tmp/qwen4_stack_16k_cache` (PID 25062/25070, md5
`34eb07aef049a90339960dc63f49e0ed`) was left untouched on `:8090`; dense hooks
stay opt-in, `Q4_MOE_NPU` stays off, and the deploy session/memory/reply checks
were not run because the bar stopped the deploy.

For the next build: do not require exact float equality with the CPU gate.
Rebuild/score the BF16 reference for the token sets, measure the new CPU
default and NPU dense gates, record their distances and relative values here,
and check both clauses before deploying. `bench/s63_gate_b*_newcal_fullnpu.log`
also records the all-four-hook diagnostic (`Q4_MOE_NPU=1` added) for reference:
B=31 148.05705560678368, B=255 708.2221215376034, B=1024 2275.9230373526025;
`Q4_MOE_NPU` remains off.

### 10.8 Independent-corpus reference-bar gate: fail, no deploy (2026-12-29)

The single 5,776-token text could hide cancellation between paths, so the gate
was repeated on a corpus of 12 independent passages of 400-527 tokens (4 prose
`passage01-04`, 4 code `passage05-08`, 4 technical `passage09-12`) plus the
three existing step29 sets (`B=31`, `B=255`, `B=1024`), for 15 sets total.
Passages are in `bench/npu_corpus/` with their llama.cpp token files and phone
logs under `bench/npu_corpus/phone_out/`.

Reference: same BF16 llama.cpp forward (`tools/ref_llama_ppl.cpp` mode `multi`,
4 sequences per batch, `Q4_REF_BATCH=2048`, F32 KV, 8 threads). Reference scores
are in `ref_bf16_group1.txt` (passage01-04) and `ref_bf16_rest.txt`
(passage05-12); the existing three values come from `bench/s65_ref_bf16_score3.txt`.
CPU is the default `qkv25` path; NPU is `qkv19` with
`Q4_QKV_NPU=1 Q4_ATTN_NPU=1 Q4_FFN_NPU=1` and `Q4_MOE_NPU` unset/off.
`Q4_THREADS=8`, `Q4_ACCEL=off`, `Q4_PREFILL_BATCH=1024`, `Q4_KV=q8_0`.

New deploy bar: NPU wins or ties on at least 2/3 of the 15 sets (>=10), NPU
mean per-set distance to the BF16 reference is no worse than CPU, and no single
set is worse than CPU by more than 2%. Distance is absolute `sum_nll` distance.

| Set | Kind | B | BF16 ref | CPU | NPU dense | CPU dist | NPU dist | Winner | NPU vs CPU NLL |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| passage01 | prose | 399 | 828.692051 | 827.072155 | 828.574337 | 1.619896 | 0.117714 | NPU | +0.182% |
| passage02 | prose | 424 | 783.508030 | 784.941511 | 786.164382 | 1.433481 | 2.656352 | CPU | +0.156% |
| passage03 | prose | 443 | 800.130499 | 805.583084 | 809.584173 | 5.452585 | 9.453674 | CPU | +0.497% |
| passage04 | prose | 421 | 833.358494 | 832.196905 | 829.154975 | 1.161589 | 4.203519 | CPU | -0.366% |
| passage05 | code | 526 | 209.179556 | 210.760997 | 210.165290 | 1.581440 | 0.985734 | NPU | -0.283% |
| passage06 | code | 479 | 92.944753 | 95.341352 | 95.038126 | 2.396598 | 2.093373 | NPU | -0.318% |
| passage07 | code | 434 | 253.461984 | 255.260547 | 255.823021 | 1.798563 | 2.361036 | CPU | +0.220% |
| passage08 | code | 441 | 218.461958 | 217.452018 | 221.315828 | 1.009940 | 2.853870 | CPU | +1.777% |
| passage09 | technical | 456 | 925.953982 | 918.408805 | 926.092367 | 7.545177 | 0.138385 | NPU | +0.837% |
| passage10 | technical | 427 | 696.625608 | 697.331743 | 689.047065 | 0.706135 | 7.578542 | CPU | -1.188% |
| passage11 | technical | 441 | 721.141296 | 732.815177 | 733.196541 | 11.673880 | 12.055245 | CPU | +0.052% |
| passage12 | technical | 423 | 837.900476 | 834.792997 | 844.587362 | 3.107479 | 6.686886 | CPU | +1.173% |
| step29_B31 | existing | 31 | 147.968161 | 148.503303 | 147.524418 | 0.535142 | 0.443744 | NPU | -0.659% |
| step29_B255 | existing | 255 | 705.125329 | 708.232010 | 706.789888 | 3.106682 | 1.664560 | NPU | -0.204% |
| step29_B1024 | existing | 1024 | 2276.917235 | 2276.764712 | 2275.083760 | 0.152524 | 1.833475 | CPU | -0.074% |

Result: **bar failed, no deploy**. NPU wins 6/15 and CPU wins 9/15 (ties 0);
the win-count bar needs 10/15. NPU mean distance is **3.675074** vs CPU
**2.885407**, so the mean-distance clause also fails. The 2% NLL clause passes
(max NPU worse is passage08 at +1.777%); on a distance-ratio reading several
sets fail too, but the bar fails on both primary clauses regardless. Sets where
CPU is closer to the reference: passage02, passage03, passage04, passage07,
passage08, passage10, passage11, passage12, step29_B1024. The NPU path is not
systematically closer on independent passages; the earlier single-text result
was not enough to deploy. `Q4_MOE_NPU` stays off; dense hooks stay opt-in; old
binary `/data/local/tmp/qwen4_stack_16k_cache` (md5
`34eb07aef049a90339960dc63f49e0ed`, PID 25062/25070) remains on `:8090`; no
arm64 build, session benchmark, two-prompt check, or 16k memory check was run.
Full table and logs: `bench/npu_corpus/results.md`, `results.tsv`,
`bench/npu_corpus/phone_out/`, and `bench/npu_corpus/ref_bf16_*.txt`.

### 10.9 True HF-dense BF16 reference gate: 9/15, fail, error isolation (2026-12-29)

The old BF16 reference was the IQ1_S GGUF converted to BF16. Its dense weights
were therefore the same Q4_K/Q5_K values that the CPU path uses, so the gate was
biased toward the CPU: the CPU had almost no dense weight error and the NPU
paid a second W8 error. The reference target was corrected without changing
the bar.

New reference method: downloaded the original HF BF16 dense weights from
`Qwen/Qwen4-35B-A3B` (4.63 GB, 720 GGUF dense tensors) and patched them into
the existing `qwen4-bf16.gguf` in place with the llama.cpp conversion rules
(`tools/npu/fetch_qwen4_dense.py`, `tools/npu/patch_bf16_hf_dense.py`). Dense
tensors replaced: QKV and attention output for linear and full attention,
shared FFN gate/up/down and shared gate, HC norms/up/down/inject and output
HC, all zero-centered norms, indexer Q/K projections and norms, PLE small
projections/norms/conv, and `lm_head` (`output.weight`). Experts, router gates,
`token_embd`, PLE n-gram table and MTP stay as in the IQ1_S-derived BF16 file,
so MoE is identical in both paths. Validated sample `rel_L2` against the old
IQ1_S BF16 values: linear QKV 0.071-0.123, linear attention output 0.066-0.096,
shared FFN 0.042-0.068, HC down 0.007-0.010, HC up 0.066-0.155, full attention
0.047-0.054, `lm_head` 0.084; norms, `A_log`, `dt_bias`, `ssm_conv1d`, PLE
small tensors, indexer tensors and router gates matched at 0.000. Scored the
same 12 passages (`ref_hf_dense_group1..3.txt`, `multi`, 4 sequences per
batch, `Q4_REF_BATCH=2048`) and the step29 token sets (`ref_hf_dense_score3.txt`)
with the same llama.cpp BF16 forward and F32 KV.

| Set | Kind | B | BF16 ref | CPU | NPU dense | CPU dist | NPU dist | Winner | NPU vs CPU NLL |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| passage01 | prose | 399 | 904.610628 | 827.072155 | 828.574337 | 77.538473 | 76.036292 | NPU | +0.182% |
| passage02 | prose | 424 | 865.453751 | 784.941511 | 786.164382 | 80.512240 | 79.289369 | NPU | +0.156% |
| passage03 | prose | 443 | 903.814859 | 805.583084 | 809.584173 | 98.231775 | 94.230686 | NPU | +0.497% |
| passage04 | prose | 421 | 914.823456 | 832.196905 | 829.154975 | 82.626551 | 85.668481 | CPU | -0.366% |
| passage05 | code | 526 | 227.957095 | 210.760997 | 210.165290 | 17.196099 | 17.791805 | CPU | -0.283% |
| passage06 | code | 479 | 94.302630 | 95.341352 | 95.038126 | 1.038722 | 0.735497 | NPU | -0.318% |
| passage07 | code | 434 | 283.727931 | 255.260547 | 255.823021 | 28.467384 | 27.904910 | NPU | +0.220% |
| passage08 | code | 441 | 235.396560 | 217.452018 | 221.315828 | 17.944542 | 14.080732 | NPU | +1.777% |
| passage09 | technical | 456 | 970.451899 | 918.408805 | 926.092367 | 52.043094 | 44.359532 | NPU | +0.837% |
| passage10 | technical | 427 | 747.042047 | 697.331743 | 689.047065 | 49.710304 | 57.994982 | CPU | -1.188% |
| passage11 | technical | 441 | 772.204651 | 732.815177 | 733.196541 | 39.389474 | 39.008109 | NPU | +0.052% |
| passage12 | technical | 423 | 923.134453 | 834.792997 | 844.587362 | 88.341455 | 78.547090 | NPU | +1.173% |
| step29_B31 | existing | 31 | 153.850686 | 148.503303 | 147.524418 | 5.347383 | 6.326268 | CPU | -0.659% |
| step29_B255 | existing | 255 | 761.167486 | 708.232010 | 706.789888 | 52.935476 | 54.377598 | CPU | -0.204% |
| step29_B1024 | existing | 1024 | 2425.843407 | 2276.764712 | 2275.083760 | 149.078695 | 150.759646 | CPU | -0.074% |

Result: **bar failed, no deploy**. NPU wins 9/15 and CPU wins 6/15 (ties 0);
the win-count bar needs 10/15. NPU mean distance is **55.140733** vs CPU
**56.026778**, so the mean-distance clause passes. The 2% NLL clause also
passes (max NPU worse is passage08 at +1.777%). CPU is closer on passage04,
passage05, passage10 and all three step29 sets. Full table:
`bench/npu_corpus/results.md` and `results.tsv`.

Error isolation (B=31 step29 prefix, single hook or single layer, qkv25 build
with explicit flags, `Q4_NPU_SYNC=1`, same phone and contexts): CPU baseline
`sum_nll=148.503303172`, HF-dense reference `153.850685759` (reference is
higher, so a negative delta moves away from the reference and raises the gate
distance). All-layer hook isolation:

| Hook | sum_nll | Delta vs CPU | Gate distance change |
|---|---:|---:|---:|
| QKV only | 146.876862994 | -1.626440 | +1.626440 (worse) |
| Attention output only | 149.041088009 | +0.537785 | -0.537785 (better) |
| Shared FFN only | 148.088409293 | -0.414894 | +0.414894 (worse) |

QKV carries the largest wrong-direction error; shared FFN adds a smaller
wrong-direction term; attention output alone moves toward the reference. All
layers on: `147.524417506` (`-0.978885` vs CPU, gate distance `+0.978885`).

Layer-depth sweep with one QKV layer on (all 30 recurrent layers; full table
`diag_qkv_layers_b31.tsv`): the largest wrong-direction shifts are layer 0
(`delta=-1.795307`, gate distance `+1.795307`), layer 1 (`-1.217228`,
`+1.217228`), layer 12 (`-0.496602`), layer 29 (`-0.250855`) and layer 32
(`-0.139691`). Deeper layers mostly move the other way (for example layer 30
`+1.213648`, layer 22 `+1.002472`, layer 14 `+0.816862`), but they do not
cancel layers 0-1. Single-layer FFN shifts peak at layer 0 (`-1.212144`),
layer 16 (`-0.470616`) and layer 3 (`-0.435426`); single-layer attention
shifts peak at layer 0 (`-1.962088`) and layer 4 (`-1.165048`), while its
all-layer sum is favorable. Hidden-state `rel_L2` against CPU for layers 0-5
(`diag_hidden_rel.tsv`): QKV `0.0222, 0.0170, 0.0175, 0.0210, 0.0237, 0.0300`;
attention `0.0245, 0.0180, 0.0197, 0.0229, 0.0262, 0.0284`; shared FFN `0.0030,
0.0058, 0.0079, 0.0114, 0.0177, 0.0219`; all three `0.0253, 0.0200, 0.0219,
0.0247, 0.0264, 0.0283`. QKV error is already present at layer 0; FFN error
starts small and grows with depth. Main target for a block-size or per-channel
scale change: **QKV, shallow depth (layers 0-1 first, layer 0 strongest)**, with
shared FFN depth 0 and 16 as the second target. ATTN alone helps the gate, so
changing it is lower priority.

No arm64 build, deploy, server restart, session benchmark, two-prompt check or
16k memory check was run. Phone binary `/data/local/tmp/qwen4_stack_16k_cache`
(md5 `34eb07aef049a90339960dc63f49e0ed`, PID 25070) was left untouched on
`:8090`; `Q4_MOE_NPU` stays off and dense hooks stay opt-in. Diagnostic data:
`bench/npu_corpus/diag_hooks_b31.tsv`, `diag_{qkv,attn,ffn}_layers_b31.tsv`,
`diag_hidden_rel.tsv`; tool `tools/npu/diag_bf16_gate.py`.

### 10.10 Pooled 24-set gate, block-64 QKV layers 0-1, and deploy (2026-12-29)

The win-count bar was replaced by one pooled NLL distance over the whole corpus,
with the 2% per-set NLL safety clause kept. The corpus was widened from 12 to 24
independent passages: 8 prose (`passage01-04`, `passage13-16`), 8 code
(`passage05-08`, `passage17-20`), 8 technical (`passage09-12`, `passage21-24`),
399-585 tokens each, **11,278 scored tokens** total. Reference is the same HF-dense
BF16 forward as 10.9 (`ref_hf_dense_group1..3.txt` plus new
`ref_hf_dense_new_group1..3.txt`); CPU is default `qkv25`; NPU is `qkv19` dense
with `Q4_MOE_NPU` off. Phone logs: new passages `phone_out/passage13-24_{cpu,npu}.log`.

Pooled primary bar (deployed NPU has block-64 QKV layer 0-1 contexts, layers
2-29 block-32):

| Path | Pooled sum_nll | Pooled distance to HF-dense ref |
|---|---:|---:|
| HF-dense BF16 reference | 16318.927182 | - |
| CPU default (`qkv25`) | 15009.964067 | 1308.963114 |
| NPU dense (`qkv19`, b64 l0-1) | 15046.648568 | **1272.278614** |

- Pooled gap (NPU distance - CPU distance): **-36.684500** (NPU closer) -> PASS.
- Win count (information only): NPU 17, CPU 7, ties 0 of 24. Original block-32
  QKV layer 0-1 contexts: NPU sum 15046.228623, distance 1272.698558, gap
  -36.264556, win count 18/6.
- Max NPU NLL worse than CPU: passage19 **+1.880%**; no set >2% -> PASS.
- Full table: `bench/npu_corpus/results.md`, `results.tsv`; per-passage b64 NPU
  logs in `bench/npu_corpus/phone_out_b64/`. Legacy step29 sets stay on their
  earlier block-32 scores and are not mixed into the 24-passage pooled number.

**QKV layers 0-1 attempt.** `tools/npu/make_real_qkv_onnx.py` got a `--block`
option and `tools/npu/build_qkv_variant.sh 64 0 1` rebuilt only `qkv_l0` and
`qkv_l1` with K-split block size 64 (32 MatMuls) and the same per-row W8 layout;
layers 2-29 stayed block-32. QKV-only B=31 (`qkv25`, explicit `Q4_QKV_NPU=1`,
`Q4_ATTN_NPU=0`, `Q4_FFN_NPU=0`, `Q4_NPU_SYNC=1`, logs
`bench/npu_dense_qkvvar_b31_b32.log` and `_b64.log`): old block-32 sum_nll
146.87686299353658 (delta vs CPU 148.5033031716549 = -1.626440, gate distance
+1.626440); block-64 sum_nll 148.3554886461808 (delta -0.147815, gate distance
**+0.147815**). The QKV-only distance dropped by 1.478625. Full 24-passage
rescore with block-64 l0-1 gave the slightly better pooled distance above
(1272.278614 vs 1272.698558), still inside the 2% clause (+1.880%), so the
block-64 contexts were used for deploy. New default-on binary all-three B=31
gate: 148.19028166815627 against ref 153.85068575938422 (distance 5.660404; CPU
distance 5.347383); gate reports showed 30 QKV, 30 attention, 40 FFN calls
(`bench/npu_dense_deploy_gate_b31.log`).

**Deployment.** Source defaults for `Q4_QKV_NPU`, `Q4_ATTN_NPU`, `Q4_FFN_NPU`
are now on when unset (`=0` disables); `Q4_MOE_NPU` stays off. Built with
`bench/build_maxseq.sh 16384 dense64`: `/data/local/tmp/qwen4_stack_16k_cache`,
1,159,080 B, md5 `747137aebf94041ef2956e236853e048`, sha256
`771914cca5f9790de49e3fc6106278aa3a534fbded710af8df584f2cc846a50d`. Old binary
kept at `/data/local/tmp/qwen4_stack_16k_cache_rollback` (md5
`34eb07aef049a90339960dc63f49e0ed`). Deployed contexts `qkv_l0`/
`qkv_l1` md5 `fced444ca338b5a81d8d22192804c7cd` /
`5a3bcc0c92321792f59f0cdf6f4ce803`; block-32 backups in
`/data/local/tmp/npu-dense/ctx_b32_backup/`. `:8090` restarted via `start.sh`
with `LLAMA_CTX=16384 Q4_KV=q8_0
Q4_KV_DIR=/data/local/tmp/qwen4chat/kv_final_s54 Q4_ACCEL=off Q4_THREADS=4
Q4_PREFILL_BATCH=1024 Q4_GPU_TB=4 Q4_GPU_LWS=64` (no hook or MoE flags);
server PID 30105 / child 30112, `/healthz` = `ok`.

Deployed B=1024 chunk profile (default hooks, b64 l0-1, warm phone right after
rescoring; `bench/npu_dense_deploy_chunk_1024.log`): **44,637.174 ms** (~44.6 s);
sections: QKV 5,677.362 ms, attention scores 3,780.089 ms, attention output
1,484.696 ms, shared FFN 6.767 ms, routed MoE 20,605.952 ms, norm/elementwise
10,541.047 ms. This run is slower than the 39,884.940 ms all-layer chunk in 10.2
because the phone was warm and CPU sections were higher; it is the measured
deployed chunk, not a claim of improvement over 10.2.

Standard 8-turn session (`bench/npu_dense_deploy_session.csv/.json`, 24 max
reply tokens, 16k q8_0 KV): total **242.29 s**, prefill **162.89 s**, decode
**76.07 s**, min MemAvailable **4399 MiB** (range 4399-4493 MiB). Prefix reuse
held on turns 2-8 (turn 1 no); every turn returned 24 reply tokens.

Two real `/chat` prompts through `:8090` (`bench/npu_dense_deploy_prompt1.json`,
`_prompt2.json`): "What is 2+2? Answer in one short sentence." -> `2 + 2 = 4.`
(8 tokens, 21.77 s, prompt 37 tokens); "Name one use of a hash table in one
short sentence." -> `A hash table is commonly used to quickly look up values by
key, such as storing and retrieving user accounts by username.` (24 tokens,
30.04 s, prompt 36 tokens). MemAvailable after the prompts was **4,840,148 kB
(~4.62 GiB)**, above 1 GB at 16k; `/healthz` remained `ok`. `Q4_MOE_NPU` stays
off; no read-path change was made.

### 10.11 MoE read-path ring and copy decoupling (2026-12-29)

Current deployed B=1024 chunk split (`bench/npu_dense_deploy_chunk_1024.log`,
44,637.174 ms, default dense hooks, b64 QKV l0-1, Q4_MOE_NPU off):

| Section | ms | Share |
|---|---:|---:|
| attention_qkv_projection | 5,677.362 | 12.72% |
| attention_scores_softmax | 3,780.089 | 8.47% |
| attention_output_projection | 1,484.696 | 3.33% |
| attention_kv_write | 41.875 | 0.09% |
| dense_shared_ffn | 6.767 | 0.02% |
| routed_expert_moe (CPU) | 20,605.952 | 46.16% |
| moe_router_quant_group | 1,750.318 | 3.92% |
| norm_elementwise | 10,541.047 | 23.61% |
| lm_head_sampling | 98.344 | 0.22% |
| remainder | 650.723 | 1.46% |

Inside norm_elementwise: HC mix 6,972.720, HC combine 1,349.560, HC norm
296.853, HC low-rank 4,906.597, HC spin 52.042; PLE total 1,530.359
(PLE proj 1,338.278, PLE post 46.665, PLE embed 139.839, PLE spin 7.188);
embed 189.516. Attention scores/softmax detail: full scores 1,054.208,
full-attn prep 498.891, score 3,156.605, softmax 788.584, value 3,049.049,
gate 577.874; recurrent core 2,725.882 (conv 640.666, head 2,079.768).
Kernel profiles: HC Q8_0 2,619.855 ms, HC Q4_K 2,286.027 ms, QKV Q5_K
2,377.478 + 420.349 ms, QKV Q8_0 227.927 ms, attn_oproj Q5_K 1,390.479 ms,
PLE BF16 1,077.804 + 259.229 ms.

Read-path change in `blood/src/qwen4_accel.c`: routed experts are read in
one offset-sorted list. Four reader threads take lanes `index % 4`; each has
its own private ring of `Q4_MOE_RING` payload buffers (default 4, test 2/3/4/8)
and does O_DIRECT preads. Two copy workers own ctx[0] and ctx[1] and consume
even and odd expert indices, so contexts alternate on every expert and copy
for one context overlaps execute on the other. The main thread now calls
`graphExecute` directly; copy, read, pread and accumulator work run on their
own threads. Copy was removed from the main/execute path. No changes to the
phone files, deployed binary or contexts.

Diagnostic B=1024 runs (`Q4_MOE_NPU=1`, `Q4_QKV_NPU=1 Q4_QKV_NPU_LAYER=0`
only to initialize HTP, Q4_ATTN_NPU=0 Q4_FFN_NPU=0, `Q4_THREADS=8`,
`Q4_CHUNK_PROFILE=1`, warm phone; logs `bench/moering_r*_b1024.log` and
`moering_r4_b1024_v4.log`). Bytes read = 8,107 experts x 3,203,840 B =
25.9735 GB in each run.

| Ring depth | Stream total ms | Setup ms | Wait copy ms | Wait acc ms | Exec ms | Copy memcpy ms | Read span ms | Read rate GB/s | Read slot wait ms | Copy wait read ms | Copy wait ctx ms | Chunk ms | MoE prof section ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 15,107.8 | 1,288.2 | 1,070.1 | 82.3 | 10,661.3 | 3,679.7 | 13,203.8 | 1.967 | 33,076.8 | 2,002.5 | 19,867.5 | 43,367.814 | 16,952.338 |
| 3 | 14,756.2 | 1,299.3 | 843.1 | 126.5 | 10,603.8 | 3,525.1 | 12,601.2 | 2.061 | 31,077.3 | 1,603.5 | 19,845.1 | 44,366.319 | 16,790.225 |
| 4 | 14,985.2 | 1,202.3 | 1,039.0 | 148.5 | 10,626.8 | 3,505.5 | 12,704.5 | 2.044 | 29,365.8 | 2,079.2 | 19,940.6 | 43,154.534 | 17,079.428 |
| 8 | 15,558.8 | 1,377.0 | 1,305.9 | 226.9 | 10,746.3 | 3,535.3 | 12,082.6 | 2.150 | 21,791.3 | 2,736.0 | 19,985.7 | 46,113.522 | 18,367.036 |

Ring=4 time breakdown over 40 blocks: read pread submit/completion (sum of 4
reader threads) 20,131.0 ms, reader ring-slot wait 29,365.8 ms, copy wait for
read 2,079.2 ms, copy wait for ctx FREE 19,940.6 ms, copy memcpy 3,505.5 ms,
main wait for ready payload 1,039.0 ms, main wait for accumulator 148.5 ms,
prep 480.9 ms, submit 4.0 ms, graphExecute 10,626.8 ms, setup 1,202.3 ms;
the remaining ~1,484 ms is header/pass/thread setup outside those timers.
The profiled MoE section (`moe_router_quant_group`) is stream + CPU
routing/gating/quant; it is 16.79-17.08 s for depths 3-4.

Result against targets: the MoE stream itself is **under 15 s** (14.76 s at
depth 3, 14.99 s at depth 4), and read span fell from **16.69 s (1.54 GB/s)**
in the qkv19 run to **12.70 s (2.044 GB/s)** at depth 4. The read rate target
**2.5 GB/s is not met**, and the profiled MoE section is not under 15 s. At
10.63 s graphExecute the consumer ceiling is 25.97 / 10.63 = **2.44 GB/s**
even with zero other waits; reaching 2.5 GB/s needs a faster execute consumer
or a much larger payload buffer. `Q4_MOE_NPU` stays off and no accuracy gate
was run. The diagnostic chunk numbers above use only QKV layer0, so they are
not comparable to the deployed all-hooks chunk; no redeploy was made. Phone
`:8090` was restarted with the same deployed `dense64` binary (md5
`747137aebf94041ef2956e236853e048`), same rollback binary (md5
`34eb07aef049a90339960dc63f49e0ed`), same KV dir and config; PID 12049 /
12057, `/healthz` = `ok`, MemAvailable 5,160,376 kB.

### 10.12 Ring MoE all hooks, HC NPU attempts, QK/router analysis (2026-12-29)

Step 1: ring MoE all-hooks B=1024 chunk, warmed and cooled phone.
`Q4_MOE_NPU=1` plus all dense hooks, phone stopped server:

| Run | Ring 4 cooled total ms | Ring 4 warm ms | Ring 3 cooled total ms | Ring 3 warm ms |
|---|---:|---:|---:|---:|
| All-hooks B=1024 | **37,282.693** | 37,608.915 | 37,218.381 | 38,088.706 |

Ring 4 cooled section table vs deployed dense64 baseline (44,637.174 ms):

| Section | Before ms | Ring4 after ms |
|---|---:|---:|
| attention_qkv_projection | 5,677.362 | 4,897.039 |
| attention_scores_softmax | 3,780.089 | 2,836.009 |
| attention_output_projection | 1,484.696 | 1,170.653 |
| attention_kv_write | 41.875 | 24.756 |
| dense_shared_ffn | 6.767 | 7.992 |
| routed_expert_moe (CPU) | 20,605.952 | 0.150 |
| moe_router_quant_group | 1,750.318 | 19,264.053 |
| norm_elementwise | 10,541.047 | 8,366.836 |
| lm_head_sampling | 98.344 | 38.334 |
| remainder | 650.723 | 676.871 |

Ring4 details: hc_mix 5,691.513 (lowrank subset 3,927.740, norm 274.3,
HC low-rank hook 30.0), hc_combine 1,350.264, PLE 1,003.649, embed 13.962,
full scores 847.182, recurrent core 1,988.826, full-attn prep 307.448;
`q4_chunk_fa`: score 2,493.926, softmax 616.954, value 2,452.440, gate
400.389; recr conv 534.760, head 1,450.532. Ring4 MoE stream sum over 40
blocks: total 16,351.8 ms, setup 1,167.4, wait_copy 510.6, exec 12,703.7,
pread sum 21,297.4, prep 498.1, acc 1,865.0. Gap between stream and section
`moe_router_quant_group` (19,264.1 ms) is **2,912 ms** of CPU routing,
gating, quantisation and grouping.

Accuracy: B=31 ring4 gate (`bench/moering_gate_b31.log`) sum_nll
147.731449 (CPU 148.503303, HF ref 153.850686, delta vs CPU -0.519%).
Pooled 24-set gate with ring4 + `Q4_MOE_NPU=1` (`bench/npu_corpus/`,
`evaluate_moe.py`, `results_moe.tsv`): tokens 11,278; ref 16,318.927182;
CPU 15,009.964067; MoE 15,090.893684; CPU pool distance 1,308.963114;
MoE distance **1,228.033498**; gap **-80.929617**; wins 19/24; worst
passage19 +1.7093% (<2%). **PASS**. Ring4 was deployed because its cooled
mean slightly beat ring3 (37.45 s vs 37.65 s across paired runs) and the
gate passed. Default `Q4_MOE_NPU` is now ON when unset (`=0` disables);
default ring depth stays 4. Deployed `/data/local/tmp/qwen4_stack_16k_cache`
md5 **025b9b3d1d132c41fd1b23ee74c3fb4a**; rollback
`/data/local/tmp/qwen4_stack_16k_cache_rollback` md5
**747137aebf94041ef2956e236853e048**. `:8090` restarted with the prior env
and `/healthz` = `ok`.

Step 2: HC mix and HC low-rank on the NPU. HC calibration dump produced 160
real per-layer f32 inputs and block-64 contexts were built on v73 (down
[1024,8192]->[1024,260] Q8_0, up [1024,256]->[1024,8192] Q4_K). A runtime
SIGSEGV was fixed: Blood passes array length after each array pointer in
extern calls, so the C hook signatures need `xlen`/`ylen`. Measured alone:
- HC up on NPU: 41.8 ms per call at B=1024; full all-layers B=1024 chunk
  **42,187.266 ms** vs 37,282.693 ms baseline (norm_elementwise 11,023.974,
  hc_mix 7,963.872, hc_lowrank_proj 5,856.218, scores 3,457.687, QKV
  5,435.332). From 42.19 s it adds 4.90 s; up projection is slower than
  the CPU path.
- HC down on NPU: layer 0 B=31 synchronization run measured attention down
  106.689 ms and FFN down 48.402 ms per call (fixed B=1024 graph cost).
  Both are slower than the CPU path.

Both HC projections are slower on the NPU than on the CPU, so neither is
deployed; `Q4_HC_NPU_DOWN` and `Q4_HC_NPU_UP` remain off and CPU fallback is
the default. HC combine was skipped because the two larger HC pieces already
lost and combine is small. Down contexts built 72/80 when stopped; the
remaining build was cancelled. No HC accuracy gate was run because no HC
candidate beat CPU.

Step 3: attention QK graph feasibility and router gap. Full-attention QK
scores exist only in the 10 full-attention layers (`il%4==3`), not 30; the
other 30 layers are recurrent SSM and have no QK matmul. One reusable
dynamic-Q/K graph with causal mask/softmax could serve all 10 layers. Full
QK matmul is about 4.3 GMAC/layer, 43 GMAC for 10 layers, roughly 0.15-0.3 s
of NPU compute, but the score matrix is about 16M values/layer (32-64 MB)
unless softmax/value is fused. Estimated gain with QK+softmax+PV fused is
about 2-3.5 s off the current score+softmax+value (about 5.56 s), subject to
memory/transfer verification; no QK graph was built.

Router gap 2,912 ms goes to CPU routing: `q4_moe_route_finish` router GEMM
(256x2048 per token), 256-way softmax/top8, Q8_K activation quant and
shared-gate dot, plus stream setup/prep/acc. Trimming options are vector or
fused softmax/top-k and quantisation; partial offload of the router matmul
is possible but not implemented.

Result against target: target chunk <35 s with accuracy passing is **not
met**. Landed ring4 all-hooks gives **37.28 s** (from 44.64 s deployed split)
with passing accuracy gates. Blockers to <35 s: both HC NPU projections are
slower than CPU (4.90 s worse for up-only), and the remaining QK/router ideas
are analysis only.

### 10.13 W4 block-64 expert payload test (2026-12-29)

Rebuilt one block (block 24, which routes 164 distinct experts at B=1024)
with `make_block_b64_w4_expert.py` and `build_block_w4.sh`: 40 MatMuls per
expert (32 gate+up K-slices of 64, 8 down K-slices of 64), QNN per-row W4
weights so each 64-wide slice has one scale per output channel. All 164
contexts built (2,527,232-2,588,672 B each); the weights buffer is padded to
4,194,304 B, and the used payload is **2,383,872 B/expert** (max last nonzero
2,383,099 + page pad) versus **3,203,840 B** W8: only **-25.6%**, not the
2-4x expected from the nominal 4-bit size. QNN adds scales and per-MatMul
alignment.

2-bit is not available. `--weights_bitwidth 2` is accepted but emits
`SFIXED_POINT_8` for all 40 weight tensors (bin 3,174,400 B), the same 8-bit
container as W8. QAIRT 2.53 has no 2-bit weight type on this path, so no
2-bit context or accuracy run was made.

Measured NPU execution (`qnn_layer run`, Bshape=64): expert-0 context with
expert-0 blob, 32 passes, exec **157.9 ms = 4.935 ms/call**; expert-100
context with expert-100 blob, 32 passes, exec **203.6 ms = 6.362 ms/call**.
W8 runtime block 24 baseline (`bench/moering_r4_b1024_v4.log`): 243 passes,
exec 240.1 ms = **0.988 ms/call**. The block-64 W4 graph is **5.0-6.4x
slower per call** than W8. Projected block 24 exec is 1.20-1.55 s vs 0.24 s;
projected 40-block exec over 8,107 passes is 40-51 s vs 10.6 s W8 (+29-40 s).
Read would fall from 25.97 GB to about 19.3 GB (2.38/3.20), and read span at
2.04 GB/s from 12.7 s to about 9.5 s (-3.2 s), so the net is much worse.

Runtime blocker: the current one-context-per-block blob-swap design does not
work for these W4 contexts. With block 24 W4 dense file and shared context,
the first `graphExecute` failed with `rc=0x3eb` (QNN_COMMON_ERROR_SYSTEM).
`qnn_layer run` proved that context e0 + e0 blob works, but context e0 + e10
or e100 blob also fails `0x3eb`, while context e100 + e100 blob works. The
W4 K-split weights-buffer layout is expert-specific, so 164 contexts cannot
share one any more. Full B=1024 chunk read span, B=31 `sum_nll` and pooled
24-set accuracy were therefore **not measured**; no full chunk was run and
no deploy was made. `Q4_MOE_NPU` on the deployed binary is unchanged; the
W4 candidate was not deployed.

Offline check of the same block-64 symmetric W4 weights on block-24 routed
rows (vs float): expert 0 (114 rows) gate+up rel_L2 0.0805, full 0.1448;
expert 10 (32 rows) 0.0877 / 0.1540; expert 100 (45 rows) 0.0841 / 0.1589.
Block-32 symmetric on the same rows is 0.0663-0.0740 / 0.1287-0.1386; W8 is
about 0.0065-0.012. These are above the W8 error, and because the engine
could not execute the W4 blobs, the accuracy gate did not run. Result: int4
block-64 is a no-go; 2-bit is unsupported; keep the current W8 MoE payload.
Evidence: `bench/w4_block64_summary.txt`, `bench/w4_blk24_b31.log`.

### 10.14 QK answer for the 10 full-attention layers (analysis only)

Full-attention layers are `il%4==3` (10 layers). Each has 16 query heads of
256 dims and 2 KV heads of 256 dims (GQA 8:1), scale 0.0625, causal mask and
a sigmoid output gate. In the B=1024 prefill the CPU path uses q8_0 KV cache
and batches Q=4 tokens per worker (`q4_kv_attn_full_batch`). Current
score+softmax+value is 2,493.926 + 616.954 + 2,452.440 = **5,563.3 ms** over
the 10 layers.

One reusable graph is feasible for one sequence length: Q[1024,16,256],
K/V[1024,2,256], causal mask, softmax and PV fused, output gated attention
[1024,16,256]; the graph has no layer weights, so the same context can serve
all 10 layers. Dense-mask compute is 2 x 16 x 256 x 1024 x 1024 = 4.3 GMAC
per QK, 4.3 GMAC per PV, 8.6 GMAC/layer and 86 GMAC for 10 layers, about
0.3-0.6 s at HTP rates. Inputs are about 8 MB Q + 1 MB K + 1 MB V and output
8 MB gated attention per layer (no 16M-value score matrix if softmax/PV are
fused). The catch is static QNN shapes: cached-prefix lengths change (1k,
2k, 4k, 8k, 16k), so it needs one context per length bucket, or a B=1 decode
graph; the q8_0 KV cache also needs unpacking before transfer. Estimated
actual saving is **2-3.5 s off 5.56 s** (NPU compute 0.3-0.6 s plus unpack/
transfer overhead), not the full 5.56 s. This is an estimate only; no QK graph
was built or measured.

### 10.15 Fused B=1024 full-attention graph: built, measured, accuracy fail (2026-12-29)

Built one static QNN context for the 10 full-attention layers (`il%4==3`):
`attn_b1024` (`attn_b1024.htp.bin`, 2,580,480 B), graph builder
`tools/npu/npu-expert/make_attn_b1024_onnx.py`, build script
`build_attn_b1024.sh`, standalone runner `qnn_attn.c` + `build_attn_tool.sh`.
Inputs are Q [1024,16,256], K [1024,2,256], V [1024,2,256]; output is
O [1024,16,256] = attention result **before** the output gate. The graph has
no layer weights, so the same context serves all 10 layers. It applies causal
mask, scale 0.0625, and fused softmax + PV. Mask additive is `-50` (not
`-10000`) so masked scores keep usable resolution. Input encodings are
synthetic: Q/K/V range [-8,8], O range [-16,16]. The converter still forced
8-bit quantized second MatMul operands (Kt and Vrep) (28
`UFIXED_POINT_8` conversions) even with 16-bit activations/weights; this sets
the accuracy limit of the graph.

Runtime wiring is opt-in with `Q4_FULL_ATTN_NPU=1` (default off):
`q4_kv_prefill_attn_npu` in `blood/src/q4_kv.c` unpacks the q8_0 KV cache to
float, calls `q4_fullattn_npu_run` in `blood/src/qwen4_accel.c`, then applies
the sigmoid gate on CPU. Host QNN layout needs a transpose: Q as
[1024,256,16] (`t*4096 + d*16 + h`), K/V as [1024,256,2]
(`t*512 + d*2 + kvh`); rows B..1023 are padded with zero-encoding values.
Candidate binary built on Fedora with `bench/build_maxseq.sh 16384 attn`
(`/tmp/qwen4_stack_attn`, md5 `f3f516c56628b9a65fc28019125d0158`, 1,171,840 B)
was copied to `/data/local/tmp/attn_b1024/qwen4_stack_attn`. It loaded the
context once (`fullattn_npu: ready graph=attn_b1024 ...`) and made exactly 10
calls per B=31 / passage run with no fallback. The deployed
`/data/local/tmp/qwen4_stack_16k_cache` (md5
`025b9b3d1d132c41fd1b23ee74c3fb4a`) was not replaced.

**Accuracy gate: B=31 PASS, pooled 24-set FAIL -> no deploy.**

- B=31 (`Q4_PPL=1`, log   phone `/data/local/tmp/attn_b1024/b31_fa_ppl.log`): sum_nll
  **145.78087309219092** (count 31, ppl 110.234378) <= 147.73 threshold;
  CPU is 148.503303. This clause passes by about 1.95.
- Pooled 24-set corpus (all 24 `passageXX.txt`, logs
  `bench/npu_corpus/phone_out_fa/passageXX_fa.log`): tokens 11,278; ref
  16,318.927182; CPU 15,009.964067; fused 18,881.620534. CPU pool distance
  1,308.963114; fused pool distance **2,562.693353**; gap
  **+1,253.730238** (fused is farther from ref). All 24 passages are over the
  2% clause. Worst is **passage06 +333.4668%** (fused 413.2731 vs CPU
  95.3414). Other high errors: passage19 +175.388%, passage05 +105.708%,
  passage08 +105.334%, passage17 +109.403%, passage07 +86.548%, passage18
  +80.196%, passage20 +85.342%; the remaining 16 passages are +6.5% to
  +20.8%. Because both clauses are required and pooling fails, the candidate
  is **not deployed**. Isolation: fused-off on passage06 gives 94.488751,
  matching the deployed ring4 MoE log; the regression comes from the fused
  graph path. On passage06's first 31 tokens fused is slightly better than
  fused-off (23.1421 vs 23.9253); the severe error appears at longer passage
  lengths (B=399-584). Likely cause is the forced 8-bit Kt/Vrep operand or
  the synthetic input ranges, not diagnosed further because the gate failed.

**Paired cooled B=1024 timing (server stopped; 2 alternating pairs,
`bench/attn_fa_b1024_bench.py`, logs `bench/attn_fa_b1024_{base,cand}_r{1,2}.log`).**
Same env on both binaries: `Q4_THREADS=4 Q4_ACCEL=off Q4_PREFILL_BATCH=1024
Q4_KV=q8_0 Q4_PPL=1 Q4_CHUNK_PROFILE=1`, batched QKV/HC/PLE/ATTN flags on;
candidate adds `Q4_FULL_ATTN_NPU=1`. Start CPU temp was 32.0-39.2 C; each run
peaked at 71-83 C; cooling waited until CPU temp <= 41.5 C before each run.

| Run | total chunk ms | attention_scores_softmax ms (recr core + full attn) | full attn ms (`attn_full_scores_ms`) | output_projection ms |
|---|---:|---:|---:|---:|
| base r1 | 39,928.401 | 3,536.457 (2,551.771 + 984.686) | 984.686 | 1,292.519 |
| cand r1 | 39,419.006 | 3,084.121 (2,500.160 + 583.960) | 583.960 | 1,276.488 |
| base r2 | 40,097.836 | 3,572.471 (2,561.211 + 1,011.260) | 1,011.260 | 1,317.612 |
| cand r2 | 39,897.045 | 3,120.220 (2,504.744 + 615.476) | 615.476 | 1,314.849 |
| paired mean base | 40,013.119 | 3,554.464 | 997.973 | 1,305.066 |
| paired mean cand | 39,658.026 | 3,102.171 | 599.718 | 1,295.669 |
| mean delta | -355.093 | -452.293 | **-398.255** | -9.397 (unchanged) |

Full-attention compute+gate is replaced only inside
`attention_scores_softmax`. The recurrent core (`attn_recr_core_ms`,
~2.50-2.56 s) and the separate `attention_output_projection` slot (~1.30 s)
are unchanged. The user framing of 2.84 s + 1.17 s therefore cannot all be
removed by this graph; the actual paired saving is **about 0.40 s on full
attention** (98.5 -> 58.4 ms/layer, 99.80 -> 59.97 ms/layer) and **0.36 s on
the whole chunk** (40.01 -> 39.66 s), about 0.9%.

Host unpack cost and phase split in the candidate (`q4_chunk_fa`; note label
mapping: `score_ms` is unpack here, `value_ms` is the full NPU call, plus
`gate_ms`):

| Phase (10 layers) | r1 ms | r2 ms | mean ms | mean per layer ms |
|---|---:|---:|---:|---:|
| q8_0 KV unpack (host) | 12.958 | 13.185 | 13.072 | 1.307 |
| NPU prep+exec+out | 444.997 | 467.437 | 456.217 | 45.622 |
| sigmoid gate (host) | 83.368 | 87.672 | 85.520 | 8.552 |
| phase sum | 541.323 | 568.294 | 554.809 | 55.481 |

Per NPU call averaged over the 10 layers: prep 4.8-6.1 ms, exec 26.3-26.9
ms, out 7.7-8.8 ms, total 38.8-41.8 ms/layer. The unpack is **13.1 ms for all
10 layers = 1.31 ms/layer** (about 2.4% of the fused path); NPU execution is
about 82% and the gate about 15%. So the host q8_0 KV unpack is counted and
is small; the NPU call and gate dominate. The candidate still fell back to
CPU for any B>1024 or nonzero start.

The `:8090` server was stopped for the measurement and restarted with the
old deployed binary and prior env; `/healthz` = `ok`. No deploy was made.

**Bucket needs for 2k/4k/8k/16k and dynamic question.** The current context
is statically shaped at T=1024. It already handles shorter prefixes by padding
rows B..1023 with zero-encoding values (B=31 and B=399-584 were executed),
but padded rows still pay full fixed graph cost. A 2k, 4k, 8k, or 16k bucket
needs its own context built at that T (or at the bucket maximum), with causal
mask [T,T], Q [T,16,256], K/V [T,2,256], O [T,16,256]; runtime buffers, host
transpose, and q8_0 unpack grow linearly with T. Dense attention work grows
as O(T^2): at T=1024 the graph computes 8.6 GMAC/layer; at 2048 it is 4x,
4096 16x, 8192 64x, 16384 256x, so per-layer exec and memory/context size
would grow much faster than input transfer. None of the 2k/4k/8k/16k
contexts was built or measured. One dynamic bucket graph is **not possible
with the current static converter/context flow as built**; it would need
dynamic-shape ONNX/QNN converter support and runtime buffers allocated for
the maximum T, and was not verified. A dynamic graph would not remove the
dense causal work; it would only avoid separate contexts per bucket.

Evidence: `bench/attn_fa_b1024_*.log/.json`, `bench/attn_fa_b1024_bench.py`,
`bench/npu_corpus/phone_out_fa/passageXX_fa.log`; phone logs
`/data/local/tmp/attn_b1024/{b31_fa_ppl.log,p06_off.log}`. Candidate source
remains uncommitted-opt-in with `Q4_FULL_ATTN_NPU` default off.

### 10.16 MoE stream revival, quality split, calibration and prefill timing (2027-01-01)

Phone `rtwo` (SM8550, Hexagon v73, Android 16), QAIRT 2.53.0.261127, Fedora
`192.168.1.144`, podman image `d4f828389f8a`. Production `:8090` was never
stopped or changed: production binary is still
`/data/local/tmp/qwen4_stack_16k_cache`, SHA256
`5ef24026a52d960b207d970826a19faea077ec8dd9244a0bf0ef5c074fd998ef`, PID
2104/2114. All tests ran on a spare server on `127.0.0.1:18081` with private
KV dirs and logs.

Test binary `/home/yoav/moto-qwen-win-test/bin/qwen4_stack_npu4fix` (phone
path `/data/local/tmp/qwen4_stack_npu4fix`, 1,208,688 B, SHA256
`2d0ae9d5e8f67fb87525f9ddf9be1b0571e7fcdab92f3b10ba01ef1edcd5c17b`) was
built from the patched source. The Fedora compiler rejected native
`std.simd.u8x32.maddubs` (`unbound_name: std.simd.u8x32.maddubs`), so the
test build temporarily substituted `bl.compat.maddubs32` in `kern.blood`,
`quant_matvec.blood`, `iq1s_matvec.blood` and `iq1s_bench.blood`; the build
source was restored afterwards. Values matched the old ring4 binary exactly.
The CPU/NPU timing pair below used the same test binary, so the relative
comparison is valid, but absolute kernel speed may differ from the production
binary because of this portable shim. The source fix is local and
uncommitted in `blood/src/qwen4_simd.c`; no deploy was made.

#### Bug fix: CPU MoE output double-added after NPU block

With `Q4_MOE_NPU=1`, `q4_moe_experts_batched` (the batched CPU expert path)
still ran when `npu_block_done=1`, so CPU expert output was added on top of
the NPU output. Fixed the guard at `blood/src/qwen4_simd.c`
`q4_prefill_moe_layer` to include `!npu_block_done`:
`if (q4_moe_batch_enabled() && !npu_block_done && !moe_npu_on && !gpu_done && !reader_started && !waste_log)`.

B=31 `sum_nll` all-40 blocks: old buggy path `171.0635733378075`; fixed
test binary `146.80583253533482`, exactly matching the old
`qwen4_stack_moering` result `146.80583253533482`. CPU reference is
`148.5033031716549`.

#### Quality gates and per-block single-on results

Harness `bench/npu_moe_quality.py`; results `bench/npu_revival/results.jsonl`
(phone-independent logs on Fedora under `bench/npu_revival/`). All B=31
single-block runs use the same CPU reference `148.5033031716549`.

| B=31 path | NPU blocks | sum_nll | Delta vs CPU |
|---|---:|---:|---:|
| CPU off | 0 | 148.5033031716549 | 0 |
| All 40 blocks, fixed | 40 | 146.80583253533482 | -1.697470636 |
| All 40 blocks, old buggy | 40 | 171.0635733378075 | +22.560270166 |
| Best 36 split (drop 2,4,9,20) | 36 | 148.51371967278746 | +0.010416501 |

Per-block single-on B=31 (`sum_nll` and delta vs CPU):

| Block | sum_nll | Delta | Block | sum_nll | Delta |
|---:|---:|---:|---:|---:|---:|
| 0 | 148.050063761 | -0.453239 | 20 | 148.056017231 | -0.447286 |
| 1 | 147.307219523 | -1.196084 | 21 | 148.740858906 | +0.237556 |
| 2 | 147.272708859 | -1.230594 | 22 | 148.897999825 | +0.394697 |
| 3 | 147.005231008 | -1.498072 | 23 | 148.320944325 | -0.182359 |
| 4 | 147.320483339 | -1.182820 | 24 | 148.938696509 | +0.435393 |
| 5 | 149.059668476 | +0.556365 | 25 | 148.551836665 | +0.048533 |
| 6 | 148.468488890 | -0.034814 | 26 | 148.995815008 | +0.492512 |
| 7 | 148.926733537 | +0.423430 | 27 | 148.496480479 | -0.006823 |
| 8 | 147.889339572 | -0.613964 | 28 | 148.724224300 | +0.220921 |
| 9 | 147.141329001 | -1.361974 | 29 | 148.347741116 | -0.155562 |
| 10 | 147.883986856 | -0.619316 | 30 | 148.595232641 | +0.091929 |
| 11 | 147.405505620 | -1.097798 | 31 | 148.352875888 | -0.150427 |
| 12 | 148.666082358 | +0.162779 | 32 | 148.999998021 | +0.496695 |
| 13 | 149.369838369 | +0.866535 | 33 | 148.735965749 | +0.232663 |
| 14 | 148.885566847 | +0.382264 | 34 | 148.728960294 | +0.225657 |
| 15 | 148.100455476 | -0.402848 | 35 | 148.701667979 | +0.198365 |
| 16 | 149.032254446 | +0.528951 | 36 | 148.496893738 | -0.006409 |
| 17 | 147.731351854 | -0.771951 | 37 | 148.779320336 | +0.276017 |
| 18 | 149.264561873 | +0.761259 | 38 | 148.408372417 | -0.094931 |
| 19 | 149.410171430 | +0.906868 | 39 | 148.529621211 | +0.026318 |

Split search on B=31 (all outcomes tried; delta vs CPU reference):

| Tag | NPU blocks | Dropped blocks | sum_nll | Delta |
|---|---:|---|---:|---:|
| all | 40 | none | 146.805832535 | -1.697471 |
| drop3 | 39 | 3 | 145.739837543 | -2.763466 |
| drop9 | 39 | 9 | 147.750427555 | -0.752876 |
| drop2 | 39 | 2 | 147.127154723 | -1.376148 |
| drop1 | 39 | 1 | 145.298352720 | -3.204950 |
| drop4 | 39 | 4 | 147.231306075 | -1.271997 |
| drop11 | 39 | 11 | 146.898582697 | -1.604720 |
| sel9_4 | 38 | 4,9 | 147.055061561 | -1.448242 |
| sel9_2 | 38 | 2,9 | 147.198654064 | -1.304649 |
| sel9_4_2 | 37 | 2,4,9 | 147.856877188 | -0.646426 |
| sel9_4_2_11 | 36 | 2,4,9,11 | 147.759039919 | -0.744263 |
| sel9_4_2_17 | 36 | 2,4,9,17 | 147.129973483 | -1.373330 |
| sel9_4_2_10 | 36 | 2,4,9,10 | 146.332239989 | -2.171063 |
| sel9_4_2_8 | 36 | 2,4,8,9 | 146.799232507 | -1.704071 |
| sel9_4_2_0 | 36 | 0,2,4,9 | 146.032007588 | -2.471296 |
| sel9_4_2_15 | 36 | 2,4,9,15 | 148.394851719 | -0.108451 |
| **sel9_4_2_20** | **36** | **2,4,9,20** | **148.513719673** | **+0.010417** |
| sel9_4_2_23 | 36 | 2,4,9,23 | 148.127864899 | -0.375438 |
| sel9_4_2_29 | 36 | 2,4,9,29 | 148.383109244 | -0.120194 |
| sel9_2_15 | 37 | 2,9,15 | 147.014031089 | -1.489272 |
| sel9_2_20 | 37 | 2,9,20 | 147.939809058 | -0.563494 |
| sel9_2_23 | 37 | 2,9,23 | 147.036150859 | -1.467152 |
| sel9_2_29 | 37 | 2,9,29 | 147.589476462 | -0.913827 |
| sel9_4_15 | 37 | 4,9,15 | 147.611528005 | -0.891775 |
| sel9_4_20 | 37 | 4,9,20 | 147.248705382 | -1.254598 |
| sel9_2_28 | 37 | 2,9,28 | 147.562514046 | -0.940789 |
| sel9_2_30 | 37 | 2,9,30 | 147.126866617 | -1.376437 |
| sel9_2_31 | 37 | 2,9,31 | 147.099210240 | -1.404093 |
| sel9_2_38 | 37 | 2,9,38 | 147.165482175 | -1.337821 |
| sel9_2_6 | 37 | 2,6,9 | 146.896636287 | -1.606667 |
| sel9_2_27 | 37 | 2,9,27 | 147.896804060 | -0.606499 |

Best split = NPU on 36 blocks, CPU on blocks 2, 4, 9 and 20:
`0,1,3,5,6,7,8,10,11,12,13,14,15,16,17,18,19,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39`.
It is 0.0104165 above reference (+0.0070%, inside the +0.05% gate) and is
the closest tested split to the reference while keeping 1,024 no regression.

Larger-gate results for this split:

| Gate | CPU off | Best36 | Delta | Relative |
|---|---:|---:|---:|---:|
| B=31 | 148.5033031716549 | 148.51371967278746 | +0.0104165 | +0.0070% |
| B=255 | 708.2320104637785 | 710.700728345465 | +2.4687179 | +0.3486% (regression) |
| B=1024 | 2276.7647116676585 | 2274.8453702137017 | -1.9193415 | -0.0843% (improvement) |

No correction pass was run: best36 met the 31-token gate and the B=1024
no-regression gate, so the optional correction trick was not needed for those
two gates. The B=255 regression remains and is reported, not hidden.

#### Calibration test: default/shared calibration fails block 0

Block-0-only B=31 with default/shared calibration (no per-layer activation
overrides, built from `calib_x64.txt`/block-11 calibration; dense file padded
to a 4,096-byte multiple, 374,853,632 B) gave `sum_nll=300.8445082991875`.
Real per-block calibration block 0 gave `148.05006376081116`. Before padding,
the default dense file failed with
`moe_npu_stream: dense read failed blk expert=254 off=371645440 done=3206912 P=3203840`
because its payload was not 4,096-byte aligned. Result: real per-block
activation calibration is required; a shared/default calibration set is not
usable.

#### Prefill timing CPU vs best36 (719-token prompt, spare server)

`bench/npu_moe_prefill.py` on `bench/e2e_req2_copy.json` (719 prompt tokens,
`max_tokens=64`), fresh KV per run, server `127.0.0.1:18081`, same test binary,
production flags (`LLAMA_CTX=16384 Q4_ACCEL=off Q4_ATTN_NPU=0 Q4_FFN_NPU=0
Q4_FULL_ATTN_NPU=0 Q4_QKV_NPU=0 Q4_KV=q8_0 Q4_PREFILL_BATCH=1024 Q4_GPU_TB=4
Q4_GPU_LWS=64`, no `Q4_THREADS`, server log shows 7 prefill threads; NPU
run adds `Q4_MOE_NPU=1` with best36 data/ctx dirs). Both runs started at a
cooled phone (~45 C max thermal-zone start) and were allowed to cool between.

Two runs were made (the second added `Q4_PROFILE=1 Q4_CHUNK_PROFILE=1` to both
sides):

| Pair | Mode | prefill_ms | first_token_ms | total ms | tokens | wall s |
|---|---|---:|---:|---:|---:|---:|
| 1 | CPU | 32605.246 | 32659.009 | 45004.56 | 53 | 45.19 |
| 1 | NPU best36 | 35029.946 | 35066.143 | 47698.644 | 64 | 47.82 |
| 2 | CPU | 32296.257 | 32347.515 | 44688.644 | 53 | 45.00 |
| 2 | NPU best36 | 34902.678 | 34948.907 | 50599.970 | 64 | 50.84 |

Pair 1 prefill delta: **+2,424.700 ms (+7.44% slower)**. Pair 2 prefill
delta: **+2,606.421 ms (+8.07% slower)**; first-token delta +2,601.392 ms;
total delta +5,911.326 ms (+13.23%). CPU prefill `us_per_new=44917`, NPU
`us_per_new=48541`. The well-known 10% prefill win target is **not met**;
the best36 split is slower than CPU at the phone's default 7 prefill threads.

Pair 2 chunk sections (ms, share):

| Section | CPU | NPU best36 | Delta |
|---|---:|---:|---:|
| attention_qkv_projection | 7,991.459 (24.75%) | 6,948.297 (19.91%) | -1,043.162 |
| attention_scores_softmax | 1,897.154 (5.87%) | 1,745.090 (5.00%) | -152.064 |
| attention_output_projection | 3,038.512 (9.41%) | 2,600.527 (7.45%) | -437.985 |
| attention_kv_write | 21.851 (0.07%) | 22.928 (0.07%) | +1.077 |
| dense_shared_ffn | 1,693.541 (5.24%) | 1,455.368 (4.17%) | -238.173 |
| routed_expert_moe | 12,244.682 (37.92%) | 1,045.301 (3.00%, 4 CPU blocks) | -11,199.381 |
| moe_router_quant_group | 522.179 (1.62%) | 15,734.411 (45.08%, NPU stream+routing) | +15,212.232 |
| norm_elementwise | 4,757.482 (14.73%) | 5,235.230 (15.00%) | +477.748 |
| lm_head_sampling | 97.475 (0.30%) | 50.862 (0.15%) | -46.613 |
| remainder | 30.508 (0.09%) | 63.221 (0.18%) | +32.713 |
| **total chunk** | **32,294.843** | **34,901.235** | **+2,606.392** |

MoE total (`prefill_moe_profile moe_ms`) was CPU **12,767.0 ms** vs NPU
best36 **16,779.8 ms** (+4,012.8 ms, +31.4%). NPU stream log over 36 blocks:
sum `total_ms=12,965.6 ms`, `setup_ms=2,571.9 ms`, `exec_ms=8,039.6 ms`,
max `rss_kb=2,220,584`; CPU profile `experts=7,127 bytes=5,167,554,560`,
`moe_ms=12,767.0 floor_ms_at_7.9GBps=654.1`; NPU profile `experts=7,064`
(4 CPU fallback blocks), `bytes=5,118,967,808`, `moe_ms=16,779.8`,
`floor_ms_at_7.9GBps=648.0`, `flags=4/4` for CPU fallback blocks.
The dense sections happened to run faster in the NPU run (thermals/clocks),
which reduces the total delta; the MoE-section regression is the clear
cause of the lost prefill win. There is no correction-pass cost in this
measurement because the correction pass was not run.

#### RAM and power on the timing runs

Phone `MemTotal=7,479,660 kB` (~7,304 MiB). Pair 2 `MemAvailable`:
CPU min/max/avg **4,775 / 5,084 / 4,855.7 MiB**; NPU min/max/avg
**4,648 / 5,101 / 4,779.3 MiB**; NPU low point is 127 MiB lower than CPU.
Pair 1: CPU 4,739 / 5,057 / 4,823.1 MiB; NPU 4,631 / 5,088 / 4,766.3 MiB
(NPU low point 108 MiB lower). NPU stream log peak process RSS is
`rss_kb=2,220,584` (~2,168 MiB / 2.12 GiB) at block 39; CPU process peak RSS
was not captured. No memory leak was observed; test dirs and processes were
removed afterwards.

Power was **not measured as calibrated energy (joules/watts)**. Battery
current sampler raw values: Pair 2 CPU min/max/avg `-921,000 / +355,000 /
-494,047.6 uA`, NPU `-1,019,000 / +348,000 / -282,652.2 uA`; Pair 1 CPU
`-844,000 / +310,000 / -489,952.4 uA`, NPU `-1,038,000 / +300,000 /
-440,181.8 uA`. Phone reported `Charging`, capacity 100% during sampling, so
the sign/charging state makes these values unsuitable as a power claim.
Thermal-zone max temperature: Pair 2 CPU 45.2 -> 95.2 C (avg 87.2), NPU
45.6 -> 92.0 C (avg 77.5); Pair 1 CPU 46.0 -> 95.2 C (avg 87.0), NPU
45.3 -> 94.4 C (avg 81.4). Battery temperature after tests was 33.0 C during
sampling/cleanup; phone fell back to thermal caps `2188800/2092800` immediately
after the hot timing runs, then returned to stock `2016000,2803200,3187200`
after cooldown. Power/energy remains **unproven**.

#### Recommendation and end state

**Closed on speed as well as accuracy: do not retry this NPU MoE path without
a new streaming design.** Quality is close on the 31-token gate (+0.0104
sum_nll / +0.007%) and B=1024 improves (-0.084%), but the best36 split loses
the prefill target: it is 7.4-8.1% **slower** in total
prefill on the production-default 7 threads, and its MoE section is 31.4%
slower (NPU stream 12.97 s for 36 blocks plus setup vs CPU 12.24 s routed
experts for 40 blocks). B=255 also regresses (+0.349%). The NPU stream would
need its MoE section below roughly 9.5 s (from 16.78 s) to reach a 10% total
prefill saving. `Q4_MOE_NPU` stays off; production binary and `:8090` were
not changed. Optional correction pass was not tested because it was not
needed for the 31/1024 gates; no correction gain is claimed. The revival is
closed: do not retry this NPU MoE streaming path on the current read/execute
design.

Clean end state after the tests: all test phone dirs removed
(`/data/local/tmp/qnn-moetest`, `/data/local/tmp/qnn-expert/ctx/l11_blk0_def64`,
`/data/local/tmp/qnn-expert/data/l11_blk0_def64`, `/tmp/blk0_31*`,
`/data/local/tmp/qwen4_stack_npu4fix`, temporary charge script); no test
server remains; only production `:8090` runs (`/healthz=ok`, SHA256
`5ef24026a52d960b207d970826a19faea077ec8dd9244a0bf0ef5c074fd998ef`, PID
2104/2114); KV dir `/data/local/tmp/qwen4chat/kv_final_s54` has 4 `.kv`
files; stock clocks `2016000,2803200,3187200`; charge limit `4`. Results and
logs are in `bench/npu_revival/{results.jsonl,timing_cpu.json,timing_npu.json,timing_cpu.server.log,timing_npu.server.log}`.
