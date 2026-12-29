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

## 7. Step 56: block-32 W8 dense accuracy and opt-in QKV NPU hook

Date: 2026-12-29. Same phone (`ZY22JH55BV`), QAIRT 2.53.0.261127, Fedora build
host. The default path and the `:8090` server binary were not changed; the new
engine paths are opt-in and off by default. Phone `/data/local/tmp/qwen4_stack_qkv`
was built from Fedora with `bench/build_maxseq.sh 16384 qkv`; the `:8090`
`/healthz` check after measurements returned `ok`.

### 7.1 Block-32 W8 dense weights through the real CPU kernel path

`Q4_DENSE_W8=1` converts the Q4_K/Q5_K/Q8_0 dense weights on the fly to block-32
absmax W8 (GGUF Q8_0 layout) and runs the real CPU Q8_0 batch kernel on phone.
`Q4_DENSE_W8=2` uses a per-block least-squares dequant scale correction:
`s = dot(w_dequant, q) / dot(q, q)`, rounded to fp16. It intercepts the QKV and
shared-FFN dense GEMMs only. The weight error was ~6e-3 relative L2 for Q4_K
(12288x2048) and Q5_K (512x2048 and down 2048x512), and 0 for Q8_0
(beta_alpha); values were 0.00612-0.00701 across both modes.

The accuracy gate **does not meet** the stated target (order 1e-3 relative L2 or
less, sum_nll delta in the low hundredths). The measured `sum_nll`/PPL deltas
against the current bit-identical values are:

| B | Baseline sum_nll (PPL) | Mode 1 absmax sum_nll delta (PPL) | Mode 2 LS scale sum_nll delta (PPL) |
|---:|---|---|---|
| 31 | 148.5033031716549 (120.353005) | +0.14481392435223 (120.916540) | -0.19930025962797 (119.581733) |
| 255 | 708.2320104637785 (16.076851) | -3.788897323747 (15.839741) | -2.045110970324 (15.948430) |
| 1024 | 2276.7647116676585 (9.238717) | -4.3497791231803 (9.199556) | -5.5519972332185 (9.188762) |

Mode 2 is not a reliable improvement over mode 1; at B=255 and B=1024 it moves
`sum_nll` by another -1.7 to -2.5. This matches the earlier W8 expert weight
accuracy (~0.0065 relative L2). Logs: `bench/s56_w8_mode1_b31.log`,
`s56_w8_mode2_b31.log`, `s56_w8_b255.log`, `s56_w8_b1024.log`.

### 7.2 Opt-in QKV NPU hook (`Q4_QKV_NPU=1`)

One real-weight context was built for layer 0 recurrent QKV
(`blk.0.attn_qkv_gate.weight`, 2048x12288 Q4_K -> block-32 W8, A16) using the
real B=1024 layer-0 input `x` calibration and K-split graph
(`tools/npu/make_real_qkv_onnx.py`). The phone context is
`/data/local/tmp/npu-dense/ctx/qkv_layer0_b1024_a16.htp.bin` (44,216,320 B,
graph `qkv_l0_b1024_a16`). `qnn_dense_probe` on the phone measured 80.7-83.5 ms
per call at B=1024 (308-319 GMAC/s); the engine graphExecute measured 93.5-125.4
ms depending on run/thermal state.

With `Q4_QKV_NPU=1`, `prefill_attn_recr` starts the NPU graph on a pthread for
layer `Q4_QKV_NPU_LAYER` (default 0), computes the CPU beta_alpha projection
(Q8_0 64x2048) while the NPU runs, then waits and dequantizes the NPU output.
If context creation, graph execute, or buffer setup fails, the layer falls back
to the existing CPU QKV kernel; the default path is byte-identical when the flag
is unset. `qkv_npu:` timer lines report `npu_ms`, `cpu_work_ms`, `overlap_ms`,
`block_ms`, `quant_ms`, `dequant_ms`, and `wall_ms` per call, plus an atexit
total. Init also needed `ADSP_LIBRARY_PATH` not to be duplicated: appending the
same DSP directory twice made QNN `deviceCreate` return `0x36b1` (INVALID_CONFIG);
the hook now reuses an existing matching path.

**B=31 gate with the hook on:** layer 0 QKV ran on NPU (one call): `npu_ms=123.344`,
`cpu_work_ms=7.356`, `overlap_ms=6.574`, `quant_ms=4.311`, `dequant_ms=2.225`,
`wall_ms=132.696`. `sum_nll=146.70799634103457` vs baseline
`148.5033031716549` (delta **-1.795307**, PPL 113.580974 vs 120.353005). The W8
A16 NPU layer output is not bit-identical and misses the gate; this is a
measurement hook, not a deployable accuracy path. Log: `bench/s56_qkv_b31_npu.log`.

### 7.3 B=1024 chunk profile with QKV hook on

Run with `Q4_CHUNK_PROFILE=1 Q4_PREFILL_LAST_LOGITS=1 Q4_QKV_NPU=1` (serving
chunk, no benchmark PPL head), `Q4_THREADS=8`:

- chunk total **54,594.474 ms** vs the referenced current **56,917.731 ms**
  (`s54c_r1`); `attention_qkv_projection` section **12,856.886 ms** vs
  **14,965.973 ms**.
- layer 0 QKV hook: `npu_ms=123.865`, `cpu_work_ms=12.512`, `overlap_ms=12.351`,
  `block_ms=124.965`, `quant_ms=14.998`, `dequant_ms=62.706`, `wall_ms=202.668`.
- A fresh same-binary run with the hook off under the same environment gave
  53,118.496 ms total and 12,818.219 ms QKV section; the hook-on/off single-run
difference is smaller than the ~1-2% run-to-run/thermal spread. A run matching
the exact `s54c` environment (`Q4_THREADS=4` plus all four `Q4_PREFILL_BATCHED_*=1`)
gave 59,807.398 ms with the hook on and 15,787.998 ms QKV section
(`wall_ms=150.929` for layer 0). Do not treat the 54.6 s vs 56.9 s difference as
a 2.3 s hook win.
- Full PPL run with `Q4_QKV_NPU=1` (no LAST_LOGITS, benchmark PPL head) gave
  `sum_nll=2271.911359015376` vs baseline `2276.7647116676585` (delta -4.853352),
  PPL 9.195033 vs 9.238717. This is consistent with the step-1 W8 dense gate
  failure, not a passing accuracy gate.

Logs: `bench/s56_qkv_b1024_npu_last.log`, `s56_qkv_b1024_off_last.log`,
`s56_qkv_b1024_npu_s54cenv.log`, `s56_qkv_b1024_npu.log`.

### 7.4 Measured per-layer schedule and critical path

Measured B=1024 layer-0 schedule (one context, real graph):

1. CPU quantize `hc_batch` (B x 2048 float -> int16 scale/offset): **15.0 ms**,
   serial before the NPU launch.
2. Pthread `graphExecute` on NPU: **123.9 ms** (`block_ms=125.0` including launch
   and join). Concurrent CPU beta_alpha GEMM (Q8_0, B x 64): **12.5 ms**, of
   which **12.4 ms** overlaps the NPU (99% hidden); only ~0.16 ms is exposed.
3. CPU dequantize output (B x 12288 int16 -> float): **62.7 ms**, serial after
   the join.

So the true per-layer wall is `15.0 + 125.0 + 62.7 = 202.7 ms`, while the NPU
graph itself is 123.9 ms. The critical path is
`quantize -> NPU graphExecute -> dequantize`; the only overlapped CPU step is
beta_alpha. The serial dependency chain is:

`previous layer HC output -> current hc_batch -> QKV (quant/NPU/dequant) ->
recurrent SSM core/conv/head -> attention output projection -> next layer HC
mix/combine -> next QKV`.

Because the next layer's `hc_batch` depends on the previous layer's HC combine,
there is no cross-layer QKV prefetch with this schedule. Attention output and
shared FFN depend on the QKV result, so they cannot overlap with the same
layer's QKV either. Full 30-layer overlap is therefore optimistic: measured
overlap is only 12.4 ms of the 123.9 ms NPU call (~10%). Also, quantize+dequantize
(77.7 ms) is now 38% of the 202.7 ms layer wall and is serial CPU work.

### 7.5 Measured-extrapolation chunk time with the QKV hook and next step

Using the measured per-layer wall (202.668 ms) for all 30 recurrent QKV layers
gives 30 x 202.668 = **6,080.0 ms**. The baseline `s54c` recurrent QKV kernel
was 11,594.193 ms (30 calls) plus beta_alpha 219.410 ms (30 calls) = 11,813.603 ms.
The extrapolated saving is 5,733.6 ms, so from the current **56,917.731 ms** chunk
the schedule reaches **~51.2 s** (56,917.731 - 5,733.6 = 51,184.1 ms). From the
fresh same-environment hook-off chunk (53,118.496 ms) the same saving extrapolates
to **~47.4 s**; the difference is run/thermal baseline, not an extra hook win.
Full-attention QKV (10 Q and 20 K/V projections, 3,150.842 ms in the kernel
log) is not covered by this one recurrent-QKV context and would need separate
contexts.

**Next step:** attention output plus shared FFN on the NPU is the next NPU
placement candidate (they are the next large dense sections, ~5.0 s and ~2.6 s
in this profile), but two conditions come first: (1) the block-32 W8 dense
accuracy gate failed, so an accurate weight/activation format or correction must
be found before deployment; (2) the measured schedule shows the win is limited
by the serial `quantize/NPU/dequantize` chain and the layer dependency, so
quantize/dequantize must be reduced or overlapped and the HC -> QKV -> SSM ->
attention-output chain must be addressed to get closer to the 18-20 s overlap
estimate in section 5c. Do not deploy this hook or change `:8090` yet.
