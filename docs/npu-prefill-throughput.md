# NPU prefill throughput: one real IQ1_S expert gate+up and one routed block

Date: 2026-12-27. Phone: `rtwo` (SM8550, Hexagon v73, Android 16), QAIRT
2.53.0.261127. Host: Fedora `192.168.1.144`, podman image `d4f828389f8a`.
Existing `tools/npu/npu-expert/` tooling and dumps. No CPU kernel was changed.
The `:8090` server was stopped for the NPU runs and restarted afterwards
(`/healthz` = `ok`, PID 22889).

## 1. One real IQ1_S expert gate+up, packed int4 (W4) on the device

Expert 45 of layer 11, same real expert and same dumped routing rows as
`STREAMING.md` section 10. `make_real_gu_b.py` dequantizes the real IQ1_S
gate and up weights from `e45fix/weights45.f32`, builds a single MatMul
`x[B,2048] @ Wgu[2048,1024] -> y[B,1024]` (gate columns 0..511, up 512..1023),
and uses real activation ranges over the 1,024 dumped rows
(`x [-6.3345, 2.3063]`, `y [-2.2625, 1.9344]`). `build_gu.sh` converts with
`qnn-onnx-converter --weights_bitwidth 4/8 --act_bitwidth 16
--float_bitwidth 16 --use_per_row_quantization` and builds one context per
shape with `qnn-context-binary-generator`. `qnn_gu.c` loads a context, runs
21 executions, and reports setup, first call, median execute, host
quantize/dequantize, and GMAC/s. Host loop is the current double-precision
scalar quantize/dequantize used by the stream tooling.

Context build: about 30-38 ms wall per graph; embedded context size
1,114,112 B (W4) and 2,162,688 B (W8) for B=16/64/256 (nearly shape
independent). Phone `execute` medians of 3 runs x 21 iterations each, idle
phone; CPU gate+up per token = 2 * 512 * 2048 = 2.097 MMAC.

| Tokens B | Weights | NPU exec median ms | NPU GMAC/s | CPU IQ1_S ms | NPU vs CPU |
|---:|---|---:|---:|---:|---:|
| 16 | W4 | 0.929 | 36.1 | 0.602 | 0.65x (slower) |
| 64 | W4 | 0.937 | 143.3 | 2.406 | 2.57x faster |
| 256 | W4 | 1.149 | 467.2 | 9.625 | 8.38x faster |
| 16 | W8 | 1.105 | 30.4 | 0.602 | 0.54x (slower) |
| 64 | W8 | 1.061 | 126.5 | 2.406 | 2.27x faster |
| 256 | W8 | 1.261 | 425.6 | 9.625 | 7.63x faster |

CPU time uses the given IQ1_S rate 55.78 GMAC/s. Ranges over the three runs:
W4 B16 0.900-0.931 ms, B64 0.899-0.951 ms, B256 1.146-1.198 ms; W8 B16
0.995-1.148, B64 1.027-1.102, B256 1.239-1.432 ms.

Per-call overhead seen:

- First call after context load: 2.61-2.73 ms (W4 B16), 3.01-4.49 ms (W4
  B64), 3.83-4.18 ms (W4 B256); once per context, not per steady call.
- Host input quantize (double scalar loop): median 0.901 ms at B16, 2.264 ms
  at B64, 5.242 ms at B256 for W4. Output dequantize: 0.038 / 0.099 /
  0.227 ms. W8 is similar (1.072 / 2.909 / 5.577 ms quantize, 0.046 / 0.125
  / 0.246 ms dequantize).
- If that quantize is paid per expert call, the total per call at B64 is
  0.937 + 2.264 + 0.099 = 3.30 ms (slower than CPU 2.41 ms), and at B256
  6.62 ms (still faster than CPU 9.63 ms). In the streaming design the block
  activation scale is shared, so input rows are quantized once per token per
  layer and reused for all 8 expert hits; per-expert host cost is then the
  row gather/copy and output dequantize/accumulate, not a full requantize.

Accuracy vs float32 reference on the same dequantized weights and inputs:

| B | W4 max_abs | W4 rel_L2 | W8 max_abs | W8 rel_L2 |
|---:|---:|---:|---:|---:|
| 16 | 0.3868 | 0.1469 | 0.0182 | 0.00710 |
| 64 | 0.3868 | 0.1389 | 0.0240 | 0.00663 |
| 256 | 0.3958 | 0.1345 | 0.0277 | 0.00651 |

W4 per-row cannot represent the per-block scales of IQ1_S; W8 is the usable
format. This matches section 10b/10c of `STREAMING.md` (full expert W4 rel_L2
0.22, W8 0.012).

## 2. Break-even and streaming cost

Execution-only floor from the measured B64/B256 points (linear fit
`T_ms = a + b*B`):

- W4: `a = 0.866 ms`, `b = 0.001104 ms/token`; break-even vs IQ1_S CPU
  (0.03760 ms/token) is **B = 23.7 tokens per call** (about 24).
- W8: `a = 0.994 ms`, `b = 0.001042 ms/token`; break-even is **B = 27.2
  tokens per call** (about 27).
- With the naive per-call full requantize paid every call, the fit has
  `quant a ~= 1.27 ms, b ~= 0.0155 ms/token`; break-even rises to about
  **100-110 tokens per call**. Reusing one quantization per token per layer
  removes that term.
- No host overlap can hide the fixed 0.87-0.99 ms HTP call overhead; at
  B=16 the NPU loses even before transfer.

Per-expert transfer and setup, from existing `STREAMING.md`/sweep artifacts:

| Item | W4 | W8 |
|---|---:|---:|
| Prepared weights buffer | 2,097,152 B (2 MiB) | 4,194,304 B (4 MiB) |
| Used dense payload per expert | ~1.59-1.63 MB raw | 3,203,840 B proven |
| Blob copy into weights buffer | 0.10-0.21 ms | ~0.21-0.30 ms |
| Storage read at idle serial rate 1.21 GB/s | 1.3-1.7 ms | 2.7 ms |
| Storage read in overlapped 40-block run 1.94 GB/s | ~0.82-0.84 ms | 1.65 ms |
| Fresh context finalize per expert | 8.8-36.1 ms | 8.8-36.1 ms |
| Context load/graph setup per streamed block | ~16-20 ms | ~16-20 ms |

The finalize cost (8.8-36 ms per expert) means experts must not be finalized
on the fly. Prepared blobs are built once offline into a per-block dense file
(with a single shared context per block); at execute time only the blob copy
is needed. That copy plus storage read is the per-expert transfer cost.

How many experts in flight: **2 is enough**. One reader fills the second
weight buffer while the NPU runs the first; the bottleneck is sequential UFS
read, so 8 in flight does not increase bandwidth and only costs more weight
buffers/contexts. If 8 experts per layer are finalized per call instead of
streamed, setup alone is 70-290 ms per layer and eats the whole gain.

Streaming at the real density: 1024 tokens touch ~192-202 experts/layer
(40.5 tokens/hit at 1024, 14.3 at 256). With W8 prepared blobs and
double-buffered overlap, the measured all-40-block sweep is **13.02 s** wall
(exec 10.66 s, copy worker 3.21 s, prep worker 10.68 s, accumulate 1.55 s,
read 13.43 s at 1.94 GB/s effective) against the directly measured CPU MoE
**21.81 s** for the same 40 blocks (per-block table in
`tools/npu/npu-expert/sweep40_results.md`, overlap logs `sweep40_overlap_r1/r2.log`).
That is 1.68x faster for the routed-expert part and the 40-block output hash
matches the non-overlapped path. W4 would cut dense payload bytes to about
half (projected ~11 s for 40 blocks) but fails accuracy. The routing part of
the chunk (CPU 229.6 s baseline, CPU MoE 21.81 s = 9.5%) limits the whole
chunk gain to at most the MoE share; NPU overlapped MoE saves 8.79 s = 3.8%
of the measured chunk.

## 3. One real block wired behind a flag, PPL gate

Engine hook (off by default): `Q4_ACCEL_BLOCK` code in
`blood/src/qwen4_accel.c` (`q4_accel_block_moe`) and one call in
`blood/src/qwen4_simd.c` (`q4_prefill_moe_layer`). With
`Q4_MOE_NPU_BLOCK=11` and the prebuilt fixed W8 block-11 contexts
(`/data/local/tmp/qnn-expert/ctx/l11_blk11_b64_fix`, shared activation ranges
from `enc_blk11.json`), the CPU still does routing and the shared expert, then
the NPU runs gate+up+down for each selected expert and the result is
accumulated into the routed output. The test path loads one embedded context
per selected expert (192 experts, 259 B64 passes). It is an accuracy path,
not the throughput path: context load plus graph setup took 12.16 s and
execute 0.83 s for the block (22.77 s total including setup/accumulation), so
the PPL run is slower than CPU. The fast path is the shared-context dense
blob stream in `qnn_stream_dense` above.

Built binary `/data/local/tmp/q4_16k_npub11` (MAXSEQ 16384, 1,074,216 B).
Run: 1,024-token PPL text `step29_ppl_text_4k.txt`,
`Q4_THREADS=8 Q4_ACCEL=off Q4_PREFILL_BATCH=1024 Q4_PROFILE=0 Q4_PPL=1
Q4_KV=q8_0 Q4_MOE_NPU_BLOCK=11`.

| Case | count | sum_nll | nll_per_token | PPL |
|---|---:|---:|---:|---:|
| CPU baseline | 1024 | 2276.7647116676585 | 2.2234030387379478 | 9.23871714356183 |
| Block 11 NPU W8 | 1024 | **2275.0857162333823** | 2.2217633947591624 | **9.223581348674127** |
| Delta (NPU - CPU) | 0 | **-1.6790** (-0.074%) | -0.00163964 | -0.015136 (-0.164%) |

The PPL delta is small and negative (slightly lower NLL): the gate passes
with delta -1.679 on sum_nll, well inside a small-delta bound. Block log:
`moe_npu_block: layer=11 B=1024 experts=192 passes=259 bg=64 total_ms=22774.5
ctx_ms=12161.5 exec_ms=828.5`.

## 4. All-40 block engine stream result (stopped)

The driven W8 NPU MoE stream in the Blood engine was tested on a real 1,024-token
prefill. All 40 blocks ran on the NPU with 0 CPU fallbacks and the same gate value
`sum_nll=2268.8285648357373` (CPU off value 2276.7647116676585). The 40-block MoE
section took **27.24 s** at B=1024 (average 681 ms per block) in the best of
three read-path attempts, at about **1.3 GB/s** read bandwidth, against
**21.8 s** on the CPU with 4 threads. The NPU MoE stream is not faster than the
CPU at 4 threads.

Best attempt commits: `cd1f72d` (mmap dense file, 43.1 s), `653fff4` (16-entry
read queue, 32.4 s), `0e5c5c9` (routed payloads only with 16-entry queue,
27.2 s, read span average 545 ms). Read bandwidth inside the engine is about
half the standalone two-thread read speed of 2.5-2.8 GB/s. Context setup plus
the copy into the QNN weights buffer cost about 150-200 ms per block.

`Q4_MOE_NPU` stays off by default. A next attempt would need a way to feed
payloads at 2.5 GB/s or more inside the engine, or fewer and larger payload
reads per block (for example a persistent preloaded payload cache or a direct
path into the QNN weights buffer).

Update 2027-01-01: the ring4 MoE path was revisited with a fixed CPU
batched-MoE double-add bug and a 36-of-40-block quality split (CPU holds
blocks 2, 4, 9, 20). On the 719-token prompt with production-default 7
prefill threads, best36 total prefill was 34.90 s vs CPU 32.30 s (+8.07%
slower) in the profiled pair, and 35.03 s vs CPU 32.61 s (+7.44% slower) in
the first pair; MoE total was 16.78 s NPU vs 12.77 s CPU. Quality: B=31
`sum_nll=148.51371967278746` vs CPU `148.5033031716549` (+0.007%), B=255
regressed to `710.700728345465` vs `708.2320104637785` (+0.349%), B=1024 was
`2274.8453702137017` vs `2276.7647116676585` (-0.084%). `Q4_MOE_NPU` stays
off and no deploy was made. This MoE stream path is **closed on speed as
well as accuracy** on the current design: do not retry it. Full numbers and
caveats are in `docs/npu-dense.md` section 10.16.

## Verdict

Measured: one real IQ1_S expert gate+up packed W4 executes at 36.1 / 143.3 /
467.2 GMAC/s at 16 / 64 / 256 tokens, versus CPU IQ1_S 55.78 GMAC/s. Execution
break-even is about 24 tokens/call (W4) or 27 (W8) with shared activation
quantization; with per-call naive requantize it is about 100+ tokens/call.
Per-expert streaming needs prebuilt prepared blobs (finalize 8.8-36 ms is
offline), 2 experts in flight, ~1.3-2.7 ms read + 0.1-0.3 ms copy per expert.
W4 fails weight accuracy (gate+up rel_L2 0.135, full expert 0.22); W8 is
usable (gate+up rel_L2 0.0065-0.0071). With W8, the existing 40-block
double-buffered stream measures 13.02 s against CPU MoE 21.81 s (1.68x faster),
and the one-block engine flag passes the 1,024-token PPL gate with
sum_nll delta -1.679 (PPL 9.2236 vs 9.2387). The direction is W8 NPU
streaming for the routed-expert part, not W4, and not the per-expert
embedded-context load path.
