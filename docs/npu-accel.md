# Hexagon NPU acceleration for Blood dense layers

Date: 2026-12-24. Phone: Motorola Edge+ 2023 (`rtwo`, SM8550, Hexagon v73,
7.13 GiB RAM), Android 16. Build host: Fedora `192.168.1.144`.

This is the measured record of the QNN HTP path. The CPU kernels remain the
default; the NPU path is enabled only with `Q4_ACCEL=npu`.

## 1. QAIRT / QNN SDK

QAIRT Community SDK **2.53.0.261127** was installed under the user's home, not
in apt:

```
/home/yoav/qairt-sdk/qairt/2.53.0.261127
```

QNN version string: `v2.53.0.261127142438`. It was a direct download with no
account, licence click or API key. The build host environment is in
`/home/yoav/npu-work/env.sh`; it uses the Python 3.12 venv
`/home/yoav/qnn-venv` because the converter needs `libPyIrGraph312.so`.

## 2. Context binaries

All four context binaries were produced from the `output.weight` tensor
(Q4_K, rows 248320, cols 2048, shard 1 absolute offset 9179947104), dequantised
to float32 ONNX by `tools/npu/make_onnx.py`. A small `[1,2048] x [2048,512]`
test graph was generated the same way.

Conversion command (W4A16 shown; W8A16 used `--weights_bitwidth 8`):

```
source /home/yoav/npu-work/env.sh
qnn-onnx-converter -i head_w4a16.onnx \
  --input_list head_calib.txt \
  --weights_bitwidth 4 --act_bitwidth 16 \
  --restrict_quantization_steps "-0x8000 0x7F7F" \
  --use_per_row_quantization --float_bitwidth 16 \
  -o head_w4a16.cpp
```

`--pack_4_bit_weights` failed at model-lib graph creation
(`SFIXED_POINT_4` unsupported). Without it, the weights are in an 8-bit
container with bitwidth 4 and the HTP context binary is still about
247 MB (W4) / 490 MB (W8).

The model library was built with `tools/npu/build_modellib.sh` (podman
container `d4f828389f8a`, clang++/tar/objcopy; `qnn-model-lib-generator`
could not run on the host because clang++/make were absent). The HTP
extension config uses `vtcm_mb: 8`, `O: 3`, `dsp_arch: v73`, `soc_id: 43`,
`pd_session: unsigned`, and the graph name inside the wrapper config. The
context command is:

```
qnn-context-binary-generator \
  --model libs/libhead_w8a16.so \
  --backend $QNN_SDK_ROOT/lib/x86_64-linux-clang/libQnnHtp.so \
  --binary_file head_w8a16r.htp \
  --output_dir /home/yoav/npu-work \
  --config_file htp_wrapper_head_w8r.json --log_level info
```

Outputs created:

| File | Shape | Size (bytes) |
|---|---|---:|
| `test512_w4a16_np.htp.bin.bin` | `[1,2048] x [2048,512]` | 581,632 |
| `test512_w8a16.htp.bin` | `[1,2048] x [2048,512]` | 1,105,920 |
| `head_w4a16.htp.bin` | `[1,2048] x [2048,248320]` | 258,592,768 |
| `head_w8a16.htp.bin` | `[1,2048] x [2048,248320]` | 512,872,448 |

### Calibration correction

The first head contexts were calibrated with `head_calib.raw`, a synthetic
input in range `[-2.846, 4.083]` (std 1.003). Real Blood activations just
before the output head are much wider: across 8 BENCH tokens `calib_x.0..7`
had min `-21.045`, max `26.322`, std `1.40..2.34`; CPU prompt logits ranged
`[-10.661, 14.894]`. The original contexts therefore clamped logits at
`3.7466` and failed parity.

New contexts `head_w8a16r` and `head_w4a16r` were converted using those 8
real Blood activation vectors (`head_calib_real.txt`). New quantisation
parameters:

- `head_w8a16r`: input scale `0.000722775352`, offset `-29117`; output scale
  `0.000389268214`, offset `-27260`.
- `head_w4a16r`: input scale `0.000722775352`, offset `-29117`; output scale
  `0.000382456667`, offset `-27423`.

## 3. Minimal C PoC (`tools/npu/qnn_poc.c`)

Phone files are under `/data/local/tmp/qnn-poc/{lib,dsp,ctx}`. On the phone:

```
LD_LIBRARY_PATH=/data/local/tmp/qnn-poc/lib \
ADSP_LIBRARY_PATH=/data/local/tmp/qnn-poc/dsp \
./qnn_poc ctx/<context>.bin 10 inhead.raw refhead.f32
```

`libQnnHtpV73Skel.so` is loaded by `libQnnHtpV73Stub.so` through
`ADSP_LIBRARY_PATH`; it is a Hexagon ELF and is not dlopened on the CPU.
The PoC dlopens `libQnnHtp.so` and `libQnnSystem.so`.

Original-calibration PoC measurements (phone, 10 iterations after one cold
call):

| Context | First (ms) | Mean (ms) | Median (ms) | Max abs | RMS rel | Cos | Argmax match | VmRSS |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| test512 W4A16 | 2.864 | 0.928 | 0.871 | 0.9404 | 23.38% | 0.97529 | no | 13.4 MB |
| test512 W8A16 | 3.722 | 1.080 | 0.923 | 0.07664 | 1.47% | 0.99989 | yes | 14.2 MB |
| head W4A16 | 16.913 | 19.543 | 11.912 | 1.1466 | 17.75% | 0.98460 | yes | 266.7 MB |
| head W8A16 | 20.541 | 19.257 | 19.049 | 0.07659 | 1.18% | 0.99993 | yes | 515 MB |

`MemAvailable` fell 2.826 GB -> 2.260 GB during the W4 head run and
2.49 GB -> 1.679 GB during the W8 head run. These are the original,
narrow-calibration numbers; the real-calibration numbers are below.

## 4. Blood integration (`Q4_ACCEL=npu`)

`blood/src/qwen4_accel.c` is a small dlopen runner for the QNN HTP context.
It does not include the SDK headers: it uses fixed ABI offsets from QAIRT
2.53.0.261127 (verified with `tools/npu/qnn_offsets`-style probe; offsets are
listed at the top of the C file). This keeps the Blood package buildable
without an external include path. `blood/package.blood` adds the C source and
exports `q4_accel_head` and `q4_accel_warmup`.

`run_token` in `blood/src/qwen4_stack.blood` calls `q4_accel_head` for the
`output.weight` Q4_K head. The C function checks `Q4_ACCEL=npu`; otherwise it
calls the existing CPU `q4_matvec_q4k_q8` kernel, so the CPU path stays the
default. On context init or graph failure it falls back to the same CPU
kernel. `Q4_ACCEL_VERIFY=1` runs the CPU q8_K matvec too and prints max abs,
RMS relative error, cosine, argmax, and top-5 for CPU and NPU. The context
binary copy is freed after `graphRetrieve`; this drops process RSS from
~531 MB to ~30 MB, but the HTP context still uses NPU memory.

Relevant environment variables:

- `Q4_ACCEL=npu` enables the NPU head; unset/other keeps CPU.
- `Q4_ACCEL_NPU_DIR` defaults to `/data/local/tmp/qnn-poc`.
- `Q4_ACCEL_BIN` defaults to `$Q4_ACCEL_NPU_DIR/ctx/head_w8a16r.bin`.
- `Q4_ACCEL_VERIFY=1` runs the CPU parity check.
- `Q4_ACCEL_DUMP_X=<prefix>` writes each head input activation vector to
  `<prefix>.<n>` as f32 (used to build the calibration files).
- `Q4_LOGITS_OUT=<path>` in BENCH mode writes the final token's 248320
  logits as f32.

### Real-calibration parity

One-token BENCH with `Q4_THREADS=4 Q4_EXPERT_CACHE=0`, `Q4_ACCEL=npu`,
`Q4_ACCEL_VERIFY=1`, `Q4_ACCEL_BIN=.../head_w8a16r.bin`:

- CPU head matvec: **96.917 ms** (4 threads).
- NPU W8 head execute: **19.055 ms**.
- NPU vs CPU q8_K: max abs `0.106557`, RMS rel `0.008791` (0.879%),
  cosine `0.99996233`, argmax match `25 == 25`, top-5 ids match:
  CPU `25:9.7732 198:7.7077 271:6.9491 4960:6.5348 3296:6.2715`;
  NPU `25:9.7590 198:7.6807 271:6.9196 4960:6.5393 3296:6.2676`.

W4 real-calibration head on one token: NPU execute **10.754 ms**, but
RMS rel `0.090960` (9.10%), cosine `0.99588`; on the 8-token final logits it
flipped argmax `310 -> 11`. W4 is not acceptable for top-k quality.

## 5. 8-token BENCH, accel off vs on

Command pattern:

```
Q4_THREADS=4 Q4_EXPERT_CACHE=0 taskset ff \
  ./qwen4_stack_npu "$S1" "$S2" BENCH "$B" /tmp/unused 8
```

Each run is 8 tokens, fresh state. NPU runs also set `Q4_ACCEL=npu` and
`Q4_ACCEL_BIN`. Times in ms/token (all measured on the phone):

| Run | Accel | Context | ms/token | matvec_ms (8 tok) |
|---|---|---:|---:|---:|
| off 1 | CPU | - | 519.2 | 3532.8 |
| off 2 | CPU | - | 475.0 | 3232.3 |
| on 1 | NPU W8 | head_w8a16r | 623.9 | 4167.6 |
| on 2 | NPU W8 | head_w8a16r | 528.5 | 3450.9 |
| off 1 | CPU | - | 465.0 | 3134.8 |
| off 2 | CPU | - | 509.6 | 3438.0 |
| on 1 | NPU W4 | head_w4a16r | 498.4 | 3314.5 |
| on 2 | NPU W4 | head_w4a16r | 501.0 | 3299.9 |

NPU head executes were 18.8-26.5 ms (W8) and 9.9-10.0 ms (W4). Even though
the NPU removes the ~97 ms CPU head call, the 8-token total did not drop:
the remaining CPU matvec time increased by roughly the same amount. The NPU
context's memory use competes with the model page cache on the 7.13 GiB
phone; with `Q4_EXPERT_CACHE=0` the active model working set is large, so
reclaiming hundreds of MB for the NPU context turns cached matvec reads into
UFS reads. Head-only acceleration therefore did **not** win in this test.

Top-k comparison of the final token logits (off vs on):

- W8 (`logits_off.f32` vs `logits_on2.f32`): max abs `0.15791`, RMS rel
  `1.059%`; argmax both `310`; top-5 set same (`310, 11, 198, 220, 13`) with
  13 and 220 swapped; top-20 overlap `19/20`.
- W4 (`logits_off_w42.f32` vs `logits_on_w42.f32`): max abs `2.3596`, RMS
  rel `11.788%`; argmax `310 -> 11`; top-5 changed. Rejected for quality.

Temperature during the runs: `nspss-0` was about 64.8 C before the first NPU
run and 67.6-68.0 C after; CPU zones were about 61-69 C. No thermal shutdown
or crash occurred.

## 6. What stayed on CPU / what is left

- **Stayed CPU:** all dense projections except the output head, all expert
  layers, attention, norms, sampling, tokenizer, and the Go server. `mv_q8k`
  and the rest of Blood are unchanged for non-head tensors.
- **Step 6 not started:** the plan says to extend to all dense projections
  only if the head wins. The measured head-only path did not win because of
  the page-cache/memory cost; moving ~1.45 GB of dense weights to QNN
  contexts would consume even more of the 7.13 GiB RAM and needs a different
  memory/paging design before it is worth building.
- **Step 7 not measured:** prefill is still the CPU Blood path (1,984-token
  prompt took 1,940 s, ~1.02 prompt tokens/s, from the earlier session).
  NPU batched matmul prefill was not integrated or measured; it needs a
  batched-context graph and a batched Blood prefill path.
- The llama.cpp pager on 8080, proxy on 8000, and existing phone processes
  were left running. Test files are only under `/data/local/tmp`.

## Next steps needed

1. Reduce NPU memory pressure or avoid competing with the expert page cache
   (for example, a smaller/streamed dense context, or an expert cache that
   fits beside the NPU buffers) before extending to more dense layers.
2. For prefill, compile a batched dense graph and add a batched Blood
   matmul/forward path; measure 512- and 1,984-token prompts on that path.
3. For W4 quality, use group/blockwise quantisation or another calibration
   set if W4 speed is needed; per-row W4 was too lossy here (RMS rel ~9-18%).

## 7. Memory-pressure test and fix attempt (2026-12-25)

Phone battery was 85-100% (charging/Full) for every run; no run went below 50%.
No phone jobs other than this test ran. Production binaries were not replaced;
the test binary was `/data/local/tmp/q4android/qwen4_stack_npuprof` (a diagnostic
build from current source with `Q4_PROFILE=1`; original
`/data/local/tmp/q4android/qwen4_stack_npu` was not touched). That test binary was
pushed/overwritten several times during the experiments; its final hash was
`d201bd686671e8831851ba1de8a76354e59b2ab7ffd7a1f15b39af3ceac5c4e1`. The profiling
baseline was built from current source, which includes step-28/29 changes, so its
absolute CPU baseline is faster than the old `qwen4_stack_npu` (414-437 ms/token
here vs 465-519 ms/token in section 5). All comparisons below are paired with the
same binary. Experimental C hooks were reverted after the measurements; no source
change was kept because no quality-preserving fix won.

### 7.1 Fault measurement: same prompt, cooled, 8 tokens, three pairs

Command pattern: `Q4_THREADS=4 Q4_EXPERT_CACHE=0 Q4_PROFILE=1 taskset ff
./qwen4_stack_npuprof S1 S2 BENCH B /tmp/unused 8`, with 30 s cooling between
runs (temperatures returned to the 36-39 C baseline before each run). `npu` runs
added `Q4_ACCEL=npu Q4_ACCEL_BIN=.../head_w8a16r.bin`. Sampling every 250 ms of
`/proc/meminfo`, `/proc/<pid>/status` and `/proc/<pid>/stat` (`bench/npu_step1.log`):

| Run | ms/token | Cached before -> after (MiB) | min MemAvailable (MiB) | max RssFile (MiB) | max majflt (8 tok) |
|---|---:|---:|---:|---:|---:|
| off 1 (cold start) | 551.8 | 1987 -> 3088 | 3053 | 2232 | 19,559 |
| npu 1 | 421.8 | 3203 -> 2570 | 2551 | 1879 | 10,866 |
| off 2 | 414.4 | 2669 -> 3216 | 3109 | 2230 | 9,182 |
| npu 2 | 479.9 | 3276 -> 2669 | 2571 | 1868 | 11,022 |
| off 3 | 421.7 | 2764 -> 3077 | 3122 | 2273 | 11,318 |
| npu 3 | 536.7 | 3201 -> 2579 | 2562 | 1891 | 14,539 |

Warm CPU runs: 414.4 and 421.7 ms/token (median 418.1). NPU runs: 421.8,
479.9, 536.7 (median 479.9, mean 479.5): **NPU W8 is 61.8 ms/token (14.8%)
slower than the warm CPU baseline**, not faster. Min free was 74-164 MiB in all
runs (off 2 123,048 kB; off 3 130,304 kB; npu 1 127,036 kB; npu 2 142,824 kB;
npu 3 158,192 kB). Min MemAvailable is the clearer signal: off 3,053-3,122 MiB,
npu 2,551-2,571 MiB (**-550 to -570 MiB**).

Per-phase split (`decode_profile`, ms/token; off 2/3 average vs npu 1/2/3 average):

| Phase | off | npu | delta |
|---|---:|---:|---:|
| sampling_head (CPU head vs NPU head) | 32.376 | 18.715 | **-13.661** |
| routed_experts | 207.471 | 239.742 | +32.271 |
| other_dense | 54.136 | 68.318 | +14.181 |
| dense_qkvz | 43.762 | 55.754 | +11.992 |
| attn_linear_state | 28.733 | 33.255 | +4.522 |
| dense_ssm_out | 15.828 | 19.336 | +3.508 |
| ple_ffn_elem_emb | 11.695 | 15.121 | +3.425 |
| dense_attn_q | 12.747 | 15.215 | +2.469 |
| dense_attn_output | 6.510 | 7.913 | +1.403 |
| attn_value/softmax/scores + norms_hc | 0.764 | 0.943 | +0.179 |

CPU phases slowed by **+73.9 ms/token** total while the head saved only 13.7 ms.

### 7.2 Is the page-cache theory right?

**Yes.** The NPU context takes about 570 MiB of RAM (`min MemAvailable` drops
550-570 MiB; `KReclaimable` jumps from ~240 MiB to ~793 MiB, +553 MiB). During
NPU runs the model file pages are evicted: `RssFile` peaks 350-405 MiB lower
(1,868-1,891 vs 2,230-2,273 MiB), `Cached` after the run falls 530-610 MiB
(3,201-3,276 -> 2,570-2,579 MiB), and warm major faults rise from 1,281/token
average (9,182 and 11,318 over 8 tokens) to 1,518/token (10,866, 11,022, 14,539;
+18.5%). Every CPU phase is slower, which is the page-cache/UFS refault cost
predicted earlier. The effect is not huge enough to explain every millisecond
(UFS timing and CPU variance are also present), but the eviction is direct and
reproducible.

### 7.3 Fix attempts (each measured in a cooled pair)

| Attempt | Result | Verdict |
|---|---|---|
| Drop unused 512 MB context-binary file cache after load (`posix_fadvise(POSIX_FADV_DONTNEED)`) | off 489.3/424.2/436.9, npu 446.4/540.6/518.8 ms/token; Cached still fell ~630 MiB | No fix; the NPU context itself, not the file cache, is the pressure |
| mlock hot dense range 1,350 MiB (`off=7388 MB`) | `mlock rc=-1 errno=12 ENOMEM`; RLIMIT_MEMLOCK is 64 MiB | Rejected by 64 MiB budget |
| mlock 60 MiB of dense weights (within 64 MiB limit) | lock succeeded (100 ms), off 434.3, npu 498.4 ms/token | No benefit |
| `madvise(MADV_SEQUENTIAL)` on whole shard-1 mmap (9,300 MiB) | off 417.6, npu 667.3 ms/token | Hurts (readahead overfetch) |
| `madvise(MADV_WILLNEED)` on dense range (1,350 MiB) before loop | off 381.3, npu 499.2 ms/token; call 0.5 ms async | No benefit |
| Prefetch 64 MiB of shared-expert dense weights during NPU head (`madvise WILLNEED` at off 7388 MB each call) | off 364.5, npu 527.4 ms/token | Hurts |
| Release HTP context between tokens (`Q4_ACCEL_RELEASE=1`) | off 441.9, npu 3,733.9 ms/token; `init_ms=1,024`; reload ~1 s/token and `contextCreateFromBinary` failed after token 4 in this experimental path | Rejected: reload costs far more than the 14 ms head save |
| `Q4_RELEASE_CACHE=0` | off 569.6 (noisy), npu 470.2 ms/token; code path is only in SERVE, not BENCH | No effect on this benchmark |
| Smaller HTP context: existing W4 head (`head_w4a16r.bin`, 258 MB vs 512 MB) | off 439.1, **npu 400.4 ms/token (NPU wins by 38.7 ms, 8.8%)**; min MemAvailable 2,944 MiB vs ~2,630 for W8; major faults 8,453 vs 10,866-14,539; head 9.9 vs 33.7 ms | Footprint fix works for speed/memory, but **W4 quality fails** (RMS rel ~9.1%, argmax flipped 310 -> 11, top-5 changed; section 4) |

W8A8 was not built: its weights are still 8-bit, so the context footprint stays
512 MB; W4 is the only smaller existing context. Splitting the W8 head into
chunks and loading one chunk at a time would save memory only by reloading
contexts: measured context init is ~1.0 s per 512 MB binary (~0.25 s per
quarter), far above the 13.7 ms head save. A smaller graph buffer can recover at
most the ~58 MiB gap between the 512 MB binary and the ~570 MiB NPU allocation,
which is much less than the ~300 MiB footprint reduction that the W4 test shows
is needed to break even.

### 7.4 Conclusion and next step

The page-cache theory was right, but **no quality-preserving fix made the W8 NPU
head beat the CPU baseline end to end on the phone**. The only measurement that
flipped the sign was the 258 MB W4 context, and W4 fails logit parity. Per step
3, work stops here: dense layers were not moved to the NPU, no batched prefill
experiment was run, no KV/MoE kernel was changed, and production files were left
alone. Recommendation next: if the NPU head is still wanted, target a
quality-preserving head context below ~300 MB, for example group/blockwise W4,
or W4 only as a top-K prefilter followed by exact CPU Q4_K logits for those K
rows (the stored 8-token final logits show the CPU top-5 at W4 ranks 0,1,2,3,9,
so top-10/64 refinement is promising but needs a multi-token parity check).
Otherwise keep the CPU head: it is only 32 ms of a 430 ms token (7.4%), and the
largest next cost is still routed_experts (~207 ms, 48.8%), followed by dense
layers/other_dense (~54 ms) and dense_qkvz (~44 ms).

## 8. Quality path: blockwise W4, prefilter, and end-to-end test (2026-12-25)

### 8.1 Inputs and reference

I took **71 different real hidden states** from a GEN run with the current
`qwen4_stack` source: the first 64 token IDs of the quality prompt
(`qwen4_bench64.bin`, 256 bytes) with serial prefill (`Q4_PREFILL_BATCH=0`),
plus 7 decode states. `Q4_ACCEL_DUMP_X` wrote `x.0..x.70` (8,192 bytes each).
The CPU reference is the real Q4_K `output.weight` row (shard 1 absolute offset
9179947104, rows 248,320, cols 2,048) using `q4_matvec_q4k_q8` with q8_K
quantisation, through `tools/npu/head_ref.c`. It matches the existing Python
`ref_q8k.py` to maxabs 2.6e-6 with identical top-5 on `x.0`. Reference top-5
and argmax were stored for all 71 states.

### 8.2 Step 1: blockwise W4

For block size B (32, 64, 128 values, plus 256 as the only under-300 MB
candidate), each Q4_K row is split into 2,048/B K-blocks. Each block is a
separate MatMul `[1,B] x [B,248320]` with QNN per-row quantisation, which gives
one weight scale per B values, and the block products are summed. The ONNX
graph output is f32; QNN HTP still stores it as UFIXED16 with scale/offset,
which the wrapper converts to float32 (the same output format as the earlier
W4/W8 contexts). Built with `tools/npu/make_block_onnx.py` / `make_block_onnx_ext.py`
and the same converter flags as section 2, calibrated on the 64 real states
(`calib64.txt`). Quality was measured on the phone through `qnn_batch`
(`tools/npu/qnn_batch_main.c`) against the 71 CPU references:

| Variant | Blocks | Context bytes | NPU graph ms (71-state batch avg; first) | rms rel | cos | maxabs | raw argmax | raw top-5 set exact |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| per-row W4 old calib (W4r) | 1 | 258,592,768 | 23.3 (10.9) | 0.342301 | 0.93959635 | 9.6855 | 26/71 | 19/71 |
| per-row W4, 64-state calib | 1 | 258,592,768 | 24.5 (33.0) | 0.167565 | 0.98625028 | 9.4037 | 57/71 | 31/71 |
| block 32 | 64 | 780,800,000 | 127.5 (127.8) | 0.113907 | 0.99355966 | 1.6838 | 64/71 | 42/71 |
| block 64 | 32 | 390,205,440 | 69.1 (62.5) | 0.117646 | 0.99314904 | 1.7450 | 62/71 | 41/71 |
| block 128 | 16 | 322,281,472 | 43.4 (45.7) | 0.127086 | 0.99202257 | 2.1670 | 63/71 | 43/71 |
| block 256 | 8 | **288,374,784** | 30.8 (20.3); pair graph 17.1 | 0.136984 | 0.99074972 | 2.6853 | 59/71 | 37/71 |

**No W4 variant got argmax and top-5 exact on its own.** Block 32 had the best
raw quality but is 780.8 MB and 127.5 ms per head; block 128 is 322.3 MB (over
the 300 MB rule); block 64 is 390.2 MB. Only block 256 is under 300 MB
(288,374,784 bytes = 275 MiB / 288.4 MB). Per-row W4 is also not exact; wider
64-state calibration improved rms from 0.342 to 0.168 but is still lossy.

### 8.3 Step 2: prefilter plus exact CPU rescore

Added an env-gated hook in `blood/src/qwen4_accel.c` (`Q4_ACCEL_PREFILTER=N`, off
by default): after the NPU logits, it finds the top N indices, then recomputes
those N rows exactly with `q4_matvec_q4k_q8` on the real Q4_K weights
(`abs_off + row * 1152`, one row at a time) and replaces those logits. For N=32
and N=64, hybrid top-5/argmax over all 71 states:

| Variant | N=32 argmax / top-5 | N=64 argmax / top-5 | Other N |
|---|---:|---:|---|
| W4r old | 71/71 / 65/71 | 71/71 / 67/71 | N=256: 71/71 / 70/71 |
| W4r 64-state calib | 71/71 / 68/71 | 71/71 / 70/71 | N=256: 71/71 / 71/71 |
| block 32 | 71/71 / **71/71** | 71/71 / **71/71** | context 780.8 MB, graph 127.5 ms |
| block 64 | 71/71 / **71/71** | 71/71 / **71/71** | context 390.2 MB, graph 69.1 ms |
| block 128 | 71/71 / **71/71** | 71/71 / **71/71** | context 322.3 MB, graph 43.4 ms |
| block 256 | 71/71 / **71/71** | 71/71 / **71/71** | context 288.4 MB, graph 17.1 ms |

Live verification on the phone with `Q4_ACCEL_VERIFY=1` over the same serial
64-token GEN run (71 head calls) gave **71/71 argmax matches and 71/71 identical
top-5 lines for block 256 at both N=32 and N=64**; generated IDs were identical
to the CPU run (`198 63 19226 14 7561 466 1510 13715`). See
`bench/step32_pf_verify_gen.log` and `bench/step32_pf_verify_gen_n32.log`.
Old W4r `top-5` misses 4 states at N=64 and the 64-state W4r misses 1 state at
N=64 (N=256 is exact but costs 32 ms in the head because the 256 scattered
rows are read while model pages are evicted). So the only blockwise W4 context
that is both **under 300 MB and exact at N=32/64 over the 71 states is block
256**, using the prefilter plus exact CPU rescore.

Note: blocks 32/64/128 also pass prefilter quality, but their context sizes
violate the sub-300 MB rule and their multi-MatMul graph is slow (43-128 ms).
The multi-MatMul construction also explains why block 256 is smaller than block
128: each extra MatMul adds QNN per-block scale/weight overhead, so fewer
blocks = smaller context.

### 8.4 Step 3: end-to-end cooled pairs on the phone

Each pair is off/npu with 30 s cooling, same `Q4_THREADS=4 Q4_EXPERT_CACHE=0`,
8-token BENCH (`bench/npu_pair.sh`). Battery was 100% (Charging, and once Not
charging) and the script checked >=50% before each run. `graph` is
`q4_accel avg_ms` (graphExecute only, including no rescore); head is
`decode_profile sampling_head`; memory and faults are from the 250 ms sampling
script (`bench/step32_npu_pairs.log`):

| Pair (variant, N) | ms/token CPU -> NPU | delta | head CPU -> NPU | min MemAvailable CPU -> NPU (MiB) | min Cached CPU -> NPU (MiB) | max RssFile CPU -> NPU (MiB) | major faults/token CPU -> NPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| block 256, N=64 | 421.5 -> 445.4 | **+23.9** | 25.0 -> 24.1 | 3238 -> 2891 | 3018 -> 2556 | 2275 -> 1977 | 1270 -> 1331 |
| block 256, N=64 (repeat) | 350.4 -> 417.5 | **+67.1** | 33.0 -> 22.4 | 3240 -> 2929 | 3010 -> 2716 | 2298 -> 2082 | 900 -> 1121 |
| block 256, N=32 | 442.5 -> 477.8 | **+35.3** | 30.7 -> 21.3 | 3186 -> 2946 | 3105 -> 2808 | 2336 -> 2032 | 1615 -> 1205 |
| old W4r, N=64 (not exact) | 428.9 -> 401.0 | -27.9 | 32.9 -> 16.1 | 3218 -> 2964 | 3051 -> 2801 | 2269 -> 2093 | 1159 -> 1059 |
| W4r 64-cal, N=64 (not exact) | 380.1 -> 402.1 | +22.1 | 32.2 -> 15.4 | 3238 -> 2949 | 3024 -> 2690 | 2346 -> 1914 | 913 -> 1085 |
| W4r 64-cal, N=256 (exact) | 408.6 -> 423.7 | +15.1 | 33.1 -> 32.3 | 3252 -> 2840 | 2882 -> 2673 | 2246 -> 2041 | 1152 -> 1345 |

The block-256 NPU runs were **445.4, 417.5, 477.8 ms/token** (median 445.4,
> the 418.1 ms/token warm CPU baseline), and in every cooled pair the NPU was
slower than its paired CPU run (+23.9, +67.1, +35.3 ms/token). It still saves
some head time (head 21-24 vs CPU 25-33 ms) but the 288.4 MB context evicts
about 300-360 MiB of MemAvailable and ~250-460 MiB of cached/RssFile pages,
so routed experts and other CPU phases slow down enough to lose end to end.
The old W4r N=64 pair was the only NPU run that beat the CPU and the 418.1
baseline (401.0 ms/token), but it fails exact top-5 (67/71) and is not a quality
variant. W4r 64-cal exact N=256 lost its head saving to the 256-row rescore
(32.3 ms head) and was also slower than its CPU pair.

### 8.5 Conclusion and next step

**A sub-300 MB head context did keep the exact answer on the 71-state test:
block-256 blockwise W4 (288,374,784 bytes = 275 MiB) with N=32 or N=64
prefilter plus exact CPU rescore.** However, **the NPU head is not a win**: its
median cooled NPU time was 445.4 ms/token (vs 418.1 ms/token warm CPU baseline
and 350-442 ms/token paired CPU), all three cooled pairs were slower, and it
still causes page-cache pressure. The CPU head stays the default; `Q4_ACCEL=npu`
remains opt-in and `Q4_ACCEL_PREFILTER` is a test hook (off by default). No KV,
MoE kernel, llama.cpp pager, or boot script was changed. Production binaries
were untouched; test files changed on the phone were
`/data/local/tmp/q4android/qwen4_stack_npuprof` (overwritten with test binary
sha256 `75f04a9720cb6cd6669c8c224e005cb1b6026f3d86f22e142a6dc1bf5a46d7da`),
`/data/local/tmp/q4android/qwen4_stack_evalprof`, `/data/local/tmp/q4android/qnn_batch`,
and new contexts in `/data/local/tmp/qnn-poc/ctx/` (`head_b32r.bin`,
`head_b64r.bin`, `head_b128r.bin`, `head_b256r.bin`, `head_w4r64.bin`).

Next recommendation: for the NPU head to win, reduce both the graph time (the
block-256 graph is 17.1 ms vs 9.8 ms for the single MatMul per-row W4) and the
context footprint well below ~250 MB so it does not evict the MoE dense pages;
a fused blockwise MatMul or native blockwise W4 op would avoid the multi-MatMul
overhead. Otherwise, move to the next largest cost as planned: routed experts
(~207 ms, 48.8% of the token).
