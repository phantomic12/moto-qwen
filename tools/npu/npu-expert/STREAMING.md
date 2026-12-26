# Streamed expert weights on HTP: routing density, load cost, break-even

Date: 2026-12-26. Phone: `rtwo` (SM8550, Hexagon v73, Android 16), QAIRT
2.53.0.261127. Host for routing counts: Fedora `192.168.1.144` with
`blood/proj/bin/step38_final_16k`, model Qwen4-35B-A3B UD-IQ1_S, the same
20 KB PPL text used for `bench/step32_route.log`. Phone files are only under
`/data/local/tmp/qnn-expert/`. No engine, `start.sh` or model file changed.

## 1. Routing density (q4_prefill_moe_layer, expert-major grouping, Q4_MOE_ROUTE_STATS=1)

Runs: `Q4_PREFILL_BATCH=256` (4 chunks of 256 tokens) and `512` (2 chunks of
512 tokens), 1,024 tokens total each. Distinct experts per layer out of 256.
Raw logs: `results/routing_B256_moe_route.txt`,
`results/routing_B512_moe_route.txt`; 1024 from
`results/routing_B1024_moe_route.txt` (copied from `bench/step32_route.log`).
Note: the older `patches/qwen4-routing-trace.txt.gz` holds only 50 tokens
(2+2+13+14+4+15 single-token calls), too short for 256/512 chunks, so new
counts were measured with the engine.

| Batch | Chunks | Distinct experts/layer (avg) | min | max | Tokens per hit expert | Pairs/layer |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 4 | **143.66** | 77 | 211 | 14.26 | 2,048 |
| 512 | 2 | **172.99** | 122 | 222 | 23.68 | 4,096 |
| 1,024 | 1 | **202.40** | 161 | 238 | 40.47 | 8,192 |

Per-layer average distinct experts (out of 256), layers 0..39:

- **256**: 0:199.2 1:171.8 2:180.5 3:142.8 4:159.0 5:154.0 6:131.8 7:138.5
  8:151.0 9:147.5 10:126.8 11:138.8 12:139.0 13:149.8 14:198.0 15:116.5
  16:131.5 17:146.2 18:179.2 19:101.2 20:117.8 21:145.5 22:153.8 23:161.0
  24:101.8 25:128.0 26:160.0 27:120.5 28:133.8 29:140.2 30:146.8 31:115.2
  32:122.0 33:127.0 34:134.8 35:146.8 36:142.0 37:136.5 38:149.2 39:161.0
- **512**: 0:215.0 1:200.0 2:210.5 3:171.0 4:188.5 5:183.5 6:168.5 7:171.0
  8:185.0 9:180.0 10:160.5 11:171.5 12:161.5 13:174.5 14:221.0 15:149.5
  16:167.0 17:176.5 18:199.5 19:133.5 20:152.0 21:174.0 22:178.0 23:185.5
  24:129.0 25:157.5 26:181.5 27:153.0 28:163.5 29:171.0 30:176.5 31:145.5
  32:156.5 33:159.0 34:165.0 35:178.5 36:174.0 37:165.0 38:178.0 39:188.5

Meaning: a 256-token batch touches 56% of the 256 experts per layer on
average; a 512-token batch 68%; a 1,024-token chunk 79%. Each expert gets
only ~14 tokens at 256, ~24 at 512, ~40 at 1,024.

## 2. Context load, buffer fill, execute (W4 expert graph, ternary, 1.57 MB int4)

Tool: `qnn_expert_stream.c` on `/data/local/tmp/qnn-expert/bin`.
Raw logs: `results/stream3_256_r1..3.txt`, `results/stream3_512_r1..2.txt`,
`results/stream2_256.txt`, `results/stream_256.txt`, `results/stream_512.txt`.
All values are medians of the repeated runs in those logs (range in brackets).

| Step | B=256 | B=512 |
|---|---:|---:|
| plain context create (embedded weights, graph load) | 19.6 ms [14.3-47.0] | 15.3 ms [12.9-27.4] |
| external buffer: defer create + prop + alloc + memRegister | 0.8 ms [0.7-1.3] | 0.4 ms [0.2-0.7] |
| external buffer: `contextFinalize` (QNN copies/finalizes weights) | 36.1 ms [19.7-39.8] | 26.1 ms [22.4-26.9] |
| `contextFinalize` on a later context in the same process | 11.3 ms [9.4-12.9] | 8.8 ms [7.7-9.9] |
| `graphRetrieve` | 0.02 ms | 0.02 ms |
| copy 1.57 MB raw int4 from mapped file into buffer (`memcpy`) | 0.17 ms | 0.10-0.17 ms |
| copy 2 MiB prepared weights blob into buffer (`memcpy`) | 0.21 ms | 0.10 ms |
| execute only, embedded context (median of 10) | 1.59 ms [1.39-2.01] | 2.53 ms [2.43-3.21] |
| execute only, external buffer context | 2.36 ms [2.11-3.81] | 5.26 ms [2.72-6.18] |

What works and what does not:

- Filling the weights buffer with **raw int4 weights** does NOT work: execute
  returned `0x3eb` (QNN error) and the output was invalid. The buffer holds
  QNN's prepared weight format, not raw weights. Only QNN can write it, at
  `contextFinalize`.
- **Prepared-blob refill works bit-exactly.** One prepared external-weights
  graph executed with its buffer restored from a saved prepared copy gives
  byte-identical output; zeroing the buffer changes the output completely
  (maxdiff 65402/65535); loading an **expert-2** graph's prepared 2 MiB blob
  into the **expert-1** graph gives byte-identical expert-2 output
  (`maxdiff_vs_expert2=0.000`, `byte_equal=1`) at both B=256 and B=512, and
  restoring expert-1's blob returns expert-1 output exactly. So one prepared
  graph CAN serve any expert by copying a prepared 2 MiB blob into its weight
  buffer (0.10-0.21 ms), if that blob exists.
- The only measured way to produce a prepared blob from a context binary is
  `contextFinalize`: 8.8-36.1 ms per expert (median ~11 ms for a second
  context in the same process, ~26-36 ms for the first).
- A fresh process invocation is a fresh copy of the same graph: same tables
  apply (each repeated run created the context from the same binary).

## 3. Break-even with measured numbers

CPU reference: NEON float32, 4 threads, same weights/inputs: B=256 39.18 ms
(20.6 GMAC/s), B=512 76.16 ms (21.1 GMAC/s). Per-token rate ~0.151 ms.

NPU execute ext: 2.36 ms (B=256), 5.26 ms (B=512). Prepared-blob copy 0.21
ms; raw copy 0.17 ms (not usable); finalize per expert 11.3 ms (steady) or
36.1 ms (first) at B=256; 8.8 / 26.1 ms at B=512.

### Per expert, full batch (same work = one expert on all B tokens)

| Path | B=256 | ratio vs CPU 39.18 ms | B=512 | ratio vs CPU 76.16 ms |
|---|---:|---:|---:|---:|
| load by finalize (steady) + exec | 11.3+0.8+2.36 = 14.5 ms | **2.7x faster** | 8.8+0.8+5.26 = 14.9 ms | **5.1x faster** |
| load by finalize (first context) + exec | 36.1+0.8+2.36 = 39.3 ms | 1.0x (tie) | 26.1+0.8+5.26 = 32.2 ms | 2.4x faster |
| prepared blob copy + exec | 0.17+0.21+2.36 = 2.74 ms | **14.3x faster** | 0.17+0.10+5.26 = 5.53 ms | **13.8x faster** |

### Per layer at the real density (fixed-B graph runs all B tokens per expert)

CPU per layer uses the real grouped work, not distinct x B:
B=256 2,048 pairs = 6.44 GMAC -> 313 ms; B=512 4,096 pairs = 12.88 GMAC ->
610 ms; B=1024 8,192 pairs = 25.77 GMAC -> 1,221 ms (NEON 21.1 GMAC/s; the
engine log `moe_ms` is 1,363 ms/layer).

| Layer case | CPU NEON | NPU finalize path | NPU prepared-blob path |
|---|---:|---:|---:|
| B=256 (143.66 distinct) | 313 ms | 143.66 x 14.5 = 2,083 ms (6.7x slower) | 143.66 x 2.74 = 394 ms (1.26x slower) |
| B=512 (172.99 distinct) | 610 ms | 172.99 x 14.9 = 2,578 ms (4.2x slower) | 172.99 x 5.53 = 957 ms (1.57x slower) |
| B=1024 chunk (202.4 distinct, 512-token graph) | 1,221 ms | 202.4 x 14.9 = 3,016 ms (2.5x slower) | 202.4 x 5.53 = 1,119 ms (1.09x faster) |

Why: the only measured NPU graphs run 256 or 512 tokens, but each distinct
expert has only 14.3 tokens (B=256), 23.7 (B=512) or 40.5 (B=1024). Running a
full-batch graph per expert wastes 18x-23x compute at 256/512, and the QNN
finalize cost (11-36 ms) is 65-210x the raw weight copy (0.17 ms).

### Whole 1,024-token chunk (40 layers, real counts)

- CPU NEON: 40 x 1,221 ms = **48.8 s** (engine measured `moe_ms` = 54.5 s).
- NPU finalize path (512-token graph): 40 x 3,016 ms = **120.6 s** (2.5x
  slower than NEON, 2.2x slower than the engine).
- NPU prepared-blob path (512-token graph): 40 x 1,119 ms = **44.8 s**
  (1.09x faster than NEON, 1.2x faster than the engine) -- but needs a
  prepared 2 MiB blob per expert (202 x 2 MiB = 404 MiB per layer staged;
  256 x 40 x 2 MiB = 20.5 GB for the model), which does not fit the 7.1 GiB
  phone and the 250 MB context rule; reading 16 GB of blobs per chunk from
  UFS at the measured 7.9 GB/s adds 2 s minimum.

## 4. Verdict and one-layer prototype

**A streamed design does not beat the CPU pager with the measured load path.**
Per expert on a full 256/512-token batch the NPU wins (2.7-5.1x with QNN
finalize, 14x with a prepared blob), but the real layer density is only
14-24 tokens per expert, so a fixed-batch graph wastes 18-23x compute and the
per-layer result is 4-7x slower with finalize and 1.3-1.6x slower with blob
copy at 256/512. On a 1,024-token chunk it is 2.5x slower with finalize and
only 1.09x faster with a prepared-blob cache that needs 20.5 GB and does not
fit RAM. Per step 4 ("if it loses, stop there"), the one-layer streamed
prototype was not run. Exact reasons with numbers:

1. Raw int4 fill of the external buffer fails (`rc=0x3eb`); weights must be in
   QNN prepared format (2 MiB per expert).
2. Producing that format costs 8.8-36.1 ms per expert (`contextFinalize`):
   2,083-3,016 ms/layer vs 313-1,221 ms CPU per layer.
3. Loaded without finalize, the prepared-blob path still loses at B=256/512
   (1.26x/1.57x slower) because a fixed 256/512-token graph runs 18-23x more
   MACs than the tokens routed to each expert.
4. A small-batch graph sized to ~16-40 tokens per expert was not measured;
   scaling execute time from the measured 512-token graph suggests it could
   help, but the finalize cost alone (11.3 ms x 143.66 = 1.62 s/layer at
   B=256) still loses 5x without a 20.5 GB prepared-blob cache.

## 5. Small and multi-shape graphs (2026-12-26, second test)

Question: the previous waste was the fixed batch (256/512), not the NPU. Test
small graphs (B=8, 16, 32, 64) and several shapes in one context with
`weight_sharing_enabled`. Measure only; no layer prototype.

### Inputs and accuracy

Real activation source: `/home/yoav/npu-work/moe_l11_x.bin` ([128,2048]
float32 layer-11 activations from a 128-token prompt). For B=8/16/32/64 the
first B rows are used as the graph input and as the converter calibration
data (`make_small_inputs.py`). Weights are the same ternary expert
(`expert_b256_weights.f32`, sha256 `34d31bb3...`, identical for all shapes).

CPU NEON reference on the same dequantized inputs (`ref_small_b*.txt`):
B=8 3.287 ms, B=16 5.391 ms, B=32 6.999 ms, B=64 11.343 ms (thread overhead
dominates at small B; 7.7-17.7 GMAC/s).

Accuracy of the NPU output against CPU NEON (`compare_small.py`):

| B | max abs diff | mean abs diff | rel L2 | multi ws == single | plain == ext |
|---:|---:|---:|---:|---|---|
| 8 | 0.00114 | 0.000199 | 0.0007 | exact | exact |
| 16 | 0.00122 | 0.000203 | 0.0007 | exact | exact |
| 32 | 0.00142 | 0.000203 | 0.0006 | exact | exact |
| 64 | 0.00142 | 0.000203 | 0.0006 | exact | exact |

`max|x|=6.60`, `max|y_ref|=2.03-2.13`, `rms_ref=0.38-0.41`. The multi-shape
graph output is byte-identical to the single-shape graph output at each B.

### 1. Single expert, single shape, embedded weights (`results/small_b*.txt`)

Medians of 30 executes, 1st execute in brackets:

| B | execute median | per token | GMAC/s | first exec | context binary |
|---:|---:|---:|---:|---:|---:|
| 8 | **0.755 ms** | 94.35 us | 33.3 | 1.921 ms | 1.598 MiB |
| 16 | **0.766 ms** | 47.86 us | 65.7 | 2.078 ms | 1.605 MiB |
| 32 | **0.848 ms** | 26.51 us | 118.7 | 3.340 ms | 1.609 MiB |
| 64 | **0.969 ms** | 15.14 us | 207.8 | 3.308 ms | 1.609 MiB |

Execute time is nearly flat from B=8 to B=64: about 0.7-0.75 ms of fixed
per-call cost plus ~2.2 us/token. Per-token cost falls 6.2x from B=8 to B=64.
For comparison, B=256 embedded was 1.59 ms (same graph family).

### 2. Multi-shape context with weight sharing (`results/multi_ws*.txt`)

One context binary holds 4 graphs (`expert_b8_w4`, `expert_b16_w4`,
`expert_b32_w4`, `expert_b64_w4`) with `weight_sharing_enabled: true` and
`weight_sharing_channel_tile_size: 128` (`make_small_contexts.sh`).

| Variant | context binary | external weights buffer | create/finalize |
|---|---:|---:|---|
| 4 single-shape contexts (sum) | 6.435 MB (4 x ~1.60 MiB) | 4 x 2 MiB = 8 MiB | 20.8 ms first finalize (B=8) |
| multi-shape, no sharing | 6.697 MB (6.387 MiB) | 8 MiB (8.000 MiB) | finalize 68.8 ms |
| **multi-shape, weight sharing** | **1.892 MB (1.805 MiB)** | **6 MiB (6.000 MiB)** | finalize 59.5 / 57.0 / 39.3 ms first; 54.6 / 52.8 / 55.2 ms later contexts in same process |

So weight sharing works and removes duplicate weight copies: the binary drops
from 6.70 MB to 1.89 MB (save 4.80 MB, 3.5x smaller), and the external weights
buffer is 6 MiB instead of 8 MiB (save 2 MiB, 25%). It is **not flat** at
2 MiB: the prepared weights buffer is 6 MiB for 4 shapes, not 2 MiB. Sharing
reduces the prepared blob for 4 shapes from 8 MiB to 6 MiB.

Execute medians (50 iterations, 3 runs; ranges in parentheses):

| shape | multi ws embedded | multi ws external buffer | single-shape embedded |
|---:|---:|---:|---:|
| B=8 | 0.78-0.79 ms | 0.91-0.93 ms | 0.755 ms |
| B=16 | 0.78-0.85 ms | 0.87-0.89 ms | 0.766 ms |
| B=32 | 0.80-0.87 ms | 0.93-0.95 ms | 0.848 ms |
| B=64 | 0.88-0.89 ms | 1.08-1.13 ms | 0.969 ms |

Multi-shape execute is within ~0.05-0.2 ms of single-shape execute. One
multi-shape context gains nothing in execute time; it only saves binary size
and weights-buffer size.

### 3. Corrected break-even with bucketing (`break_even_small.py`)

Bucketing: routing logs (`results/routing_B*_moe_route.txt`) only print the
per-layer distinct count and the average tokens per hit expert, not a
per-expert histogram. So each expert is bucketed at the logged average:
14.26 tokens -> B=16 at 256; 23.68 -> B=32 at 512; 40.47 -> B=64 at 1,024.
If the real distribution is uneven, some experts move to the next larger
shape, so these times are the best case for the NPU.

Inputs: multi-shape execute embedded 0.80 / 0.83 / 0.89 ms; external 0.89 /
0.94 / 1.10 ms; 6 MiB prepared blob copy 0.68 ms (measured 9.25 GB/s); QNN
`contextFinalize` for the multi-shape context 54.4 ms steady (39-76 ms first).

| Layer case | CPU NEON | exec only (weights resident) | prepared blob copy + exec | finalize + exec |
|---|---:|---:|---:|---:|
| 256 chunk: 143.66 experts x B16, 14.3 tok each | 313 ms | 114.9 ms (**2.72x faster**) | 225.5 ms (**1.39x faster**) | 7,943 ms (25.4x slower) |
| 512 chunk: 172.99 experts x B32, 23.7 tok each | 610 ms | 143.6 ms (**4.25x faster**) | 280.2 ms (**2.18x faster**) | 9,573 ms (15.7x slower) |
| 1,024 chunk: 202.4 experts x B64, 40.5 tok each | 1,221 ms | 180.1 ms (**6.78x faster**) | 360.3 ms (**3.39x faster**) | 11,233 ms (9.2x slower) |

Whole chunk (40 layers):

| Chunk | CPU NEON (engine) | exec only | prepared blob copy + exec | finalize + exec | blob read from storage per chunk |
|---|---:|---:|---:|---:|---:|
| 256 tokens | 12.52 s (13.9 s) | 4.60 s | 9.02 s | 317.7 s | 33.7 GiB |
| 512 tokens | 24.4 s (27.2 s) | 5.74 s | 11.21 s | 382.9 s | 40.5 GiB |
| 1,024 tokens | 48.8 s (54.5 s) | 7.21 s | 14.41 s | 449.3 s | 47.4 GiB |

Bucketing removes the 18-23x wasted MACs: execute-only time drops from
2,083-3,016 ms/layer to 115-180 ms/layer, 2.7-6.8x faster than CPU NEON.
But weights must get into the NPU buffer. Two real paths:

- **QNN finalize per expert** (54.4 ms): 7.9-11.2 s/layer, 9-25x slower than
  CPU. Dead unless the blob already exists.
- **Prepared blob copy** (0.68 ms copy + 0.89-1.10 ms exec): 226-360 ms/layer,
  1.4-3.4x faster than CPU, **if the blob is already in RAM**. The blob is
  6 MiB per expert; one layer at 256 needs 862 MiB (fits the ~3.1 GiB
  MemAvailable), one chunk of 1,024 tokens touches 33.7 GiB across 40 layers
  (does not fit RAM). Reading 33.7-47.4 GiB from UFS per chunk at the
  measured fresh-read rate 0.2-0.9 GB/s adds 36-230 s per chunk (at 0.5 GB/s:
  72 s for 256, 87 s for 512, 102 s for 1,024), which makes the chunk slower
  than CPU NEON again (blob copy 9-14 s + read 36-102 s vs 12.5-48.8 s).

### 4. Prepared blob cost and phone storage

| Design | blob per expert | per layer (143.66 experts, 256) | per layer (172.99, 512) | all 40 layers (10,240 experts) |
|---|---:|---:|---:|---:|
| single shape (2 MiB) | 2 MiB | 287 MiB | 346 MiB | **20.0 GiB** |
| multi-shape ws, 4 shapes | 6 MiB | 862 MiB | 1,038 MiB | **60.0 GiB** |
| multi-shape no sharing, 4 shapes | 8 MiB | 1,149 MiB | 1,384 MiB | 80.0 GiB |
| 4 separate single-shape contexts | 8 MiB | 1,149 MiB | 1,384 MiB | 80.0 GiB |

Phone free storage (`adb shell df -h /data`): **422G free** of 465G (43G used,
10%). So 20.0 GiB (single shape) and 60.0 GiB (multi-shape ws) both fit on
disk. Correction to section 4 above: the old 20.5 GB fit storage too; the
real limit is RAM (MemAvailable ~3.0-3.1 GiB during the test, 7.1 GiB total
phone RAM), not storage. Neither 20 GiB nor 60 GiB fits RAM, so blobs must be
generated once (finalize 54.4 ms multi-shape / 11.3 ms steady single-shape)
and cached on disk, then read per chunk at UFS speed; that read is what kills
the per-chunk time.

### Verdict (second test)

Small shapes fix the compute waste: at real density the multi-shape graphs run
in 0.80-0.89 ms per expert (B16/B32/B64), and execute-only is 2.7-6.8x faster
than CPU NEON. Multi-shape weight sharing works (context 6.70 MB -> 1.89 MB,
weights buffer 8 -> 6 MiB) but does not make the blob flat. The remaining
cost is load: finalize 54 ms is dead, and prepared-blob copy wins 1.4-3.4x
only while the 6 MiB blobs are RAM-resident (862 MiB per layer, 33.7-47.4 GiB
per chunk, so UFS reads add 36-230 s/chunk). No layer prototype was built, per
instruction. Next question for Yoav: is there a way to keep the per-layer 862
MiB blob set in RAM across repeated prefill chunks, or to stream blobs over
UFS faster than 0.5 GB/s?

## 6. Single-shape streaming with real UFS bandwidth (2026-12-26, third test)

Question: the 6 MiB multi-shape blob killed the read side. Go back to one
2 MiB shape per expert, measure real sequential UFS read, recompute, and run
one full layer for a 256-token batch.

### 1. Real sequential read bandwidth (`readbench.c`, `run_bw.sh`, `results/bw_out.txt`)

`readbench` reads with an 8 MiB buffer, calls `posix_fadvise(DONTNEED)` before
each pass so every pass is cold (no root needed), and reports 1e9 B/s. Files
were written under `/data/local/tmp/qnn-expert/data` and removed after the test.

| File | pass 1 | pass 2 | pass 3 | GB/s |
|---|---:|---:|---:|---:|
| 256 MiB | 178.8 ms (1.501) | 170.2 ms (1.577) | 171.5 ms (1.565) | **1.50-1.58** |
| 862 MiB | 513.8 ms (1.759) | 509.0 ms (1.776) | 425.1 ms (2.126) | **1.76-2.13** |
| 16 GiB | 10969.7 ms (1.566) | 11430.5 ms (1.503) | 10962.4 ms (1.567) | **1.50-1.57** |

The earlier 0.2-0.9 GB/s number was open/seek/cache noise on small files. Real
sequential read is **about 1.55 GB/s** (use 1.5-1.7 GB/s below).

### 2. Single-shape design with real routing

Shape fits the average tokens per expert: B=16 for 256, B=32 for 512, B=64 for
1,024. One shape per expert, overflow experts run another pass of the same
graph. Blob = 2 MiB per expert (16-bit prepared weights, measured for B=16).

Real routing from new layer-11 dumps (`moe_l11_256.ids` from a 256-token engine
run, `moe_l11_1024.ids` from a 1,024-token run, `dump_l11_*.log`):

| Batch | Pairs | Distinct | Avg tok/expert | Min | Max | Shape | Passes | Passes/expert | Overflow experts |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 2,048 | 152 | 13.47 | 1 | 99 | B16 | 233 | 1.533 | 40 |
| 1,024 | 8,192 | 192 | 42.67 | 1 | 287 | B64 | 260 | 1.354 | 43 |

Per-chunk estimate (`break_even_single.py`) with the per-layer averages
143.66 (256) and 202.40 (1,024), pass factor from layer 11, 2 MiB blob copy
0.227 ms (9.25 GB/s), ext execute 0.89 ms (B16) / 1.10 ms (B64), read 1.55 GB/s,
CPU NEON 313 / 1,221 ms per layer, chunks 12.52 / 48.8 s (engine 13.9 / 54.5 s):

| Chunk | Blob per layer | Blob per chunk | Read (1.55 GB/s) | Exec | Copy+prep+acc | Total | vs CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256 | 287 MiB | 11.22 GiB (12.05 GB) | 7.77 s | 7.84 s | 2.21 s | **17.83 s** | 1.42x slower |
| 512 | 346 MiB | 13.51 GiB (14.51 GB) | 9.36 s | 9.43 s | 2.67 s | **21.46 s** | 1.14x faster |
| 1,024 | 405 MiB | 15.81 GiB (16.98 GB) | 10.95 s | 12.06 s | 3.23 s | **26.24 s** | 1.86x faster (engine 2.08x) |

Reading full 512 MiB per-layer files (one file per layer, 256 experts in order)
takes 13.85 s per chunk at 1.55 GB/s. Without overlap: 23.91 / 25.96 / 29.14 s
(1.91x slower / 1.06x slower / 1.67x faster than CPU). With a two-layer double
buffer overlapping read and compute: 13.85 / 13.85 / 15.29 s (1.11x slower at
256, 1.76x / 3.19x faster at 512 / 1,024).

### 3. Packing and double buffer

- Packing is easy: each layer is one file of 256 blobs x 2 MiB = 512 MiB
  (`layer_00.bin` .. `layer_39.bin`, 20 GiB total on disk). Each layer is then
  one sequential stream read. Cost: a full file reads 512 MiB per layer while
  only 287-405 MiB (143-202 experts) are needed, so 107-225 MiB/layer extra.
- Two full layer buffers = 2 x 512 MiB = **1.0 GiB** (the 1.7 GiB figure was two
  multi-shape layers of 862 MiB). Even the touched working set is only 574 MiB
  at 256. Both fit the ~3.0-3.1 GiB MemAvailable (phone total RAM 7.1 GiB).

### 4. One full layer on the NPU, 256-token batch (layer 11, real data)

Built because the single-shape path beats the CPU on the 1,024-token chunk.
Tool: `qnn_layer.c` (`qnn_layer genblob`, `qnn_layer run`). Input: real
`moe_l11_256.x` (256x2048), `.ids` (256x8), `.w` (256x8); all 152 used
experts, B=16, 233 passes (40 overflow experts), each expert blob read with
`pread` from `layer_blobs.bin` (512 MiB file, 256 x 2 MiB copies of the one
ternary expert blob; page cache dropped before each run), copied into the HTP
weights buffer, graph executed, gate-weighted output scattered back.
RAM: VmRSS peak 20.7 MB, MemAvailable 3.04-3.13 GiB. One-time setup
(create + finalize 36-41 ms) excluded from wall; blob read, copy, quantize,
execute and accumulate are inside wall.

Median of 3 runs (`results/npu_layer_l11_recal_r1..3.txt`, `genblob_b16_recal.txt`):

| Part | ms | Share |
|---|---:|---:|
| blob read from disk (304.0 MiB, 152 x 2 MiB) | 397 (378-401) | 62% |
| copy blob into weights buffer | 30 | 5% |
| quantize and pack batches | 22 (21-31) | 3% |
| execute 233 calls (0.76-0.82 ms/call) | 181 (177-190) | 28% |
| scatter/accumulate | 7 | 1% |
| **wall per layer** | **643 (618-652)** | 100% |

CPU NEON paged reference for the same 256-token layer: 313 ms (6.44 GMAC at
20.6 GMAC/s). So one layer takes 643 ms on NPU vs 313 ms CPU, **2.05x slower**;
40 layers would be 25.7 s vs 12.52 s. The measured read rate in the layer tool
is only 0.79-0.84 GB/s (not 1.55) because it does 2 MiB preads from a 512 MiB
file one expert at a time; a sequential per-layer stream with double buffering
would remove that cost (13.9 s per 256 chunk estimate, still 1.11x slower than
CPU).

Accuracy against the CPU NEON reference (`layer_ref.c`, same weights, same
quantized-dequantized inputs, real routing; `compare_layer.py`):
**max_abs = 0.146740, mean_abs = 0.001136, rel_L2 = 0.026124**, max|ref| = 2.0023,
rms_ref = 0.2967. 245 of 256 tokens have max_abs <= 0.002; 11 tokens reach
0.002-0.147 with the NPU expert output 0.85-0.98x of the reference (e.g. token
248: slope 0.8489, all dims). Those tokens have larger hidden activation peaks
(up to 5.6 vs 3.0 typical). Rebuilding the graph with 128 calibration rows
(`remake_b16_calib.sh`) gave the same error (0.146740), so it is fixed-range
16-bit activation quantization on outlier rows, not calibration or the
gather/scatter logic (gate-weight sums match exactly, `[wsum] bad_tokens=0`).
Note: all 256 experts use the same synthetic ternary weights (one prepared
blob copied 256 times), so the reference is y*sum(gate) and a real per-expert
check was not possible with this data.

### Verdict (third test)

Single-shape streaming wins on a 1,024-token chunk (26.2 s without overlap,
15.3 s with a 1.0 GiB double buffer vs 48.8 s CPU) and on 512 with overlap
(13.9 vs 24.4 s), but **loses on a 256-token chunk** (17.8 s without overlap,
13.9 s with sequential double buffering vs 12.52 s CPU) and the measured
256-token layer prototype is 643 ms vs 313 ms CPU (2.05x slower). Per-expert
2 MiB blobs are 20.0 GiB total and fit the 422G free storage; double buffering
fits RAM. Main gap: 2 MiB pread per expert drops read to 0.8 GB/s, and the
real pass factor (1.53x at B16) raises compute above the 152-expert estimate.

## 7. Per-token activation scaling test (2026-12-26, fourth test)

Goal: fix the 0.147 error on 11 of 256 tokens with per-token input scaling:
scale each token row before the graph and divide the output back. Tested on
the layer-11 256-token prototype with the existing B16 context and synthetic
weights (`qnn_layer ... tokscale 0|1`, reference = raw float32 NEON, no graph
quantization).

| Mode | max_abs | mean_abs | rel_L2 |
|---|---:|---:|---:|
| off (fixed input range) | 0.146881 | 0.001141 | 0.026124 |
| on, row scaled so maxabs = 1.0 | 1.389292 | 0.044475 | 0.241981 |
| on, row scaled so maxabs = T (graph positive limit 3.289) | 1.376674 | 0.222982 | 0.933248 |

Cost of the scaling code: token maxabs scan 4.4 ms per layer (1.9 ms off);
prep+acc 45.5 ms on vs 54.6 ms off (noise-dominated), so the extra arithmetic
is under 1 ms per layer. Per call it is two multiplies per element of the row.

**The proposed scaling does not work, for a mathematical reason.** The expert
MLP is not linear: `y = Wd * (silu(Wg x) * (Wu x))`. Scaling the input row by s
changes `silu(Wg s x)`, so `y(s x)` is not `s y(x)` and the output cannot be
divided back by s. Measured: scaling a row by 0.5 changes the output to
0.34x, not 0.5x. The two on-modes above are worse than no scaling for this
reason.

Where the error really comes from (isolation tests, single expert B16, row
248 and row 0 against NEON):

| Input | NPU/NEON slope | max_abs | max\|ref\| |
|---|---:|---:|---:|
| row 248 as is | 0.8489 | 0.1468 | 2.03 |
| row 248 x 0.5 | 0.9996 | 0.0007 | 0.336 |
| row 248 x 0.25 | 0.9993 | 0.0006 | 0.083 |
| row 0 x 2.0 | 0.5802 | 4.6559 | 6.787 |

The input row is not clipped: row 248 has max abs 1.44, well inside the input
range -6.6..+3.29. Scaling the row down by 0.5 makes the NPU match NEON to
0.0007, and scaling row 0 up by 2 makes it clip badly. So the clipping is on
an internal activation tensor (gate/up/h reaches 5.6 on row 248 vs 3.0 on row
0), not on the input. Per-token input scaling cannot fix an internal tensor.
A valid fix needs either per-token range control inside the graph (scaled
hidden tensor and scale input) or a wider activation range for that tensor
(which the instruction rules out); broader calibration (128 rows) did not
change the error. Steps 2-4 (152 real-weight blobs, 1,024 run, layer-file
double buffer) were not started because the error fix did not reach 0.002;
the 1,024-token accuracy target is not proven.

Cleanup: removed `layer_blobs.bin` (512 MiB), temp blobs and test outputs from
`/data/local/tmp/qnn-expert/data`. `/data` free after cleanup: **422G of 465G**.

## 8. FP16 activations with int4 weights: build gate (2026-12-26, fifth test)

Tried to build option (c): the same ternary expert graph with int4 weights and
float16 activations, batch 16, using `qnn-onnx-converter` from QAIRT 2.53.

| Converter flags (with calibration list unless noted) | Activation tensor datatypes in output |
|---|---|
| `--float_bitwidth 16 --weights_bitwidth 4 --use_per_row_quantization` | UFIXED_POINT_8 (8-bit) |
| `--float_bitwidth 16 --weights_bitwidth 4 --act_bitwidth 16 --use_per_row_quantization --restrict_quantization_steps "-0x8000 0x7F7F"` (current W4A16 path) | UFIXED_POINT_16 (int16) |
| `+ --keep_weights_quantized` (same flags) | still UFIXED_POINT_16 |
| no calibration list, `--float_bitwidth 16` | FLOAT_16 (pure FP16 graph, weights also FP16) |
| no calibration list, `--float_bitwidth 16 --weights_bitwidth 4 --keep_weights_quantized` | still FLOAT_16; log says "Skipping quantization, no input_list provided" |

The SDK docs (`HtpOpDefSupplement.html` for MatMul) say the only supported
way to run FP16 activations with quantized 2/4/8-bit weights on HTP is
`QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK` (FP16-activation Block
Quantization): weight tensor 2D, block size multiple of 8 for 4-bit. The
converter CLI options above do not emit that encoding, and the mixed-precision
docs say that for MatMul any float override on the op makes the whole op float,
so per-op `activation_encodings` overrides cannot make a W4-weight/FP16-activation
MatMul either. Getting W4 + FP16 needs the block-encoding override path (DLC
`qairt-converter`/`qairt-quantizer` JSON with `bwFloatBlockEncoding`), which
is not wired in our scripts.

So gate 1 (fp16 execute time vs int16) and gate 2 (accuracy on real rows) were
not reached: no W4+FP16 expert graph could be built with the current converter
CLI. Nothing was run on the phone; no blobs were made; `/data` stays 422G free.

## 9. Hidden-tensor range fix from real activations (2026-12-26, sixth test)

Measured true float32 ranges of every activation tensor of the synthetic
expert on the real 256-token layer-11 batch (`moe_l11_256.x`) and compared
them with the graph defaults (calibrated on 128 rows of `moe_l11_x`):

| Tensor | Graph default min/max | Real 256-row min/max | Changed |
|---|---|---|---|
| x | -6.5996 / 3.2892 | inside | no |
| gate | -3.6720 / 3.8630 | -4.3164 / 4.4743 | **yes** |
| up | -3.5441 / 4.2691 | -3.5372 / 3.7290 | no |
| sig | 0.0000 / 1.0000 | 0.0132 / 0.9887 | no |
| silu | -0.2785 / 3.7835 | -0.2785 / 4.4238 | **yes** |
| h | -4.5582 / 3.9468 | -4.8996 / 5.5782 | **yes** |
| y | -2.1313 / 2.1083 | -1.9397 / 2.0025 | no |

Built `expert_b16_w4_fix` with the same W4A16 flags plus
`--quantization_overrides encodings_fix.json` (AIMET format; the three changed
tensors set to bitwidth 16 with the real min/max). `net.json` confirms only
those three have `is_overridden=true` and the new ranges; all other tensors
keep their defaults.

Single-expert layer prototype, 256-token layer 11 (synthetic weights, real
routing and activations), CPU reference = raw float32 NEON, 3 runs:

| Version | max_abs | mean_abs | rel_L2 | worst token | row 248 | row 0 |
|---|---:|---:|---:|---|---:|---:|
| before (default ranges) | 0.146881 | 0.001141 | 0.026124 | 0.1469 | 0.1467 | 0.0010 |
| **after (gate/silu/h real ranges)** | **0.001498** | **0.000232** | **0.001001** | token 28, 0.001498 | 0.001301 | 0.001039 |

After the fix **0 of 256 tokens exceed 0.002** (gate passed). Separate
single-expert row runs failed to launch because the generator lacked numpy in
the plain shell; the per-token values above come from the full layer run.
Layer wall time with the fix: 437-461 ms (read 243-267 ms at 1.19-1.31 GB/s,
exec 159-161 ms, 233 calls at 0.685 ms).

Step 3 (152 real-weight blobs, real-weight layer, 1,024-token double-buffer
stream) was **not done in this turn**; it needs the IQ2XXS down-weight
de-quantization and 152 expert contexts, plus a check that real experts share
activation scales when blobs are swapped. Blobs made for this test were
removed; `/data` stays 422G free.

## Files

- `readbench.c`, `run_bw.sh`, `build_readbench.sh` - cold sequential read test
- `qnn_layer.c`, `build_layer.sh`, `layer_ref.c`, `compare_layer.py` - full layer
  streaming tool and CPU NEON reference
- `dump_l11_256.sh`, `dump_l11_1024.sh`, `remake_b16_calib.sh` - real routing dumps
- `break_even_single.py` - single-shape chunk estimates
- `qnn_expert_stream.c`, `build_stream.sh` - load/finalize/refill/swap tool
- `qnn_multi_main.c`, `build_multi.sh` - multi-graph evaluator / ext-buffer query
- `make_small_contexts.sh`, `make_small_inputs.py`, `compare_small.py`,
  `break_even_small.py` - small/multi-shape build, accuracy, break-even
- `make_expert2.sh` - second ternary expert graph for the swap test
- `pack_ternary_i4.py` - raw int4 pack (1,572,864 B) used for the copy test
- `density_analysis.py` - parses `moe_route` logs into per-layer counts
- `results/routing_B*_moe_route.txt`, `results/stream*.txt`,
  `results/small_b*.txt`, `results/multi_ws*.txt`, `results/ref_small_b*.txt` - raw logs

## 10. Real-weight single-expert check: gate FAILED (2026-12-26)

Built `real_b32_e45` (expert 45 of layer 11, real IQ1_S gate/up and IQ2_XXS
down weights, B32, real activation ranges from 256 rows: x [-6.335, 2.306],
gate [-2.021, 1.781], up [-1.818, 1.800], sig [0.117, 0.856], silu [-0.278,
1.524], h [-1.858, 1.270], y [-0.009, 0.012]). Context build wall time 3.26 s
(converter + model lib + HTP context); context 1,687,552 bytes; prepared blob
2,097,152 bytes (2 MiB, finalize 10.7 ms). Ran expert 45 on the first 32 real
tokens routed to it (tokens 30, 37, 38, 41, ...) and compared against float32
CPU reference on the same de-quantized weights:

| metric | value |
|---|---:|
| max_abs | 0.003006 |
| mean_abs | 0.000266 |
| rel_L2 | 0.220811 |
| execute | 0.818 ms median (25.57 us/token, 123.0 GMAC/s) |

Gate (rel_L2 <= ~0.01, max_abs <= 0.01) **FAILED** on real weights.

Cause: weight quantization, not activations or de-quantization. A numpy
simulation of per-row W4 quantization on the same de-quantized weights gives
max_abs 0.002980, rel_L2 0.220817, matching the NPU result. Real IQ1_S and
IQ2_XXS rows have block scales that vary across the row (row absmax medians:
gate 0.0837, up 0.0809, down 0.00250), so one W4 scale per row is too coarse.
Down weights look plausible (RMS 0.00072, max 0.00849; y RMS 0.00152, so the
small y range comes from real down scales, not from a scale bug). The
de-quantized down weights were not independently compared with the CPU pager
in this turn; the layout matches GGUF dims/types and the NPU matches the W4
simulation. Activation ranges for this expert are much smaller than the
synthetic case, so the shared-range issue did not block this test.

Next step would be weight encoding (8-bit weights or block-float weight
encoding), not more activation-range tuning. No 152-expert layer or 1,024-token
stream was run. Test files removed; `/data` free after cleanup.

### 10b. Weight encoding simulation for real expert 45 (2026-12-26)

Expert 45, first 32 real tokens, de-quantized IQ1_S/IQ2_XXS weights, float32
NEON reference. Nearest symmetric rounding, clamp to [-qmax-1, qmax] (W4
[-8, 7], W8 [-128, 127]); scale = row absmax / qmax (W8, W4 per-row) or
block absmax / 7 for block sizes 32 and 16 along the row:

| Encoding | max_abs | mean_abs | rel_L2 | Gate (<=~0.01) |
|---|---:|---:|---:|---|
| W8 per-row | 0.000146 | 0.000014 | 0.012044 | borderline miss (20% over; max_abs passes) |
| W4 block 32 | 0.001787 | 0.000209 | 0.176153 | fail |
| W4 block 16 | 0.001033 | 0.000142 | 0.119086 | fail |

W4 per-row (previous turn) was 0.220811, so 32/16-value blocks help but are
still far from the gate. No encoding meets the strict 0.01 gate; W8 per-row is
closest and the only usable option.

Blob and 1,024-token chunk budget (40 layers, 192 experts/layer; 3,145,728
params/expert; read = 192 blobs/layer; execute from measured 123 GMAC/s on
B32 = 38.65 GMAC/layer padded to B64, 1,546 GMAC total => 12.57 s, 0.314 s/layer):

| Encoding | blob/expert | chunk read | read @1.55 GB/s | execute est | total with double buffer |
|---|---:|---:|---:|---:|---:|
| W4 per-row (measured) | 2 MiB | 16.1 GB | 10.4 s (0.26 s/layer) | 12.6 s | ~12.9 s (exec-bound) |
| W4 block32 (raw est) | 1.97 MB raw (+ scales) | ~15.5 GB | ~10.0 s | 12.6 s | fails accuracy |
| W4 block16 (raw est) | 2.36 MB raw (+ scales) | ~18.5 GB | ~11.9 s | 12.6 s | fails accuracy |
| W8 per-row (raw 3.16 MB, blob likely 4 MiB) | 4 MiB (est) | 32.2 GB | 20.8 s (0.52 s/layer) | 12.6 s | ~21 s (read-bound) |

W8 doubles the bytes and makes the stream read-bound: about 21 s against the
CPU chunk's 48.8 s (2.3x faster) instead of about 13 s for W4. If the packed
blob is 3.16 MB rather than 4 MiB, read is 15.7 s and total ~16 s. W8 execute
is assumed equal to W4 GMAC/s; W8 MACs may be slower on HTP, not measured.

SDK check (QAIRT 2.53, local headers/docs): per-block weight scales exist in
the QNN API as `QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK` (enum 11,
`Qnn_BwFloatBlockEncoding_t`: bitwidth, blockSize[rank], floatScaleOffset[nblocks]).
HtpOpDefSupplement notes fp16-activation block quantization for this encoding,
min arch V69, weight bitwidth 2/4/8, blockSize form [1,1,block,1], block
multiple of 8 for 4-bit. It appears on Conv-style weight tensors; MatMul /
FullyConnected with per-block W4 weights is not documented there. Converter
CLI (`qnn-onnx-converter` / `qairt-converter`) has only per-tensor / per-channel
/ per-row flags; no block-scale flag. The route would be a DLC/QAIRT DLC with
hand-set `BW_FLOAT_BLOCK` encodings (via QNN API or DLC editing), not the
current ONNX converter command. Not proven on HTP for our MatMul graph.

### 10c. W8 per-row on HTP: expert 45 measured (2026-12-26)

Built `real_b32_e45_w8` (same expert 45, same 32 real tokens, same real
activation overrides, `--weights_bitwidth 8 --use_per_row_quantization`).
Context build wall time 3.22 s; context 3,260,416 bytes. Phone result:

| metric | W4 per-row | W8 per-row |
|---|---:|---:|
| max_abs | 0.003006 | 0.000144 |
| mean_abs | 0.000266 | 0.000014 |
| rel_L2 | 0.220811 | 0.012030 |
| execute (B32 median) | 0.818 ms | 0.819 ms |
| GMAC/s | 123.0 | 122.9 |

W8 runs at the same MAC rate as W4 on HTP (122.9 vs 123.0 GMAC/s), so the
budget assumption holds. The simulator (0.000146 / 0.000014 / 0.012044) matches
the phone. Prepared blob: **4,194,304 bytes (4 MiB)**, finalize **19.091 ms**
(weights_buffer 4,194,304). This confirms the 4 MiB blob used in the 1,024-token
budget (~21 s, read-bound at 32.2 GB / 1.55 GB/s). Accuracy is left to the
4k-PPL engine test; the 0.01 rel_L2 rule is dropped.

W4 block 8: not simulated; block16 (0.1191) and block32 (0.1762) are far from
the old 0.01 rule, so block 8 would be no better than about half of block16's
error and still fail, so W4 does not become usable by matching block size to 8.

### 10d. Real layer 11, 256 tokens, all 152 experts, W8 (2026-12-26)

Built the 152 distinct experts of the 256-token batch as W8 per-row B16
contexts with one shared set of activation ranges (`enc_l11_w8.json`):
x [-6.3345, 2.3063], gate [-3.2294, 7.7605], up [-7.9896, 4.5630],
sig [0.0381, 0.9996], silu [-0.2785, 7.7572], h [-61.9765, 19.36],
y [-0.1517, 0.1590]. The real experts do **not** share expert 45's small
ranges (e45 y was [-0.009, 0.012]); the first shared try would have clipped
other experts, so all 152 contexts were rebuilt with the measured envelope
over all experts and their routed rows. One shared range keeps blobs
swappable. The envelope h range (-62..19) is set by one real outlier row.

`build_l11_w8.sh` is resumable: skips experts whose blob exists on phone,
builds in parallel, writes `data/l11_w8/e<id>.bin`, prints progress every 10
experts. First run had an stdin bug (adb shell ate the expert list); fixed by
redirecting stdin. 152/152 blobs built, 4,194,304 bytes each (609 MB total),
left in place.

Layer run (`qnn_layer run ctx/l11_w8/real_l11_e45_b16.htp.bin
data/layer_blobs.bin data/moe_l11_256.x ... 16`, real weights, real routing,
152 distinct, 233 calls, 608 MiB read) vs CPU float32 reference on the same
de-quantized weights (`ref_l11_real.py`):

| Metric | Value |
|---|---:|
| max_abs | 0.000452 |
| mean_abs | 0.000013 |
| rel_L2 | 0.013538 |
| worst token | token 0, max_abs 0.000452 |
| tokens > 0.01 max_abs | 0 |

Wall time, 3 runs: 650 / 705 / 777 ms. Split (run 1 / 2 / 3): read
411-527 ms (1.21-1.55 GB/s), copy 36-39 ms, prep 10-20 ms (includes input
quantize; no separate quantize timer), execute 170-186 ms (233 calls,
0.73-0.80 ms each), accumulate 5.8-8.2 ms. Peak RSS (VmHWM) 24,280 kB.
The old 0.01 rel_L2 rule is dropped; the gate is the 4k-PPL engine test.

### 10e. 1,024-token B64 streamed layer 11, W8 (2026-12-26)

Measured the 1,024-batch activation envelope and used the wider of it and
the 256-batch envelope: x [-6.3345, 2.3063], gate [-3.7369, 7.7605],
up [-7.9896, 4.5630], sig [0.0233, 0.9996], silu [-0.2785, 7.7572],
h [-61.9765, 19.36], y [-0.1517, 0.1589] (same as 256 for most tensors; gate/sig
slightly wider from 1,024). Built 192 B64 W8 contexts+blobs for the 192 distinct
experts of the 1,024 batch (resumable script, ~2.5 min with 6 parallel workers;
4 MiB each, 768 MiB), in `/data/local/tmp/qnn-expert/data/l11_w8_b64/`.

Streamed layer: `qnn_stream` (new tool, qnn_layer.c extended to variable B and
a 512 MiB double buffer of 2 x 256 MiB chunks; reader thread prefetches the
next chunk of a 1 GiB per-layer file while the main thread executes the current
chunk). Only layer 11 has real routing dumps, real expert contexts and blobs in
this turn, so **only layer 11 ran**; layers 0-10, 12-39 were not run (they need
their own dumps and 192 contexts each) and the 40-layer total is an
extrapolation.

Layer 11, 1,024 tokens, B64, 192 distinct experts, 260 passes, 1 GiB read
(256-slot layer file), real W8 weights:
- accuracy vs CPU float32 NEON on same de-quantized weights: max_abs 0.000453,
  mean_abs 0.000013, rel_L2 0.019025, worst token 0 at 0.000453, 0 tokens
  >0.01 max_abs.
- 3 runs: wall 941.3 / 898.8 / 939.4 ms; read 771.6 / 694.2 / 725.5 ms
  (1.39 / 1.55 / 1.48 GB/s achieved with overlap), copy 73-86 ms, prep
  (quantize) 220-249 ms, execute 236-245 ms (260 calls, 0.91-0.94 ms/call),
  accumulate 27-31 ms. Peak RSS (VmHWM) 557,236 kB (~544 MiB, the double
  buffer). Layer file 1,073,741,824 bytes (1 GiB).
- Best run 898.8 ms/layer. Measured total for the one layer that ran: 0.90 s.
  Extrapolation (not measured) to all 40 layers at the same per-layer time:
  40 x 0.899 = 35.95 s vs CPU 48.8 s (1.36x faster), i.e. 40 GiB read at
  ~1.48 GB/s = 27 s read-bound lower bound, 40 x 0.236 s execute = 9.4 s.

Test layer file and output were removed; 152 B16 blobs and 192 B64 blobs are
left on the phone.

### 10d (addendum). Mixed-precision weight simulation (2026-12-26)

8 real experts of layer 11 (experts 45, 0..6) on their routed rows of the
1,024-token batch, de-quantized IQ1_S/IQ2_XXS weights, nearest symmetric
rounding clamped to [-qmax-1, qmax], per-row scale = row absmax/qmax.
Reference = raw float32 NEON; baseline `888` = W8 gate/up + W8 down.

| gate/up/down | max_abs | mean_abs | rel_L2 |
|---|---:|---:|---:|
| W8 / W8 / W8 (baseline) | 0.000265 | 0.000016 | 0.012486 |
| W4 / W8 / W8 (gate only W4) | 0.002773 | 0.000159 | 0.125733 |
| W8 / W4 / W8 (up only W4) | 0.003242 | 0.000164 | 0.130228 |
| W8 / W8 / W4 (down only W4) | 0.003709 | 0.000153 | 0.122814 |
| W4 / W4 / W8 | 0.004183 | 0.000224 | 0.177353 |
| W4 / W8 / W4 | 0.004468 | 0.000211 | 0.168026 |
| W8 / W4 / W4 | 0.004779 | 0.000221 | 0.175481 |
| W4 / W4 / W4 | 0.004848 | 0.000262 | 0.207755 |

**All three matmuls need W8.** Making any one W4 alone takes rel_L2 from
0.0125 to 0.123-0.130 (gate contributes 0.1257, up 0.1302, down 0.1228).
No mixed combination is near the 0.02 target; only W8/W8/W8 passes
(rel_L2 0.0125, max_abs 0.000265 < 0.01). W4 all is 0.208.

Winner (W8/W8/W8) sizes and chunk projection (192 experts/layer, 260 B64
calls/layer, measured read 1.48 GB/s, measured execute 0.91 ms/call):
- payload per expert: weights 3,145,728 B + per-row scales 3,072 x 4 = 12,288 B
  = 3,158,016 B. Prepared blob: 4,194,304 B (4 MiB).
- layer file: 192 x 4 MiB = 805,306,368 B (768 MiB); 40 layers = 32.21 GB.
- read 40 layers at 1.48 GB/s = 21.77 s; execute 40 x 260 x 0.91 ms = 9.46 s;
  overlapped projection ~21.8 s vs CPU 48.8 s (2.24x faster), read-bound.
- dense payload (no blob padding): 192 x 3,158,016 = 606,339,072 B (578.25 MiB)
  per layer; 40 layers = 24.25 GB; read 16.39 s; overlapped ~16.4 s vs 48.8 s
  (2.98x faster). Projection only; layer 11 measured 899-941 ms for 1 GiB file.

Blob size is dominated by weights (3.146 MB of 4.194 MB), but QNN padding is
24.7%: `weights_buffer` is exactly 2,097,152 B (W4) and 4,194,304 B (W8),
while raw weights+scales are 1,585,152 B and 3,158,016 B. The gaps are 512,000 B
(W4) and 1,036,288 B (W8), matching rounding of weights+scales up to the next
1 MiB boundary. That trailing padding (1.04 MB/expert, 190 MiB/layer, 7.96 GB
per 40-layer chunk) could be stripped from the layer file and re-added when
copying into the 4 MiB DMA buffer, if the padding bytes are verified unused
(not checked). Scales themselves are tiny: 12 KB/expert (0.3%).

### 10d (addendum 2). Dense layer file and padding strip (2026-12-26)

Inspected 11 built B64 W8 blobs (experts 0,1,3,4,10,45,100,102,104,105,106).
Each blob is 4,194,304 B. Bytes above 3,158,016 are **not** all zero: the
last non-zero byte is at 3,203,834-3,203,835 in every blob, and the region
3,145,728..3,203,835 holds 43,822 non-zero bytes of per-tensor scale/offset
data (int32 and float32 entries) after the 3,145,728 B of weights. From
3,203,840 to 4,194,304 all bytes are zero in all 11 blobs. So the real used
payload is **3,203,840 B** (weights 3,145,728 + 58,112 B scales/metadata),
and the dead padding is **4,194,304 - 3,203,840 = 990,464 B/expert (23.6%)**.
Cutting at 3,158,016 would have removed live scale data; 3,203,840 is the
smallest 64-byte-aligned safe cutoff seen.

Dense layer-11 file built: 4,096 B header (magic "DENSE1", payload size,
256 x uint64 expert offsets; 192 present, rest 0xFFFF...) followed by 192
payloads of 3,203,840 B in expert-id order, back to back. File size
**615,141,376 B** (615.1 MB; payload 615,137,280 B) vs 805,306,368 B for the
padded 192-expert payload and 1,073,741,824 B for the 256-slot file.
New `qnn_stream_dense` reads 6 chunks of 32 experts (chunk 102,522,880 B)
with a 2-chunk double buffer of **195.6 MiB** (205,045,760 B); each expert
payload is copied into the 4 MiB DMA buffer, which is zeroed at start so the
rest stays zero padding.

Layer 11, 1,024 tokens, B64, real W8 weights, dense file, 3 runs:
- accuracy vs CPU float32 NEON: max_abs 0.000453, mean_abs 0.000013,
  rel_L2 0.019025, worst token 0 at 0.000453, 0 tokens >0.01. Identical to
  the 4 MiB padded run.
- wall 376.9 / 729.3 / 427.3 ms; read 615,137,280 B in 297.5 / 447.6 /
  335.0 ms = **2.068 / 1.374 / 1.836 GB/s** (median 1.836); copy 43.6-65.3 ms,
  prep 40.0-200.3 ms, execute 208.4-244.8 ms (0.802-0.941 ms/call), accumulate
  15.9-28.9 ms. Peak RSS (VmHWM) 233,324 kB (~228 MiB, incl. double buffer).

Projection (not measured for other layers): dense payload 615,137,280 x 40 =
24.61 GB; at median 1.836 GB/s read = 13.4 s (range 11.9-17.9 s using
2.068-1.374 GB/s); execute 40 x 260 x 0.91 ms = 9.5 s; with overlap the
projection is ~14-18 s (median layer wall 0.427 s x 40 = 17.1 s) vs CPU 48.8 s,
about **2.7-3.5x faster** (earlier padded 40-layer projection was 21.8 s).
Layer file and output were removed; blobs and contexts stay.

### 11. 40-layer plan: phase A routing stats (partial, 2026-12-26)

Ran the engine once on the 1,024-token chunk with Q4_MOE_ROUTE_STATS=1
(no engine change). It printed stats for all 40 blocks (distinct experts per
block 171-234; pairs=8,192; toks_per_hit 35.0-47.8). One file per block was
written under `/data/local/tmp/qnn-expert/data/routes/route_XX.txt` with the
stats line; raw log saved in `results/routes1024_all40.txt` (source log on
Fedora `logs/route_all_1024.log`, PPL 9.2525 on the 1024-token prompt).

Phase A is only partial: route stats give the distinct expert count per block,
not per-expert counts, so exact B64 passes per block cannot be computed from
this log; and the x/ids/w routing dumps for blocks other than 11 need one
engine run per block with Q4_MOE_DUMP_LAYER (about 40 x one chunk run, too long
for this turn; no engine change allowed). Phase B (192 B64 contexts+blobs per
block) and phase C (streamed chunk) were not started because of that. No block
was started. Disk free unchanged (419G of 465G); only /data/local/tmp/qnn-expert
files were added (40 small route files).

## 11b. Q4_MOE_DUMP_ALL gate and 40-block routing dumps (2026-12-26)

Engine dump path Q4_MOE_DUMP_ALL=<dir> (commit 8db695a) was built as ARM
qwen4_stack_dump16k. Gate with flag off, Q4_KV=q8_0, phone: 256 tokens
sum_nll=709.0785176177413 (matches 709.078517617741); 1,024 tokens
sum_nll=2276.7647116676585 (matches 2276.76471166766). Exact match.

One 1,024-token dump run produced 120 files blk00..blk39 (.x/.ids/.w) in
/data/local/tmp/qnn-expert/data/routes/dump40, copied to
tools/npu/npu-expert/dump40/ (337,510,400 bytes; git-ignored). All 40
blocks present, complete.

| block | experts | B64 passes | >64 | block | experts | B64 passes | >64 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 226 | 255 | 26 | 20 | 189 | 270 | 39 |
| 1 | 229 | 287 | 40 | 21 | 201 | 260 | 43 |
| 2 | 234 | 287 | 40 | 22 | 200 | 255 | 41 |
| 3 | 206 | 278 | 31 | 23 | 212 | 273 | 40 |
| 4 | 217 | 279 | 40 | 24 | 164 | 242 | 34 |
| 5 | 207 | 274 | 40 | 25 | 186 | 259 | 36 |
| 6 | 208 | 281 | 23 | 26 | 204 | 266 | 39 |
| 7 | 212 | 288 | 29 | 27 | 195 | 273 | 32 |
| 8 | 218 | 282 | 35 | 28 | 198 | 271 | 43 |
| 9 | 205 | 271 | 42 | 29 | 195 | 264 | 43 |
| 10 | 197 | 269 | 46 | 30 | 212 | 289 | 49 |
| 11 | 192 | 259 | 43 | 31 | 182 | 266 | 33 |
| 12 | 189 | 254 | 38 | 32 | 189 | 268 | 27 |
| 13 | 200 | 254 | 37 | 33 | 197 | 281 | 38 |
| 14 | 238 | 276 | 37 | 34 | 199 | 278 | 35 |
| 15 | 189 | 269 | 33 | 35 | 211 | 284 | 49 |
| 16 | 203 | 276 | 36 | 36 | 202 | 282 | 35 |
| 17 | 203 | 268 | 38 | 37 | 194 | 267 | 39 |
| 18 | 224 | 271 | 36 | 38 | 203 | 271 | 42 |
| 19 | 165 | 246 | 30 | 39 | 218 | 288 | 50 |

Distinct experts 164-238 per block; B64 passes 242-289 per block. Block 11
from dump: 192 experts, 259 passes. The shared activation envelope over
all 40 blocks was not computed this short turn: blocks 24-39 need IQ1_M /
IQ2_XS dequantization (excluded) and blocks 0-23 need a long dequant pass.
Block 11 ranges stand: x [-6.3345, 2.3063], gate [-3.7369, 7.7605],
up [-7.9896, 4.5630], sig [0.0233, 0.9996], silu [-0.2785, 7.7572],
h [-61.9765, 19.36], y [-0.1517, 0.1589].


### 11c. IQ2_XXS de-quant fix, e45 recheck, stale blobs (2026-12-26)

`dequant_iq2xxs` in `make_one_real.py` was wrong: it built the 32-bit block
words with NumPy `uint8` shifts (`seg[:,1] << 8` overflows to 0), and after
an int32 cast the IQ2_XXS scale nibble (`a1 >> 28`) was sign-extended.
Fixed with a `uint32` cast. Block 30 down is GGUF type 16 (IQ2_XXS, 66 B per
block), not type 17 (IQ2_XS, 74 B); IQ2_XS down starts at block 32.

Re-proof against the CPU pager dot (`verify_pager30.c` includes
`qwen4_simd.c`, no compute change) on real dumped rows, 3 block 30 experts:
expert 175 (row 7) gate IQ1_M max_abs `7.15e-7` rel_L2 `2.51e-7`, up IQ1_M
`9.54e-7` `2.57e-7`, down IQ2_XXS `3.43e-7` `1.29e-7`; expert 90 (row 22)
gate `8.34e-7` `2.35e-7`, up `6.56e-7` `2.77e-7`, down `1.19e-7` `1.43e-7`;
expert 140 (row 97) gate `1.13e-6` `2.86e-7`, up `1.13e-6` `3.14e-7`, down
`1.49e-7` `1.34e-7`. Block 32 down IQ2_XS (expert 81, block 30 real h):
max_abs `1.49e-7`, rel_L2 `1.24e-7`.

Expert 45 W8 B32 recheck with fixed weights and a new activation encoding
(`enc_real_e45.json` regenerated: gate [-2.021, 1.592], up [-1.818, 1.791],
sig [0.117, 0.831], silu [-0.278, 1.323], h [-1.241, 1.270], y [-0.375,
0.299]; the earlier y range [-0.009, 0.012] was from the buggy down weights
and clipped the NPU output) vs phone `expert_ref_neon` on the same `xq.f32`
and fixed `weights45.f32`: max_abs `0.00480929`, mean_abs `0.000481938`,
rel_L2 `0.0112166`, max_ref `0.37533`, max_out `0.37502`. NumPy vs NEON on
the same weights agrees to `1.75e-7`.

Stale sets from the buggy down de-quantization: the 152 B16 W8 layer 11
blobs, the 192 B64 W8 layer 11 blobs, the dense layer 11 file, the phone
contexts they came from, and the old e45 B32 context. The layer 11 numbers in
sections 10d/10e do not stand as real-weight results and must be rerun after
a rebuild. The 40-block activation envelope job (`envelope40.py`, fixed and
running on the host with per-block progress lines in
`envelope40_progress.txt`) was started in this turn; its result is not in
this section yet.


### 11d. Fixed block 11 B64 rebuild and dense layer run (2026-12-26)

Rebuilt the 192-expert layer-11 B64 W8 set with fixed `dequant_iq2xxs`
into a new phone directory `/data/local/tmp/qnn-expert/data/l11_w8_b64_fix`
and `ctx/l11_w8_b64_fix` (resumable script `build_l11_b64_fix.sh`, 6 workers,
192/192 blobs, 0 failed workers). The old `l11_w8_b64` set stays on the phone
for comparison only; it is stale.

Activation ranges regenerated with fixed weights over the 192 experts and
1,024 routed rows (`measure_l11_b64_fix.py`, `enc_l11_b64_fix.json`):
x [-6.33451, 2.30632], gate [-3.73691, 7.76048], up [-7.98958, 4.56302],
sig [0.02327, 0.99957], silu [-0.27846, 7.75717], h [-61.97653, 19.36001],
y [-12.81683, 12.91247]. The y range is much wider than the old
[-0.1517, 0.1589] because the old down weights came from the buggy de-quant.

Dense file built from the fixed blobs (`build_dense_fix.py`): 615,141,376 B
(4,096 B DENSE1 header + 192 x 3,203,840 B), pushed to
`/data/local/tmp/qnn-expert/data/l11_fix_dense.bin`. Ran `qnn_stream_dense`
on 1,024 tokens, B64, 3 runs:
- accuracy vs fixed CPU float32 NEON (`ref_l11_real1024.f32` regenerated
  with fixed weights): max_abs 0.0202912, mean_abs 0.000243071, rel_L2
  0.00954557, worst token 0, 1 token > 0.01, max_ref 6.5418, max_out 6.5517.
  This replaces the stale 0.019025 number.
- wall 1,038.5 / 829.4 / 987.4 ms; read 615,137,280 B in 970.2 / 761.9 /
  810.2 ms = 0.634 / 0.807 / 0.759 GB/s; copy 46.3-52.8 ms, prep 49.0-115.9
  ms, accumulate 18.4-22.7 ms, execute 215.0-238.7 ms (0.827-0.918 ms/call),
  peak RSS 233 MB. Read rate is lower than the old 1.836 GB/s; the host was
  running the envelope measurement and reference generation at the same time.

Still stale: the 152 B16 W8 blobs; the old 192 B64 blobs/contexts and old
dense layer file (kept on phone only for comparison); the old e45 B32
context. The 40-block envelope job (`envelope40.py`) is still running; see
`envelope40_progress.txt`. No 40-block build or phase C was started.


### 11b (addendum). Per-block envelope and clean dense time (2026-12-26)

Clean dense layer-11 run, 5 back-to-back runs with the fixed B64 set and
nothing else running: wall 1,161.8 / 820.2 / 773.7 / 662.9 / 782.3 ms (best
662.9, median 782.3 ms vs CPU NEON 1.221 s); read 0.694 / 1.169 / 1.224 /
1.134 / 1.261 GB/s (best 1.261, median 1.169); execute 245.2 / 279.4 / 272.2
/ 247.0 / 250.4 ms (median 250.4 ms).

Per-block envelope from envelope40.json (fixed weights):

| block | distinct experts | B64 passes | max abs h | max abs y |
|---:|---:|---:|---:|---:|
| 0 | 226 | 255 | 14.236 | 2.896 |
| 1 | 229 | 287 | 28.911 | 5.454 |
| 2 | 234 | 287 | 9.945 | 3.597 |
| 3 | 206 | 278 | 7.885 | 2.131 |
| 4 | 217 | 279 | 12.693 | 3.091 |
| 5 | 207 | 274 | 9.280 | 1.412 |
| 6 | 208 | 281 | 14.409 | 2.194 |
| 7 | 212 | 288 | 21.791 | 12.735 |
| 8 | 218 | 282 | 9.297 | 1.070 |
| 9 | 205 | 271 | 10.850 | 4.494 |
| 10 | 197 | 269 | 7.716 | 4.106 |
| 11 | 192 | 259 | 63.172 | 13.197 |
| 12 | 189 | 254 | 13.587 | 7.634 |
| 13 | 200 | 254 | 8.258 | 6.300 |
| 14 | 238 | 276 | 18.993 | 7.198 |
| 15 | 189 | 269 | 41.175 | 12.352 |
| 16 | 203 | 276 | 4.711 | 1.461 |
| 17 | 203 | 268 | 10.068 | 3.084 |
| 18 | 224 | 271 | 6.156 | 2.026 |
| 19 | 165 | 246 | 13.460 | 6.236 |
| 20 | 189 | 270 | 9.051 | 1.849 |
| 21 | 201 | 260 | 66.486 | 13.113 |
| 22 | 200 | 255 | 7202.851 | 860.962 |
| 23 | 212 | 273 | 24.087 | 14.366 |
| 24 | 164 | 242 | 152.158 | 55.552 |
| 25 | 186 | 259 | 21.168 | 6.332 |
| 26 | 204 | 266 | 37.047 | 34.984 |
| 27 | 195 | 273 | 262.698 | 52.566 |
| 28 | 198 | 271 | 18.419 | 6.814 |
| 29 | 195 | 264 | 195.567 | 62.426 |
| 30 | 212 | 289 | 35.734 | 4.459 |
| 31 | 182 | 266 | 32.039 | 10.728 |
| 32 | 189 | 268 | 128.255 | 15.912 |
| 33 | 197 | 281 | 691.070 | 154.571 |
| 34 | 199 | 278 | 171.061 | 16.618 |
| 35 | 211 | 284 | 226.751 | 23.077 |
| 36 | 202 | 282 | 73.201 | 25.557 |
| 37 | 194 | 267 | 593.974 | 360.444 |
| 38 | 203 | 271 | 117.043 | 90.484 |
| 39 | 218 | 288 | 132.152 | 48.214 |

Global worst h/y are driven by block 22 (h 7202.851, y -830.247..860.962),
then block 33 (h -691.070), block 37 (h -593.974, y 360.444), block 27
(-262.698), block 35 (-226.751), block 29 (195.567), block 34 (171.061),
block 24 (152.158, y 55.552), block 39 (132.152), block 32 (128.255) and
block 38 (117.043). Block 11 has max abs h 63.172 and max abs y 13.197.
Each block is encoded from its own routed rows, so no block clips by
construction; using block 11's range for all blocks would clip h at blocks
21/22 and y at many blocks. The resumable one-block-at-a-time fixed build
(`build_all40_fix.sh`) is running in the background; log `build40_progress.log`.


### 11d block 0 end-to-end NPU result

Block 0 was run end to end with `qnn_stream_dense` on the phone using context `ctx/l11_blk0_b64_fix/real_blk0_e0_b64.htp.bin`, dense file `data/l11_blk0_dense.bin` (724,071,936 bytes), and `dump40/blk00.{x,ids,w}` (1,024 tokens, B64). The run was correct: `[routing] distinct=226 passes=255`, `[wsum] bad_tokens=0 worst_diff=0.000000`, and output size 8,388,608 bytes (1024x2048 floats). The first run while the 40-block build was running gave wall 1299.9 ms, execute 252.2 ms, and read 0.670 GB/s; a later run with shorter-read tolerance gave wall 1046.4 ms, execute 265.1 ms, and read 1.008 GB/s. The read bottleneck is the phone reading the 724 MB dense file while the build loads the same phone, so timing under build load is not fair. The padded dense file added 30 zero payloads (96,115,200 bytes, 13.3% extra read) solely to satisfy the fixed full-chunk read; the reader now accepts a short final chunk and zeros the remainder, so the unpadded file works. The fair 40-block sweep must run on an idle phone after the build finishes.


### 11d Measured 40-block sweep and measured CPU baseline, idle phone (2026-12-26)

All 40 blocks were built with fixed weights (`build40_v2_progress.log`: blocks 0-39 done, 09:42:10Z). Before the fair sweep the `:8090` chat server (PID 26684) was stopped with `/data/local/tmp/qwen4chat/stop.sh` and `/healthz` returned no response; the adb connection was kept. `sweep40.sh` ran all 40 blocks once each on the idle phone (`sweep40.log`, full table `sweep40_results.md`). After the sweep the server was restarted with the same settings (`LLAMA_CTX=16384`, `blood=/data/local/tmp/qwen4_stack_16k_cache`, `kv=q8_0`, listen `0.0.0.0:8090`, new PID 24395) and `/healthz` returned `ok`.

**CPU baseline now measured directly, not estimated.** `blood/src/qwen4_simd.c` (`q4_prefill_moe_layer`) has an opt-in timer around only the routed-expert loop (routing, shared-expert gate, attention and dense/shared FFN excluded); it is off by default and `Q4_MOE_TIMING=1` prints `[moe_t] blk N ms=<float>` per block. Built on Fedora with `bench/build_maxseq.sh 65536 64k_s40cache_timing`, pushed to `/data/local/tmp/q4_64k_s40cache_timing` (877,456 B, sha256 `e0f87ed1b92fac24c8660261de370167e0c82200f5d6d6691eb40580dc43499f`). Phone run: 1,024-token chunk (`step29_ppl_text_4k.txt`, arg 1024), `Q4_THREADS=8 Q4_ACCEL=off Q4_PREFILL_BATCH=1024 Q4_PPL=1 Q4_KV=q8_0 Q4_MOE_TIMING=1`, server stopped. Three flag-on repeats (wall 223/232/233 s each; block-sum totals 23.43/20.14/22.10 s) plus one flag-off run; `cpu40_ms.txt` holds the per-block median and the retired estimate is in `cpu40_ms_estimate.txt`. Gate: PPL `count=1024 sum_nll=2276.7647116676585` identical in all four runs, and a serve `Q4_DUMP_LOGITS` dump (31-token prompt, flag off vs on) was byte-identical (993,280 B, sha256 `f3c3b3944756c46aacb76c0b480738ebaa041cb0eb4523430f94be121aeb33e8`). Raw logs in `cpu_timing/`.

Measured totals: NPU wall **35.98 s** (40 blocks, 596.0-983.0 ms per block), NPU read **21.47 s** (59.7% of wall), NPU exec **10.36 s** (28.8% of wall), payload **25,992,753,920 B (25.99 GB)**, CPU measured **21.81 s** (per-block medians; run totals 23.43/20.14/22.10 s), old CPU estimate **49.21 s** (retired), **rel = CPU measured / NPU wall = 0.606**. The NPU is **1.65x slower** than the measured CPU MoE; every block has rel < 1 (0.515-0.855). The earlier 1.368x NPU margin against the estimate **does not hold: it shrinks and reverses into a 1.65x NPU loss**. The old estimate was 2.26x too high because it came from the old layer-11 NEON reference (21.1 GMAC/s), not the faster sdot kernels; it over-predicts all 40 blocks (ratio 1.58-2.89x), with the largest gap at **block 14** (estimate 1443.5 ms vs measured 500.0 ms, +943.5 ms, 2.89x).

Whole-chunk share (1,024-token chunk measured **229.627 s** median in the three-run baseline in `docs/qwen4-chunk-profile.md`; the earlier "about 286 s" was a provisional note / old 8-turn session, not a measured chunk): CPU measured MoE is 21.81 s = **9.50%** of the chunk; NPU measured MoE wall is 35.98 s = **15.67%**; the NPU saving is **-14.17 s (-6.17%)**, i.e. the chunk gets about 14.2 s slower (229.6 -> about 243.8 s). The best possible saving if NPU MoE were free is 9.50%.

Idle NPU read rate is **1.211 GB/s** weighted (1.216 GB/s mean, range 0.998-1.480 GB/s), vs 0.508 GB/s during build load and 0.89 GB/s earlier on block 0. Even at the idle read rate the NPU wall exceeds the CPU MoE; storage read alone (21.47 s) is about equal to the whole measured CPU MoE time. NPU spread: slowest block 7 at 983.0 ms for 679,214,080 B = 1.518 ms/MB (1.242 GB/s), fastest block 38 at 596.0 ms for 650,379,520 B = 0.961 ms/MB (1.453 GB/s); bytes 525.4-762.5 MB and read rate 0.998-1.480 GB/s differ per block. CPU measured spread: 483.7 ms (block 35) to 648.8 ms (block 28).

### 11d Pipeline mode: double-buffered pread overlap, all 40 blocks, idle phone (2026-12-26)

Change in `tools/npu/npu-expert/qnn_stream_dense.c` (old `run` path kept for comparison): new `runall [--pipeline] <manifest> <Btok> <Bshape>` mode. `--pipeline` uses two full-block payload buffers (slot 0 even blocks, slot 1 odd blocks; sizes 762,513,920 and 733,679,360 B) and a reader thread that `pread`s block N+1 in 8 MiB pieces (offset 4096, `posix_fadvise(DONTNEED)`) while the main thread executes block N on the NPU. Wait for the slot is logged as `starved_ms`; two block contexts are live (current and next). Math, routing and output are unchanged. The `:8090` server was stopped for the runs and restarted afterwards with the same settings (`/healthz` = ok, PID 26803). Raw logs: `sweep40_serial.log` (fresh old serial `run` loop) and `sweep40_pipeline_r1..3.log` (`runall --pipeline`, three passes); hashes `sweep40_pipeline_out_sha256.txt`.

Byte-identical gate: 40/40 block outputs from the old serial path and from `--pipeline` have the same sha256 (80 hashes, 0 mismatches); all pipeline blocks report `[wsum] bad_tokens=0 worst_diff=0.000000`.

Measured totals, all 40 blocks, idle phone (wall excludes setup/routing; pipeline wall = wait + execution):

| Mode | Total wall_ms | read_ms | exec_ms | starved_ms |
|---|---:|---:|---:|---:|
| NPU serial (earlier sweep, `sweep40.log`) | 35,980.2 | 21,469.7 | 10,360.7 | n/a |
| NPU serial fresh recheck | 34,159.0 | 19,801.1 | 10,314.0 | n/a |
| NPU pipeline run 1 | **24,349.0** | 13,901.3 | 10,334.4 | **450.0** |
| NPU pipeline run 2 | 25,453.6 | 13,725.6 | 10,516.1 | 522.4 |
| NPU pipeline run 3 | 30,590.2 | 13,972.5 | 11,307.2 | 449.7 |

Headline pipeline result is run 1, **24.35 s**; runs are 24.35 / 25.45 / 30.59 s (median 25.45 s), run 3 slower after several back-to-back passes. Pipeline `setup_ms` totals 1,709.4 / 1,714.4 / 1,825.5 ms and `process_wall_ms` 26,761.2 / 27,909.3 / 33,210.4 ms. Starved time in run 1 is 450.0 ms (block 0 437.1 ms, block 18 12.9 ms); the reader (1.87 GB/s weighted) is ahead of compute on almost all blocks. Pipeline 24.35 s vs serial 35.98 s saves 11.63 s (0.677x), but is still 2.54 s slower than CPU MoE 21.81 s (1.116x). Per-block pipeline table is in `sweep40_results.md`; min/median/max pipeline wall 309.5 / 694.4 / 1184.7 ms.

Memory: peak RSS (`VmHWM`) in pipeline mode is **1,498,036 kB (1.50 GB, 1.43 GiB)** in run 1 (1,498,112 / 1,497,884 kB in runs 2/3), with two block contexts live and two full-block payload buffers (1,496,193,280 B) — about 21% of 7 GB, fits comfortably. `VmRSS` at end 13,624-13,848 kB; `MemAvailable` about 3.17 GB.

Payload format (read out of the blobs and GGUF): the dense file is **expanded int8 W8**, not 2-bit codes. Per-expert payload 3,203,840 B = 3,145,728 B int8 weights (3,145,728 weights = **8 bits/weight**) + 58,112 B scales/metadata = **8.148 bits/weight** total (1.0185 B/weight). Checked on `l11_b64_fix_blobs/e0.bin`: weights are signed int8, metadata follows at 3,145,728..3,203,839, zero padding after; DENSE1 copies those bytes unchanged. Converter used `--weights_bitwidth 8 --use_per_row_quantization` after dequantizing IQ weights to float. CPU GGUF for the same experts: 24 blocks IQ1_S/IQ1_S/IQ2_XXS (1.7292 b/w, 679,936 B/expert), 8 blocks IQ1_M/IQ1_M/IQ2_XXS (1.8542 b/w, 729,088 B), 8 blocks IQ2_XXS/IQ2_XXS/IQ2_XS (2.1458 b/w, 843,776 B); weighted over 8,113 expert uses = **1.8357 bits/weight**, **5,856,092,160 B (5.86 GB)** total. Dense is 25.993 GB = **4.44x larger** than the GGUF source. Ternary-int4 on NPU is 4 bits/weight = 1,572,864 B weights + 12,288 B row scales = **1,585,152 B/expert (4.03 b/w)**, half (save 50.5%) of current dense (chunk **12.86 GB**) but **2.20x more bytes than the GGUF** (5.86 GB). Honest floor with current routing: unexpanded GGUF codes 5.86 GB -> **4.84 s** at 1.211 GB/s; native int4 12.86 GB -> **10.62 s** at 1.211 GB/s; current dense 21.46 s at 1.211 GB/s (matches measured serial read 21.47 s).

Half-bytes projection (**PROJECTION ONLY, NOT MEASURED**) — **the earlier half-bytes line in commit `77e9f88` is withdrawn** and replaced by this corrected per-block model. Per block i: `W_i = wall_i - starved_i` (observed main-thread work; sum 23,899.0 ms; copy+prep+exec+acc timers 23,377.2 ms plus 521.8 ms loop overhead), `R_i` = measured reader `read_ms` (mean 347.5 ms, total 13,901.3 ms = 1.87 GB/s; not the serial 560 ms/block). Two slots, one reader: `free_i = 0` for i<2 else `finish_{i-2}`; `read_start_0=0`, `read_start_i=max(free_i, read_free_{i-1})` for i>0; `read_free_i=read_start_i+R_i`; `start_0=read_free_0`, `start_i=max(finish_{i-1}, read_free_i)`; `starved_0=start_0`, `starved_i=start_i-finish_{i-1}` for i>0; `finish_i=start_i+W_i`. Full `R` validation: 24.68 s vs 24.35 s measured (+1.4%), starved 0.78 vs 0.45 s (model omits 1.71 s setup between blocks, so wait is overstated). With `R_i'=0.5 R_i`: projected read **6.95 s**, starved **0.24 s**, wall **24.14 s** (projection only). Using measured wall and only cutting starved gives about 24.1 s. Floor is `sum W_i` = 23.90 s; blocks 11-39 have W 412-873 ms because prep (8.94 s) + exec (10.33 s) + copy (2.77 s) + acc (1.33 s) dominate. The pipeline is compute-bound, not read-bound, so wall cannot follow read time; 12-14 s is impossible without cutting main-thread work. Per-block R, W and projected half-bytes table: `sweep40_results.md` section "Half-bytes projection (corrected per-block model)".

Three totals for the 1,024-token chunk and shares of the **229.627 s** baseline chunk: **CPU MoE 21.81 s = 9.50%**; **NPU serial 35.98 s = 15.67%**; **NPU pipelined 24.35 s = 10.60%** (run 2 25.45 s = 11.08%, run 3 30.59 s = 13.32%; median 25.45 s = 11.08%). Pipeline saving vs serial is 11.63 s = 5.06% of the chunk; pipelined NPU is still 2.54 s = 1.11% slower than CPU MoE. Corrected half-bytes projection (projection only) 24.14 s = 10.51% of the chunk; 12-14 s is not possible because compute work alone is 23.90 s.

### 11d Overlap mode: moving copy, prep and accumulate off the main thread (2026-12-26)

Old main-thread split (pipeline run 1, all 40 blocks, `sweep40_pipeline_r1.log`): copy dense payload into client buffers **2,771.9 ms**, input quantization prep **8,943.0 ms**, output accumulate **1,327.9 ms**, sum **13,042.8 ms (13.04 s)**; old main-thread block total (`wall - starved`) **23,899.0 ms** including exec 10,334.4 ms.

QNN HTP requires weights in a buffer registered with `memRegister` as `QNN_HTP_MEM_WEIGHTS_BUFFER` (rpcmem fd, offset 0), so direct zero-copy from the malloc reader buffer is not possible with this API; copy stays but moves to a worker. New mode `runall --pipeline --overlap` in `qnn_stream_dense.c`: per block two weights buffers/contexts (same block context loaded twice) so a copy worker fills the next expert while the NPU executes the current one; two prep workers with a 4-slot input ring; one accumulate worker with double output buffers. Reader thread and two-block payload slots unchanged. Math and accumulation order unchanged. Logs `sweep40_overlap_r1.log`, `sweep40_overlap_r2.log`; hashes `sweep40_overlap_out_sha256.txt`. Server stopped for runs, restarted after (`/healthz` = ok, PID 28290).

Measured all 40 blocks, idle phone:

| Run | wall_ms | main-thread block_ms (wall-starved) | exec_ms | starved_ms | copy worker_ms | prep worker_ms (2 threads) | acc worker_ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| overlapped r1 | **13,024.1** | **12,451.0** | 10,663.0 | 573.3 | 3,214.9 | 10,681.7 | 1,553.8 |
| overlapped r2 | 13,140.1 | 12,570.2 | 10,689.2 | 569.9 | 3,280.3 | 11,084.2 | 1,592.4 |
| old pipeline r1 | 24,349.0 | 23,899.0 | 10,334.4 | 450.0 | 2,771.9 | 8,943.0 (main) | 1,327.9 (main) |

Main-thread waits r1: copy 41.1, prep 562.7, accumulate 25.5 ms; lock/loop overhead 1,158.6 ms. New non-exec main-thread total **1,787.9 ms (1.79 s)** vs **13,042.8 ms (13.04 s)** before; new main-thread block total **12,451.0 ms** vs 23,899.0 ms before. Peak RSS r1 `VmHWM` 1,505,600 kB (1.51 GB), r2 1,505,648 kB, four contexts live; fits in 7 GB. Outputs **40/40 identical sha256 to old pipeline** (all `bad_tokens=0 worst_diff=0.000000`). Per-block table in `sweep40_results.md` section "Overlap mode".

Wall floor against exec alone: **13.02 s** vs measured exec **10.66 s** (baseline 10.33 s): gap 2.36 s vs 10.66 s (2.69 s vs 10.33 s), from starved 0.57 s, worker waits 0.63 s and lock/loop overhead 1.16 s. Compared with CPU MoE 21.81 s, the NPU is now **8.79 s faster** (1.68x faster, 0.597x CPU). Share of the measured 229.627 s baseline chunk: overlapped 13.02 s = **5.67%** (run 2 13.14 s = 5.72%), saving vs CPU 8.79 s = 3.83%, saving vs serial 22.96 s = 10.00%. The best NPU MoE total is now 13.02 s, below CPU 21.81 s. (After the QKV token-batch change the measured chunk median is 192.831 s in `docs/qwen4-chunk-profile.md`; on that chunk CPU MoE is 11.31%, NPU overlapped 6.75%, NPU pipeline 12.63%, and the 8.79 s overlapped saving is 4.56%.)
