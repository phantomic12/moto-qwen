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

## Files

- `qnn_expert_stream.c`, `build_stream.sh` - load/finalize/refill/swap tool
- `make_expert2.sh` - second ternary expert graph for the swap test
- `pack_ternary_i4.py` - raw int4 pack (1,572,864 B) used for the copy test
- `density_analysis.py` - parses `moe_route` logs into per-layer counts
- `results/routing_B*_moe_route.txt`, `results/stream*.txt` - raw logs
