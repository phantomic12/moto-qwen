# 40-block B64 W8 NPU sweep, idle phone (2026-12-26)

NPU side: `tools/npu/npu-expert/sweep40.sh` (resumable, one line per block, raw
log `sweep40.log`, kept unchanged). Phone: `rtwo`, QAIRT 2.53.0.261127. All 40
blocks were built with fixed weights (12-worker build finished at 09:42:10Z).
Before the sweep the `:8090` chat server (PID 26684) was stopped via
`/data/local/tmp/qwen4chat/stop.sh` and `/healthz` returned no response; the adb
connection was kept. After the sweep the server was restarted with the same
settings (`LLAMA_CTX=16384`, `blood=/data/local/tmp/qwen4_stack_16k_cache`,
`kv=q8_0`, listen `0.0.0.0:8090`, new PID 24395) and `/healthz` returned `ok`.

Each block was run once in sequence with the fixed B64 W8 dense file
(`data/l11_blk{b}_dense.bin`) and one context from `ctx/l11_blk{b}_b64_fix/`
(any expert context of that block; expert 0 is not routed in every block).
`read_bytes` is the actual payload read (dense file size minus the 4,096-byte
DENSE1 header).

## CPU baseline: measured directly (2026-12-26)

The old CPU column was an estimate scaled from layer 11 (1.221 s for
615,141,376 bytes = 1.985 ms/MB; kept in `cpu40_ms_estimate.txt`). It is
replaced by a direct per-block measurement from the Blood engine.

Engine change (`blood/src/qwen4_simd.c`, `q4_prefill_moe_layer`): an opt-in
timer around only the routed-expert loop (gate/up, hidden quant, down,
gather/free and accumulate). It excludes routing, the shared-expert gate,
attention, and the dense/shared FFN. It is off by default and turns on with
`Q4_MOE_TIMING=1`; it prints one line per block per chunk:
`[moe_t] blk N ms=<float>`. It changes no math, weights or quantization.

Build: Fedora `bench/build_maxseq.sh 65536 64k_s40cache_timing` (documented
recipe in `docs/phone-boot-ai.md`, podman + NDK r27c + blood-stage1), copied to
`/data/local/tmp/q4_64k_s40cache_timing`, 877,456 bytes, sha256
`e0f87ed1b92fac24c8660261de370167e0c82200f5d6d6691eb40580dc43499f`.

Run: 1,024-token chunk, same 4k PPL text as the routing dump
(`step29_ppl_text_4k.txt`, arg 1024), command env
`Q4_THREADS=8 Q4_ACCEL=off Q4_PREFILL_BATCH=1024 Q4_PROFILE=0 Q4_PPL=1 Q4_KV=q8_0
Q4_MOE_TIMING=1`, binary mode `PPL`. The `:8090` server was stopped first, so
the phone had no other load. Raw logs: `cpu_timing/` (one flag-off run and
three flag-on repeats; chunk wall 214 s off, 223/232/233 s on including the
head/PPL work). Per-run totals of the 40 blocks were 23,432.7, 20,141.5 and
22,103.8 ms; the table uses the per-block median of the three repeats.

Accuracy gate (nothing changed numerically):

- PPL sum_nll is identical in all four runs: `count=1024
  sum_nll=2276.7647116676585 nll_per_token=2.2234030387379478
  ppl=9.23871714356183` (flag off and all three flag-on repeats).
- Direct logits byte compare (`Q4_DUMP_LOGITS`, 31-token serve prompt, same
  binary, flag off vs flag on): both files 993,280 bytes, sha256
  `f3c3b3944756c46aacb76c0b480738ebaa041cb0eb4523430f94be121aeb33e8`,
  byte-identical (`cpu_timing/gate_logits_sha256.txt`).

## Per-block results

`cpu_meas_ms` is the median per-block measured CPU MoE time; `cpu_est_ms` is
the old scaled estimate for comparison. `rel = cpu_meas_ms / wall_ms`.

| block | wall_ms | exec_ms | read_ms | read_bytes | read_GB_s | cpu_meas_ms | cpu_est_ms | rel |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 863.6 | 243.0 | 563.8 | 724,067,840 | 1.284 | 485.3 | 1370.7 | 0.562 |
| 1 | 908.4 | 281.3 | 561.9 | 733,679,360 | 1.306 | 554.7 | 1388.9 | 0.611 |
| 2 | 913.4 | 270.2 | 585.9 | 749,698,560 | 1.279 | 517.5 | 1419.2 | 0.567 |
| 3 | 960.7 | 264.3 | 594.2 | 659,991,040 | 1.111 | 494.3 | 1249.4 | 0.515 |
| 4 | 906.0 | 260.5 | 561.2 | 695,233,280 | 1.239 | 492.4 | 1316.1 | 0.543 |
| 5 | 914.0 | 261.2 | 550.0 | 663,194,880 | 1.206 | 555.8 | 1255.5 | 0.608 |
| 6 | 928.8 | 283.3 | 535.0 | 666,398,720 | 1.246 | 508.5 | 1261.5 | 0.547 |
| 7 | 983.0 | 283.6 | 546.9 | 679,214,080 | 1.242 | 506.6 | 1285.8 | 0.515 |
| 8 | 892.8 | 269.0 | 561.7 | 698,437,120 | 1.243 | 509.2 | 1322.2 | 0.570 |
| 9 | 918.1 | 262.0 | 557.7 | 656,787,200 | 1.178 | 537.2 | 1243.3 | 0.585 |
| 10 | 957.7 | 256.1 | 583.5 | 631,156,480 | 1.082 | 590.2 | 1194.8 | 0.616 |
| 11 | 901.2 | 249.9 | 543.6 | 615,137,280 | 1.132 | 503.4 | 1164.5 | 0.559 |
| 12 | 890.7 | 246.6 | 542.0 | 605,525,760 | 1.117 | 530.2 | 1146.3 | 0.595 |
| 13 | 904.3 | 245.5 | 642.3 | 640,768,000 | 0.998 | 520.9 | 1213.0 | 0.576 |
| 14 | 916.4 | 263.7 | 595.1 | 762,513,920 | 1.281 | 500.0 | 1443.5 | 0.546 |
| 15 | 907.4 | 255.3 | 506.6 | 605,525,760 | 1.195 | 583.0 | 1146.3 | 0.642 |
| 16 | 949.3 | 260.7 | 538.1 | 650,379,520 | 1.209 | 531.6 | 1231.2 | 0.560 |
| 17 | 939.2 | 256.8 | 585.3 | 650,379,520 | 1.111 | 550.9 | 1231.2 | 0.587 |
| 18 | 935.5 | 265.3 | 544.0 | 717,660,160 | 1.319 | 513.6 | 1358.6 | 0.549 |
| 19 | 837.0 | 245.1 | 490.6 | 528,633,600 | 1.077 | 577.1 | 1000.7 | 0.689 |
| 20 | 932.8 | 270.3 | 462.7 | 605,525,760 | 1.309 | 555.8 | 1146.3 | 0.596 |
| 21 | 920.0 | 253.1 | 573.1 | 643,971,840 | 1.124 | 515.8 | 1219.1 | 0.561 |
| 22 | 892.0 | 243.1 | 539.6 | 640,768,000 | 1.188 | 530.1 | 1213.0 | 0.594 |
| 23 | 877.3 | 260.3 | 525.7 | 679,214,080 | 1.292 | 522.9 | 1285.8 | 0.596 |
| 24 | 871.5 | 234.1 | 464.6 | 525,429,760 | 1.131 | 630.4 | 994.7 | 0.723 |
| 25 | 916.3 | 252.3 | 574.9 | 595,914,240 | 1.037 | 590.6 | 1128.1 | 0.645 |
| 26 | 901.7 | 248.8 | 533.2 | 653,583,360 | 1.226 | 591.0 | 1237.3 | 0.655 |
| 27 | 922.9 | 252.0 | 575.1 | 624,748,800 | 1.086 | 607.6 | 1182.7 | 0.658 |
| 28 | 866.0 | 258.8 | 455.6 | 634,360,320 | 1.392 | 648.8 | 1200.9 | 0.749 |
| 29 | 886.7 | 254.5 | 508.8 | 624,748,800 | 1.228 | 580.6 | 1182.7 | 0.655 |
| 30 | 934.6 | 272.3 | 601.2 | 679,214,080 | 1.130 | 583.4 | 1285.8 | 0.624 |
| 31 | 908.9 | 262.3 | 479.9 | 583,098,880 | 1.215 | 619.5 | 1103.8 | 0.682 |
| 32 | 948.4 | 261.5 | 504.9 | 605,525,760 | 1.199 | 639.8 | 1146.3 | 0.675 |
| 33 | 948.6 | 271.9 | 578.5 | 631,156,480 | 1.091 | 602.3 | 1194.8 | 0.635 |
| 34 | 946.8 | 271.0 | 518.8 | 637,564,160 | 1.229 | 504.5 | 1206.9 | 0.533 |
| 35 | 934.9 | 272.5 | 523.4 | 676,010,240 | 1.291 | 483.7 | 1279.7 | 0.517 |
| 36 | 844.0 | 266.4 | 466.9 | 647,175,680 | 1.386 | 504.5 | 1225.1 | 0.598 |
| 37 | 891.4 | 253.2 | 473.8 | 621,544,960 | 1.312 | 495.0 | 1176.6 | 0.555 |
| 38 | 596.0 | 225.0 | 447.6 | 650,379,520 | 1.453 | 509.5 | 1231.2 | 0.855 |
| 39 | 711.9 | 253.9 | 472.0 | 698,437,120 | 1.480 | 528.5 | 1322.2 | 0.742 |

## Totals

| Metric | Value |
|---|---:|
| Sum NPU wall | 35,980.2 ms (35.98 s) |
| Sum NPU read time | 21,469.7 ms (21.47 s, 59.7% of wall) |
| Sum NPU exec time | 10,360.7 ms (10.36 s, 28.8% of wall) |
| Sum CPU measured (per-block medians) | **21,806.7 ms (21.81 s)** |
| CPU measured run totals (3 repeats) | 23,432.7 / 20,141.5 / 22,103.8 ms |
| Old CPU estimate total (retired) | 49,205.7 ms (49.21 s) |
| rel for total (CPU measured / NPU wall) | **0.606** |
| NPU wall / CPU measured | 1.650 (NPU is 65% slower) |
| Payload read | 25,992,753,920 B (25.99 GB, 24.21 GiB) |
| Idle NPU read rate | 1.211 GB/s weighted (mean 1.216) |

## Whole-chunk share

Chunk total is about **286 s** after the sdot kernels.

| Item | Time | Share of 286 s chunk |
|---|---:|---:|
| CPU measured MoE (40 blocks) | 21.81 s | 7.62% |
| NPU measured MoE wall (40 blocks) | 35.98 s | 12.58% |
| Saving with NPU (CPU - NPU) | **-14.17 s** | **-4.96%** |

The NPU cannot save part of the chunk here: it makes the chunk about **14.2 s
slower** (286 s -> about 300 s, +5.0%). The best possible saving if NPU MoE
were free would be 21.8 s (7.62%); the measured NPU is 14.2 s slower than the
CPU it would replace.

## Spread

- NPU slowest block: block 7, wall 983.0 ms for 679,214,080 B = 1.518 ms/MB
  (1.242 GB/s). NPU fastest block: block 38, wall 596.0 ms for 650,379,520 B
  = 0.961 ms/MB (1.453 GB/s). NPU wall spread 1.65x; bytes 525.4-762.5 MB.
- CPU measured fastest block: 35 at 483.7 ms; slowest: 28 at 648.8 ms.
  Blocks 24-33 are slower (580-650 ms) than blocks 0-23; blocks 34-37 drop
  back to 495-505 ms. Per-block repeat spread is up to 226.5 ms.
- Estimate vs measurement: the old estimate is larger than the measured CPU
  on **all 40 blocks** (ratio 1.58x to 2.89x). Largest gap: **block 14**, old
  estimate 1443.5 ms vs measured 500.0 ms, **+943.5 ms (2.89x)**. Block 0 is
  next at +885.4 ms (1370.7 vs 485.3), then block 2 at +901.7 ms
  (1419.2 vs 517.5). Smallest ratio is block 24 (994.7 vs 630.4, 1.58x).
  The estimate came from the old layer-11 NEON reference (21.1 GMAC/s); the
  sdot kernels in the engine are about 2.2x faster.

## NPU vs CPU (measured baseline)

- NPU total 35.98 s vs measured CPU total 21.81 s: **rel = 0.606**, i.e. the
  NPU is **1.65x slower** than the CPU MoE it would replace. Every block has
  rel < 1 (0.515-0.855).
- The earlier 1.368x NPU margin (against the scaled estimate) **does not
  hold**; it shrinks and reverses into a 1.65x NPU loss. The estimate was
  49.21 s; the measured CPU is 21.81 s, 2.26x lower.
- Idle NPU read rate is 1.211 GB/s weighted (per-block 0.998-1.480 GB/s), vs
  0.508 GB/s during build load and 0.89 GB/s earlier on block 0. Even at the
  idle read rate the NPU wall (35.98 s) is slower than CPU MoE (21.81 s);
  storage read alone (21.47 s) is about equal to the whole CPU MoE time.

## Pipeline mode: double-buffered pread overlap (2026-12-26)

Change in `tools/npu/npu-expert/qnn_stream_dense.c` (old `run` path unchanged):
a new `runall [--pipeline] <manifest> <Btok> <Bshape>` mode. The serial
`runall` mode reads a full block payload, then executes it, with one buffer.
The `--pipeline` mode uses two full-block payload buffers (slot 0 = even
blocks, slot 1 = odd blocks, each sized to the largest payload of that
slot: 762,513,920 B and 733,679,360 B) and a reader thread. The reader uses
`pread` in 8 MiB pieces from offset 4096 after `posix_fadvise(DONTNEED)` to
read block N+1 while the main thread executes block N on the NPU. The main
thread waits for the slot and counts that wait as `starved_ms`, executes the
block, frees the old slot/context, and preloads the context for block N+2.
Two block contexts are live at the same time (current and next). Math,
routing and output are unchanged; `[wsum] bad_tokens=0 worst_diff=0.000000`
on all 40 blocks in every pipeline run.

Manifest per block: `<blk> <ctx> <dense> <x> <ids> <w> <out>`, with the same
one context per block as `sweep40.sh` (first `real_blk{b}_e*_b64.htp.bin`).
The phone had no server running (`/data/local/tmp/qwen4chat/stop.sh`, no
`qwen4*` process) for all measurements. Raw logs: `sweep40_serial.log`
(fresh old serial `run` loop, 40 blocks), `sweep40_pipeline_r1.log`,
`sweep40_pipeline_r2.log`, `sweep40_pipeline_r3.log` (`runall --pipeline`,
three passes). `[block]` lines log wall, read, exec and starved time (plus
copy/prep/acc/calls/setup/bytes); `[total]` and `[mem]` log totals and peak
RSS. After measurements the server was restarted with the same settings
(`LLAMA_CTX=16384`, `qwen4_stack_16k_cache`, `kv=q8_0`, `:8090`); `/healthz`
returned `ok` (PID 26803).

### Byte-identical output gate

All 40 block outputs were written by both the old serial path
(`data/ser_blk{b}_out.f32`) and the pipeline path
(`data/pipe_blk{b}_out.f32`) and hashed on the phone
(`sweep40_pipeline_out_sha256.txt`): **40/40 pairs have the same sha256**
(80 hashes, 0 mismatches).

### Measured totals, all 40 blocks, idle phone

| Mode | Total wall_ms | read_ms | exec_ms | starved_ms |
|---|---:|---:|---:|---:|
| Old serial (`sweep40.log`, 2026-12-26 earlier) | 35,980.2 | 21,469.7 | 10,360.7 | n/a |
| Fresh serial recheck (`sweep40_serial.log`) | 34,159.0 | 19,801.1 | 10,314.0 | n/a |
| Pipeline run 1 (`sweep40_pipeline_r1.log`) | **24,349.0** | 13,901.3 | 10,334.4 | **450.0** |
| Pipeline run 2 (`sweep40_pipeline_r2.log`) | 25,453.6 | 13,725.6 | 10,516.1 | 522.4 |
| Pipeline run 3 (`sweep40_pipeline_r3.log`) | 30,590.2 | 13,972.5 | 11,307.2 | 449.7 |

Pipeline wall excludes setup and routing/context preload (`setup_ms` in
`[total]` is 1,709.4 / 1,714.4 / 1,825.5 ms; `process_wall_ms` including
them is 26,761.2 / 27,909.3 / 33,210.4 ms) and is the sum of per-block wait
plus execution. The fresh serial recheck reports `read_ms` 19,801.1,
`exec_ms` 10,314.0, plus copy 3,081.3, prep 14,221.9, acc 1,644.2 ms (the
old `run` path overlaps its chunk reader with compute, so components sum to
more than wall). The pipeline read total is 13.90 s for 25.99 GB = 1.87 GB/s
weighted; the reader is ahead of compute on almost all blocks, so starved
time is only 450 ms (mostly block 0, 437.1 ms; block 18, 12.9 ms).

The headline pipeline result is run 1, **24.35 s**; the three measured runs
are 24.35 / 25.45 / 30.59 s (median 25.45 s). Run 3 was slower (higher
prep/exec times) after the phone had done several back-to-back passes and is
reported for range, not hidden. Pipeline 24.35 s vs serial 35.98 s saves
**11.63 s** (24.35/35.98 = 0.677), but it is still **2.54 s slower than CPU
MoE 21.81 s** (1.116x).

### Per-block pipeline results (run 1, `[block]` lines)

`other_ms` is `copy_ms + prep_ms + acc_ms` (not read or execute).

| block | wall_ms | read_ms | exec_ms | starved_ms | other_ms | bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1184.7 | 489.0 | 246.1 | 437.1 | 487 | 724067840 |
| 1 | 335.1 | 458.3 | 227.1 | 0.0 | 104 | 733679360 |
| 2 | 346.0 | 378.4 | 230.3 | 0.0 | 108 | 749698560 |
| 3 | 319.1 | 344.7 | 219.8 | 0.0 | 96 | 659991040 |
| 4 | 337.2 | 357.0 | 221.0 | 0.0 | 109 | 695233280 |
| 5 | 318.1 | 317.7 | 217.6 | 0.0 | 97 | 663194880 |
| 6 | 321.9 | 346.3 | 220.7 | 0.0 | 98 | 666398720 |
| 7 | 329.3 | 319.1 | 228.5 | 0.0 | 97 | 679214080 |
| 8 | 327.7 | 393.4 | 222.6 | 0.0 | 101 | 698437120 |
| 9 | 321.4 | 319.1 | 213.7 | 0.0 | 99 | 656787200 |
| 10 | 322.9 | 315.8 | 214.4 | 0.0 | 100 | 631156480 |
| 11 | 673.4 | 297.6 | 276.7 | 0.0 | 364 | 615137280 |
| 12 | 757.5 | 302.7 | 254.4 | 0.0 | 489 | 605525760 |
| 13 | 682.0 | 445.6 | 275.7 | 0.0 | 392 | 640768000 |
| 14 | 780.3 | 407.5 | 297.4 | 0.0 | 460 | 762513920 |
| 15 | 322.2 | 306.2 | 214.4 | 0.0 | 100 | 605525760 |
| 16 | 315.8 | 336.0 | 218.1 | 0.0 | 94 | 650379520 |
| 17 | 309.5 | 340.7 | 210.9 | 0.0 | 95 | 650379520 |
| 18 | 377.8 | 385.6 | 219.4 | 12.9 | 136 | 717660160 |
| 19 | 772.1 | 258.6 | 268.8 | 0.0 | 481 | 528633600 |
| 20 | 859.1 | 329.8 | 297.1 | 0.0 | 547 | 605525760 |
| 21 | 801.6 | 348.0 | 257.8 | 0.0 | 529 | 643971840 |
| 22 | 804.1 | 292.1 | 263.1 | 0.0 | 528 | 640768000 |
| 23 | 804.5 | 319.7 | 295.6 | 0.0 | 493 | 679214080 |
| 24 | 423.8 | 245.7 | 217.4 | 0.0 | 195 | 525429760 |
| 25 | 873.9 | 285.0 | 274.0 | 0.0 | 585 | 595914240 |
| 26 | 574.3 | 353.6 | 261.5 | 0.0 | 293 | 653583360 |
| 27 | 769.5 | 353.4 | 289.9 | 0.0 | 464 | 624748800 |
| 28 | 764.8 | 334.4 | 288.3 | 0.0 | 463 | 634360320 |
| 29 | 767.7 | 319.2 | 270.5 | 0.0 | 485 | 624748800 |
| 30 | 602.4 | 322.7 | 279.5 | 0.0 | 303 | 679214080 |
| 31 | 813.6 | 292.6 | 289.3 | 0.0 | 509 | 583098880 |
| 32 | 779.0 | 426.4 | 301.5 | 0.0 | 463 | 605525760 |
| 33 | 706.8 | 310.2 | 283.0 | 0.0 | 402 | 631156480 |
| 34 | 813.1 | 318.0 | 282.7 | 0.0 | 511 | 637564160 |
| 35 | 851.0 | 391.4 | 300.5 | 0.0 | 535 | 676010240 |
| 36 | 802.9 | 456.3 | 311.6 | 0.0 | 474 | 647175680 |
| 37 | 547.7 | 302.6 | 241.8 | 0.0 | 282 | 621544960 |
| 38 | 733.8 | 333.2 | 293.4 | 0.0 | 425 | 650379520 |
| 39 | 801.4 | 447.7 | 338.3 | 0.0 | 450 | 698437120 |

### Memory in pipeline mode (two contexts live)

`[mem]` lines read `/proc/self/status` `VmHWM` (peak RSS):

| Run | VmHWM at end | VmRSS at end |
|---|---:|---:|
| 1 | 1,498,036 kB (1.50 GB, 1.43 GiB) | 13,624 kB |
| 2 | 1,498,112 kB | 13,848 kB |
| 3 | 1,497,884 kB | 13,476 kB |

Peak RSS is **1.50 GB** with two live block contexts and the two full-block
payload buffers (1,496,193,280 B = 1.496 GB); the extra is context and QNN
overhead. This is about **21% of 7 GB** (7,000,000 kB), so it fits
comfortably in 7 GB. The phone reported `MemAvailable` about 3.17 GB at the
end of each run.

### Half-bytes projection (PROJECTION ONLY, NOT MEASURED)

**This is a projection, not a measurement.** Simulated block-level pipeline
with the measured run-1 per-block read times and measured per-block compute
work (`wall_ms - starved_ms`), each read time replaced by half of itself
(3,203,840 B payload/expert -> 1,601,920 B, as ternary weights mapped to the
NPU native int4 would do). The same model run on the unmodified read times
reproduces run 1 as 24.68 s vs 24.35 s measured (+0.33 s, +1.3%), and
reproduces per-run starved time within about 0.33 s, so the model is
validated against the measured pipeline.

| Item (projection only) | Full payload (measured run 1) | Half payload (projected) |
|---|---:|---:|
| Read time total | 13.90 s (measured) | **6.95 s (projected)** |
| Starved-on-storage total | 0.45 s (measured) | 0.24 s (projected) |
| Wall total, 40 blocks | 24.35 s (measured) | **24.14 s (projected)** |

The pipeline is compute-bound at full payload size (compute work is about
23.9 s of the 24.35 s wall), so halving bytes only removes about **0.21 s**
of wall; the projected wall is **24.14 s** (projection only, not measured).
Even this projection remains above CPU MoE 21.81 s (about 1.11x slower).

## Whole-chunk share with pipelined NPU

Chunk total is about **286 s** after the sdot kernels.

| Item | Time (1,024-token chunk) | Share of 286 s chunk |
|---|---:|---:|
| CPU measured MoE (40 blocks) | 21.81 s | 7.62% |
| NPU serial MoE wall (40 blocks) | 35.98 s | 12.58% |
| NPU pipelined MoE wall (40 blocks, run 1) | **24.35 s** | **8.51%** |
| NPU pipelined run 2 / run 3 (range) | 25.45 s / 30.59 s | 8.90% / 10.70% |
| NPU pipelined saving vs serial (35.98 - 24.35) | **11.63 s** | **4.07%** |
| NPU pipelined vs CPU (24.35 - 21.81) | +2.54 s | +0.89% |

Pipeline overlap recovers 11.63 s of the 14.17 s NPU deficit against the
measured CPU, but the pipelined NPU is still 2.54 s slower than CPU MoE
(1.12x). The half-bytes projection (projection only) is 24.14 s = 8.44% of
the 286 s chunk, still 2.33 s above CPU MoE.
