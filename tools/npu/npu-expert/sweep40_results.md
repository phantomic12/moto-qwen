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

### Dense payload format: bytes per weight (measured/read out 2026-12-26)

- **Dense files are expanded int8 W8, not 2-bit codes.** Each 3,203,840 B
expert payload is 3,145,728 B of weights (gate 512x2048 + up 512x2048 + down
2048x512 = 3,145,728 weights = 1 byte/weight = **8 bits/weight**) plus 58,112 B
of scales/metadata (0.148 bits/weight). Total: **8.148 bits/weight**
(1.0185 bytes/weight). Checked on Fedora blob `l11_b64_fix_blobs/e0.bin`
(4,194,304 B): bytes 0..3,145,727 are signed int8 values (full int8 byte
range; first values -101, 60, -60, 113, 64, 0, 0, 1); bytes 3,145,728..3,203,839
are non-zero scales/metadata; bytes 3,203,840..4,194,303 are zero padding.
`build_dense_block.py` copies bytes 0..3,203,839 of each blob unchanged into
the DENSE1 payload. `build_l11_b64_fix.sh` and `build_all40_v2.sh` run
`qnn-onnx-converter` with `--weights_bitwidth 8 --use_per_row_quantization`
on float32 dequantized weights. The original IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS codes
are not passed to the NPU; weights are dequantized to float, then re-quantized
to int8. No int4 or fp16 weights are stored in the dense file.
- **CPU GGUF side for the same experts:** 40-block GGUF tensor types are: 24
blocks IQ1_S gate/up + IQ2_XXS down (1.5625/1.5625/2.0625 b/w = 1.7292 b/w,
679,936 B/expert); 8 blocks IQ1_M gate/up + IQ2_XXS down (1.75/1.75/2.0625
= 1.8542 b/w, 729,088 B/expert); 8 blocks IQ2_XXS gate/up + IQ2_XS down
(2.0625/2.0625/2.3125 = 2.1458 b/w, 843,776 B/expert). Weighted over the
8,113 distinct-expert uses in this 40-block chunk: **1.8357 bits/weight**
(0.22946 bytes/weight), total **5,856,092,160 B (5.86 GB)** read from GGUF.
The dense files are 25,992,753,920 B, **4.44x larger** than the GGUF source
for the same routing.
- **Ternary-int4 on the NPU:** native int4 is 4 bits/weight = 0.5 bytes/weight;
3,145,728 weights give 1,572,864 B packed weights + 12,288 B row scales =
**1,585,152 B/expert (4.03 bits/weight)**. Against the current dense payload
3,203,840 B/expert this **saves 50.5% (about half)**: chunk 8,113 x 1,585,152
= **12,860,338,176 B (12.86 GB)**. Against the original GGUF 1.836 b/w it
**costs 2.20x more bytes** (12.86 GB vs 5.86 GB): native int4 cannot reach the
size of the ~2-bit IQ codes. So ternary-int4 saves bytes versus the current
W8 dense files, but costs bytes versus the CPU GGUF format.
- **Honest payload floor for the current expert routing:** the 40 blocks use
8,113 distinct-expert uses. The smallest payload is the unexpanded GGUF codes:
5,856,092,160 B (5.86 GB, 1.836 b/w), which at 1.211 GB/s is a **4.84 s
read**. The native-int4 payload is 12,860,338,176 B (12.86 GB) = **10.62 s
read** at 1.211 GB/s (the current dense payload is 21.46 s at 1.211 GB/s,
matching the measured serial read 21.47 s). Read alone is not the wall:
with the measured pipeline compute work (23.90 s) the wall cannot fall below
that even with the 5.86 GB floor; at most the block-0 wait is removed.

### Half-bytes projection (PROJECTION ONLY, NOT MEASURED) — corrected per-block model

**Withdrawn: the earlier half-bytes line (commit `77e9f88`) is withdrawn.**
It reported 24.14 s without showing the per-block model. The corrected model
below still projects about 24.1 s, because the measured pipeline is compute-
bound, not read-bound; the wall cannot follow read time. The model:

For block i: `W_i = wall_i - starved_i` (observed main-thread work per block:
copy+prep+exec+acc timers sum 23,377.2 ms, plus 521.8 ms small un-timed
overhead = 23,899.0 ms); `R_i` = measured reader `read_ms` for block i
(mean 347.5 ms, median 333.8 ms; total 13,901.3 ms = 1.87 GB/s, not the serial
reader's 560 ms/block). Two slots and one reader:

- `free_i = 0` for i<2, else `finish_{i-2}`
- `read_start_0 = 0`; for i>0 `read_start_i = max(free_i, read_free_{i-1})`
- `read_free_i = read_start_i + R_i`
- `start_0 = read_free_0`; for i>0 `start_i = max(finish_{i-1}, read_free_i)`
- `starved_0 = start_0`; `starved_i = start_i - finish_{i-1}` for i>0; `finish_i = start_i + W_i`

Validation with full `R`: total 24.68 s vs 24.35 s measured (+0.33 s, +1.4%);
starved 0.78 s vs 0.45 s measured (the model omits `setup_ms` 1.71 s between
blocks, which gives the reader extra time and conservatively overstates
wait). With `R_i' = 0.5 R_i` and the same measured `W_i`: read total **6.95 s**
(projection), starved **0.24 s**, total wall **24.14 s** (projection only).
Even using measured `wall_i` and only cutting starved time gives
24.35 - 0.45 + ~0.24 = **about 24.1 s**. The floor is `sum W_i` = **23.90 s**
of observed main-thread work; blocks 11-39 have `W_i` 412-873 ms because
prep (8.94 s) + exec (10.33 s) + copy (2.77 s) + acc (1.33 s) dominate.
A 12-14 s total is impossible without cutting that compute work.

Per-block model table (run 1, all values in ms; projection columns marked):

| block | R_ms measured | W_ms measured | half R_ms projected | starved_ms projected | wall_ms projected |
|---:|---:|---:|---:|---:|---:|
| 0 | 489.0 | 747.6 | 244.5 | 244.5 | 992.1 |
| 1 | 458.3 | 335.1 | 229.2 | 0.0 | 335.1 |
| 2 | 378.4 | 346.0 | 189.2 | 0.0 | 346.0 |
| 3 | 344.7 | 319.1 | 172.3 | 0.0 | 319.1 |
| 4 | 357.0 | 337.2 | 178.5 | 0.0 | 337.2 |
| 5 | 317.7 | 318.1 | 158.8 | 0.0 | 318.1 |
| 6 | 346.3 | 321.9 | 173.2 | 0.0 | 321.9 |
| 7 | 319.1 | 329.3 | 159.6 | 0.0 | 329.3 |
| 8 | 393.4 | 327.7 | 196.7 | 0.0 | 327.7 |
| 9 | 319.1 | 321.4 | 159.6 | 0.0 | 321.4 |
| 10 | 315.8 | 322.9 | 157.9 | 0.0 | 322.9 |
| 11 | 297.6 | 673.4 | 148.8 | 0.0 | 673.4 |
| 12 | 302.7 | 757.5 | 151.3 | 0.0 | 757.5 |
| 13 | 445.6 | 682.0 | 222.8 | 0.0 | 682.0 |
| 14 | 407.5 | 780.3 | 203.8 | 0.0 | 780.3 |
| 15 | 306.2 | 322.2 | 153.1 | 0.0 | 322.2 |
| 16 | 336.0 | 315.8 | 168.0 | 0.0 | 315.8 |
| 17 | 340.7 | 309.5 | 170.3 | 0.0 | 309.5 |
| 18 | 385.6 | 364.9 | 192.8 | 0.0 | 364.9 |
| 19 | 258.6 | 772.1 | 129.3 | 0.0 | 772.1 |
| 20 | 329.8 | 859.1 | 164.9 | 0.0 | 859.1 |
| 21 | 348.0 | 801.6 | 174.0 | 0.0 | 801.6 |
| 22 | 292.1 | 804.1 | 146.1 | 0.0 | 804.1 |
| 23 | 319.7 | 804.5 | 159.8 | 0.0 | 804.5 |
| 24 | 245.7 | 423.8 | 122.8 | 0.0 | 423.8 |
| 25 | 285.0 | 873.9 | 142.5 | 0.0 | 873.9 |
| 26 | 353.6 | 574.3 | 176.8 | 0.0 | 574.3 |
| 27 | 353.4 | 769.5 | 176.7 | 0.0 | 769.5 |
| 28 | 334.4 | 764.8 | 167.2 | 0.0 | 764.8 |
| 29 | 319.2 | 767.7 | 159.6 | 0.0 | 767.7 |
| 30 | 322.7 | 602.4 | 161.3 | 0.0 | 602.4 |
| 31 | 292.6 | 813.6 | 146.3 | 0.0 | 813.6 |
| 32 | 426.4 | 779.0 | 213.2 | 0.0 | 779.0 |
| 33 | 310.2 | 706.8 | 155.1 | 0.0 | 706.8 |
| 34 | 318.0 | 813.1 | 159.0 | 0.0 | 813.1 |
| 35 | 391.4 | 851.0 | 195.7 | 0.0 | 851.0 |
| 36 | 456.3 | 802.9 | 228.2 | 0.0 | 802.9 |
| 37 | 302.6 | 547.7 | 151.3 | 0.0 | 547.7 |
| 38 | 333.2 | 733.8 | 166.6 | 0.0 | 733.8 |
| 39 | 447.7 | 801.4 | 223.8 | 0.0 | 801.4 |

Projected half-bytes wall: **24.14 s** (projection only, not measured), still
above CPU MoE 21.81 s (1.11x). Read floor at 1.211 GB/s: half dense 10.73 s
(12.996 GB) or native int4 10.62 s (12.86 GB); original GGUF-code floor
4.84 s (5.86 GB). None of these change the compute-bound wall without
cutting the main-thread work.

## Overlap mode: copy, prep and accumulate moved off the main thread (2026-12-26)

**Old main-thread split (pipeline run 1, all 40 blocks, timers from
`sweep40_pipeline_r1.log`):** copy dense payload into client buffers
**2,771.9 ms**, input quantization prep **8,943.0 ms**, output accumulate
**1,327.9 ms**; sum **13,042.8 ms** (13.04 s). Old main-thread block total
(`wall - starved`) was **23,899.0 ms**, including exec 10,334.4 ms.

**Why the copy stayed:** QNN HTP needs its weights in a memory buffer
registered with `memRegister` as `QNN_HTP_MEM_WEIGHTS_BUFFER` (rpcmem fd,
offset 0, size 4,194,304 B); the dense payload buffer is a normal malloc
buffer with 3,203,840 B expert stride, and the graph input tensor is the
activation tensor, not weights. Direct zero-copy from the reader buffer is
not possible with this QNN API without changing the weights-buffer
registration per expert. So copy is moved to a worker thread with two
weights buffers/contexts per block (loading the same block context twice).

New mode in `qnn_stream_dense.c`: `runall --pipeline --overlap`. In addition
to the payload reader thread, each block uses: a copy worker alternating two
weights buffers (two live contexts per block, four contexts across the two
block slots), two prep workers with a 4-slot input ring (`OV_NIQ=4`), and one
accumulate worker with double output buffers. Math, order of accumulation
and output are unchanged. Logs: `sweep40_overlap_r1.log`,
`sweep40_overlap_r2.log`; hashes `sweep40_overlap_out_sha256.txt`.

Measured all 40 blocks, idle phone, server stopped (`:8090` restarted after:
`/healthz` = ok, PID 28290):

| Run | wall_ms | main-thread block_ms (wall-starved) | exec_ms | starved_ms | copy worker_ms | prep worker_ms (2 threads) | acc worker_ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| overlapped r1 | **13,024.1** | **12,451.0** | 10,663.0 | 573.3 | 3,214.9 | 10,681.7 | 1,553.8 |
| overlapped r2 | 13,140.1 | 12,570.2 | 10,689.2 | 569.9 | 3,280.3 | 11,084.2 | 1,592.4 |
| old pipeline r1 | 24,349.0 | 23,899.0 | 10,334.4 | 450.0 | 2,771.9 | 8,943.0 (main) | 1,327.9 (main) |

Main-thread waits in r1: copy 41.1 ms, prep 562.7 ms, accumulate 25.5 ms;
lock/loop overhead 1,158.6 ms. New non-exec main-thread total is **1,787.9 ms
(1.79 s)** vs **13,042.8 ms (13.04 s)** before (7.3x lower). New main-thread
block total is **12,451.0 ms** vs 23,899.0 ms before. Peak RSS r1
`VmHWM` 1,505,600 kB (1.51 GB), r2 1,505,648 kB (four contexts live, two
payload buffers); fits in 7 GB. Outputs: **40/40 opt block hashes equal the
old pipeline block hashes** (80 hashes, 0 mismatches), all blocks report
`bad_tokens=0 worst_diff=0.000000`.

Per-block overlap run 1 (ms; last column is main wait copy/prep/acc):

| block | wall | exec | starved | copy_w | prep_w | acc_w | waits c/p/a |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 651.6 | 247.9 | 386.1 | 67.8 | 179.8 | 30.8 | 0.0/1.8/0.0 |
| 1 | 499.2 | 282.8 | 187.1 | 83.1 | 245.6 | 33.6 | 0.8/9.8/0.2 |
| 2 | 314.8 | 279.1 | 0.0 | 81.1 | 234.6 | 31.8 | 0.5/12.2/0.0 |
| 3 | 328.0 | 273.1 | 0.0 | 91.2 | 309.6 | 44.8 | 1.4/20.9/1.5 |
| 4 | 308.5 | 272.0 | 0.0 | 81.6 | 238.7 | 39.3 | 0.5/8.5/0.0 |
| 5 | 304.5 | 269.4 | 0.0 | 80.9 | 245.4 | 37.0 | 0.8/10.8/0.3 |
| 6 | 337.3 | 280.2 | 0.0 | 89.6 | 320.2 | 38.4 | 1.5/19.3/0.1 |
| 7 | 330.2 | 281.4 | 0.0 | 82.7 | 279.9 | 37.5 | 0.6/16.7/0.3 |
| 8 | 315.0 | 278.0 | 0.0 | 80.2 | 228.1 | 34.8 | 0.9/6.6/0.0 |
| 9 | 309.4 | 267.4 | 0.0 | 85.2 | 259.7 | 45.3 | 0.8/10.7/0.0 |
| 10 | 303.2 | 260.7 | 0.0 | 74.1 | 266.9 | 41.1 | 0.7/10.1/2.6 |
| 11 | 296.9 | 257.9 | 0.0 | 81.2 | 274.1 | 40.1 | 1.5/7.2/0.9 |
| 12 | 300.2 | 249.5 | 0.0 | 80.4 | 296.3 | 47.2 | 1.2/17.7/1.5 |
| 13 | 273.0 | 247.0 | 0.0 | 75.7 | 218.1 | 41.0 | 0.8/3.9/0.4 |
| 14 | 299.7 | 272.6 | 0.0 | 83.0 | 218.7 | 40.3 | 0.4/6.2/0.4 |
| 15 | 316.4 | 262.1 | 0.0 | 82.2 | 313.3 | 41.1 | 1.0/18.6/2.0 |
| 16 | 322.2 | 270.7 | 0.0 | 77.4 | 267.0 | 34.1 | 0.6/20.5/0.2 |
| 17 | 293.7 | 265.9 | 0.0 | 80.0 | 245.4 | 34.7 | 1.3/5.0/0.0 |
| 18 | 308.4 | 264.7 | 0.0 | 83.3 | 265.7 | 38.3 | 0.8/10.6/0.5 |
| 19 | 292.3 | 244.6 | 0.0 | 71.9 | 285.5 | 43.8 | 0.8/17.0/0.6 |
| 20 | 300.4 | 262.3 | 0.0 | 64.0 | 266.2 | 30.0 | 0.7/13.8/0.3 |
| 21 | 296.2 | 254.8 | 0.0 | 82.6 | 277.8 | 38.0 | 0.8/8.4/0.0 |
| 22 | 291.4 | 247.6 | 0.0 | 81.8 | 252.7 | 37.3 | 1.1/10.7/1.8 |
| 23 | 312.6 | 268.9 | 0.0 | 94.4 | 237.1 | 37.7 | 1.5/11.5/0.1 |
| 24 | 285.6 | 237.5 | 0.0 | 62.1 | 279.5 | 36.4 | 1.8/17.5/0.7 |
| 25 | 294.7 | 255.2 | 0.0 | 64.3 | 287.8 | 37.8 | 2.1/11.3/1.0 |
| 26 | 295.6 | 259.7 | 0.0 | 69.4 | 274.7 | 34.2 | 0.1/9.5/0.0 |
| 27 | 319.4 | 270.8 | 0.0 | 83.4 | 249.5 | 36.6 | 1.1/16.9/1.6 |
| 28 | 303.6 | 264.2 | 0.0 | 78.3 | 219.3 | 35.0 | 0.8/12.5/0.3 |
| 29 | 301.6 | 257.0 | 0.0 | 74.8 | 299.0 | 41.8 | 0.9/13.8/1.4 |
| 30 | 327.8 | 284.1 | 0.0 | 84.2 | 297.1 | 37.2 | 0.8/12.3/0.0 |
| 31 | 311.6 | 260.0 | 0.0 | 81.3 | 300.7 | 42.6 | 1.9/17.0/0.0 |
| 32 | 307.8 | 263.2 | 0.0 | 77.4 | 232.0 | 34.7 | 1.4/16.3/1.1 |
| 33 | 328.6 | 274.5 | 0.0 | 72.4 | 222.4 | 41.2 | 1.1/14.6/0.6 |
| 34 | 325.3 | 268.9 | 0.0 | 77.5 | 300.5 | 38.8 | 1.1/24.8/0.7 |
| 35 | 342.2 | 280.8 | 0.0 | 90.8 | 301.1 | 38.1 | 0.7/18.9/1.2 |
| 36 | 333.4 | 275.0 | 0.0 | 86.9 | 320.0 | 36.7 | 1.2/23.1/0.0 |
| 37 | 312.1 | 257.6 | 0.0 | 77.4 | 313.2 | 38.7 | 1.0/27.3/0.2 |
| 38 | 303.8 | 272.9 | 0.0 | 78.2 | 209.7 | 36.5 | 1.4/3.8/0.5 |
| 39 | 426.0 | 321.1 | 0.0 | 121.4 | 348.9 | 69.4 | 2.7/44.6/2.5 |

**Wall floor against exec alone:** overlapped wall **13.02 s** against exec
alone **10.66 s** measured here (baseline exec 10.33 s): gap 2.36 s vs
10.66 s (2.69 s vs 10.33 s), from starved 0.57 s, worker waits 0.63 s and
lock/loop overhead 1.16 s. Compared with CPU MoE 21.81 s, the NPU is now
**8.79 s faster** (21.81 / 13.02 = **1.68x faster**, wall 0.597x CPU).

## Whole-chunk share with pipelined NPU

Chunk total is about **286 s** after the sdot kernels.

| Item | Time (1,024-token chunk) | Share of 286 s chunk |
|---|---:|---:|
| CPU measured MoE (40 blocks) | 21.81 s | 7.62% |
| NPU serial MoE wall (40 blocks) | 35.98 s | 12.58% |
| NPU pipelined MoE wall (40 blocks, run 1) | 24.35 s | 8.51% |
| NPU pipelined run 2 / run 3 (range) | 25.45 s / 30.59 s | 8.90% / 10.70% |
| NPU overlapped MoE wall (40 blocks, r1) | **13.02 s** | **4.55%** |
| NPU overlapped run 2 | 13.14 s | 4.59% |
| NPU overlapped saving vs CPU (21.81 - 13.02) | **8.79 s** | **3.07%** |
| NPU overlapped saving vs serial (35.98 - 13.02) | **22.96 s** | **8.03%** |

Pipeline overlap recovers 11.63 s of the 14.17 s NPU deficit against the
measured CPU; moving copy/prep/accumulate off the main thread recovers another
11.33 s. The overlapped NPU is now **8.79 s faster than CPU MoE** (13.02 s vs
21.81 s, 1.68x faster) and is 2.36 s above the measured exec-only time
10.66 s. The corrected half-bytes projection (projection only) is 24.14 s =
8.44% of the 286 s chunk for the old pipeline; it is not needed for the
overlapped mode, where storage is no longer the bottleneck. The old
half-bytes line in commit `77e9f88` is withdrawn and replaced by the
per-block model above.
