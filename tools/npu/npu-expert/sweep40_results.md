# 40-block B64 W8 NPU sweep, idle phone (2026-12-26)

Tool: `tools/npu/npu-expert/sweep40.sh` (resumable, one line per block, raw log
`sweep40.log`). Phone: `rtwo`, QAIRT 2.53.0.261127. All 40 blocks were built
with fixed weights (12-worker build finished at 09:42:10Z). Before the sweep the
`:8090` chat server (PID 26684) was stopped via `/data/local/tmp/qwen4chat/stop.sh`
and `/healthz` returned no response; the adb connection was kept. After the
sweep the server was restarted with the same settings (`LLAMA_CTX=16384`,
`blood=/data/local/tmp/qwen4_stack_16k_cache`, `kv=q8_0`, listen `0.0.0.0:8090`,
new PID 24395) and `/healthz` returned `ok`.

Each block was run once in sequence with the fixed B64 W8 dense file
(`data/l11_blk{b}_dense.bin`) and one context from `ctx/l11_blk{b}_b64_fix/`
(any expert context of that block; expert 0 is not routed in every block).
`read_bytes` is the actual payload read (dense file size minus the 4,096-byte
DENSE1 header). `cpu_ms` is an **estimate**: layer 11 measured 1.221 s for
615,141,376 bytes = 1.985 ms/MB, scaled by that block's dense bytes
(`cpu40_ms.txt`). The CPU baseline is **not directly measured per block**.
`rel = cpu_ms / wall_ms`.

## Per-block results

| block | wall_ms | exec_ms | read_ms | read_bytes | read_GB_s | cpu_ms (est) | rel |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 863.6 | 243.0 | 563.8 | 724,067,840 | 1.284 | 1370.7 | 1.587 |
| 1 | 908.4 | 281.3 | 561.9 | 733,679,360 | 1.306 | 1388.9 | 1.529 |
| 2 | 913.4 | 270.2 | 585.9 | 749,698,560 | 1.279 | 1419.2 | 1.554 |
| 3 | 960.7 | 264.3 | 594.2 | 659,991,040 | 1.111 | 1249.4 | 1.301 |
| 4 | 906.0 | 260.5 | 561.2 | 695,233,280 | 1.239 | 1316.1 | 1.453 |
| 5 | 914.0 | 261.2 | 550.0 | 663,194,880 | 1.206 | 1255.5 | 1.374 |
| 6 | 928.8 | 283.3 | 535.0 | 666,398,720 | 1.246 | 1261.5 | 1.358 |
| 7 | 983.0 | 283.6 | 546.9 | 679,214,080 | 1.242 | 1285.8 | 1.308 |
| 8 | 892.8 | 269.0 | 561.7 | 698,437,120 | 1.243 | 1322.2 | 1.481 |
| 9 | 918.1 | 262.0 | 557.7 | 656,787,200 | 1.178 | 1243.3 | 1.354 |
| 10 | 957.7 | 256.1 | 583.5 | 631,156,480 | 1.082 | 1194.8 | 1.248 |
| 11 | 901.2 | 249.9 | 543.6 | 615,137,280 | 1.132 | 1164.5 | 1.292 |
| 12 | 890.7 | 246.6 | 542.0 | 605,525,760 | 1.117 | 1146.3 | 1.287 |
| 13 | 904.3 | 245.5 | 642.3 | 640,768,000 | 0.998 | 1213.0 | 1.341 |
| 14 | 916.4 | 263.7 | 595.1 | 762,513,920 | 1.281 | 1443.5 | 1.575 |
| 15 | 907.4 | 255.3 | 506.6 | 605,525,760 | 1.195 | 1146.3 | 1.263 |
| 16 | 949.3 | 260.7 | 538.1 | 650,379,520 | 1.209 | 1231.2 | 1.297 |
| 17 | 939.2 | 256.8 | 585.3 | 650,379,520 | 1.111 | 1231.2 | 1.311 |
| 18 | 935.5 | 265.3 | 544.0 | 717,660,160 | 1.319 | 1358.6 | 1.452 |
| 19 | 837.0 | 245.1 | 490.6 | 528,633,600 | 1.077 | 1000.7 | 1.196 |
| 20 | 932.8 | 270.3 | 462.7 | 605,525,760 | 1.309 | 1146.3 | 1.229 |
| 21 | 920.0 | 253.1 | 573.1 | 643,971,840 | 1.124 | 1219.1 | 1.325 |
| 22 | 892.0 | 243.1 | 539.6 | 640,768,000 | 1.188 | 1213.0 | 1.360 |
| 23 | 877.3 | 260.3 | 525.7 | 679,214,080 | 1.292 | 1285.8 | 1.466 |
| 24 | 871.5 | 234.1 | 464.6 | 525,429,760 | 1.131 | 994.7 | 1.141 |
| 25 | 916.3 | 252.3 | 574.9 | 595,914,240 | 1.037 | 1128.1 | 1.231 |
| 26 | 901.7 | 248.8 | 533.2 | 653,583,360 | 1.226 | 1237.3 | 1.372 |
| 27 | 922.9 | 252.0 | 575.1 | 624,748,800 | 1.086 | 1182.7 | 1.282 |
| 28 | 866.0 | 258.8 | 455.6 | 634,360,320 | 1.392 | 1200.9 | 1.387 |
| 29 | 886.7 | 254.5 | 508.8 | 624,748,800 | 1.228 | 1182.7 | 1.334 |
| 30 | 934.6 | 272.3 | 601.2 | 679,214,080 | 1.130 | 1285.8 | 1.376 |
| 31 | 908.9 | 262.3 | 479.9 | 583,098,880 | 1.215 | 1103.8 | 1.214 |
| 32 | 948.4 | 261.5 | 504.9 | 605,525,760 | 1.199 | 1146.3 | 1.209 |
| 33 | 948.6 | 271.9 | 578.5 | 631,156,480 | 1.091 | 1194.8 | 1.260 |
| 34 | 946.8 | 271.0 | 518.8 | 637,564,160 | 1.229 | 1206.9 | 1.275 |
| 35 | 934.9 | 272.5 | 523.4 | 676,010,240 | 1.291 | 1279.7 | 1.369 |
| 36 | 844.0 | 266.4 | 466.9 | 647,175,680 | 1.386 | 1225.1 | 1.452 |
| 37 | 891.4 | 253.2 | 473.8 | 621,544,960 | 1.312 | 1176.6 | 1.320 |
| 38 | 596.0 | 225.0 | 447.6 | 650,379,520 | 1.453 | 1231.2 | 2.066 |
| 39 | 711.9 | 253.9 | 472.0 | 698,437,120 | 1.480 | 1322.2 | 1.857 |

## Totals

| Metric | Value |
|---|---:|
| Sum NPU wall | 35,980.2 ms (35.98 s) |
| Sum read time | 21,469.7 ms (21.47 s, 59.7% of wall) |
| Sum exec time | 10,360.7 ms (10.36 s, 28.8% of wall) |
| Sum CPU estimate | 49,205.7 ms (49.21 s) |
| Read bytes | 25,992,753,920 B (25.99 GB, 24.21 GiB) |
| rel for total (CPU est / NPU wall) | **1.368** |
| Weighted idle read rate | 1.211 GB/s (25.993 GB / 21.470 s) |
| Mean per-block read rate | 1.216 GB/s |

Per-block bytes differ; total read time is 21.47 s, so the sweep is
read-dominated. Exec time (10.36 s) is 28.8% of wall; the rest is copy, prep
and accumulate.

## Spread

- Slowest block: **block 7**, wall 983.0 ms for 679,214,080 B = **1.518 ms/MB**
  (read 1.242 GB/s, rel 1.308).
- Fastest block: **block 38**, wall 596.0 ms for 650,379,520 B = **0.961 ms/MB**
  (read 1.453 GB/s, rel 2.066). Block 39 is next at 711.9 ms (1.069 ms/MB).
- Wall spread is **1.65x** (596.0 to 983.0 ms), but bytes vary only from
  525,429,760 B (block 24) to 762,513,920 B (block 14), a 1.45x range.
- The per-byte rate varies from 0.961 to 1.739 ms/MB. Read rate varies from
  0.998 GB/s (block 13) to 1.480 GB/s (block 39). So both the bytes per block
  and the per-block read rate differ; blocks 38 and 39 got the highest read
  rates and block 13 the lowest. Rel tracks bytes only weakly (slowest block 7
  has rel 1.31, not the lowest; fastest block 38 has rel 2.07).

## NPU vs CPU estimate

- On an idle phone the NPU total (35.98 s) **beats the scaled CPU estimate
  (49.21 s) by 13.23 s**: the CPU estimate is 1.368x the NPU wall, i.e. the
  NPU is 1.37x faster (CPU time is 37% larger). Every block has rel > 1.
- This compares the measured NPU wall against a **CPU estimate scaled from
  layer 11** (1.985 ms/MB), not a directly measured per-block CPU MoE time.
  The CPU baseline is still not directly measured per block.
- Read rate comparison: idle sweep weighted **1.211 GB/s** (per-block range
  0.998-1.480 GB/s), vs **0.508 GB/s** measured during the build load (2.4x
  slower) and **0.89 GB/s** measured earlier on block 0 (1.36x slower). The
  earlier build-load numbers were storage-contended; the idle NPU result above
  uses the idle rate.
- The measured storage read cost alone (21.47 s at 1.211 GB/s) is 44% of the
  CPU estimate. At the build-load rate (0.508 GB/s) the same 25.99 GB would
  take about 51.2 s, which would exceed the CPU estimate before any compute.
  So the NPU win depends on the idle storage rate; NPU compute is not the
  limit.
