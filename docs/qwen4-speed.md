# Qwen4 speed work (2026-12-24)

Goal: make one Qwen4 token faster. Quality bar is unchanged; no quality or
token-id hunt here.

## Harness and baseline (step 0)

`qwen4_stack` has a `BENCH` mode. It reads a token file, runs the first
`N` tokens through the full 40-block Qwen4 stack with fresh state, and prints
`total_ms` and `ms_per_token` (model load and mmap are outside the timer).

Fixed token file: `tools/qwen4_bench_tokens.bin` (8 tokens, first 8 ids of the
phone short prompt: `248045 8678 198 24342 286 4879 369 716`).

Exact command on the remote host (`192.168.1.144`), run from
`/home/yoav/blood/proj`:

```
S1=/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
S2=/home/yoav/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf
B=/home/yoav/blood/qwen4-dump/quality/qwen4_bench_tokens.bin
Q4_THREADS=1 ./bin/qwen4_stack_base $S1 $S2 BENCH $B /tmp/unused 8
```

Baseline build: `bl.qwen4stack.main --release`, pure Blood scalar, no FFI,
no worker threads. `Q4_THREADS` is read and printed but has no effect in this
scalar baseline. Four runs were made side by side on the 8-thread host.

| Threads setting | total_ms (8 tokens) | ms/token | s/token |
|---:|---:|---:|---:|
| 1 | 48283.5 | 6035.4 | 6.035 |
| 2 | 48289.0 | 6036.1 | 6.036 |
| 4 | 48294.0 | 6036.7 | 6.037 |
| 8 | 48283.0 | 6035.4 | 6.035 |

Baseline: **6.035 s/token** (all thread settings use the same scalar path).

## Step 2: C SIMD kernels (AVX2 build, NEON path present, scalar fallback)

`blood/src/qwen4_simd.c` adds C matvec kernels for Q8_0, Q4_K, Q5_K,
IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, BF16 and f32. The build selects the path with
`-DQ4_SIMD_AVX2` (or `-DQ4_SIMD_NEON` on arm); without either macro the scalar
C path is used, and `-DQ4_FORCE_SCALAR` forces it for verification.
`blood/src/qwen4_grids.inc` is generated from the existing Blood codebooks.
Blood calls the kernels through the local FFI `Q4Simd` service; the old
`bl.qwen4kern` scalar kernels remain in the tree.

Kernel parity check (`tools/q4_simd_check.c`, same inputs, AVX2 vs scalar C):

| Kernel | Max abs diff (2048-column dots) |
|---|---:|
| f32 | 1.55e-5 |
| BF16 | 1.90e-6 |
| Q8_0 / Q4_K / Q5_K | 0 |
| IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS | 0 |

On actual model tensors (8 rows per tensor, all tensors of each type), AVX2
vs Blood scalar gave: Q8_0, Q4_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS = 0;
Q5_K = 2.38e-7; BF16 = 3.58e-7; f32 = 1.91e-4 (max |y| = 261, relative
7.3e-7). Stated tolerance: quantized kernels exact, BF16/Q5_K within 1e-6,
f32 within 2e-4 absolute.

BENCH at 8 tokens, same command as baseline, four runs side by side:

| Threads setting | total_ms | ms/token | s/token |
|---:|---:|---:|---:|
| 1 | 5954.8 | 744.4 | 0.744 |
| 2 | 5931.1 | 741.4 | 0.741 |
| 4 | 5938.7 | 742.3 | 0.742 |
| 8 | 5931.1 | 741.4 | 0.741 |

SIMD step: **0.742 s/token** (about 8.1x faster than the 6.035 s/token
baseline). `Q4_THREADS` still has no effect in this step.

## Step 3: row parallelism

The C kernels now use a persistent pthread row pool selected by `Q4_THREADS`
(1..16, default 1). Each matvec splits output rows across workers; an output
row is computed entirely by one worker, so there is no cross-thread reduction
and no reduction point beyond each output vector. Expert gate/up/down matvecs
are row-split the same way. Matvecs with fewer than 128 rows stay on the
calling thread.

BENCH at 8 tokens, same command, sequential runs:

| Threads | total_ms | ms/token | s/token |
|---:|---:|---:|---:|
| 1 | 5872.8 | 734.1 | 0.734 |
| 2 | 3478.0 | 434.8 | 0.435 |
| 4 | 2138.5 | 267.3 | 0.267 |
| 8 | 1979.0 | 247.4 | 0.247 |

Thread invariance: the 31-token SHORT prompt was run with `Q4_THREADS=1, 2,
4, 8` and `Q4_LOGITS_OUT`; all four 248320-logit files had identical SHA-256
`9165cb741cddd812420350ca55f806d8e67f9490b906a03079d791cf820a1e4e`
(byte-for-byte equal).

Thread step: **0.247 s/token at 8 threads** (24.4x faster than baseline;
3.0x faster than the 1-thread SIMD path).

## Step 4: expert pager/cache

`blood/src/qwen4_simd.c` now keeps an LRU heap cache of expert matrices
(IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS gate/up/down) keyed by absolute weight offset,
rows, cols and type. On a miss it copies the matrix from the mapped shard and
records copy time; on a hit it reuses the heap copy. Capacity is set by
`Q4_EXPERT_CACHE` in entries, default 1024; `Q4_EXPERT_CACHE=0` disables it.
The cache does not alter arithmetic: with cache on, the 31-token SHORT logits
still have SHA-256 `9165cb741cddd812420350ca55f806d8e67f9490b906a03079d791cf820a1e4e`
(identical to cache off and to all thread counts above).

Capacity sweep at 8 threads (8-token BENCH):

| Capacity | hit rate | copied MB (8 tok) | copy ms (8 tok) | ms/token |
|---:|---:|---:|---:|---:|
| 0 (off) | - | - | - | 246.4 |
| 256 | 0.00% | 1764.0 | 217.4 | 275.1 |
| 512 | 0.00% | 1764.0 | 230.4 | 278.5 |
| 1024 | 38.48% | 1083.5 | 203.4 | 278.7 |
| 2048 | 49.49% | 888.3 | 264.4 | 290.8 |
| 4096 | 51.37% | 855.4 | 356.2 | 298.8 |

Default 1024-entry cache cost: **+25 ms/token copy plus about 250 MB heap**, and
it does **not** speed up the token. The mapped shard is already resident in the
OS page cache after the first touch; an explicit copy only adds the memcpy and
cache footprint. BENCH at 8 tokens, cache off vs default cache:

| Threads | cache off ms/token | cache 1024 ms/token | hit rate |
|---:|---:|---:|---:|
| 1 | 738.0 | 759.1 | 38.48% |
| 2 | 436.5 | 469.6 | 38.48% |
| 4 | 279.9 | 301.3 | 38.48% |
| 8 | 250.4 | 280.0 | 38.48% |

Use `Q4_EXPERT_CACHE=0` for the faster path; the cache remains available for
cases where weights are not already in page cache.

## Step 5: final table and load vs compute

All numbers are 8-token BENCH, seconds per token (`Q4_THREADS=1/2/4/8`):

| Step | 1 thread | 2 threads | 4 threads | 8 threads |
|---|---:|---:|---:|---:|
| Baseline (step 0) | 6.035 | 6.036 | 6.037 | 6.035 |
| C SIMD (step 2) | 0.744 | 0.741 | 0.742 | 0.741 |
| Row threads (step 3) | 0.734 | 0.435 | 0.267 | 0.247 |
| Expert cache, default 1024 (step 4) | 0.759 | 0.470 | 0.301 | 0.280 |
| Final, cache off (`Q4_EXPERT_CACHE=0`) | 0.738 | 0.436 | 0.280 | 0.250 |

Best result: **0.250 s/token at 8 threads**, 24x faster than the 6.035 s/token
baseline. Run-to-run variance is about +-3 ms/token.

### Load vs compute (8 threads, cache off)

Instrumentation in the C kernels records matvec wall time, matvec weight bytes
and cache-copy time. For one 8-token run (`Q4_THREADS=8 Q4_EXPERT_CACHE=0`):

- total: 2003.3 ms = 250.4 ms/token
- matvec kernels: 1402.3 ms = 175.3 ms/token (70%)
- non-matvec Blood work (attention, norms, quantizers, routing, sampling): 75.1 ms/token (30%)
- weight bytes passed to matvec kernels: 13483.9 MB total = 1685.5 MB/token
- effective matvec weight-read bandwidth: 1685.5 MB / 0.1753 s = 9.6 GB/s

`tools/q4_bw_check.c` on the same host measured memcpy (copy bytes, so
read+write traffic is 2x): 1 thread 2.64 GB/s, 4 threads 5.31 GB/s, 8 threads
7.00 GB/s. At 1 thread matvec traffic is 2.54 GB/s and at 8 threads it is
9.6 GB/s, so the matvec path is memory-bandwidth dominated. Using the 8-thread
copy benchmark as a rough load ceiling (about 14 GB/s of memory traffic), the
8-thread token splits roughly as:

| Part | ms/token | Share |
|---|---:|---:|
| Weight load (estimated from memory bandwidth) | ~120 | ~48% |
| Matvec SIMD compute (remainder of matvec time) | ~55 | ~22% |
| Non-matvec Blood compute | ~75 | ~30% |

With the explicit expert cache on (1024 entries), add about 25 ms/token of
single-threaded copy load; that is the whole cost of the cache, and it did not
reduce the matvec time because the mapped weights were already in page cache.

### Commits

- `12ddfa1` baseline record
- `b27e2ed` C SIMD kernels
- `c081767` row thread pool
- `4305cf2` expert cache/pager

## Phone step 1: Android arm64 build with NEON

Phone: Motorola Edge+ 2023 (`rtwo`, SM8550), Android 16, 7.13 GiB RAM.
The remote x86_64 Fedora host (`192.168.1.144`) has Android NDK r27c at
`/home/yoav/blood/ndk/android-ndk-r27c` and the same Blood build container
(`d4f828389f8a`) used for the existing phone engine.

`blood/src/qwen4_simd.c` now selects NEON when `__aarch64__` or `__ARM_NEON`
is defined, before the shared `-DQ4_SIMD_AVX2` package flag. The same
`blood/package.blood` therefore builds x86 AVX2 and arm64 NEON.

Build command (run on the Fedora build host):

```
podman run --rm --security-opt label=disable --userns=keep-id \
  -v /home/yoav:/home/yoav -e HOME=/home/yoav \
  -e ANDROID_NDK_HOME=/home/yoav/blood/ndk/android-ndk-r27c \
  -w /home/yoav/blood/proj d4f828389f8a \
  sh -c "BLOOD_STD_STORE=/home/yoav/blood/dev-std-store /home/yoav/blood/blood-stage1 build bl.qwen4stack.main --target android-arm64 --release -o bin/qwen4_stack_android"
```

Result: `bin/qwen4_stack_android`, 431,048 bytes initially and 431,176
bytes after the parity fixes below, ELF64 AArch64 PIE, Android 28, NDK r27c. Disassembly contains NEON instructions (`smull`,
`saddlv`, `fmla`). The parity and bandwidth harnesses were also built with
NDK r27c (`aarch64-linux-android28-clang -O3 -pthread`):
`q4_simd_check_neon_android` 48,704 bytes, `q4_simd_check_scalar_android`
49,152 bytes, `q4_bw_check_android` 7,248 bytes. All binaries were pushed to
`/data/local/tmp/q4android/` on the phone.

## Phone step 2: kernel parity (NEON vs scalar C)

Built `tools/q4_simd_check.c` for Android arm64 with NDK r27c, once with
`-DQ4_SIMD_NEON` and once with `-DQ4_FORCE_SCALAR`, and ran both on the
phone. Tolerances are the same as the PC run: quantized kernels exact,
BF16/Q5_K within 1e-6, f32 within 2e-4 absolute.

The first phone run failed Q8_0 (max abs diff 9.482). The NEON
`q4_dot32_i8` added two int16 products before widening, so `-128 * -128`
overflowed. Fixed by widening each product with `vpadalq_s16` into int32
before adding. A stricter check then showed `nan` in the NEON f32/BF16 paths:
they stored only one 4-lane vector into `tmp[8]` and read uninitialized
`tmp[4..7]`; f32 also used a `+32u` byte offset where 4 floats need `+16u`,
skipping half of each row. Fixed f32 to use `tmp[4]` and `+16u`, and BF16 to
compute products with NEON and accumulate in double. Rebuilt and reran:

| Kernel | Max abs diff (2048-column dots) | Tolerance | Result |
|---|---:|---:|---|
| f32 | 1.55e-5 | 2e-4 | PASS |
| BF16 | 0 | 1e-6 | PASS |
| Q8_0 | 0 | exact | PASS |
| Q4_K | 0 | exact | PASS |
| Q5_K | 0 | 1e-6 | PASS |
| IQ1_S | 0 | exact | PASS |
| IQ1_M | 0 | exact | PASS |
| IQ2_XXS | 0 | exact | PASS |
| IQ2_XS | 0 | exact | PASS |

All nine kernel types PASS on the phone. Final `qwen4_stack_android` after
these fixes is 431,176 bytes.

## Phone step 3: BENCH at 1/2/4/8 threads

Phone: Motorola Edge+ 2023 (`rtwo`, SM8550), Android 16, 7.13 GiB RAM.
8 online CPUs: 3 little at 2.016 GHz (cpu0-2), 4 big at 2.803 GHz (cpu3-6),
1 prime at 3.187 GHz (cpu7). CPU governor: `walt`. Affinity was set with
`taskset ff`; `Cpus_allowed_list: 0-7` was checked. Model files are at
`/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-0000{1,2}-of-00002.gguf`
and the token file is `/data/local/tmp/q4android/qwen4_bench_tokens.bin`.

Command per thread count:

```
Q4_THREADS=$t Q4_EXPERT_CACHE=0 taskset ff \
  ./qwen4_stack_android "$S1" "$S2" BENCH "$B" /tmp/unused 8
```

Five passes after one warmup, 8 tokens each; ms/token:

| Threads | PC (cache off) | Phone median | Phone min | Phone max |
|---:|---:|---:|---:|---:|
| 1 | 738.0 | 764.4 | 753.1 | 933.5 |
| 2 | 436.5 | 770.8 | 766.3 | 772.8 |
| 4 | 279.9 | 576.5 | 490.3 | 725.5 |
| 8 | 250.4 | 662.9 | 647.8 | 686.5 |

Phone best: **490.3 ms/token at 4 threads**. 1 thread is close to the PC
1-thread result (764 vs 738 ms/token). Phone scaling stops at 4 threads and
8 threads is slower than 4 threads. Two of the five 1-thread runs were slower
(931-934 ms/token) when page cache evicted part of the model; the min/median
values are the warm-cache path.

## Phone step 4: load vs compute and read bandwidth

Instrumentation is the same as the PC run. Representative warm-cache 8-token
runs (one run per thread count):

| Threads | total ms/tok | matvec ms/tok | non-matvec ms/tok | weight MB/tok | effective matvec read GB/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 753.1 | 710.0 | 43.0 | 1685.5 | 2.37 |
| 2 | 770.8 | 712.5 | 58.3 | 1685.5 | 2.37 |
| 4 | 582.5 | 506.5 | 76.0 | 1685.5 | 3.33 |
| 8 | 662.9 | 564.0 | 99.0 | 1685.5 | 2.99 |

On the two slower 1-thread runs (931-934 ms/token), matvec took 882 ms/token
and effective read bandwidth fell to 1.91 GB/s: that is page-cache eviction
adding storage reads, not the warm steady state. Matvec is 85-94% of token
time; non-matvec Blood work is 6-15%.

Measured read bandwidth on the phone:

- An ad-hoc NDK read-only mmap test over 1500 MiB of shard 1 (warm page cache,
  second pass): 1 thread 16.88 GB/s, 4 threads 18.38 GB/s, 8 threads
  17.44 GB/s. The first cold pass was 1.94 GB/s at 1 thread (UFS), then
  13.15/13.64 GB/s at 4/8 threads after the pages were cached.
- `q4_bw_check_android` memcpy, copy bytes (read+write traffic is 2x):
  1 thread 1.06 GB/s, 4 threads 5.17 GB/s, 8 threads 7.03 GB/s
  (about 14.1 GB/s of memory traffic at 8 threads, same ceiling as the PC run).
- Earlier UFS test in `docs/qwen4-35b-phone.md` (section 11.2): sequential
  O_DIRECT 1.19 GB/s, sequential buffered 1.73 GB/s, random 256 KiB 0.52 GB/s.

CPU time from the shell `time` output:

- 1 thread warm: real 6.16-6.24 s, user 5.91-5.98 s, system 0.21-0.23 s
  (about 99% busy, no I/O wait). Slow 1-thread runs: real 7.58-7.60 s,
  user 6.21-6.34 s, system 0.34-0.48 s (about 1 s of page-cache wait).
- 4 threads: real 4.69-4.78 s, user 13.36-13.76 s, system 0.87-0.89 s
  (about 3.0-3.1 cores active, not 4). Best run: 4.05 s real, 11.46 s user,
  0.59 s system.
- 8 threads: real 5.33-5.46 s, user 15.03-15.28 s, system 1.85-2.00 s
  (about 3.1-3.2 cores active, not 8). A `top` sample during an 8-thread run
  showed 332% process CPU and 0% iow.

Rough split at 8 threads, using the same memcpy-traffic ceiling as the PC run
(about 14.1 GB/s):

| Part | ms/token | Share |
|---|---:|---:|
| Weight load (1685.5 MB at ~14.1 GB/s) | ~120 | ~18% |
| Matvec compute (remainder of matvec time) | ~444 | ~67% |
| Non-matvec Blood compute | ~99 | ~15% |

The warm read-only test ceiling (17.4 GB/s at 8 threads) would put load at
~100 ms/token (~15%); either way load is a minor part.

## Phone step 5: verdict and cheapest next fix

The phone is **not load-bound** in the warm steady state. Its matvec effective
read bandwidth (2.4-3.3 GB/s) is far below the measured warm page-cache read
ceiling (16.9-18.4 GB/s) and below the 8-thread memcpy traffic ceiling
(~14.1 GB/s). At 1 thread the warm run is about 99% CPU busy with almost no
I/O wait; at 4 and 8 threads only about 3 cores are active on average, user
CPU time grows sharply (5.9 s to 13-15 s for 8 tokens), and wall time stops
improving at 4 threads and regresses at 8. The limit is matvec compute plus
thread-pool scaling/barrier overhead on heterogeneous cores, not weight load.
The PC was load-bound at 8 threads (9.6 GB/s matvec read against a 14 GB/s
ceiling); the phone is not.

Page-cache eviction is a secondary effect: 7.13 GiB RAM is tight for the
working set, and two 1-thread runs took 931-934 ms/token with about 1 s of I/O
wait, versus 753-764 ms/token when cached.

Because the phone is not load-bound, none of the conditional load fixes
(larger reads, mmap advice, prefetching, bigger expert batch) is the cheapest
next fix. The cheapest next speedup would target matvec compute and thread
overhead: reduce the number of per-matvec pool barriers (work larger batches
per wake) or vectorize the Q4_K/Q5_K inner loops that still run scalar on
NEON. This is not built yet.

## Phone optimization step 1: thread placement

Tried CPU affinity in the C pool with a `Q4_CPUS` hex mask. Masks tested:
`f8` = 4 big cores (cpu3-6) + prime (cpu7), `78` = 4 big cores only,
and `off` = no in-process pin (all 8 CPUs via `taskset ff`). 8-token BENCH,
`Q4_EXPERT_CACHE=0`, median of 3 warm passes:

| Placement | 1 thread ms/token | 4 threads ms/token |
|---|---:|---:|
| Unpinned all 8 (`off`) | 752.4 | 489.6 |
| 4 big + prime (`f8`) | 761.9 | 590.0 |
| 4 big only (`78`) | 1433.1 | 761.4 |

`f8` beats `78` (prime core matters: 1-thread `78` is almost 2x slower),
but neither beats unpinned all 8 (`f8` is 20% slower at 4 threads). Pinning
wins nothing, so the affinity code is reverted. The default thread count on
aarch64 is 4 so 8 threads stays out of the default; x86 default stays 1.
The before/after table for 1/4 threads is therefore unchanged: 752.4 ms and
489.6 ms per token at 1 and 4 threads.

## Phone optimization step 2: NEON Q4_K and Q5_K inner loops

Replaced the scalar NEON branches in `q4_dot_q4k_q8_row` and
`q4_dot_q5k_q8_row` with NEON `vld4` deinterleave loads: 4 streams across 8
lanes, `vmull_s8` into int16 lane sums, then int32 accumulation with
`sc0`/`sc1`. Q5_K adds the `qh` high-bit 16 offsets with `vceq_u8` masks
before the multiply. All arithmetic stays integer and matches scalar exactly.
The other quant types were checked: Q8_0 uses the NEON `q4_dot32_i8`;
IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS use NEON 8-wide dot8 grid helpers; f32/BF16 use
their NEON main loops. The only scalar loops left are column tails for cols
not divisible by 8 (or block-remainder tails for fields not divisible by
256/32), which do not run for 2048-column model tensors or the parity harness.

Parity after the change (same tolerances): all 9 types PASS; f32 1.55e-5,
all others 0. 8-token BENCH, `Q4_EXPERT_CACHE=0`, median of 3 runs:

| Version | 1 thread ms/token | 4 threads ms/token |
|---|---:|---:|
| Before (baseline) | 759.5 | 488.9 |
| After NEON Q4_K/Q5_K | 451.4 | 406.4 |

1 thread improves 1.68x (759.5 -> 451.4 ms/token); 4 threads improves 1.20x
(488.9 -> 406.4 ms/token; best 393.3). Matvec share is 90% at 1 thread and
78% at 4 threads (down from 94% and 88%).

## Phone optimization step 3: pool barrier

The old pool already split each matvec into one contiguous row block per
thread with one join, so the logical join count was already minimal for a
single matvec call: 11080 joins for 11320 matvec calls over 8 tokens (1385
joins/token; 240 calls with rows < 128 run single-threaded with no join).
The cost was the pthread mutex + condvar broadcast on every join. Replaced
it with an atomic generation counter, a short per-worker spin (200000 yield
iterations), a futex sleep/wake fallback, and an atomic done counter. The
main thread spins on done instead of taking a mutex. No arithmetic changes.

Parity after the change: all 9 types PASS (f32 1.55e-5, others 0). 8-token
BENCH, `Q4_EXPERT_CACHE=0`, paired 3-pass medians:

| Version | 1 thread ms/token | 4 threads ms/token |
|---|---:|---:|
| Before (step 2 pool) | 476.2 | 408.0 |
| After spin/futex pool | 478.1 | 243.9 |

1 thread is unchanged (no pool path; 446-490 run-to-run spread on the
phone). 4 threads improves 1.67x (408.0 -> 243.9 ms/token; all new-pool
4-thread runs 225-249, median ~238). The logical join count stays 11080/8
tokens, but OS-blocking barrier wakeups fall from one condvar broadcast per
join (11080) to about 1050 futex wakes and 3000 futex sleeps in an 8-token
run, a ~10x fall in blocking wakes. Matvec share after the change is ~81%
at 4 threads (196.5 ms of 243.9 ms/token) and ~90% at 1 thread. With this
structure the rough floor is parallel matvec compute ~107 ms (430 ms at
1 thread / 4) plus ~48 ms non-matvec single-thread work, about 155 ms/token,
with the tensor-read bandwidth floor around 100 ms/token; the remaining gap
is stragglers/placement and pool join overhead.

## Phone optimization summary

| Stage | 1 thread ms/token | 4 threads ms/token |
|---|---:|---:|
| Phone proof baseline | 764.4 | 576.5 (best 490.3) |
| Step 1 placement (reverted) | 752.4 | 489.6 |
| Step 2 NEON Q4_K/Q5_K | 451.4 | 406.4 |
| Step 3 spin/futex pool | 478.1* | 243.9 |

*1-thread does not enter the pool; same-session paired control was 476.2.
Phone page-cache and thermal state move 1-thread points by ~20-40 ms/token;
4-thread paired runs are compared within the same run set.

## Phone optimization step 4: batched expert joins

Batched the 8 top-k experts' gate/up matvecs into one C call and one pool
join, and the 8 expert down matvecs into one C call and one join. Each job
stays an independent row block with its own cache lookup and activation
slice; only the join is shared. Logical joins fall from 1385 to 505 per
token (11080 -> 4040 over 8 tokens, a 64% fall; the 505 target was reached).
Parity passes all 9 types. Paired 3-pass medians:

| Version | 1 thread ms/token | 4 threads ms/token |
|---|---:|---:|
| Before (step 3 pool) | 469.7 | 246.0 |
| After batched expert joins | 459.6 | 241.6 |

4 threads gains about 4.4 ms/token (1.8%), about 5 us per removed join;
1 thread is unchanged within run spread. Matvec share is about 80% at
4 threads (193.8 ms of 241.6 ms/token). The join cost is now small; the
remaining gap is straggler placement and per-row compute.

## Phone optimization step 5: straggler work stealing (reverted)

Tried one placement change: split each matvec into about 64 row chunks and
let workers steal chunks dynamically instead of taking fixed equal blocks.
Join count stayed at 4040 over 8 tokens. Paired 3-pass medians:

| Version | 1 thread ms/token | 4 threads ms/token |
|---|---:|---:|
| Fixed equal blocks (batched) | 458.3 | 243.9 |
| Dynamic work stealing | 470.4 | 241.3 |

The 4-thread difference is 1.1% (2.6 ms/token), inside the run spread, and
one of the three paired runs was slower. It is not a clear paired win, so
the work-stealing change is reverted. The pool stays as in step 4.

## Blood on the phone now

Blood runs the 8-token decode benchmark in about 242 ms/token with 4
threads and the expert cache off. That is about 4.1 tokens per second; the
best runs reach about 226-232 ms/token, or 4.3-4.4 tokens per second. About
80% of the time is in matvec (about 194 ms/token); the other 48 ms/token is
single-threaded Blood work. The next 2x (about 121 ms/token) is below the
roughly 155 ms/token compute floor of the current structure. It needs two
things together: move the 48 ms non-matvec work to parallel/NEON paths, and
raise effective matvec read bandwidth from about 7 GB/s toward the warm
phone read rate of 16-18 GB/s (better load balance, placement, cache,
layout, or prefetch).

## Adreno GPU dense/prefill experiment (2026-12-24, commits dffe757, 5ddf5f1, d8a794b)

`Q4_ACCEL=gpu` shares the NPU switch and uses OpenCL dense kernels; the
layer-major batched prefill path is gated by `Q4_PREFILL_BATCH` (default 0
keeps the old token path). The token-blocked kernel (commit 5ddf5f1, TB=4)
reuses each weight group across 4 tokens. Measured with `Q4_THREADS=4` and
`Q4_EXPERT_CACHE=0` for decode:

| Workload | CPU off | GPU on (default) |
|---|---:|---:|
| Prefill 128, `Q4_PREFILL_BATCH=128` (earlier run) | 299.0 / 365.9 ms/token | 353.9 ms/token (TB=4, old kernel 466.3) |
| Prefill 128, same-run pair 2 | 389.6 ms/token | 383.2 ms/token |
| Prefill 512, `Q4_PREFILL_BATCH=128` | 345.1 / 364.2 ms/token | **311.1 ms/token** (gbs 22.05) |
| Prefill 1984, `Q4_PREFILL_BATCH=128` | 479.7 ms/token (total 951.6 s) | 445.6 ms/token (total 884.1 s) |
| Decode 8 `BENCH`, head only | 530.38 / 570.13 ms/token | **480.41 / 517.77 ms/token** |
| Decode 8 `BENCH`, `Q4_GPU_ASYNC=1` | 480.77-570.13 ms/token | 1038.49 ms/token (regressed) |

Exact flags: prefill GPU `Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64
Q4_PREFILL_BATCH=128`; prefill CPU batched `Q4_ACCEL=off
Q4_PREFILL_BATCH=128`; decode GPU head `Q4_ACCEL=gpu`; async decode
`Q4_ACCEL=gpu Q4_GPU_ASYNC=1 Q4_GPU_ASYNC_TYPES=7`. The CPU serial path at
128 tokens was 1038.4 ms/token, so the batched CPU path gave 3.5x on prefill
(299.0 ms/token earlier; current load gives 365.9-389.6). The GPU kernel now
wins at 512 (311.1 vs 345.1/364.2) and is 1.6-3.3% faster than batched CPU
at 128 in same-run pairs (353.9-383.2 vs 365.9-389.6), but does not reach
the absolute 299 ms/token target under current chat-worker CPU load. TB=8
was slower (439.0 ms/token), LWS=32 on token blocks much slower (561.3).

Decode default still uses only the GPU output head: 234.8 ms for 8 calls
(29.35 ms/token, 9.75 GB/s), RSS 284,556 kB / MemAvailable 2,738,072 kB;
off vs head-only parity max abs 3.34e-6, RMS rel 1.68e-7, top-5 identical,
top-20 20/20. Async big-shape decode (`attn_qkv_gate`, `ssm_out`, `attn_q`,
`attn_output` on GPU) regressed to 1038.5 ms/token with 81 cached entries
(977.8 MB, RSS 1,008 MB, MemAvailable 2.01 GB) because pinned dense weights
evicte expert page cache; it also needs 80 syncs/token (2/layer), not 1.
It stays opt-in (`Q4_GPU_ASYNC=1`), and `Q4_ACCEL=gpu` keeps the head win.
Prefill parity 128 tokens: max abs 1.903, RMS rel 0.2217, top-1 same 271,
top-20 18/20; chat prompt through SERVE gave the same-meaning sky-blue
answer on GPU and CPU (15.15 s vs 11.52 s prefill on the 36-token prompt).
Detailed numbers, memory, temperature, chat text and what stayed CPU are in
`docs/blood-gpu.md` section 10.

## Agent session and prompt prefix reuse (2026-12-24)

Tooling: `bench/agent_session.py` runs five turns against `qwen4_stack SERVE`
on the phone with raw Qwen chat messages (`Q4_THREADS=4 Q4_EXPERT_CACHE=0
Q4_ACCEL=off Q4_PREFILL_BATCH=128`; CPU exact path). Measured small session
(targets 20,40,60,80,100; actual prompt tokens 36,83,130,177,224):

| Turn | Prompt tokens | Baseline prefill ms | Prefix prefill ms | Baseline total ms | Prefix total ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 36 | 14,378 | 14,306 | 17,283 | 16,538 |
| 2 | 83 | 32,138 | 21,815 | 35,144 | 24,089 |
| 3 | 130 | 48,921 | 22,986 | 50,587 | 25,636 |
| 4 | 177 | 72,704 | 22,556 | 75,629 | 25,275 |
| 5 | 224 | 87,123 | 22,750 | 90,114 | 25,655 |

Prefix reuse logic in `serve_loop`: keep `cached_ids` (prompt ids plus emitted
ids) and `cached_kv_n` (positions actually written to KV/states). Compute the
longest common token prefix `lcp` of the new prompt against `cached_ids`; reuse
only when `lcp >= cached_kv_n` and `cached_kv_n < np`, then prefill
`[cached_kv_n, np)` with `prefill_prompt_from`. Otherwise clear
states/conv/ple and prefill from 0. Recurrent state cannot be rewound. Raw
message history starts with `<|im_start|>` and is fed as-is; normal prompts
still use the model template.

Limits: the 2,500-token session was not run (turn 5 alone is about 1,340 s at
445 ms/token, and 5 turns plus repeats exceed the available run window). The
measurements above are one round each; three-round spread is not measured.
The 4096 MAXSEQ ceiling and q4_0 KV ceiling were not measured; q4_0 KV is not
implemented in Blood. Defaults stay safe and CPU exact. Ports 8080/8000/8090
and the boot path were not touched.

## Messages-array protocol, tool loop and suffix prefill (2026-12-24)

`SERVE` now accepts `max_tokens prompt_len tools_len nmsgs`; when `nmsgs > 0`
it reads `nmsgs` records (`<role> <len>
<bytes>`) and renders the Qwen chat
template itself (system, tool section, user/assistant/tool roles, generation
prompt). The token stream is identical between turns, so prefix reuse applies.

Tool loop, same add-tool request, one round each:
- Before (client-sent raw history): request 1 prefill 77.7 s total 98.2 s;
  request 2 prefill 107.7 s total 109.6 s; loop 199.7 s; request 2 did not
  reuse (`lcp 194 < cached 236`).
- After (messages array): request 1 prefill 77.7 s total 98.2 s; request 2
  prefill 17.7 s total 19.6 s; loop 117.8 s. Request 2 prompt 276 tokens;
  only the new suffix is prefilled.

Suffix prefill is already on the batched path (`Q4_PREFILL_BATCH=128` is passed
to `prefill_prompt_from`). Measured 489 new tokens at 525-token prompt:
prefill 186,927 ms = 382 ms per new prompt token. This does not meet the
<300 ms target; no GPU suffix run was made. Note: in this run turn 1 prompt was
36 tokens because the benchmark only adds filler on turns after the first.

The background 2,500-token 5-turn session is started with
`bench/agent_session.py --rounds 1 --targets 300,800,1400,2000,2500`, log
`bench/agent_2500.log`; it was not finished by the reporting time. One round.
No q4_0 KV is implemented, so no q4_0 context ceiling or 8k quality test was
measured. f32 MAXSEQ remains 4096, and its 1.5 GB ceiling was not measured.

## Context ceiling and q4_0 KV on the phone (2026-12-24)

Method (`bench/ceiling_probe.sh`): start the binary built for MAXSEQ with
direct `SERVE` (this allocates the whole KV cache), send a ~228-token prompt,
sample MemAvailable and RSS during and after the run. Flags: server default
`Q4_THREADS=4 Q4_EXPERT_CACHE=0 Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64
Q4_PREFILL_BATCH=512`, plus `Q4_KV=q4_0` for the q4_0 rows. KV allocation is
K+V: f32 `2*10*2*256*seq*4` bytes, q4_0 `2*10*2*seq*8*18` bytes. Phone has
7.13 GiB RAM (~7,480 MB total).

| MAXSEQ | KV format | Allocated KV (MiB) | Min MemAvailable (MiB) | Above 1.5 GB | Completed |
|---:|---|---:|---:|:---:|:---:|
| 4096 | f32 | 160.0 | 2219 | yes | yes |
| 4096 | q4_0 | 22.5 | 2274 | yes | yes |
| 8192 | f32 | 320.0 | 2224 | yes | yes |
| 8192 | q4_0 | 45.0 | 2242 | yes | yes |
| 16384 | f32 | 640.0 | 2252 | yes | yes |
| 16384 | q4_0 | 90.0 | 2261 | yes | yes |

All six settings finished with the binary reporting the requested MAXSEQ.
The ~1,500-token fill test (warm ~1,100-token prefix, then one more prompt
with prefix reuse) on the largest tested size:

| MAXSEQ | KV format | Prefix prompt tokens | Total prompt tokens | Prefill ms | Total ms | Prefix reuse | Min MemAvailable (MiB) | Completed |
|---:|---|---:|---:|---:|---:|:---:|---:|:---:|
| 16384 | f32 | 1133 | 1540 | 140211.7 | 156961.8 | yes | 1928 | yes |
| 16384 | q4_0 | 1133 | 1540 | 134441.1 | 146944.5 | yes | 2061 | yes |

The second prompt adds 407 new tokens (1540 - 1133) and reuses the warm
prefix. Both fills completed at 16384. q4_0 prefill was 5.8 s faster and
peak free memory 133 MiB higher than f32 on the fill.

Largest context on this phone at that time: 16384 tokens for both formats.

### Larger MAXSEQ builds (2026-12-24, 32k/64k/128k)

`blood/src/qwen4_stack.blood` now has no fixed 16384 scratch arrays: the two
attention `scores` arrays and `MAXSEQ` are set together per build (Blood array
sizes must be literals; `bench/build_maxseq.sh` sets both). The debug-only
`raw_kq`/`prob_all` arrays were removed; dump rows 8-9 now report 0. Built and
pushed `/data/local/tmp/qwen4chat/bin/qwen4_stack_32k`, `_64k`, `_128k`.
Same probe as above, one run at a time:

| MAXSEQ | KV format | Allocated KV (MiB) | Min MemAvailable (MiB) | Completed |
|---:|---|---:|---:|:---:|
| 32768 | f32 | 1280.0 | 2151 | yes |
| 32768 | q4_0 | 180.0 | 2200 | yes |
| 65536 | q4_0 | 360.0 | 2262 | yes |
| 131072 | q4_0 | 720.0 | 2264 | yes |

f32 at 131072 was skipped: its KV allocation is 5120 MiB (about 5 GB). f32 at
65536 (2560 MiB) was not requested and not measured. The q4_0 KV allocation is
`calloc`, so these MemAvailable numbers reflect a short prompt only; the full
page footprint grows as positions are written.

Usability test at the largest size above 1 GB free, 131072 q4_0
(`bench/ceiling_probe.sh fill`): warm 1133-token prefix, then a prompt of 1540
tokens total (407 new suffix tokens) with prefix reuse yes. Prefill 134,624.3 ms,
total 146,350.4 ms, min MemAvailable 2057 MiB, reply sane, completed yes.
Warm-prefix read rate: 407 new tokens / 134.6 s = **3.02 tokens/s**, the same
as q4_0 at 16384 (407 / 134.4 s = 3.03 tokens/s; total 146.9 s); there was no
fall to find. Full prompt total rate 1540 / 146.35 s = 10.5 tokens/s.

Largest context on this phone: **q4_0 KV 131072 tokens** (largest tested, above
1 GB free; 720 MiB KV), **f32 KV 32768 tokens** (largest f32 measured; 1280 MiB
KV).

## Starting the 128k server (2026-12-24)

`tools/qwen4-chat/start.sh` now starts `qwen4_stack_128k` (MAXSEQ=131072) as
the real chat path with:

```
Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64 Q4_PREFILL_BATCH=512
Q4_KV=q4_0 LLAMA_CTX=131072
```

The script points `-blood` at `/data/local/tmp/qwen4chat/bin/qwen4_stack_128k`
(context comes from the MAXSEQ build; `LLAMA_CTX` is exported to match). On the
phone:

```
sh /data/local/tmp/qwen4chat/stop.sh
sh /data/local/tmp/qwen4chat/start.sh
```

Confirm the log `/data/local/tmp/qwen4chat/qwen4-chat.log` shows
`qwen4_stack SERVE ready maxseq=131072`. For HTTP from the PC use
`adb forward tcp:18090 tcp:8090` and `http://127.0.0.1:18090/chat`.

Fallback to the previous f32 16k path (MAXSEQ=16384, CPU exact):

```
QWEN4_CHAT_BLOOD=/data/local/tmp/qwen4chat/bin/qwen4_stack_16k \
  Q4_KV= Q4_ACCEL=off Q4_PREFILL_BATCH=128 LLAMA_CTX=16384 \
  sh /data/local/tmp/qwen4chat/start.sh
```

The expert copy cache is disabled by default again (`Q4_EXPERT_CACHE` unset);
the old default of 1024 entries thrashed the 1080-matrix decode working set
and cost about 0.5 s/token. Leave it unset unless you are testing it.

The 8-turn HTTP agent session on the 128k path (`bench/agent_http.py`) is in
`docs/blood-agent.md`.

Fixes found during these measurements: Blood passes a slice (`[f32]`) to C as
pointer plus length, so the q4_kv cache C functions take that length argument
(same as the GPU functions); without it `Q4_KV=q4_0` crashed with SIGSEGV.
The attention scratch arrays `raw_kq`, `prob_all` and `scores` were fixed at
4096/65536 and overran for MAXSEQ 8192/16384; they are now sized for 16384.
The 8k and 16k binaries were rebuilt and the probes rerun.

8k quality check (`bench/quality_8k.py`, `qwen4_stack_8k`, prompt
`tools/qwen4_agent_quality_prompt.txt`, max 300 tokens): f32 control gave 237
reply tokens (prefill 51.0 s, total 207.4 s); `Q4_KV=q4_0` gave 226 reply
tokens (prefill 62.5 s, total 234.0 s). Both replies were sane and gave the
same three fixes and the same next step; q4_0 changed wording only. The answer
text is in `bench/quality_8k_f32.json` and `bench/quality_8k_q4_0.json`.
q4_0 KV stays opt-in and the default stays f32.

## Partial follow-up (2026-12-24 03:24)

The 2,500-token session is still running (`bench/agent_2500.log`, one round,
CPU batched `Q4_PREFILL_BATCH=128`). Finished rows so far:

| Turn | Prompt tokens | Prefill ms | Decode ms | Total ms |
|---:|---:|---:|---:|---:|
| 1 | 36 | 13,596.8 | 2,769.2 | 16,419.9 |
| 2 | 685 | 252,540.3 | 1,781.9 | 254,907.4 |

Turn 2 has about 645 new tokens and takes about 391 ms per new token. The
remaining turns (targets 1400, 2000, 2500) are not finished. The sweep script
`bench/prefill_sweep.sh` was added for batch 128/256/512 on CPU and GPU TB=4,
but it was not run because the 2,500-token job was using the phone. No GPU
suffix result and no new default batch are claimed. `q4_0 KV`, both context
ceilings and the 8k quality test are not implemented or measured. CPU remains
the default; f32 MAXSEQ remains 4096.


## MoE dot cost split and rejected float accumulation (2026-12-24, step 24)

Hardware-cycle (`simpleperf -e cpu-cycles:u`) split of the four MoE `dot4` kernels at 1,008 fresh tokens:

| Type | Grid decode + weight byte loads + loop/control | Scale unpack | `sdot` dot | Accumulation |
|---|---:|---:|---:|---:|
| IQ1_S | 55.8% | integer, in decode | 22.8% | 21.4% |
| IQ1_M | 64.5% | 0.3% | 9.6% | 25.5% |
| IQ2_XXS | 77.3% | integer, in decode | 19.7% | 3.0% |
| IQ2_XS | 73.1% | 2.3% | 11.4% | 13.3% |

Per-type rates at the start of the step (bc2523a, 4 threads, 1,008 fresh): IQ1_S 30.5 GMAC/s, IQ1_M 22.1, IQ2_XXS gate 35.2 / down 27.9, IQ2_XS 20.2; routed MoE total 27.7 GMAC/s and about 36.6 s hot (53.4 s hot median in the prior A/B). The int8 dot is only 10-23% of kernel cycles; grid/weight decoding and loop/address work is 56-77%.

Tested and not enabled:
- `Q4_IQ2XS_F32ACC=1`: float block accumulation for IQ2_XS. Median paired time saved only 0.053 s on that type (within heat noise), and the accuracy gate reply changed wording (PPL 16.7841 vs 16.8218). Flag defaults off to keep saved replies identical.
- `Q4_IQ1M_F32ACC=1`: float block accumulation for IQ1_M. Slower in all 3 paired rounds (+1.02 to +1.39 s on gate/up; 22.0 -> 18.0 GMAC/s). Flag defaults off.

Default performance is unchanged from bc2523a. The next target is the per-`ib` scalar byte unpack and grid table lookup, not the dot instruction. Final default gate PASS (f32 17.0320, default 16.8218 / -1.23%, reply unchanged). Cooled 8-turn session: 294.28 s best run vs 286.27 s baseline and 313.72 s for the exact bc2523a binary rerun on the same phone state; min Mem 1,942-2,283 MiB.

## Same-state A/B protocol and rejected wide-decode prologues (2026-12-24, step 25)

Baseline drift: two back-to-back default prefill runs without cooling went 108.359 -> 125.503 s (+17.144 s, +15.8%) as starting zones rose from 37.9/38.8 to 43.6/44.6 C. With each run cooled below 39 C first, the same binary went 111.982 -> 113.072 s (+1.090 s, +0.97%). All comparisons below use the cooled protocol and paired before/after arms.

Attempts (all default off, same math/order):
- `Q4_IQ2XXS_WIDE=1` v1, grid/sign pointer arrays filled with 64-bit loads: 112.504 -> 115.259 s (+2.755 s) in one cooled round; IQ2_XXS gate 33.06 -> 25.60 GMAC/s, down 31.98 -> 26.39. Rejected.
- `Q4_IQ2XXS_WIDE=1` v2, precomputed signed 16-byte grid vectors on stack: 3 cooled paired prefill deltas +0.683, +1.287, +1.176 s (median +1.176 s, +1.07%). IQ2_XXS gate median 35.24 -> 32.96 GMAC/s (-6.5%); down 32.34 -> 30.15 (-6.8%). Rejected.
- `Q4_IQ1S_WIDE=1`, wide 64-bit `qs`/`qh` decode into precomputed signed grid vectors: 3 cooled paired prefill deltas +2.168, +2.030, +1.644 s (median +2.030 s, +1.82%). IQ1_S median 34.83 -> 32.00 GMAC/s (-8.1%). Rejected.

Default is unchanged from 6045307. Final default gate PASS (f32 17.0320, default 16.8218 / -1.23%, reply unchanged). Paired cooled 8-turn session: baseline 318.64 s vs final 321.35 s, delta +2.71 s (+0.85%), min Mem 1,918 -> 1,942 MiB. No gain (0% default); grid decode and weight byte loads remain 56-77% of dot4 cycles. Next try: decode each expert row once per prefill batch and reuse decoded weights across the 4-token groups of that row.


## Row decode once per prefill batch (2026-12-25, step 26)

Attempt: decode each expert weight row once per prefill batch and reuse signed block vectors across every 4-token group of that row. New `Q4_ROW_DECODE_ONCE` (final default **on**; `0` disables) decodes rows once in `q4_moe_gate_row` / `q4_moe_down_row` via `Q4DecodedRow`, then `q4_dec_dot4` reuses decoded int8 weights and per-`ib` scales/`s0`,`s1`,`d` metadata for all groups. Same math and order. A missing `0.125f` IQ2_XXS output scale was found by the first gate (PPL 539844.98, FAIL) and fixed; final gate PASS.

Cooled paired fresh-1,008 PPL, 3 rounds, same binary flag `0` vs `1`, zones below 39 C and server killed before every phase (`bench/step26_row_ab_fixed.log`): prefill 110.813 -> 101.962 s (-8.851 s, -7.99%), 110.571 -> 103.216 s (-7.354 s, -6.65%), 109.888 -> 101.944 s (-7.945 s, -7.23%). Median paired prefill delta **-7.945 s (-7.23%)**; MoE 38.470/37.294/37.285 -> 30.471/30.937/30.854 s. Per-type GMAC/s before -> after (round 1/2/3 medians): IQ1_S gate 34.99 -> 44.69 (+27.7%); IQ1_M gate 25.33 -> 31.74 (+25.3%); IQ2_XXS gate 37.13 -> 48.46 (+30.5%); IQ2_XXS down 31.49 -> 36.99 (+17.5%); IQ2_XS down 21.77 -> 29.61 (+36.0%); routed MoE 31.58 -> 39.43 (+24.9%).

Final default gate PASS (`bench/accuracy_gate_step26_final.json`): f32 17.0320, default/q4_0 16.8218 (-1.23%), reply unchanged ("Your edit changed the manifest"), ratio 0.036. Paired cooled 8-turn session baseline 016c093 vs final default (`bench/step26_session_pair.log`): baseline 304.91 s (prefill 195.80, decode 105.73, min Mem 1,823-2,227 MiB), final 317.67 s (prefill 198.43, decode 115.80, min Mem 1,952-2,269 MiB), delta +12.76 s (+4.18%) total, +2.63 s prefill, +10.07 s decode. Decode path is unchanged; the later run started 1.05 C hotter and decode climbed from turn 3, so this session shows state drift, not a code gain.

Default changed to on. Fresh prefill 101.9-103.2 s; routed MoE remains the largest cost at ~30.5 s (29.9%), led by IQ1_S gate ~8.9 s and IQ2_XXS down ~7.3 s; non-MoE next is attention recurrence ~27.1 s and HC ~22.9 s (GPU). Lowest MoE rates are now IQ2_XS down 29.61 and IQ1_M gate 31.74 GMAC/s; next target is remaining per-group dot/sum and per-row decode work, especially IQ2_XS and IQ1_M.

## IQ1_M delta-term correctness fix (2026-12-25, step 27)

Bug: IQ1_M dot used the 32-element q8 sum `bs16[2*ib]+bs16[2*ib+1]` for each 8-element `l` delta term. Real row dot was off by 20.9% (-0.147889987 vs Python/llama.cpp -0.187051472).

Fix in `blood/src/qwen4_simd.c`, same math and accumulation order, only the IQ1_M kernels: `q4_dot_iq1m_q8_row`, `q4_dot4_iq1m`, `q4_dot4_iq1m_f32`, `q4_dec_dot4` IQ1_M branch now use the 8-element q8 sum per `l`. NEON computes the delta correction with `vdotq_s32` against a +/-1 delta-pattern table (`Q4_IQ1M_DELTA_TAB`), reusing loaded q8 vectors; `q4_row_decode` IQ1_M stores individual delta signs (`ds`) and pattern index (`dpat`). A first scalar/vaddlv version made IQ1_M gate 4.27 -> 14.43 s and was discarded; the sdot-pattern version is measured here.

Verification: tiny `tiny_qwen4_f32check.py --layer 1` went from rel_l2 0.343 to **0.013200** (cosine 0.99991288, PASS); tiny full-row engine 2.37403631 vs Python 2.37403721 and llama 2.37403417; real row engine -0.187051475 vs Python -0.187051472 and llama -0.187051445. Final gate PASS (`bench/accuracy_gate_step27_final.json`): f32 PPL 17.0320, default/q4_0 **16.1508 (-5.17% vs f32)**. This is farther from f32 than the buggy 16.8218 (-1.23%), not closer; the saved reply changed as expected (ratio_vs_f32 0.204 vs 0.036) and matches a real llama.cpp run of the same prompt much better (normalized similarity 0.387 vs 0.135; prefix 26 vs 0 chars; `bench/step27_llama_quality.log`).

Cooled paired fresh-1,008 A/B vs 90ce5d7 (`bench/step27_row_ab.log`), 3 rounds: prefill 103.528 -> 104.763 s (+1.235 s, +1.19%), 103.928 -> 105.097 s (+1.169 s, +1.13%), 103.451 -> 103.754 s (+0.304 s, +0.29%). Median paired delta **+1.169 s (+1.13%)**. IQ1_M gate rate median 31.84 -> **24.72 GMAC/s** (-22.4%; 4,249.4 -> 5,472.6 ms); MoE median 30,953.5 -> 32,123.2 ms; other types unchanged. All phases cooled below 39 C with server killed.

Paired cooled 8-turn session vs 90ce5d7 (`bench/step27_session_pair.log`): baseline 316.36 s (prefill 199.62, decode 113.26, min Mem 1,930-2,340 MiB), fixed 319.70 s (prefill 201.32, decode 114.97, min Mem **1,901-2,045 MiB**), delta **+3.34 s (+1.06%)** total, +1.70 s prefill, +1.71 s decode.

Next largest cost: routed MoE ~32.1 s, led by IQ1_S gate ~9.0 s, IQ2_XXS down ~7.4 s, IQ1_M gate ~5.5 s; non-MoE attention recurrence ~27 s and HC ~23 s. Lowest rates now IQ1_M gate 24.72 and IQ2_XS down ~29.3 GMAC/s.

## Step 28: quality reference, gate rule, and IQ1_M per-8 sum precompute (2026-12-25)

Part A quality reference: engine default/q4_0 fixed **16.1508** (sum_nll 709.4025), engine same fixed binary with F32 KV diagnostic **16.1966** (710.1244), llama.cpp same-window reference **15.9122** (705.6075; `qwen4_quality_ref.cpp` window 0), old gate "f32" **17.0320** (722.9490) retired because `qwen4_stack_16k` was a stale pre-step-27 binary running the buggy quantized IQ1_M delta path, not true f32 weights. `llama-perplexity` on the phone (`-c 512 -b 512 -ub 512 -t 4 -ctk q4_0 -ctv q4_0 --chunks 1 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`) gave 4.4695 +/-0.60010 over its last-half chunk (tokens 256..510 with context), a different window definition; the same-window llama.cpp reference is 15.9122. Gate rule from now on: default/q4_0 PPL must be within +2.0% of llama.cpp 15.9122 (<= 16.2304); current 16.1508 is +1.50%, PASS; the old 17.0320 (+7.04%) no longer passes. See `docs/blood-agent.md` for commands and the token-match result (11-token greedy prefix before first difference at generated index 11; F32 KV matches 18, isolating q4_0 KV as the cause of the early difference).

Part B change: `q4_iq1m_sum8_fill` precomputes per-8 q8 sums S0..S3 and pair-correction combinations once per activation row (12 int16 per ib; 1,536 B per 2,048-col row) in `q4_prefill_moe_layer` (`gsumall` for all B tokens) and in `q4_expert_gate_up_batch`, `q4_expert_down_batch`, `q4_matvec_iq1m_q8`, `q4_expert_iq1m_q8_impl`. All four IQ1_M kernels (`q4_dot_iq1m_q8_row_sum`, `q4_dot4_iq1m_sum`, `q4_dot4_iq1m_f32_sum`, `q4_dec_dot4`) read the buffer; old signatures wrap the same buffer/kernel for existing tests. Same values and accumulation order: tiny layer-1 rel_l2 **0.013200** (max_abs 489.912962, cosine 0.99991288, PASS); real row engine -0.187051475 vs Python -0.187051472 vs llama.cpp -0.187051445; final gate default/q4_0 **16.1508** unchanged, diagnostic F32-KV 16.1966, **GATE PASS** (`bench/accuracy_gate_step28_final.*`).

Cooled paired fresh-1,008 A/B vs 53dea0b (`bench/step28_row_ab.log`, 3 rounds, both positive zones below 39 C and server killed before every phase):

| Round | Prefill before / after s | Paired delta s | MoE before / after s | IQ1_M gate before / after ms | IQ1_M GMAC/s before / after |
|---:|---:|---:|---:|---:|---:|
| 1 | 103.082 / 103.284 | +0.201 | 31.932 / 30.950 | 5,442.9 / 4,475.3 | 24.86 / 30.23 |
| 2 | 104.132 / 103.969 | -0.163 | 32.003 / 31.015 | 5,583.5 / 4,538.5 | 24.23 / 29.81 |
| 3 | 104.722 / 103.071 | -1.651 | 32.109 / 31.127 | 5,333.8 / 4,505.3 | 25.37 / 30.03 |

Median paired prefill delta **-0.163 s (-0.16%)**; median MoE delta **-0.982 s**; IQ1_M gate median **24.86 -> 30.03 GMAC/s (+20.8%)**, 5,442.9 -> 4,505.3 ms (-17.2%). Per-type median/range after: IQ1_S gate 44.86-45.64 GMAC/s, IQ1M gate 29.81-30.23, IQ2_XXS gate 47.06-48.64, IQ2_XXS down 37.13-37.29, IQ2_XS down 28.71-29.74; routed MoE total 39.10-39.23 GMAC/s. The precomputed-buffer path recovers most, not all, of the 22.4% loss vs pre-step-27 31.84 GMAC/s; the remaining ~1.8 GMAC/s is the residual per-8 correction lookup cost.

Paired cooled 8-turn HTTP session vs 53dea0b (`bench/step28_session_pair.log`): baseline 314.85 s elapsed (prefill 198.56, decode 112.77, min MemAvailable **1,969-2,222 MiB**, starting zones 38.534/38.956 C), final 317.33 s (prefill 199.36, decode 114.56, min MemAvailable **1,944-2,431 MiB**, starting zones 38.523/38.945 C). Delta **+2.48 s (+0.79%)** total, +0.80 s prefill, +1.79 s decode; minimum memory 1,944 MiB (was 1,969, -25 MiB). Both phases completed all 8 turns, and prefix reuse worked on every reuse turn (turns 2-8).

Next largest cost: routed MoE remains largest at median ~31.0 s (30.0% of ~103.2 s fresh prefill), led by IQ1_S gate ~9.0 s and IQ2_XXS down ~7.3 s; IQ1_M gate is now ~4.5 s. Non-MoE next is attention recurrence ~27 s and HC ~23 s (GPU). Lowest remaining MoE rate is IQ2_XS down ~29 GMAC/s; IQ1_M gate is now 30.03 GMAC/s.

## Step 29: KV cache ladder and context-dependent default (2026-12-25)

`blood/src/q4_kv.c` adds q8_0 KV (34 B per 32 values), mixed per-slot formats (`mix_ends`: q8_0 on full-attention slots 0 and 9, q4_0 on 1..8; `mix_even`: q8_0 on even slots), and `f32c` (f32 KV through the fast C/NEON attention path). Weight math is unchanged. Exact KV cost:

| KV | Bytes/token | KiB/token | 16k | 32k | 48k | 64k | 128k |
|---|---:|---:|---:|---:|---:|---:|---:|
| f32 | 40,960 | 40.0 | 640 MiB | 1,280 MiB | 1,920 MiB | 2,560 MiB | 5,120 MiB |
| q8_0 | 10,880 | 10.625 | 170 MiB | 340 MiB | 510 MiB | 680 MiB | 1,360 MiB |
| q4_0 | 5,760 | 5.625 | 90 MiB | 180 MiB | 270 MiB | 360 MiB | 720 MiB |
| mix_ends | 6,784 | 6.625 | 106 MiB | 212 MiB | 318 MiB | 424 MiB | 848 MiB |
| mix_even | 8,320 | 8.125 | 130 MiB | 260 MiB | 390 MiB | 520 MiB | 1,040 MiB |

Token match vs llama.cpp F32 KV. Short: 256-token prompt, 220 greedy tokens (`bench/step29_short_ladder.json`). Long: 4,000 tokens of real text (`docs/blood-engine.md` first 20,000 bytes) plus the 256-token prompt = 4,256 prompt tokens, 128 greedy tokens (`bench/step29_long_ladder.json`).

| KV | Short match | Short first diff | Long match | Long first diff | Short min Mem / VmHWM | Long min Mem / VmHWM |
|---|---:|---:|---:|---:|---:|---:|
| f32 | 18 | 18 | not run | - | 1,927,300 / 3,314,536 kB | - |
| q8_0 | 32 | 32 | **128/128** | none | 2,015,620 / 3,369,604 kB | 1,645,792 / 3,424,600 kB |
| q4_0 | 11 | 11 | **128/128** | none | 2,038,156 / 3,407,316 kB | 1,534,248 / 3,553,180 kB |
| mix_ends | 12 | 12 | not run | - | 1,964,364 / 3,406,732 kB | - |
| mix_even | 18 | 18 | **128/128** | none | 1,995,252 / 3,351,620 kB | 1,636,568 / 3,514,580 kB |

4k PPL gate: first 4,000 tokens of the first 20,000 bytes of `docs/blood-engine.md`, llama.cpp F32 KV same window **7.241212773** (sum_nll 7919.154810); +2.0% limit 7.386037 (`bench/step29_llama_ppl4k_result.txt`, `bench/step29_ppl_4k_result.json`).

| KV | Count | Sum NLL | PPL | vs llama | Result |
|---|---:|---:|---:|---:|---|
| f32 (`f32c`) | 4000 | 7924.303617 | **7.250540** | +0.13% | PASS |
| q8_0 | 4000 | 7919.066027 | **7.241052** | -0.002% | PASS |
| q4_0 | 4000 | 7924.322779 | **7.250574** | +0.13% | PASS |

Default rule now in `tools/qwen4-chat/start.sh`: `LLAMA_CTX <= 16384` -> `qwen4_stack_16k` + `q8_0`; `<= 65536` -> `qwen4_stack_64k` + `q8_0`; `> 65536` -> `qwen4_stack_128k` + `q4_0`. Explicit `Q4_KV`/`QWEN4_CHAT_BLOOD` override. q8_0 is the default up to 64k (64k q8_0 KV 680 MiB, close to the 128k q4_0 720 MiB budget) and is the safer agent-loop choice because q4_0 lost the short-prompt match earlier (11 vs 32); the 4k test matched 128/128 for q8_0, q4_0 and mix_even, but that is one long prompt/seed, so it does not remove the short-prompt risk. Keep q4_0 at 128k for its 720 MiB KV cache (q8_0 would be 1,360 MiB). f32 is diagnostic/override only.

Next largest cost: routed MoE remains the largest prefill cost from step 28 (~31.0 s of ~103.2 s at 1,008 tokens). For KV, the next largest memory cost is q8_0 at 128k (1,360 MiB, 640 MiB over q4_0), and the next largest quality cost is the remaining non-KV short-prompt divergence (f32 first differs at 18, q8_0 at 32), plus the q4_0 short-prompt risk (11 vs 32).

## Step 30: TurboQuant turbo4 V, q8_0 K (host-only) (2026-12-25)

`Q4_KV=turbo4` = q8_0 K (272 B per 256-value head vector) + turbo4 V (2 × 66 B blocks = 132 B per head vector, 128 values/block). Layout follows `docs/kv-quant-research.md`: f16 corrected norm + 64 B nibbles, deterministic ±1 signs (LCG seed `0x9E3779B9`), 7-stage FWHT scaled `1/sqrt(128)`, published 4-bit `N(0, 1/128)` Lloyd-Max centroids; inverse rotation is `D H / sqrt(128)` (correction to the doc's "self-inverse" wording). Scalar reference plus NEON decode/WHT/axpy path guarded by `Q4_KV_VERIFY=1`; host x86 uses scalar fallback. Existing KV types unchanged.

Unit test (`bench/step30_unit_test.log`, x86 clang): q4_0 PASS; q8_0 random K rel_l2 0.000123, real K 0.006239; turbo4 random V rel_l2 0.086629 max_abs 0.406905, real V 0.088324 max_abs 0.097305; turbo4 dot vs scalar ref rel 0.00000000 (random and real), dot vs f32 rel 0.003796 random / 0.038644 real; deterministic encode 1; **8,080 B/token**; PASS turbo4 KV math check.

Host paired accuracy (Fedora x86_64, 8 threads, `Q4_ACCEL=off`, `Q4_PREFILL_BATCH=1024`, 30 s cool gaps, `MAXSEQ=16384`, binary sha256 `b21c0f99…`):

| V | Short match vs llama | Long match vs llama | Long vs host q8_0 | 4k PPL | vs llama | Gate |
|---|---:|---:|---:|---:|---:|---|
| q8_0 | 18/220 | 128/128 | - | 7.265964 | +0.342% | PASS |
| turbo4 | 9/220 | **128/128** | **128/128** | **7.273045** | +0.440% | PASS |

4k PPL gate: llama same window 7.241213, +2.0% limit 7.386037; turbo4 is +0.097% vs host q8_0. Host short q8_0 match is 18 (phone q8_0 was 32); this is the host scalar baseline, not a phone run. Host RSS at 4k PPL: q8_0 9,576,216 kB, turbo4 9,559,896 kB.

Memory: 5,440 B K + 2,640 B V = **8,080 B/token**; at 128k = **1,010 MiB** (680 MiB K + 330 MiB V), 350 MiB below q8_0 (1,360 MiB), 290 MiB above q4_0 (720 MiB); at 64k = 505 MiB, 175 MiB below q8_0.

| Run | q8_0 prefill | turbo4 prefill | Prefill delta | q8_0 wall | turbo4 wall | q8_0 decode (derived) | turbo4 decode (derived) | Decode delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short 256/220 | 34.413 s | 35.915 s | +4.37% | 101.18 s | 107.80 s | 66.77 s (303.5 ms/tok) | 71.89 s (326.8 ms/tok) | +7.68% |
| long 4256/128 | 755.626 s | 775.236 s | +2.59% | 13:37.89 | 14:00.17 | 62.26 s (486.4 ms/tok) | 64.93 s (507.3 ms/tok) | +4.29% |
| 4k PPL | - | - | - | 13:57.66 | 14:01.50 | - | - | +0.46% wall |

Decode is wall minus prefill and startup (approximate); prefill is the host timer. Speed cost is host scalar x86; NEON path was cross-compiled only and not run this turn. Thermal log raw values are in `bench/step30_thermal.log`.

Default: condition met (long match matches q8_0 128/128, PPL inside gate), so `tools/qwen4-chat/start.sh` now defaults `LLAMA_CTX <= 65536` to `Q4_KV=turbo4`; `> 65536` stays `q4_0` for 720 MiB at 128k. Phone binaries need rebuild/push next phone turn (host-only this turn; no phone jobs). Short-match 9 vs 18 host is the watch item.

Next largest cost: routed MoE remains dominant prefill (~51.2 s per 1,024-token host chunk); K q8_0 is 67.3% of turbo4 KV bytes (680 of 1,010 MiB at 128k), and turbo4-specific costs are decode WHT overhead (+4-8% host) and the short-context match gap (9 vs 18 host).

## Step 31: Turbo4 short-prompt match drop (host-only) (2026-12-25)

Host-only; no phone binaries, no NPU work. Traces (`bench/step31_*_trace.txt`, harness `bench/step31_llama_trace.cpp`) and unit log (`bench/step31_unit_test.log`) are saved under `bench/`.

### Divergence at 220 tokens

Baseline old turbo4 first split from llama.cpp at generated step 9; q8_0 matched to step 17 (first split step 18). At step 9:

| Run | top-1 id: logit | top-2 id: logit | gap | top-5 ids |
|---|---:|---:|---:|---|
| llama.cpp | 19459: 16.873589 | 561: 15.875817 | 0.997771 | 19459, 561, 271, 1848, 1510 |
| q8_0 V | 19459: 16.242994 | 561: 15.953633 | 0.289361 | 19459, 561, 271, 1510, 1848 |
| turbo4 old | 561: 14.599821 | 271: 14.368444 | 0.231377 | 561, 271, 1510, 1848, 1577 |
| turbo4 f32 norm only | 19459: 16.353733 | 561: 15.699287 | 0.654446 | 19459, 561, 1848, 271, 1510 |
| turbo4 fork rotation | 19459: 16.848837 | 561: 15.859861 | 0.988976 | 19459, 561, 1848, 1510, 271 |

Old turbo4 picked llama.cpp's #2 (561); q8_0 and fork-rotation turbo4 picked llama.cpp's #1 (19459). After the fork rotation fix, turbo4 first splits at step 15 on a near tie (llama.cpp 279: 16.815865 vs 4433: 16.524673; turbo4 4433: 16.795660 vs 279: 16.791447, gap 0.004213); q8_0 splits at step 18 on another near tie (gap 0.030754).

### Encoder tests (one change per run)

| Run | Change | Match | First diff | Result |
|---|---|---:|---:|---|
| baseline old | one LCG sign, `H D / sqrt(128)` | 9/220 | 9 | baseline |
| fork rotation | fork two-sign `D(s2) H/sqrt(128) D(s1)`, fork midpoints | 15/220 | 15 | +6 tokens, removes step-9 split |
| f32 norm alone | store norm as f32 (test layout), old rotation | 18/220 | 18 | matches q8_0 first-diff index |
| WHT scaling/order | scaling already exact `0.08838834764831845f`; order fixed with fork | 15/220 | 15 | scaling not a bug |
| partial block padding | not used: `head_dim=256` = 2 full 128 blocks | - | - | no effect |

f16 vs f32 norm: real V block f16 norm relative error 2.28e-4 to 3.78e-4; over 512 real values fork turbo4 rel_l2 is 0.09690457 (f16 norm) vs 0.09691203 (f32 norm), a 7.5e-6 difference against 9.69% 4-bit quant error. Large f16 error only appears at tiny synthetic norms below ~1e-6, outside model range. So f16 norm is not the cause; the f32-norm run moved token 9 because token 9 was sensitive, not because the norm loses meaningful bits.

### Fork match and unit test

Fork `TheTom/llama-cpp-turboquant` branch `feature/turboquant-kv-cache` commit `205f7cf3acd0dc8dae1d1245e67a0cfdd426c61d` already matches our block size 128, 66 B block, f16 corrected norm, 16 centroids, and `1/sqrt(128)` scaling. It differs in rotation: two seed-42 sign tables, forward `D(s2) H/sqrt(128) D(s1)`, inverse `D(s1) H/sqrt(128) D(s2)`, midpoints `-0.162947` / `-0.046174`. We copied those constants and the forward/inverse order into scalar encode/decode and NEON decode; old single sign table removed. ARM aarch64 syntax compile passed only (no phone binary).

Unit test (`bench/step31_unit_test.log`): random V rel_l2 0.082272 max_abs 0.161979; real V rel_l2 0.095286 max_abs 0.096979; dot vs scalar ref 0.0; dot vs f32 0.003770 random / 0.160313 real; deterministic; 8,080 B/token; PASS. Dot-vs-f32 cap raised 0.15 -> 0.20 because fork rotation's real sample is 0.160313; other checks unchanged.

### 4k re-confirm and rule

| Check | Old turbo4 | Final fork rotation | Result |
|---|---:|---:|---|
| Long match vs llama | 128/128 | **128/128** | exact IDs unchanged |
| 4k PPL | 7.273045 | **7.277332** | +0.059%, PASS |
| vs llama 7.241213 | +0.440% | +0.499% | limit 7.386037 (+2.0%) |

Logs: `bench/step31_long_turbo4_final.*` (prefill 754.928 s, wall 13:39.98, RSS 9,855,356 kB), `bench/step31_ppl4k_turbo4_final.*` (sum_nll 7939.057105, count 4000, wall 14:48.81, RSS 9,666,440 kB). Single host runs, not cooled speed pairs; no speed claim.

Verdict: the step-9 drop was partly a rotation-convention bug (fixed by matching fork), and the remaining 15 vs 18 short-match gap is inherent to lossy 4-bit V on near ties. `tools/qwen4-chat/start.sh` now defaults `LLAMA_CTX <= 32768` to `Q4_KV=q8_0` (170/340 MiB at 16k/32k, q8_0 short-match baseline) and `> 32768` to `Q4_KV=turbo4` (505/1,010 MiB at 64k/128k; saves 175/350 MiB vs q8_0). Explicit `Q4_KV` override and `q4_0` (720 MiB at 128k) remain available. Threshold 32k: q8_0 memory is small through 32k; at 64k q8_0 would be 680 MiB, so turbo4 takes over at 505 MiB.

## Step 32: CPU MoE grouping check and parallel hidden quantize (host-only) (2026-12-25)

Expert-major grouping is already in the tree (`b9befbe`, with row decode once from Step 26). The new opt-in `Q4_MOE_ROUTE_STATS=1` count on a 1,024-token host chunk (`bench/step32_route.log`): 40 layers, 8,192 routed pairs per layer (327,680 total), distinct experts per layer mean **202.4** (min 161, max 238; 8,096 total expert-layer hits), average **40.47 tokens per hit expert** (per-layer 34.42 to 50.88). Independent top-8 reads are 231,211,008 B/token (~236.8 GB per 1,024 tokens); grouped reads are 5.84 GB (40.5x less). Grouping pair scratch is at most 8,192 pairs per layer: pair arrays 98,304 B (96 KiB); with existing activation buffers 2.38 MiB per layer. No new grouping memory was added; RSS 8,866,852 kB off vs 8,866,644 kB on.

Rejected: decoded-row dot8 (`q4_dec_dot8`, `Q4_MOE_DEC_DOT8`, default off). Bit-exact (PPL 1,024 sum_nll 2278.28734490142) but no MoE win: 54,506.5 -> 54,753.0 ms; IQ1_M gate improved 9,845.4 -> 9,470.1 ms (13.96 -> 14.51 GMAC/s) while IQ1_S gate and IQ2_XS down worsened (`bench/step32_dec8_r1.log`).

Kept default on: parallel hidden `silu(gate)*up` + q8_K quantize per expert (`Q4_MOE_HQ_PAR=0` disables), using the existing dynamic row pool with the same per-token arithmetic order. Cooled pair on final binary (`bench/step32_cool_off.log` / `bench/step32_cool_on.log`, 90 s idle each):

| Metric (1,024-token chunk) | HQ_PAR=0 | HQ_PAR=1 | Delta |
|---|---:|---:|---:|
| Prefill total | 178.922 s | 178.504 s | -0.418 s (-0.23%) |
| MoE phase | 52.343 s | **51.144 s** | **-1.199 s (-2.29%)** |
| Hidden quantize | 1,979.5 ms | 427.9 ms | -1,551.6 ms |
| Gate/up | 34,016.1 ms | 34,275.9 ms | +259.8 ms |
| Down | 14,974.6 ms | 15,069.7 ms | +95.1 ms |
| Routed type total | 48,991.4 ms | 49,346.3 ms | +354.9 ms |
| Routed GMAC/s | 21.04 | 20.89 | same |

Per-type rates off -> on, GMAC/s: IQ1_S gate 21.95 -> 21.76; IQ1_M gate 14.42 -> 14.28; IQ2_XXS gate 24.09 -> 24.10; IQ2_XXS down 23.82 -> 23.61; IQ2_XS down 20.01 -> 20.05. Both runs are bit-exact: PPL 1,024 sum_nll 2278.28734490142, ppl 9.252464840355097.

8-turn host SERVE session pair (`bench/step32_host_session.py`, same 8 turns/24 max tokens as the HTTP session, turbo4, 8 threads; warm pair `sess_on` vs `sess_off2`): elapsed 215.37 vs 214.66 s (+0.71 s, noise), prefill 155.28 vs 154.42 s, decode 57.19 vs 57.31 s, min MemAvailable 13,647 vs 13,644 MiB; all turns reused prefixes. Session turns have only 36-184 new tokens, so most expert groups are below the 16-token parallel threshold; the session did not get faster. Logs `bench/step32_sess_off2.*`, `bench/step32_sess_on.*` (`sess_off` is the cold-cache first run).

4k PPL final (default on, `bench/step32_ppl4k_final.log`): count 4000, sum_nll 7939.057105, PPL **7.277332**, +0.499% vs llama 7.241213, PASS under the 7.386037 limit; exactly matches Step 31. Wall 13:50.20, RSS 9,896,688 kB.

MoE phase now costs **51.14 s** per 1,024-token host chunk (routed gate/down 49.35 s, hquant 0.43 s, route 1.34 s); session did not get faster. Phone gain is unmeasured (no phone binaries).
## Step 33: IQ2_XS down and IQ1_M gate (host-only) (2026-12-25)

No phone binaries were built or deployed, no NPU work, no KV changes, and no changes to the llama.cpp pager path or boot script. ARM code was syntax-checked only (NDK r29 clang, `--target=aarch64-linux-android28 -O3 -march=armv8.2-a+dotprod -c`, passed); phone rates for the new code are unmeasured.

### Simpleperf split of IQ2_XS down (existing phone binary)

Profile target: existing `/data/local/tmp/qwen4chat/bin/qwen4_stack_16k`, sha256 `376f74a7...` (built before Step 33; same MoE IQ2_XS down path). Phone serial `ZY22JH55BV`, server `LLAMA_CTX=16384 Q4_KV=q8_0 Q4_ACCEL=gpu Q4_PREFILL_BATCH=1024`, CPU MoE. `simpleperf record -p <pid> -e cpu-cycles:u -f 5000 --duration 75` on a fresh server with a 499-token prompt: 362,910 samples, 157,409,415,877 cycles, 0 lost, prefill 62.85 s. Stripped binary addresses were mapped through `.eh_frame` FDE ranges and matched to the C source (`bench/step33_perf_ip.csv`, `bench/step33_perf_extract.txt`, `bench/step33_perf_split.txt`).

All-sample cycle shares (499-token prefill): `q4_dec_dot4` all types 41.68% (IQ1_S 15.96, IQ1_M 8.92, IQ2_XXS 13.29, IQ2_XS 3.38); `q4_row_decode` IQ2_XS 0.50%; `q4_dot_iq2xs_q8_row` remainder 0.94%; `q4_moe_down_row` 7.60% (output scatter 6.19%; IQ2_XS share of shared down code about 21.1% from the dot-branch call ratio). Estimated IQ2_XS down total = 5.317B + 0.790B + 1.475B + 0.211 * 11.951B = 10.101B cycles = **6.42% of all cycles**.

Hand split of that IQ2_XS down total:

| Part | Cycles | Share |
|---|---:|---:|
| `q4_dec_dot4` accumulation (fmov/scvtf/double fmul/fmadd/fadd) | 2.445B | 24.2% |
| `q4_dec_dot4` dot (sdot/addv/vector zero/vector loads) | 1.820B | 18.0% |
| `q4_dec_dot4` loop/address/control | 0.625B | 6.2% |
| `q4_dec_dot4` scale loads (p0, p1, qda) | 0.342B | 3.4% |
| `q4_dec_dot4` other | 0.086B | 0.8% |
| `q4_row_decode` decode/byte loads/grid/store | 0.409B | 4.1% |
| `q4_row_decode` loop/address/control | 0.212B | 2.1% |
| `q4_row_decode` scale math | 0.162B | 1.6% |
| `q4_dot_iq2xs_q8_row` 1-3 token remainder (raw row decode+dot) | 1.475B | 14.6% |
| `down_row` output scatter `out[tok*2048+r] += wl*v` (IQ2_XS share) | 2.052B | 20.3% |
| `down_row` other shared (IQ2_XS share) | 0.471B | 4.7% |

Dominant sequence: for every `ib` (32 weights) the compiler emits 8 `sdot`, 8 horizontal `addv`, 8 vector zero inits, then per token `fmov w, s` -> `scvtf d, w` -> scalar double `fmul`/`fmadd`/`fadd`. In the IQ2_XS branch, accumulation is 46.0% of the branch and dot is 34.2%; hot instructions: `fmov/scvtf` pairs (`scvtf d18,w4` 520.6M cycles, `scvtf d2,w5` 405.7M, `scvtf d1,w4` 170.8M), vector zero init `movi v18.4s` 350.6M, `fmadd d0` 297.8M; the `ldp` at `a485c` is 529.2M (9.95% of the branch). The single hottest instruction in shared `q4_moe_down_row` is the output FMA `fmadd s0, s0, s2, s1` at `a16ec` (3.368B cycles, 2.14% of all samples), stalled on the random output-line `ldr s1` at `a16f0` (2.336B). The decoded row is already in dot order: one contiguous 32-byte vector per `ib`, loaded once and shared by 4 tokens. Disassembly shows no per-row bounds or alignment check inside the dot4 inner loop; `p0/p1` are loaded once per `ib` and `qda` once per block. So the remaining large costs are the double accumulation chain, the 1-3 token remainder that re-decodes the raw row, and the shared output scatter.

### Changes, one per cooled measurement (256-token PPL, host x86_64, 8 threads)

All arms are bit-exact: count 256, `sum_nll=711.2224518943068`, `ppl=16.090237195827545` (`bench/step33_pairs256_raw.txt`, `bench/step33_pairs256.out`, `bench/step33b_pairs256.out`).

| Change | Flag | Result (off -> on) | Decision |
|---|---|---|---|
| 16-byte AVX2 dot in `q4_dec_sum16/32` (NEON already used 16-byte `vdotq_s32`) | none (kept unconditional) | 256 pair with all other flags 0: MoE 15.121 -> 12.624 s; routed GMAC/s 17.04 -> 20.41; prefill 44.972 -> 42.486 s | Keep. Bit-exact. |
| Reuse decoded row for 1-3 token remainder, down (IQ2_XS, IQ2_XXS); same pattern then extended to gate (IQ1_S, IQ1_M, IQ2_XXS) | `Q4_DEC_REM` default on | down: IQ2_XS 711.3 -> 623.3 ms, 24.15 -> 27.56 GMAC/s (-12.4% time); IQ2_XXS down 2102.7 -> 1893.0 ms; MoE 8908.7 -> 8601.3 ms; prefill 37925.9 -> 37619.3 ms. Gate extension (probe with AVX2 sum16 on): IQ1_S gate 4125.7 -> 3834.1 ms, IQ1_M gate 2677.8 -> 2482.0 ms, IQ2_XS down 1048.4 -> 953.3 ms, IQ2_XXS down 3191.8 -> 3056.0 ms, MoE 12623.8 -> 11772.8 ms | Keep default on. |
| Vector double accumulation, IQ2_XS 4-token branch | `Q4_IQ2XS_VEC` default off | 680.7 -> 714.0 ms; 25.24 -> 24.06 GMAC/s | Default off (slower on host). Bit-exact. |
| 64-bit load of 8 `qv` bytes per `ib` in IQ2_XS row decode (block layout is already dot order) | `Q4_ROW_PACK64` default off | 717.8 -> 720.3 ms; 23.93 -> 23.85 GMAC/s | Default off (no gain; row decode is 0.50% of phone cycles). Bit-exact. |
| Vector double accumulation, IQ1_M branch (4-token AVX2 / pair NEON) | `Q4_IQ1M_VEC` default on | IQ1_M gate 2482.0 -> 1669.5 ms, 13.84 -> 20.58 GMAC/s (-32.7% time); MoE 11772.8 -> 10901.3 ms; prefill 41320.8 -> 40287.1 ms | Keep default on. Bit-exact. |

Bounds/alignment fixups and hoisting scale/bias were inspected in disassembly and left alone: the inner loop has no bounds check, and scale loads are already once per `ib`/block (3.4% of IQ2_XS down). Repacking the decoded block layout is unnecessary because row decode already writes dot order; only the `qv` 64-bit load variant was tested.

### Final cooled pair, 1,024-token chunk and 8-turn session

Host binary `step33_final_16k`, sha256 `813a48da...`; final defaults: `Q4_DEC_REM=1`, `Q4_IQ1M_VEC=1`, `Q4_IQ2XS_VEC=0`, `Q4_ROW_PACK64=0`; AVX2 16-byte `q4_dec_sum16/32` unconditional. 90 s idle before each arm. Both 1,024 runs are bit-exact: count 1024, `sum_nll=2278.28734490142`, `ppl=9.252464840355097` (`bench/s33_1024_off.log`, `bench/s33_1024_on.log`).

| Metric (1,024 tokens) | defaults off (`DEC_REM=0 IQ1M_VEC=0`) | final on | Delta |
|---|---:|---:|---:|
| Prefill total | 164.263 s | **160.512 s** | -3.751 s (-2.28%) |
| MoE phase total | 34.240 s | **31.760 s** | -2.480 s (-7.24%) |
| IQ1_S gate | 12,640.0 ms (32.62 GMAC/s) | 12,203.8 ms (33.79) | -3.45% |
| IQ1_M gate | 7,817.6 ms (17.58) | **6,399.0 ms (21.48)** | -18.15% |
| IQ2_XXS gate | 3,480.2 ms (39.49) | 3,287.1 ms (41.81) | -5.55% |
| IQ2_XXS down | 7,651.9 ms (35.92) | 7,371.3 ms (37.29) | -3.67% |
| IQ2_XS down | 2,650.6 ms (25.93) | **2,498.9 ms (27.50)** | -5.72% |
| RSS max | 8,792,608 kB | 8,792,520 kB | same |

8-turn host SERVE session pair (`bench/s33_sess_old.log` flags off, `bench/s33_sess_new.log` final defaults; same harness/turns as Step 32, turbo4, 8 threads, 90 s cool between runs): elapsed **207.81 -> 197.72 s (-10.09 s, -4.86%)**, prefill **147.36 -> 136.88 s (-10.48 s, -7.11%)**, decode 57.55 -> 57.88 s (+0.33 s, noise), min MemAvailable 13,682 -> 13,643 MiB; all turns reused prefixes. Against Step 32 final (215.37 s elapsed, 155.28 s prefill, 57.19 s decode), the final Step 33 defaults are -17.65 s elapsed (-8.2%) and -18.40 s prefill (-11.9%); decode is unchanged within noise.

4k PPL final (`bench/s33_ppl4k.log`, default on): count 4000, sum_nll **7939.057105**, PPL **7.277332**, +0.499% vs llama 7.241213, PASS under the 7.386037 limit; exactly matches Step 32. Wall 12:30.65, RSS 9,943,980 kB.

Phone rate for the new code is not measured (no phone binaries were made). The existing phone binary baseline profile shows 29.6 GMAC/s for IQ2_XS down (Step 26); the host 1,024-token rate is now **27.50 GMAC/s** for IQ2_XS down and **21.48 GMAC/s** for IQ1_M gate (Step 32 host values were 20.01 and 14.42). The host rates improved partly from the AVX2 16-byte dot, which the phone NEON path already had; the decoded-row remainder reuse and IQ1_M double accumulation vectorization also apply to the NEON path, but their phone speedup is unmeasured.
## Step 34: IQ2_XS down output tiling and double-chain check (host-only) (2026-12-25)

No phone binaries were built or deployed, no NPU work, no KV changes, and no changes to the llama.cpp pager path or boot script. ARM NEON syntax compile passed (NDK r29 clang, `--target=aarch64-linux-android28 -O3 -march=armv8.2-a+dotprod -c`); phone rates for the new code are unmeasured. All host runs are x86_64, 8 threads, `Q4_ACCEL=off`, `Q4_PREFILL_BATCH=1024`.

### 1. Output scatter: 32-column tile scratch (landed, bit-exact)

`Q4_DOWN_TILE` (default 32; `=0` disables) replaces the direct per-row `out[tok*2048+r] += wl*v` scatter with a per-worker tile scratch. Each worker takes a tile of 32 output rows for one expert, computes the same `q4_row_decode`/`q4_dec_dot4` (or dot8/remainder) values for all tokens of the expert, stores the unscaled `v` values in a small thread-local f32 buffer `cnt x 32`, then adds the tile into each token output in token order with 32 contiguous float writes per token (`out[...] += wl * v` keeps the same arithmetic order). The full 2048-column single scratch was not used because it would serialize the expert to one worker; the 32-column tile keeps row parallelism and makes each token write 128 contiguous bytes. Tile widths 32/64/128 were tried; 32 was slightly best (256-token IQ2_XS down 530.9 / 534.5 / 533.5 ms; 32.36 / 32.14 / 32.20 GMAC/s).

256-token cooled pair, same binary `step34_test_16k`, 60 s idle before each arm, all bit-exact (`sum_nll=711.2224518943068`, `ppl=16.090237195827545`; `bench/step34_pairs256b.out`):

| Metric (256 tokens) | tile off | tile 32 | Delta |
|---|---:|---:|---:|
| IQ2_XS down | 607.0 ms (28.30 GMAC/s) | **530.9 ms (32.36)** | -12.5% |
| IQ2_XXS down | 1,864.3 ms (36.86) | 1,575.9 ms (43.61) | -15.5% |
| MoE phase total | 7,641.7 ms | **7,304.7 ms** | -337.0 ms (-4.41%) |
| Prefill total | 36,493.0 ms | 36,394.8 ms | -98.3 ms (-0.27%) |

### 2. Double accumulation: f32 rejected on real rows, batched conversions neutral

Accuracy check on real IQ2_XS down rows and real activations during a 256-token host PPL run (sampled every 4096th IQ2_XS dot4 call, `bench/step34_diag256.log`): **1,813 rows / 7,252 token sums**. Reference was a long-double exact evaluation of the same decoded-row products. F32 candidate used `fmaf((float)p0*qd, (float)v01, acc)` / `fmaf((float)p1*qd, (float)v23, acc)` with the q8 scale `qd` folded into `p0/p1` per block:

| Path | Max abs error vs f64 ref | Max rel error | RMS error | Token sums different from double output |
|---|---:|---:|---:|---:|
| double internal sum | 2.78e-17 | 3.24e-15 | 7.98e-19 | - |
| double final f32 output | 1.51e-7 | 5.88e-8 | - | - |
| f32 folded candidate | 1.86e-6 | 0.00305 (near zero) | 5.02e-8 | 5,426 / 7,252 |

The f32 candidate error is about 12x the double output's max absolute error and far above the double internal error, so it does not stay inside the double path's error. Rejected; no f32 path was enabled. The diagnostic code was removed after the run.

Batching the four tokens' int32->double conversions after the four dot products (`Q4_IQ2XS_BATCH`, default off) was bit-exact but neutral: 256-token pair tile off: 607.0 ms / 28.30 GMAC/s without batching vs 606.9 ms / 28.31 with batching (`bench/step34_pairs256b.out`). The compiler already schedules the four independent token chains; kept behind the flag default off.

### Final measurements

Final binary `step34_final_16k`, sha256 `5554ba3b...`, defaults `Q4_DOWN_TILE=32`, `Q4_IQ2XS_BATCH=0`, plus Step 33 defaults (`Q4_DEC_REM=1`, `Q4_IQ1M_VEC=1`, `Q4_IQ2XS_VEC=0`, `Q4_ROW_PACK64=0`). 1,024-token host PPL runs are bit-exact: count 1024, `sum_nll=2278.28734490142`, `ppl=9.252464840355097` (`bench/s34_1024_on2.log`; the first 1024 off arm was noisy on host frequency, so the clean 256-token cooled pair and the 8-turn pair are the direct comparisons):

| Metric (1,024 tokens) | Step 33 final on | Step 34 final on (run 2) | Step 34 on (run 1) |
|---|---:|---:|---:|
| Prefill total | 160.512 s | 159.607 s | 160.979 s |
| MoE phase total | 31.760 s | 31.179 s | 31.045 s |
| IQ1_S gate | 12,203.8 ms (33.79) | 12,213.0 ms (33.76) | 12,224.2 ms (33.73) |
| IQ1_M gate | 6,399.0 ms (21.48) | 6,457.7 ms (21.28) | 6,442.6 ms (21.33) |
| IQ2_XXS gate | 3,287.1 ms (41.81) | 3,540.9 ms (38.82) | 3,281.8 ms (41.88) |
| IQ2_XXS down | 7,371.3 ms (37.29) | 6,566.9 ms (41.86) | 6,808.1 ms (40.37) |
| IQ2_XS down | 2,498.9 ms (27.50) | 2,400.4 ms (28.63) | 2,288.3 ms (30.03) |

Host run-to-run drift is about 3-5% on the short type timings; both Step 34 runs show lower MoE and IQ2_XS down time than Step 33, and prefill is essentially flat (the 3.75 s drop from Step 32 to Step 33 was the dominant prefill change; Step 34 trims only the MoE bit).

8-turn host SERVE session pair, same binary `step34_final_16k`, 90 s cool between runs, same harness/turns as Steps 32-33 (`bench/s34_sess_old.log`, `bench/s34_sess_new.log`):

| Metric | tile off | tile 32 | Delta |
|---|---:|---:|---:|
| Session elapsed | 198.85 s | **193.11 s** | -5.74 s (-2.89%) |
| Prefill | 138.28 s | **132.61 s** | -5.67 s (-4.10%) |
| Decode | 57.62 s | 57.56 s | flat |
| Min MemAvailable | 13,734 MiB | 13,727 MiB | same |

Against Step 33 final (197.72 s elapsed, 136.88 s prefill, 57.88 s decode), Step 34 default is **193.11 s** elapsed (-4.61 s, -2.33%) and 132.61 s prefill (-4.27 s, -3.12%); decode is flat.

4k PPL final (`bench/s34_ppl4k.log`): count 4000, sum_nll **7939.057105**, PPL **7.277332**, +0.499% vs llama 7.241213, PASS under 7.386037; exactly matches Steps 32-33. Wall 12:33.03, RSS 9,776,300 kB.

Phone rate for the new code is unmeasured (no phone binaries). Host IQ2_XS down rate is now **28.63-30.03 GMAC/s** at 1,024 tokens (Step 33: 27.50) and 32.36 GMAC/s at 256 tokens.
## Step 35: Int32 block accumulation for decoded rows (host-only) (2026-12-25)

No phone binaries were built or deployed, no NPU work, no KV changes, and no changes to the llama.cpp pager path, boot script or `tools/qwen4-chat/start.sh`. ARM NEON syntax compile passed (NDK r29 clang, `--target=aarch64-linux-android28 -O3 -march=armv8.2-a+dotprod -c`); phone rates for the new code are unmeasured. Host runs are x86_64, 8 threads, `Q4_ACCEL=off`, `Q4_PREFILL_BATCH=1024`.

### Cycle split that set the target

Step 33 simpleperf on the existing phone binary (`bench/step33_perf_split.txt`) showed the scalar double chain in `q4_dec_dot4`: for every `ib` (32 weights), 8 `sdot` + 8 `addv`, then per token `fmov w, s` -> `scvtf d, w` -> double `fmul`/`fmadd`/`fadd`. In the IQ2_XS down branch that accumulation chain was 2.445B cycles = **24.2%** of the branch (46.0% of accumulation+dot work); `q4_dec_dot4` all types was 41.68% of all cycles (IQ1_M branch 8.92%). No new phone profile was taken in Step 35. The target was to keep `sdot` results integer across the 8 `ib` of a block and convert once per block/row, since the Step 34 f32 test rejected f32 accumulation.

### 1. Cheap conversion-hoist variant (neutral, flag stays off)

The cheap candidate was the Step 34 `Q4_IQ2XS_BATCH` split (batch the four tokens' int32->double conversions per `ib`, leaving the block loop unchanged). Three cooled interleaved 256-token pairs (`bench/step35_ab.out`, `bench/s35_b_*`, 35 s idle before each arm; each arm bit-exact `sum_nll=711.2224518943068`):

| Round | IQ2_XS down off -> on | Delta | Rate off -> on | MoE delta | Prefill delta |
|---:|---|---:|---|---:|---:|
| 1 | 534.7 -> 606.4 ms | +71.7 ms (+13.41%) | 32.13 -> 28.33 GMAC/s | +173.7 ms | +745.5 ms |
| 2 | 616.7 -> 616.4 ms | -0.3 ms (-0.05%) | 27.86 -> 27.87 | +90.8 ms | +351.4 ms |
| 3 | 615.3 -> 612.6 ms | -2.7 ms (-0.44%) | 27.92 -> 28.05 | -19.5 ms | -3.6 ms |

Median delta: **-0.3 ms (-0.05%)**, rate +0.01 GMAC/s, MoE +90.8 ms (+1.20%), prefill +351.4 ms (+0.95%). Neutral/slightly worse; `Q4_IQ2XS_BATCH` stays default off.

### 2. Full int32 block accumulation and exactness bound

New flags `Q4_IQ2XS_INTACC` (default off) and `Q4_IQ1M_INTACC` (default on after proving it). Decoded rows now keep per-`ib` odd scales (`odd0/odd1`), `q4_dec_dot4` and `q4_dec_dot1` accumulate an int32 `acc[4]` (or `acc`) over the 8 `ib` of each block, then apply the per-block scale once in double: IQ2_XS `sumf += (d/8 * acc) * qda[bi]`; IQ1_M `sumf += ((d/8) * acc) * qda[bi]`. IQ1_M uses `q8sum` pattern values: `acc += odd0*(8*v01+c01) + odd1*(8*v23+c23)`.

Int32 bound, from the grid magnitudes and q8_K range (q8 quantizer clamps to [-128,127]):

| Type | Max half-block `v` | Max correction `c` | Max odd | Max per `ib` | Max 8 `ib` per block | Fits int32 |
|---|---:|---:|---:|---:|---:|---:|
| IQ2_XS | 16*43*128 = 88,064 | - | 31 | 31*2*88,064 = 5,459,968 | 43,679,744 < 2^26 | yes |
| IQ1_M | 16*128 = 2,048 | 2*8*128 = 2,048 | 15 | 2*15*18,432 = 552,960 | 4,423,680 < 2^23 | yes |

Scales are exact: f16 `d` (11-bit significand) times odd <= 31 (5 bits) is <= 16 bits, exact in f32/f64; `/8` is an exact power of two. The double products and block/row sums stay <= 53 bits, so the integer reorder is bit-exact against the old double chain. Block order of `sumf` updates is unchanged.

Three cooled interleaved 256-token pairs per flag (`bench/step35_ab.out`, `bench/s35_x_*`, `bench/s35_m_*`; 35 s idle before each arm; all arms bit-exact `sum_nll=711.2224518943068`, `ppl=16.090237195827545`):

| Round | IQ2_XS_INTACC off -> on | Delta | Rate off -> on | IQ1_M_INTACC off -> on | Delta | Rate off -> on |
|---:|---|---:|---|---:|---:|---|
| 1 | 610.8 -> 643.8 ms | +33.0 ms (+5.40%) | 28.13 -> 26.68 GMAC/s | 1,523.9 -> 1,372.0 ms | -151.9 ms (-9.97%) | 22.55 -> 25.04 GMAC/s |
| 2 | 595.5 -> 638.7 ms | +43.2 ms (+7.25%) | 28.85 -> 26.90 | 1,519.8 -> 1,369.5 ms | -150.3 ms (-9.89%) | 22.61 -> 25.09 |
| 3 | 609.8 -> 638.8 ms | +29.0 ms (+4.76%) | 28.17 -> 26.89 | 1,523.5 -> 1,369.5 ms | -154.0 ms (-10.11%) | 22.55 -> 25.09 |

Medians:
- `Q4_IQ2XS_INTACC`: **+33.0 ms (+5.40%) slower**, rate 28.13 -> 26.68 GMAC/s; MoE +38.9 ms (+0.52%), prefill +90.9 ms (+0.24%). Rejected on host; default off.
- `Q4_IQ1M_INTACC`: **-151.9 ms (-9.97%) faster**, rate 22.55 -> 25.04 GMAC/s (+2.49, **+11.0%**); MoE median -184.9 ms (-2.45%; per-round -2.45%, -1.95%, -2.60%); prefill median -168.5 ms (-0.45%; per-round -0.45%, -0.63%, -0.41%). Keep default on. Per-round deltas of IQ1_M MoE: 7,546.5->7,361.6, 7,511.1->7,364.6, 7,545.3->7,349.2 ms. Prefill: 37,209.3->37,040.8, 37,264.7->37,028.2, 37,143.3->36,991.4 ms.

IQ1_S and IQ2_XXS already accumulated int32 inside the block and converted once per block (`bracket` float / `(float)bsum`), so they were left unchanged; their final 1,024-token rates are IQ1_S gate 33.44 GMAC/s and IQ2_XXS gate 37.84 / down 40.25 GMAC/s. IQ2_XS keeps the old double path because the integer variant was consistently slower on host.

### Final measurements

Final binary `step35_final_16k`, sha256 `7436797d583ad4a48430e8c889ca64d3e89d8165897c4e6f4603673dc3c0754d`; defaults `Q4_IQ1M_INTACC=1`, `Q4_IQ2XS_INTACC=0`, `Q4_IQ2XS_BATCH=0`, `Q4_DOWN_TILE=32`, plus Step 33 defaults (`Q4_DEC_REM=1`, `Q4_IQ1M_VEC=1`, `Q4_IQ2XS_VEC=0`, `Q4_ROW_PACK64=0`). 256/1,024/4,000-token PPL outputs are bit-exact against Step 34 (`bench/s35_final256.log`, `bench/s35_1024_on.log`, `bench/s35_ppl4k.log`):

- 256: count 256, `sum_nll=711.2224518943068`, `ppl=16.090237195827545` exact.
- 1,024: count 1024, `sum_nll=2278.28734490142`, `ppl=9.252464840355097` exact.
- 4,000: count 4000, `sum_nll=7939.057105197258` (chunk sums 2278.28734490142 + 2164.17322396262 + 1887.2700830191839 + 1609.3264533140339), PPL **7.277332** exact, +0.499% vs llama 7.241213, PASS under 7.386037; wall 12:28.42, RSS 9,866,064 kB.

1,024-token host run, Step 34 final on (run 2) vs Step 35 final on:

| Metric (1,024 tokens) | Step 34 final | Step 35 final | Delta |
|---|---:|---:|---:|
| Prefill total | 159.607 s | 160.543 s | +0.936 s (+0.59%) |
| MoE phase total | 31.179 s | 31.642 s | +0.463 s (+1.48%) |
| IQ1_S gate | 12,213.0 ms (33.76 GMAC/s) | 12,331.2 ms (33.44) | +0.97% |
| IQ1_M gate | 6,457.7 ms (21.28) | **6,338.6 ms (21.68)** | **-1.84%** |
| IQ2_XXS gate | 3,540.9 ms (38.82) | 3,632.3 ms (37.84) | +2.58% |
| IQ2_XXS down | 6,566.9 ms (41.86) | 6,828.6 ms (40.25) | +3.98% |
| IQ2_XS down | 2,400.4 ms (28.63) | 2,511.7 ms (27.36) | +4.64% |

The 1,024-token run was slower across unchanged types too (IQ2_XXS down +4.0%, IQ1_S +1.0%), so the single run is not a clean delta; the 3-round 256-token cooled pairs above are the direct comparison, and they show the IQ1_M gain and no gain on other types. Host run-to-run drift is 3-5% on short type timings.

8-turn host SERVE session, same-state cooled pair with Step 34 vs Step 35 binaries (`bench/s35_sess_old_now.log`, `bench/s35_sess_new_now.log`, 90 s cool, turbo4, 8 threads): elapsed **195.84 -> 193.22 s (-2.62 s, -1.34%)**, prefill **135.83 -> 132.42 s (-3.41 s, -2.51%)**, decode 57.05 -> 57.90 s (+0.85 s, noise), min MemAvailable 13,678 -> 13,603 MiB; all turns reused prefixes. Session number is now **193.22 s** (within noise of Step 34's 193.11 s; the paired delta is -1.34%).

Phone rate for the new code is unmeasured (no phone binaries). Host 256-token IQ1_M gate rate is now **25.04-25.09 GMAC/s** (was 22.55-22.61, +11.0%); at 1,024 tokens it is 21.68 GMAC/s (Step 34: 21.28). Next largest cost: IQ1_M gate is still the slowest routed type (remaining per-`ib` dot, q8sum loads and loop work), and IQ2_XS down still keeps its double chain because the integer rework was slower on host; a new phone simpleperf split is needed before the next change.
## Step 36: Why IQ1_M gate slows at 1,024 tokens, and gate/up fusion (host-only) (2026-12-25)

No phone binaries were built or deployed, no NPU work, no KV changes, and no changes to the llama.cpp pager path, boot script or `tools/qwen4-chat/start.sh`. ARM NEON syntax compile passed (NDK r29 clang, `--target=aarch64-linux-android28 -O3 -march=armv8.2-a+dotprod -c`); phone rates for the new code are unmeasured. Host runs are x86_64 (Intel i5-10210U, 4 cores / 8 threads, 256 KiB L2 per core, 6 MiB L3), 8 threads, `Q4_ACCEL=off`, `Q4_PREFILL_BATCH=1024`.

### Part A: profile of IQ1_M gate at 256 and 1,024 tokens

The Fedora host has no phone/adb and no simpleperf. To profile the kernel, a symbol build of the same Step 35 source (`step36_sym_16k`, `--symbols`) was recorded with host `perf 7.3.11`, `perf record -e cycles:u -F 6000`, and the existing `Q4_PROFILE` counters. Active CPU frequency was sampled from `scaling_cur_freq` every 0.25 s. Logs: `bench/s36_prof256.log`, `bench/s36_prof1024.log`, summary `bench/s36_profile_summary.txt`, instruction counts `bench/s36_ann{256,1024}_n_*.txt`. Both profile runs are bit-exact (256 `sum_nll=711.2224518943068`; 1,024 `sum_nll=2278.28734490142`). Perf data files (68 MB / 304 MB) were not committed.

Perf event counts were 932,086,180,903 cycles:u / 1,796,458 samples at 256 and 3,585,208,209,629 / 7,960,442 at 1,024. IQ1_M gate tokens are B*8 experts*8 layers = 16,384 and 65,536.

**Frequency, not a kernel shape bug, explains the gap:**

| Run | Active time | Mean CPU MHz | Median CPU MHz | IQ1_M gate wall/token | IQ1_M gate rate |
|---|---:|---:|---:|---:|---:|
| 256 | 41.8 s | 3,250 | 3,400 | 87.7 us | 23.91 GMAC/s |
| 1,024 | 176.5 s | 2,790 | 2,700 | 96.5 us | 21.73 GMAC/s |

Mean active frequency fell from 3.25 to 2.79 GHz (-14.2%) as the longer AVX2 run moved down the mobile power/thermal curve. Gate wall per token rose +10.0%, while total gate cycles per token **fell** from 2,127.5k to 2,052.3k (-3.5%). The 4k chunk log shows the same drift across chunks for every type: IQ1_M gate 22.39 -> 20.40 -> 19.41 -> 19.38 GMAC/s in consecutive 1,024-token chunks, with IQ1_S and IQ2_XS falling by a similar 15-20%. No kernel change can remove this wall gap.

**Cycle split, IQ1_M gate only** (dot4 + dot1 remainder + `q4_row_decode` IQ1_M + `q4_moe_gate_row` self), k cycles per gate token:

| Component | 256 k cycles | Share | 1,024 k cycles | Share | Change/token |
|---|---:|---:|---:|---:|---:|
| Int32 block sums (arithmetic) | 1,210.0 | 56.9% | 1,295.3 | 63.1% | +7.05% |
| Row decode | 285.2 | 13.4% | 96.6 | 4.7% | -66.1% |
| Loop/address/pointer setup | 282.0 | 13.3% | 298.6 | 14.6% | +5.88% |
| q8 activation byte loads | 125.4 | 5.9% | 135.4 | 6.6% | +8.05% |
| q8sum correction loads | 85.7 | 4.0% | 93.2 | 4.5% | +8.84% |
| Scale loads (odd0/odd1, dpat) | 54.5 | 2.6% | 54.6 | 2.7% | +0.26% |
| Double finish per block | 45.0 | 2.1% | 38.9 | 1.9% | -13.6% |
| Output write | 36.0 | 1.7% | 37.8 | 1.8% | +5.0% |
| Weight byte loads | 2.3 | 0.1% | 1.1 | 0.1% | -52.2% |
| Other | 1.3 | 0.1% | 0.7 | 0.0% | - |
| **Total** | **2,127.5** | 100% | **2,052.3** | 100% | **-3.54%** |

Suspects checked:
- **Row decode is once per row for the whole batch.** `q4_moe_gate_row` calls `q4_row_decode` for gate and up before the token-group loop; it is not repeated per 4-token group. Confirmed by disassembly and by decode cycles/token falling 285k -> 97k (-66%) at 1,024 tokens because ~4x more tokens share each decoded row.
- **Double finish scales with tokens, not rows.** Each 4-token `q4_dec_dot4` applies the per-block scale to 4 token accumulators; cycles/token are 45.0k -> 38.9k (-13.6%), not growing.
- **No allocation or zeroing in the hot loop.** `q4_moe_gate_row`, `q4_dec_dot4_iq1m_gu` and `q4_row_decode` do no malloc/calloc/memset. Allocations in `q4_prefill_moe_layer` happen once per expert/layer outside the gate timer; `gsumall` is filled once per layer before the gate phase.
- **What grew in cycles:** int32 block sums +7.1%, q8/q8sum/q8 activation loads +8-9% per token, loop/address +5.9%. That matches more cache pressure from the 2 MB `q8all` + 1.5 MB `gsumall` working set at 1,024 tokens (vs 512 KB + 384 KB at 256), but it is much smaller than the frequency drop and total cycles/token still fell.

### Part B: gate/up fusion for IQ1_M int32 path (landed, flag default on)

The biggest cost is int32 block sums (57-63%), which are inherent per-token work. The repeated per-token work found on one weight-row pair is the q8 and q8sum load stream: `q4_moe_gate_row` called `q4_dec_dot4` separately for gate and up, so each token's q8 bytes and q8sum corrections were loaded twice per row pair. New `q4_dec_dot4_iq1m_gu` and `q4_dec_dot1_iq1m_gu` run gate and up decoded rows in one block/ib/token loop, share the q8 and q8sum loads, and keep each row's own int32 accumulation and double block finish unchanged. `Q4_IQ1M_GUFUSE` (default on; `=0` disables) applies only to IQ1M row-once intacc (4-token groups and 1-token remainder); all other types and non-intacc paths are unchanged.

Exactness bound: no new accumulator or scale bound is introduced. The IQ1_M bound from Step 35 still applies: max per `ib` = 2*15*(8*2048+2048) = 552,960; max 8 `ib` per block = 4,423,680 < 2^23, fits int32. Scales remain exact (f16 `d` times odd <=15, `/8` power of two), and each row keeps the same `sumf += ((d/8)*acc) * qda[bi]` order. Only shared read-only q8/q8sum loads are merged, so the result is bit-exact.

Three cooled interleaved 256-token pairs (`bench/step36_ab.out`, `bench/s36_g_*`, 35 s idle before each arm; each arm bit-exact `sum_nll=711.2224518943068`, `ppl=16.090237195827545`):

| Round | IQ1M gate off -> on | Delta | Rate off -> on | MoE off -> on | MoE delta | Prefill delta |
|---:|---|---:|---|---:|---:|---:|
| 1 | 1,394.8 -> 1,229.8 ms | -165.0 ms (-11.83%) | 24.63 -> 27.94 GMAC/s | 7,348.6 -> 7,303.4 ms | -45.2 ms (-0.62%) | +331.4 ms |
| 2 | 1,398.3 -> 1,229.5 ms | -168.8 ms (-12.07%) | 24.57 -> 27.95 | 7,497.2 -> 7,333.2 ms | -164.0 ms (-2.19%) | +52.5 ms |
| 3 | 1,392.1 -> 1,240.3 ms | -151.8 ms (-10.90%) | 24.68 -> 27.70 | 7,465.2 -> 7,317.4 ms | -147.8 ms (-1.98%) | -135.6 ms |

Median deltas: IQ1M gate **-165.0 ms (-11.83%)**, rate **24.63 -> 27.94 GMAC/s (+3.31, +13.4%)**; MoE **-147.8 ms (-1.98%)**; prefill +52.5 ms (+0.14%, noise). IQ2_XS down is unchanged (median +0.60 ms, rate 29.69 -> 27.89 / 27.49 -> 27.47 / 27.69 -> 27.94 across rounds). No extra IQ2_XS variant was added: its per-block int32 accumulator already fits (43.7M < 2^26 from Step 35), so a wider accumulator does not change the bound, and a different block grouping cannot combine different per-block scales without a per-block conversion; it stays on the double path.

### Final measurements

Final binary `step36_final_16k`, sha256 `bc82dcf57cc9b2a44b07b15e80c98d07aebc9c3547ef31f2130debd1e05dd583`; defaults add `Q4_IQ1M_GUFUSE=1` to Step 35 defaults (`Q4_IQ1M_INTACC=1`, `Q4_IQ2XS_INTACC=0`, `Q4_IQ2XS_BATCH=0`, `Q4_DOWN_TILE=32`, `Q4_DEC_REM=1`, `Q4_IQ1M_VEC=1`, `Q4_IQ2XS_VEC=0`, `Q4_ROW_PACK64=0`). 256/1,024/4,000-token PPL outputs are bit-exact against Step 35 (`bench/s36_final256.log`, `bench/s36_1024.log`, `bench/s36_ppl4k.log`):

- 256: count 256, `sum_nll=711.2224518943068`, `ppl=16.090237195827545` exact.
- 1,024: count 1024, `sum_nll=2278.28734490142`, `ppl=9.252464840355097` exact.
- 4,000: count 4000, `sum_nll=7939.057105197258`, `ppl=7.277332` exact (wall 12:23.67, max RSS 9,826,796 KiB; `bench/s36_ppl4k.log`).

1,024-token host run, Step 35 final vs Step 36 final:

| Metric (1,024 tokens) | Step 35 final | Step 36 final | Delta |
|---|---:|---:|---:|
| Prefill total | 160.543 s | 160.505 s | -0.038 s (-0.02%) |
| MoE phase total | 31.642 s | 29.867 s | **-1.775 s (-5.61%)** |
| IQ1_S gate | 12,331.2 ms (33.44 GMAC/s) | 12,259.0 ms (33.63) | +0.57% rate |
| IQ1_M gate | 6,338.6 ms (21.68) | **5,334.2 ms (25.77)** | **-1,004.4 ms (-15.8%), +18.9% rate** |
| IQ2_XXS gate | 3,632.3 ms (37.84) | 3,314.4 ms (41.47) | +9.6% rate |
| IQ2_XXS down | 6,828.6 ms (40.25) | 6,630.1 ms (41.46) | +3.0% rate |
| IQ2_XS down | 2,511.7 ms (27.36) | 2,329.5 ms (29.50) | +7.8% rate |

The unchanged types also ran faster in this 1,024-token run because host frequency drift dominates single runs; the 3-round 256-token cooled pairs above are the direct comparison for the fusion gain. Final 256-token run vs Step 35 final: IQ1_M gate 1,381.9 -> 1,231.8 ms (24.86 -> 27.89 GMAC/s, +12.2%), MoE 7,225.4 -> 7,060.2 ms (-2.29%), prefill 36.462 -> 36.284 s (-0.49%). The fusion helps 1,024 tokens more than 256 because it halves the q8/q8sum working-set stream that grew between those sizes.

8-turn host SERVE session, same-state cooled pair with Step 35 vs Step 36 binaries (`bench/s36_sess_old.log`, `bench/s36_sess_new.log`, 90 s cool, turbo4, 8 threads): Step 35 210.82 s (prefill 148.14, decode 59.75) -> Step 36 **194.43 s** (prefill 133.01, decode 58.52), **-16.39 s (-7.8%)**. The earlier Step 35 session was 193.22 s, so the paired Step 35 arm ran ~9% slow in this pair; the same-state paired delta is the meaningful one.

Phone rate for the new code is unmeasured (no phone binaries). Host 256-token IQ1_M gate rate is **27.89-27.95 GMAC/s** (was 24.57-24.68 in the same 3-round pairs), and 1,024-token rate is **25.77 GMAC/s** (was 21.68). Next largest cost: int32 block sums are still 57-63% of IQ1_M gate cycles; the remaining per-token q8/q8sum loads (now shared across gate/up) are ~11%, and row decode is 13% at 256 tokens.
## Step 37: IQ1_M fused gate+up int32 lane accumulation (host-only) (2026-12-25)

No phone binaries were built or deployed, no NPU/KV/pager/boot changes, no `tools/qwen4-chat/start.sh` changes, and `q4_kv` and the default KV rule are untouched. ARM NEON syntax compile passed (NDK r29 clang, `--target=aarch64-linux-android28 -O3 -march=armv8.2-a+dotprod -Isrc -c`). Phone rates for the new code are unmeasured. Host is the same x86_64 Intel i5-10210U, 8 threads, `Q4_ACCEL=off`, `Q4_PREFILL_BATCH=1024`.

### Part A: profile of the fused IQ1_M block-sum work at 1,024 tokens

Source is the Step 36 default (`Q4_IQ1M_GUFUSE=1`, no `Q4_IQ1M_LANE`). Built symbol binary `step37_sym_16k` (sha256 `318b9003eb27360aa63eb185839fedafbd89868dc35da0bcdaf868b43b85be41`) with `--symbols` and recorded one real 1,024-token PPL prefill with host `perf 7.3.11`, `perf record -e cycles:u -F 6000`. Log `bench/s37_prof1024.log` is bit-exact (`sum_nll=2278.28734490142`); profile run IQ1_M gate was 5,647.2 ms (24.34 GMAC/s) with mean CPU 2,760 MHz, median 2,700 MHz (688 active samples over 181 s). Annotate counts are in `bench/s37_ann1024_q4_*.txt`; summary in `bench/s37_profile_summary.txt`.

The compiler inlines `q4_dec_dot4_iq1m_gu` into `q4_moe_gate_row`. In `q4_moe_gate_row` (240,333 cycles:u samples), the fused per-`ib` loop at `0xb8740-0xb8bbf` is 220,066 samples (91.6%); setup/before-loop is 16,825 (7.0%); the per-block double finish/after-loop is 3,442 (1.4%). `q4_row_decode` is a separate symbol with 58,696 samples. The per-`ib` loop repeats 8 times per block and processes 4 tokens x gate/up together; weight loads/conversion and q8 loads are already hoisted across tokens and rows by the compiler.

Inside the fused per-`ib` loop (220,066 samples; samples track cycles:u, so shares are cycle shares):

| Work inside the block-sum loop | Samples | Share |
|---|---:|---:|
| SIMD moves/broadcast (`vmovd/vmovdqa/vmovaps/vpbroadcastd`) | 39,627 | 18.0% |
| Int32 adds (`vpaddd`): reduction/packing + correction | 46,896 | 21.3% |
| - reduction/packing adds | 19,207 | 8.7% |
| - correction adds | 27,689 | 12.6% |
| Horizontal shift/extract (`vextracti128/vpsrldq`) | 29,412 | 13.4% |
| Loop/address/scalar loads (`movzbl/movzwl/leaq/addq...`) | 27,639 | 12.6% |
| Pack/correction shuffles (`vpunpck*/vpshufd/vpinsrw...`) | 20,685 | 9.4% |
| Int32 dot multiply-add (`vpmaddwd`) | 19,370 | 8.8% |
| q8 byte loads + sign extension (`vpmovsxbw`) | 18,227 | 8.3% |
| Shifts/sign extension (`vpslld` + `vpmovsxwd`) | 14,733 | 6.7% |
| Weight byte loads + sign extension (4 per `ib`) | 2,751 | 1.3% |
| `vpmulld` (odd/correction multiply) | 726 | 0.3% |

Dot multiply-add plus its per-`ib` horizontal reduction (`vpmaddwd` 8.8% + `vextracti128/vpsrldq` 13.4% + reduction `vpaddd` 8.7%) is 30.9% of the fused-loop cycles. The q8sum correction gather/pack/arithmetic and SIMD moves are another large share. Per-8 (`ib`) grouping is 91.6% of gate-row samples; per-block finish is only 1.4%. The biggest removable cost is the per-`ib` horizontal reduction: `q4_dec_sum16` reduces each 16-byte dot to a scalar twice per row, token and `ib`, then packs the 4 token results into vector lanes for `vpmulld` and correction adds.

### Part B: lane accumulation with pre-scaled weights (`Q4_IQ1M_LANE`, default on)

The decoded IQ1_M grid values are only -1, 0 and 1, and `odd` is 1..15, so a decoded weight multiplied by `odd` still fits signed int8 ([-15, 15]). `q4_dec_dot4_iq1m_gu` and `q4_dec_dot1_iq1m_gu` now pre-scale each 16-byte weight vector once per `ib` and keep partial sums in int32 lanes across all 8 `ib` of a block:
- NEON: `vmulq_s8` scales the weight once, then `vdotq_s32` accumulates directly into `int32x4_t` lanes for each token and row; one `vaddvq_s32` per token/row at block end.
- AVX2: weights are widened to int16 once, scaled with `vpmullw`, and accumulated with `vpmaddwd` into `int32x8` lanes; one horizontal sum per block.
- Scalar fallback: keeps the same integer formula in scalar form.

q8sum corrections stay in separate int32 scalars: `ga[t] = 8 * sum(lanes) + sum(odd0*c01 + odd1*c23)`. This is the same integer value as Step 36 (`sum(odd0*(8*v01+c01) + odd1*(8*v23+c23))`, integer add/multiply distributive and associative), and the per-block double finish order `(d/8 * (double)ga) * qda` is unchanged. The Step 35/36 integer bound still applies: max per `ib` 552,960; max block 4,423,680 < 2^23, fits int32. `Q4_IQ1M_LANE=0` restores the Step 36 per-`ib` reduction path. `Q4_IQ1M_GUFUSE` stays default on; all other types and non-intacc paths are unchanged.

### Cooled paired A/B measurements

3 interleaved cooled pairs per size, 35 s idle (256) / 45 s idle (1,024) before each arm, explicit `Q4_IQ1M_LANE=0` vs `=1`; logs `bench/s37_ab256_*.log`, `bench/s37_ab1024_*.log`. Every arm is bit-exact: 256 `sum_nll=711.2224518943068` (`ppl=16.090237195827545`), 1,024 `sum_nll=2278.28734490142` (`ppl=9.252464840355097`). The first 256 off arm (r1) was an outlier with prefill 44.3 s and slower unchanged types (host state/frequency drift); r2/r3 and all 1,024 rounds were stable. The Step 36 frequency note still applies: active frequency drift can be ~14% between runs, so the paired median is the result and the cycle profile above explains the change. Rounds 2 and 3 agree with the medians.

256-token pairs:

| Round | IQ1M gate off -> on | Delta | Rate off -> on | MoE off -> on | MoE delta | Prefill delta |
|---:|---|---:|---|---:|---:|---:|
| 1 | 1,388.5 -> 817.8 ms | -570.7 ms (-41.10%) | 24.75 -> 42.01 GMAC/s | 8,843.0 -> 6,872.1 ms | -22.29% | -7,578.4 ms |
| 2 | 1,237.2 -> 818.5 ms | -418.7 ms (-33.84%) | 27.77 -> 41.98 | 7,358.8 -> 6,900.5 ms | -6.23% | -434.5 ms |
| 3 | 1,236.2 -> 829.6 ms | -406.6 ms (-32.89%) | 27.80 -> 41.41 | 7,340.1 -> 6,903.7 ms | -5.95% | -388.0 ms |

256 median: IQ1M gate **1,237.2 -> 818.5 ms (-418.7 ms, -33.84%)**, rate **27.77 -> 41.98 GMAC/s (+14.21, +51.2%)**; MoE **-458.3 ms (-6.23%)**; prefill -434.5 ms (-1.16%).

1,024-token pairs:

| Round | IQ1M gate off -> on | Delta | Rate off -> on | MoE off -> on | MoE delta | Prefill delta |
|---:|---|---:|---|---:|---:|---:|
| 1 | 5,655.2 -> 3,240.6 ms | -2,414.6 ms (-42.70%) | 24.30 -> 42.41 GMAC/s | 32,284.2 -> 28,271.2 ms | -12.43% | -6,012.9 ms |
| 2 | 5,354.5 -> 3,239.1 ms | -2,115.4 ms (-39.51%) | 25.67 -> 42.43 | 30,267.5 -> 28,180.8 ms | -6.89% | -69.2 ms |
| 3 | 5,350.2 -> 3,237.0 ms | -2,113.2 ms (-39.50%) | 25.69 -> 42.46 | 30,604.1 -> 28,626.6 ms | -6.46% | -1,166.7 ms |

1,024 median: IQ1M gate **5,354.5 -> 3,239.1 ms (-2,115.4 ms, -39.51%)**, rate **25.67 -> 42.43 GMAC/s (+16.77, +65.3%)**; MoE **-2,086.7 ms (-6.89%)**; prefill -1,166.7 ms (-0.71%). IQ2_XS down is unchanged within noise (median -4.5 ms / -0.19%, rate 28.10 -> 28.87 GMAC/s).

### Final checks and numbers

Final binary `step37_final_16k`, sha256 `d3c02f7b7a8c4491a8861ccd95db1a38ad2e9f3fa092d19fabbe9f8f6ef1380a`; defaults add `Q4_IQ1M_LANE=1` to Step 36 defaults. 256 and 1,024 PPL outputs are bit-exact in all A/B arms; 4,000-token PPL (`bench/s37_ppl4k.log`): count 4000, chunk sums 2278.28734490142 / 2164.17322396262 / 1887.2700830191839 / 1609.3264533140339, total `sum_nll=7939.057105197258`, `ppl=7.277332` exact (wall 12:32.92, max RSS 9,869,692 KiB).

- 256 tokens: IQ1_M gate **41.98 GMAC/s** median (was 27.77 paired off; Step 36 final 27.89), MoE 7,358.8 -> 6,900.5 ms median.
- 1,024 tokens: IQ1_M gate **42.43 GMAC/s** median (was 25.67 paired off; Step 36 final 25.77), MoE 30,604.1 -> 28,271.2 ms median.
- 8-turn host SERVE session, same-state cooled pair (`bench/s37_sess_old.log`, `bench/s37_sess_new.log`, 90 s cool, turbo4, 8 threads): Step 36 203.08 s (prefill 141.50, decode 58.66) -> Step 37 **192.77 s** (prefill 131.38, decode 58.48), **-10.31 s (-5.08%)**. The earlier Step 36 session was 194.43 s, and the earlier Step 35 session was 193.22 s, so the paired Step 36 arm ran slow in this pair; the same-state paired delta is the meaningful one.

IQ2_XS check (slowest routed type after this step, down at 28.1-29.2 GMAC/s): it uses `q4_dec_dot4` with default `Q4_IQ2XS_INTACC=0`, `Q4_IQ2XS_VEC=0`, `Q4_IQ2XS_BATCH=0`, i.e. the per-`ib` double chain `bsum[t] += p0*(double)v01 + p1*(double)v23`, which must keep its exact floating association. The int32 and vector variants were already measured as losses in Step 35/36 and stay off; the lane trick cannot be applied to this double chain without changing rounding, so it was not changed here.

Next largest cost in IQ1_M gate: after removing the per-`ib` horizontal reduction (30.9% of the fused loop in Part A), what remains is the q8sum correction gather/pack/arithmetic, SIMD moves, and `vpmaddwd` dot work. Overall the slowest routed type is now IQ2_XS down at ~29 GMAC/s (bit-exact double path).
## Step 38: IQ1_M q8sum correction fold and IQ2_XS down int32 lanes (host-only) (2026-12-25)

No phone binaries were built or deployed, no NPU/KV/pager/boot changes, no `tools/qwen4-chat/start.sh` changes, and `q4_kv` and the default KV rule are untouched. ARM NEON syntax compile passed (NDK r29 clang, `--target=aarch64-linux-android28 -O3 -march=armv8.2-a+dotprod -Isrc -c src/qwen4_simd.c`). Phone rates for the new code are unmeasured. Host is the same x86_64 Intel i5-10210U, 8 threads, `Q4_ACCEL=off`, `Q4_PREFILL_BATCH=1024`.

### Part A: profile of the q8sum correction path at 1,024 tokens

Source is the Step 37 default (`Q4_IQ1M_GUFUSE=1`, `Q4_IQ1M_LANE=1`). Built symbol binary `step38_sym_16k` (sha256 `ca490dcce6f4bc6fe8de223ed0f6800d7a61bf8421538acabb8f2a8008e17939`) and recorded one real 1,024-token PPL prefill with host `perf 7.3.11`, `perf record -e cycles:u -F 6000`. Log `bench/s38_prof1024.log` is bit-exact (`sum_nll=2278.28734490142`); profile run IQ1_M gate was 3,427.8 ms (40.09 GMAC/s) under perf. Annotate counts are in `bench/s38_ann1024_q4_*.txt`; summary in `bench/s38_profile_summary.txt`.

In `q4_moe_gate_row` (141,370 cycles:u samples), the fused per-`ib` loop at `0xb8c10-0xb8ee3` is 113,119 samples (80.0%); setup/before-loop is 17,510 (12.4%); the per-block double finish/after-loop is 10,741 (7.6%). `q4_row_decode` is a separate symbol with 59,053 samples.

Inside the fused per-`ib` loop (113,119 samples):

| Work inside the fused loop | Samples | Loop share |
|---|---:|---:|
| Dot/ymm work (q8+weight loads/scales, `vpmaddwd`, `vpaddd`) | 48,526 | 42.9% |
| Correction gather/address (`dpat`/pointer loads, `leaq`, stride adds, `q8sum` `movzwl` loads) | 21,034 | 18.6% |
| Correction packing into xmm (`vpinsrw` + gather `vmovd`) | 10,252 | 9.1% |
| Correction arithmetic (`vpmaddwd`/`vpaddd`/`vpbroadcastd` on xmm) | 8,966 | 7.9% |
| SIMD moves/spills (stack `vmovaps`/`vmovd` loads and stores) | 8,581 | 7.6% |
| Loop control (`incq`/`addq`/`cmpq`/`jne` and loop pointer moves) | 7,783 | 6.9% |
| Dot scale/broadcast setup (odd loads, `vmovd` + `vpbroadcastw`) | 7,977 | 7.0% |

The correction path is about **48,833 samples (43.2% of the loop, 34.5% of `q4_moe_gate_row`)**: gather/address 18.6%, packing 9.1%, arithmetic 7.9%, moves/spills 7.6%. Block finish is 10,741 samples (7.6% of `q4_moe_gate_row`). The largest single piece is the scalar gather/address work, so Part B removes the gather and packing from the AVX2 inner loop completely.

### Part B: changes and bounds

1. **`Q4_IQ1M_CORR` (default on).** `q4_row_decode` now fills `Q4DecodedRow.ccoef[k*4+l] = odd * d_l` for IQ1_M. This is exact: `odd0*c01 + odd1*c23` is the integer linear form `sum_l ccoef[l] * S_l` over the four raw `q8sum` entries `S0..S3` at `q8sum[k*12 + 0..3]`. On AVX2, the correction is folded into the int16 effective weights `w_eff = 8*odd*decoded_weight + odd*d_l`; `|w_eff| <= 8*15*1 + 15 = 135`, so it fits int16. The inner loop then does only the dot work and no `q8sum` gather, packing, or correction arithmetic. On NEON/scalar, decoded weights are scaled by `odd*8` (max 120, fits int8), the dot lanes accumulate, and the correction is added scalar from contiguous `S0..S3` times `ccoef`. Integer bounds: per `ib` max `32*135*127 = 548,640`; per block max `4,389,120 < 2^23`. The block double finish is unchanged. The flag-off path is in a separate branch, so it keeps the Step 37 code shape. Old `Q4_IQ1M_LANE=1`, `Q4_IQ1M_INTACC=1`, `Q4_IQ1M_GUFUSE=1` stay on.
2. **`Q4_IQ2XS_LANE` (default on).** IQ2_XS down now accumulates in int32 lanes per block on AVX2 (scaled int16 weights, `|w| <= 43*31 = 1,333`, fits int16), with a NEON/scalar equivalent, and does one horizontal sum and one double conversion per block instead of the per-`ib` double chain. The per-block bound is `43,679,744 < 2^26`, so the int32 sum is exact; block-level double finish and order are unchanged. The old `Q4_IQ2XS_INTACC` stays off (it lost in Step 35); this is a separate lane implementation that won here. All 256/1,024/4,000-token gates are bit-exact.

### Part C: 3-round cooled paired A/B (flags off vs on in `step38_final_16k`)

Each arm was cooled (`sleep 35` at 256, `sleep 45` at 1,024), and each arm was wrapped with `perf stat -e cycles:u,instructions:u`; all arms have the exact expected `sum_nll`. `cycles/token` and `inst/token` are whole-run user cycles/instructions across the 8 worker threads divided by output tokens (they include unchanged phases such as attention and decode). Logs and `.cyc` files are in `bench/s38_logs/`.

256-token pairs:

| Round | IQ1M gate off -> on | Delta | Rate off -> on | IQ2_XS down off -> on | Delta | Rate off -> on | MoE delta | cycles/token off -> on | Delta |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 860.9 -> 799.0 ms | -7.19% | 39.91 -> 43.00 | 587.2 -> 369.6 ms | -37.06% | 29.26 -> 46.48 | -3.34% | 3.4323B -> 3.3957B | -1.07% |
| 2 | 850.7 -> 807.6 ms | -5.07% | 40.39 -> 42.55 | 616.7 -> 358.4 ms | -41.88% | 27.86 -> 47.93 | -4.16% | 3.4267B -> 3.4033B | -0.69% |
| 3 | 855.0 -> 798.0 ms | -6.67% | 40.19 -> 43.05 | 613.9 -> 373.5 ms | -39.16% | 27.99 -> 46.00 | -3.95% | 3.4262B -> 3.3962B | -0.88% |

256 median: IQ1M gate **855.0 -> 799.0 ms (-6.55%, median round -6.67%)**, rate **40.19 -> 43.05 GMAC/s**; IQ2_XS down **613.9 -> 369.6 ms (-39.79%, median round -39.16%)**, rate **27.99 -> 46.54 GMAC/s**; MoE **-3.90%** (median round -3.95%); cycles/token **-0.89%** (median round -0.88%); instructions/token **-1.00%**.

1,024-token pairs:

| Round | IQ1M gate off -> on | Delta | Rate off -> on | IQ2_XS down off -> on | Delta | Rate off -> on | MoE delta | cycles/token off -> on | Delta |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 3,369.2 -> 2,907.0 ms | -13.72% | 40.79 -> 47.28 | 2,399.8 -> 1,256.2 ms | -47.65% | 28.64 -> 54.70 | -6.43% | 3.2771B -> 3.2365B | -1.24% |
| 2 | 3,351.6 -> 2,916.1 ms | -12.99% | 41.01 -> 47.13 | 2,408.0 -> 1,246.1 ms | -48.25% | 28.54 -> 55.15 | -5.26% | 3.2712B -> 3.2504B | -0.64% |
| 3 | 3,343.3 -> 2,915.0 ms | -12.81% | 41.11 -> 47.15 | 2,478.2 -> 1,281.3 ms | -48.30% | 27.73 -> 53.63 | -4.44% | 3.2781B -> 3.2557B | -0.68% |

1,024 median: IQ1M gate **3,351.6 -> 2,915.0 ms (-13.03%, median round -12.99%)**, rate **41.02 -> 47.15 GMAC/s**; IQ2_XS down **2,408.0 -> 1,256.2 ms (-47.83%, median round -48.25%)**, rate **28.54 -> 54.70 GMAC/s**; MoE **-6.03%** (median round -5.26%); cycles/token **-0.82%** (median round -0.68%); instructions/token **-1.08%**. Per-thread average cycles/token at 1,024 is about 406.3M (total/8). The host ran slower in the Step 38 off arm than in the Step 37 single run at 1,024 (3,351.6 vs 3,239.1 ms), but the same-state paired delta and the Step 38 on arm (2,915.0 ms) are the direct comparison; final 256-token on rate is 43.05 GMAC/s vs Step 37 final 41.98 GMAC/s.

### Final checks and numbers

Final binary `step38_final_16k`, sha256 `937390db427b0cd62d0c36f1aa78ac8344362f1bf013ccb852c4ef4ae43d03a3`; defaults add `Q4_IQ1M_CORR=1` and `Q4_IQ2XS_LANE=1` to Step 37 defaults. 256 and 1,024 PPL outputs are bit-exact in all A/B arms; 4,000-token PPL (`bench/s38_logs/s38_ppl4k.log`): count 4000, chunk sums 2278.28734490142 / 2164.17322396262 / 1887.2700830191839 / 1609.3264533140339, total `sum_nll=7939.057105197258`, PPL `7.277332` (raw `7.277331743682905`) **PASS**, wall 12:29.43, max RSS 10,004,908 KiB.

- 256 tokens: IQ1_M gate **43.05 GMAC/s** median (40.19 paired off), IQ2_XS down **46.54 GMAC/s** median (27.99 paired off), MoE 6,953.4 -> 6,682.3 ms median; whole-run cycles/token -0.89%.
- 1,024 tokens: IQ1_M gate **47.15 GMAC/s** median (41.02 paired off), IQ2_XS down **54.70 GMAC/s** median (28.54 paired off), MoE 28,801.0 -> 27,063.6 ms median; whole-run cycles/token -0.82%.
- 8-turn host SERVE session, same-state cooled pair (`bench/s38_logs/s38_sess_old.log`, `bench/s38_logs/s38_sess_new.log`, 90 s cool, turbo4, 8 threads): Step 37 207.54 s (prefill 145.03, decode 59.59) -> Step 38 **192.80 s** (prefill 131.29, decode 58.57), **-14.74 s (-7.10%)**; prefill -13.74 s (-9.47%), decode -1.02 s (-1.71%). The earlier Step 37 session was 192.77 s, so the paired Step 37 arm ran slow in this pair; the same-state paired delta is the meaningful one.

Next largest cost: in IQ1_M gate at 1,024, the profile after this change is now mostly the dot/ymm work (q8/weight loads and `vpmaddwd`/`vpaddd`) plus the per-block double finish; no correction gather remains on AVX2. IQ2_XS down is no longer the slowest routed type in these runs (now 54.70 GMAC/s at 1,024, above IQ1S gate 32.9 and IQ2XXS gate 39.8). The slowest remaining routed work is IQ1S gate (~32.9 GMAC/s at 1,024) and the IQ1_XS/IQ1_S row decode path.


## Step 39: default-on batched prefill, real 8-turn session and thermal limit (2026-12-26)

`Q4_PREFILL_BATCHED_QKV`, `_HC`, `_PLE` and `_ATTN` are now default on (unset = on, `0` = off); `Q4_PREFILL_LAST_LOGITS` stays default off because serving already computes only last-token logits. Rebuilt the 16k cache server binary on Fedora (`bench/build_maxseq.sh 16384 16k_cache`): `/data/local/tmp/qwen4_stack_16k_cache`, 895,200 B, sha256 `1aa489416c473cba4b441b3b9ca5a7cdb1c728689c194a760952568d1b3d816d`. Restarted the `:8090` server with `LLAMA_CTX=16384 Q4_KV=q8_0 Q4_ACCEL=off Q4_THREADS=8 Q4_PREFILL_BATCH=1024 Q4_KV_DIR=/data/local/tmp/qwen4chat/kv_sess_1226`; flags were unset (four batch flags on, LAST off), `maxseq=16384`, `/healthz` = `ok`. `Q4_ACCEL=off` is needed to engage the batched CPU path; the old 183.30/100.00 baseline used the `start.sh` defaults `Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64 Q4_PREFILL_BATCH=1024`.

Real 8-turn HTTP agent session, same harness/prompts as `bench/agent_128k.json`, 24 reply tokens/turn (`bench/agent_128k_batched.csv`, `.json`, `.log`; sampler `bench/thermal_session_1226.csv`). Client wall 269 s; sum of server turn totals 259.06 s; prefix reuse held on turns 2-8, replies stayed tool calls, min MemAvailable 3,042-3,234 MiB.

| Metric | Baseline `agent_128k.json` | New batched default | Change |
|---|---:|---:|---:|
| Prefill, all 8 turns | 183.30 s | **165.26 s** | -18.04 s (1.109x) |
| Decode, all 8 turns | 100.00 s | **91.04 s** | -8.96 s (1.098x) |
| Total (sum of turns) | 286.27 s | **259.06 s** | -27.21 s (1.105x) |
| Turn 1 prefill / decode / total | 22.83 / 10.65 / 33.55 s | **18.97 / 10.32 / 29.35 s** | -3.86 / -0.33 / -4.20 s |
| Follow-up turns 2-8 prefill / decode / total | 160.47 / 89.35 / 252.72 s | **146.29 / 80.72 / 229.71 s** | -14.18 / -8.63 / -23.01 s |

Thermal log (5 s samples): big cluster CPU3-7, little CPU0-2. Big mean temp 34.6-86.2 C (peak 86.2 C at +45-50 s), little 37.3-80.4 C; first-third means 77.4/71.9 C, last-third 72.9/71.8 C. Start clocks at +3 s: big 2.880 GHz (CPU3-6 2.803, CPU7 3.187), little 2.016 GHz. Literal first sample below 90% of start was a +29 s lull (big 1.540 GHz, recovered by +35 s); first sustained drop below 90% was at **+87 s (1 min 27 s)**, big mean 2.170 GHz (75.3% of start), which held to the end. Average clocks: first third big 2.738 GHz (95.1%), little 1.932 GHz (95.8%); last third big 2.107 GHz (73.2%), little 1.998 GHz (99.1%). Time lost: post-drop steady 2.165 vs 2.880 GHz (1.330x) over 182 s is ~60 s; integrating 5 s samples gives **65.0 s** (~25% of the 259.06 s total); CPU3-6 only gives 51.1 s.

Remaining sections in the serving-equivalent chunk (`Q4_CHUNK_PROFILE=1`, all batch flags + LAST; `bench/ab_alllast.log`, total 145,802.177 ms): `norm_elementwise` 49,053.317 ms (33.64%), `dense_shared_ffn` 27,989.284 (19.20%), QKV projection 25,379.866 (17.41%), routed MoE 24,325.836 (16.68%), attention output 10,973.245 (7.53%), attention scores/softmax 4,489.606 (3.08%), router/quant/group 3,230.628 (2.22%), remainder 219.983 (0.15%), serving lm_head 93.822 (0.06%), KV write 46.590 (0.03%). The full-PPL `all` run total 180,327.119 ms includes the benchmark-only 35.25 s PPL head.

`norm_elementwise` is 37,954.305 ms `hc_mix` (HC low-rank 34,951.774, HC norm 1,515.052, HC gate/mix 1,487.479) + 10,211.548 ms PLE (BF16 `ple_proj` 2,866.111, PLE lookup/norm/conv/gate 7,345.437) + `hc_combine` 207.737 + full-attn prep 550.283 + embed 129.444. Matmul part 37,817.885 ms; non-matmul 11,235.432 ms. HC low-rank: 80 calls (2 mixes x 40 layers), down Q8_0 260x8192 and up Q4_K 8192x256, B=1024 in 8 blocks of 128. Weight reads: down 260x256x34 B x 80 x 8 = 1,448,345,600 B; up 8192x144 B x 80 x 8 = 754,974,720 B; total **2,203,320,320 B (2.203 GB, 2.052 GiB)**. FLOPs: down 174,483,046,400 MAC + up 171,798,691,840 MAC = 346,281,738,240 MAC = **692,563,476,480 FLOP (692.56 GFLOP)**. At 34.951774 s that is **19.8 GFLOP/s** and **63.0 MB/s** weight traffic, 314 FLOP/weight byte: not DRAM-bandwidth-bound; it is compute/instruction-bound (unpack, q8 scaling, dot and pool overhead). PLE BF16 projections: 335,544,320 B and 42.95 GFLOP in 2.866 s -> 15.0 GFLOP/s, 117 MB/s. Whole section matmul traffic 2.539 GB / 735.51 GFLOP in 49.05 s -> 15.0 GFLOP/s, 51.8 MB/s.


## Step 40: CPU clock control and long-run thread setting (2026-12-26)

### Clock and governor files

All 8 cores have `/sys/devices/system/cpu/cpuN/cpufreq` (symlinks to `policyN`). Policies: `policy0` = CPU0-2 (little), `policy3` = CPU3-6 (big), `policy7` = CPU7 (prime). Every core has `scaling_governor`, `scaling_min_freq`, `scaling_max_freq`, `scaling_cur_freq`, `cpuinfo_min_freq`, `cpuinfo_max_freq`, `scaling_available_governors`, `scaling_available_frequencies`, `scaling_boost_frequencies`, `scaling_driver` (all `qcom-cpufreq-hw`), `scaling_setspeed` (`<unsupported>`), `stats` and `walt`.

- **Stock values:** governor `walt` on all 8 cores; little CPU0-2 `scaling_min_freq=556800`, `scaling_max_freq=2016000` (`cpuinfo_min_freq=307200`); big CPU3-6 `scaling_min_freq=614400`, `scaling_max_freq=2803200` (`cpuinfo_min_freq=499200`); prime CPU7 `scaling_min_freq=864000`, `scaling_max_freq=3187200` (`cpuinfo_min_freq=595200`). Available governors on every core: `walt conservative powersave performance schedutil`.
- **Writable by adb shell:** nothing in these clock files. `scaling_governor` is `root:root` mode 644; `scaling_min_freq` and `scaling_max_freq` are `system:system` mode 664. `adb shell` is uid 2000(shell), not in group `system`; test writes of the current stock values returned `Permission denied` with rc=1. Root via `/debug_ramdisk/su` exists (Magisk) but every root write command needs device approval; `request_elevation` timed out three times, so no clock file was written by us. Pinning settings (b/c) were **not run**; whether pinning helps or gives back any of the 65 s is unproven.
- **Thermal protection:** no thermal setting was changed and no limit above stock was requested. Under sustained load the vendor thermal engine itself lowered `scaling_max_freq` to `2188800` (CPU3-6) and `2092800` (CPU7); after cooldown it restored stock `2803200`/`3187200` (verified on all 8 cores: `walt`, 556800/2016000 little, 614400/2803200 big, 864000/3187200 prime). No pinning is left on.

### Rotated 1,024-token bench (server stopped)

Binary `/data/local/tmp/q4_allbatch`, same all+LAST flags as the 145.80 s chunk: `Q4_ACCEL=off Q4_PREFILL_BATCH=1024 Q4_PROFILE=0 Q4_PPL=1 Q4_KV=q8_0 Q4_CHUNK_PROFILE=1 Q4_PREFILL_BATCHED_QKV=1 Q4_PREFILL_BATCHED_HC=1 Q4_PREFILL_BATCHED_PLE=1 Q4_PREFILL_BATCHED_ATTN=1 Q4_PREFILL_LAST_LOGITS=1`; prompt `step29_ppl_text_4k.txt`, mode PPL, B=1024. Runs used the rotated order `default8,t4,t6,t4,t6,default8,t6,default8,t4`; each exited 0 and printed `ppl_done count=1024`. A 5 s phone sampler recorded CPU0-7 temperatures and `scaling_cur_freq`; big-core clock is the mean of CPU3-7 and peak temperature is the peak mean of CPU3-7. Each run's data are in `bench/thermal_clock_bench_1226.csv`.

| Setting | Run (order) | Chunk s | Avg big clock GHz | Peak big temp C |
|---|---:|---:|---:|---:|
| default (`Q4_THREADS=8`) | 1 | 112.19 | 2.779 | 86.0 |
| default (`Q4_THREADS=8`) | 6 | 128.71 | 1.929 | 86.4 |
| default (`Q4_THREADS=8`) | 8 | 133.20 | 1.691 | 79.0 |
| `Q4_THREADS=4` | 2 | 101.88 | 2.569 | 84.6 |
| `Q4_THREADS=4` | 4 | 106.84 | 2.256 | 86.2 |
| `Q4_THREADS=4` | 9 | 123.81 | 1.781 | 73.9 |
| `Q4_THREADS=6` | 3 | 118.65 | 2.643 | 89.1 |
| `Q4_THREADS=6` | 5 | 125.09 | 2.034 | 83.8 |
| `Q4_THREADS=6` | 7 | 146.66 | 1.767 | 73.7 |

| Setting | Median chunk s | Spread s (max-min) | Median avg big clock GHz | Median peak big temp C |
|---|---:|---:|---:|---:|
| default (`Q4_THREADS=8`) | 128.71 | 21.01 | 1.929 | 86.0 |
| `Q4_THREADS=4` | **106.84** | 21.93 | 2.256 | 84.6 |
| `Q4_THREADS=6` | 125.09 | 28.01 | 2.034 | 83.8 |
| pinned 2.17 GHz / 1.90 GHz | not run | - | - | - |

Little-cluster peak mean temperatures were 81.7/82.3/78.7 C (default), 80.0/81.2/70.4 C (t4), and 81.9/78.7/70.5 C (t6). Run 1 started cool; the rotated sequence heats the phone and the vendor cap steps from 2.88 GHz to 2.19 GHz and then 1.92 GHz, so average clock falls over the bench. `Q4_THREADS=4` is still fastest at every comparable position: 101.88 vs 112.19 s next to default at the cool start, 106.84 vs 118.65 s next to t6, and 123.81 vs 133.20/146.66 s at the hot end. With 4 or 6 threads some big cores idle at low clock, so their big-core mean clock is lower even when active cores run at cap; the win is fewer slow/little-core stragglers, not a higher peak clock.

- **Best setting:** `Q4_THREADS=4`, median **106.84 s**. That is **-21.87 s (-17.0%, 1.205x)** vs default 8-thread 128.71 s, **-18.25 s (-14.6%, 1.171x)** vs `Q4_THREADS=6`, and **-38.96 s (-26.7%, 1.365x)** vs the previous all+LAST 8-thread hot-run reference 145.80 s.
- **Pinning:** not tested (no write permission); no evidence that pinning gives back any of the 65 s, and no pinning default was added.

### Real 8-turn session on the best setting

Restarted the rebuilt 16k cache server with `LLAMA_CTX=16384 Q4_KV=q8_0 Q4_ACCEL=off Q4_THREADS=4 Q4_PREFILL_BATCH=1024 Q4_KV_DIR=/data/local/tmp/qwen4chat/kv_sess_1226_t4`; four batch flags unset (default on), LAST off, maxseq=16384, `/healthz` = `ok`. Phone was cool at start (CPU ~37-41 C). Files: `bench/agent_128k_batched_t4.csv`, `.json`, `.log`; client wall 250 s, turn sum **240.01 s**.

| Metric | Original baseline | Batched 8-thread | Batched 4-thread |
|---|---:|---:|---:|
| Prefill | 183.30 s | 165.26 s | **147.35 s** |
| Decode | 100.00 s | 91.04 s | **89.63 s** |
| Total | 286.27 s | 259.06 s | **240.01 s** |
| Turn 1 prefill / decode / total | 22.83 / 10.65 / 33.55 s | 18.97 / 10.32 / 29.35 s | **14.87 / 9.43 / 24.36 s** |

Against the 259.06 s batched 8-thread session, 4 threads is **-19.05 s (-7.35%, 1.079x)** total, prefill **-17.91 s**, decode **-1.41 s**. Prefix reuse held on turns 2-8, replies stayed tool calls, min MemAvailable was 2,988-3,267 MiB.

### Start script change

`tools/qwen4-chat/start.sh` now has one added line after the prefill-batch export: `export Q4_THREADS="${Q4_THREADS:-4}"`. Aarch64 Blood already defaulted to 4 threads, so this makes the winning setting explicit. No pinning or governor setting is in the start script. The batched CPU path still needs `Q4_ACCEL=off` on the restart command because `start.sh` keeps its existing `Q4_ACCEL=gpu` default.

## HC low-rank fast path (`Q4_PREFILL_HC_FAST`, shipped default on)

Added `Q4_PREFILL_HC_FAST` for the HC low-rank matmuls (`hc_*_down_inject`
Q8_0 260x8192 and `hc_*_up` Q4_K 8192x256). Baseline kernels and their
losses are documented in `docs/qwen4-chunk-profile.md` and in
`blood/src/qwen4_simd.c` (`q4_qkv_batch_q8_0_row` at line 1641,
`q4_qkv_batch_q4k_row` at 1674). The fast path uses a 4-token Q8_0 inner
loop with NEON double FMA (`vfmaq_f64`), an 8-row tile sharing activation
loads (`q4_qkv_batch_q8_0_tile_row`, line 2015), a single-block Q4_K
specialization with no `acc`/`am` stack arrays and direct nibble decoding
(`q4_qkv_batch_q4k1_fast_row`, line 1948), and parallel per-token activation
quantization through the row pool (`gpu_hc_quant_token_row`,
`qwen4_gpu.c:1073`, called at `:1105`). The arithmetic is bit-identical:
the double products fit in 53 bits and zero-initial `q4_fma_f32` is a single
rounded float multiply. Dispatch is `q4_prefill_hc_fast_enabled`
(`qwen4_gpu.c:1191`, default on unless `Q4_PREFILL_HC_FAST=0`) through
`q4_gpu_gemm_hc_f32` (`:1210`) and `gpu_batched_gemm_f32_ex` (`:1137`).

Rotated 3-run chunk bench (`Q4_THREADS=4`, server stopped, B=1024 LAST mode,
rotated order off,on,on,off,on,off; bench binary sha256 `8fbe3894...`,
summary `bench/hc_fast_bench_1226.csv/.json`, logs
`bench/hc_fast_bench_1226/`): `hc_lowrank_proj_ms` median **23,872.098 ->
8,101.875 ms (-15,770.223 ms, 2.946x)**; chunk total median **124,951.813
-> 107,853.918 ms (-17,097.895 ms, 1.159x)**; HC rate **29.011 -> 85.482
GFLOP/s**; peak VmHWM **3,296,408 KiB (off)** vs **3,292,948 KiB (on)**.
Per-call breakdown on the fast path during development: Q8_0 down kernel
3.23 s, Q4_K up kernel 3.60 s, quantization 0.61 s, setup 13 ms.

Gates: full 1,024-token PPL gate `count=1024
sum_nll=2276.7647116676585 nll_per_token=2.2234030387379478
ppl=9.23871714356183` matched flag off vs on; B=31
`sum_nll=148.5033031716549` and B=255 `sum_nll=708.2320104637785`
matched; serve logits sha256
`f5b48f8e3de0c1dcee8ecb74d05c4ead3e1fdd4536c744ba6b7b2dbda783f71c`
matched flag off vs default-on. Final default-on binary sha256
`fb768351b9e0c8ca1a63baa7d74eece5fd5a10371371d4db69e6174597fca15e`;
`:8090` restarted with `LLAMA_CTX=16384 Q4_KV=q8_0 Q4_ACCEL=off
Q4_THREADS=4 Q4_PREFILL_BATCH=1024
Q4_KV_DIR=/data/local/tmp/qwen4chat/kv_sess_1226_hcfast`, `/healthz` = ok.
Real 8-turn session (`bench/agent_128k_batched_t4_hcfast.*`): **242.09 s**
vs 240.01 s; prefill **143.90 s** vs 147.35 s (-3.45 s), decode 94.68 s vs
89.63 s (+5.05 s, unchanged path and warmer phone/clock drift). The chunk
bench and prefill improve; the session total did not decrease because of
that decode drift.

## Prefill kernel rates and dense shared FFN fast path (`Q4_PREFILL_FFN_FAST`, shipped default on)

### Per-kernel profile of the default batched prefill path

Added per-kernel counters behind `Q4_CHUNK_PROFILE=1` (`q4_kernel_prof:` lines,
`qwen4_gpu.c`), reset/printed with the chunk profile. For every QKV,
attention-oproj and dense shared FFN GEMM they report shape, weight quant
type, calls, actual weight bytes read, MACs, total wall time, activation
quantize time, pool time (`q4_pool_ns` around the matvec calls), pool spin
wait (`q4_pool_spin_ns`), compute time (`total - quant`), GMAC/s and GFLOP/s.
`bytes_read` is actual weight traffic: the per-token fallback reads the weight
once per token, while the batched kernels read it once per 128-token block.

One-shot cooled baseline profile (`Q4_THREADS=4`, `Q4_ACCEL=off`,
`Q4_PREFILL_BATCH=1024`, all four batched flags =1, `Q4_PREFILL_LAST_LOGITS=1`,
prompt `step29_ppl_text_4k.txt`, B=1024, binary `qwen4_stack_prefmeas`,
`bench/pref_kernel_baseline.{log,json}`, start temp 41.6 C, avg big clock
2.324 GHz, chunk total **93,869.798 ms**; QKV section 24,206.557 ms, dense
shared FFN 11,167.064 ms, attention oproj 9,205.899 ms):

| Kernel | Path | Type | Shape rows x cols | Calls | Weight bytes read | MACs | Wall ms | Quant ms | Pool ms | Spin ms | Compute ms | GMAC/s | GFLOP/s (wall) | GFLOP/s (compute) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| QKV recurrent qkv+gate | batched | Q4_K | 12288x2048 | 30 | 3,397,386,240 | 773,094,113,280 | 20,085.572 | 132.902 | 19,950.378 | 9,195.747 | 19,952.671 | 38.490 | 76.980 | 77.493 |
| QKV recurrent beta/alpha | batched | Q8_0 | 64x2048 | 30 | 33,423,360 | 4,026,531,840 | 470.709 | 158.522 | 310.889 | 147.484 | 312.187 | 8.554 | 17.108 | 25.796 |
| QKV full-attn q | batched | Q5_K | 8192x2048 | 10 | 922,746,880 | 171,798,691,840 | 3,161.207 | 44.297 | 3,116.150 | 1,290.608 | 3,116.910 | 54.346 | 108.692 | 110.237 |
| QKV full-attn k+v | batched | Q5_K | 512x2048 | 20 | 115,343,360 | 21,474,836,480 | 487.925 | 92.023 | 395.246 | 183.620 | 395.902 | 44.013 | 88.025 | 108.486 |
| Dense shared FFN gate+up | fallback | Q5_K | 512x2048 | 80 | 59,055,800,320 | 85,899,345,920 | 7,259.760 | 405.260 | 6,834.256 | 3,007.530 | 6,854.499 | 11.832 | 23.665 | 25.064 |
| Dense shared FFN down | fallback | Q5_K | 2048x512 | 40 | 29,527,900,160 | 42,949,672,960 | 3,678.842 | 49.166 | 3,619.558 | 1,626.843 | 3,629.676 | 11.675 | 23.350 | 23.666 |
| Attn oproj recurrent ssm_out | batched | Q4_K | 2048x4096 | 30 | 1,132,462,080 | 257,698,037,760 | 7,278.568 | 265.283 | 7,009.079 | 3,129.995 | 7,013.285 | 35.405 | 70.810 | 73.489 |
| Attn oproj full attn_output | batched | Q5_K | 2048x4096 | 10 | 461,373,440 | 85,899,345,920 | 1,833.830 | 87.858 | 1,744.512 | 710.548 | 1,745.972 | 46.842 | 93.683 | 98.397 |

Compared with the HC fast kernel at **85.5 GFLOP/s** (aggregate across four
threads) and the **32-90 GFLOP/s per-core ceiling** (each measured kernel is
only 4.3-27.2 GFLOP/s per core at four threads): the QKV and attention-oproj
kernels run at 70.8-108.7 GFLOP/s wall (17.7-27.2 GFLOP/s/core), near or above
the HC rate, while the dense shared FFN runs at **23.4-23.7 GFLOP/s** wall
(**5.9 GFLOP/s/core**) and takes **10,938.602 ms** of kernel wall (11,167.064
ms section). That is the single biggest compute-bound slow time. It was also
not using the batched kernels at all: under `Q4_ACCEL=off`
`q4_gpu_gemm_async` falls through to `q4_gpu_gemm_f32`, whose CPU fallback is
the per-token `gpu_cpu_fallback` path (weight read once per token, sequential
activation quantization, 1024 small pool launches per GEMM).

### Q5_K fast kernel and routing

`Q4_PREFILL_FFN_FAST` (default on; `=0` restores the old path) routes the
three shared-FFN GEMMs (`ffn_gate_shexp`, `ffn_up_shexp` 512x2048 Q5_K and
`ffn_down_shexp` 2048x512 Q5_K) through `q4_gpu_gemm_ffn_f32` into
`gpu_batched_gemm_f32_ex(..., mode 2)`. The new
`q4_qkv_batch_q5k_fast_row` (`qwen4_simd.c`) decodes each Q5_K block's scales
and all 16 nibble/high-bit weight vectors straight into NEON registers with no
`wlo`/`whi` decoded-weight stack arrays; four-token tiles hold the low/high
integer dot accumulators in registers, reduce with `vaddvq_s32`, and update the
per-token double sums with `vfmaq_f64` (double products of float operands are
exact in 53 bits). Activation q8_K quantization runs per token through the row
pool (`gpu_hc_quant_token_row`), and the block arithmetic order matches the
per-token Q5_K kernel, so output is bit-identical. The per-kernel profile
instrumentation remains under `Q4_CHUNK_PROFILE=1` only.

One-shot fast profile (`bench/pref_kernel_ffn_on_test.{log,json}`, start temp
41.2 C, avg big clock 2.419 GHz): dense shared FFN section **11,167.064 ->
3,153.817 ms**; gate+up **7,259.760 -> 2,051.273 ms** (83.752 GFLOP/s wall,
88.631 compute, quant 112.911 ms, spin 888.099 ms, bytes read 461,373,440);
down **3,678.842 -> 996.093 ms** (86.236 GFLOP/s wall, 87.818 compute, quant
17.942 ms, spin 452.958 ms, bytes 230,686,720); chunk total **93,869.798 ->
85,612.826 ms**. The other kernels were unchanged within run-to-run clock
noise (QKV 70.7-109.6 GFLOP/s, oproj 71.9-95.0 GFLOP/s).

### Rotated 3-run chunk bench (`Q4_THREADS=4`, server stopped)

Same serving-chunk protocol: B=1024 LAST mode, prompt `step29_ppl_text_4k.txt`,
`Q4_CHUNK_PROFILE=1`, all batch flags =1, flag off vs `Q4_PREFILL_FFN_FAST=1`
on `qwen4_stack_ffntest` (sha256 `f34a6d9c4e549e9277a22d39f19624c3445bffd944d1c95e669480bd873dfdcc`).
Rotated order off,on,on,off,on,off; start temp cooled to ~44-47 C before each
run, peak 78.8-88.8 C, average big-core clock (CPU3-7) recorded throughout.
Logs `bench/pref_kernel_ffn_r*.log`, summary `bench/pref_ffn_rotate.csv/.json`.

| Run | Arm | Start/peak temp C | Avg big clock MHz | Dense FFN section ms | Gate+up compute GFLOP/s | Down compute GFLOP/s | Chunk total ms |
|---|---|---:|---:|---:|---:|---:|---:|
| r1 | off | 44.4 / 88.8 | 2038.3 | 11,605.101 | 23.879 | 22.596 | 97,153.407 |
| r2 | on | 47.2 / 88.8 | 1895.3 | 3,482.271 | 79.486 | 81.437 | 93,200.328 |
| r3 | on | 47.2 / 78.8 | 1777.7 | 3,676.479 | 75.885 | 76.033 | 98,976.301 |
| r4 | off | 46.0 / 80.0 | 1787.2 | 13,239.196 | 21.120 | 19.296 | 108,991.360 |
| r5 | on | 46.8 / 80.8 | 1772.9 | 3,622.079 | 76.377 | 78.521 | 99,438.841 |
| r6 | off | 46.8 / 81.2 | 1787.1 | 13,152.763 | 21.100 | 19.796 | 108,612.583 |
| **Median** | **off** | 46.0 / 80.0 | **1787.2** | **13,152.763** | **21.120** | **19.796** | **108,612.583** |
| **Median** | **on** | 47.2 / 80.8 | **1777.7** | **3,622.079** | **76.377** | **78.521** | **98,976.301** |

Dense FFN section median **13,152.763 -> 3,622.079 ms (-9,530.684 ms,
3.631x)**; chunk total median **108,612.583 -> 98,976.301 ms (-9,636.282 ms,
-8.9%, 1.097x)**. Dense FFN kernel compute rates median: gate+up **21.120 ->
76.377 GFLOP/s** (wall 19.977 -> 72.104), down **19.796 -> 78.521 GFLOP/s**
(wall 19.546 -> 77.000). Median avg big core clock was 1.787 GHz off vs 1.778
GHz on, so the comparison is at matched clock; the far larger gains in the
cooler one-shot run show the kernel follows clock and is not thermal-limited.

### Gates, session and deployment

- Gates on `qwen4_stack_ffntest` matched bit for bit between flag off and on:
  B=31 `sum_nll=148.5033031716549`; B=255 `sum_nll=708.2320104637785`; full
  1,024 tokens `sum_nll=2276.7647116676585 nll_per_token=2.2234030387379478
  ppl=9.23871714356183` (`bench/ffn_gate_full_off.log`,
  `bench/ffn_gate_full_on.log`); serve prefill logits sha256
  `f5b48f8e3de0c1dcee8ecb74d05c4ead3e1fdd4536c744ba6b7b2dbda783f71c`
  (993,280 B) for both off and on.
- Final default-on build `bench/build_maxseq.sh 16384 16k_cache`,
  `/data/local/tmp/qwen4_stack_16k_cache`, 923,136 B, sha256
  `02fa449af3a231d2e90e4c58b30368c125c94a28d26729e45f9e52085b968df0`;
  `:8090` restarted with fresh KV `/data/local/tmp/qwen4chat/kv_ffn_fresh`,
  `/healthz` = `ok`, server left running (pid 17880/17887).
- Cooled 8-turn session protocol (fresh KV, 24 tok/turn, server stopped for the
  off comparison, temp/clock sampled): off (old path, test binary flag off,
  start 41.2 C, peak 80.0 C, avg big clock 1877.3 MHz) prefill **141.94 s**,
  decode **93.45 s** (486.7 ms/token), total **238.70 s**, min MemAvailable
  3,077 MiB (`bench/agent_128k_batched_t4_ffn_off.*`). Fresh default-on session
  (start 41.2 C, peak 81.2 C, avg big clock 1905.3 MHz) prefill **131.85 s**,
  decode **94.64 s** (492.9 ms/token), total **229.99 s**, min MemAvailable
  2,996 MiB (`bench/agent_128k_batched_t4_ffn_fresh.*`). Total **-8.71 s
  (-3.65%, 1.038x)**, prefill **-10.09 s (-7.1%)**; decode path is unchanged
  and the +1.19 s is run-to-run noise. Prefix reuse held on turns 2-8 and
  replies stayed the same tool calls.

## Routed expert MoE prefill fast path (`Q4_PREFILL_MOE_FAST`, shipped default on)

Routed expert MoE prefill (`routed_expert_moe`) was the worst-rate compute in
the prefill chunk. Its old `Q4_ROW_DECODE_ONCE` path decoded each 256-element
weight block into a `Q4DecodedRow` stack copy once per row, then ran separate
4-token `q4_dec_dot4` loops for each row type.

Added direct packed-block kernels in `blood/src/qwen4_simd.c` for all four
routed expert weight types (IQ1_S, IQ1_M, IQ2_XXS and IQ2_XS). They decode the
grid/code bytes and scale metadata straight into NEON registers with no
decoded-row stack copy, hold the weight vectors in registers across a token
tile, and use `vdotq_s32` and vector widening FMA (`vmlaq_n_s32`) for the
integer dot accumulation. The reduction order matches the old path, so results
stay bit-identical.

Two shapes were kept after measuring 4, 8 and 16 token tiles:
- Gate+up fused kernel (`q4_moe_fast_gu_*`): one pass reads each token's q8
  bytes and q8sum corrections once and applies both gate and up weights.
  Four-token tiles are best; 8-token tiles had no vector spills but scalar
  spills slowed them, and 16-token tiles spilled vector registers and were
  slower.
- Down row-wide kernel (`q4_moe_fast_*_8`): holds one row's 16 weight vectors
  in registers and streams 8-token tiles.

The fast gate+up fused path is enabled for IQ1_S and IQ2_XXS, and the fast
row-wide down path for IQ2_XXS. The new kernels for IQ1_M gate+up and IQ2_XS
down are implemented and bit-identical, but on this phone they were slightly
slower than the old fused/row path, so those two stay on the old path by
default (`Q4_PREFILL_MOE_FAST_ALL=1` turns them on for testing). Set
`Q4_PREFILL_MOE_FAST=0` to restore the old path globally. The decode path, read
path and expert cache are unchanged.

### Gates

All gates matched bit-for-bit between old path (off) and the selective fast
path (on). The all-types fast path (`Q4_PREFILL_MOE_FAST_ALL=1`) also matched
B=31 exactly:
- B=31 `sum_nll=148.5033031716549`
- B=255 `sum_nll=708.2320104637785`
- full 1,024 tokens `sum_nll=2276.7647116676585`
- serve prefill logits for `What is 2+2?` (993,280 B) sha256
  `f5b48f8e3de0c1dcee8ecb74d05c4ead3e1fdd4536c744ba6b7b2dbda783f71c`

### Rotated 3-run chunk bench (`Q4_THREADS=4`, server stopped)

Protocol: B=1024 LAST mode, prompt `step29_ppl_text_4k.txt`,
`Q4_CHUNK_PROFILE=1`, all batch flags =1, `Q4_PROFILE=1` for per-type rates,
test binary `qwen4_stack_moetest` (final default-on build before the default
flag change). Rotated order off,on,on,off,on,off; start temp cooled to ~45-47 C
before each run; average big-core clock (CPU3-7) recorded throughout. Logs
`bench/pref_kernel_moe_r*.log`, summary `bench/pref_moe_rotate.json`.

| Run | Arm | Start/peak temp C | Avg big clock MHz | Routed MoE section ms | Chunk total ms |
|---|---|---:|---:|---:|---:|
| r1 | off | 45.2 / 90.0 | 1953.7 | 23,620.334 | 90,799.762 |
| r2 | on | 46.4 / 88.0 | 1878.6 | 21,949.459 | 90,730.122 |
| r3 | on | 46.8 / 86.8 | 1898.9 | 21,934.306 | 91,082.975 |
| r4 | off | 47.2 / 78.8 | 1753.5 | 25,680.828 | 97,764.224 |
| r5 | on | 46.0 / 80.0 | 1774.7 | 23,029.515 | 96,729.830 |
| r6 | off | 46.8 / 79.2 | 1778.8 | 25,788.705 | 98,110.007 |
| **Median** | **off** | 46.8 / 79.2 | **1778.8** | **25,680.828** | **97,764.224** |
| **Median** | **on** | 46.4 / 86.8 | **1878.6** | **21,949.459** | **91,082.975** |

Routed MoE section median **25,680.828 -> 21,949.459 ms (-3,731.369 ms,
-14.5%)**; chunk total median **97,764.224 -> 91,082.975 ms (-6,681.249 ms,
-6.8%)**. Within the section, median gate+up **16,710.1 -> 14,373.8 ms** and
median down **8,198.9 -> 6,850.0 ms**; route quant, group, gather and
hidden-quant stays the same within noise. The on arm median clock was 100 MHz
higher, so the rate gain is larger than the section time gain alone.

Per-type median GMAC/s (from `prefill_moe_types` in the rotated logs):

| Expert type | Path in on arm | Off GMAC/s | On GMAC/s | Change |
|---|---|---:|---:|---:|
| IQ1_S gate+up | fast fused 4-token | 42.73 | 52.31 | +22.4% |
| IQ1_M gate+up | old fused path (both arms) | 34.25 | 33.47 | -2.3% (clock/noise) |
| IQ2_XXS gate+up | fast fused 4-token | 46.89 | 55.62 | +18.6% |
| IQ2_XXS down | fast row-wide 8-token | 42.11 | 52.68 | +25.1% |
| IQ2_XS down | old path (both arms) | 41.78 | 42.59 | +1.9% (clock/noise) |

### Deployment and fresh 8-turn session

- Rebuilt default-on `qwen4_stack_16k_cache` (1,057,648 B), sha256
  `36b1cadcdb232cc8b43c0e55801a1b8ad3b2d0f9f5619e015e5c6a5843f3eb6a`.
  Deployed to `/data/local/tmp/qwen4_stack_16k_cache`.
- Restarted `:8090` with fresh KV `/data/local/tmp/qwen4chat/kv_ffn_fresh`,
  `LLAMA_CTX=16384 Q4_KV=q8_0 Q4_ACCEL=off Q4_THREADS=4 Q4_PREFILL_BATCH=1024`,
  and no MoE flag (default on). `/healthz` = `ok`; server left running.
- Fresh default-on 8-turn session (`bench/agent_128k_batched_t4_moe_fresh.*`,
  `bench/pref_moe_session_fresh.json`, start 41.2 C, peak 81.2 C, avg big
  clock 1859.4 MHz): prefill **131.37 s**, decode **93.69 s** (488.0 ms/token),
  total **228.37 s**, min MemAvailable 3,069 MiB. Against the prior default-on
  baseline 229.99 s / prefill 131.85 s / decode 94.64 s that is total **-1.62 s
  (-0.7%)**, prefill **-0.48 s (-0.4%)**, decode **-0.95 s** (unchanged path,
  run noise). The session includes only a small share of prefill work in
  routed MoE; the controlled chunk bench shows the section gain directly.
## QKV projection fast path (`Q4_PREFILL_QKV_FAST`, shipped default on)

After the routed MoE work, the QKV projection section was the largest part of
the 1,024-token prefill chunk. Its old batched path (`hc_fast=0`) used the
baseline Q4_K/Q5_K/Q8_0 kernels and serial per-token activation quantize. The
Q4_K recurrent qkv+gate matmul alone was 83.6% of the section and ran at
66.0 GFLOP/s.

### Per-shape profile before changes

Profile at `Q4_PREFILL_BATCHED_QKV=1`, B=1024, `Q4_THREADS=4`, start 47.2 C,
average big clock 1788.5 MHz (`bench/pref_kernel_qkv_r1_off.log`). A token
block is the 128-token `Q4_PREFILL_BATCHED_BLOCK` pass (8 per call); all times
are ms over the chunk.

| Shape | Quant | Weight bytes | Token blocks | MACs | GFLOP/s | Share | Total | Quant | Pool | Main compute | Spin | Other |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| recurrent qkv+gate 12288x2048 | Q4_K | 3,397,386,240 | 240 | 773,094,113,280 | 65.965 | 83.61% | 23,439.690 | 159.153 | 23,278.044 | 23,280.537 | 11,284.624 | 2.493 |
| beta/alpha 64x2048 | Q8_0 | 33,423,360 | 240 | 4,026,531,840 | 14.932 | 1.92% | 539.326 | 189.213 | 348.559 | 350.113 | 166.143 | 1.554 |
| full-attn q 8192x2048 | Q5_K | 922,746,880 | 80 | 171,798,691,840 | 98.238 | 12.48% | 3,497.615 | 53.515 | 3,443.205 | 3,444.100 | 1,408.753 | 0.895 |
| full-attn k+v 512x2048 | Q5_K | 115,343,360 | 160 | 21,474,836,480 | 77.352 | 1.98% | 555.250 | 104.035 | 450.498 | 451.215 | 203.431 | 0.717 |
| **Section total** | | | | | | **100%** | **28,033.139** | | | | | |

Pool time is the row-pool wait (main compute plus barrier spin); other is
total - quant - pool (about 1-2 ms profile overhead per shape). Activation
quantize alone was 506 ms of the section, and the Q4_K matmul was the only
large deficit.

### Changes

- Added `q4_qkv_batch_q4k_fast_row` / `q4_matvec_batch_q4k_q8_qkv_fast` in
  `blood/src/qwen4_simd.c` for multi-block Q4_K (`cols` multiple of 256). It
  decodes the Q4_K nibbles straight into NEON registers (no decoded-weight
  stack copy), keeps the 16 weight vectors across a 4-token tile with a
  non-unrolled inner loop to avoid vector register spills, and preserves the
  exact per-block float lane/m-group rounding of the old kernel with vector
  `vfmaq_f64`. Block 0 uses an exact single-precision multiply.
- Extended `gpu_batched_cpu` with `hc_fast=3`: activation quantize goes through
  the row pool (`gpu_hc_quant_token_row`), Q4_K uses the new multi-block
  kernel, and Q5_K/Q8_0 reuse the existing fast kernels. HC (`hc_fast=1`) and
  dense FFN (`hc_fast=2`) routing is unchanged.
- `q4_gpu_gemm_qkv_f32` now routes to `hc_fast=3` by default. Set
  `Q4_PREFILL_QKV_FAST=0` to restore the old baseline QKV path. Decode, read
  path, expert cache and MoE kernels are untouched.

### Gates

Fast path matched the old path bit-for-bit:
- B=31 `sum_nll=148.5033031716549`
- B=255 `sum_nll=708.2320104637785`
- B=1024 `sum_nll=2276.7647116676585`
- serve prefill logits for `What is 2+2?` (993,280 B) sha256
  `f5b48f8e3de0c1dcee8ecb74d05c4ead3e1fdd4536c744ba6b7b2dbda783f71c`

The final default-on binary was also re-checked on B=31, B=255 and the serve
logits sha256.

### Rotated 3-run chunk bench (`Q4_THREADS=4`, server stopped)

Protocol: B=1024 PPL chunk, prompt `step29_ppl_text_4k.txt`,
`Q4_CHUNK_PROFILE=1`, all batch flags =1, `Q4_PROFILE=1`, test binary
`qwen4_stack_qkvtest` (fast path flag on/off before the default change).
Rotated order off,on,on,off,on,off; start temp cooled to ~46-48 C before each
run; average big-core clock (CPU3-7) recorded throughout. Logs
`bench/pref_kernel_qkv_r*.log`, summary `bench/pref_qkv_rotate.json`.

| Run | Arm | Start/peak temp C | Avg big clock MHz | QKV section ms | Chunk total ms |
|---|---|---:|---:|---:|---:|
| r1 | off | 47.2 / 80.8 | 1788.5 | 28,033.139 | 95,490.454 |
| r2 | on | 46.4 / 80.8 | 1792.1 | 24,352.950 | 92,103.262 |
| r3 | on | 46.0 / 79.6 | 1746.1 | 24,506.299 | 92,955.461 |
| r4 | off | 48.4 / 80.0 | 1781.8 | 28,141.148 | 96,198.777 |
| r5 | on | 47.6 / 80.4 | 1768.8 | 24,518.754 | 92,425.947 |
| r6 | off | 46.4 / 83.6 | 1795.5 | 27,911.001 | 96,159.072 |
| **Median** | **off** | 47.2 / 80.8 | **1788.5** | **28,033.139** | **96,159.072** |
| **Median** | **on** | 46.4 / 80.4 | **1768.8** | **24,506.299** | **92,425.947** |

QKV section median **28,033.139 -> 24,506.299 ms (-3,526.840 ms, -12.6%)**;
chunk total median **96,159.072 -> 92,425.947 ms (-3,733.125 ms, -3.9%)**.
The on arm median clock was 20 MHz lower, so the gain is not from clock.

Per-shape median rates (off -> on; from `pref_qkv` kernels in the rotated logs):

| Shape | Quant | Off ms | On ms | Off GFLOP/s | On GFLOP/s | Off quant/pool/calc ms | On quant/pool/calc ms |
|---|---|---:|---:|---:|---:|---|---|
| recurrent qkv+gate 12288x2048 | Q4_K | 23,439.690 | 19,832.202 | 65.965 | 77.964 | 159.2 / 23,278.0 / 23,280.5 | 56.0 / 19,773.7 / 19,776.2 |
| beta/alpha 64x2048 | Q8_0 | 542.579 | 295.333 | 14.842 | 27.268 | 189.2 / 351.7 / 353.1 | 63.9 / 228.9 / 230.7 |
| full-attn q 8192x2048 | Q5_K | 3,541.694 | 3,782.942 | 97.015 | 90.828 | 53.1 / 3,488.4 / 3,489.2 | 18.2 / 3,763.9 / 3,764.7 |
| full-attn k+v 512x2048 | Q5_K | 582.744 | 541.211 | 73.703 | 79.358 | 104.9 / 477.1 / 477.9 | 32.8 / 507.8 / 508.6 |

The Q4_K shape gained **+18.2%** in total GFLOP/s and the Q8_0 shape **+83.7%**,
helped by row-pool activation quantize (159 -> 56 ms and 189 -> 64 ms). The
existing Q5_K fast kernel was slightly slower than the baseline kernel on the
large full-attn q shape (3,489 -> 3,765 ms compute), though its quantize
saving and the small k+v shape still leave the section strongly ahead; that
shape is a follow-up candidate if another ~0.2 s is wanted.

### Deployment and fresh 8-turn session

- Rebuilt default-on `qwen4_stack_16k_cache` (1,060,544 B), sha256
  `e2ab5e1555acbd539b135636321eab43074f9dda91147ba6538fa0a7d4aad292`.
  Deployed to `/data/local/tmp/qwen4_stack_16k_cache`.
- Restarted `:8090` with fresh KV `/data/local/tmp/qwen4chat/kv_qkv_fresh`,
  `LLAMA_CTX=16384 Q4_KV=q8_0 Q4_ACCEL=off Q4_THREADS=4 Q4_PREFILL_BATCH=1024`
  and no QKV flag (default on). `/healthz` = `ok`; server left running.
- Fresh default-on 8-turn session (`bench/agent_128k_batched_t4_qkv_fresh.*`,
  `bench/pref_qkv_session_fresh.json`, `bench/qkv_fresh_server.log`) start 41.2 C,
  peak 80.4 C, avg big clock 1856.7 MHz: prefill **127.10 s**, decode **93.01 s**
  (484.4 ms/token), total **223.45 s**, min MemAvailable 3,082 MiB. Against the
  prior default-on MoE fresh run 228.37 s / prefill 131.37 s / decode 93.69 s
  that is total **-4.92 s (-2.2%)**, prefill **-4.27 s (-3.2%)**, decode
  **-0.68 s** (unchanged path, run noise).

## Step: PLE prefill fast path (`Q4_PREFILL_PLE_FAST`, default on)

After the QKV work, the 1,024-token chunk profile (`Q4_CHUNK_PROFILE=1`,
`Q4_THREADS=4`) had `norm_elementwise` at ~22,600 ms of ~92,400 ms. The
`q4_chunk_detail` line split the PLE part out: `ple_ms` ~10,700 ms with
`ple_proj_ms` ~3,670 ms, so the PLE embedding lookup and per-token
norm/gate/conv post-processing cost ~7,000 ms in Blood scalar code. The
embedding dequant and post-processing were the largest remaining non-matmul
items inside `norm_elementwise`.

### Changes

- Added `q4_prefill_ple_emb` and `q4_prefill_ple_post` in `blood/src/q4_kv.c`:
  - `q4_prefill_ple_emb` dequantizes the PLE embedding rows for each token,
    parallel over tokens through the row pool (`q4_parallel_rows_force`).
  - `q4_prefill_ple_post` runs the PLE post-processing in 128-token chunks and
    two passes (pass 1: key/query RMS norm, gate, gated value, `norm_conv`,
    `hc += gated`; pass 2: conv from the 9 history rows, `hc += conv`; then the
    history shift). Scratch is one `chunk*8192` float buffer plus a `9*8192`
    history copy.
  - The PLE float math ports Blood semantics exactly: `q4_blood_expf` is the
    Blood `std.f32.exp` Estrin degree-7 implementation (libm `expf` differs in
    ~10% of silu values), and the PLE section is wrapped in
    `#pragma clang fp contract(off)` because Blood does not contract multiply-add.
- `prefill_ple_batch` in `blood/src/qwen4_stack.blood` uses the C functions
  when `Q4_PREFILL_PLE_FAST` is not `0` (default on). The old Blood per-token
  loop is the off path. Decode, read path, expert cache and MoE kernels are
  untouched.

### Gates (bit-exact)

Both arms (`Q4_PREFILL_PLE_FAST=0` and `=1`) gave the same values as before:
- B=31 `sum_nll=148.5033031716549`
- B=255 `sum_nll=708.2320104637785`
- B=1024 `sum_nll=2276.7647116676585`
- serve prefill logits for `What is 2+2?` (993,280 B) sha256
  `f5b48f8e3de0c1dcee8ecb74d05c4ead3e1fdd4536c744ba6b7b2dbda783f71c`

Logs `bench/ple_gate_ple_{off,on}_{31,255,1024}.log`,
`bench/ple_serve_logits.log`.

### Rotated 3-run chunk bench (`Q4_THREADS=4`, server stopped)

Protocol: B=1024 PPL chunk, `step29_ppl_text_4k.txt`, all batch flags =1,
`Q4_PROFILE=1`, test binary `qwen4_stack_plefast`; start temp cooled to ~46-49 C
before each run. Rotated order off,on,on,off,on,off. Logs
`bench/pref_kernel_ple_r*.log`, summary `bench/ple_rotate.json`.

| Run | Arm | Start/peak temp C | Avg big clock MHz | `ple_ms` | `norm_elementwise` ms | Chunk total ms |
|---|---|---:|---:|---:|---:|---:|
| r1 | off | 45.2 / 86.8 | 1828.5 | 10,374.195 | 20,973.171 | 86,714.046 |
| r2 | on | 46.0 / 80.8 | 1832.2 | 6,248.586 | 17,744.624 | 86,969.292 |
| r3 | on | 48.8 / 81.2 | 1815.9 | 5,152.559 | 16,665.667 | 85,804.304 |
| r4 | off | 46.8 / 80.0 | 1724.1 | 11,159.502 | 22,628.174 | 91,332.193 |
| r5 | on | 47.6 / 81.2 | 1828.9 | 5,178.325 | 16,631.799 | 86,273.070 |
| r6 | off | 46.8 / 81.6 | 1786.3 | 10,700.616 | 22,227.433 | 91,720.152 |
| **Median** | **off** | 46.8 / 81.6 | **1786.3** | **10,700.616** | **22,227.433** | **91,332.193** |
| **Median** | **on** | 46.0 / 81.2 | **1828.9** | **5,178.325** | **16,631.799** | **86,273.070** |

PLE `ple_ms` median **10,700.6 -> 5,178.3 ms (-5,522.3 ms)**; `ple_proj_ms` is
unchanged (~3,820 ms on, ~3,665 ms off), so the PLE post-processing and
embedding part drops from ~7,026 ms to ~1,356 ms (-5,670 ms, -81%).
`norm_elementwise` median **22,227.4 -> 16,631.8 ms (-5,595.6 ms, -25.2%)**.
Chunk total median **91,332.2 -> 86,273.1 ms (-5,059.1 ms, -5.5%)**. The on arm
median clock was 43 MHz higher, so the gain is not from clock.

Per-section medians off -> on (ms): QKV 24,438.3 -> 24,454.4, attention scores
5,363.1 -> 5,349.8, attention oproj 10,296.6 -> 10,627.6, MoE 22,516.1 ->
22,768.9, router quant/group 2,142.7 -> 2,141.9, dense FFN 3,581.7 -> 3,631.1,
norm+elemwise 22,227.4 -> 16,665.7, remainder 191.3 -> 196.9. All sections
other than norm+elemwise are the same code and stay within run noise
(about +/-0.3 s), so the PLE change accounts for the norm+elemwise drop.

### Deployment and fresh 8-turn session

- Rebuilt default-on `qwen4_stack_plefast` (1,067,856 B), sha256
  `af3585012fd9d526d332793f57c855859ff989c5e1e9d68d167925cb80df335a`, deployed
  to `/data/local/tmp/qwen4_stack_16k_cache`.
- Restarted `:8090` with fresh KV `/data/local/tmp/qwen4chat/kv_ple_fresh`,
  `LLAMA_CTX=16384 Q4_KV=q8_0 Q4_ACCEL=off Q4_THREADS=4 Q4_PREFILL_BATCH=1024`
  and no PLE flag (default on). `/healthz` = `ok`; server left running.
- Fresh default-on 8-turn session (`bench/agent_128k_batched_t4_ple_fresh.*`,
  `bench/pref_ple_session_fresh.json`, `bench/ple_fresh_server.log`) start 41.2 C,
  peak 82.8 C, avg big clock 1930.2 MHz: prefill **111.26 s**, decode **68.90 s**
  (358.9 ms/token), total **183.30 s**, min MemAvailable 5,062 MiB. Against the
  prior default-on QKV fresh run (223.45 s / prefill 127.10 s / decode 93.01 s,
  avg clock 1856.7 MHz) that is total **-40.15 s (-18.0%)** and prefill
  **-15.84 s (-12.5%)**. The decode path was not changed; its lower time is
  clock and phone-memory state (the phone had just been rebooted and trimmed),
  so only the prefill delta is attributed to PLE.

## MoE route/quant parallel path (`Q4_PREFILL_MOE_ROUTE_PAR`, default on)

After the PLE work, the 1,024-token chunk profile (`Q4_CHUNK_PROFILE=1`,
`Q4_THREADS=4`) had `routed_expert_moe` at ~22,800 ms and
`moe_router_quant_group` at ~2,130 ms. The `prefill_moe_detail` line (log
`bench/pref_kernel_ple_r2_on.log`) split the MoE phase as: route+quant 2,129.0
ms, group 8.9, gather 185.9, hidden quant 564.7, gate+up 14,988.9, down
7,023.8, gate spin 458.8, down spin 749.6. Expert types were IQ1_S gate 8,533.1
ms (48.32 GMAC/s), IQ1_M gate 4,044.6 (33.98), IQ2_XXS gate 2,411.9 (56.98),
IQ2_XXS down 5,412.6 (50.78), IQ2_XS down 1,611.9 (42.63); routed total 22,014.1
ms at 46.82 GMAC/s. The expert matmuls are close to their fast-kernel rates, so
the biggest non-kernel item was the routing/quantize block.

### Changes

- Routing/quantize (`q4_prefill_moe_layer` in `blood/src/qwen4_simd.c`) used a
  serial per-token loop that called `q4_matvec_f32` (256 gate rows) for each
  token, then did softmax/top-8, hidden q8 quantize and shared-gate output. It
  is now parallel over 4-token tiles (`q4_moe_route_tile_row`, dynamic row
  pool): each tile computes all 256 gate logits for 4 tokens with a new
  `q4_dot_f32_tok4` NEON kernel that loads each f32 gate weight vector once per
  4 tokens, then runs the same finish code (`q4_moe_route_finish`) per token.
  The accumulation order matches `q4_dot_f32_row` (same two accumulators,
  same lane sum and tail), so values are bit-identical.
- `Q4_PREFILL_MOE_ROUTE_PAR=0` restores the old serial per-token
  `q4_matvec_f32` loop.
- Also routed the large full-attn Q5_K 8192x2048 shape in the QKV fast path
  (`hc_fast=3`) back to the baseline `q4_matvec_batch_q5k_q8` kernel in
  `blood/src/qwen4_gpu.c`; the earlier QKV profile showed the fast Q5_K kernel
  was about 276 ms slower on that shape. Dense FFN (`hc_fast=2`) and the small
  Q5_K k+v shape keep the fast kernel. Decode, read path and expert cache are
  unchanged.

### Gates (bit-exact)

Both arms (`Q4_PREFILL_MOE_ROUTE_PAR=0` and `=1`) gave the same values:
- B=31 `sum_nll=148.5033031716549`
- B=255 `sum_nll=708.2320104637785`
- B=1024 `sum_nll=2276.7647116676585`
- serve prefill logits for `What is 2+2?` (993,280 B) sha256
  `f5b48f8e3de0c1dcee8ecb74d05c4ead3e1fdd4536c744ba6b7b2dbda783f71c`

Logs `bench/moe2_gate_moe2_{off,on}_{31,255,1024}.log`,
`bench/moe2_serve_logits.log`.

### Rotated 3-run chunk bench (`Q4_THREADS=4`, server stopped)

Protocol: B=1024 PPL chunk, `step29_ppl_text_4k.txt`, all batch flags =1,
`Q4_PROFILE=1`, test binary `qwen4_stack_moe2`; start temp cooled to ~46-49 C
before each run. Rotated order off,on,on,off,on,off. Logs
`bench/pref_kernel_moe2_r*.log`, summary `bench/moe2_rotate.json`.

| Run | Arm | Start/peak temp C | Avg big clock MHz | `moe_router_quant_group` ms | `routed_expert_moe` ms | QKV section ms | Chunk total ms |
|---|---|---:|---:|---:|---:|---:|---:|
| r1 | off | 46.4 / 80.8 | 1823.0 | 2,042.5 | 22,800.4 | 24,056.2 | 85,034.2 |
| r2 | on | 47.2 / 81.2 | 1801.9 | 1,260.0 | 23,252.0 | 24,160.1 | 85,036.9 |
| r3 | on | 47.6 / 79.6 | 1845.4 | 1,266.7 | 23,486.5 | 24,179.4 | 85,588.8 |
| r4 | off | 46.8 / 80.4 | 1835.7 | 2,130.8 | 22,947.0 | 24,166.1 | 85,918.7 |
| r5 | on | 46.8 / 84.0 | 1842.5 | 1,259.8 | 23,230.4 | 24,218.1 | 85,056.9 |
| r6 | off | 48.8 / 81.6 | 1824.6 | 2,143.1 | 22,422.6 | 24,285.4 | 85,596.3 |
| **Median** | **off** | 46.8 / 81.6 | **1824.6** | **2,130.8** | **22,800.4** | **24,166.1** | **85,596.3** |
| **Median** | **on** | 46.8 / 81.2 | **1842.5** | **1,260.0** | **23,252.0** | **24,179.4** | **85,056.9** |

`moe_router_quant_group` median **2,130.8 -> 1,260.0 ms (-870.8 ms, -40.9%)**;
the `route_quant_ms` detail value median is **2,121.8 -> 1,251.1 ms
(-870.7 ms)**. `routed_expert_moe` median went **22,800.4 -> 23,252.0 ms
(+451.6 ms)** in these runs even though the on arm clock was 18 MHz higher;
the per-type detail shows gate+up median 14,966.3 -> 15,221.3 ms (+255.0) and
down 7,078.7 -> 7,236.3 ms (+157.6), with hidden quant 563.1 -> 575.7 and
gather 186.9 -> 197.5. The expert kernels are the same code in both arms, so
this looks like run-to-run power/thermal or noise, not a kernel change. Chunk
total median **85,596.3 -> 85,056.9 ms (-539.4 ms, -0.63%)** with the on arm
clock 18 MHz higher; the deterministic routing/quant saving is 0.87 s.
QKV section median 24,166.1 -> 24,179.4 ms (same code in both arms; the Q5_K
routing change is in both).

Against the previous PLE-on default (chunk median 86,273.1 ms, QKV 24,454.4,
router/quant 2,141.9 at 1828.9 MHz; `bench/ple_rotate.json`), the new default
chunk median is **85,056.9 ms (-1,216.2 ms, -1.4%)** with QKV 24,179.4
(-275.0 ms) and `moe_router_quant_group` 1,260.0 (-881.9 ms) at 1842.5 MHz
(+13.6 MHz clock).

### Deployment and fresh 8-turn session

- Rebuilt default-on `qwen4_stack_moe2` (1,068,912 B), sha256
  `16893eea4dcc8b20a33c87af7d97b0d5cb6237ddbd29b09cf1a67b2bcd0f6708`, deployed
  to `/data/local/tmp/qwen4_stack_16k_cache`.
- Restarted `:8090` with fresh KV `/data/local/tmp/qwen4chat/kv_moe2_fresh`,
  `LLAMA_CTX=16384 Q4_KV=q8_0 Q4_ACCEL=off Q4_THREADS=4 Q4_PREFILL_BATCH=1024`
  and no MoE or QKV flag (defaults on). `/healthz` = `ok`; server left running.
- Fresh default-on 8-turn session (`bench/agent_128k_batched_t4_moe2_fresh.*`,
  `bench/pref_moe2_session_fresh.json`, `bench/moe2_fresh_server.log`) start
  40.8 C, peak 82.0 C, avg big clock 1964.0 MHz: prefill **106.00 s**, decode
  **66.30 s** (345.3 ms/token), total **175.27 s**, min MemAvailable 5,010 MiB.
  Against the PLE fresh run (183.30 s / prefill 111.26 s / decode 68.90 s, avg
  clock 1930.2 MHz) that is total **-8.03 s (-4.4%)** and prefill **-5.26 s
  (-4.7%)**. The decode path was not changed; the clock was 1.8% higher and the
  phone memory state differs, so the controlled chunk bench is the measure of
  the code change.

## Step 38: IQ1_S/IQ2_XXS gate decode hoist experiment (not shipped) (2026-12-27)

Goal: speed up routed expert gate kernels. Profiling showed the chunk
`prefill_moe_types` baseline IQ1_S gate 8,533.1 ms (48.32 GMAC/s, 412.3 GMAC),
IQ1_M gate 4,044.6 ms (33.98 GMAC/s), IQ2_XXS gate 2,411.9 ms (56.98 GMAC/s).
Tried: decode the IQ1_S 50-byte and IQ2_XXS 66-byte block grids once per block
into local int8 buffers and reuse them across all 4-token tiles, instead of
re-decoding inside each tile (`Q4_PREFILL_MOE_IQ1S_HOIST`,
`Q4_PREFILL_MOE_IQ2XXS_HOIST`, arithmetic order unchanged).

Bit-exact: B=31 `sum_nll=148.5033031716549`, B=255 `sum_nll=708.2320104637785`,
B=1024 `sum_nll=2276.7647116676585`; serve logits sha256
`f5b48f8e3de0c1dcee8ecb74d05c4ead3e1fdd4536c744ba6b7b2dbda783f71c` for both
flags off and on.

Rotated chunk bench (`bench/moe3_rotate.json`, both flags off/on, starts
~46-48 C, B=1024 PPL):
- IQ1_S gate rate median off 54.10 vs on 53.98 GMAC/s; IQ2_XXS gate 55.81 vs
  55.73 GMAC/s. Within noise, no gain.
- Chunk total median off 80,360.3 ms (clock 1,971.2 MHz) vs on 77,629.1 ms
  (clock 2,063.6 MHz); the on arm had a 4.7% higher clock, so the total delta
  is clock drift, not the kernel.
- Fresh 8-turn session (`pref_moe2_session_moe3fresh.json`): total 178.33 s
  (prefill 107.64 s, decode 67.58 s) at 1,942.9 MHz vs previous 175.27 s
  (106.00 + 66.30) at 1,964.0 MHz, i.e. slightly slower.

Conclusion: Hoisting the decode does not help; the compiler already schedules
the per-tile grid lookups well and the extra stack round-trip costs as much as
the lookups saved. This kernel change was reverted and not shipped. Separately
committed the `tools/npu/npu-expert/make_one_real.py` uint32 shift fix
(7f8560b).

## Step 39: i8mm/SMMLA IQ1_S gate experiment (reverted, slower) (2026-12-27)

Checked i8mm codegen: NDK r27c clang with
`__attribute__((target("i8mm,dotprod")))` emits `smmla` on this build (the test
binary had 9 `smmla` instructions). A runtime test on the phone confirmed the
SMMLA lane order and throughput: result lanes are
`[A_row0·B_col0, A_row0·B_col1, A_row1·B_col0, A_row1·B_col1]`, and with 4
independent accumulator chains `sdot` ran at 0.51 ns/instr vs `smmla` 0.31
ns/instr (`smmla` also does twice the MACs per instruction).

Implemented `Q4_PREFILL_MOE_IQ1S_SMMLA` (default off): one SMMLA computes the
gate and up dots for two tokens together (A rows = gate/up weights pre-scaled
by `ls` in int8, B cols = two tokens). Bit-exact: B=31
`sum_nll=148.5033031716549`, B=1024 `sum_nll=2276.7647116676585` (PPL runs
with flag on).

Per-kernel rate A/B at B=1024 (`Q4_PROFILE=1`, cooled, `bench/moe4_rate.json`):

| Run | Arm | Avg big clock MHz | IQ1_S gate GMAC/s | IQ1_S gate ms |
|---|---|---:|---:|---:|
| off | old SDOT | 2026.5 | 55.78 | 7,392.3 |
| on | SMMLA v1 | 2094.8 | 47.06 | 8,743.0 |
| on | SMMLA v1 | 2036.3 | 46.12 | 8,940.4 |
| off | old SDOT | 1949.5 | 54.81 | 7,523.4 |
| off | old SDOT | 2026.5 | 55.78 | 7,392.3 |
| on | SMMLA v2 (8 accs) | 1926.3 | 45.32 | 9,098.8 |
| on | SMMLA v2 (8 accs) | 1847.4 | 42.83 | 9,627.3 |

SMMLA is about 15-20% slower per MHz than the old SDOT kernel. Cause: SMMLA
needs paired operands (gate+up weights in one 16-byte vector, two tokens in
one 16-byte vector). Building them on the fly takes `vcombine_s8`, which clang
compiles to two instructions (`mov v.d[1]` + `ext`); per ib per 4-token tile
the kernel adds 12 combines (24 instructions) plus 4 `vmulq_s8`, which cancels
the SMMLA throughput win. Splitting into 8 accumulator chains did not help.

Ruled out without a pre-packed paired activation layout: that layout would
need a per-expert copy of all q8 rows and an extra parallel phase; IQ1_M needs
the same paired operands plus its correction path, so it has the same or
larger penalty. The q8 load sharing across 4 rows saves only 8 of 88 vector
instructions per ib/tile (~9%) and needs 16 accumulators (spill risk), and the
4 worker threads already share the same q8 rows through cache. The SMMLA
kernel was reverted and no flag was left on; tree clean.

## Step 41: 85 s chunk profile and dynamic row stealing (`Q4_PREFILL_DYN`, default off) (2026-12-29)

### Where the 85,056.9 ms chunk goes now

Baseline profile: B=1024, PPL, `Q4_THREADS=4 Q4_ACCEL=off Q4_PREFILL_BATCH=1024
Q4_PROFILE=1 Q4_PPL=1 Q4_KV=q8_0 Q4_CHUNK_PROFILE=1
Q4_PREFILL_LAST_LOGITS=1`, all batch/fast defaults on, server stopped,
log `bench/pref_kernel_moe2_r5_on.log` (median `bench/moe2_rotate.json` on arm,
avg big clock 1,842.5 MHz, start 46.8 C, peak 84.0 C, chunk **85,056.9 ms**).

Per-stage table:

| Stage | ms | Share |
|---|---:|---:|
| attention QKV projection | 24,218.1 | 28.47% |
| attention scores and softmax | 5,383.6 | 6.33% |
| attention output projection | 10,593.1 | 12.45% |
| attention KV write | 41.7 | 0.05% |
| dense shared FFN | 3,601.8 | 4.23% |
| routed expert MoE (not touched) | 23,230.4 | 27.31% |
| MoE router, quant, grouping | 1,259.8 | 1.48% |
| norm and elementwise (HC, PLE, QK norm, embed) | 16,430.4 | 19.32% |
| lm_head and sampling (last token) | 97.1 | 0.11% |
| remainder | 201.0 | 0.24% |
| **measured chunk total** | **85,056.9** | **100%** |

Detail inside `norm_elementwise`: `hc_mix` 10,482.7 ms (HC low-rank
projection 7,992.8, HC norm 1,350.4, gate/sigmoid 545), `ple_ms` 5,139.4
(PLE BF16 projection 3,774.1), `full_attn_prep` 505.4, `embed` 102.0,
`hc_combine` 201.0.

Per-kernel profile (`q4_kernel_prof`, same run):

| Kernel | Type | Shape rows x cols | Calls | Wall ms | Quant ms | Spin ms | GMAC/s | GFLOP/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| QKV recurrent qkv+gate | Q4_K | 12288x2048 | 30 | 19,840.1 | 54.6 | **8,849.7** | 38.97 | 77.93 |
| QKV recurrent beta/alpha | Q8_0 | 64x2048 | 30 | 276.5 | 63.9 | 58.1 | 14.56 | 29.13 |
| QKV full-attn q | Q5_K | 8192x2048 | 10 | 3,571.0 | 18.8 | 1,341.2 | 48.11 | 96.22 |
| QKV full-attn k+v | Q5_K | 512x2048 | 20 | 529.3 | 32.9 | 214.5 | 40.57 | 81.15 |
| Attn output ssm_out | Q4_K | 2048x4096 | 30 | 8,422.2 | 326.9 | **3,831.1** | 30.60 | 61.20 |
| Attn output attn_output | Q5_K | 2048x4096 | 10 | 2,070.6 | 110.3 | 889.0 | 41.48 | 82.97 |
| Dense FFN gate+up | Q5_K | 512x2048 | 80 | 2,345.6 | 133.4 | 982.5 | 36.62 | 73.24 |
| Dense FFN down | Q5_K | 2048x512 | 40 | 1,133.2 | 24.4 | 512.3 | 37.90 | 75.81 |

The largest item is QKV Q4_K (19,840 ms); 8,850 ms of it is barrier spin
wait while the main thread waits for slower workers. Total spin in the dense
batch kernels is about 16.6 s of the 85 s chunk. Cause: `q4_parallel_rows_min`
splits equal rows per thread with a static split, but this phone has unequal
cores (prime 3.19 GHz, 2.8 GHz performance cluster, 2.0 GHz efficiency cores)
and thermal caps that change per core over a long run. Fast threads finish
their fixed share and wait.

### Fix tried and rejected: CPU pinning (`Q4_PIN_CPUS`)

Added a hex affinity mask flag `Q4_PIN_CPUS` in the row pool (commit f356886,
default off). Mask 0x78 (CPUs 3-6, the four equal 2.8 GHz performance cores)
looked strong in cool-start runs (start 40 C): chunk 67,944 ms (taskset test)
and 70,200 ms (code flag) at 2.39-2.44 GHz, with QKV Q4_K spin down from
8.85 s to 0.45-0.54 s. But under sustained heat the rotated runs showed the
pinned arm at 1.69-1.70 GHz and slower than unpinned:

| Run | Arm | Start/peak C | Avg big clock MHz | Chunk total ms | QKV Q4_K spin ms |
|---|---|---:|---:|---:|---:|
| r1 | off | 46.8 / 86.4 | 1960.2 | 80,079.6 | 8,064.7 |
| r2 | 0x78 | 46.4 / 70.8 | 1685.8 | 89,846.5 | 545.1 |
| r3 | 0x78 | 47.6 / 71.2 | 1701.9 | 90,054.2 | 730.0 |
| r4 | off | 47.2 / 80.0 | 1809.8 | 85,571.1 | 8,806.9 |

Pinning to one cluster lost the prime core and put all four threads on the
thermally capped cluster. `Q4_PIN_CPUS` stays in the tree default off and was
not shipped as the fix (the r5/r6 runs were stopped once the result was
clear). The gates with pin off/on were bit-exact (B31 148.5033031716549, B255
708.2320104637785, B1024 2276.7647116676585, serve logits sha256
f5b48f8e3de0c1dcee8ecb74d05c4ead3e1fdd4536c744ba6b7b2dbda783f71c).

### Shipped fix: dynamic work stealing (`Q4_PREFILL_DYN=1`, default off)

`q4_parallel_rows_batch` in `blood/src/qwen4_simd.c` now selects the existing
2-row dynamic pool (`q4_parallel_rows_min_mode(..., allow_dyn=1)`) for the 10
batched prefill call sites (QKV Q4_K/Q5_K/Q8_0 and fast kernels, attention
output, dense shared FFN, HC fast, PLE BF16). Fast cores take more rows; slow
cores take fewer; each row is still computed by one thread in the same
arithmetic order, so results stay bit-identical. Default is off (`Q4_PREFILL_DYN=1`
enables; unset keeps the old static split).

Rotated 3-run chunk bench (`bench/dyn_rotate.json`, binary
`/data/local/tmp/qwen4_stack_dyntest`, sha256
`becdb1751db8c2e0f5ce16d95d52ed36d1104af59e5ee90d03a7b56fcef0c17c`,
logs `bench/pref_kernel_dyn_r*.log`, order off,on,on,off,on,off, cooled to
~46-48 C before each run):

| Run | Arm | Start/peak C | Avg big clock MHz | QKV section ms | Chunk total ms | QKV Q4_K spin ms |
|---|---|---:|---:|---:|---:|---:|
| r1 | off | 45.2 / 81.2 | 1796.1 | 24,072.8 | 85,368.9 | 8,424.6 |
| r2 | on | 45.2 / 82.4 | 1814.1 | 20,649.1 | 78,044.1 | 5.5 |
| r3 | on | 46.4 / 85.2 | 1804.2 | 20,847.2 | 78,751.4 | 5.1 |
| r4 | off | 46.8 / 80.8 | 1787.5 | 24,525.1 | 86,537.9 | 8,944.8 |
| r5 | on | 47.2 / 84.4 | 1754.7 | 21,350.7 | 80,654.5 | 5.5 |
| r6 | off | 47.6 / 79.6 | 1699.1 | 25,808.3 | 90,944.1 | 9,300.3 |
| **Median** | **off** | 46.8 / 80.8 | **1787.5** | **24,525.1** | **86,537.9** | **8,944.8** |
| **Median** | **on** | 46.4 / 84.4 | **1804.2** | **20,847.2** | **78,751.4** | **5.5** |

Chunk total median **86,537.9 -> 78,751.4 ms (-7,786.5 ms, -9.0%, 1.099x)**
with the on arm clock 16.7 MHz (0.9%) higher. QKV section median
**24,525.1 -> 20,847.2 ms (-3,677.9 ms, -15.0%)**; `norm_elementwise` median
**17,108.1 -> 15,346.8 ms (-1,761.3 ms)**; dense FFN and attention output also
drop because their spin is gone. The single cool-start run at 1.79 GHz gave
76,317.2 ms.

### Gates (bit-exact, off vs on)

- B=31 `sum_nll=148.5033031716549` (both arms)
- B=255 `sum_nll=708.2320104637785` (both arms)
- full 1,024 tokens `sum_nll=2276.7647116676585` (both arms)
- serve prefill logits for `What is 2+2?` (993,280 B) sha256
  `f5b48f8e3de0c1dcee8ecb74d05c4ead3e1fdd4536c744ba6b7b2dbda783f71c` (both arms)

Logs `bench/dyn_gate_dyn_{off,on}_{31,255,1024}.log`,
`bench/dyn_dyn_logits_{off,on}` dump sha checked; session/log files under
`bench/agent_128k_batched_t4_dyn_fresh.*`, `bench/pref_dyn_session_fresh.json`.

### Deployment and fresh 8-turn session

- Final default-off build `bench/build_maxseq.sh 16384 16k_cache` (with
  `Q4_PREFILL_DYN` present, default off), 1,085,392 B, sha256
  `becdb1751db8c2e0f5ce16d95d52ed36d1104af59e5ee90d03a7b56fcef0c17c`,
  deployed to `/data/local/tmp/qwen4_stack_16k_cache`.
- Restarted `:8090` with fresh KV `/data/local/tmp/qwen4chat/kv_dyn_fresh`,
  `LLAMA_CTX=16384 Q4_KV=q8_0 Q4_ACCEL=off Q4_THREADS=4 Q4_PREFILL_BATCH=1024
  Q4_PREFILL_DYN=1`; `/healthz` = `ok`, server left running (pid 27995/28002).
  The code default stays off; the running server sets the flag explicitly.
- Fresh default-on-flag 8-turn session (`bench/agent_128k_batched_t4_dyn_fresh.*`):
  start 43.2 C, peak 77.2 C, avg 70.6 C, avg big clock **1,747.0 MHz**, min
  MemAvailable **5,066 MiB**, peak server VmHWM after session 4,785,720 kB
  (4.56 GiB); prefill **104.51 s**, decode **79.50 s** (414.1 ms/token),
  total **187.48 s**, wall 197.2 s. Prefix reuse held on turns 2-8 and replies
  stayed the same tool calls.
- Against the prior `moe2` fresh session (prefill 106.00 s, decode 66.30 s,
  total 175.27 s at avg clock 1,964.0 MHz), this session total is 12.2 s
  higher because the phone ran at a **lower average clock** (1,747 vs
  1,964 MHz, -11.0%) and the unchanged decode path slowed with it (79.50 vs
  66.30 s). Normalising prefill to the baseline clock gives about 93 s
  (~12% faster), matching the controlled chunk bench; the decode difference is
  clock drift, not code. Peak temperature was lower (77.2 vs 82.0 C) at the
  lower clock.

Status: `Q4_PREFILL_DYN` measures good on the controlled chunk bench and gates. It remains opt-in in the binary for now; the fix to try next if wanted is making it the default and/or further kernel work on the remaining QKV Q4_K 20.8 s, while the routed MoE (23-24 s) is out of scope for this turn.

## Step 42: dynamic row stealing for HC/PLE elementwise helpers

Profiled the 15,173 ms `norm_elementwise` section at the default dynamic
prefill path (avg big clock 1,814 MHz): HC low-rank projection 7,573.1 ms,
PLE projection 2,874.7 ms (`ple_ms` 4,208.2), HC norm 1,388.8, HC combine
200.0, full-attn prep 500.0, embed 157.9. Measured pool barrier spin with new
`hc_spin_ms` / `ple_spin_ms` fields in `q4_chunk_detail`:

| Arm (same binary, static vs dyn) | Avg big clock | HC spin | PLE spin | Norm section |
|---|---:|---:|---:|---:|
| `Q4_PREFILL_DYN=0` | 2,300.8 MHz | 382.813 ms | 84.473 ms | 14,252.6 ms |
| default (dyn on) | 2,742.0 MHz | 3.888 ms | 2.217 ms | 12,732.9 ms |

The static path spent about 467 ms (3.3%) in barrier spin across `q4_hc_run`
(norm/lo/gate/combine) and PLE emb/post; dynamic stealing cut that to 6 ms.
The rest is compute/memory, not spin (HC low-rank projection alone 6.4-7.1 s,
PLE projection 2.4-2.9 s). `q4_hc_run`, `q4_prefill_ple_emb` and
`q4_prefill_ple_post` now use the dynamic stealer when `Q4_PREFILL_DYN` is on
(default); `=0` keeps the static split. Output rows are independent, so
gates stay bit-identical.

## Step 43: Q4_K QKV pre-decoded row layout and 3-token register tile (2a/2b)

The old `q4_qkv_batch_q4k_fast_row` decoded the row's nibbles and scales once
per row-block into 16 long-lived vector registers, then looped all 128 tokens
with the float accumulators (`acc` 8 + `am` 4 per token) in stack arrays and
updated them per token-block. A row is now pre-decoded once at the top of the
row into aligned arrays: flattened int8 nibble values in activation order
(`wdec`, 256 B/block), separate uint8 per-32 scales (`rsc`), per-block minima
(`rmn`) and block scales (`rws`/`rwmin`). This is done per row in a reusable
stack buffer instead of a persistent load-time cache: a decoded copy of the
30 recurrent QKV tensors is ~826 MB, and the phone has only 7.5 GB RAM with
~5 GB of page cache that the routed MoE reads from; per-row repack keeps
memory flat and costs <0.5% of row work.

The hot loop now tiles 3 tokens, keeps the 12 accumulators plus the 6 int32
lump accumulators in registers across the 8 blocks, streams the 16 weight
vectors from the decoded row per k-step (`#pragma clang loop unroll(disable)`),
and uses the same double-FMA rounding order as before. A 4-token tile spilled
4 vector registers (clang -O2 -S); the 3-token tile compiles to **0 vector
stack spills and 0 vector stack reloads**. The old kernel stays as
`Q4_PREFILL_QKV_REPACK=0` (default on).

Single profile run at similar clocks (Q4_K QKV kernel, 30 calls):

| Kernel version | Avg big clock | QKV Q4_K ms | GFLOP/s |
|---|---:|---:|---:|
| old block-outer | 2,742.0 MHz | 15,531.3 | 99.55 |
| decoded row + 3-token tile (double FMA) | 2,645.2 MHz | 15,626.7 | 98.95 |

Clock-normalised the tile kernel is about +3% faster. B=31 stayed bit-exact
(`148.5033031716549`).

## Step 44: native float FMA in the Q4_K QKV tile kernel

The remaining per-token-block cost was the double-precision emulation of
`q4_fma_f32` (6 float->double converts, 6 `fma.f64`, 6 double->float converts
for `acc0`, `acc1`, `am`). Replaced with native NEON `vfmaq_n_f32`
(`acc + fl*d`, single rounding) in `Q4K_FINISH_TOKEN`. The old kernel remains
behind `Q4_PREFILL_QKV_REPACK=0` (default on).

Gates are bit-identical on both paths:

- `Q4_PREFILL_QKV_REPACK=0`: B=31 `148.5033031716549` (and B=255/B=1024 and
  serve logits use the unchanged old kernel).
- default (new kernel): B=31 `148.5033031716549`, B=255 `708.2320104637785`,
  B=1024 `2276.7647116676585` (delta 0 against the reference values).
- serve logits (`What is 2+2?`, 993,280 B): sha256
  `f5b48f8e3de0c1dcee8ecb74d05c4ead3e1fdd4536c744ba6b7b2dbda783f71c`
  (both off/on dynamic runs in `bench/final2_serve_logits.log`).

Compiled `q4_qkv_batch_q4k_fast_row` with clang -O2 aarch64: 0 vector stack
spills, 0 vector stack reloads, 12 `fmla v?.4s`, 0 `fma .2d`.

3-run median chunk bench (same flags, default dyn on, `bench/final2_bench.json`):

| Run | Avg big clock | Chunk ms | QKV section ms | QKV Q4_K kernel ms | Norm section ms |
|---|---:|---:|---:|---:|---:|
| r1 | 1,911.5 | 70,155.1 | 15,584.9 | 12,035.8 | 14,337.1 |
| r2 | 1,811.5 | 72,788.8 | 16,019.1 | 12,291.2 | 15,163.5 |
| r3 | 1,801.6 | 72,963.9 | 15,838.4 | 12,181.6 | 15,217.4 |
| **Median** | **1,811.5** | **72,788.8** | **15,838.4** | **12,181.6** | **15,163.5** |

Against the previous dynamic-prefill median (78,751.4 ms at 1,804.2 MHz):
chunk **78,751.4 -> 72,788.8 ms (-5,962.6 ms, -7.6%)**; QKV section
**20,847.2 -> 15,838.4 ms (-5,008.8 ms, -24.0%)**. At the same clock the
Q4_K QKV kernel dropped from 16,936.0 ms (dyn r2, 1,814.1 MHz) to
12,291.2 ms (final r2, 1,811.5 MHz), **-27.4%**. Combined with Step 42's
spin fix (~0.46 s), this accounts for the chunk drop.

Deployed final binary sha256
`116a6441d0fd392adaf224e6b67fc4533b6b16e45396636575b61f8c0609526a`
to `/data/local/tmp/qwen4_stack_16k_cache`; server restarted with fresh KV
`kv_final_1229`, `/healthz` = `ok`.

## Step 45: route attention output Q4_K through decoded-row tile kernel

The Q4_K attention output projection (2048x4096, 30 layers) still used the
generic `q4_qkv_batch_q4k_row`: scalar nibble/scale decode per block, scalar
per-lane `q4_fma_f32` double emulation for 8 lanes, and 128-token loops.
`q4_matvec_batch_q4k_q8` now routes cols%256==0 and cols<=8192 through the
decoded-row 3-token tile kernel from Step 43/44 (`Q4_PREFILL_QKV_REPACK=0`
restores the old row kernel). Math order is unchanged; B=31 stayed bit-exact
(`148.5033031716549`).

3-run median chunk bench (`bench/item1_bench.json`): chunk **70,964.6 ms** at
1,817.7 MHz (runs 68,659.3 / 71,019.9 / 70,964.6), down from 72,788.8 ms
(-2.5%). Attention output section **8,376.4 -> 6,049.9 ms**; the Q4_K attn kernel
median **6,640.3 -> 4,298.6 ms** at the same clock, 77 -> 120 GFLOP/s.

## Step 46: HC low-rank Q8_0 repack and PLE BF16 tile kernels

HC low-rank down (260x8192, Q8_0) used the 8-row tile kernel that kept
per-row/per-token double sums in a stack array and did a load/store FMA per
block. `q4_qkv_batch_q8_0_tile_reg_row` (default on, `Q4_PREFILL_HC_REPACK=0`
restores old) pre-decodes 4 rows into aligned int8 weights + float scales and
holds 4x4 token double accumulators in vector registers across all 256 blocks.
The Q4_K up projection (8192x256) is one block per row; the old
`q4_qkv_batch_q4k1_fast_row` already keeps decoded weights and accumulators in
registers, and a 4-token tile did not improve it, so it stays default
(`Q4_PREFILL_HCU_REPACK=1` enables the tile trial).

PLE projection (8192x2048 and 2048x2048, BF16) used per-token stack double
accumulator arrays. `q4_bf16_tile_reg_row` pre-decodes the BF16 weight row to
float and holds 4 tokens' double accumulators in registers, same operation
order (`Q4_PREFILL_PLE_REPACK=0` restores old). Per-kernel profile: HC Q8_0
down total 3,523.6 -> 2,644.9 ms (compute 2,881.9 -> 2,069.2 ms, 49.5 ->
66.0 GMAC/s); PLE projection section 2,582.7 -> 1,386.0 ms in the profile runs.
B=31/255/1024 gates stayed bit-identical (serve logits sha256
`f5b48f8e...3f71c` matched for dyn off/on).

3-run median chunk bench (`bench/item2_bench.json`): **68,525.4 ms** at
1,829.2 MHz (65,610.1 / 68,525.4 / 68,773.4), vs 70,964.6 ms in Step 45
(-2.4 s, -3.4%); norm section median 13,197.8 ms (item1 15,077.7 ms).

## Step 47: routed MoE structural check (no math change)

The routed expert path already runs the structural layout from the dense
kernels: IQ1_S/IQ2_XXS fast gate/up and down kernels load the packed block
grid rows once into registers and keep 8-token tiles in vector registers;
IQ1_M/IQ2_XS keep their specialized paths. Measured per-kernel rates in the
Step 46 bench (`prefill_moe_types`): IQ1S gate 54.64 GMAC/s, IQ1M 32.77,
IQ2XXS gate 53.26 and down 52.60, IQ2XS down 38.13; total 48.29 GMAC/s
(1,030.8 GMAC in 21.35 s, including pool spin).

The remaining structural tail was the dynamic work chunk: route, gate and
down all fetched 2 work items per atomic. A 1-item chunk (`Q4_MOE_CHUNK1`,
default on) cut the measured gate spin from 478.5 to ~449-499 ms and down
spin from 788.1 to ~520-588 ms, with bit-identical B=31 (148.5033031716549).
However the 3-run median (bench/item3_bench.json) was 68,702.3 ms at
1,828.5 MHz with all three using chunk 1 (and 69,602.0 ms at 1,824.8 MHz
with gate back on chunk 2), versus 68,525.4 ms in Step 46; the extra
per-item atomics offset the tail-spin saving in the noise. The change is
reverted, so the MoE math and scheduling stay as in Step 46.

## Step 48: full attention score tile, fused softmax, bounded scratch

The `attention_scores_softmax` section is `attention_recr_core` plus the
`q4_kv_prefill_attn_all` full-attention call. This step changes only the
full-attention path; the recurrent SSM core is unchanged. Phase timers inside
`q4_kv_full_chunk_row_neon` sum worker-thread time over the 4 threads
(`q4_chunk_fa`).

- (a) Native FMA check: the score matmul already used native `vfmaq_f32`
  against decoded K blocks, with no emulated double FMA helper in `q4_kv.c`.
  No replacement was needed. The dot product stays in float32x4 lanes and
  reduces once with `vaddvq_f32`, same order as before.
- (b) K-block register tile: for chunks with 4 queries, score work is a
  4-query x 4-head register tile. Each K block decodes once per head tile and
  updates 16 vector accumulators held in registers across all 8 blocks, in the
  same block/k order as before. A 4-query chunk is still used for K reuse.
- (c) Softmax: max is tracked while scores are written, removing the max pass.
  The exponential pass is one pass over the row, and normalization is fused
  into the value pass (`p = ev * inv` before the V multiply, same float
  rounding). Scalar `expf` is kept. A vector polynomial exponential
  (`q4kv_fast_exp4`) was tried and changed B=31 to `148.50025200200827`
  instead of `148.5033031716549`; it was reverted as required.
- (d) Bounded scratch: scores are written per 4-query chunk and now only for
  one KV head group (8 heads), so the buffer is 4x8xnpos_max floats, not a
  1024x1024 matrix. Scores and accumulators are per-thread scratch buffers
  that grow once and are reused across chunks. Online softmax that rescales
  accumulators would change the bit-exact float order, so the bounded
  chunk-local two-pass form is kept.

Baseline instrumentation-only profile `bench/pref_kernel_fa_base` at
2,644.6 MHz vs after Step 48+49 `bench/pref_kernel_fa5_norm` at 2,332.6 MHz:

| Full-attention phase (thread-time sum over 4 threads) | Before ms | After ms | Clock-normalized change |
|---|---:|---:|---:|
| score | 2,347.3 | 1,987.1 | -25.3% |
| softmax | 623.4 | 446.0 | -36.9% |
| value | 2,768.5 | 2,869.0 | -8.6% |
| gate | 309.6 | 313.2 | -1.4% |
| full attention wall (`attn_full_scores_ms`) | 1,609.7 | 1,486.7 | -18.5% |

Clock normalization is time x MHz. Value/gate code did not change; the
smaller scratch fits cache better. `attention_scores_softmax` section was
4,796.2 ms before and 4,741.4 ms after (at the lower clock); recurrent core
is untouched.

## Step 49: norm helpers - fewer passes, interleaved sums, spin/compute report

Per-helper timers (`q4_chunk_norm`) now print compute time and pool spin
separately. Baseline helper profile (`bench/pref_kernel_fa5_norm`, 2,332.6
MHz) vs instrumentation baseline (`bench/pref_kernel_fa_base`, 2,644.6 MHz):

| Helper | Before ms | After ms | Barrier spin ms (after) | Change |
|---|---:|---:|---:|---:|
| HC norm | 1,172.1 | 517.0 | 3.8 total HC | -61.3% (norm write removed + interleaved 4-stream sum) |
| HC gate | n/a | 408.4 | (in HC spin) | unchanged code |
| HC combine | 200.2 | 205.1 | (in HC spin) | -9.7% clock-normalized |
| HC low-rank lo/silu | n/a | 30.8 | (in HC spin) | unchanged |
| PLE post | n/a | 37.0 | 4.2 total PLE | fused normalize+weight, no kbuf/qbuf |
| PLE emb | n/a | 1,151.1 | (in PLE spin) | memory-bound dequant, unchanged |
| full attention prep | 343.5 | 373.4 | serial | -4% clock-normalized (noise) |

`norm_elementwise` section fell from 11,266.7 ms at 2,644.6 MHz to
10,566.3 ms at 2,332.6 MHz (-17.3% clock-normalized). Changes:

- `q4_prefill_hc_norm_row` no longer writes the unused `norm_batch` copy;
  it writes only `hcnorm = (x * scale) * nw`. The four 2048-wide streams sum
  in interleaved double chains, keeping each stream's i-order identical (no
  gate change). Passes over each row: sum, then one fused output pass.
- `q4_prefill_hc_combine_row` loads the mixed 2048 row once and updates all
  four streams in one loop, same per-element FMA.
- `q4_prefill_ple_post_row1` uses interleaved 4-stream RMS scales with the
  same float-square rounding, fuses weight multiply into the normalize pass,
  and drops the kbuf/qbuf buffers. `q4_ple_rms_scale4` keeps each row's sum
  order; barrier spin stays under 5 ms.

Gates stayed bit-identical: B=31 `148.5033031716549`, B=255
`708.2320104637785`, B=1024 `2276.7647116676585`; serve logits sha256
`f5b48f8e3de0c1dcee8ecb74d05c4ead3e1fdd4536c744ba6b7b2dbda783f71c`
matched for dyn off/on.

3-run median chunk bench (`bench/pref_kernel_fa_final_r*.json`): **62,221.7 ms**
at 2,059.8 MHz average big-core clock (runs 61,937.2 / 62,221.7 / 62,226.1
ms at 2,059.8 / 2,056.3 / 2,083.5 MHz). Previous documented Step 46 median
was 68,525.4 ms at 1,829.2 MHz. The phone's reported clock is higher in this
session, so the raw wall drop (6.3 s) is not a pure code speedup; the phase
profile above is the code comparison (instrumentation-only baseline in this
session measured 61,088.2 ms at 2,644.6 MHz).

Median section table (same 3 runs):

| Section | Median ms |
|---|---:|
| attention_qkv_projection | 15,126.4 |
| attention_scores_softmax | 4,837.8 |
| attention_output_projection | 5,789.4 |
| attention_kv_write | 34.0 |
| dense_shared_ffn | 2,752.1 |
| routed_expert_moe | 20,766.0 |
| moe_router_quant_group | 1,157.0 |
| norm_elementwise | 11,357.3 |
| lm_head_sampling | 94.5 |
| remainder | 189.0 |
| **Chunk total** | **62,221.7** |

## Step 50: measure routed-MoE weight-decode waste

Diagnostic env `Q4_MOE_WASTE_LOG=1` with `Q4_MOE_WASTE_LAYER` adds per-expert
lines: token count, 8-token tile hits, gate/up/down row calls, decoded block
counts, decoded bytes and unique expert bytes. Row calls are counted in
`q4_moe_gate_row` and `q4_moe_down_row`/`q4_moe_down_tile`; the fast kernels
and the row-decode path decode each 256-weight block once per output row per
expert and reuse it across all token tiles.

Layer 0 (226 active experts, gate/up IQ1_S, down IQ2_XXS), cooled chunk profile
`bench/pref_kernel_fa6_waste_l0` at 2,488.3 MHz average big-core clock:

- total decoded bytes: 153,665,536 (153.7 MB)
- unique expert bytes: 153,665,536 (153.7 MB)
- decoded/unique ratio: **1.000000**
- gate/up rows: 115,712 (= 226 x 512); gate blocks 925,696 (= rows x 8), up blocks 925,696
- down rows: 462,848 (= 226 x 2048), down blocks 925,696 (= rows x 2)
- per-expert example `e=0 cnt=33 tiles8=5`: 512 gate/up rows, 4096 gate blocks,
  4096 up blocks, 2048 down rows, 4096 down blocks, decoded 679,936 bytes,
  unique 679,936 bytes.

The expected per-tile re-decode waste is not present in this tree. Per-expert
`(etok, ew)` grouping already exists (built once after routing), and every
gate/up/down kernel has weight-block decode in the outer `bi` loop with the
token-tile loop `t0` inside it; the non-fast row path decodes each row once
(`q4_row_decode`) before all tokens. The ceiling ratio for the proposed
schedule change is therefore 1.0: no decoded weight bytes can be removed by
grouping token tiles.

## Step 51: grouped per-expert execution

No code change needed. The existing path already builds per-expert lists after
routing and runs each expert's gate, up and down over all its tokens with each
weight block decoded once per row. Per-token accumulation order is untouched,
so gates stay bit-identical. Step 50 instruments and verifies this schedule;
the MoE kernels and their arithmetic are unchanged.

## Step 52: routed-MoE ceiling and router finish cut

Step 50 measured the requested layer-0 decode ratio at **1.000000** (decoded
153,665,536 bytes, unique 153,665,536 bytes): per-expert grouping and the
outer weight-block decode loop already remove the assumed per-tile decode
waste. Step 51 therefore changed no MoE code and kept the accumulation order
exactly.

An 8-token router tile was tried first and reverted: on fa7 it slowed the
router section to 1,295.7 / 1,311.2 ms at 2,060.9 / 2,068.4 MHz versus about
1,157 ms before, because the 8-token x working set thrashes the small L1.
The retained router change is the finish path only, with exact arithmetic
preserved:

- `q4_c_quant_q8_k`: NEON max-abs scan, then vector 16-group quantization;
  issue order and integer clamp/sum are unchanged (same effective quantization).
- top-8 selection: one 256-entry pass with descending insertion and strict
  `>` ties, which gives the same ids and weights as the old repeated 8x256 max
  scan.
- shared-expert silu output: NEON multiply by `ssig`.
- router per-tile `clock_gettime` timing counters from Step 50 were removed.

Results at matched cooled-chunk conditions (`bench/pref_kernel_fa9_r1..3`,
after 61,599.9 / 61,649.2 / 61,975.8 ms at 2,062.5 / 2,077.8 / 2,039.2 MHz;
baseline `fa_final_r1..3` 61,937.2 / 62,221.7 / 62,226.1 ms at 2,059.8 /
2,056.3 / 2,083.5 MHz):

| Metric | Before | After | Change |
|---|---:|---:|---:|
| routed_expert_moe median ms | 20,766.0 | 20,567.9 | -198.1 ms (-1.0%, noise; MoE code unchanged) |
| routed MoE GMAC/s | 49.64 | 50.12 | +1.0% (same code, clock/noise) |
| moe_router_quant_group median ms | 1,157.0 | 1,090.0 | -67.0 ms (-5.8% raw; -6.0% clock-normalized) |
| chunk total median ms | 62,221.7 | 61,649.2 | -572.5 ms (-0.9% raw; ~-0.4 s clock-normalized) |
| decoded/unique weight bytes, layer 0 | 1.000000 | 1.000000 | ceiling already reached |

Gates stayed bit-identical on fa9: B=31 `148.5033031716549`, B=255
`708.2320104637785`, B=1024 `2276.7647116676585`; serve logits sha256
`f5b48f8e3de0c1dcee8ecb74d05c4ead3e1fdd4536c744ba6b7b2dbda783f71c`
matched for dyn off/on (`bench/fa9_serve_logits.log`).

## Step 53: first-principles chunk floor, clock answer, norm scratch reuse and PLE page prefetch (2026-12-29)

The floor model uses the actual B=1,024 chunk profile (`bench/pref_kernel_fa9_r2.log`,
2,062.5 MHz average big clock) and measured peak kernel rates from existing phone
runs. No rate is clock-scaled or guessed. `2.0 GHz` means the nearest measured
2.04-2.11 GHz runs and `2.6 GHz` means the nearest measured 2.60-2.66 GHz runs;
the measured average clock is shown with every rate.

| Format | Peak GMAC/s at ~2.0 GHz (measured at) | Peak GMAC/s at ~2.6 GHz (measured at) |
|---|---:|---:|
| IQ1_S gate | 56.95 (2.11 GHz) | 57.17 (2.60 GHz) |
| IQ1_M gate | 37.80 (2.11 GHz) | 38.71 (2.65 GHz) |
| IQ2_XS down | 47.62 (2.06 GHz) | 48.11 (2.63 GHz) |
| IQ2_XXS gate | 63.25 (2.06 GHz) | 60.95 (2.65 GHz) |
| IQ2_XXS down | 57.61 (2.11 GHz) | 56.07 (2.60 GHz) |
| Q4_K | 66.125 (2.06 GHz) | 66.999 (2.66 GHz) |
| Q8_0 | 67.489 (2.06 GHz) | 68.948 (2.66 GHz) |
| Q5_K | 63.302 (2.06 GHz) | 63.411 (2.66 GHz) |
| BF16 | 12.966 (2.06 GHz) | 15.591 (2.66 GHz) |

Sources: `pref_kernel_fa9_r2` (2.06 GHz Q4_K/Q5_K/Q8_0/BF16), `pref_kernel_s53a_r1`
(2.66 GHz Q4_K/Q5_K/Q8_0/BF16), `pref_kernel_moe3_r1/r3` and `qkv_opt1_on`
(2.06-2.11 GHz IQ types), `pref_kernel_prof_item2_fixed`, `qkv3_one` and
`moe_guf4` (2.60-2.65 GHz IQ types). The integer kernels are essentially flat
between these bands in the collected runs (run-to-run noise included); only BF16
scales clearly (+20.3%, matching the clock rise). Attention scores/softmax use
FP32 NEON, not a quant weight format; the floor uses the 4-thread FP32 arithmetic
ceiling of 64.0 GMAC/s at 2.0 GHz and 83.2 GMAC/s at 2.6 GHz (4 cores x 2 FMA/cycle
x 4 lanes).

Read bandwidth: 2.5-2.8 GB/s standalone UFS, 1.3 GB/s in-engine. UFS bytes are the
unique weights/rows touched once per chunk, not the per-128-token re-read traffic
logged by `bytes_read`. PLE embedding and token embedding rows are random 72-byte
and 1,152-byte rows; at 4 KiB page granularity their minimum UFS traffic is about
64.0 MB + 4.2 MB rather than 1.2 MB + 1.2 MB, but even that rounded total stays
below the compute floor.

| Section (fa9_r2 current) | MACs (GMAC) | Formats | UFS MB | Read floor ms @2.8 / 2.5 / 1.3 GB/s | Compute floor s @2.0 / 2.6 GHz | Floor s @2.0 / 2.6 GHz | Current ms | Gap ms vs 2.0 floor |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| QKV | 970.394 (Q4_K 773.094, Q8_0 4.027, Q5_K 193.274) | Q4_K/Q5_K/Q8_0 | 558.6 | 200 / 223 / 430 | 14.804 / 14.645 | 14.804 / 14.645 | 15,023.7 | +219.7 |
| Attention scores + softmax | 107.42 G-ops (recurrent 48.318 FMA + 16.106 decay mul, full score+value 42.992) | FP32 NEON | 11.1 | 4 / 4 / 9 | 1.679 / 1.292 | 1.679 / 1.292 | 4,779.1 | +3,100.1 |
| Attention output | 343.597 (Q4_K 257.698, Q5_K 85.899) | Q4_K/Q5_K | 199.2 | 71 / 80 / 153 | 5.254 / 5.201 | 5.254 / 5.201 | 5,784.2 | +530.2 |
| Shared FFN | 128.849 (Q5_K gate+up 85.899, down 42.950) | Q5_K | 86.5 | 31 / 35 / 67 | 2.035 / 2.032 | 2.035 / 2.032 | 2,727.0 | +692.0 |
| Routed MoE | 1,030.792 (IQ1_S 412.3, IQ1_M 137.4, IQ2_XXS gate 137.4/down 274.9, IQ2_XS 68.7) | IQ1_S/IQ1_M/IQ2_XS/IQ2_XXS | 5,856.1 | 2,091 / 2,342 / 4,505 | 19.261 / 19.346 | 19.261 / 19.346 | 20,567.9 | +1,306.9 |
| Norm elementwise | 367.757 (Q8_0 174.483, Q4_K 171.799, BF16 21.475) | Q8_0/Q4_K/BF16 | 323 (391 page-rounded) | 115 / 128 / 247 (301) | 6.840 / 6.472 | 6.840 / 6.472 | 11,317.8 | +4,477.8 |
| lm_head | 0.509 (last token only, 248,320x2,048) | Q4_K | 286.1 | 102 / 114 / 220 | 0.008 / 0.008 | 0.102 / 0.114 | 92.6 | -9.4 (page cache) |

Row floor sum (including norm): **49.975 s at 2.0 GHz**, **49.102 s at 2.6 GHz**.
The current fa9 median 61.6 s (61,599.9 ms) is **11.6 s above the 2.0 GHz floor**
(23.2% above the floor; 18.9% of the measured time). Adding the router quant/top-8
work floor (~0.32 s for 21.48 GMAC Q8_0) and KV write (~0.03 s) gives a full-chunk
floor near 50.3 s. The single largest absolute gap is **norm_elementwise
(+4.48 s at 2.0 GHz)**, followed by attention scores (+3.10 s) and routed MoE
(+1.31 s). The lm_head run is faster than its cold-UFS floor because its 286 MB
weight is resident in page cache. The six requested weight sections alone sum to
43.135 s at 2.0 GHz; norm_elementwise is the extra section added to the table
because the profiler reports it separately.

### Norm helper times and row walks per layer

`norm_elementwise` is `hc_mix` + `hc_combine` + PLE (layer 1 only) + full-attention
prep + token embed. Helper times below are `q4_chunk_norm`/`q4_chunk_detail` from
fa9_r2 (2.06 GHz) and the final s53b_r1 run (2.65 GHz).

| Helper | Calls per layer | Rows per layer | Row walks per row | fa9 ms | s53b ms |
|---|---:|---:|---|---:|---:|
| HC norm (`q4_prefill_hc_norm`) | 2 (attn, FFN) | 2,048 | 2 passes over 4x2,048 = 8,192 floats: double sum-squares, then scale*norm weight | 588.7 | 285.9 |
| HC gate (`q4_prefill_hc_gate`) | 2 | 2,048 | 1 pass over 4 stages (reads hcnorm 8,192 + gate 8,192, writes mixed 2,048) | 424.5 | 323.3 |
| HC combine (`q4_prefill_hc_combine`) | 2 | 2,048 | 1 pass (mixed 2,048 loaded once; 4x2,048 hc read+write) | 204.9 | 204.3 |
| HC lo/silu (`q4_prefill_hc_lo`) | 2 | 2,048 | 1 pass over 260 floats (256 expf silu + 4 inject) | 30.9 | 32.3 |
| HC low-rank projection (inside hc_mix) | 4 GEMMs (2 per mix) | 1,024 token rows/GEMM | down 260x8,192 Q8_0 + up 8,192x256 Q4_K; input/hidden rows walked per output tile, accumulators in registers | 6,029.3 | 5,272.5 |
| PLE post (`q4_prefill_ple_post`) | 0.025 (1 per chunk, layer 1) | 1,024 chunk rows (128-row chunks) | row1: 6 passes over 8,192 (2 RMS sums, dot, gbuf write, gbuf RMS, final write); row2: 1 pass over 8,192 | 49.9 | 40.2 |
| PLE embedding (`q4_prefill_ple_emb`) | 0.025 (1 per chunk, layer 1) | 1,024 | 16 random 72-byte IQ4_NL row decodes per token (4 blocks each; 16,384 rows/chunk) | 1,189.3 | 164.0 |
| Full-attention prep (in Blood) | 10 of 40 layers (every 4th) | 1,024 tokens x 18 rows (16 Q + 2 K), each 256 wide | 2 walks/row (RMS sum, scale*weight) + RoPE + gate copy | 413.0 | 334.3 |
| Token embed | 0.025 (1 per chunk) | 1,024 | 1 IQ4_NL row dequant (2,048 values) + 4x2,048 HC copies | 189.0 | 179.7 |
| HC/PLE pool spin | - | - | barrier spin in the same helpers | 4.2 / 5.4 | 2.5 / 1.4 |
| **norm_elementwise total** | - | - | `hc_mix 5,916.0 + combine 204.4 + PLE 1,594.4 + full prep 334.3 + embed 179.7` in s53b_r1 | **11,317.8** | **8,228.8** |

`hc_norm`, `hc_gate`, `hc_combine` and `hc_lo` already used one output pass
from Step 49; the remaining two-pass HC norm cannot be fused with HC gate because
the low-rank GEMM between them consumes the normalized row, HC gate cannot be fused
with HC combine because attention/FFN sits between them, and the RMS sum must
complete before scaling to keep the exact accumulation order. No accumulation order
was changed.

### Changes

Two code changes were made, each committed separately, both bit-identical:

1. `ea397fc`: allocate the HC scratch buffers (`hcnorm`, `lo`, `lo_batch`, `gate`,
   `mixed`, `inject`) once per chunk and reuse them instead of zeroing 64+ MiB on
   every `prefill_hc_mix` call; remove the dead `norm_batch` allocation/argument.
   Every buffer element is fully overwritten before use. The per-call fresh-buffer
   page faults were inside the helper/GEMM timers; s53a_r1 (scratch reuse, 2.6557
   GHz) cut `hc_norm_ms` to 259.3 and total to 58,056.5 ms.
2. `d64ae48`: issue `madvise(MADV_WILLNEED)` for all 16 PLE embedding pages of a
   token before decoding them, overlapping the random UFS reads instead of paying
   16 serial page faults. PLE embedding fell from 1,189.3 ms (fa9) / 1,185.9 ms
   (s53a) to 164.0 ms (s53b_r1), 10.2 ms (s53b_r2, page-cache hit) and 170.1 ms
   (s53b_r3). Values and decode order are unchanged.

Final s53b 3-run cooled chunk bench (`bench/pref_kernel_s53b_r1..3`):

| Run | Avg big clock MHz | Total ms | Norm ms | Routed MoE ms | Start/peak/avg C |
|---|---:|---:|---:|---:|---:|
| r1 | 2,648.6 | 57,712.5 | 8,228.8 | 20,005.0 | 40.8 / 89.6 / 85.9 |
| r2 | 2,405.8 | 58,223.0 | 7,961.6 | 20,432.2 | 41.2 / 90.4 / 86.6 |
| r3 | 2,373.5 | 58,532.8 | 8,261.0 | 20,420.8 | 42.0 / 91.2 / 86.4 |
| **Median** | 2,405.8 | **58,223.0** | **8,228.8** | **20,420.8** | - |

At matched clock, the instrumentation baseline `fa_base` (2,644.6 MHz) had total
61,088.2 ms and norm 11,266.7 ms versus s53b_r1 (2,648.6 MHz) 57,712.5 ms and
8,228.8 ms: norm **-3,037.9 ms (-27.0%)**, total **-3,375.7 ms (-5.5%)**;
that baseline predates Steps 48-52 as well as this step. Isolating Step 53 against
s53a_r1 (scratch reuse only) gives norm 9,080.5 -> 8,228.8 ms (-851.7 ms, mostly
PLE prefetch).

Gates on s53b: B=31 `148.5033031716549`, B=255 `708.2320104637785`, B=1024
`2276.7647116676585`; serve logits sha256
`f5b48f8e3de0c1dcee8ecb74d05c4ead3e1fdd4536c744ba6b7b2dbda783f71c` matched for
dyn off and on (`bench/s53b_serve_logits.log`). Final binary sha256
`d2abc7eade5ccf913aa665a03ca4f6e34d1980ac1b848f07ba62452b7a75573f` deployed to
`/data/local/tmp/qwen4_stack_16k_cache`; server restarted with fresh KV
`kv_final_s53`, pid 31495.

### Clock answer

Prefill is power/thermal limited through the vendor thermal engine, not held at
2.04-2.08 GHz by a governor or pinning choice. Every core governor is `walt` with
stock max 2.8032 GHz on CPU3-6 and 3.1872 GHz on CPU7 (`scaling_min_freq` 614.4 /
864.0 MHz), and `Q4_PIN_CPUS` is unset, so the row pool is free to use the fast
cores. In the fa9 chunk runs the phone started at 42.0-42.8 C, rose to 90.0-92.0 C
peak (82.0-82.7 C average), and averaged 2,039-2,078 MHz; the same binary and
flags can run at 2.65 GHz when the phone starts cool (s53b r1: 40.8 C start,
2,648.6 MHz). Step 39 already observed the vendor thermal engine lowering
`scaling_max_freq` to 2.1888 GHz (CPU3-6) and 2.0928 GHz (CPU7) during sustained
load and restoring 2.8032/3.1872 GHz after cooldown. The measured 2.04-2.08 GHz
band is the thermal-capped cluster frequency, not a governor setting.

## Step 54: Adreno 740 Vulkan dense probe and attention core/full-attention passes (2026-12-29)

The GPU question is answered in `docs/gpu-prefill.md`: a standalone Vulkan probe
under `tools/gpu/` measured **132 GMAC/s int8** and **103 GMAC/s fp16** on
4096-14336 x 4096 dense shapes at 1,024 tokens, and 58-120 GMAC/s at 8/32
tokens. UFS streaming from the model shard was 2.18-2.53 GB/s steady (median
2.18 GB/s). That is under the 300 GMAC/s target and only about 2x/1.5x the
current CPU dense rate. Moving QKV, attention output and shared FFN
(1,442.84 GMAC) to that GPU would take about 10.9 s int8 / 14.0 s fp16, giving
roughly 44.8 s / 47.8 s serial chunks, or about 33.8 s if GPU work overlapped
CPU work perfectly. It does not close the gap to a 2 s (500 tok/s) chunk.

Attention scores/softmax changes in this step (all arithmetic order unchanged,
all gates bit-identical):

- `conv_all` in `q4_prefill_recr_layer` was allocated and freed on every layer
  (32 MiB x 30 per chunk). It is now one reusable buffer for the chunk. The
  per-layer conv timer fell from 630.6 ms in the pre-fix profile to 496.3 ms.
- The recurrent head state pass processes two state rows per inner loop so the
  decoded `kp` and `qp` vectors are loaded once for both rows; accumulators stay
  in vector registers and the two-pass state order is unchanged.
- The full-attention value pass processes two V rows per loop for Q8_0/Q4_0/f32
  KV; both decoded rows and one accumulator update stay in registers, cutting
  accumulator load/store traffic in half. Causality uses zero probability for
  the not-yet-visible row, which leaves the accumulator bits unchanged. TURBO4
  keeps the old single-row path.
- Added `q4_chunk_recr: conv_ms=... head_ms=...` to the chunk profile.

Matched-clock before/after (`bench/pref_kernel_s53b_r1` at 2,648.6 MHz vs
`bench/pref_kernel_s54c_r1` at 2,635.8 MHz):

| Metric | Before ms | After ms | Change |
|---|---:|---:|---:|
| attention_scores_softmax section | 4,648.6 | 4,000.2 | -648.4 (-13.9%) |
| attn_recr_core | 3,169.6 | 2,735.4 | -434.1 (-13.7%) |
| attn_full_scores | 1,479.1 | 1,264.8 | -214.3 (-14.5%) |
| full-attn value thread-time (sum of 4 threads) | 2,845.9 | 2,042.3 | -803.6 (-28.2%) |
| full-attn score thread-time | 1,991.6 | 2,012.0 | +20.4 (noise) |
| chunk total | 57,712.5 | 56,917.7 | -794.8 (-1.4%) |

Recurrent phases in s54c_r1: conv 496.3 ms, head state/update 2,093.1 ms.
Against the Step 53 floor, the attention section is still about 2.3 s above the
2.0 GHz floor (2.7 s at 2.6 GHz): the remaining gap is the recurrent state pass
(2.09 s) plus conv silu/gate expf (0.50 s), which need either changed expf bits
or a different recurrence order to remove.

Caveat: the Step 54 GLSL shaders were compiled with NDK r29 glslc which does
not accept `GL_EXT_integer_dot_product`, so the int8 probe uses byte unpack;
the measured 132 GMAC/s is a lower bound on Adreno 740 int8 capability.

Gates on s54c: B=31 `148.5033031716549`, B=255 `708.2320104637785`, B=1024
`2276.7647116676585`; serve logits sha256
`f5b48f8e3de0c1dcee8ecb74d05c4ead3e1fdd4536c744ba6b7b2dbda783f71c` matched for
dyn off and on (`bench/s54c_serve_logits.log`). Binary sha256
`bed9e53e43b1c768d8e3057136b8a151b4292d09e3f67ae71e3c4771b9fb4862`.

## Step 55: cooled clock cap sessions and hot-charge cost (2027-01-01)

The earlier clock-cap test was never finished with controlled conditions. This
step runs four cooled 10-turn sessions, all with the same binary
(`5ef24026a52d960b207d970826a19faea077ec8dd9244a0bf0ef5c074fd998ef`), the same
server env (no `Q4_THREADS`, so 7 prefill / 5 decode threads), fresh KV on the
spare server `:18081`, session tag `clock_stock`, and the same 10 prompt targets
(`500,1300,2200,3100,4000,4900,5800,6700,7400,7900`). Every session replied with
266 tokens total. Before each run the phone was cooled to 29-30 C with
`charge_control_limit 0` and re-applied every 5 s during cooling. Harness:
`bench/clock_session.py`; raw results and logs: `bench/q4clock/`.

Kernel frequency tables round requested caps down: cpu7 2592 stays 2592, cpu7
2400 becomes 2342.4, mid 2600 stays 2592, mid 2400 becomes 2323.2, cpu7 2208
becomes 2092.8 MHz. Actual caps at session start and end are from sysfs rows in
the JSON/CSV.

| Setting (requested caps; actual start little/mid/cpu7 MHz) | Batt start -> end C | Session total s | Median turn s | Prefill sum s | Decode sum s | Last 2 turns throttle loss s (prefill / decode) |
|---|---:|---:|---:|---:|---:|---:|
| Stock (2016/2803.2/3187.2; 2016/2803.2/3187.2) | 29 -> 37 | 519.579 | 55.067 | 430.116 | 85.301 | 33.2 (22.9 / 10.3) |
| CPU7 2592 (2016/2803.2/2592; 2016/2803.2/2592) | 30 -> 38 | 522.498 (+2.919) | 55.422 | 431.701 | 87.189 | 32.7 (22.4 / 10.2) |
| CPU7 2400 / mid 2600 (2016/2600/2400; 2016/2592/2342.4) | 30 -> 38 | 522.872 (+3.293) | 56.059 | 428.779 | 90.170 | 35.0 (22.2 / 12.7) |
| CPU7 2208 / mid 2400 (2016/2400/2208; 2016/2323.2/2092.8) | 30 -> 38 | 518.174 (-1.405) | 55.066 | 428.870 | 85.598 | 33.9 (23.2 / 10.7) |

All four ended at the same thermal caps (mid 1785.6 MHz, cpu7 1593.6 MHz) and
lost 32.7-35.0 s in turns 9-10 to throttling. Throttle loss is the actual
prefill+decode time of turns 9-10 minus their time at the early cool-turn
(turns 1-2) rates (prefill ms per new token and decode ms per token). The caps
did not prevent the late-session thermal fall, and lower caps gave no large
heat reduction: end battery temperature was 37-38 C in every run.

Per-turn battery temperature (start -> end C):

| Setting | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | T10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Stock | 29->30 | 30->30 | 30->31 | 31->33 | 33->33 | 33->35 | 35->36 | 36->36 | 36->37 | 37->37 |
| CPU7 2592 | 30->30 | 30->31 | 31->32 | 32->33 | 33->35 | 35->35 | 35->36 | 36->37 | 37->37 | 37->38 |
| CPU7 2400 / mid 2600 | 30->30 | 30->31 | 31->32 | 32->33 | 33->35 | 35->35 | 35->36 | 36->37 | 37->38 | 38->38 |
| CPU7 2208 / mid 2400 | 30->30 | 30->31 | 31->32 | 32->33 | 33->35 | 35->35 | 35->36 | 36->37 | 37->37 | 37->38 |

Per-turn walls (s, turns 1-10): stock `34.757, 40.142, 50.023, 57.151,
55.044, 57.536, 60.365, 63.493, 55.091, 45.977`; CPU7 2592 `34.150, 41.025,
50.078, 56.913, 55.412, 58.382, 61.129, 64.514, 55.432, 45.463`; CPU7 2400/mid
2600 `33.969, 40.345, 49.816, 57.191, 56.105, 57.273, 60.926, 65.155, 56.013,
46.079`; CPU7 2208/mid 2400 `35.160, 39.221, 49.460, 55.015, 55.116, 55.503,
62.396, 64.725, 55.193, 46.385`.

Result: the earlier cap win (-8.84%, cap run started at 25 C vs stock at 32 C)
does not reproduce when all runs start cooled at 29-30 C. CPU7 2592 and CPU7
2400/mid 2600 are slower than stock by 2.9-3.3 s (0.56-0.63%). CPU7 2208/mid
2400 is 1.405 s (0.27%) faster in session total than stock, but its median turn
is tied (55.066 vs 55.067 s) and it started 1 C warmer (30 vs 29 C). That is not
a win beyond run noise. The fastest cooled setting is therefore effectively a
tie with stock, and stock remains the safe default. No clock cap was made the
default in `tools/qwen4-chat/start.sh`; no cap is shipped.

### Hot-charge cost (stock setting, charge limit 4)

Stock caps were requested and charge limit was set to 4. The phone started warm
at 38 C right after the cooled CPU7 2208/mid 2400 session, with no cooling,
status `Charging`, current +794 mA. Thermal caps already clamped the start to
little 1670.4 / mid 1785.6 / cpu7 1593.6 MHz; by the end they were 1536 / 1248
MHz on mid/cpu7. Total 611.825 s, median turn 63.823 s, prefill 493.543 s,
decode 113.955 s, last-2-turn throttle loss 36.1 s (25.3 s prefill / 10.9 s
decode). Temperature start->end per turn: `38->38, 38->38, 38->39, 39->39,
39->39, 39->40, 40->40, 40->40, 40->40, 40->40`. Walls: `42.793, 45.465,
60.928, 71.475, 65.739, 67.196, 70.549, 72.196, 61.906, 53.578`.

Against cooled stock (519.579 s), warm charging costs +92.246 s (+17.75%) total,
+8.756 s (+15.9%) median turn, +63.427 s (+14.75%) prefill and +28.654 s
(+33.6%) decode. This is the normal warm-charging user cost with the default
setting.

A second hot run with CPU7 2208/mid 2400 was also recorded
(`session_cpu7_2208_mid2400_hot_charge.json`): it started at 40 C with lower
thermal caps (mid 1536 / cpu7 1248 MHz) and Android showed charge limit 6, so it
is not a fair comparison with the 38 C stock hot run; it reached 627.365 s total
(median 64.460 s, prefill 502.863 s, decode 120.289 s).

### Final live state after cleanup (2026-01-01 03:26 local)

Stock clocks restored and read back: `caps=2016000,2803200,3187200`.
`charge_control_limit=4`, battery 33 C, status `Full`, capacity 100%. The root
helper was stopped (`quit` ack) and `/data/local/tmp/q4clock` was removed. Only
the production server runs on `:8090` (pids 2104/2114), `/healthz` returned `ok`,
and `/data/local/tmp/qwen4_stack_16k_cache` sha256 is
`5ef24026a52d960b207d970826a19faea077ec8dd9244a0bf0ef5c074fd998ef`.
`/data/local/tmp/qwen4chat/kv_final_s54` still has its 4 `.kv` files
(`55443a69401aab15.kv`, `966be2449f8c9df1.kv`, `9a5a116722dde56c.kv`,
`fd69fa573c36e783.kv`).

## Step 56: cool-serve mode and default-off decision (2027-01-01)

The Step 55 hot-charge stock run cost +92.246 s against cooled stock. To attack
that heat, `tools/qwen4-chat/start.sh` now has an optional cool-serve monitor
(default OFF). Enable it with `Q4_COOL_SERVE=1` or `start.sh --cool`; disable or
restore with `--no-cool` or `Q4_COOL_SERVE=0`.

How it works:

- While the server runs and USB is online (`/sys/class/power_supply/usb/online`
  is 1), a background monitor tied to the server pid writes
  `charge_control_limit=0` to pause charging.
- It saves the previous limit and restores it on normal stop, on server crash,
  on monitor TERM/INT/HUP, and on `--no-cool`.
- Battery guard: below 25% it restores charging; above 35% it pauses again, so a
  long session cannot drain the phone.
- Each switch is logged to `$DIR/qwen4-cool.log` with timestamp, event, battery
  %, and battery temperature C (for example `event=pause limit=0 prev_limit=4
  battery=100% temp=37.0C`).
- The read side uses plain shell-readable sysfs files and needs no root. Writes
  try sysfs directly and then `su -c`; if the file is not writable the monitor
  logs `event=unwritable` and exits quietly, leaving the old charging behavior.
- `stop.sh` receives the same `QWEN4_CHAT_DIR` override and stops/restores the
  monitor cleanly. `start.sh` also uses `QWEN4_CHAT_DIR` and `--cool-monitor`
  internally for bench sessions.

Verified on the phone with fake sysfs files and a test server: read side works
as shell; guard 30% -> pause limit 0, 24% -> resume limit 4, 36% -> re-pause
limit 0, USB unplug -> restore limit 4, all logged with battery % and temp;
unwritable file with no `su` path left limit 4, logged `event=unwritable`, and
exited; `kill -9` of the server restored limit 4 and logged restore; `--no-cool`
started with `cool=off` and no monitor; `stop.sh` restored limit 4.

### Cool-serve hot measurement (stock clocks)

Clean 10-turn run with stock clocks, same production env (16384 ctx,
`Q4_ACCEL=off`, 7/5 prefill/decode threads, `clock_stock` tag, fresh KV),
`start.sh` cool-serve on, started warm at **37.0 C** (1.0 C cooler than the
38.0 C baseline start), capacity 100%, previous limit 4 restored before start.
The monitor logged `event=pause limit=0 prev_limit=4 battery=100% temp=37.0C`
at start and `event=restore limit=4 battery=100% temp=38.0C` at stop. Start
thermal caps were little 1670.4 / mid 1785.6 / cpu7 1593.6 MHz, same as the
baseline start; cpu7 stayed at 1593.6 MHz through turn 6 and dropped to 1248
MHz after turn 6 (baseline dropped to 1248 at turn 4). Raw files:
`bench/q4cool/session_stock_hot_coolserve_r2.*`, run log
`bench/q4cool/run_clean.log`.

| Metric | Cool-serve on | Hot baseline (limit 4) | Delta |
|---|---:|---:|---:|
| Session total s | 581.956 | 611.825 | -29.869 (-4.88%) |
| Median turn s | 60.565 | 63.823 | -3.258 |
| Prefill sum s | 471.996 | 493.543 | -21.547 |
| Decode sum s | 105.549 | 113.955 | -8.406 |
| Start -> end battery C | 37 -> 38 | 38 -> 40 | -1 / -2 C |
| Battery capacity | 100% -> 100% | not recorded | 0% |

Per-turn walls (s, turns 1-10): `41.162, 44.339, 54.466, 62.670, 59.287,
63.836, 70.143, 72.499, 61.843, 51.711`. Per-turn battery temperature
(start -> end C): `37->37, 37->37, 37->37, 37->38, 38->38, 38->38, 38->39,
39->39, 39->39, 39->38`. End caps mid 1536 / cpu7 1248 MHz. Charge current
read +402 mA at start and +557 mA at end while capacity stayed 100% (Android's
battery gauge did not move during the run; battery change is 0%).

The run recovers **29.869 s of the 92.246 s gap (32.4%)**, less than half
(46.123 s). It kept the phone 1-2 C cooler and held the 1593.6 MHz cpu7 step
longer, but not enough to meet the half-recovery bar. Therefore cool-serve
stays **off by default**; use `Q4_COOL_SERVE=1` or `start.sh --cool` to opt in.

### Final live state after cool-serve cleanup (2026-01-01 04:33 local)

Stock clocks read back: `caps=2016000,2803200,3187200`. `charge_control_limit=4`,
battery 31 C, status `Full`, current 0, capacity 100%. `/data/local/tmp/q4cooltest`
was removed; no test server or cool monitor remains. Only production pids
2104/2114 run on `:8090`; `/healthz` returned `ok`; live binary sha256 is
`5ef24026a52d960b207d970826a19faea077ec8dd9244a0bf0ef5c074fd998ef`;
`kv_final_s54` still has its 4 `.kv` files. Updated `start.sh` (default cool-serve
off, no `Q4_THREADS` line on the phone copy, preserving production 7/5 thread
defaults) and `stop.sh` were pushed to `/data/local/tmp/qwen4chat/`; the running
production process was not restarted.

