# Qwen4 decode bytes, expert hot set and RAM cache plan

Date: 2026-12-26. Analysis only; no cache code was written. Sources:
`bench/hc_fast_bench_1226/last_on_r1.log`, `bench/agent_128k_batched_t4.log`
(240.01 s session: decode 89.63 s), the UD-IQ1_S tensor table in
`docs/qwen4-in-blood.md`, and the 40-block routing dump in
`tools/npu/npu-expert/dump40/` (`blk00..39.ids`, uint16, 1024 tokens x top-8).

## 1. Current 1,024-token chunk section table

One serving-equivalent `LAST` run on `Q4_THREADS=4`, phone idle, server
stopped: all four batch flags default on, `Q4_PREFILL_HC_FAST` default on,
and `Q4_PREFILL_LAST_LOGITS=1` as in the rotated bench (`last_on_r1.log`,
which is the serving path, not the 35 s PPL head artifact). Binary
`/data/local/tmp/q4_hcfast`, chunk total **107,853.918 ms** (timed
107,657.717 ms + remainder 196.200 ms).

| rank | section | ms | share |
|---:|---|---:|---:|
| 1 | attention: QKV projection | 27,772.179 | 25.75% |
| 2 | routed expert MoE | 25,799.452 | 23.92% |
| 3 | norm and elementwise ops | 22,629.130 | 20.98% |
| 4 | dense shared FFN | 13,197.269 | 12.24% |
| 5 | attention: output projection | 10,580.334 | 9.81% |

Top five cover **99,978.364 ms = 92.7%** of the chunk. The rest:
attention scores/softmax 5,377.913 ms (4.99%), MoE router/quant/group
2,156.357 ms (2.00%), remainder 196.200 ms (0.18%), lm_head/sampling
102.894 ms (0.10%), KV write 42.191 ms (0.04%). Inside `norm_elementwise`,
HC low-rank is 8,101.875 ms, HC mix 10,657.947 ms, PLE 11,073.055 ms.
Without `Q4_PREFILL_LAST_LOGITS`, the full 1,024-token PPL head adds about
35.25 s and would rank second; serving does not run that head.

## 2. Bytes read per decoded token

Scope: main model layers 0-39 only (layer 40 MTP is not run). Every dense
and attention weight matrix is streamed once per token by the per-token
matvec path. Routed experts are one top-8 selection per layer. Embedding
and PLE n-gram rows are tiny: token row 1,152 B, PLE 16 x 72 B = 1,152 B.
Full 11.52 GB PLE table is not read; only those rows. Layer-40 MTP tensors
and unused tensor rows are excluded.

| category | bytes/token | MB/token | share |
|---|---:|---:|---:|
| routed experts (8 of 256 x 40 layers) | 231,211,008 | 231.21 | 12.84% |
| dense weights (non-attention) | 781,420,800 | 781.42 | 43.40% |
| attention weights (attention/SSM/QSA) | 788,042,240 | 788.04 | 43.76% |
| **total logical weight bytes** | **1,800,674,048** | **1,800.67** | **100.00%** |

Dense includes: MoE routers 84,213,760; shared expert 86,507,520; HC
278,036,480; PLE key/value/conv/norm matrices 42,106,880; output head
286,064,640; output HC 4,489,216; plus 2,304 B of embedding/PLE rows in
main layers 0-39. Attention includes attention/SSM/QSA tensors in layers
0-39. Per-layer bytes (MB decimal; the non-block dense 290.556 MB =
output head + output HC + row reads is added at total only):

| layers | type | attention MB | dense MB | routed experts MB | layer total MB |
|---|---|---:|---:|---:|---:|
| 0,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22 (17) | recurrent, 0-23 experts | 19.145 | 11.219 | 5.439 | 35.804 |
| 1 (1) | recurrent + PLE matrices | 19.145 | 53.326 | 5.439 | 77.911 |
| 3,7,11,15,19,23 (6) | full attention, 0-23 experts | 21.368 | 11.219 | 5.439 | 38.026 |
| 24,25,26,28,29,30 (6) | recurrent, 24-31 experts | 19.145 | 11.219 | 5.833 | 36.197 |
| 27,31 (2) | full attention, 24-31 experts | 21.368 | 11.219 | 5.833 | 38.419 |
| 32,33,34,36,37,38 (6) | recurrent, 32-39 experts | 19.145 | 11.219 | 6.750 | 37.115 |
| 35,39 (2) | full attention, 32-39 experts | 21.368 | 11.219 | 6.750 | 39.337 |

Per-expert packed bytes under this GGUF: layers 0-23 679,936 B (gate/up
IQ1_S 204,800 + down IQ2_XXS 270,336 each); layers 24-31 729,088 B
(gate/up IQ1_M 229,376 + down IQ2_XXS); layers 32-39 843,776 B (gate/up
IQ2_XXS 270,336 + down IQ2_XS 303,104). Summed over one expert per layer
is 28,901,376 B; top-8 is 231,211,008 B/token.

### Decode rate and byte floor

Observed session decode: **89.63 s / 192 reply tokens = 0.4668 s/token
(2.142 tok/s)**. That is 3.857 GB/s of logical weight bytes
(1.80067 GB/token / 0.4668 s/token), which is **above** the 1.211 GB/s UFS
figure. If every logical byte came from UFS at 1.211 GB/s, the floor would
be **1.487 s/token**, 3.19x slower than observed decode. Therefore dense
and attention weights (1.569 GB/token) are not read from UFS per token;
they fit in the 3.2 GiB resident engine and its page cache (dense +
attention 1.569 GB + runtime/KV/state is within the resident set), so
their cost is RAM/compute, not flash.

Only the routed experts are too large to stay resident in full
(7.51 GB all experts). Their pure UFS byte-read floor is:
231,211,008 B / 1.211 GB/s = **190.93 ms/token** (max 5.24 tok/s).
Observed decode is 466.8 ms/token = **2.45x that expert floor**, and the
effective rate for routed expert bytes is 231.21 MB / 0.4668 s = **495 MB/s
(40.9% of the UFS figure)**. So decode is not close to a pure byte-read
floor: it is about 2.4x above the expert-only floor, and if some hot expert
pages are already in page cache the remaining exposed flash time is even
smaller. The 1.211 GB/s number is sequential O_DIRECT; random expert-sized
reads on this phone measured 0.52 GB/s at 256 KiB, so the real miss path
can be slower than 1.211 GB/s.

## 3. Routing dump: distinct experts and hot sets

Dump scope: 40 blocks x 1,024 tokens x top-8 = **327,680 route hits**.
There are 40 x 256 = 10,240 (layer, expert) weight slots. The dump touches
**8,113 distinct layer-expert slots (79.2%)**, average **202.8 per layer**
(min 164, max 238); **2,127 slots are never hit**. This is a 1,024-token
chunk proxy, not the full 8-turn session (which has more tokens and likely
touches more distinct slots).

Hot sets ranked by hit count over all 10,240 slots, with total packed
weight bytes of the slots and share of all expert reads (hit-weighted
bytes; hit share in parentheses):

| top share of slots | slots | weight bytes | GiB | share of all expert reads |
|---:|---:|---:|---:|---:|
| 5% | 512 | 371,539,968 | 0.346 | 38.00% (hits 37.66%) |
| 10% | 1,024 | 744,243,200 | 0.693 | 54.76% (hits 54.29%) |
| 20% | 2,048 | 1,476,116,480 | 1.375 | 74.79% (hits 74.53%) |
| 30% | 3,072 | 2,201,321,472 | 2.050 | 86.45% (hits 86.42%) |
| 50% | 5,120 | 3,673,997,312 | 3.422 | 96.93% (hits 96.96%) |

Total expert reads in the dump: 236,760,072,192 B (236.76 GB), average
722,534 B per hit, 231,211,008 B per token. Minimum hit count inside the
top sets: 132 / 87 / 49 / 29 / 8 hits for 5/10/20/30/50%.

## 4. RAM budget, fits and saving estimate

Phone RAM 7.13 GiB; engine resident 3.2 GiB; keep 1.0 GiB free. Available
for an expert cache = 7.13 - 3.2 - 1.0 = **2.93 GiB (3,146,063,544 B)**.
This assumes exact packed GGUF bytes, no dequantized copies, and negligible
metadata (4,390 entries would need only a few MB; per-entry headers are
tiny). The ranked hot prefixes that fit:

- top 5% / 10% / 20% / 30%: 0.346 / 0.693 / 1.375 / 2.050 GiB; all fit.
- top 30% leaves 0.880 GiB spare.
- largest ranked prefix that fits: **4,390 slots = 42.87%**, 3,145,580,544 B
  = 2.9296 GiB, covering **94.56%** of expert reads in the dump.
- top 50% needs 3.422 GiB; does not fit (over by about 0.49 GiB).

### Estimate for a RAM cache

Assumptions: (1) dense/attention weights stay in the 3.2 GiB resident set
and are unchanged; (2) cache stores packed gate/up/down bytes of hot
(layer,expert) slots; (3) every expert byte that misses goes to UFS at
1.211 GB/s (optimistic versus 0.52 GB/s random 256 KiB); (4) expert read
time is fully exposed (no overlap with compute) and compute is unchanged;
(5) routing matches the dump. Under these assumptions, a cache that covers
fraction h of expert read bytes removes at most h x 190.93 ms/token of UFS
floor:

| cache set | bytes | hit share | floor removed/token | over 192 tokens |
|---|---:|---:|---:|---:|
| top 10% | 0.693 GiB | 54.76% | 104.6 ms | 20.1 s |
| top 20% | 1.375 GiB | 74.79% | 142.8 ms | 27.4 s |
| top 30% | 2.050 GiB | 86.45% | 165.1 ms | 31.7 s |
| top 42.87% (full budget) | 2.930 GiB | 94.56% | 180.5 ms | 34.7 s |

**Central estimate: about 20-30 s off the 89.63 s decode (22-33%), with an
upper bound of about 34.7 s (39%) for the full 2.93 GiB cache.** The
central range is lower than the tables because the phone already has about
3.1 GiB MemAvailable during the session (page cache can already hold some
hot expert pages) and because expert compute overlaps some read time; an
explicit cache mostly prevents eviction and avoids random UFS misses, not
adds a new fast path. The old 1,024-entry copy cache thrashed and slowed
decode, so warm-up, copy cost and eviction must be measured, not assumed.

### Risk if real routing differs from the dump

The 1,024-token dump may not match real agent/system-prompt routing. Hot
sets are layer-specific: 2,127 of 10,240 slots had zero hits in the dump,
and a different topic or prompt can shift which experts are hot. If the
real session is flatter or different, a static dump-selected cache can
fall toward its size fraction (top 30% -> 30% hit, saving only about
57 ms/token = 11 s) or miss the new hot experts entirely. Use adaptive
LFU/LRU scoring per (layer,expert), keep cache budget below the 2.93 GiB
cap so Android/OS headroom stays intact, and measure hit rate and decode
time on real prompts before trusting the dump. A cache also competes with
the existing page cache and can displace useful pages; the earlier dense
cache test showed 1 GiB less free RAM raised expert time from 278 to
414 ms/token.

### Plan (not implemented)

1. Add an opt-in decode expert cache behind a flag, keyed by (layer,
   expert), holding exact packed gate/up/down bytes in one bounded arena
   (start with top-30% static seed from the dump, budget 2.05 GiB, below the
   2.93 GiB cap).
2. On a miss, read the three expert spans once with the existing mmap/pread
   path, serve the matvec from the cache copy, and record hit/miss bytes;
   use adaptive LFU/LRU eviction so new hot experts replace stale seed
   entries.
3. Measure one real 8-turn session on the same phone with cache off versus
   on (same fresh KV dir, same thermal protocol), report hit rate, decode
   s/token, session total and min MemAvailable; keep it only if decode
   time drops with no new OOM/eviction pressure.
4. Gate: all replies and gates bit-identical; cache must not change
   arithmetic or output.

## 5. Decode expert read path and the coalesce/prefetch experiment (2026-12-26)

### How experts are read today (default, flags off)

- The main weights are a read-only mmap of shard1: `std.sys.Fs.mmap_ro_os` in
  `blood/src/qwen4_stack.blood:2552` (shard2 at `:2564` is only the PLE table).
  Decode expert math uses direct pointer loads `w + abs_off`; there is no
  `pread`/`read` syscall, no `posix_fadvise`, no explicit `readahead`, and no
  explicit I/O thread for experts.
- In `run_ffn` (`qwen4_stack.blood:844`) the router selects top-8 expert ids
  (`:865-880`), builds 24 file offsets (`:899-921`), then calls
  `q4_expert_gate_up_iq1s/iq1m/iq2xxs_q8` (`:976-984`) and
  `q4_expert_down_iq2xxs/iq2xs_q8` (`:1006-1010`). Those C batch functions
  (`qwen4_simd.c:778` gate/up, `:819` down) distribute rows over the persistent
  row pool (`q4_parallel_rows`, `:216`, 4 threads at `Q4_THREADS=4`).
- Calls are therefore lazy mmap page faults taken inside the 4 compute threads,
  interleaved with math. Per layer there are **24 scattered spans**: 8 gate +
  8 up + 8 down, each **204.8 KiB** (layers 0-23 gate/up), **229.4 KiB**
  (24-31 gate/up), **270.3 KiB** (32-39 gate/up) or **270.3/303.1 KiB**
  (down 0-31/32-39); 960 spans and 231,211,008 B per token. The old
  `Q4_EXPERT_CACHE` is default off (`cap=0`) and copies from mmap, not file I/O.
- Layout: gate and up tensors of a layer are adjacent in the file (layer 0:
  gate 359,859,296, up 412,288,096, gap = 52,428,800 = 256 x 204,800), but
  the down tensor is in a separate file region (layer 0 down at 4,923,262,048).
  A selected expert block is contiguous; non-selected experts sit between most
  selected blocks. Sorting selected ids can only merge **adjacent ids**.

### Measured read layer: storage wait vs math

Instrumentation in `qwen4_simd.c` (`Q4_EXPERT_READ_PROFILE=1`) forces explicit
synchronous single-span `pread` into one staging buffer, times each read and
each expert batch, and prints per-token totals from `q4_eio_stats_print`. On an
8-token `Q4_THREADS=4` decode measurement the explicit reads and compute summed
to **274.4 ms/token** (wait **151.7 ms**, compute **122.6 ms**), within 0.5% of
the default mmap expert time **272.9 ms/token** in the same run pair. Against the
recorded **466.8 ms/token** session decode that is **about 152 ms/token (32.5%)
storage wait**, **about 122 ms/token (26.3%) expert math**, and the remaining
**about 193 ms/token (41%)** in dense/attention/sampling work outside the
expert matvecs.

### Coalesce flag (`Q4_EXPERT_COALESCE=1`, default off)

`q4_expert_io_read_layer` builds the 24 spans, sorts by file offset, merges only
spans that are exactly contiguous, and reads them with 4 reader threads into a
~6.75 MiB buffer; gate/up/down offsets are remapped to that buffer.

From the 40-layer routing dump (40,960 layer-token samples): **only 5.26%** of
layer bytes fall in merged requests; reads/layer-token drop from 24 to
**23.359** on average (**-2.67%**), average request size rises from 235.2 to
241.65 KiB, and the largest read in a layer averages 324.9 KiB (median 264 KiB,
max 1,056 KiB; at most 19.9% of a layer's bytes). **80.35%** of layer-tokens
have no merge at all. A whole layer (5.44-6.75 MB) cannot be one read without
reading the 50-77 MB of unselected experts between selected blocks.

### Prefetch flag (`Q4_EXPERT_PREFETCH=1`, default off)

A layer's routing is known only after that layer's router matvec; layer k+1's
router input depends on layer k's FFN output and layer k+1 attention/HC, so
layer k+1's exact selected experts do not exist yet while layer k computes.
Dump40 confirms prediction is weak: previous-token same-layer top-8 overlap is
**40.98%** (10.6-61.1% per layer), and consecutive layers in the same token
overlap only **3.04%**. Prefetching guessed next-layer experts would therefore
add more read bytes than it saves.

The implemented prefetch therefore overlaps the earliest reads that are known:
a 4-thread queue (depth 4) enqueues all 24 spans as soon as layer k routes;
Blood computes the shared expert first (moved before expert matvecs in
`run_ffn`), gate/up waits only for its 16 spans while down spans continue
loading, then gate/up math overlaps the down read; down waits before down math.
No exact layer k+1 prefetch is possible without speculative routing.

### Real 8-turn sessions, `Q4_THREADS=4`, fresh KV per run, cooled protocol

Command per arm: `LLAMA_CTX=16384 Q4_KV=q8_0 Q4_ACCEL=off Q4_THREADS=4
Q4_PREFILL_BATCH=1024`, fresh `Q4_KV_DIR`, `bench/agent_http.py --turns 8
--max-tokens 24`; phone cooled before each arm (start CPU temp 36.0-41.6 C).
Logs/CSVs: `bench/agent_128k_batched_t4_eio_*.{csv,json,log}` and
`bench/eio_*_server.log`.

| arm | start C | prefill s | decode s | total s | decode ms/tok | tok/s | total vs 242.09 s | decode vs 89.63 s | wait ms/tok (mean/median) | compute ms/tok (mean/median) | expert wall ms/tok (mean/median) | reads/tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| off (mmap) | 36.0 | 121.96 | 79.86 | 204.13 | 415.9 | 2.404 | -37.96 s | -9.77 s | ~151.7* | ~122.6* | ~272.9* | 960 |
| coalesce | 39.2 | 126.62 | 111.68 | 241.15 | 581.7 | 1.719 | -0.94 s | +22.05 s | 163.2 / 143.8 | 121.7 / 105.7 | 284.9 / 244.8 | 933-934 |
| prefetch | 41.6 | 136.96 | 86.58 | 226.45 | 450.9 | 2.218 | -15.64 s | -3.05 s | 78.0 / 78.3 | 97.2 / 96.2 | 175.2 / 174.5 | 960 |
| both | 41.6 | 136.36 | 79.22 | 218.61 | 412.6 | 2.424 | -23.48 s | -10.41 s | 63.2 / 58.9 | 86.5 / 83.9 | 149.7 / 142.2 | 933-934 |

`*` default mmap arm has no `decode_expert_io` line; the wait/compute numbers are
the separate profile-mode measurement above. `expert wall = wait + compute` in
the instrumented arms; `io_ms` in the raw logs is summed per-span worker time
(parallel workers can exceed wall) and is not a bandwidth figure. Session
thermal drift is visible: prefill rose from 121.96 s (36 C start) to 136-137 s
(41.6 C start), so absolute totals are noisy across arms. Within the same
protocol, coalesce and prefetch alone are slower than off; both is essentially
tied on decode (79.22 vs 79.86 s, -0.64 s) and worse on session total because
of the hotter start/prefill, not proven as a speedup. The flags therefore stay
**default off**.

### Gates and logits

- B=31 PASS all arms: `count=31 sum_nll=148.5033031716549` (off, coalesce,
  prefetch, both).
- B=255 PASS all arms: `count=255 sum_nll=708.2320104637785` (off, coalesce,
  prefetch, both).
- Full 1,024-token PPL PASS off and both: `count=1024
  sum_nll=2276.7647116676585 nll_per_token=2.2234030387379478
  ppl=9.23871714356183`.
- Decode 8-token logits sha256 identical for off, coalesce, prefetch, both:
  `59c0bdb36046c1ae1ca7f10780cf1040cc7701852087a76fb17c532c4e28d1d3`.
- Serve prefill logits sha256 for `What is 2+2?` (993,280 B):
  `f5b48f8e3de0c1dcee8ecb74d05c4ead3e1fdd4536c744ba6b7b2dbda783f71c`,
  identical for off and both (`bench/eio_serve_logits.log`).
- The off session row above was taken before the arithmetic-identical
  shared-expert-before-experts reorder used by prefetch; the reorder does not
  change any gated output or logits.

## 6. RAM-resident hot-expert cache (pointer hits, no per-token copy)

### Offline hot list

`tools/gen_expert_hotlist.py` reads the 40-block routing dump
(`tools/npu/npu-expert/dump40/blk00..39.ids`) and writes
`blood/src/qwen4_expert_hot.bin` (163,872 B): header plus 10,240 records
`slot u32 (layer*256+expert), rank u32, bytes u64`, sorted by dump routing hits
(descending, tie slot id ascending) to reproduce the documented prefixes:

| prefix | slots | packed bytes | GiB | dump read share | dump hit share | min hits |
|---|---:|---:|---:|---:|---:|---:|
| top 5% | 512 | 371,539,968 | 0.346 | 38.00% | 37.66% | 132 |
| top 10% | 1,024 | 744,243,200 | 0.693 | 54.76% | 54.29% | 87 |
| top 20% | 2,048 | 1,476,116,480 | 1.375 | 74.79% | 74.53% | 49 |
| top 30% | 3,072 | 2,201,321,472 | 2.050 | 86.45% | 86.42% | 29 |
| top 42.87% | 4,390 | 3,145,580,544 | 2.930 | 94.56% | 94.59% | 13 |
| top 50% | 5,120 | 3,673,997,312 | 3.422 | 96.93% | 96.96% | 8 |

The dump touches 8,113 of 10,240 slots (327,680 route hits; 236,760,072,192 B
of hit-weighted expert reads). The list is generated only from dump40, never
from a live session.

### Engine implementation

`Q4_EXPERT_RAM_MB` (default 0 = off) enables the cache. At startup, in
`qwen4_stack.blood:2600`, Blood passes 40 layers' gate/up/down tensor bases and
strides once to `q4_expert_ram_load` (`q4_simd.c:875`). The loader reads the
hot-list prefix that fits the budget, builds one arena, sorts all selected
gate/up/down spans by file offset, merges only exact contiguous spans, and
`pread`s each span once from the shard1 file into the arena (no per-token
copies). It builds an offset-to-pointer hash table for the 3 spans of every
resident slot. In decode, `q4_expert_gate_up_batch` and `q4_expert_down_batch`
look up each selected expert's absolute file offset: a hit sets the expert's
`Q4Ctx.w` directly to the arena pointer with `abs_off=0`; a miss keeps the mmap
pointer and original offset. Dense and attention paths are untouched. Hit
stats are per turn (`decode_expert_ram` line via `q4_prof_report`).

Memory guard: the loader reserves 1,280 MiB of MemAvailable before loading and
clamps an oversized request to the largest prefix that leaves that reserve; the
existing `q4_gpu.c` 2.3/2.0 GB memory guard is unchanged. On this phone, idle
MemAvailable is about 3.08-3.16 GiB, so a full 2,929 MiB request cannot load
under the 1 GiB headroom rule and is clamped (effective 1,734 MiB in the run
below).

### Live 8-turn sweep (`Q4_THREADS=4`, cooled, fresh KV, interleaved off arms)

Order: 512, off1, 1536, off2, 2929, off3; each arm cooled to <=41.5 C. Logs:
`bench/agent_128k_batched_t4_ram_*`, `bench/ram_*_server.log`,
`bench/ram_sweep_summary.json`. Storage wait is estimated from the measured
baseline 151.7 ms/token explicit-read wait times the missed byte share
(`151.7 * (1 - hit_bytes_pct/100)`); RAM hit bytes are counted directly.

| arm | start C | avg big-core MHz (cpu3-7 / cpu7) | prefill s | decode s | ms/tok | tok/s | total s | hit rate (count / bytes) | RAM bytes/tok | wait ms/tok est | min MemAvail MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| off1 | 40.8 | 2051 / 1806 | 134.32 | 88.94 | 463.2 | 2.159 | 226.29 | - | 0 | 151.7 | 2965 |
| 512 | 36.4 | 2403 / 2215 | 126.82 | 92.28 | 480.6 | 2.081 | 221.74 | 5.47% / 5.46% | 12,627,345 | 143.4 | 2488 |
| off2 | 41.6 | 1867 / 1617 | 143.01 | 95.33 | 496.5 | 2.014 | 241.63 | - | 0 | 151.7 | 3053 |
| 1536 | 41.2 | 1863 / 1637 | 144.50 | 280.86 | 1462.8 | 0.684 | 428.63 | 15.56% / 15.59% | 36,056,109 | 128.0 | 1603 |
| off3 | 42.8 | 1830 / 1539 | 144.39 | 96.02 | 500.1 | 2.000 | 243.98 | - | 0 | 151.7 | 2965 |
| 2929* | 40.8 | 1850 / 1684 | 147.15 | 333.93 | 1739.2 | 0.575 | 484.74 | 17.98% / 18.02% | 41,673,372 | 124.4 | 1311 |

`*` requested 2,929 MiB, guard-clamped to effective 1,734 MiB (2,532 slots,
1,819,181,056 B). Effective cache bytes: 512 -> 511 MiB / 737 slots /
536,420,352 B (2,058 startup reads); 1536 -> 1,535 MiB / 2,237 slots /
1,610,244,096 B (5,343 reads); 2929 -> as above (5,806 reads). Startup load
took 2.1-4.0 s. All arms kept min MemAvailable >= 1,311 MiB (> 1 GiB).

### Live hit rate vs dump prediction

| arm | slots | dump-predicted read share | live hit bytes | live hit count | difference |
|---|---:|---:|---:|---:|---:|
| 512 | 737 | 46.30% | 5.46% | 5.47% | -40.84 points |
| 1536 | 2,237 | 77.43% | 15.59% | 15.56% | -61.84 points |
| 2929 (clamped) | 2,532 | 81.05% | 18.02% | 17.98% | -63.03 points |

Live routing is much flatter/different from the 1,024-token dump: the dump's
hot prefix covers only 5-18% of the agent session's 231,211,008 B/token reads,
not 46-81%. Even with those hits, 512 decode was 92.28 s vs 88.94 s for the
adjacent (hotter, lower-clock) off1 arm: +3.34 s decode (+17.4 ms/tok), and its
session total 221.74 s was lower only because prefill ran 7.5 s faster at a
higher clock. 1536 and 2929 were far slower (decode +185.5 s / +237.9 s vs
their adjacent off arms) because the arena displaced dense/attention page cache
and caused heavy paging/swap pressure; min MemAvailable still stayed above
1 GiB but decode collapsed. Today's off arms were 226-244 s total / 88.9-96.0 s
decode (avg big clock 1,830-2,051 MHz), slower than the earlier 204.13 s /
79.86 s cooled off run (start 36 C); the 512 arm started at 36.4 C and still
did not beat off1 decode. No size is proven faster, so `Q4_EXPERT_RAM_MB` stays
**default 0**.

### Gates and logits (RAM cache)

- B=31 PASS all arms (off, 512, 1536, 2929): `sum_nll=148.5033031716549`.
- B=255 PASS all arms (off, 512, 1536, 2929): `sum_nll=708.2320104637785`.
- Full 1,024 PASS off and 1536: `sum_nll=2276.7647116676585`.
- Decode 8-token BENCH logits sha256 identical for off/512/1536/2929:
  `8164aeecae4e2ec5f516e36ff5c24f46678ee7d5cf3f02bbdfb842f39ca3fb85`
  (`bench/ram_serve_logits.log`).
- Serve prefill logits sha256 for `What is 2+2?` (993,280 B) identical for
  off/512/1536/2929:
  `f5b48f8e3de0c1dcee8ecb74d05c4ead3e1fdd4536c744ba6b7b2dbda783f71c`.
