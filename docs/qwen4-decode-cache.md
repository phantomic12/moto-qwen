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
