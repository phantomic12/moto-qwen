# Compute budget per token on rtwo (Qwen4-35B-A3B, Blood engine)

Date: 2026-12-26. Research only: this doc changes no engine code, flashes
nothing, and touches no phone data. Sources are the repo docs
(`docs/qwen4-chunk-profile.md`, `docs/qwen4-speed.md`,
`docs/qwen4-decode-cache.md`, `docs/kv-quant-research.md`,
`docs/sota-optimization.md`, `docs/ternary-models.md`, `docs/blood-engine.md`,
`docs/qwen-fit.md`, `docs/phone-boot-ai.md`, `docs/qwen4-in-blood.md`,
`docs/qwen4-quant-and-layers.md`) and the engine sources
(`blood/src/qwen4_stack.blood`, `blood/src/q4_kv.c`,
`blood/src/qwen4_simd.c`). Numbers marked **estimate** are calculated from
those facts and are not measured on rtwo.

## 0. State today and what it costs

| Item | Value | Source |
|---|---:|---|
| Prefill, one 1,024-token chunk | **91,083 ms** (median, MoE fast path on) = **7.8 tok/s**, 88.95 ms/token | `docs/qwen4-speed.md` section "Routed expert MoE prefill fast path"; old median 97,764 ms off |
| Decode | **460-500 ms/token** = **2.14-2.40 tok/s** | `docs/qwen4-decode-cache.md` (466.8 ms/token session; 415.9-500.1 ms/token across arms); `docs/qwen4-speed.md` fresh session 488.0 ms/token |
| Compute per chunk | **1.70 TMAC** (~1.44 dense + ~232 GMAC routed MoE) = **3.40 TFLOP** | stated state; 1.44 + 0.232 = 1.672 TMAC |
| MoE weight traffic per chunk | **~29 GB** expanded int8 | stated state |
| Packed MoE GGUF | **5.86 GB at 1.84 bits/weight** | stated state; 5.86 GB x 8 / 1.84 = 25.5G weights, int8 + scales ~29 GB |
| Kernel rates measured | MoE **33-56 GMAC/s**; dense **70-108 GFLOP/s** (35-54 GMAC/s) | stated state; `docs/qwen4-speed.md` per-type table 33.5-55.6 GMAC/s |
| Decode weight read | **1.80 GB/token** (dense 1.57 GB, routed experts 0.231 GB) | `docs/qwen4-decode-cache.md` |
| KV cache | automatic persistent prefix cache; `q4_0` at 128k has a known quality drop; `q8_0`/`turbo4` are the safe long-context formats | `docs/phone-boot-ai.md` sections 13-14; `docs/kv-quant-research.md` |
| 500+ tok/s prefill | needs 3.40 TFLOP / (1,024/500 s) = **1.66 TFLOP/s**; the CPU kernel peak is 0.07-0.11 TFLOP/s (dense) and 0.03-0.06 TFLOP/s (MoE) | arithmetic |

### 0.1 The arithmetic does not add up to 91 s of kernel time

Using the stated kernel rates, the matmul work alone needs:

| Part | MACs | Rate | Minimum time |
|---|---:|---:|---:|
| Dense | 1.44 TMAC = 2.88 TFLOP | 70-108 GFLOP/s | **26.7-41.1 s** |
| Routed MoE | 232 GMAC = 464 GFLOP | 33-56 GMAC/s (66-112 GFLOP/s) | **4.1-7.0 s** |
| Sum | 1.672 TMAC | - | **30.8-48.1 s** |

The measured chunk is 91.083 s. So **43-60 s (47-66%) is not the quoted
matmul kernels**: it is attention scores/softmax, norms and elementwise ops,
PLE lookup/conv/gates, HC mixing, router/quant/grouping, unpack/gather,
thread sync and thermal drift. Two consequences drive every answer below:

1. Cutting matmul MACs alone (expert count, sparsity, layer skip) is capped by
   the 30.8-48.1 s floor, not by 91 s.
2. Kernel-rate work (direct packed kernels, i8mm) and overhead removal have
   the larger headroom, and they lose no quality.
3. In the latest 91.083 s median run, routed MoE was **21,949 ms (24.1%)**
   (`docs/qwen4-speed.md`), i.e. 3-5x its 4.1-7.0 s pure-MAC floor; grouping,
   gather, token quant and expansion traffic are most of that section.

Decode is 460-500 ms/token for 1.80 GB/token = 3.6-3.9 GB/s logical read.
A measured profile (`docs/qwen4-decode-cache.md` section 5) splits it as
~152 ms/token storage wait, ~122 ms/token expert math, ~193 ms/token dense,
attention, sampling and other work.

---

## 1. Can we skip work per token?

Answer first: **most per-token skipping ideas save at most 10-25% of the work
and carry a quality risk; routing and activation sparsity are the weakest; KV
reuse (section 3) is the one skip that is already real and still has room.**
All layer-skip and sparsity numbers are estimates unless marked measured.

### 1.1 Routing predictability and expert locality

Measured repo facts:

- Previous-token same-layer top-8 overlap from dump40: **40.98%** mean
  (10.6-61.1% per layer); consecutive layers in the same token overlap only
  **3.04%** (`docs/qwen4-decode-cache.md` section 5).
- Live agent routing is much flatter than dump40: the dump's top-10/20/30%
  prefixes predicted 54.8/74.8/86.5% of expert reads, but live 8-turn hit
  bytes were only **5.46% / 15.59% / 18.02%** for 512 / 1,536 / 1,929 MiB
  caches, and caches above 512 MiB made decode collapse
  (`docs/qwen4-decode-cache.md` section 6).
- Previous-token prefetch was tested and rejected on the phone (5.80 vs 6.00
  tok/s; 0 misses saved; `docs/qwen4-35b-phone.md` line 1076).
- Prefill grouping already collapses 236.76 GB of independent expert reads to
  **5.84 GB** (40.5x) by reading each selected expert once per token group
  (`docs/blood-agent.md` line 1049).

What it could save and what it costs:

| Idea | Best-case saving | Real expected saving | Quality risk |
|---|---|---|---|
| Predict next-layer experts for prefetch | Read wait only | Negative unless prediction is correct; 3.04% cross-layer overlap says wrong guesses add reads | None, but no gain |
| Reuse last-token expert set to skip router check | 41% of expert bytes | 0: router must run anyway to know; expert bytes are 12.8% of decode read (231 MB of 1.80 GB) and 13.6% of MACs | If you skip the router, large: wrong experts change output |
| Cap experts per layer (top-8 to top-6 or top-4) | -25% / -50% of MoE MACs and expert bytes | Chunk: 58-116 GMAC saved = **1-3.5 s of 91 s** at 33-56 GMAC/s; decode: 58-116 MB/token less read, up to **~8-15%** decode if wait-bound; smolmaxxing on a 35B-A3B phone measured 4.9 -> 5.7 tok/s (+16%) at +0.7% PPL (`docs/qwen4-35b-phone.md` line 276) | **Medium-high for agent work**; raises PPL and may break multi-step tool calls first (see `docs/ternary-models.md` quality evidence). Must be measured on PPL + agent harness |
| Cache hot expert expert sets in RAM | Already tried; 0 proven size | None today (RAM cache arms slower, `docs/qwen4-decode-cache.md` section 6) | None |

Verdict: do not invest in routing prediction. The top-k cap is a cheap
experiment (one env flag and a PPL/agent gate) with a small, bounded upside.

### 1.2 Activation sparsity

Qwen4 routed experts use SiLU-gated FFN (width 512). No sparsity measurement
exists for this model in the repo, so **this is unproven**. Generic MoE
observations suggest many post-SiLU activations are small, but three facts
limit the gain here:

- The dot products are int8 SDOT over dense 32-value blocks. Skipping values
  needs irregular gather or masks and usually loses the SIMD win unless at
  least ~50% of whole blocks are zero.
- Expert width is only 512 (16 blocks of 32), so overhead per skipped block
  is large relative to the dot.
- Routed MoE is 232 GMAC (~13.6% of chunk MACs) and 21.95 s (24.1%) of the
  91 s chunk. Even a 2x MoE speedup from sparsity saves ~11 s of 91 s (12%)
  and ~10-15% of decode.

**Estimate: 0-10% chunk time, 0-10% decode; quality risk low only if a
threshold skips near-zero values and the gate passes.** First step would be a
measured histogram of post-SiLU activations per layer. Not a top priority.

### 1.3 Skipping low-importance layers

No Qwen4 layer-importance study exists. The one measured per-layer signal is
hidden-state error growth vs llama.cpp: error crosses 1e-2 at layer 4 (token
0), grows gradually, and grows faster after layer 24 (first IQ1_M experts);
no layer has an isolated jump (`docs/qwen4-quant-and-layers.md` section 2).
That says errors accumulate, not that layers can be dropped.

| Skip | Share of compute | Chunk saving (est.) | Decode saving (est.) | Risk |
|---|---:|---:|---:|---|
| 2 of 40 layers | 5% | ~4.5 s | ~23 ms/token | High for a model already verified at PPL 9.24 |
| 4 of 40 layers | 10% | ~9 s | ~46-50 ms/token | High |
| 8 of 40 layers | 20% | ~18 s | ~92-100 ms/token | Very high |

Layer skipping is not like quantization: it removes a whole nonlinear stage.
Published skip methods recover most quality on large batches or with trained
skip policies; Qwen4 has no trained skip policy, no draft, and a strict
multi-step agent quality bar. The repo's ternary evidence shows agent tool
use breaks before simple benchmarks do. **Verdict: not worth it without a
trained policy and an agent-level eval; reject for now.**

### 1.4 Early exit

There is no early-exit head in Qwen4. The model does ship an MTP layer
(`blk.40`, ~0.49 GB) that shares the embedding and output head
(`docs/qwen4-in-blood.md`; `docs/qwen4-35b-phone.md` line 449), but it is a
next-token predictor, not a confidence head.

- Expected fraction of easy tokens that can exit early on agent prompts:
  small (most prompt tokens are tool output, docs or code). Estimate 1-5%
  average tokens, worst case negative because a wrong exit changes output.
- Chunked prefill batches 1,024 tokens together; exiting individual tokens
  early breaks the batched GEMM and loses more than it saves.
- Decode is 2 tok/s; a mis-exit is a quality failure the user sees.

**Verdict: reject.** The confidence check itself costs a head matvec
(output weight is 286 MB) and cannot pay for itself at this batch size.

### 1.5 Letting the KV cache absorb repeated context

This is the one "skip work" that is already in production and large:

- In-process prefix reuse: if the new prompt starts with at least
  `cached_kv_n` cached tokens, only the suffix is prefilled
  (`blood/src/qwen4_stack.blood` lines 2456-2477; `serve_prefix` log).
- Persistent `.kv` cache: `Q4_KV_DIR` (default `$DIR/kv`), files named by
  prefix hash, up to 4 files LRU, load before prefill, save after each turn
  (`blood/src/q4_kv.c` lines 1920-2101; `docs/phone-boot-ai.md` sections
  13-14).
- Measured effect on the real 8-turn agent harness: turns 2-8 all reuse;
  sum of prompt tokens 4,912 across the 8 turns, only **959 new tokens**
  (turn 1: 108; four tool turns: 185 each = 740; three user turns: 37 each
  = 111; `bench/agent_128k_*.csv`), so **~80.5% of prompt tokens are skipped**
  by reuse.
- Persistent restore measured: 37 tokens restored in **23-37 ms** vs
  13.4-14.4 s prefill; 32,768 tokens restored in **479 ms** vs
  **8,194,202.8 ms** prefill (about 17,100x faster); same-prompt first token
  dropped from ~2 h 17 min to 45 ms prefill, and a 32,796-token follow-up
  prefills only the 28-token suffix in 32.9 s (`docs/phone-boot-ai.md`
  sections 13-14).

Details, partial recompute and caching policy are in section 3.

---

## 2. Speculative decoding with a small draft model

Baseline: **460-500 ms/token** target, 2.14-2.40 tok/s, 1.80 GB/token read,
~152 ms/token storage wait + ~122 ms/token expert math + ~193 ms/token
dense/attention/other.

### 2.1 Cost model (estimate, uses measured components)

A verify pass on `k` draft tokens computes `k` target token positions in one
weight-stream pass:

- Dense weights (1.57 GB) are read once but dense MACs scale roughly with
  `k`; dense work per token is ~193 ms, so `k` tokens cost ~`k` x 193 ms
  minus some weight-read reuse (assume 0.8x per extra token: 193 + 155(k-1)).
- Routed expert reads scale with the **union** of top-8 sets. With 40.98%
  same-layer overlap between consecutive tokens from dump40, 2 tokens read
  ~1.59x one token's experts (0.231 -> ~0.37 GB), giving ~1.59 x 152 ms =
  ~242 ms wait for `k=2`; the expert math scales linearly (2 x 122 = 244 ms).
- Target verify wall for `k+1` tokens (estimate): `k=1` (verify 2 tokens)
  ~242 + 244 + 348 = **~834 ms**; `k=3` (verify 4) ~365 + 488 + 658 =
  **~1,510 ms**.

Speedup = expected accepted tokens per verify / (verify time + draft time),
where accepted tokens = `1 + p + p^2 + ...` for per-token acceptance `p`.

| Draft tokens k | Verify time est. | Accepted tokens at p=0.5 | Tokens/s | vs 2.14 t/s |
|---:|---:|---:|---:|---:|
| 1 | ~0.83 s | 1 + 0.5 = 1.5 | 1.75 | **0.82x (slower)** |
| 3 | ~1.51 s | 1 + 0.5 + 0.25 + 0.125 = 1.875 | 1.24 | **0.58x (slower)** |
| 1, p=0.8 | ~0.83 s | 1.8 | 2.10 | ~0.98x |
| 3, p=0.8 | ~1.51 s | 2.95 | 1.95 | ~0.91x |
| 1, p=0.95 | ~0.83 s | 1.95 | 2.28 | ~1.07x |

Even at 95% acceptance, a 1-token draft is near break-even before draft cost.
**Speculative decoding is net negative on rtwo** because the target pass is
expensive (0.5 s/token) and each verify token adds dense compute and expert
reads. This matches the phone evidence: MTP was measured slower on a phone
with expert streaming (6.0-7.6 vs 8.4 tok/s; consecutive tokens share only
~25% experts) and MTP depth 1 was ~5% faster in one x86 test and slower in
another (`docs/sota-optimization.md` section 1; `docs/qwen4-35b-phone.md`
line 451).

The only draft that can win here is a **near-zero-cost draft**:

- `ngram-mod` (draftless rolling-hash n-gram pool, ~16 MB): draft cost ~0,
  acceptance high only on repeated/echoed text, code edits and reasoning
  loops; reports show 2-2.5x on repeated text and zero gain on cold prompts
  (`docs/sota-optimization.md` section 1). Try it as a flag on the agent
  harness; it is the only cheap speculative win.
- The Qwen4 PLE n-gram table as an n-gram predictor: unproven, needs offline
  analysis on real traces. Not a first move.

### 2.2 Draft model RAM and dense vs ternary

RAM budget next to the weights: phone 7.13 GiB total, engine resident
~3.2 GiB, keep 1.0 GiB free, leaving **2.93 GiB** for an expert cache/KV
(`docs/qwen4-decode-cache.md` section 4). A draft model must come out of that
headroom. A 0.4-0.8 GB Q4 model (Qwen3-0.6B/1.7B) is 14-27% of the headroom;
the 512 MiB cache arm already cost +17.4 ms/token and larger caches collapsed
decode because the arena displaced dense/attention page cache
(`docs/qwen4-decode-cache.md` section 6). So the real cost of a draft model
is often a smaller cache, not just its own bytes.

Dense vs ternary draft (estimate):

| Draft choice | Size | CPU speed (est.) | Latency per draft token | Acceptance risk |
|---|---:|---:|---:|---|
| Dense same-family Qwen3-0.6B Q4_0 | ~0.4 GB | 40-60 tok/s (`docs/qwen-fit.md` guess for 0.5B Q4) | 17-25 ms | Better: standard Q4 kernels, family match; p maybe 0.5-0.7 |
| Dense Qwen3-1.7B Q4_0 | ~1.1 GB | 14-22 tok/s | 45-70 ms | Higher acceptance, but 1.1 GB out of cache and 45-70 ms draft cost kills the break-even |
| Ternary 1.7B (Triolet Q2_0/TQ1_0 0.50-0.53 GB, Boole binary 0.29 GB) | 0.3-0.53 GB | ARM ternary kernels tie/trail i8mm Q4_0 (RegLUT 0.94-1.02x on 8 Elite; mainstream ternary kernels slower; `docs/ternary-models.md`) | 20-40 ms or worse | Lower quality than dense Q4; small ternary draft models are 1.7B class with weaker output and lower acceptance on Qwen4-style agent text |
| Qwen4 MTP layer `blk.40` | ~0.49 GB | one target-style layer, shares embeddings/head | needs target-style matvec, not cheap | Already measured slower on phones; consecutive-token expert overlap low |

**Verdict:** a dense Q4 0.6B-class draft is better than a ternary draft for
acceptance per millisecond, but the cost model still says net negative on this
phone. Do not spend RAM or kernel work on a draft model now. Test `ngram-mod`
first on the real agent harness (draft cost ~0, memory ~16 MB, no new kernel).

---

## 3. Prompt and KV reuse for agentic sessions

What exists today (measured):

| Mechanism | Behaviour | Evidence |
|---|---|---|
| In-process prefix cache | Reuse when new prompt starts with all `cached_kv_n` cached tokens; prefill starts at `cached_kv_n`; `Q4_NO_PREFIX=1` disables | `blood/src/qwen4_stack.blood` lines 2456-2477; `serve_prefix: cached=... lcp=... reuse=yes start=... np=...` |
| Persistent `.kv` cache | `Q4_KV_DIR` (default `kv`), files named FNV-1a 64 of cached token IDs, max 4 files LRU, auto load longest matching prefix, auto save after each turn | `blood/src/q4_kv.c` lines 1920-2101; `docs/phone-boot-ai.md` sections 13-14 |
| Saved state | IDs, packed KV bytes, logits, recurrent `states`/`conv`/`ple` histories; 32k cache file 332,179,584 B (316.8 MiB) | `docs/phone-boot-ai.md` section 13 |
| Restore time | 37 tokens: 23-37 ms; 32,768 tokens: 479 ms (vs 8,194 s prefill) | same |
| Fresh 8-turn session | prefill 131.37 s (959 new tokens over 8 turns), decode 93.69 s, total 228.37 s | `docs/qwen4-speed.md` latest session |

### 3.1 How much of the 91 s chunk a follow-up turn can avoid

At 1,024 new tokens per chunk, a chunk costs 91.083 s, i.e. 88.95 ms/new
token in the batched path. Small suffixes do not run at that marginal rate:
they use one 128-token token block and still stream the dense weights once,
so their cost per token is higher. Measured per-turn prefill from the same
16k batched session (`docs/qwen4-chunk-profile.md` 8-turn table):

| Turn kind | New tokens | Measured turn prefill | Share of one 91 s chunk avoided |
|---|---:|---:|---:|
| Fresh prompt (turn 1) | 108 | 18.97 s (old flags); batched session later 19-22 s | 79% less time than one 91 s chunk (no cache yet; this is the cost of 108 new tokens) |
| Tool result turn | 185 | 26.86-29.94 s | **~67-70% avoided** of a full 1,024-token chunk |
| User follow-up turn | 37 | 10.09-11.11 s | **~88-89% avoided** of a full 1,024-token chunk |

So with the current cache a typical 8-turn agent session avoids **~80.5% of
prompt tokens** (4,912 full-prompt tokens vs 959 new tokens) and the measured
prefill is **146.29 s for turns 2-8**; without reuse those turns would have
re-prefilled 4,804 prompt tokens instead of 851 new tokens (82.3% skipped).
Two caveats:

1. Attention over the existing KV grows with context. Measured chunk times
   rose from 157.6 s at start position 0 to 204.3 s at start 2048, and a
   28-token suffix at 32k context still cost **32.9 s** (1.17 s/token of
   suffix prefill; `docs/phone-boot-ai.md` section 14). At 16k context the
   suffix cost is smaller but still the dominant part of a follow-up turn.
   Prefix caching removes the repeated full prefill; it does **not** remove
   suffix prefill and does not make decode faster.
2. The 4-file cache evicts old prefixes. If an agent session returns to a
   prefix after 4 other prefixes were saved, the full prefill runs again.

### 3.2 Partial recompute when only the tail changes

Today the engine only reuses a cached prefix when the **whole** cached token
list is a prefix of the new prompt (`lcp >= cached_kv_n` in
`qwen4_stack.blood`; in `q4_kv_auto_load`, the file is accepted only if
`lcp >= h.n_tokens`). If a token changes near the middle, or a system prompt
is edited, `reuse=false` and prefill restarts at position 0. There is no
truncate-to-`lcp` path.

What truncate-to-`lcp` would need:

- KV cache: slots store positions 0..n; truncating to `lcp` is cheap.
- Recurrent state (Gated DeltaNet layers 0..39 exclude full-attention blocks
  3,7,...,39): `states`, `conv_hist`, `ple_hist` are running states, not
  per-position arrays; they cannot be rolled back without snapshots. At 32k
  the cache file has ~64.2 MiB of recurrent state (`docs/phone-boot-ai.md`),
  so keep a snapshot every N tokens (for example every 512 tokens = 64
  snapshots x ~64 MiB at 32k is too much; store checkpoints only at stable
  boundaries or compress).
- Expected saving: for a 1,000-token session that edits the last 50 tokens,
  lcp ~950 -> saves ~95% of a 91 s chunk-equivalent (~85 s) vs today's full
  rebuild. For append-only agent turns the current cache already gets this.
  The user-edit-in-the-middle case is rarer in tool loops.

### 3.3 Policies that are cheaper than partial recompute

1. **Align cache entries to append-only boundaries.** The harness already
   appends user/tool messages; the current design saves one file per full
   prompt+reply. Keep the system+first-turn prefix in a dedicated always-kept
   entry so eviction never throws away the most reused prefix.
2. **Raise the 4-file cap or namespace by session.** 4 files at 316.8 MiB
   each (32k) is 1.27 GiB; at 16k a file is smaller. Disk space is cheap
   relative to a 91 s rebuild. This is a config/code limit, not a quality
   risk.
3. **Store cache for the KV format you actually use.** `q8_0` at 16k is the
   current default; `turbo4` is the 128k format and passes the 4k phone PPL
   gate (-0.55% vs f32c), but `q4_0` at 128k is the known quality drop and
   should not be the long-context agent default.
4. **Prompt/context trimming.** Because attention grows with context
   (suffix 28 tokens = 32.9 s at 32k vs ~10-11 s at 16k for 37 tokens), long
   sessions pay more per turn even with perfect prefix reuse. Summarizing or
   trimming old tool output before prefill reduces the per-token attention
   cost; this trades context for compute directly and is your call on the
   quality/long-context goal.

**Verdict:** prefix reuse is already the highest-leverage skip in the kit.
The next gains are cache policy (eviction, boundaries) and speed of attention
over cached KV; partial tail recompute is only worth it if middle-of-prompt
edits become a real agent pattern. The 91 s full chunk is avoided on every
append-only follow-up today.

---

## 4. Quantization and format

### 4.1 Can we read the 1.84-bit packed GGUF weights directly?

Today: packed MoE is **5.86 GB** (1.84 bits/weight) but the chunk path reads
**~29 GB** of expanded int8 weights (~5x). The question is whether 29 GB of
int8 expansion traffic can be replaced by direct packed reads.

Facts:

- MoE section is 21.95 s of the 91.083 s chunk in the latest median run.
  29 GB / 21.95 s = **1.32 GB/s**, far below the phone's measured RAM read
  (1 thread 16.88 GB/s, 4 threads 18.38 GB/s, warm page cache;
  `docs/qwen4-speed.md`), so the expanded path is **not bandwidth-bound** at
  the memory level. The time is kernel instruction rate plus grouping,
  gather, quant and unpack.
- 232 GMAC at 33-56 GMAC/s is **4.1-7.0 s**; the measured 21.95 s section
  means ~15-18 s is non-pure-MAC work inside the MoE section (grouping,
  gather/offset math, hidden quantization, packing, accumulation, and any
  expansion traffic). That gap is the real target.
- Direct packed MoE kernels already exist for prefill and were measured in
  `docs/qwen4-speed.md` (latest commit): IQ1_S gate+up **52.31 GMAC/s**,
  IQ2_XXS gate+up **55.62**, IQ2_XXS down **52.68**, IQ1_M gate+up
  33.47 (old path), IQ2_XS down 42.59 (old path). That is at or above the
  stated 33-56 GMAC/s range, without an int8 expansion. For decode the
  engine already uses packed mmap lookups (residual hot caches stay off by
  default; `docs/qwen4-decode-cache.md`).

What direct packed reading replaces and what it takes:

- Removes the ~29 GB expanded-int8 materialization/traffic and frees its RAM
  footprint (29 GB cannot be resident; it is streamed or rebuilt; either way
  packed-only removes a factor of ~5 in bytes touched).
- Kernel work needed per type (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS):
  1. Decode the grid/codebook and scale/sign bits straight into NEON
     registers (already done for the four types in the prefill fast path).
  2. Tile tokens (4-token gate+up fused, 8-token row-wide down are the
     measured best shapes; 8/16-token gate+up spilled or slowed,
     `docs/qwen4-speed.md`).
  3. Keep codebooks (IQ1_S 2,048-entry grid; IQ2 tables) in L1 and avoid
     per-block scalar address math (the profile in `docs/blood-agent.md`
     line 738 shows grid lookup and index/address math are 56-77% of cycles,
     not the `sdot` itself).
  4. Make IQ1_M/IQ2_XS fast (they are still on the old path and are the
     slowest: 33.5 and 42.6 GMAC/s vs 52-56 for IQ1_S/IQ2_XXS).
  5. Keep q8 activation quantization shared across gate+up and across rows.
- Quality: direct packed decode is bit-identical to the packed weights by
  construction; the existing gates in `docs/qwen4-speed.md` (B=31, B=255,
  full 1,024, serve logits) matched bit-for-bit for the fast paths, so this
  is a **zero-quality-risk** change if the reduction order is kept.

**Estimate of gain:** removing the expansion traffic and its share of the
MoE section could save some of the 15-18 s non-MAC gap. If expansion is even
a quarter of the MoE section, that is ~5 s of 91 s (5%); if most of the gap
is kernel overhead, the gain is small. It is the highest-confidence format
change because the direct kernels already prove the rate and the gates are
bit-exact. **Measure the expansion share first**, then finish the remaining
type kernels (IQ1_M, IQ2_XS) so the default path never expands.

### 4.2 Does ternary int4 at 4.03 bits/weight cut total compute?

**No.** Reasons, with numbers:

- MAC count is unchanged: every weight is still multiplied by an activation.
  Ternary does not skip zero weights unless a kernel explicitly sparsifies
  them, and int4/2-bit weights in `{-1,0,+1}` still occupy a SIMD lane.
- Bytes go **up**: 25.5G weights at 4.03 bits/weight = **12.8 GB** vs
  5.86 GB at 1.84 bits (2.19x more). Per chunk that is ~64 GB instead of
  29 GB if expanded, or 12.8 GB packed instead of 5.86 GB; per decode token
  expert bytes go from 231 MB to ~500 MB (worse read wait, and decode is
  already 32% wait-bound).
- Kernel rate could go up: int4 fits SDOT/i8mm with simpler unpack than
  IQ1_S codebook lookup (no 2,048-entry grid), so a ternary/int4 kernel may
  reach higher GMAC/s than 52-56. That changes the 4.1-7.0 s MoE floor, which
  is already a small share of 91 s; it cannot cut dense compute at all, and
  the dense weights (Q4_K/Q5_K/BF16) are not ternary.
- Quality: Qwen4 post-training ternary is much worse. MonkeyPuzzle Qwen4
  35B PTQ1.0: WikiText-2 PPL **9.32 vs UD-IQ2_XS 6.69**, "multi-step
  reasoning is the weak spot"; Qwen3.6 35B ternary experts failed 4/4 agent
  fix-the-failing-test runs (`docs/ternary-models.md`). Qwen4 ternary is also
  not smaller than UD-IQ1_S (21.13 GB vs 21.27 GB total with engram).

**Verdict: reject ternary int4 for compute reduction.** It is a memory-format
trade that costs bytes and quality, not a compute cut. If a trained-ternary
Qwen4-class model appears with good agent quality and a posix fast kernel, it
would still only help kernel rate, not MAC count.

### 4.3 Other format notes

- `q8_0`/`turbo4` KV at 128k is the quality-safe path; `q4_0` at 128k has a
  known drop and should not be used for long agent sessions. KV format
  affects memory and a few percent of decode (turbo4 V dequant WHT costs
  ~5% decode; host bench shows WHT is 75% of turbo4 dequant;
  `docs/kv-quant-research.md`). KV compute is not the main per-token cost.
- Expanded dense weights are Q4_K/Q5_K/Q8_0/BF16 and already run at
  70-108 GFLOP/s; no smaller format exists for Qwen4 without quality loss
  (`docs/sota-optimization.md` section 4).

---

## 5. Anything else that lowers compute per token

Ranked by expected gain per unit of work, with honest status:

| # | Item | Expected gain | Quality risk | Effort / status |
|---:|---|---|---|---|
| 1 | **Thermal and clock management** | Measured phone session: big cores drop from 2.880 to 2.165 GHz (1.33x slowdown) after ~87 s and stay capped; ~60-65 s lost of a 259 s session (~25%). On a 91 s chunk, keeping clocks cool could save ~20 s (22%) | None | No code: cool start, charging/thermal headroom, shorter chunks with pauses, duty cycling. Measured in `docs/qwen4-chunk-profile.md` thermal log |
| 2 | **Remove the non-matmul gap in the chunk** | 43-60 s of 91 s is not the quoted matmul kernels. Biggest measured parts: attention scores/softmax, HC norm/gate/mix, PLE lookup/norm/conv/gates, router/quant/grouping, quantization | None if bit-exact | Profile and optimize the top non-matmul sections (see `docs/qwen4-chunk-profile.md` section tables); some are already batched |
| 3 | **i8mm (SMMLA) for int8 matmuls** | SM8550 big cores support i8mm and the Android build already uses `-march=armv8.7a+fp16+dotprod+i8mm`. Current kernels use SDOT (16 MAC/instr); SMMLA does 8x8x8 blocks per instruction. **Estimate 1.5-2x on integer matmul portions**, using the 30.8-48.1 s kernel floor that is ~1.5-2x chunk rate, not 3x | None if int32 accumulation and same order; verify gates | Medium-high kernel work: new `q4_matvec_batch_*` inner loops for Q4_K/Q5_K/Q8_0 and IQ types. Unproven on rtwo but the biggest compute-per-token kernel lever |
| 4 | **Finish direct packed MoE kernels, drop expansion** | Removes 29 GB expansion traffic; existing direct kernels already hit 52-56 GMAC/s. Estimate 0-8 s of 91 s depending on expansion share (section 4.1) | None (bit-exact gates) | Medium: IQ1_M/IQ2_XS still on old path; measure expansion share first |
| 5 | **Prefix cache policy and attention at long context** | Already avoids ~80.5% of prompt tokens in 8-turn sessions. Cache eviction and long-context suffix attention (32.9 s for 28 tokens at 32k) are what remain | Low (cache policy); context trimming trades quality | Low-medium; see section 3 |
| 6 | **`ngram-mod` draftless decoding** | 0 on cold prompts; up to 2-2.5x on repeated/echoed text, code edits, reasoning loops | None (output-identical verification) | Low; test as a flag on the agent harness |
| 7 | **Thread/phase tuning** | 4 threads is best on phone; 8 threads slow (3.1 cores active, `docs/qwen4-speed.md`). Try big-core pinning, `-tb` for prefill, `--poll`; measured thermal drift is larger than most micro-gains | None | Low; A/B on the phone in a quiet harness |
| 8 | **Top-k expert cap (top-8 -> top-6/4)** | 1-3.5 s/chunk and up to ~8-15% decode if wait-bound; smolmaxxing +16% on a 35B-A3B phone at +0.7% PPL | Medium-high for agent tool use | Low code (router top-k), needs PPL + agent gate |
| 9 | **GPU/NPU offload** | No proven Qwen4 path on v73/Adreno 740; Qwen3-1.7B NPU works, Qwen4 IQ1_S not supported; GPU decode loses to CPU on SM8550; GPU prefill only after kernel tuning | N/A | High / not available today (`docs/sota-optimization.md` sections 5-6) |
| 10 | **Speculative decoding / draft model** | Negative at 2 t/s decode unless acceptance ~95%+ and draft ~free (section 2) | Needs verification; adds RAM pressure | Reject now |
| 11 | **Activation sparsity, layer skip, early exit** | 0-10% chunk and decode at best; unproven on Qwen4; high agent quality risk | High | Reject until measured/trained |
| 12 | **Ternary int4** | Does not cut MACs; +2.2x weight bytes; large quality drop | Large | Reject (section 4.2) |

### 5.1 What an "intelligence-preserving" budget looks like

With zero quality risk, the realistic combined plan is:

1. **Thermal headroom first (~20 s of 91 s chunk, ~25% of long session
   wall time).** Free; needs no code.
2. **i8mm kernels + direct packed MoE (zero-quality-risk kernel work).**
   Estimate 1.5-2x on the 31-48 s kernel floor, i.e. 91 s -> roughly 65-75 s
   chunk, and faster decode on dense expert matvecs. All gates must stay
   bit-exact.
3. **Prefix cache policy (already ~80.5% skip) plus long-context attention
   work.** Makes follow-up turns cheap without touching quality.
4. **Cheap experiments to measure, not assume:** `ngram-mod` on the agent
   harness; top-6/4 expert cap with an agent-quality gate; non-matmul section
   profiling.
5. **Do not do:** draft models, layer skip, early exit, activation sparsity
   hacks, ternary int4, q4_0 KV at 128k.

The 500+ tok/s prefill target (1.66 TFLOP/s) is out of reach on this CPU
under every option here: even ideal int8 kernel peak is ~0.1-0.2 TFLOP/s per
the measured rates, and i8mm at 1.5-2x still leaves a 5-10x gap. Lowering
compute per token can make prefill and long sessions much cheaper and can
reach ~10-15 tok/s prefill and ~3-4 tok/s decode with kernel work, but not
500 tok/s on the CPU. That would need the NPU/GPU path, which does not exist
for Qwen4 on this phone today.

---

## 6. What I wrote and what is Yoav's decision

I wrote this one new file, `docs/compute-budget.md`, and committed only it.
I did not edit engine code, flash, wipe, or touch the phone, and I did not
commit the existing uncommitted engine changes in the working tree.

Decisions for Yoav:

1. **Quality bar for shortcuts.** Do we allow any PPL or agent-task risk
   (top-k expert cap, context trimming, ternary) or keep the current
   bit-exact bar? The doc assumes bit-exact for kernel work and flags the
   rest as your call.
2. **Priority between zero-risk kernel work (i8mm, direct packed MoE) and
   cache policy.** Both preserve quality; i8mm is bigger expected gain but
   real kernel work, cache policy is small code.
3. **Whether middle-of-prompt edits matter enough for partial recompute**
   (needs recurrent-state snapshots, ~64 MiB at 32k per snapshot) or whether
   append-only prefix caching plus a larger cache cap is enough.
4. **`ngram-mod` adoption** on the agent server: cheap flag, only helps
   repetitive agent output, needs a real 8-turn A/B.
5. **Long-context KV default** for agent sessions: keep `q8_0` at 16k or
   move the default to `turbo4` at 32k/128k; never `q4_0` at 128k given the
   known quality drop.
