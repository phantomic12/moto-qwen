# Qwen4 prefill breakthroughs for Motorola rtwo

Date: 2027-01-02. Scope: PC and repo only. This turn did **not** touch the
phone, adb, or production `:8090` (a 128k agent test is running there).
All phone numbers below come from existing logs in this repo, mainly
`bench/q4pick/profile_a_moe7_256.log`, `bench/q4pick/fixed_srv_moe7.log`,
`bench/q4pick/fixed_prod_r4.log`, `docs/blood-engine.md`,
`docs/qwen4-speed.md`, `docs/compute-budget.md`,
`docs/npu-prefill-throughput.md`, `docs/npu-dense.md` and
`docs/phone-boot-ai.md`.

## 1. Where the wall is now

### 1.1 Baseline

Model A production (30-31 C, 16k context, q8_0 KV):

| Prompt | Time to first token | Prefill rate |
|---|---:|---:|
| 55 tokens | 9.37 s | 5.87 tok/s |
| 466 tokens | 40.92 s | 11.39 tok/s |
| 256 tokens, serving (PPL head removed) | 24.7 s | 10.4 tok/s |
| 256 tokens, PPL profile incl. head | 29.29 s | 8.87 tok/s |
| 1,600 tokens, linear fit estimate | 128 s | 12.5 tok/s |

The 55/466 fixed prompts fit `t(N) = 5.0 + 0.077 * N` seconds. The 5 s
fixed part is paid on every prefill call, including short agent turns. The
256-token PPL profile adds the PPL-only lm_head (3.2 s); serving computes
only the last-token head (0.11 s). The 1,600-token row is an estimate from
the same fit; it has not been measured at 1,600 tokens.

### 1.2 256-token profile at 31 C (`profile_a_moe7_256.log`)

| Section | Time | Share | Notes |
|---|---:|---:|---|
| Routed MoE | 14.87 s | 50.8% | route+quant 0.69 s; generic CPU call 10.41 s (gate/up 6.57, down 3.77, hquant 0.05, acc 0.02); NPU MoE stream ~3.4-3.8 s on 11 non-generic blocks |
| Attention | 5.28 s | 18.0% | QKV 3.89 s (NPU wall 2.69 s), scores 0.95 s, out 0.43 s |
| Norm / elementwise | 5.32 s | 18.2% | hc_mix 3.73 s (lowrank 1.58 s), hc_combine 0.90 s, PLE 0.57 s |
| Head / sampling | 3.22 s | 11.0% | PPL-only; serving is 0.11 s |
| Remainder | 0.59 s | 2.0% | |

Per-type generic kernel rates at 256 tokens:

| Type | Time | GMAC/s | Bytes (logical) |
|---|---:|---:|---:|
| IQ3_S | 3,851 ms | 16.73 | 27.68 GB |
| IQ2_S | 1,654 ms | 19.47 | 10.32 GB |
| IQ4_XS | 752 ms | 45.70 | 18.25 GB |
| IQ3_XXS | 329 ms | 13.05 | 1.64 GB |
| Q6_K | 120 ms | 35.91 | 3.52 GB |
| BF16 | 313 ms | 3.47 | 2.17 GB |
| IQ2_XXS | 2,054 ms | 20.91 | 11.07 GB |
| IQ2_XS | 1,768 ms | 19.43 | 9.93 GB |
| IQ1_M | 496 ms | 8.67 | 0.94 GB |
| IQ1_S | 187 ms | 23.00 | 0.84 GB |

Dense CPU rates are already higher: Q4_K QKV 74.6 GMAC/s, Q5_K QKV
71.2 GMAC/s, attention output Q4_K 82.0 / Q5_K 73.4 GMAC/s, HC Q8_0
44.8 GMAC/s, PLE BF16 13.8 GMAC/s.

### 1.3 The wall in one paragraph

The wall is **not raw core count, UFS saturation, or heat in a 30 C short
chunk**. It is **instruction/load cost in the grid-codebook MoE kernels**
plus **two structural wastes**:

1. **Grid IQ formats run 2.3-5x slower than simple nibble formats on the
   same CPU.** IQ3_S/IQ2_S/IQ2_XXS/IQ2_XS/IQ3_XXS together account for
   ~9.7 s of the 14.9 s MoE block. IQ3_S gets 16.7 GMAC/s and IQ2_S 19.5
   GMAC/s, while IQ4_XS gets 45.7 GMAC/s and Q4_K dense gets 75 GMAC/s.
   The cost is grid lookup, sign shuffle, and reloading the activation row
   for every weight row. The 4-token sharing already shipped cut IQ3_S
   6.97 -> 3.82 s and IQ2_S 2.83 -> 1.60 s (about 1.8x), but the remaining
   loops still repeat decode and activation loads.
2. **Fixed-shape NPU dense hooks and serial engine use.** The NPU dense
   hooks load B=1024 graphs (`qkv_l0_b1024_a16`, etc.) and run them for
   every prompt. At B=256 that wastes 75% of the MACs; at B=55 it wastes
   95%. QKV NPU (`2.69 s`), attention output NPU (`0.82 s`) and shared FFN
   NPU (`0.68 s`) are 4.2 s of the 24.7 s serving chunk, and about 4 s of a
   9.2 s short prompt. The NPU MoE stream also blocks the CPU while it
   runs on 11 non-generic layers (3.4-3.8 s); the CPU does not work on
   other experts of the same layer at that time.

Layer dependency matters: attention layer L+1 needs the MoE output of
layer L. So a "CPU dense layer L+1 while NPU runs MoE layer L" pipeline
cannot work. Only **within-layer** work can overlap: experts of one MoE
call, or rows/heads of one attention call.

### 1.4 Memory, bytes and heat: what limits a 2x kernel

At B=256, about 207 of 256 experts per layer are used (`moe_npu_stream`
`blk=0 experts=207`; Step 32 gives 202-238 distinct experts per layer at
B=1024 and 40.5 tokens per hit; at B=256 that is about 10 tokens per hit,
at B=1,600 about 58). So **one 256-token prompt already touches almost the
whole 13.4 GB expert set**. With about 5 GB of page cache, much of that
comes from UFS. The current kernels run at ~1-2 GB/s effective packed
read, below UFS 4.0 capability, so they are compute/issue-bound today.
But if expert compute gets 3-4x faster, the prompt meets a **read floor of
~13-18 GB from UFS**, roughly 7-12 s at 1.5-2.5 GB/s. Any fast-format or
faster-kernel plan must overlap reads with compute and measure the real
read time.

Heat is not the cause of the 256/1,600 single-prompt wall: the profile
starts at 30-31 C and the short chunk keeps clocks. Long agent sessions
still drop ~25% after ~87 s (known), so every session win also reduces
heat exposure.

Dead ends already closed and not repeated here: Adreno GPU decode/MoE/QKV
matmuls, NPU attention head, NPU HC dense, NPU W4/2-bit payloads, QNN 2.53
OpPackage, NPU MoE stream for the generic path as currently built (3.77 s),
exact i8mm SMMLA, int4/2-bit expert payloads for NPU, expert RAM/hot
caches, clock caps as a default.

---

## 2. Candidate list (ranked for agentic use)

Ranking weighs: long multi-turn agent sessions, fresh long prompts/tool
outputs, short suffix turns with prefix reuse, and low quality risk per
unit of work. Baseline for speed rows is serving (without the PPL-only
head): 256 tokens = 24.7 s / 10.4 tok/s; 1,600 tokens = 128 s / 12.5 tok/s.
Estimates are ranges, not phone measurements unless stated.

| Rank | Candidate | 256 tok/s (x) | 1,600 tok/s (x) | Accuracy | Effort |
|---:|---|---|---|---|---|
| 1 | C1. Fast 4-bit expert repack (all grid experts to IQ4_XS/Q4_K-class) | 14-16.5 (1.4-1.6x) | 22-26 (1.8-2.1x) | Likely better; needs PPL + agent gate | 2-4 days |
| 2 | C2. NPU W8 MoE stream for all 40 blocks at high tokens/expert, CPU/NPU split at mid | 12.5-14 (1.2-1.35x) | 23-27.5 (1.8-2.2x) | W8 rel_L2 ~0.007; existing 11-block gate passes; all-40 needs gate | 4-8 days |
| 3 | C3. B=64/256 NPU dense shape buckets | 11.9 (1.14x); 55-token turn 1.7x | 12.5 (1.0x) | Same NPU quant; shape gate needed | 1-3 days |
| 4 | C4. Decode-once + 4-row activation-shared generic MoE kernel (PC proof done) | 10.8-11.2 (1.08-1.12x) | 13.9-14.5 (1.11-1.16x) | Zero, bit-exact | 1-2 days |
| 5 | C5. Long-context suffix attention over cached KV | 1.0x fresh; 32k 28-token suffix 32.9 s -> 10-14 s | 1.0x fresh | Zero if exact | 2-4 days |
| 6 | C6. Same-size pre-signed 4-weight LUT format (3.44 bpw) | 11-11.3 (1.1-1.2x) | 14.4-16.3 (1.15-1.3x) | Zero, bit-exact | 3-5 days |
| 7 | C7. Top-k expert cap (top-8 -> top-6 / top-4) | top-6 1.12x; top-4 1.27x | top-6 1.2x; top-4 1.5x | Medium-high; may break tool use | 0.5-1 day |
| 8 | C8. Partial recompute snapshots + prefix cache policy | 1.0x fresh; edit turns up to 2-5x | 1.0x fresh | Zero on append-only; exact restore | 1-2 days |
| 9 | C9. Smaller or denser alternate model | 4B dense 16-50 tok/s, 8B 8-25 tok/s | same range | High risk; much weaker agent quality | weeks |

### C1. Fast 4-bit expert repack (first pick)

**Mechanism.** Re-quantize the grid-codebook expert tensors (IQ3_S, IQ2_S,
IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_M, IQ1_S; ~9.7 s of the 14.9 s MoE block)
into a standard simple GGUF format, IQ4_XS or Q4_K. IQ4_XS already runs at
45.7 GMAC/s on the generic path (no token sharing yet); Q4_K dense runs at
75 GMAC/s. With C4-style token sharing, 60-80 GMAC/s is a reasonable range.
The kernel loses the 512-entry grid lookup, sign shuffle and per-64 scale
branch. This is **not** the closed "NPU W4/2-bit payload" dead end: it
keeps the standard CPU GGUF format and uses the phone CPU kernels already
in the tree, just with a format the hardware multiplies faster.

**Why it beats the wall.** MoE MAC work at 256 tokens is ~222 GMAC in
~14.2 s (~15.6 GMAC/s average across all types). At 50-65 GMAC/s the same
work is 3.4-4.4 s. File size grows from 13.4 GB to about 17-19 GB (+30-45%).
At B=256, ~14 GB of experts are touched; after ~5 GB of page cache, UFS
must supply ~9 GB, about 4.5-6 s at 1.5-2 GB/s. That read floor overlaps
poorly with compute but is below today's 14.9 s, so a MoE block of ~6-8 s
is realistic at 256 tokens and ~20-28 s at 1,600 tokens (reads stay ~14 GB
while tokens per expert rise 6x).

**Expected.** 256 tokens: 15.5-17.5 s, 14-16.5 tok/s (1.4-1.6x), plus
the fixed short-prompt cost also drops. 1,600 tokens: 62-72 s, 22-26 tok/s
(1.8-2.1x). This is the only single candidate that helps **all** prompt
lengths and all expert types, including short agent suffixes (it cuts the
MoE part of the 5 s fixed cost).

**Accuracy cost.** Not bit-exact. More bits per weight should improve PPL,
but re-quantization with imatrix/group scales can still move outputs. Must
pass model A B=31 (`sum_nll=139.1996292225017`), B=256 PPL
(`sum_nll=679.731818901628`), and the agent tool-call harness. Do not ship
on PPL alone.

**Effort.** 2-4 days: build a mixed IQ4_XS/Q4_K GGUF from the model A
shards (llama.cpp quantize with `--allow-requantize` or a per-tensor
repacker), use the existing IQ4_XS/Q4_K kernels, add token sharing for
IQ4_XS in `q4_moe_generic.inc`, then gate and profile on the phone.

**Smallest kill experiment.**
1. Convert only the 23 IQ3_S layers (gate/up/down) to IQ4_XS, keep the
   other types. This adds about 1-2 GB and takes one quantize run.
2. On the spare phone port, run B=31 PPL and one 256-token profile.
3. Pass: MoE `gateup_ms + down_ms` drops by at least 25% and PPL stays
   inside the gate. Kill: the slower-type time does not fall (read-bound)
   or PPL/agent gate fails.
4. If it passes, convert the remaining slow types.

### C2. NPU W8 MoE stream for long prompts, CPU/NPU split for mid lengths

**Mechanism.** The NPU W8 expert kernel runs 126.5 GMAC/s at 64 tokens per
expert and is nearly flat from B=16 to B=64 (1.0-1.1 ms for gate+up). Model
A's generic CPU grid kernels run only 16-20 GMAC/s. At B=256 the tokens
per expert are ~10, so a fixed 64-row NPU pass wastes 84% and the NPU
stream only ties the CPU (the 11 active blocks cost 3.4-3.8 s; 40 blocks
would cost ~15-17 s incl. read, against 14.9 s CPU MoE). At B=1,600 the
tokens per expert are ~58, close to the 64-row pass, while unique experts
and W8 payload bytes stay about the same (~26 GB for 40 blocks). CPU MoE
scales linearly to ~86 s; the NPU stream stays ~15-22 s (more passes for
experts above 64 tokens). For B=256-700, split the experts of each layer:
the NPU stream runs one share and the CPU generic path runs the rest at
the same time in the same layer, since experts are independent. This is
the only new work here; it does not revive the closed serial all-NPU
stream at B=719-1,024 on the IQ1_S model, where the CPU IQ1_S kernel was
fast (55.8 GMAC/s) and the NPU lost 7-8%. Model A's CPU grid kernels are
3-6x slower, so the crossover moves to lower B.

**Expected.** 256 tokens: MoE 14.9 -> ~8-11 s with a CPU/NPU split and
shared read path, chunk 18-21 s, 11.8-13.7 tok/s (1.15-1.35x). 1,600
tokens: MoE 86 -> ~15-22 s, chunk 58-65 s, 24.6-27.6 tok/s (2.0-2.2x).
This is the biggest single 1,600-token and long-tool-output win. It does
not help short agent suffixes; the NPU pass is still padded to 64.

**Accuracy cost.** The measured W8 expert rel_L2 is 0.0066-0.0071; the
existing 11-block NPU stream passes the A gates in the profile log. All 40
blocks need B=31 and B=256 gates and an agent check. W8 is already used
for NPU dense hooks, so the risk is moderate, not zero.

**Effort.** 4-8 days, high: build W8 prepared blobs for the 29 generic
blocks (about 23 GB extra on disk; existing NPU tooling), make the stream
non-blocking and add the per-layer CPU/NPU expert split, keep the reader
above ~1.9 GB/s (ring4 path), then gate.

**Smallest kill experiment.**
1. Collect `Q4_MOE_ROUTE_STATS=1` at B=1,600 on the spare port. Compute
   `passes = sum(ceil(tokens_per_expert / 64))` per layer and the total
   unique expert bytes.
2. Kill early if passes are >1.5x the distinct experts, or unique W8 bytes
   imply >25 s at 1.9 GB/s.
3. If the estimate passes, build W8 blobs for one generic block, run a
   B=1,600 profile on that block and check `exec_ms`, `pread_ms` and NLL.
4. Full 40-block gate only after a single-block speed and accuracy pass.

### C3. B=64 / B=256 NPU dense shape buckets (short-turn and suffix win)

**Mechanism.** The dense hooks are already on by default and load B=1024
contexts. Every prompt, including a 55-token agent suffix, runs the full
1024-row graph. Build smaller shape contexts (`qkv_l*_b256/b64`,
`attn_out_*`, `ffn_shx_*`) and select the smallest bucket that fits. At
B=256, QKV NPU should drop from ~2.69 s to ~0.7 s, attention out from
0.82 s to ~0.2 s, shared FFN from 0.68 s to ~0.17 s: ~3.1 s saved. At
B=55 with a B=64 bucket, ~4 s of the 9.2 s short prompt disappears. This
is the strongest cheap win for **agentic suffix turns** (Step 32 session
turns had only 36-184 new tokens) and for the first-token latency of short
prompts.

**Expected.** 256 tokens: 24.7 -> 21.6 s, 11.9 tok/s (1.14x). 55-token
prompt/turn: 9.2 -> ~5.3 s, ~10.4 tok/s (1.7x) if B=64 bucket is used.
1,600 tokens: 128 -> ~127.5 s (1.0x), because long prompts already use a
1024 chunk and a 576-token tail; a B=576/640 bucket could save ~0.4 s.

**Accuracy cost.** Same NPU fixed-point path, different batch shape. A
batch-shape change can move rounding slightly; re-run the NPU dense gate
against CPU/BF16 (the existing deploy bar is within 2% relative distance).
Low risk.

**Effort.** 1-3 days for the build scripts and bucket selection, but the
**memory risk is real**. A B=1024 QKV context is 44.2 MB; 100 dense
contexts already cost ~1-2 GB of NPU/RAM. A second bucket duplicates the
weights unless contexts share weights. Try one bucket first, measure
context size and page-cache loss. If extra RAM is too high, keep only a
B=256 QKV+attn bucket or build B=512 instead of adding many sizes.

**Smallest kill experiment.**
1. Build one `qkv_l0_b256_a16` context with the existing `tools/npu`
   scripts and run it with layer 0 at B=256.
2. Pass: `npu_ms` drops from 271 ms to roughly 70-90 ms, output matches
   the B=1024 graph within tolerance, extra RAM is under ~0.5 GB.
3. Kill: time does not scale with B, or the contexts push MemAvailable
   down enough to hurt expert page-cache hits.

### C4. Decode-once + row-blocked generic MoE kernel (PC proof built)

**Mechanism.** Two changes to `q4_moe_generic.inc` and the IQ3_S/IQ2_S NT
kernels:
1. Decode each weight row's blocks **once** into an int8 row (or a small
   row tile), then dot that decoded row against **every** token of the
   expert (avg ~10 at B=256, ~58 at B=1,600), instead of repeating decode
   per 4-token tile.
2. Tile **4 weight rows together** and loop the tokens inside the tile.
   The q8 activation is loaded once and reused by 4 rows. Today each of
   the 512 gate rows reloads the 2,048-byte activation row for every
   token; that is the largest load cost after decode.
Both keep the exact per-block integer sums and the double scale order, so
gates stay bit-exact.

**Why it beats the wall.** Decode is shared across all tokens (the last
shipped 4-token sharing gave 1.8x incl. overhead). Row tiling removes 3/4
of the activation loads. It does not change model bytes or accuracy.

**Expected.** 1.3-1.6x on IQ3_S/IQ2_S/IQ3_XXS kernels; the generic CPU
call 10.41 -> ~7.5-8.5 s at B=256, chunk 24.7 -> 22-23 s, 10.8-11.2 tok/s
(1.08-1.12x). At B=1,600 the per-expert token count is 6x higher, so
sharing is better: MoE ~86 -> ~70-75 s, chunk 128 -> 110-115 s, 13.9-14.5
tok/s (1.11-1.16x). The gain is modest on the whole chunk but **zero
accuracy risk** and it stacks with C1/C6.

**Accuracy cost.** Zero. Per-token integer and double order unchanged;
must pass B=31 gate exact and B=256 PPL exact.

**Effort.** 1-2 days: add row-tile NT kernel, call it from the generic
gate/up and down work lists, then phone A/B.

**Smallest kill experiment.** Implement one IQ3_S row-tile kernel and
measure it on one layer's real weights on the phone (or run the PC proof
below first); pass if IQ3_S/IQ2_S ms falls >=10% and gate is exact.

### C5. Long-context suffix attention over cached KV

**Mechanism.** Prefix reuse already skips ~80.5% of tokens in agent
sessions, but a 28-token suffix at 32k context still cost **32.9 s** of
prefill (plus 12.4 s prompt encode) in the documented 32k test. At 16k a
37-token follow-up was 10-11 s. Profile that suffix with
`Q4_CHUNK_PROFILE=1` and split it into: full-attention scores over the
32k KV, softmax, KV dequant, MoE/dense fixed work. If attention over
cached KV dominates, batch the suffix queries per full-attention head in
one pass over the KV, use a q8-friendly sdot/online-softmax kernel, and
avoid re-reading/dequantizing the same KV blocks for every suffix token.
This is exact math (same logits order) and targets the agentic 16k/32k
turn cost, not fresh 256/1,600 prompts.

**Expected.** Fresh 256/1,600: 1.0x. 32k 28-token suffix: 32.9 s -> 10-14 s
(2.3-3.3x on that turn) if attention dominates. 16k follow-up: 10-11 s ->
5-7 s. Session prefill (104.5 s over 8 turns at 16k in the dynamic run)
could fall by 20-40%.

**Accuracy cost.** Zero if the exact same integer/softmax order is kept;
low if online softmax changes the order (gate B=31/B=256 and 32k suffix
logits).

**Effort.** 2-4 days, after a profiling day. Existing attention code is in
`blood/src/q4_kv.c` and `qwen4_simd.c`.

**Smallest kill experiment.** On the spare port, run one 28-token suffix
on a 32k cached prefix with `Q4_CHUNK_PROFILE=1` and print the section
timers (`attn_full_scores_ms`, `attn_recr_core_ms`, `moe`, `norm`). Kill
if attention scores + softmax are not the largest part of the 32.9 s.

### C6. Same-size pre-signed 4-weight LUT format (bit-exact)

**Mechanism.** Keep IQ3_S at the same 3.44 bpw but change the offline
layout. The IQ3_S grid maps a 9-bit index to 4 signed int8 weights; the
sign bits add 4 more bits. Precompute a 8,192-entry LUT of
`grid[index] * sign4` (8,192 x 4 B = 32 KB, fits L1) and store one 13-bit
entry per 4 weights (3.25 b/w) + scales + d: identical 3.44 bpw. The
kernel becomes: unpack 13-bit indices, do 16 L1 LUT loads per 64 weights,
then the same sdot. This removes the sign shuffle and two-table combine
while keeping bytes and values exact.

**Expected.** Decode cost drops by ~30-50%; with C4's row tile, 1.1-1.3x
on IQ3_S/IQ2_S. 256 tokens: ~22-22.5 s, 11-11.3 tok/s (1.1-1.2x); 1,600
tokens: ~100-110 s, 14.5-16 tok/s (1.15-1.3x). Stacks with C4; unlike C1
it does not change model bytes or PPL.

**Accuracy cost.** Zero (bit-exact, same grid values and scales).

**Effort.** 3-5 days: offline repacker for the 35 grid layers + new NEON
kernel + 13-bit unpack. More work than C4/C1 for less gain, but no model
quality or disk-size risk.

**Smallest kill experiment.** Repack one IQ3_S layer on the PC, run the
new kernel on the phone on real rows, compare outputs bit-exact and
GMAC/s; kill if GMAC/s gain is under 10% or 13-bit unpack eats the win.

### C7. Top-k expert cap (top-8 -> top-6 / top-4)

**Mechanism.** Route fewer experts per token. MoE MACs and expert reads
fall ~25% (top-6) or ~50% (top-4) for free on the compute side. On this
model top-6 saves ~2.6 s at 256 and ~22 s at 1,600 by itself; top-4
saves ~5.2 s and ~43 s (chunk ~1.27x and ~1.5x). With C1 the MoE part is
smaller, so the gain shrinks. Prior evidence: smolmaxxing on a 35B-A3B
phone gave +16% decode at +0.7% PPL. Qwen4 A top-6/top-4 is unmeasured.

**Accuracy cost.** Medium-high. PPL rises and multi-step tool calls are
likely to break first. Must run the agent harness, not only PPL.

**Effort.** 0.5-1 day (router top-k + gate).

**Smallest kill experiment.** Add a `Q4_MOE_TOPK=6` env flag, run B=31,
B=256 PPL and the 8-turn agent harness; kill on any tool-call regression.

### C8. Partial recompute snapshots and prefix cache policy

**Mechanism.** Today a middle-of-prompt edit restarts prefill at position
0 because recurrent Gated DeltaNet state cannot be rewound. Save recurrent
state checkpoints (about 64 MiB at 32k for all layers, per the existing
cache file analysis) at stable boundaries (e.g. system prompt, turn
boundaries, every N tokens) and truncate KV to `lcp` on a partial match.
Also keep the shared system/first-turn prefix in a dedicated cache entry
and raise the 4-file cap for 16k/32k sessions. Append-only agent turns
already get this from the current prefix cache; this candidate targets
branch retries, edited prompts, and eviction.

**Expected.** Fresh 256/1,600: 1.0x. Edit near the end of a 1,000-token
prefix: saves up to ~85 s (~95% of the turn's prefill); edit-heavy or
branching sessions: up to 2-5x on affected turns. Append-only sessions:
no change beyond the cache-hit policy.

**Accuracy cost.** Zero (exact state/KV restore; verify bit-exact logits).

**Effort.** 1-2 days for cache policy and checkpoint serialization;
snapshot restore needs careful validation.

**Smallest kill experiment.** First implement dedicated prefix + larger
cache cap (a config change) and test the harness eviction case. Do
snapshots only if branch/edit turns are a real part of the workload.

### C9. Smaller or denser alternate model (not recommended)

**Mechanism.** A 4B dense Q4_K model (about 2.4 GB) would prefill at
~16-18 tok/s on CPU at 70 GMAC/s and maybe 35-50 tok/s on NPU dense
contexts; an 8B dense model is ~8-9 tok/s on CPU (worse than model A) and
needs the NPU. The cost is a large capability drop for agentic tool use;
the model would also need new engine support and contexts. Not a prefill
breakthrough for the current model; list it only as a last-resort fallback.

**Expected.** 4B dense: 16-50 tok/s at 256/1,600; 8B dense: 8-25 tok/s
depending on NPU. Accuracy: high risk; neither matches Qwen4-35B-A3B agent
quality.

**Effort.** Weeks (new model, tokenizer, engine/NPU contexts, quality
evaluation).

**Smallest kill experiment.** Run the agent harness on the alternate
model on the PC/Fedora host first; kill if tool-call success drops.

---

## 3. PC proof built this turn

File: `bench/iq3s_nt_proof.c` (new, committed with this doc). It is a
self-contained x86 AVX2 microbenchmark on synthetic IQ3_S x q8_K rows that
follows the exact block layout and arithmetic order of
`q4_extra_impl.inc` `q4_dot_iq3s_q8_row_nt`: 512 gate rows, 2,048 columns,
8 blocks per row, 110 B/block. It compares:

- **A (current-like):** 4-token tiles; decode each 64-weight group once per
  tile, as the current generic path does.
- **B (decode-once):** decode each row once to int8, then dot all tokens.
- **C (decode-once + 4-row tile):** decode 4 rows once, then loop tokens
  and share the activation load across the 4 rows.

Build and run (host PC, Windows):

```sh
cmd //c "C:\Users\Yoav\temp\blood\env.cmd clang -O3 -mavx2 bench/iq3s_nt_proof.c -o bin/iq3s_nt_proof.exe"
./bin/iq3s_nt_proof.exe
```

Measured result (single thread, one run; outputs of A, B and C are
bit-exact, max diff 0):

| Tokens/expert N | A tile4 ms | B decode1 ms (x) | C decode1+4rows ms (x) | A GMAC/s |
|---:|---:|---:|---:|---:|
| 4 | 0.663 | 0.535 (1.24x) | 0.446 (1.49x) | 6.3 |
| 14 | 1.646 | 1.120 (1.47x) | 0.981 (1.68x) | 8.9 |
| 40 | 5.193 | 2.287 (2.27x) | 2.012 (2.58x) | 8.1 |
| 58 | 8.165 | 3.188 (2.56x) | 3.073 (2.66x) | 7.4 |

Decode-only for 512 rows: 0.369 ms; one-token dot on the decoded rows:
0.050 ms; decode/dot ratio 7.3 on this x86 scalar decode. That ratio is
much larger than on the phone NEON kernel: the phone's 4-token sharing
(nt=1 -> nt=4) gave about 1.8x including overhead, which implies the NEON
decode/dot ratio is closer to ~1.5-3. Therefore:

- **B/C really are bit-exact and row-tiling really removes activation
  reloads** (the proof confirms the mechanism and arithmetic).
- The PC speedups are an **upper bound** for decode sharing on this PC;
  the expected phone gain on IQ3_S/IQ2_S is lower, about **1.3-1.6x** on
  those kernels (in line with C4's whole-chunk 1.08-1.16x estimate).
- The phone still needs a real NEON A/B; the PC run cannot measure sdot,
  dual issue, L1/L2 bandwidth, or thermal clocks.

Command to rebuild/run the proof is above; the binary is not committed.

---

## 4. Fastest path to 2x or better

There is no single low-risk 1-line change that gives 2x at both 256 and
1,600 tokens. The honest fastest paths are:

1. **Try C1 first (2-4 days).** Re-quantize the slow grid experts to
   IQ4_XS/Q4_K, add token sharing for IQ4_XS, and gate. It is the highest
   gain-to-effort, helps fresh prompts at every length and agent suffixes,
   and should reach ~1.4-1.6x at 256 and ~1.8-2.1x at 1,600 by itself.
2. **Run C3 in parallel (1-3 days) for agentic TTFT.** B=64/256 NPU dense
   buckets cut ~3-4 s from every short prompt and suffix turn; 55-token
   turns go from 9.2 s to ~5.3 s (1.7x) if memory allows one extra bucket.
3. **Run the C2 kill calculation as soon as the phone is free.** If those
   numbers hold, C2 is the 2x+ lever for 1,600-token and long-tool-output
   prompts (~2.0-2.2x), and its CPU/NPU split helps the 256-token case
   once C1 has reduced the CPU MoE cost.
4. **Add C4 (bit-exact kernel) and C5 (long-context suffix attention) as
   the safe stackable wins.** C4 costs 1-2 days and has zero accuracy
   risk; C5 is the main lever for long 16k/32k agent turns after prefix
   reuse.

Combining C1 + C3 + C4 at 256 tokens projects to about 14-15 s (17-18
tok/s, 1.7-1.8x); adding the C2 split crosses 2x. At 1,600 tokens C1
alone is close to 2x, and C2 gives a clear 2x+ if the NPU stream read
path holds.

**If only one thing is done this week:** C1.

---

## 5. Phone test plan (for after the 128k agent test ends)

Do not use `:8090` for tests. Use a spare port such as `:18081` with a
fresh KV directory, a cooled phone (start 30-32 C), and rotated A/B arms.

Common steps:

1. Build the binary on the build host with
   `bench/build_maxseq.sh 16384 <name>` (or the matching 16k build).
2. Copy it to `/data/local/tmp`, and start it on the spare port with
   `LLAMA_CTX=16384 Q4_KV=q8_0 Q4_THREADS=4 Q4_PREFILL_BATCH=1024` and a
   fresh `Q4_KV_DIR`. Keep production `:8090` untouched.
3. Gates for model A: B=31 `sum_nll=139.1996292225017`; B=256 PPL
   `sum_nll=679.731818901628`; fixed 55-token and 466-token prompts with
   matching replies; `Q4_CHUNK_PROFILE=1` for section times.
4. Run arms in rotated order (A,B,B,A) and report medians; record start
   and peak temperature and big-core clock.

Per candidate:

- **C1:** quantize the 23 IQ3_S layers (gate/up/down) to IQ4_XS into a
  new GGUF; run B=31 PPL, then a 256-token profile and fixed 55/466
  prompts on the spare port; then the agent harness. Kill if MoE time
  does not drop by >=25% or gates fail.
- **C2:** run `Q4_MOE_ROUTE_STATS=1` at B=1,600 (and B=256) to count
  distinct experts and tokens per expert. Build W8 prepared blobs for one
  generic block, run a B=1,600 profile on the spare port with
  `Q4_MOE_NPU=1` and check `exec_ms`, `pread_ms`, MoE total and NLL. Then
  all 40 blocks plus the CPU/NPU expert split.
- **C3:** build one `qkv_l0_b256_a16` dense context, run layer 0 at B=256
  on the spare port, compare `npu_ms` and output to the B=1024 context,
  and watch MemAvailable/page-cache hits. Then build B=64 and the full set.
- **C4:** build after adding the row-tile NT kernel; verify B=31 and
  B=256 gates are bit-exact; compare IQ3_S/IQ2_S ms and fixed prompts.
- **C5:** run one 28-token suffix on a 32k cached prefix with
  `Q4_CHUNK_PROFILE=1`; use the section timers to kill or confirm before
  writing the attention kernel.
- **C6:** repack one IQ3_S layer, run the new kernel on real rows and
  compare bit-exact outputs + GMAC/s.
- **C7:** `Q4_MOE_TOPK=6` / `4`; B=31, B=256 PPL and the 8-turn agent
  harness; kill on tool-call regression.
- **C8:** cache policy is testable with the agent harness (edit/branch
  turns); snapshots need code first.
- **C9:** host/Fedora agent harness before any phone work.

---

## 6. What I need from Yoav

1. **Phone time after the 128k test:** about 1-2 hours on the spare port
   for C1/C3/C2 gates and profiles, plus the 1,600-token route stats.
2. **Model A shards access and disk space** (PC or Fedora) plus approval
   to build a new ~17-19 GB mixed IQ4_XS/Q4_K GGUF for C1. This does not
   modify the production model or `:8090`.
3. **Approval and phone disk space** (about 23 GB) for W8 NPU blobs of the
   29 generic blocks if the C2 estimate passes, and space/RAM for one
   extra NPU dense bucket (C3).
4. **Quality bar decision:** are top-6/top-4 expert caps (C7) or a smaller
   model (C9) allowed at all, or must every change stay bit-exact or pass
   the agent harness?
5. **Priority for agentic use:** long fresh prompts/tool outputs (C1, C2)
   vs short suffix turns at 16k/32k (C3, C5). This decides whether C1 or
   C3+C5 is the first phone slot.

---

## 7. C1 measured build and gate result (2027-01-02)

### 7.1 Build

- Source: `C:/Users/Yoav/q4pick_tmp/phantomic-IQ2_S.gguf`
  (13,386,407,296 B, sha256
  `f75e5b28d07572b0aa3fa5634fa089add7a5c3b2d6e63e65c260b6f90548c677`) plus
  the unchanged PLE table `C:/Users/Yoav/q4pick_tmp/ngram-Q8_0.gguf`
  (21,760,490,208 B).
- Disk check: C: had 36.1 GB free (<40 GB), so the build ran on D:
  (3.2 TB free). Fedora was not used (25 GB free on `/home`, 5.3 GB on
  `/tmp`).
- Quantizer: llama.cpp fork commit `30b3543c9` copied to
  `D:/q4c1/llama.cpp`, built as `llama-quantize.exe`. Only that local copy
  got Windows no-op stubs in `ggml/src/ggml-cpu/expert-pager.c`.
- Command: `llama-quantize.exe --allow-requantize --pure --tensor-type-file
  D:/q4c1/c1_types.txt --max-buffer-size 1024 <source> <out> IQ4_XS 16`.
- Output: `D:/q4c1/phantomic12-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-exps-IQ4_XS.gguf`,
  **20,420,255,104 B (20.42 GB / 19.02 GiB)**, sha256
  `52e719515d69663eac0825d97f10b058683fb6a44bc4ddb8634ebb8af5b0effb`,
  quantize time 241.6 s.
- Tensor result: 911 tensors. All **120 routed expert tensors**
  `blk.0..39.ffn_{gate,up,down}_exps.weight` are now IQ4_XS. The other 791
  tensors (PLE, MTP `blk.40` including its 3 Q4_K experts, dense, and the
  36 existing IQ4_XS tensors) keep their source type and size; sampled
  non-target bytes are identical. Metadata is equal except
  `general.file_type 15 -> 30`. Expert bytes grow from ~10.08 GB to
  ~17.11 GB (file +7.03 GB, +52.5%).
- **Why IQ4_XS, not Q4_K:** `q4_moe_generic.inc` has the native NEON
  `q4_dot_iq4xs_q8_row` path (45.70 GMAC/s measured on A dense), already
  dispatched by the generic MoE path. Q4_K is not handled in that generic
  fast path and would fall to the scalar `q4_dequant_block_256` route.
  IQ4_XS is also smaller (4.25 vs 4.5 bpw). The old plan said "23 IQ3_S
  layers"; the real mixed source needed all 120 experts converted.
- Tooling added in `bench/`: `gguf_info_q4.py` and
  `make_c1_tensor_types.py` (the latter generated the 911-rule
  `D:/q4c1/c1_types.txt`).

### 7.2 Quality gates (PC host)

Command pattern: `qwen4_stack_win_c1.exe SHARD1 SHARD2 PPL
bench/step29_ppl_text_4k.txt OUT 31|256` with `Q4_THREADS=4 Q4_ACCEL=off
Q4_PREFILL_BATCH=1024 Q4_PROFILE=0 Q4_PPL=1 Q4_KV=q8_0`.

| Gate | Model A (phone ref) | C1 (PC host) | C1 vs A |
|---|---:|---:|---:|
| B=31 `sum_nll` | 139.1996292225017 | 148.137482651494 | **+8.9379 (+6.42%)** |
| B=31 `ppl` | 89.1491 | 118.9411 | +33.4% |
| B=256 `sum_nll` | 679.731818901628 | 734.5532029125185 | **+54.8214 (+8.07%)** |
| B=256 `ppl` | 14.2279 | 17.6255 | +23.9% |

**PPL got worse at both gates.** The file is kept as requested.

Host caveats, so the numbers are not overread:

- The repo HEAD uses native `std.simd.u8x32.maddubs` calls (commit
  `c4ed68a`), which Windows Blood 0.0.28 rejects. The gate binary used a
  local-only build copy with the `bl.compat.maddubs32` shim; that change is
  not committed.
- The committed x86 engine has a pre-existing crash on A's low-bit expert
  paths: AVX2 `q4_dot_iq2xs_q8_row` and `q4_dot_iq2xxs_q8_row` read
  `bsum16[...]` in down calls where `bsum16` is NULL (the phone NEON path
  does not use it). A host gate for A needed a local-only patch forcing the
  generic MoE path and replacing those two AVX2 down branches with the
  scalar branch. With that patch, A host gave B=31 `140.76153215258904`
  and B=256 `728.1285866093205`; C1 vs A on that same host is **+7.3760
  (+5.24%)** at B=31 and **+6.4246 (+0.88%)** at B=256. Because host A
  itself differs from phone A (+1.1% at B=31, +7.1% at B=256), the PC gate
  does not replace the phone gate.
- Likely quality cause: the source experts are already lossy 2-bit/3-bit
  weights, and requantizing them to IQ4_XS adds noise instead of recovering
  BF16 values. A direct check of `blk.0.ffn_down_exps.weight`
  (source IQ2_XS vs C1 IQ4_XS) gives cosine 0.9979 and relative L2 error
  ~6.5%. A better C1 would start from the original BF16 weights or use an
  imatrix; requantizing the IQ2_S file is not a quality win.

### 7.3 Engine switch and NEON compile check

- `blood/src/qwen4_stack.blood` now has one switch: set `Q4_MODEL_C1=1`
  (or `c1`) and the engine replaces the suffix
  `phantomic-IQ2_S.gguf` in SHARD1 with
  `phantomic12-Qwen4-35B-A3B-GSQ-RCO-IQ2_S-exps-IQ4_XS.gguf` in the same
  directory. SHARD2 (PLE table) is unchanged. Unset means model A. It
  prints `qwen4_stack: Q4_MODEL_C1=1 shard1=<path>`.
- Tested on PC: with `Q4_MODEL_C1=1` and the source-named SHARD1 argument,
  the engine selected the C1 sibling and returned the same B=31 `sum_nll`
  `148.137482651494` as the direct path. Logs:
  `bench/q4pick/gate_c1_b31_pc.log`, `gate_c1_b256_pc.log`,
  `gate_c1_b31_switch_pc.log`, `gate_a_b31_pc.log`, `gate_a_b256_pc.log`.
- Arm64 NEON compile check on Fedora (patched `blood-stage1`, NDK r27c,
  current sources): `ok: built bl.qwen4stack.main`, output
  `/home/yoav/blood/proj/bin/qwen4_stack_c1_switch`, sha256
  `d9c21cbeb21db3be245839514d4e557223f068ccaf2e5e03e97f07451f4a8204`.
  NEON timing cannot run on the x86 PC; that needs the phone. The current
  production phone binary predates this switch, so it needs an arm64
  rebuild before `Q4_MODEL_C1=1 sh start_a.sh` can work.

### 7.4 Expected phone gain now and next step

Compute side unchanged if the NEON IQ4_XS path reaches its measured
45.7 GMAC/s: ~222 GMAC MoE work is ~4.9 s vs 14.9 s today. Read side is
larger: the file is 20.42 GB vs 13.39 GB (+52.5%), and all experts are now
4.25 bpw. Expect net phone gain ~1.2-1.5x at 256 tokens and ~1.5-2.0x at
1,600 tokens if reads overlap; this must be measured, not assumed. With
both gates worse than A, **do not deploy C1 as is**. Next: either rebuild
C1 from original BF16 weights (or with an imatrix) and re-gate, or keep
this file only as the requantization data point. Phone transfer and
spare-port B=31/B=256 + 256 profile wait for Yoav's go; no adb or `:8090`
touch in this turn.
