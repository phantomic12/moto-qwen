# Tarkh engine (RubenTorney) study

Date: 2026-12-22. Scope: PC and Fedora only. The phone was not touched.

Sources: GitHub repo `https://github.com/RubenTorney/tarkh` (cloned at
`/home/yoav/Projects/tarkh-src` on Fedora, shallow, 124 MB), docs in that repo
(`README.md`, `docs/TARKH-FORMAT.md`, `docs/FAQ.md`, `benchmarks/README.md`),
code in `quanta_core/`, and the Hugging Face model repos under `RTorney/`.
Reported phone numbers (S24 Ultra, Pi 5) are the project's own numbers. They
were not independently reproduced here. The only numbers I measured are the
Fedora host sanity run in section 3.

## 1. What the model file holds

The `.tarkh` file is a single container `TARKH001`:

```
[ 8 B ] magic "TARKH001"
[ 8 B ] uint64 little-endian JSON header length H
[ H B ] JSON manifest
[ pad ] 64-byte aligned weight payloads
```

For Qwen4-35B-A3B v2 the JSON header is 8,088,048 bytes and lists 22,175
tensors with shape, code, offset and byte size. It also embeds
`config.json`, tokenizer files and a `recipe`. The manifest has no
`zipf_heat_order` key in this Qwen4 v2 file (the code supports one if present).
Packed payloads start 64-byte aligned. No code runs from the file.

Weights are not GGUF quants. Every tensor has a role-specific code:

- Routed experts: `tvq2` = 2.0 bits per weight. The codebook is 32 int8
  entries. A matrix is packed as `[N/4][K/64][4 rows x 16 B]` strips, plus
  per-row fp16 scale and a shared input rotation/sign/permutation. One code
  lookup gives 2 int8 weights, so the CPU kernels use NEON `vqtbl1q_s8` +
  `vdotq_s32`/`i8mm`, or x86 `vpshufb` + AVX2 integer dot products, and Vulkan
  DP4A on Adreno.
- Attention is `tvq2p5` (2.5 bpw), LM head `tvq3` (3 bpw), embeddings int8 rows,
  routers/norms fp32 or bf16. The whole recipe is `role_codes: attn tvq2p5,
  default tvq2, head tvq3`, with PV-tuning calibration in the builder.

For Qwen4 layer 0 routed experts, expert 0 is:
- `gate_up` [1024, 2048], 524,288 B packed + 32 B codebook + 2,048 B scales =
  526,368 B;
- `down` [2048, 512], 262,144 B packed + 32 B codebook + 4,096 B scales =
  266,272 B;
- the two are adjacent in the file: **792,704 B contiguous per expert**
  (773 KiB), 256 experts x 40 layers. The per-layer input sign/permutation
  tables sit just before expert 0 and are shared, not per expert.

Model files and sizes (Hugging Face `RTorney/...`):
- Qwen4-35B-A3B v2: `Qwen4-35B-A3B-Tarkh-v2.tarkh`, 9,438,519,104 B
  (8.79 GiB), 2.15 bpw, 0% expert pruning, exact full vocabulary; plus sidecar
  `qwen4_ple.tarkh` (5.07 GiB per-layer embeddings, streamed with `pread`).
  v2.1 tiers: M-Compact 7.96 GiB, L 11.33 GiB, XL 14.84 GiB.
- MiniCPM5-15B-A2.5B v2-S: 3,927,350,144 B (3.66 GiB); v2 4.04 GiB (the
  6-8 GB phone tier); v2 L 5.65 GiB.
- Nanbeige4.3-3B v2: 1,770,403,840 B (1.65 GiB), sha256
  `48b77df364a4b51d96610a90f710fe0046c1fc4342dcbfd6c7db5ab44e60ee51`.
- Inkling-2-Mini v2: 6.63 GiB; plus a 0.14-0.21 GiB DFlash-2/EAGLE-3 drafter.

## 2. How the engine runs it

### 2.1 Hot experts in RAM (`quanta_core/quanta_expert_pool.hpp`)

On memory-tight hosts (the auto policy checks file size versus available RAM)
the engine switches from plain mmap to `QuantaExpertPool`:

- One anonymous, 64-byte aligned pool (`posix_memalign`, so pages are
  `RssAnon` and protected from page-cache eviction and kswapd/mmap thrash).
- Budget = available RAM minus core weights, KV working bytes and a safety
  floor (1,350 MiB on Linux/Android; Android also caps the pool by % of
  MemTotal and reserves for LMKD; iOS uses `os_proc_available_memory()`).
- The budget is split into the same number of slots `k_hot` for every MoE
  layer (`budget / one-expert-slot-bytes`). One slot holds the whole expert
  (`gate_up` + `down` + codebook + scales) padded to 64 B. At init it drops
  all routed-expert pages from the OS page cache (`madvise(MADV_DONTNEED)` +
  `POSIX_FADV_DONTNEED`).
- Optional pre-seed from a per-layer heat order (`zipf_heat_order` in the
  manifest; top 16 experts per layer are read synchronously, the rest get a
  descending prior score). Not present in the Qwen4 v2 manifest.
- Online LFU-Aging score per expert: +1 per use, more for prefill token
  counts, and all scores are halved every 64 decode steps so topics can
  change.
- Per layer, `plan_layer()` classifies the 8 routed experts:
  - resident slot = hot hit, zero syscalls;
  - free slot = cold miss reads directly into the permanent slot;
  - pool full = cold miss streams into the worker's **thread-local scratch
    buffer** (1 MiB, 64 B aligned), so a one-off cold miss **never evicts a
    hot expert**;
  - if the miss score beats the coldest hot score (or `2*min+4` in prefill),
    it is read into a promotion buffer and after compute a `memcpy` copies it
    into the coldest slot. No second disk read.
- `shrink_bytes()` can release tail pages of the pool with `MADV_DONTNEED`
  when the KV cache grows geometrically.

### 2.2 Cold expert reads

`pread_expert_into_noexcept()` reads one expert in one `pread` when the
expert's parts are contiguous with at most 4 KiB gaps (they are for Qwen4:
792,704 B), else it reads each part. The read loop retries short reads and
`EINTR`. Destination is either a permanent 64 B aligned slot, a promotion
buffer, or the per-thread scratch.

After the read the default path calls `posix_fadvise(POSIX_FADV_DONTNEED)` on
the page range of the read, clamped to the interior of that layer's routed
expert span so dense/Tier-0 boundary pages are never dropped. This keeps cold
experts from polluting the OS page cache. `O_DIRECT` is optional
(`QUANTA_EXPERT_POOL_DIRECT=1`): it opens a second O_DIRECT fd, reads 4 KiB
aligned up/down with a bounce buffer and copies if needed, and falls back to
buffered reads on error. It is **off by default** because the comment says
buffered pread + `FADV_DONTNEED` was +26% faster on Android FUSE `/sdcard`.
Prefill can fill free slots with parallel reads on the thread pool. This is
very close to our own pager's design (anonymous arena, `pread`, optional
O_DIRECT, workers); the new parts are the scratch-slot promotion, LFU-Aging
and per-layer fixed quota.

### 2.3 KV cache for 128k in little RAM (`mflash_kv.hpp`)

`TARKH-MFlashKV-Edge` (auto on <=17 GiB hosts when ctx >= 32K):

- KV is quantized: K as Q8_0, V as Q4_0 (`K8V4`) or both Q8_0.
- Storage unit is a **16-token block** in head-major layout, padded to a
  **4,096-byte aligned stride** (Qwen4 K8V4: 13,312 B payload -> 16,384 B =
  4 x 4 KiB pages per block per layer).
- Hot RAM is a lazily-faulted anonymous arena with `hot_blocks` per layer
  (default 512 blocks = 8,192 tokens per layer). Blocks are managed by an
  exact-LRU with sink blocks and recent blocks pinned.
- Cold blocks spill to a file opened lazily and **immediately `unlink()`ed**
  (no stray temp file on crash), using `pread`/`pwrite` on the 4 KiB aligned
  block plus `FADV_DONTNEED` so the spill does not pollute the page cache.
  Dirty evictions are flushed in parallel before the slot is reused; cold
  reads are loaded in parallel.
- Sparse selection: `TARKH-BinKV Q4xK1` stores a rotated 1-bit FWHT signature
  per 16-token block (sink + recent frontier always kept), prescores all
  blocks in parallel across cores, picks top-K blocks (default K=256 tokens
  worth), then verifies the selection against the exact KV entries. The
  project claims 0-ULP parity with dense KV.
- Project-reported on Galaxy S24 Ultra (12 GB), Qwen4-35B-A3B: KV RAM at 128k
  is **170.5 MiB** versus 1,130 MiB dense (-85%), decode **17.0 t/s** and
  prefill **59.9 t/s** at 128k; 256k uses 260.9 MiB and 11.2 t/s. (Our own
  Qwen4 build on the phone needed 3,200 MiB KV at 128k and failed with 40 LMK
  kills, see `docs/qwen4-35b-phone.md`.)
- Also: geometric lazy growth (start 6-73 MiB at 0.5k), persistent `.kvcache`
  prefix snapshots, and fast restore (project claim 159 ms on S24 Ultra).

### 2.4 GPU and NPU

- **Prefill: GPU (Vulkan), on Adreno/UMA and desktop.** `qwen4exp.hpp` calls
  `try_vk_prefill` for prefill chunks with B >= 32 using the Vulkan 1.1
  `adreno_vk.hpp` DP4A/FP16 kernels for TVQ/BCQ/plain8 weights, with
  RAM-aware CPU/GPU switch (`--compute-mode cpu|hybrid|auto`); CPU handles
  decode (Vulkan decode is optional on capable Vulkan 1.2 GPUs after a
  canary). v2.2 adds desktop Vulkan prefill. The Android build defines
  `QC_HAS_VULKAN=1`; the x86 Linux build script does not, so the x86 host
  build is CPU-only (AVX2/FMA).
- **NPU: not used.** A search of `quanta_core/` for Hexagon/QNN/NPU/DSP finds
  no NPU code (only false matches on "dsp" in DSpark names). `adreno_cl.hpp`
  is an OpenCL benchmark/probe, not the prefill path.

## 3. Fedora x86 build and host run

Host: Fedora 45, Intel i5-10210U (4 cores, 8 threads, AVX2), 15 GiB RAM,
236 GB disk. The host has no C++ compiler, so I built inside the existing
Podman image `d4f828389f8a` (Debian 13, clang++ 21):

```sh
ssh yoav@192.168.1.144
cd /home/yoav/Projects/tarkh-src
podman run --rm --security-opt label=disable \
  -v /home/yoav/Projects/tarkh-src:/src -w /src d4f828389f8a bash -lc \
  "clang++ -std=c++20 -O3 -march=native -fno-math-errno -fno-trapping-math \
   -pthread -I/src/quanta_core /src/quanta_core/main.cpp -lm -ldl \
   -o /src/quanta_core_x86_64"
```

Build succeeded: `quanta_core_x86_64`, 8.1 MB ELF x86-64, runs directly on
Fedora (system glibc/libstdc++). Model: Nanbeige4.3-3B-Tarkh-v2.tarkh
(1.65 GiB; sha256 matched the published value), downloaded at about 8.8 MB/s,
about 3.5 minutes. This is a dense model, so the expert pool does not run;
it is a sanity check only, not a phone number.

Run 1 (4 threads, `--no-spec`, ctx 512, prompt "Write one sentence about the
sky.", decode 32):

```
[tarkh-nanbeige] loaded ... (1688.4 MiB, 4 threads, compute=cpu) in 607.2 ms
[tarkh-nanbeige] ready: ctx=512 | compute=cpu | k8v4=0 kv_sparse=dense(0) paged=0 mflash=0 | kv_ram=46.8 MiB
[tarkh-nanbeige] run 1/1: pp=19.05 tok/s (21 tok, 1102.3 ms, majflt=7) | tg=7.54 tok/s (32 tok, 4109.7 ms, majflt=25)
```

Run 2 (8 threads, decode 64, prompt "Name the largest planet..."):
`pp=17.92 tok/s (23 tok) | tg=8.17 tok/s (64 tok, 7715.1 ms)`, kv 46.8 MiB.
Output text was coherent (a short Jupiter summary). No drafter was used, and
MFlashKV was off (short context). The Qwen4 8.79 GiB file and MiniCPM5 4 GiB
file were not downloaded; the host has 15 GiB RAM so those would also stay in
full-RAM mode and not exercise the expert pool.

## 4. Licence limits

- Engine, mobile app, desktop (`quanta_core/`, `quanta_app/`, `tarkh_desktop/`):
  **AGPL-3.0-or-later OR commercial licence** (dual). Some file headers also
  say `AGPL-3.0-or-later OR LicenseRef-Tarkh-Commercial`; `main.cpp` etc. are
  AGPL. Our repo is MIT, so we **cannot copy or derive code** from these files
  into our repo. Copying would force AGPL on our combined work (and AGPL also
  reaches network use).
- Docs, benchmarks and the `TARKH001` spec (`docs/`, `benchmarks/`): the format
  doc says Apache-2.0. `quanta_expert_pool.hpp` and `mflash_kv.hpp` headers
  say SPDX Apache-2.0, but they are inside the AGPL engine; do not rely on
  that for code reuse without a clear answer from the author.
- Model weights: derived quantized weights keep the upstream model licence
  (Qwen4, MiniCPM5, Inkling-2, Nanbeige4.3); check each model card before
  redistributing.
- What we can do: learn the design and ideas from the docs and observable
  behaviour, and write our own code in our MIT codebase. Ideas and file-format
  specs are not copyrightable, copied code is. Do not copy function names,
  comments, tables or structure; reimplement in our own style and test it.

## 5. Top two ideas for our pager

Our pager is already close on the cold path: it has a 2.5 GB anonymous arena,
worker `pread`, an O_DIRECT option and an LRU/LFU policy. The gaps that matter
are policy and KV.

1. **Scratch-slot LFU-Aging hot pool (no eviction on a cold miss; cheap
   promotion).** Our pager currently evicts on each miss; the LFU option has
   no aging, no scratch bypass and no post-compute promotion without extra
   I/O. Copy the design: fixed slots per layer, per-thread 1 MiB scratch for
   cold misses that do not beat the coldest hot score, `memcpy` promotion from
   the scratch buffer after compute, halve scores every 64 decode steps.
   Likely gain: fewer re-reads of experts that repeat across tokens; our read
   wait is 0.079 s/token out of 0.166 s/token (6.0 t/s). Cutting cold reads by
   15-30% would save about 12-24 ms/token, about **6.4-7.0 t/s** (estimate
   only; needs a phone A/B run and active-expert trace replay).
2. **Compact spilled KV: K8V4 + 16-token 4 KiB blocks + BinKV top-K sparse
   selection + unlinked spill.** Our Qwen4 at 128k needs 3,200 MiB KV and dies
   with 40 LMK kills. A quantized, sparse, block-spilled KV store is the only
   way to make 128k fit on 7.13 GiB. Tarkh's project numbers are 170.5 MiB at
   128k on Qwen4 (K8V4 + Block-16 BinKV). Even if our port is 5-10x larger,
   it fits. Side gain: freeing 1-2 GiB of KV RAM gives the expert cache more
   slots, which also helps decode.

Smaller, third idea: one contiguous `pread` per whole expert (Qwen4: 792,704 B
for fused gate_up+down, versus our three per-tensor slices), buffered pread
with interior-only `FADV_DONTNEED`, and test buffered+DONTNEED against
O_DIRECT on our phone (Tarkh found O_DIRECT slower on FUSE `/sdcard`). Smaller
gain because our 37 MB/token misses are bandwidth-limited.

## 6. What to try next in our pager

1. Replay our active-expert logs (offline, on Fedora) through an LRU vs
   LFU-Aging + scratch-promotion simulator at the same 2.5 GB budget; measure
   predicted miss bytes/token before changing C code.
2. Add a scratch-slot bypass and post-compute memcpy promotion to
   `expert-pager.c` (default off, env switch), keep LRU as baseline.
3. Test buffered `pread` + `FADV_DONTNEED` vs O_DIRECT for cold expert reads on
   the phone, and consolidate the three expert slices when they are adjacent
   in the GGUF (they may not be; check offsets).
4. For KV: test Qwen4 with K/V q8_0/q4_0 and `--kv-sparse-k`/BinKV on a short
   context first, then port a 16-token 4 KiB-block LRU spill store; only then
   attempt 128k.
5. Do not port Tarkh's TVQ format or engine code: our runtime is llama.cpp GGUF, MIT, and Tarkh is AGPL. Keep changes as independent MIT code.

## 7. Built: whole-expert hot pool in our pager (2026-12-22)

I built the first idea in our own MIT code, in `expert-pager.c` plus a small
hook in `ggml-cpu.c` and the tiled expert kernel. The old pager stays the
default and its code path is unchanged when the new switch is off. New switch:
`LLAMA_PAGER_LFU=1`. It is implemented only in `patches/qwen4-expert-pager-cache.patch`
and was not sent to the phone.

Design as implemented:

- **Per-layer fixed hot pool.** One anonymous buffer is allocated once with
  `posix_memalign(..., 64, bytes)`. It is split into `k_hot` whole-expert slots
  for every MoE layer. A slot holds the layer's gate, up and down slices (or
  gate_up and down), each slice 64-byte aligned inside the slot, with a
  64-byte aligned slot stride.
- **Pool size and `LLAMA_EXPERT_RAM_LAYERS`.** The pool budget is read from
  `LLAMA_EXPERT_PAGER_MB`. `k_hot = budget / sum(whole-expert stride of each
  paged layer)`, capped at the layer's expert count. Layers below
  `LLAMA_EXPERT_RAM_LAYERS` still stay fully in RAM through the loader and are
  not registered with the pager, so the paged-layer sum shrinks and `k_hot`
  grows automatically. Example on Granite at 128 MiB: 32 layers gives 4 slots
  per layer; with `LLAMA_EXPERT_RAM_LAYERS=2`, 30 layers gives 5 slots per
  layer.
- **Heat score and aging.** Every layer has a heat score per expert and per
  hot slot. A used expert gets +1 when the layer's work set is created. The
  pager counts one decode step per layer when a single-token batch first
  reaches the layer; every 64 decode steps all slot and expert scores are
  halved. An occupied hot slot keeps a floor of 1, so a one-off miss (score 1)
  can never evict a hot expert. Prefill batches do not advance the decode
  clock.
- **Cold miss uses scratch, not eviction.** If a routed expert is not hot, a
  worker loads the whole expert once into a 64-byte aligned scratch-pool slot
  (or thread 0 loads it when `LLAMA_EXPERT_PAGER_PREFETCH=0`). Gate, up and
  down matmuls all compute from that scratch copy. On the release of the
  layer's down matmul, the expert is promoted with one `memcpy` only if its
  score is strictly greater than the coldest hot slot (empty slots count as
  score 0); otherwise the scratch copy is dropped after compute. A promoted
  expert needs no second disk read.
- **Whole-expert read.** At init the pager checks whether all slices of one
  expert are adjacent in the file for every expert. If yes, it reads the
  whole expert with one `pread`; if not, it falls back to one `pread` per
  slice. The Granite and Qwen4 GGUF files keep gate, up and down as separate
  tensors, so they use the per-slice fallback. Buffered `pread` plus
  `posix_fadvise(POSIX_FADV_DONTNEED)` on the read range is the LFU default;
  `LLAMA_EXPERT_PAGER_DIRECT=1` forces the old O_DIRECT path, and
  `LLAMA_PAGER_FADV=0` turns off the advice.
- **Existing switches.** The old pager modes, env names and paths still work
  when `LLAMA_PAGER_LFU` is unset. `LLAMA_EXPERT_PAGER_MB`, `_WORKERS`,
  `_DIRECT`, `_PREFETCH`, `_DEBUG`, `_TRACE`, `_NOREAD` and
  `LLAMA_EXPERT_RAM_LAYERS` are used by the new mode too; policy/pin switches
  remain on the old path.
- **Exit log.** At exit the new mode prints:
  `[pager-lfu] hits=... misses=... promotions=... dropped=... hit_rate=...
  slots_per_layer=... layers=... pool_mib=...` (the old `[expert-pager]`
  summary line is still printed).
- **Provenance fix.** The old pager skipped the tiled expert kernel for paged
  tensors. On Q2_K prefill this made greedy tokens differ from plain
  `llama-cli`. LFU mode now passes the paged expert slice pointer into
  `ggml_compute_forward_mul_mat_id_tiled`, so prefill and decode pick the same
  kernel as plain `llama-cli`. Old pager modes keep tiled off, so their path is
  unchanged.

### Host measurements

Host: Fedora 45, Intel i5-10210U (4 cores, 8 threads, AVX2), 15 GiB RAM.
Built inside Podman image `d4f828389f8a` with clang++ 21; arm64 `llama-cli`
built with NDK r29. Model: `granite-3.1-3b-a800m-instruct-Q2_K.gguf`
(1,241,368,128 B; 32 MoE layers, 40 experts, top-8; 1.04 GiB routed experts).
Command: 4 threads, ctx 512, prompt "Name three planets.", `-n 64
--ignore-eos --temp 0 --seed 42`, `--no-warmup`. Single run per row; host
model file was on local disk.

| Mode | Cache | Prompt t/s | Gen t/s | Hit rate | Hits / misses | Promotions / dropped |
|---|---:|---:|---:|---:|---:|---:|
| LFU on (default buffered+FADV) | 128 MiB | 74.9 | 20.2 | 0.228 | 4000 / 13561 | 514 / 13047 |
| LFU off (old LRU, default O_DIRECT) | 128 MiB | 8.9 | 1.0 | 0.263 | 18775 / 52680 | evictions 52286 |
| LFU on (default buffered+FADV) | 512 MiB | 64.3 | 25.2 | 0.689 | 12105 / 5456 | 1354 / 4102 |
| LFU off (old LRU, default O_DIRECT) | 512 MiB | 9.5 | 1.9 | 0.567 | 36011 / 27458 | evictions 25879 |
| LFU on, `LLAMA_EXPERT_PAGER_DIRECT=1` | 128 MiB | 8.7 | 1.2 | 0.228 | 4000 / 13561 | 514 / 13047 |
| LFU on, `LLAMA_PAGER_FADV=0` | 128 MiB | 69.1 | 20.9 | 0.228 | 4000 / 13561 | 514 / 13047 |

The hit-rate counters mean different things in the two modes: LFU counts one
whole-expert access per layer per token (gate+up+down together), while the old
pager counts per-tensor slices and includes prefetch allocations. The large
generation gap is mostly buffered reads versus O_DIRECT per-slice reads on
this host: switching LFU to `O_DIRECT=1` at 128 MiB drops 20.2 to 1.2 t/s with
the same hit/miss counts. `FADV_DONTNEED` made no measurable difference here
because the 1.24 GiB file fits in the host page cache (20.2 vs 20.9 t/s is
noise); it is kept as the default to avoid polluting page cache, as on the
phone. These are host numbers only, not a phone claim.

Provenance: plain `llama-cli` and LFU mode with 128 MiB, 512 MiB, 128 MiB +
`DIRECT=1`, and 128 MiB + `FADV=0` produced byte-identical generated text for
the 64-token run (md5 `a953d0c7989c4c42de30f3e8e269376e`). The old LRU pager
mode keeps its previous non-tiled paged path and was not changed.

## 8. Built: compact KV store (2026-12-22)

Second Tarkh idea, in our own MIT code, in `src/llama-context.cpp`,
`src/llama-kv-cache.cpp/.h` and `src/llama-model.cpp`. Every new behavior is
behind an env switch and off by default. With the switches off, the existing
F16 and q4_0 KV paths are unchanged. Phone was not touched (Millie test).

### Step 1: 8-bit K and 4-bit V (`LLAMA_KV_K8V4=1`)

`LLAMA_KV_K8V4=1` sets K to `q8_0` (8-bit, 32-element groups) and V to
`q4_0` (4-bit, 32-element groups), using the existing llama.cpp quantization
and flash-attention kernels. It overrides `-ctk/-ctv` and logs the override.

Host test: Qwen3-1.7B-Q4_0, ctx 4096, prompt "Why is the sky blue? Answer in
two sentences. /no_think", `-n 64 --ignore-eos --temp 0 --seed 42`, 4 threads.

| KV types | KV size | Peak RSS | Prompt t/s | Gen t/s | Quality |
|---|---:|---:|---:|---:|---|
| f16 / f16 | 448.00 MiB | 2.22 GiB | 80.2 | 25.7 | Rayleigh scattering, factual |
| q4_0 / q4_0 | 126.00 MiB | 1.90 GiB | 78.2 | 25.5 | scattering, factual |
| K q8_0 / V q4_0 | 182.00 MiB | 1.96 GiB | 78.4 | 25.5 | Rayleigh scattering, factual |

K8V4 cuts KV 59% against F16 and costs 44% more than q4_0 KV. On simple QA
("What is 2+2?", "What is the capital of France?"), F16, q4_0 and K8V4 all
gave the correct answer, but greedy wording differed across quantization
types. Tokens do not match where quantization changes the values; quality
holds. K8V4 vs plain K8V4 and paged vs dense K8V4 do produce identical text.

### Step 2: 16-token block spill (`LLAMA_KV_PAGED=1`)

`LLAMA_KV_PAGED=1` reuses the existing unlinked sparse mmap KV file (already
unlinked at creation) for all standard-attention KV layers. New knobs:
`LLAMA_KV_PAGED_DIR` (default `/tmp`), `LLAMA_KV_PAGED_HOT_MB` (default 160),
`LLAMA_KV_PAGED_HOT_TOKENS` (override budget in tokens per layer),
`LLAMA_KV_PAGED_SINK` (default 4 blocks).

- Work is tracked in 16-token blocks (one block of K and V per layer). Spill
  uses 4 KiB page ranges inside the block: `msync`, `madvise(MADV_DONTNEED)`
  and `posix_fadvise(POSIX_FADV_DONTNEED)`. Pages shared with a hot block are
  kept.
- LFU-Aging heat: all used blocks get +1 per ubatch; every 64 single-token
  decode steps all heat values are halved. Block choice pins sink blocks and
  breaks equal heat by newer block index (recent blocks), so dense attention
  keeps sink + recent blocks hot. Hot blocks are touched to fault them in;
  cold blocks are dropped.
- Exact Tarkh layout is only approximated: llama.cpp stores K/V row-major per
  tensor, so a 16-token K or V block is contiguous but not padded to a 4 KiB
  stride per layer. Spill granularity is 4 KiB pages, not 4 KiB-aligned blocks.

Host 128k test: Granite-3.1-3B-A800M Q2_K, ctx 131072 (model train max), prompt
"Why is the sky blue? Answer in two sentences.", `-n 48 --ignore-eos --temp 0
--seed 42`, 4 threads, `--no-warmup`, file in `/home/yoav/kvspill` (disk, not
`/tmp` tmpfs).

| Mode | Logical KV | Hot budget | Peak RSS | Prompt t/s | Gen t/s | Output |
|---|---:|---:|---:|---:|---:|---|
| q4_0 / q4_0 | 2304.00 MiB | - | 3.47 GiB | 102.1 | 55.5 | Rayleigh scattering, factual |
| K8V4 dense | 3328.00 MiB | - | 4.47 GiB | 103.6 | 55.5 | Rayleigh scattering, factual |
| K8V4 + paged | 3328.00 MiB | 159.66 MiB max | 1.22 GiB | 102.6 | 54.5 | md5 identical to dense K8V4 |

At 128k, paged K8V4 cut peak RSS from 3.47 GiB (q4_0) to 1.22 GiB on the host
with a 53-token prompt (only the first few blocks touched). Generation was
1.8% slower than q4_0 (54.5 vs 55.5 t/s) and prompt speed was equal. A spill
integrity test at ctx 512 with a 103-token prompt and `HOT_TOKENS=32`,
`SINK=1` did 352 block spills and 64 promotions and produced output identical
to dense K8V4. Not tested: a full 128k-token prompt, and cold-block reads from
disk on every dense decode step after the hot window; with dense attention
all cold blocks are read each token, so this is where top-K sparse selection
would be needed.

### Step 3: exact 16-token blocks, Qwen4 indexer paging and top-K blocks

New work is behind env switches, all off by default:
- Exact layout: when the KV file is used, `n_stream == 1`, V is not transposed
  and tensors are allocated, each layer stores 16-token K and V blocks in one
  4 KiB-padded stride (`GGML_TENSOR_FLAG_KV_BLOCK`, block stride in
  `op_params`). K and V share the block base; the helper
  `ggml_kv_row_offset()` maps a cell to its block and in-block row. Spill and
  promote move whole blocks. The old contiguous path is unchanged when the
  layout is off or not possible.
- Qwen4 indexer K (`is_indexer`) now uses the same file-backed cache and gets
  `LLAMA_KV_PAGED_INDEXER_HOT_MB` (default 16 MiB) for its hot budget.
- Top-K: `LLAMA_KV_PAGED_TOPK=N` selects `LLAMA_KV_PAGED_SINK` sink blocks
  plus the newest/heat-ranked blocks, and the existing attention-mask rows
  list is filtered to those cells. `LLAMA_KV_PAGED_DEBUG=1` logged selected
  block ranges during development.

Host Granite block sizes: K row 544 B, V row 288 B, one 16-token block is
13,312 B -> stride 16,384 B (4 pages). Qwen4 attention block is 16,384 B and
indexer K block is 8,192 B.

Qwen4 32k host runs (K8V4, `HOT_MB=32`, `INDEXER_HOT=16`, `-c 32768`, `-p
"Hello"`, `-n 4`, `--temp 0 --seed 1`, 4 threads):

| Mode | KV logical | Hot | Peak RSS | Expert slots |
|---|---:|---:|---:|---:|
| dense K8V4, 2500 MiB pager | 345 MiB attention | - | 4,032,052 KB | 90/layer (3600) |
| paged, 2500 MiB pager | 480 MiB (320 attn + 160 idx) | 31.88 + 15.94 = 47.82 MiB | 3,679,200 KB | 90/layer (3600) |
| paged, 2844 MiB pager | 480 MiB | 47.82 MiB | 3,684,852 KB | 103/layer (4120, +520) |

Paged 32k freed 352,852 KB (~344.6 MiB) peak RSS and output `Hello! How can`
matched dense. With the freed RAM the pager cache grew from 2500 to 2844 MiB
and 13 more expert slots per layer fit (520 total). Caveat: the Qwen4
indexer scores all pooled rows each token, so at full 32k/128k all indexer
pages are touched in the active path. Paging saves allocated RAM for unused
cells and makes the layout exact, but the indexer scoring read cost remains
until a compact pooled-K tensor or a prefilter before the full indexer score
is added. Indexer logical K is 160 MiB at 32k and 640 MiB at 128k.

Granite top-K quality on a 4k-token prompt with the needle inside the sink
blocks (`SINK=8`, `HOT_MB=256`, no spills): `K=64` and `K=128` both answered
`The vault code is KIWI-91`; prompt/gen speed on that host run was 119.0/25.6
t/s (K=64) and 93.8/17.5 t/s (K=128). On a 4k prompt with the needle in the
middle, deleting filler blocks inside a dense mask flipped the greedy answer
for some blocks and not others (`DROP=10` filler, `DROP=17` KIWI); the compact
rows path gave a different greedy answer from dense+mask on the same attended
cell set for one fragile case. The cause and fix are in the compact top-K
rows equivalence section below: compact rows now keep the same 64-cell KV
tile grouping as the dense mask, so whole-block compaction preserves the
floating point summation order.

Full 128k Granite prompt (128,837 tokens including chat template), K8V4 +
paged exact layout + sink 8, chosen `K=128`, `HOT_MB=64`, `-t 8`, `-n 16
--temp 0 --seed 1`, spill dir `/home/yoav/kvspill` (disk):

| Metric | Result |
|---|---:|
| Prompt | 128,837 tokens at 91.61 t/s (1406.4 s) |
| Generation | 16 tokens at 15.35 t/s |
| Peak RSS | 1,434,104 KB (~1400 MiB) |
| Spill logical / allocated | 4096.00 MiB / 4026.75 MiB (269,248 spills, 257,728 promotions) |
| Answer | held: `The launch code for the vault is BANANA-742` |

### Step 4: Qwen4 indexer pooled-K compact buffer (2026-12-23)

New real switch: `LLAMA_KV_PAGED_INDEXER_COMPACT=1` (default off). It applies
to file-backed Qwen4 indexer K caches (`name_tag="idx_"`, `indexer_kpool_row=2`,
`indexer_kpool>0`), not to Standard-attention KV. When on, each indexer layer
gets a compact CPU `q8_0` tensor `cache_idx_pool_lN` with shape
`[indexer_head_size, ceil(kv_size/kpool)+1024]` (about 12.5 MiB total at 32k
and 46 MiB at 128k). The pooled-key scatter and the indexer pooled gather use
the pool ordinal slot instead of the cell id; the raw-key gather still reads
the file-backed indexer cache, and padded scatter entries get unique unused
slots. Existing paths are unchanged when the switch is off. New pooled keys
are written into their compact slot on each pool build; existing slots persist,
so no full copy/rebuild is needed. Full-storage sequence layout caveat stays as
in the original pooled view (pools from other streams would need revisiting).

Counter measurement (temporary get_rows counters, removed from the final tree):
Qwen4 host at `-c 32768` and `-c 131072`, short prompt "Hello", paged K8V4,
expert pager 2500 MiB, hot 32 + 16 MiB. To measure a full active context without
prefilling 32k/128k Qwen4 tokens (host prefill is ~1-2 t/s), a temporary
test-only switch forced the indexer to score the full pool count and spread the
pool reps across all cache blocks; counters counted distinct 4 KiB file pages
and source row bytes actually touched by `get_rows`. The force switch and
counters were removed. Results are per graph token (4 prompt-token evals in
the run), summed over the 10 Qwen4 QSA/indexer layers:

| Context | Mode | File pages/token | File page bytes/token | Source row bytes/token | Peak RSS KB | Prompt t/s |
|---|---|---:|---:|---:|---:|---:|
| 32k | old scattered pooled view | 40,960 | 160 MiB | 10.7 MiB | 3,729,976 | 2.1 |
| 32k | compact pooled buffer | 0 | 0 | 10.7 MiB | 3,578,684 | 2.1 |
| 128k | old scattered pooled view | 163,840 | 640 MiB | 42.6 MiB | 4,162,560 | 2.0 |
| 128k | compact pooled buffer | 0 | 0 | 42.6 MiB | 3,633,296 | 2.1 |

Raw-key gather was 90 rows/token (12.2 KB/token) in both modes. The old
pooled gather touched one 4 KiB page per 16-token block per layer because q8_0
pooled keys sit in the second 4 KiB page of each 8 KiB indexer block; at full
128k that is 640 MiB/token, matching the earlier estimate. With the compact
buffer, that file read is gone: 640 -> 0 MiB of indexer file pages per token,
and source pooled-key reads become 44.7 MiB/token of contiguous RAM (about
93% less than 640 MiB; ~595 MiB/token gone). Peak RSS in the forced full-pool
runs fell 148 MiB at 32k and 517 MiB at 128k. Prompt t/s was unchanged within
noise (expert pager/weight traffic dominates these short runs); no speedup is
claimed from the timing. Answer hold test with normal (unforced) short prompt:
Qwen4 `Hello` with switch off and on both gave `Hello! How can`; real short
prompt peak RSS rose 12.4 MiB for the compact buffer at 32k. At full 128k the
extrapolated net saving is ~594 MiB (46 MiB compact RAM minus 640 MiB file page
residency), not a full 128k prompt run (too slow on the host).

Attempts (b) prefilter and (c) indexer score cache were evaluated but not
built as switches. (b) A coarse pooled-key summary would make selection
approximate and needs a new summary buffer plus exact full-row read for the
survivors; after (a) the full exact pooled gather is already contiguous RAM
(42.6 MiB source/token at 128k, 0 file pages), so (b) was rejected rather than
risk the BANANA/KIWI answers. (c) The indexer score is `dot(q_token, k_pool)`;
`q_token` changes every token, so a per-block score cannot be reused while
keys are unchanged. Caching the pooled keys themselves is what (a) does.

### Compact top-K rows equivalence test (fixed 2026-12-23)

Temporary dense+mask comparison switch (removed) used the same Granite Q2_K
model, prompt, ctx 4096, K8V4+paged, hot 256 MiB, and the same `paged.topk`
block selection as the compact rows path, but kept the dense mask with -inf
for unselected blocks.

Fault hunt on the disagreeing prompt4k K242 S9 case (compact rows answered
`KIWI-9137`, dense+mask answered filler):

1. Dumped the attended cell sequence of every mask row for both paths: all
   3,892 rows had the same finite cells in the same order (hash, count, first
   and last cell identical), including sink cells and the two cells of the
   partial last block. The final call had 3,858 finite cells in both paths.
2. Checked position and mask length per gathered row. The partial last block
   and the dropped cells of blocks 9-10 were indexed correctly in both.
3. Checked GQA/head/row stride by comparing tiled attention against a scalar
   double-precision reference over the evaluated query rows and all heads: max
   abs output error was 8.07e-6 on the dense+mask path and 7.6e-8 on compact
   rows. No row-index, head-stride or partial-block indexing error was present.
   Sink=0 and the full-block-ending context gave matching compact/dense
   answers.
4. Controlled layout test: shifting the same attended cells by one placeholder
   row changed the greedy answer to filler, while shifts 2/3/4/15/16/17/63/64
   answered KIWI, with identical attended cell sequences. The one-chunk
   reference (forced `use_ref`, no tiling) answered `KIWI-9137` for both
   compact rows and dense+mask. The compact rows path was mathematically
   correct; removing whole blocks shifted later cells across the 64-cell
   flash-attention KV tiles in compact rows vs dense+mask, changing the
   floating-point summation grouping. On this Q2_K MoE model the ~1e-6
   attention difference is enough to flip expert routing and the greedy
   8-token decode.

Fix: compact top-K rows now keep the dense-mask KV-tile grouping. In
`set_input_attn_mask()` the selected cells of each non-empty 64-cell cache tile
are placed in a 64-slot row group at their original in-tile offsets, with -1
placeholders for dropped cells; empty tiles are skipped. `get_n_kv_rows()`
sizes the rows buffer for up to `64 * topk_blocks` entries (still capped by the
cache size, e.g. 4x the old 16-row-per-block cap in the worst case, and still
far below the full cache at long context). The tiled kernel keeps the 64-cell
KV tile, so dense+mask and compact rows process exactly the same kept cells in
the same tile order and get identical attention results and greedy answers.
No temporary switches or dump code remain.

Table after the fix:

| Prompt | K | Sink | Compact rows | Dense+mask | Result |
|---|---:|---:|---|---|---|
| prompt4k_s (needle in sink) | 32 | 8 | KIWI- | KIWI- | match |
| prompt4k_s | 64 | 8 | KIWI- | KIWI- | match |
| prompt4k_s | 128 | 4 | KIWI- | KIWI- | match |
| prompt4k_s | 242 | 9 | KIWI- | KIWI- | match |
| prompt4k (needle mid) | 128 | 8 | filler | filler | match |
| prompt4k | 242 | 0 | filler | filler | match |
| prompt4k | 242 | 9 | filler | filler | match |
| new fragile p600 (needle mid) | 35 | 9 | filler | filler | match |
| new fragile p700 (needle late) | 20 | 9 | ORBIT-4 | ORBIT-4 | match |

The prompt4k K242 S9 match is filler on both sides: preserving the dense-mask
tile grouping also preserves dense+mask's greedy answer for this fragile case.
The earlier compact answer `KIWI-9137` came from a different tile layout, not
from an indexing error; dense+mask is the grouping reference here.

### 128k on phone and Qwen4 fit

At 128k with everything paged, Qwen4 logical KV is 1040 MiB attention K8V4
plus 340 MiB indexer K, and exact physical layout is 1280 MiB attention +
640 MiB indexer = 1920 MiB; hot budget is about 48 MiB. At 32k the measured
paged hot total was 47.82 MiB and peak RSS fell by ~344.6 MiB; scaling the
default 2.5 GiB pager by that freed RAM gives 2844 MiB and +13 expert slots
per layer (+520 total) on the host. With `LLAMA_KV_PAGED_INDEXER_COMPACT=1`
the 640 MiB/token pooled-K file-page read at 128k is gone (0 file pages;
~44.7 MiB/token compact RAM, ~595 MiB/token less read; forced full-pool peak
RSS saved 517 MiB measured). The compact top-K rows mismatch is fixed: compact
rows now uses the same 64-cell tile grouping as dense+mask, and the full
Granite table plus two new fragile prompts match. `LLAMA_KV_PAGED_TOPK=N` can
be used; it stays an opt-in count (N=0/by default off) because there is no
single default K value. Paged KV with compaction and top-K is ready for a
phone test; arm64 build and `sh tests/run-all.sh` pass, and no phone test was
run and phone was not touched.

### Phone measurement: Motorola Edge+ 2023, Qwen4 IQ1_S (2026-12-23)

Arm64 `llama-cli-pager` / `llama-server-pager` built on the host and pushed to
`/data/local/tmp/qwen4/bin/`, model in `/data/local/tmp/qwen4/models`. Phone:
`ZY22JH55BV`, ~7.1 GiB usable RAM. Run settings: `-ngl 0 -t 4 --fit off
--no-mmproj --no-warmup --reasoning off --temp 0 --seed 1`, expert pager
2500 MiB LRU (8 workers), paged KV `q4_0` with `LLAMA_KV_PAGED=1`,
`HOT_MB=32`, `INDEXER_HOT_MB=16`, `SINK=4`, `INDEXER_COMPACT=1`, `TOPK=64`
unless swept. Raw logs: `patches/pager-run/phone-kv/results/` (see `RESULTS.md`,
`MANIFEST.txt`).

| Run | ctx | KV | Wall s | Prompt t/s | Gen t/s | Peak RSS MiB | Low avail MiB | Max swap MiB | LMK kills | Exit |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base32 dense | 32768 | dense q4_0 | 355.8 | 11.8 | 4.1 | 4577.1 | 509.6 | 586.6 | 0 | 0 |
| base32 paged K64 | 32768 | paged K64 | 381.1 | 11.0 | 4.2 | 4590.4 | 573.1 | 399.9 | 0 | 0 |
| d4k full prompt | 16384 | paged K64 | 316.7 | 12.8 | 4.9 | 4693.0 | 492.9 | 71.4 | 0 | 0 |
| d16k full prompt | 16384 | paged K64 | 1466.1 | 11.0 | 4.1 | 4595.1 | 512.4 | 532.3 | 0 | 0 |
| d32k full prompt | 32768 | paged K64 | 3170.0 | 10.1 | 3.9 | 4628.6 | 409.6 | 3112.2 | 3 | 0 |
| fit65 short prompt | 65536 | paged K64 | 377.9 | 11.1 | 4.2 | 4440.0 | 503.8 | 2378.8 | 8 | 0 |
| fit128 short prompt | 131072 | paged K64 | 362.4 | 11.6 | 4.0 | 4630.4 | 568.0 | 425.4 | 0 | 0 |

The 32k dense vs paged comparison used the short agent-replay prompt (13.1k log
bytes of prompt text). Dense `q4_0` KV is 225.00 MiB (180 + 45 MiB CPU buffers);
paged K64 uses 47.97 MiB hot + 6.33 MiB compact CPU = 54.30 MiB logical, a
170.7 MiB saving. Peak RSS did not fall on this short prompt (4590 vs 4577 MiB)
but low available RAM was 63.5 MiB better and max swap 187 MiB lower; both had
0 kills and matched output. fit128 also used the short prompt only, so it
proves allocation fit at 128k, not full 128k prompt safety.

K sweep at ctx 32768, paged `q4_0`, short prompt, 2500 MiB pager:

| K | Blocks | Hot attn+idx MiB | Compact MiB | Freed KV vs dense MiB | Extra slots/layer | Prompt t/s | Gen t/s | Peak RSS MiB | Max swap MiB | Kills |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 2048 | 31.99+15.98 | 6.33 | 170.7 | +6.2 (~248 total) | 11.0 | 4.2 | 4590.4 | 399.9 | 0 |
| 128 | 2048 | 31.99+15.98 | 6.33 | 170.7 | +6.2 (~248 total) | 11.2 | 4.0 | 4629.9 | 0.0 | 0 |
| 256 | 2048 | 31.99+15.98 | 6.33 | 170.7 | +6.2 (~248 total) | 11.2 | 3.9 | 4706.1 | 0.0 | 0 |
| 2048 | 2048 | 240.00+80.00 | 6.33 | -101.3 | 0 (costs ~3.7) | 11.3 | 4.0 | 4526.9 | 461.8 | 0 |

K=2048 is the largest meaningful K at 32k (all 2048 blocks) and still exits 0
with 0 kills on the short prompt, but it gives no RAM saving: hot+compact is
326.33 MiB vs dense 225 MiB, and a full 32k prompt would touch all hot blocks.
K=64 is the choice for the full settings. Slot count uses the measured LFU
`slots_per_layer=90`, `pool_mib=2480.6` => 27.56 MiB per slot across all 40
layers; with LRU tensor-slice stride 303104 B the same 170.7 MiB is ~4.8
slices/layer (~193 total, 8648 slices total across 120 tensors).

LFU vs LRU, ctx 16384, 64 tokens, `q4_0`, short prompt, 3 repeats each:

| Policy | Prompt t/s median | Gen t/s median | Peak RSS MiB | Low avail MiB | Swap MiB | Kills | Hit rate | Read bytes | Cache |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| LRU | 9.3 | 3.6 | 3982.1 | 1024 | 0 | 0 | 0.789 | 4,185,030,656 | 8648 slices |
| LFU | 6.0 | 2.1 | 4374.7 | 603 | 0 | 0 | 0.755 | 4,417,642,496 | 3600 (90/layer), pool 2480.6 MiB |

LFU was slower (~42% lower median decode), used ~393 MiB more peak RSS, lower
hit rate and more reads; LRU stays the default.

Two-turn agent prompt at the best setting (paged compact K64, `q4_0`, ctx
16384, LRU 2500 MiB, 64 tokens): prompt 9.9 t/s, gen 5.5 t/s, 34.5 s, peak
4323.1 MiB, low avail 654.3 MiB, swap 0, kills 0, exit 0. Output began one valid
`<tool_call><function=edit_file><parameter=path>app/parser.py ...` and stopped at
the 64-token limit. Output check: clean, no repeated text loop, no invented test
output, no extra/malformed tool calls; the edit string is cut by the token cap.

Safety on 7.1 GiB: safe up to 16k context with paged compact K64 `q4_0`, 4
threads, LRU 2500 MiB. 4k full prompt had 0 kills / 71 MiB swap / 493 MiB low
avail; 16k full prompt had 0 kills / 532 MiB swap / 512 MiB low avail (usable
but already swaps ~0.5 GiB; close other apps). 32k full prompt is not safe: 3
LMK kills and 3112 MiB swap. 65k fit got 8 LMK kills and 2379 MiB swap. 128k
fit only ran the short prompt (0 kills, 425 MiB swap) and is not a full 128k
result. Recommended defaults: `-c 16384` (or 4096 for headroom), `q4_0` KV,
paged compact K64 sink 4 hot 32/16, 2500 MiB LRU pager, 4 threads.
