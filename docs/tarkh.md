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
5. Do not port Tarkh's TVQ format or engine code: our runtime is llama.cpp
   GGUF, MIT, and Tarkh is AGPL. Keep changes as independent MIT code.
