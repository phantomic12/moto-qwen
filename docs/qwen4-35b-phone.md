# Qwen4-35B-A3B on the Motorola rtwo phone: low-RAM streaming research

Research date: 2026-12-21. Target: Motorola Edge+ 2023 (`rtwo`, SM8550, 8 GB RAM,
Android 16, Magisk root). Sections 0-7 are research and were not run on the
phone. Section 9.4 records the first real phone run (2026-12-21): it loaded and
generated, but at about 0.02-0.03 token/s. Every speed or memory figure marked
"guess" or "estimate" is calculated or copied from another machine, not measured
on this phone.

## 0. Short answer

The earlier "21 GB file, 7 GB RAM, impossible" answer is wrong because file size
is not resident memory. Qwen4-35B-A3B is built so that most of the file does not
need to be in RAM at once:

- The 20.5B-parameter n-gram table ("engram" / PLE) is 11.52 GB of the smallest
  quant, and llama.cpp reads only the 16 rows a token needs from disk on demand.
- The 256 routed experts per layer (32.21B parameters, ~7.6 GB in the smallest
  quant) are only 8-of-256 active per token, so they can be paged from flash with
  a hot cache in RAM.
- The part that must be resident is the dense path: attention, Gated DeltaNet,
  shared expert, hyper-connections, output head (~1.6-1.9 GB in the smallest
  quant) plus the runtime and a small KV cache. That fits in this phone's
  ~3.8 GiB `MemAvailable`.

It is feasible in the weak sense: the model can probably load and generate on
this phone with short context. It will be slow (guess: 1-5 tokens/s warm, worse
on long prompts), quality at the smallest quant is reduced, and the main risk is
memory pressure plus flash-read latency, not the file size. No one has published
a Qwen4-35B-A3B run on a Snapdragon 8 Gen 2 / 8 GB phone, so this is unproven on
this hardware.

---

## 1. What Qwen4-35B-A3B is, from real sources

- Qwen announced Qwen4 on 2026-12-04:
  <https://huggingface.co/blog/qwen4>. Model card:
  <https://huggingface.co/Qwen/Qwen4-35B-A3B>.
- Architecture: 40 layers in 10 blocks of (3 x Gated DeltaNet + 1 x Qwen Sparse
  Attention), each followed by a 256-expert MoE (8 routed + 1 shared active per
  token), expert width 512. Hidden size 2048. QSA has 16 Q heads, 2 KV heads,
  head dim 256, and a lightning indexer that prunes to top 2048 tokens above
  2048 context. One MTP layer (`blk.40`). Native context 1M.
  Sources: Unsloth guide (updated 2026-12-08) <https://unsloth.ai/docs/models/qwen4>,
  vLLM blog (2026-12-04) <http://vllm.ai/blog/2026-12-04-qwen4-35b-a3b>,
  hexqwen PLAN.md (2026-12-10) <https://github.com/MrOplus/hexqwen/blob/main/docs/PLAN.md>.
- Parameter split measured from the safetensors headers by ImportStatic
  (2026-12-04)
  <https://importstatic.com/ai/qwen4-35b-a3b-engram-ssd-memory>:

  | Component | Params | Share | BF16 size |
  |---|---:|---:|---:|
  | Routed experts (256 x 40 layers) | 32.21B | 56.7% | 64.42 GB |
  | N-gram table (`layers.1.ple`, "engram") | 20.48B | 36.0% | 40.96 GB |
  | Attention, DeltaNet, shared experts, projections, norms | 1.81B | 3.2% | 3.62 GB |
  | Token embedding + output head | 1.02B | 1.8% | 2.03 GB |
  | MTP module (`mtp.*`) | 0.86B | 1.5% | 1.72 GB |
  | Vision encoder | 0.45B | 0.8% | 0.89 GB |
  | Total | 56.82B | | 113.65 GB |

  The card's "2B MTP" does not match the 0.86B of `mtp.` tensors; the card does
  not say what the 2B figure includes.
- The n-gram table has 160,003,584 rows x 128 values (128 shards of 1,250,028
  rows). For each token, 8 bigram heads and 8 trigram heads each pick one row
  (16 rows, concatenated into a 2048-wide vector, injected at layer 2). Rows
  are hashed across the whole table, so reads are random with no readahead
  pattern (ImportStatic, same link; transformers
  `Qwen4MoeTextNGramEmbedding`).

### Quant sizes (Unsloth GGUF)

Every Unsloth quant is two files: part 1 is the model body (dense + routed
experts + MTP), part 2 is the n-gram table only.

| Quant | Whole download | Without engram | Routed experts | Engram table | Top-1 vs BF16 |
|---|---:|---:|---:|---:|---:|
| UD-IQ1_S | 21.27 GB | 9.75 GB | ~7.6 GB | IQ4_NL 11.52 GB | 80.10% |
| UD-IQ1_M | 22.35 GB | 10.83 GB | ~8.6 GB | IQ4_NL 11.52 GB | 81.99% |
| UD-IQ2_XXS | 23.40 GB | 11.88 GB | ~9.5 GB | IQ4_NL 11.52 GB | 84.00% |
| UD-IQ2_XS | 24.47 GB | 12.95 GB | ~10.4 GB | IQ4_NL 11.52 GB | 85.42% |
| UD-IQ3_XXS | 28.74 GB | 17.21 GB | ~14.4 GB | IQ4_NL 11.52 GB | 89.96% |

Sources: Unsloth quant table (2026-12-08, via
<https://localaimaster.com/blog/qwen4-local-setup>, 2026-12-20, and
<https://unsloth.ai/docs/models/qwen4>), Unsloth engram README
<https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/engram/README.md>,
mw00/project-maya REAL_FILES.md
<https://github.com/mw00/project-maya/blob/main/docs/qwen4moe/REAL_FILES.md>,
senn-tech (2026-12-16)
<https://senn-tech.com/en/blog/qwen4-35b-12-16-gb-vram-llama-cpp>.
UD-IQ1_S part 1 is 9.75 GB and part 2 is 11.52 GB
(<https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ1_S>).
MTP head inside part 1 is 0.49 GB for IQ1-IQ3 quants.

---

## 2. How llama.cpp runs it with low memory

### Support and flags (with PRs and dates)

- Qwen4 support: PR #33626, merged 2026-12-03
  <https://github.com/ggml-org/llama.cpp/pull/33626> (architecture `qwen4exp` /
  `qwen4_moe`). Needs a build from that date or newer.
- `--cpu-moe` (keep all MoE experts on CPU) and `--n-cpu-moe N` (keep the first
  N layers' experts on CPU): PR #15077, 2025-08-04. These matter when a GPU is
  present; on this phone there is no llama.cpp GPU target in use, so all weights
  are CPU-side anyway. `-ot "\.ffn_.*_exps\.=CPU"` is the equivalent tensor
  override.
- n-gram table from disk: `--load-mode mmap --lazy-mode on -ot
  per_layer_token_embd=CPU` (Unsloth's standard line). `--lazy-mode` came from
  PR #27794 (2026-08-27)
  <https://github.com/ggml-org/llama.cpp/pull/27794>; `auto` (the default)
  lazy-maps tensors larger than 4 GiB. Server README:
  <https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md>:
  "on: read the rows of such tensors from disk on demand instead of keeping them
  resident (requires mmap)".
- `--ple FILE`: load a separately quantized table (PR #31185, cited by Unsloth);
  lets you swap engram precision without re-downloading the body.
- PLE row cache: PR #33976 (2026-12-07) adds a 4-way RAM cache of hot quantized
  PLE rows (524,288 rows = 36 MiB for IQ4_NL) and skips repeated prefetch
  syscalls: <https://github.com/ggml-org/llama.cpp/pull/33976>.
- Deferred PLE gather: PR #34015 (2026-12-07) overlaps the page-in with layer 0
  compute.
- `--lazy-mode direct` (pread rows instead of mmap so they do not count in RSS):
  PR #30772 (2026-10-18), **not merged** (ImportStatic says closed; the server
  README lists only on/auto/off).
- MoE expert cache (GPU device cache): `--moe-cache-mib`, `--moe-cache-cpu-share`,
  `--moe-cache-fit`, `--moe-cache-cpu-share` tuning script
  (`scripts/moe-cache-tune.py`). PR #30966 (missed experts on CPU), PR #34318
  (2026-12-10, `--moe-cache-fit`, reports 1.8-3.1x slower decode with untuned
  defaults). Docs: <https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md>.
- Disk-backed host expert cache: `--moe-cache-host-mib`, hierarchy
  `GGUF -> host cache -> device cache`, PR #33248 (created 2026-11-28, merged
  2026-12-15): <https://github.com/ggml-org/llama.cpp/pull/33248>. On an M3 Pro
  with Qwen3-30B-A3B, `pread` into a host cache was slower than the OS page
  cache when the model mostly fit in RAM; the author notes the host cache size
  itself mattered little and the gain came from how misses are read (explicit
  parallel reads instead of page faults). On CPU-only, whether the host tier
  engages without a device cache is **not confirmed** from the docs.
- Direct I/O for experts: `docs/moe-cache.md` ("Models larger than the RAM")
  says that when unpinned mmap'd host experts exceed 1.2x available memory,
  the MoE cache reads them with direct I/O (O_DIRECT on Linux) through 8 reader
  threads, because page-fault uploads are "far below the speed of the disk" and
  faults from several threads wait on the page-cache lock. Override with
  `LLAMA_MOE_CACHE_DIRECT_IO=0/1`. PR #33698 (2026-12-01) added pipelined
  direct reads. This path is documented around GPU upload; its behaviour in a
  CPU-only decode is **unconfirmed**.
- Lazy experts for models larger than RAM: PR #26003 (2026-07-22) adds
  `--lazy-experts` (prefetch only routed experts via `MADV_WILLNEED`), reports
  the system page cache is more efficient than `--n-cpu-moe` for this case.
- MTP speculative decoding: built into every Unsloth Qwen4 GGUF since the
  2026-12-08 update; flags `--spec-type draft-mtp --spec-draft-n-max N`
  (PR #22673, 2026-05-04); PR #29620 (2026-09-29) adds `--cpu-mtp` /
  `--cpu-mtp-context` to keep the MTP block on host. Separate MTP file
  `-md mtp-Qwen4-...gguf` is optional (PR #33695 example).
  Unsloth recommends depth 2 on GPUs (~1.3x decode); acceptance ~0.89 at depth
  1, ~0.68 at depth 2.
- `--load-mode` values (from issue #26110, 2026-07-25, and discussion #27912,
  2026-08-28): `auto`, `none` (no mmap, no pin), `mmap`, `mlock` (no mmap, keep
  loaded data resident -> this is the old `--no-mmap --mlock`), `mmap+mlock`,
  `dio`. Issue #26110 warns that `-ncmoe` + `mlock` can double-buffer tensors
  and OOM.
- Do not use `--no-mmap` on this phone: it would load the whole 9.75 GB body.

### Reports on low-RAM / CPU / SSD machines

| Machine | Setup | Result | Source |
|---|---|---|---|
| 8 GB Linux RAM limit, 16-thread EPYC, local SSD | AtomicChat AD-IQ2_XS 24.23 GB (12.71 GB outside table) | 8.26 tok/s decode; same file 77.4 tok/s on M4 Max | <https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF> (vendor-reported, not independently reproduced) |
| 16 GB Xeon, 8 cores, no GPU | UD-IQ2_XXS, 64K ctx, lazy engram, 7 threads | 5.5 tok/s short, 4.6-8.3 tok/s in agent run; peak RSS 11.1 GB (5.1 GB server working memory, rest mmap); MTP crashed with `GGML_ASSERT` on the second request | HackerNoon, 2026-12-10 <https://hackernoon.com/i-ran-qwen4-on-a-cpu-with-16gb-ram-and-put-it-up-against-gemini-flash> |
| 15 GB Xeon, 8 cores, no GPU | UD-IQ2_XXS, 8K ctx, llama.cpp b13171 | 13.9 tok/s no MTP, 14.6 tok/s MTP depth 2 (+5%) | penglei.dev, 2026-12-13 <https://penglei.dev/blog/2026-12-13-qwen4-35b-a3b-local-llama-cpp-claude-code> |
| 8 GB VRAM + system RAM (64 GB host) | UD-IQ2_XXS, all 40 expert layers on CPU | 8.5 tok/s prefill 158-166 tok/s | kextcache, 2026-12-15 <https://kextcache.com/qwen-4-local> |
| 8 GB VRAM laptop + 14 GiB RAM + NVMe | UD-IQ2_XXS + engram IQ4_NL, `-ot exps=CPU`, 128K ctx | 36-44 tok/s with ~11.5-11.8 GiB RSS | llama.cpp discussion #33665, 2026-12-04 <https://github.com/ggml-org/llama.cpp/discussions/33665> |
| 16 GB Pascal GPU, 64 GB RAM | UD-Q5_K_M, `--cpu-moe --moe-cache-mib 7168` | 12-26 tok/s; expert cache + MTP + ub 2048 gave 21-26 | discussion #33910, 2026-12-06 |
| M3 Pro 36 GB | Qwen3-30B-A3B Q6_K 25.1 GB, `--moe-cache-host-mib` | 16-22 tok/s with pread host cache vs 18.5 mmap; no-cache 41 tok/s | PR #33248 |
| 16 GB Mac | Qwen4 UD-Q4_K_M, lazy engram | 4k/16k prefill +20% with SSD prefetch; decode ~155-209 ms/token | discussion #34818, 2026-12-15 |

The CPU-only numbers on x86 servers (4-14 tok/s) show that the model runs from
SSD with the engram on disk, but none of these machines has a phone's memory
budget or the phone's UFS/A72-class cores.

---

## 3. Real per-token I/O numbers

### (a) N-gram table (engram), from ImportStatic's replay (2026-12-04)

- Each token reads 16 rows; an IQ4_NL row is 72 bytes. The 16 rows land on 16
  different 4 KiB pages (never shared in practice), so each token brings in at
  most **64 KiB of 4 KiB pages** (256 KiB on a 16 KiB-page Mac). With a 1 MB
  read that is ~16 small reads per token, not one big read.
- Touched pages grow with session length (189,075 tokens, 4 KiB pages):
  1,000 tokens -> 61 MB; 4,000 -> 231 MB; 16,000 -> 857 MB; 32,000 -> 1,576 MB;
  64,000 -> 2,399 MB; 189,075 -> 4,414 MB (38% of the 11.52 GB file).
- Row payload is tiny (97 MB for 189k tokens) but page granularity and readahead
  pull far more. Once in page cache these are clean file-backed pages; under
  pressure the kernel drops them and they are read again on the next touch.
- Random 4 KiB read latency on a current phone UFS 4.0 (Galaxy S24 Ultra,
  measured by hexqwen M0): 98 us p50 / 227 us p99 at QD1, 106k IOPS at QD16.
  16 reads at that latency is ~0.15-1.6 ms per token; not the main bottleneck
  at short context. The real cost is page-cache growth on long prompts.

### (b) Routed experts

Each routed expert in UD-IQ1_S is about `7.6 GB / (40 x 256) = 0.74 MB`. A token
routes to 8 experts in each of 40 layers = 320 expert reads. If none hit a cache
that is `320 x 0.74 MB = 237 MB` per token, read as 320 scattered ~0.74 MB
chunks (large enough for UFS to reach full bandwidth at queue depth >= 4).
With a warm RAM cache holding *h* of the experts, misses are `(1 - h) x 237 MB`.
Every 10% hit rate saves ~24 MB/token.

### (c) Dense path (always read every token)

From hexqwen's IQ2_S byte budget: dense (attention, DeltaNet, shared experts,
hyper-connections, norms) 1.44 GB, output head 0.35 GB, token embedding 1.02 GB
(only one 4 KB row used per token). For UD-IQ1_S the non-routed, non-MTP part is
about `9.75 - 7.6 - 0.49 ≈ 1.66 GB`; MTP (0.49 GB) is not used unless
speculative decoding is on. So every token must stream ~1.6-1.7 GB through the
CPU from RAM. At the ~48 GB/s LPDDR5X read measured on a Galaxy S24 Ultra CPU
(hexqwen M0), that is ~35 ms/token, before any scatter or compute inefficiency:
a decode ceiling around 20-28 tok/s even if every expert were in RAM. SM8550's
peak LPDDR5X is 67.2 GB/s; the real CPU-side rate on rtwo is unmeasured.

### (d) mmap page-cache behaviour

- With `mmap`, every page a token touches becomes resident in RSS until evicted.
  It is clean, file-backed, and reclaimable; it is not anonymous memory and does
  not need swap.
- llama.cpp `docs/moe-cache.md` warns that page faults from several threads wait
  on the page-cache lock and upload far below disk speed, and switches to direct
  I/O above 1.2x available memory. On a CPU-only build without a device cache,
  experts are just mmap'd and faulted; this is the main reason a naive mmap run
  can be much slower than the raw UFS bandwidth suggests.
- PLE pages accumulate in process RSS too (PR #30772 description; ImportStatic).
  A long prompt can push the page cache to 1.6-4.4 GB, which on a 7.1 GiB phone
  forces the kernel to evict dense pages or expert pages and re-fault them.

### (e) Can Android's kernel and UFS stack feed it?

- Storage: Motorola Edge+ 2023 is specified with **512 GB UFS 4.0** (Android
  Authority review 2024-02-24,
  <https://www.androidauthority.com/motorola-edge-plus-2023-review-3325720>;
  Qualcomm SM8550 brief lists UFS 4.0). **No measured rtwo storage benchmark was
  found.** Platform proxies (all SM8550/SM8650 phones, not this phone):
  - Xiaomi 13 (SM8550, Kioxia UFS 4.0), AndroBench: sequential read 3,537 MB/s,
    random read 394 MB/s (~96k 4 KiB IOPS equivalent), 2022-12-16,
    <https://www.sensor360.org/news/detail/142169>.
  - Galaxy S24 Ultra (SM8650, UFS 4.0), O_DIRECT measured by hexqwen: 3.68 GB/s
    sequential 8 MB, 2.03 GB/s random 1 MB QD1, 4.4 GB/s random 1 MB QD4+,
    4 KiB random 98 us p50.
  - OnePlus Nord CE 2 (UFS 2.2) measured by smolmaxxing: ~940 MB/s O_DIRECT
    random reads only with 2-4 reads in flight of >= 256 KB; 4 KiB reads only
    28-81 MB/s. <https://github.com/hyperionaidev/smolmaxxing/blob/main/docs/phone.md>
  - Galaxy S23 (SM8550) Qwen3.5 2B Q4_K_M CPU: 14.63 tok/s decode
    (<https://github.com/ggml-org/llama.cpp/discussions/22791>, 2026-05-07).
  So the UFS can deliver several GB/s for expert-sized reads if reads are issued
  in parallel, and ~100 us per 4 KiB read. That is enough to feed ~240 MB/token
  in ~60-120 ms if reads are overlapped. The risk is not raw bandwidth; it is
  serialized page faults, Android's FUSE layer if the file sits on `/sdcard`
  (keep it on `/data/local/tmp`), and thermal throttling (hexqwen measured the
  CPU cap falling from 3.3 to ~1.6-2.0 GHz after ~12 s on an S24 Ultra).
- Kernel: the phone runs Linux 5.15 (Android 13-8 kernel per rescue/README.md).
  No io_uring problem was reported on this kernel (the 4.19 phone in
  smolmaxxing lacked it). Android's zram swap (5.35 GiB on this phone) absorbs
  anonymous pressure, not file-backed mmap pages.

---

## 4. MoE expert offload on phones and small-memory systems (published results)

| Project | Phone / memory | Method | Result |
|---|---|---|---|
| **MrOplus/hexqwen** (2026-12-10) <https://github.com/MrOplus/hexqwen> | Galaxy S24 Ultra (SM8650, 12 GB, Hexagon v75), S26 Ultra (SM8850) | Own engine; CPU + NPU (dense + shared expert) + Adreno GPU (Vulkan experts); 3 GB LRU expert cache with O_DIRECT reads; n-gram table per token; 13.4 GB IQ2_S + 21.8 GB table | **~9 tok/s** (128 tok), 7.4 sustained, 5.6 at start; 5 GB RAM total for weights/cache; 35 GB streamed from flash. CPU+NPU only: 7.2 tok/s. MTP was **slower**: 6.0-7.6 vs 8.4 tok/s because two consecutive tokens share only ~25% of experts. Flash wait ~3.7 s per 128 tokens. |
| **off-grid-ai/qwen4-phone** (2026-12-13) <https://github.com/off-grid-ai/qwen4-phone> | OnePlus Nord 2020 (SD765G, 12 GB, UFS 2.1, rooted) | 2-bit NVQ2 experts (8.6 GB), hottest ~192 of 256 experts/layer in RAM/hugepages, rest read from flash; IQ4_NL engram mmap'd from flash; speculative head | **7.7-8.8 tok/s** on code at 8 experts, 10.7-11.3 at 4 experts; ~8 GB engine memory. Same phone, fewer hot experts (BENCHMARKS.md): 64/layer -> 3.8 tok/s, 32 -> 2.9, 16 -> 2.6 (2.3 GB engine memory). Requires 10-12 GB RAM and root; "with less RAM the engine keeps fewer experts in memory and reads the rest from storage, so it is slower." |
| **smolmaxxing** (2026) <https://github.com/hyperionaidev/smolmaxxing/blob/main/docs/phone.md> | OnePlus Nord CE 2 (Dimensity 900, 7.4 GB, ~3 GB free, UFS 2.2, no root) | Custom MoE pager for llama.cpp: expert pool per layer in RAM, rest read from flash, routing bias | Qwen3.6-35B-A3B (35B/3B): 4.9 tok/s exact, 5.7 with +0.7% perplexity, 4.8 GB peak RSS; Qwen3-Next-80B-A3B: 2.6-3.1 tok/s, ~5 GB RSS. |
| **vollie** (2026) <https://github.com/hoeio/vollie/blob/main/docs/overview.md> | Snapdragon 888, 8 GB | 7B MoE Granite-4.0-H-Tiny, 3.1 GB experts mmap'd, ~2.1 GB page cache | 354-1,181 major page faults/token before prefetch; 6.1-11.8 tok/s after prefetching routed experts together; final 20.5 tok/s after kernel work. |
| **Geode Qwen4 packs** <https://huggingface.co/Maximilian228/Geode-Qwen4-35B-A3B> | Phones 12 GB+; NPU pack claims Hexagon v73+ (8 Gen 2 and newer) | Experts read from flash, n-gram rows read per token; NPU-only engine | RedMagic 10 Pro (8 Elite, 16 GB): NPU pack 824 tok/s prefill / 28 tok/s decode. Requirement: 12 GB RAM or more (16 better). No 8 GB result. |
| **MobiInfer Android** (2026-12-20) <https://github.com/IPADS-SAI/Mobiinfer-Android> | Snapdragon 8 Elite / 8 Elite Gen 5 / Gen 6 only | NPU engine, experts streamed from flash with prefetch, speculative decoding | 8 Elite Gen 5, 16 GB: 45-77 tok/s; "4 GB low-memory tier" 24.3 tok/s on NPU. Pure CPU mmap fallback on a 16 GB phone: **0.68-1.51 tok/s** (Qwen3.5-35B standard GGUF). |
| **BigMoeOnEdge issue #927** (2026-12-18) <https://github.com/Helldez/BigMoeOnEdge/issues/927> | POCO F7 (SD 8s Gen 4, 12 GB, Android 17) | Android app loading Qwen4 Unbound Q4_K_M (34.3 GiB) | **Negative result:** loading rebooted the whole phone (both with HTP and without). Cause: the plan counted on reclaiming memory that could not be reclaimed and pinned dense weights. Fixed in v0.58.0 (PR #929). Lesson: unreclaimable/pinned buffers, not the file size, can reboot Android. |
| **TensorFold issue #6714** (2026-12-06) <https://github.com/ashhart/TensorFold/issues/6714> | Target 8-16 GB phones | Experts and PLE rows streamed from flash | Cites an unverified third-party demo of Qwen4 2-bit GGUF on an iPhone 16 Pro in 8 GB RAM at ~80% of original accuracy. No Android result yet. |

No dated report was found of Qwen4-35B-A3B running on a Snapdragon 8 Gen 2
(SM8550) or in 8 GB of RAM on Android. The closest 8 GB-class data point is the
unverified iPhone claim and the AtomicChat 8 GB Linux limit run (8.26 tok/s on a
16-thread EPYC). The phone projects that do publish numbers (hexqwen, qwen4-phone,
Geode, MobiInfer) all require 12 GB or a newer SoC.

### Memory-mapped weights and Android limits

- A native binary run from `adb shell` / root in `/data/local/tmp` is not bound
  by an Android app heap limit; only total RAM, `lmkd` and the kernel limit it.
  Termux is an app: same native heap freedom, but Android can kill it in the
  background and it is a normal app for `lmkd` (Jonathan's Blog 2026-10-23
  <https://jonathansblog.co.uk/running-local-llms-on-android-with-llama-cpp-in-termux>).
- `mmap` file-backed pages become resident in RSS as touched, but are clean and
  reclaimable; they do not count as anonymous memory. `mlock` or copied expert
  buffers are unreclaimable and are what get a process killed or, in the POCO
  case, reboot the phone.
- smolmaxxing (above) reports the `adb shell` user on its phone is not
  OOM-killed and can `mlock` without limit, and can use ~5 GB if Android gives
  back its caches. That is one phone, not rtwo; treat as an upper-bound hint.
- Android docs on page cache/kswapd/lmkd:
  <https://developer.android.com/topic/performance/memory-management>,
  <https://developer.android.com/topic/performance/memory/guide/kswapd-lmkd-interaction>,
  <https://source.android.com/docs/core/perf/lmkd>.
- Root helps in four concrete ways: (1) `mlock` the dense working set if needed,
  (2) adjust the process's `oom_score_adj`, (3) drop page caches between test
  runs (`/proc/sys/vm/drop_caches`) for repeatable numbers, (4) create a UFS
  swap file or tune zram. It does not add RAM and does not make mmap pages free.
  The existing 5.35 GiB zram already handles anonymous swap; a UFS swap file
  mainly adds latency and flash wear, and does nothing for file-backed expert
  or engram pages.

---

## 5. Honest memory math for this phone

### Phone facts (from repo measurements, 2026-12-21)

- `MemTotal` 7,479,660 kB = **7.13 GiB**.
- `MemAvailable` after debloat ~3,944 MB ≈ **3.85 GiB** idle (3.52 GiB before
  debloat). `dumpsys meminfo`: used 3,125 MB, free 4,678 MB.
- `SwapTotal` 5,609,740 kB = **5.35 GiB** (zram).
- Practical ceiling for a new process from `docs/qwen-fit.md`: ~2.5 GB steady
  RSS comfortable, ~3.2 GB practical ceiling; up to ~4-4.5 GB is possible if
  Android gives back caches and background apps die, but that is risky. The
  POCO F7 reboot shows what happens when a plan assumes reclaimable memory is
  guaranteed.

### Working for UD-IQ1_S (21.27 GB file, the smallest build)

Part 1 (on disk): 9.75 GB. Part 2 (engram, on disk): 11.52 GB (IQ4_NL).

**Must be resident to compute one token (dense path):**

| Item | Size | Source / estimate |
|---|---:|---|
| Dense: attention, DeltaNet, shared expert, HC, norms, output head, embedding rows | ~1.66 GB | 9.75 − 7.6 (routed experts) − 0.49 (MTP, skipped) |
| Runtime / compute buffers | ~0.3-0.5 GB | estimate; Hackernoon saw 5.1 GB working memory at 64K ctx on x86, phone at 512-1024 ctx should be much less |
| KV cache (10 QSA layers, 2 KV heads, 256 dim, K+V, FP16) = 20 KiB/token | 10 MiB at 512, 40 MiB at 2K, 80 MiB at 4K | 10 x 2 x 256 x 2 x 2 bytes = 20,480 B/token; matches ImportStatic |
| DeltaNet fixed state (30 layers) | ~62 MB | OdeenChang discussion #33665 |
| Indexer keys | ~1.4 KB/token (0.7-6 MB) | Geode card |
| **Resident subtotal (without expert cache)** | **~2.0-2.3 GB** | |

**What can live on UFS:**

- The whole 11.52 GB engram table (lazy-mapped; 16 random pages/token, plus
  whatever page cache a session accumulates: 61 MB at 1K tokens, 231 MB at 4K,
  857 MB at 16K, 1.6 GB at 32K).
- Routed experts: 7.6 GB total (0.74 MB each; 320 picks = 237 MB/token if no
  cache hits).
- MTP layer 0.49 GB (not needed unless trying speculative decoding).
- Vision encoder (not needed for text).

**Budget within ~3.8 GiB available (3.4-4.0 GB usable with headroom):**

```
Total available (idle)            ~3.85 GiB = ~4.1 GB
- dense resident                    1.66 GB
- runtime + KV/state (1K ctx)      0.35-0.55 GB
= left for expert hot cache +
  page cache (engram + experts)     ~1.9-2.1 GB
- leave ~0.5-0.8 GB for Android     (headroom)
= realistic expert/page-cache RAM   ~1.1-1.6 GB
```

- An expert cache of 1.5 GB holds `1.5 / 7.6 = 20%` of the routed experts.
  Routing skew is not known for Qwen4; if hotness is Zipf-like a 20% cache could
  catch maybe 30-50% of picks (guess), i.e. 120-165 MB/token of flash reads.
  If hotness is flat, a 20% cache catches only 20%, i.e. ~190 MB/token.
- Enigma table page cache at short context (512-2K tokens) needs only ~30-120
  MB. At 32K tokens it wants 1.6 GB and will evict expert pages.
- With a 4.0 GB process ceiling (Android under pressure) the expert cache could
  reach maybe 2.0 GB (26% of experts) but risks `lmkd` killing user apps.

### What must be resident for one token, restated

- Always resident in RAM: dense path (~1.66 GB), runtime buffers, KV/state, and
  the rows of expert weights that are currently hot. That is ~2.1-3.4 GB total.
- On UFS and only read when used: 11.52 GB engram table, 7.6 GB routed experts
  (minus hot cache), 0.49 GB MTP, vision encoder.

### Per-token I/O summary (UD-IQ1_S)

| Component | Bytes read per token | Kind |
|---|---:|---|
| Dense weights from RAM | ~1.66 GB | sequential from RAM, not disk |
| Routed experts from UFS (cache misses) | 237 MB x (1 - hit rate); ~120-190 MB at 20% cache | 0.74 MB random reads, 320 of them |
| Engram rows from UFS/page cache | <= 64 KiB new pages (16 x 4 KiB), less with reuse | 16 random 72 B rows |
| KV/state | negligible I/O | RAM |

### Realistic speed range (guess, not measured on rtwo)

- **Compute/bandwidth floor** (all experts in RAM): ~35-50 ms/token for 1.66 GB
  dense read at 48 GB/s (S24 Ultra measurement) plus matmul overhead on 6 big
  cores; ceiling ~15-25 tok/s. SM8550 is close to SM8650 in memory bandwidth
  (67.2 GB/s peak), so use 15-25 tok/s as an optimistic ceiling.
- **Flash misses**: 120-190 MB/token. At 1.5-3 GB/s effective expert read
  bandwidth (parallel reads, QD>=4, UFS 4.0 proxies) that adds 40-125 ms/token
  if overlapped well with compute; if reads serialize on page faults, it can be
  several times worse.
- **Estimate:** **2-6 tok/s** with short context (512-2K) and a warm expert/page
  cache, **1-3 tok/s** when the page cache is churning, and **well under
  1 tok/s** during long prompt processing or with a cold cache. This is in the
  same order as the 8 GB Linux limit run (8.26 tok/s on 16 fast EPYC cores with
  a faster SSD and no Android) scaled down for a phone CPU and 6-7 threads.
- **Prompt processing** is the worst part: 1,000 prompt tokens touch ~61 MB of
  engram pages plus expert reads for each token's routes. hexqwen on an S24
  Ultra took 96 s for a 1,050-token prompt (~10.9 tok/s). On rtwo expect tens of
  seconds to minutes for 1K tokens and minutes for a 10K-token agent system
  prompt. Keep prompts short.
- **Thermals**: sustained CPU decode throttles after ~10-20 s on this class of
  phone (hexqwen saw 3.3 -> 1.6-2.0 GHz after ~12 s). Expect long generations to
  slow down.

### Quality at the smallest quant

UD-IQ1_S is close to the edge: 80.10% same top token as BF16, 89.6% accuracy
(-5.8 vs BF16) in Unsloth's table; Unsloth warns small quants "sometimes loop"
and recommends `min_p=0.01`, `presence_penalty=1.5`. UD-IQ2_XXS is 84.0% top-1
and 93.6% accuracy but its body is 11.88 GB (more streaming). If IQ1_S works,
the user should expect weaker reasoning and occasional repetition; the OpenCode
agent test at IQ2_XXS (HackerNoon) still passed 17/17 unseen tests, so 2-bit is
usable, 1-bit is the risk.

---

## 6. Does the Hexagon NPU route (docs/npu-path.md) help?

- **Memory budget: no change.** On SM8550 the Hexagon HTP v73 uses the same
  LPDDR5X as the CPU and GPU. NPU buffers come from shared DDR via RPCMEM and
  count against the same 7.13 GiB `MemTotal` and `MemAvailable`. There is a
  32-bit NPU virtual address window (~2-3.5 GB; v73 maps <= 2 GiB per HAP_mmap
  per the harmony-hexagon-v81 device matrix
  <https://github.com/midhatn/harmony-hexagon-v81/blob/main/docs/SUPPORTED_DEVICES_MATRIX.md>),
  which is a mapping limit, not extra memory. So the NPU cannot hold weights
  outside RAM; it only moves compute off the CPU.
- **What the NPU could help with:** the dense path (1.66 GB/token of attention,
  DeltaNet, shared expert, head) is the largest per-token read, and hexqwen
  offloaded exactly that to the NPU (plus shared expert) to reach ~9 tok/s on an
  S24 Ultra. On v73, `docs/npu-path.md` lists ggml-hexagon as experimental with
  Qwen Q4_0 up to ~2B reported; 4B+ hits `dspqueue_read` errors on v73
  (issue #26123, 2026-07-25), and hexqwen's NPU module is written for v75, not
  v73. Geode's NPU-only Qwen4 pack claims v73+ but requires 12 GB RAM, and
  MobiInfer requires 8 Elite or newer. There is no published v73/8 GB Qwen4 NPU
  path. Offloading the dense part to the NPU is a possible later speed-up, not
  something available first.
- **As an MTP / speculative draft:** the MTP head is one extra layer that shares
  the main model's token embedding and output head (248,320 rows, 0.35-0.5 GB),
  and its experts share the main routing. On phones that stream experts from
  flash, drafts *cost* extra expert reads: hexqwen measured MTP slower (6.0-7.6
  vs 8.4 tok/s) because two consecutive tokens share only ~25% of experts;
  MobiInfer uses a separate small draft model (DFlash2) with speculative
  verification, not the MTP layer as a standalone NPU draft. On a CPU-only
  phone, MTP depth 1 was ~5% faster in one x86 test (penglei) and crashed in
  another (HackerNoon). Running the MTP head on the NPU would still need the
  main model to verify the draft tokens, so it does not reduce the 16-rowing
  engram or the expert streaming. **Verdict:** the NPU does not help Qwen4 on
  this phone today; a future v73 engine could use it for the dense path, which
  would raise decode speed, not memory capacity.

---

## 7. Concrete test plan on the real phone (cheapest to heaviest)

Nothing here has been run. All steps keep the phone's data; no partition is
changed; flash reads only. Use `/data/local/tmp` (not `/sdcard`/FUSE) for model
files. Keep Magisk Shell root available for measurement. Stop background apps,
keep the screen on, plug the charger in.

### Step 0: baseline storage measurement (no model, 10 min)

- Push a 2 GB test file to `/data/local/tmp` and run `fio` (or a small O_DIRECT
  read benchmark) for: 8 MB sequential read, 1 MB random read at QD1/QD4/QD16,
  4 KiB random read at QD1/QD16. This replaces the Xiaomi 13/S24 proxies with
  rtwo numbers.
- Expected: if UFS 4.0 behaves like other SM8550/SM8650 phones, ~3-4 GB/s
  sequential, ~2-4 GB/s 1 MB random at QD>=4, ~100 us per 4 KiB read.
- Also record idle `MemAvailable`, `SwapTotal`, `dumpsys meminfo`.

### Step 1: smallest build, lazy engram, short context (first real test)

- Build llama.cpp arm64 (Android NDK on the Fedora host, or Termux), copy
  `llama-cli`/`llama-server` and libs to `/data/local/tmp/qwen4/bin` (see
  `docs/qwen-fit.md` for the build commands) with `-DGGML_CUDA=OFF`.
- Download Unsloth `UD-IQ1_S` part 1 (9.75 GB) and part 2 (11.52 GB), check
  hashes, push both to `/data/local/tmp/qwen4/models`. 21.3 GB free on `/data`.
- Run:
  ```sh
  ./llama-cli -m .../UD-IQ1_S-00001-of-00002.gguf \
    --load-mode mmap --lazy-mode on \
    -ot per_layer_token_embd=CPU \
    -c 512 -t 6 -ngl 0 --no-mmproj \
    --reasoning off -n 32 --temp 0 -p "Write a Python function is_palindrome."
  ```
  (Use `llama-server` if `llama-cli` is awkward; the flags are the same.)
- RAM needed: ~2.0-2.3 GB resident + up to a few hundred MB page cache; should
  fit in 3.85 GiB available. Expected wall: minutes (first token tens of
  seconds, 32 tokens at 1-5 tok/s guess).
- Measure: wall time and tok/s; `MemAvailable` before/after; `dumpsys meminfo`;
  `/proc/<pid>/status` `VmRSS`; `/proc/vmstat` `pgmajfault` delta over the run;
  `/proc/diskstats` sectors read on the phone's block device during the run;
  `dmesg` for lmkd/low-memory kills. Run once cold (drop caches as root before)
  and once warm (same prompt again) to see the page-cache effect.
- Pass condition: completes 32 tokens without the phone rebooting or Android
  killing user apps. A slow number is still a valid result; record it.

### Step 2: tune the cheap knobs (same binary, 1-2 h)

- Try `-c 512` vs `-c 2048`; try a repeated prompt vs a new prompt; try
  `--reasoning off` and a 32-token cap to avoid thinking-token blowup.
- Try Unsloth's recommended small-quant sampling (`--min-p 0.01
  --presence-penalty 1.5`) to check for repetition loops.
- If `UD-IQ1_S` runs but looks broken (loops, nonsense), try `UD-IQ2_XXS`
  (11.88 GB body; more streaming, expected slower, quality check). Do not go
  larger first; UD-IQ3_XXS is 17.2 GB and would spend most tokens faulting.
- MTP: only after Step 1 works, add `--spec-type draft-mtp --spec-draft-n-max 1`
  and compare. Expect little or no gain (and possibly extra expert reads); drop
  it if slower. Do not try depth 2/3 first.
- Optional: `--spec-draft-n-max 1` with MTP costs +0.49 GB touched pages; if RAM
  is already tight, skip.

### Step 3: expert cache / pager (needs a custom or newer build, hours)

- Try the merged `--moe-cache-host-mib` / `--moe-cache-mib` path only if a GPU
  backend is used; on CPU-only, confirm in the log whether the host tier is
  active before trusting it. `LLAMA_MOE_CACHE_DIRECT_IO=1` is documented for
  device uploads; test it, do not assume it changes CPU-only decode.
- Better: a small pager like hexqwen/off-grid's approach (keep a per-layer LRU
  of hot experts in RAM, read misses with parallel O_DIRECT reads, prefetch next
  layer). RAM needed: same budget (~1.5-2 GB for cache); expected wall: a few
  seconds faster per 128 tokens if page faults are the bottleneck, but this is a
  research build (hours/days).
- `mlock` the dense path only (e.g. a root helper or `--load-mode mmap+mlock` on
  a small tensor set) to stop the kernel evicting the 1.66 GB dense part; keep
  anonymous pinned memory below ~1 GB so Android does not reboot (POCO lesson).

### Step 4: swap / zram last (only if anonymous memory thrashes)

- Current zram is 5.35 GiB. A UFS swap file (e.g. 4-8 GB on `/data`) can be
  created with root (`dd`, `mkswap`, `swapon`). Expected gain: small for
  file-backed expert/engram pages (they are already reclaimable page cache and
  do not use swap); some help if runtime/anonymous buffers spill. Costs: flash
  wear, extra I/O competing with expert reads, heat. Test only after Steps 1-3.
- Do not disable zram or change `lmkd` settings unless measuring a specific
  effect.

### What each step needs and the expected wall

| Step | RAM needed | Time / wall | Risk |
|---|---|---|---|
| 0. fio storage | none | ~10 min | none |
| 1. IQ1_S lazy, 512 ctx | ~2.0-2.6 GB resident + page cache | minutes for 32 tokens (guess 1-5 tok/s) | Android kills background apps; phone warm |
| 2. tuning / IQ2_XXS / MTP | same, +0.5 GB for IQ2 body streaming | 1-2 h | slow prompts; possible app kills |
| 3. expert pager / mlock dense | ~2.5-3.4 GB | hours to build, minutes to run | if pinned memory too big, Android lag/reboot (POCO case) |
| 4. UFS swap | same | minutes | flash wear, heat; likely small gain |

---

## 8. Build for the phone test (done 2026-12-21 on the Fedora host)

Nothing was pushed to the phone in this turn. The phone is with another chat.

### Disk space checked before starting

| Host | Free before | Free after model download |
|---|---:|---:|
| Windows PC: `C:` | 332 GB | - |
| Windows PC: `D:` | 3.2 TB | - |
| Fedora `192.0.2.10`: `/home` | 223 GB | 203 GB |
| Phone `PHONE_SERIAL`: `/data` (read with `adb shell df -k /data`) | 380,745,356 KiB = 363 GiB (465G size, 101G used, 22% used) | - |

The model was downloaded to the Fedora host (`/home/user/models/qwen4-35b-a3b/UD-IQ1_S`).
Only Hugging Face URLs were used:
`https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ1_S/...`
with `curl -L -C - --retry 5 --retry-delay 5 -o <file> <url>`.
No license or account was accepted; the repo is public and not gated.

### Model files (real size and SHA256 after download)

| File | Bytes | SHA256 | HF metadata SHA256 |
|---|---:|---|---|
| `Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf` | 9,752,076,384 | `4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee` | `4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee` |
| `Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| Total | 21,272,334,624 (21.27 GB) | | |

Both `sha256sum` values match the Hugging Face API tree metadata
(`https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ1_S`).

### llama.cpp source and build

- Source: `/home/user/src/llama.cpp` on Fedora, branch `master`, commit
  `30b3543c9438d7a05f3e085a2e232e2b071ad974` (2026-12-21T21:58:22+01:00,
  "ggml: name split host weight copies <backend>#<weight>#s<split> (#34482)").
  `llama.cpp version: 1.2.0-dev`, `ggml version: 1.3.0`. The only dirty item
  was the untracked `CMakeUserPresets.json`.
- Toolchain: existing Podman image `ghcr.io/snapdragon-toolchain/arm64-android`
  (image ID `d4f828389f8a`), which has `/opt/android-ndk-r29`, Clang 21,
  CMake, Ninja. No Qualcomm account, no Hexagon SDK, no OpenCL, no NPU.
- Build dir: `/home/user/src/llama.cpp/build-android-cpu-qwen4` (separate from
  the other chat's `build-android`).
- Exact command (CPU only, Android arm64, static llama/ggml libraries):

  ```sh
  ssh user@fedora-host 'podman run --rm -v /home/user/src/llama.cpp:/src:Z -w /src d4f828389f8a bash -lc "
    cmake -S . -B build-android-cpu-qwen4 -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_TOOLCHAIN_FILE=\$ANDROID_NDK_ROOT/build/cmake/android.toolchain.cmake \
      -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
      -DCMAKE_C_FLAGS=\"-march=armv8.7a+fp16+dotprod+i8mm -fvectorize -ffp-model=fast -fno-finite-math-only\" \
      -DCMAKE_CXX_FLAGS=\"-march=armv8.7a+fp16+dotprod+i8mm -fvectorize -ffp-model=fast -fno-finite-math-only\" \
      -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DLLAMA_OPENSSL=OFF \
      -DLLAMA_CURL=OFF -DGGML_CUDA=OFF -DGGML_HEXAGON=OFF -DGGML_OPENCL=OFF \
      -DBUILD_SHARED_LIBS=OFF
    cmake --build build-android-cpu-qwen4 --target llama-cli llama-server llama-bench -j 8"'
  ```

  The configure output confirmed `HAVE_DOTPROD - Success`,
  `HAVE_MATMUL_INT8 - Success`, `HAVE_FMA - Success`,
  `HAVE_FP16_VECTOR_ARITHMETIC - Success`; SVE/SME failed (expected on
  SM8550). A first configure without `-march=armv8.7a+fp16+dotprod+i8mm`
  disabled dotprod/i8mm/fp16; it was rebuilt with the flags above.
- Built binaries in `/home/user/src/llama.cpp/build-android-cpu-qwen4/bin/`
  (file reports: `ELF 64-bit LSB pie executable, ARM aarch64, ... for Android 28,
  built by NDK r29`):

  | Binary | Bytes | SHA256 |
  |---|---:|---|
  | `llama-cli` | 203,156,192 | `8027f75933e56b3015040901fcc51b07583a58d0bf74e4f7479079a1283a4cad` |
  | `llama-server` | 200,779,040 | `9e1c89fa87be3d480f5b1d0c17ae59d5908060fbde0f69bc631aab608811ecb5` |
  | `llama-bench` | 130,174,672 | `e370e9e037c785de9edfaaef19944930cefb1d2a88288c0ec8c39c22798d64c9` |

  `BUILD_SHARED_LIBS=OFF`, so no `.so` files are needed on the phone.

### Phone space check (read-only adb, no write)

- `adb devices -l` on the Fedora host showed
  `PHONE_SERIAL device usb:1-1 product:rtwo_gu model:motorola_edge_plus_2023 device:rtwo`.
- `adb shell df -h /data` showed `/dev/block/dm-61 465G 101G 363G 22%`.
  `adb shell df -k /data` showed `487248876 1K-blocks`, `106372448` used,
  `380745356` available (363 GiB).
- The two shards need 21.27 GB (19.8 GiB). They fit with about 343 GiB left.
  No removal is needed. Current `/data/local/tmp` contents (read only):
  `dalvik-cache`, `mp`.
- Note: `/data` is shown as `/data/user/0` in the adb shell mount view; the
  free-space figure is the `/data` partition.

## 9. Exact phone run commands (prepared, not run)

Run these from the Fedora host (it has the model and `adb` at
`/home/user/platform-tools/adb`). Nothing below has been executed yet.

### 9.1 Push binary and model (do this in the phone chat when it is free)

```sh
ADB=/home/user/platform-tools/adb
$ADB -s PHONE_SERIAL shell mkdir -p /data/local/tmp/qwen4/bin /data/local/tmp/qwen4/models
$ADB -s PHONE_SERIAL push /home/user/src/llama.cpp/build-android-cpu-qwen4/bin/llama-cli /data/local/tmp/qwen4/bin/llama-cli
$ADB -s PHONE_SERIAL push /home/user/src/llama.cpp/build-android-cpu-qwen4/bin/llama-server /data/local/tmp/qwen4/bin/llama-server
$ADB -s PHONE_SERIAL shell chmod 755 /data/local/tmp/qwen4/bin/llama-cli /data/local/tmp/qwen4/bin/llama-server
$ADB -s PHONE_SERIAL push /home/user/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf /data/local/tmp/qwen4/models/
$ADB -s PHONE_SERIAL push /home/user/models/qwen4-35b-a3b/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf /data/local/tmp/qwen4/models/
$ADB -s PHONE_SERIAL shell 'df -h /data; ls -l /data/local/tmp/qwen4/models
  sha256sum /data/local/tmp/qwen4/models/*.gguf'
```

Expected on-phone hashes are the two SHA256 values in section 8. The GGUF
split is automatic in llama.cpp: **there is no split flag to pass**. Keep both
shards in the same folder with their exact names and open shard `00001-of-00002`
with `-m`; llama.cpp finds `00002-of-00002` from the GGUF header. Do not merge
them.

### 9.2 One-shot test run (512 context, 6 threads, no MTP, non-thinking)

Close background apps, plug in the charger, keep the screen on. Take a
before-snapshot first:

```sh
$ADB -s PHONE_SERIAL shell 'grep -E "MemTotal|MemAvailable|SwapTotal|SwapFree" /proc/meminfo; dumpsys meminfo | head -20'
```

Start the run in one terminal (write the log to the phone's `/data`):

```sh
$ADB -s PHONE_SERIAL shell 'cd /data/local/tmp/qwen4 && ./bin/llama-cli \
  -m models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf \
  --load-mode mmap --lazy-mode on \
  -ot per_layer_token_embd=CPU \
  -c 512 -t 6 -ngl 0 --fit off --no-mmproj \
  --reasoning off --temp 0 --seed 1 -st -n 32 \
  -p "Write a Python function is_palindrome." \
  2>&1 | tee /data/local/tmp/qwen4/run-01.log'
```

- `-m ...00001-of-00002.gguf` loads both shards automatically.
- `--load-mode mmap --lazy-mode on` reads the n-gram table from disk on demand.
- `-ot per_layer_token_embd=CPU` keeps that table on the CPU side (not a GPU).
- `-c 512` short context, `-t 6` big cores, `-ngl 0` CPU only, `--fit off`
  stops llama.cpp from changing memory settings on its own, `--no-mmproj` skip
  vision, `--reasoning off` non-thinking, `-st` single turn, `-n 32` tokens.
- No `--spec-type draft-mtp` (no MTP). No `--moe-cache-*` on this first run.

### 9.3 Measurements while it runs (second terminal)

```sh
# process id (may be llama-cli or a thread child; check both)
$ADB -s PHONE_SERIAL shell 'pidof llama-cli; pid=$(pidof llama-cli); echo PID=$pid'

# page faults from /proc/<pid>/stat: field 10 = minflt (minor), field 12 = majflt (major, disk faults)
$ADB -s PHONE_SERIAL shell 'pid=$(pidof llama-cli); awk "{print \"minflt=\" \$10, \"majflt=\" \$12}" /proc/$pid/stat'

# storage bytes read per token: read_bytes is real block-device reads, rchar is all read() bytes
$ADB -s PHONE_SERIAL shell 'pid=$(pidof llama-cli); cat /proc/$pid/io'

# RSS (VmRSS, VmHWM) and file/anonymous split
$ADB -s PHONE_SERIAL shell 'pid=$(pidof llama-cli); grep -E "VmRSS|VmHWM|RssFile|RssAnon" /proc/$pid/status'

# RSS/PSS as Android reports it
$ADB -s PHONE_SERIAL shell 'dumpsys meminfo $(pidof llama-cli) | head -40'

# system memory left
$ADB -s PHONE_SERIAL shell 'grep -E "MemAvailable|Cached|SwapFree" /proc/meminfo'
```

Run the same `/proc/$pid/stat`, `/proc/$pid/io`, `VmRSS`/`dumpsys` and
`MemAvailable` commands right before the run and again after it ends (or once
per second during the run from a host loop). Compute:

- major page faults per token = delta `majflt` / 32 generated tokens
- disk bytes per token = delta `read_bytes` / 32 (use `rchar` for logical reads,
  including page-cache hits; `read_bytes` for real flash traffic)
- RSS peak from `VmHWM`, resident at end from `VmRSS`
- `MemAvailable` low point and after-run value

Also capture the timings llama-cli prints at the end (prompt eval time and
`eval time` tokens/s). Run the same command once more with the page cache warm
(same prompt) and compare `majflt` and tok/s.

### 9.4 First real phone run (2026-12-21, done)

- Pushed to the phone with USB adb (37-38 MB/s): binaries to
  `/data/local/tmp/qwen4/bin/`, both UD-IQ1_S shards to
  `/data/local/tmp/qwen4/models/` (names unchanged). On-phone `sha256sum`
  matches section 8 for both shards and both binaries.
- `/data` free space: **452G before** (`df -h`: 473,865,324 KiB avail) and
  **432G after** (`df -h`: 452,649,596 KiB avail). The push used 21.2 GB.
- Run: exactly the section 9.2 command (512 context, 6 threads, `-n 32`,
  `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`). It did not
  run out of memory and was not killed; PID 9544 stayed alive until we sent
  SIGINT after ~8 tokens.
- Results:
  - Model load + prompt to first token: about 4 min 10 s after start (model
    load about 3.5 min, prompt 0.2 t/s).
  - Generation: ~10 tokens in ~7.5 min, about **40 s per token, ~0.02-0.03
    token/s**. llama-cli printed `[ Prompt: 0.2 t/s | Generation: 0.0 t/s ]`.
    Text reached: `# Palindrome Checker\n\nHere's a Python function`.
  - Storage reads: `read_bytes` 48.2 GB at first token to 114.0 GB at stop ->
    **~6.6 GB read per generated token** (209,000 major faults per token).
    Total `read_bytes` for the whole run: 114 GB.
  - Peak memory: `VmHWM` 5,096,036 kB (4.86 GiB) during load; `VmRSS` during
    generation 1.3-1.8 GB. `MemAvailable`: 4,321,320 kB before, low 3,402,012
    kB (3.24 GiB) during generation, 5,017,248 kB after.
  - Side effect: lowmemorykiller killed background apps (verizon.mips.services,
    com.motorola.msimsettings, com.motorola.carriersettingsext,
    com.google.android.carrier, com.motorola.ccc.ota, a Magisk process) with
    reasons "kswapd is busy and watermark low" and "direct reclaim". The
    model process itself was not killed. `dmesg` was permission denied as
    shell; logcat showed the kills.
- Why it is so slow: each token touches about 6.6 GB of the 21 GB file again,
  because the ~3.5 GB page cache cannot hold the 7.6 GB routed experts plus the
  engram rows. It is flash-read bound (about 150-170 MB/s while generating),
  not CPU bound. Context 256 or 4 threads will not fix this; a smaller expert
  cache or a different pager is needed.
- After the run: Wi-Fi adb re-enabled with `adb tcpip 5555` and connected at
  `192.0.2.20:5555` (USB stays connected). `/data/adb/service.d/`,
  `/data/local/tmp/llama`, `/data/local/tmp/models` were not touched.

## 10. Verdict

- **Feasible?** Yes, in a limited form. The earlier "21 GB vs 7 GB, impossible"
  conclusion was wrong. UD-IQ1_S has only a 9.75 GB body, of which ~1.66 GB
  dense must stay in RAM; the 11.52 GB n-gram table and 7.6 GB routed experts
  can stream from UFS with llama.cpp's lazy PLE and mmap/hot-cache mechanisms.
  This phone's ~3.8 GiB available can hold the dense path plus a small (~1.5 GB)
  expert cache. It is **not** a comfortable or fast experience, and it is
  **unproven on SM8550 / 8 GB** - no published run exists on this class of
  phone.
- **Main risk:** memory pressure and flash-read latency, not model size. The
  page cache for the engram grows with conversation length (up to 1.6-4.4 GB),
  evicting the dense weights and expert cache; mmap page faults serialize; and
  pinning too much memory can make Android lag, kill apps, or (as seen on a
  12 GB POCO F7) reboot. Thermal throttling will slow sustained output.
- **Smallest build to try first:** **Unsloth `UD-IQ1_S`** (21.27 GB total:
  9.75 GB body + 11.52 GB IQ4_NL engram) with a recent llama.cpp arm64 build,
  `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`, `-c 512`,
  `-t 6`, no MTP, non-thinking, model files on `/data/local/tmp`.
- **What the user would notice:** the model loads and answers short prompts,
  but slowly (guess 1-5 tokens/s; first token can take tens of seconds), long
  prompts or long chats get much slower and risk killing background apps, the
  phone gets warm, and answers at 1-bit are noticeably weaker/looping compared
  with the full model (80% top-1 agreement, 89.6% accuracy). It is a
  proof-of-concept for a local 35B MoE on the phone, not a fast daily driver.
  If it works, `UD-IQ2_XXS` is the next quality step; the real upgrade path is a
  custom pager engine (hexqwen / off-grid style) or a newer phone with 12 GB
  RAM and a newer Hexagon.

## 11. Selective expert reads: patch, UFS ceiling, measurements (2026-12-21, second run)

### 11.1 What llama.cpp master (30b3543c9) offers today

Read from `common/arg.cpp`, `src/llama-moe-cache.*`, `docs/moe-cache.md` and checked with
`llama-cli --help` on the phone build:

| Flag / code | What it does | Use on CPU-only phone |
|---|---|---|
| `-lm, --load-mode auto\|none\|mmap\|mlock\|mmap+mlock\|dio` | How weights are read. `mmap` maps the GGUF. `dio` uses direct I/O. | `mmap` used; `dio` not tried. `mmap` sets `POSIX_FADV_SEQUENTIAL` on the whole file and `MAP_POPULATE` (when no lazy range), which reads the full 9.75 GB body at load and causes large readahead around each expert page fault. |
| `-lzm, --lazy-mode on\|auto\|off` | Row-on-demand for tensors marked `TENSOR_READ_LAZY` (the Qwen4 PLE table). Places those ranges with `MADV_RANDOM` and skips prefetch. | Used as `--lazy-mode on` for the 11.52 GB n-gram table. It does not apply to experts. |
| `-ot, --override-tensor <regex>=<buffer type>` | Moves matching tensors to another backend buffer type (e.g. `=CPU`, `=CUDA0`). On this CPU-only build there is only the CPU buffer type, so it cannot split experts between disk/RAM. With mmap on, `=CPU` only picks CPU extra buffer types (repack) and warns to use `--load-mode none`. | `-ot per_layer_token_embd=CPU` is a no-op for placement; it only avoids a GPU buffer type. |
| `-cmoe, --cpu-moe`, `-ncmoe, --n-cpu-moe N` | Keep all / first N layers' `ffn_.*_exps` weights in CPU memory instead of a GPU. | No effect in a CPU-only build (`-ngl 0`, no GPU backend): all layers already use the CPU buffer. Measured below. |
| `--moe-cache-mib N`, `--moe-cache-cpu-share F`, `--moe-cache-fit` | MoE cache in **device (GPU) memory** for experts kept in host RAM; misses are uploaded or computed on CPU (PRs #29887, #30966, #34318). Docs: `docs/moe-cache.md`. | Needs a device backend. There is no CPU-only host expert cache in master. |
| `--repack / -nr, --no-repack` (default on) | Repack supported quant types (Q4_0, Q4_K, Q5_K, Q6_K, IQ4_NL, ...) into anon RAM copies for faster matmul. | On at load: explains ~1.4 GB RssAnon and ~1.4 GB load read. IQ1_S/IQ2_XXS experts are not repacked. |
| Pinned host expert pages, PR #31122 (GPU/CUDA `GGML_CUDA_REGISTER_HOST`), expert prefetch | Only for CUDA host registration; no CPU expert prefetch flag. | Not usable. |

Result: master has no per-expert mmap, no CPU-only expert cache and no CPU expert
prefetch. By source, CPU `ggml_compute_forward_mul_mat_id` already skips experts
with zero rows (only the routed 8 of 256 are computed), and each expert slice is a
contiguous block: e.g. `blk.0.ffn_gate_exps.weight` is 52.4 MB for 256 experts,
205 KB per expert; gate+up+down = 192 MB per token for 8 experts x 40 layers. The
read pattern was wrong because mmap with sequential advice and no bulk read
faulted 4 KB pages of the whole file with big kernel readahead, not because it
computed all experts.

### 11.2 UFS read test on the phone (root, `/data`, shard 2 file, O_DIRECT)

Tool: `patches/ufs_test.c`, built for Android arm64 with NDK r29.

| Test | Throughput | IOPS |
|---|---:|---:|
| Sequential 1 MiB (O_DIRECT) | 1194 MB/s | 1138 |
| Sequential 1 MiB (buffered) | 1733 MB/s | 1653 |
| Sequential 256 KiB (O_DIRECT) | 897 MB/s | 3421 |
| Random 4 KiB | 17.7 MB/s | 4318 |
| Random 64 KiB | 185 MB/s | 2822 |
| Random 256 KiB | 518 MB/s | 1977 |

Ceiling math for one token (8 experts x 40 layers x 3 tensors x 205 KB = 192 MB):
if each expert is read as one contiguous ~205 KB slice at ~500 MB/s, read time is
about 0.38 s/token, a ceiling of about 2.6 token/s before compute and cache hits.
If the same bytes are faulted 4 KB at a time, 192 MB at 17.7 MB/s takes ~11 s/token.
A 1.5 GB RAM cache with 60% hit rate reads 77 MB/token -> ~0.15 s -> 6.5 token/s
read ceiling (likely compute-bound at 1-3 token/s).

### 11.3 Patch (`patches/qwen4-expert-pager.patch`)

Small, env-gated patch on top of commit 30b3543c9 (5 files, +77 lines):

- `LLAMA_MMAP_ADVICE=random` (or `normal`): in `src/llama-mmap.cpp` use
  `POSIX_FADV_RANDOM`, skip `MAP_POPULATE` and `MADV_WILLNEED` prefetch, and set
  `POSIX_MADV_RANDOM` on the mapping. No full-file read at load and no readahead.
- `LLAMA_EXPERT_POPULATE=1`: in `ggml/src/ggml-cpu/ggml-cpu.c`, inside
  `ggml_compute_forward_mul_mat_id`, for each routed expert (`matrix_row_counts > 0`)
  call `madvise(addr, len, MADV_POPULATE_READ)` on the page-aligned expert slice
  once per op (thread 0, before the compute barrier). One 205 KB bulk read per
  used expert instead of thousands of 4 KB page faults. Tested on the phone:
  `madvise(MADV_POPULATE_READ, 200KB) = 0` (works).
- `LLAMA_EXPERT_RAM_LAYERS=N`: in `llama-model-loader.*` and `src/llama-model.cpp`,
  expert tensors (`blk.<il>.ffn_*_exps.weight`, not `shexp`) of layers `0..N-1` are
  allocated in anonymous RAM and loaded with `read_raw`, not wrapped in the model
  mmap. Gives a knob for resident expert bytes: ~160 MB per layer.

Build (same container and flags as section 8, after `git apply patches/qwen4-expert-pager.patch`):

```sh
ssh user@fedora-host 'cd /home/user/src/llama.cpp && podman run --rm --security-opt label=disable \
  -v /home/user/src/llama.cpp:/src -w /src d4f828389f8a bash -lc \
  "cmake --build build-android-cpu-qwen4 --target llama-cli -j 8"'
```

Binary on phone: `/data/local/tmp/qwen4/bin/llama-cli-sel`.
Run command: same as 9.2 with env
`LLAMA_MMAP_ADVICE=random LLAMA_EXPERT_POPULATE=1 LLAMA_EXPERT_RAM_LAYERS=N`
(and `-n 8` for the short tests).

### 11.4 Results next to the 0.03 token/s run

Same prompt, 512 context, 6 threads, `-n 8` (text generated: `# Palindrome Checker` /
`Here's a`). Baseline = section 9.4 run (no env, old binary).

| Run | Tokens/s gen | Prompt t/s | read_bytes during gen, per token | Major faults per token | Peak VmHWM | Load time |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (old flags) | 0.02-0.03 | 0.2 | ~6.6 GB | ~209,000 | 5.10 GB | ~3.5 min |
| Patch, N=0 (selB) | **0.5** | 1.0 | ~31 MB | ~1 | 4.39 GB | ~84 s |
| Patch, N=4 (selC) | **0.6** | 5.3 | ~22 MB | ~280 | 4.61 GB | ~70 s |
| Patch, N=8 (selD) | **1.1** | 1.0 | ~26 MB | ~1,560 | 5.04 GB | ~84 s |
| Patch, N=0, `--n-cpu-moe 8` (selE) | 0.9 (warm cache) | 1.4 | ~20 MB | ~0 | 4.40 GB | ~67 s |

Notes: read_bytes/token is measured over the last 8 tokens; total read_bytes for
the whole run dropped from 114 GB (baseline) to 1.8-3.2 GB. Major faults are now
mostly minor faults (page-cache hits), so read_bytes and tok/s are the important
numbers. `--n-cpu-moe 8` on this CPU-only build behaves the same as N=0 with warm
cache (no buffer change); it does not pin experts in RAM. N=8 pinned ~1.3 GB anon
(RssAnon 1.73 -> 3.02 GB during load) and gave the best generation speed (1.1 t/s,
~37x baseline), but MemAvailable fell to 1.98 GiB and peak RSS was 5.04 GB; no
lowmemorykiller kills were logged for selB-selE. Run-to-run speed depends on how
much of the 9.75 GB shard 1 is already in page cache (selB 0.5 vs selE 0.9 t/s).

### 11.5 Custom pager design (needs its own chat)

If more speed is wanted, llama.cpp needs a small host expert pager engine; the
patch above is a stop-gap.

- **File layout:** keep the two GGUF shards. Dense weights (attention, DeltaNet,
  shared expert, embeddings, output head) stay as today (~1.7 GB, repacked to anon
  RAM). The 11.52 GB PLE table stays lazy (mmap + random, rows on demand). Expert
  tensors remain in shard 1; each expert slice is contiguous, 205 KB (gate, up) /
  270 KB (down) per layer.
- **Resident:** dense path (~1.7 GB repacked + ~0.35 GB embeddings/output) plus a
  1.2-1.5 GB expert cache in anonymous RAM (mlock or zram-safe), total ~3.2-3.6 GB.
  KV cache for 512 context is tiny.
- **Hot expert selection:** collect a routing trace once (ids of the 8 experts per
  layer for ~1k tokens of typical text; llama.cpp already has
  `LLAMA_MOE_CACHE_TRACE` for the GPU cache) and keep the top-K most frequent
  experts per layer (roughly K = cache_bytes / (40 layers * 680 KB)). Refill the
  cache by LFU/LRU on misses. Expect strong skew (typical MoE: 20-40% of experts
  carry most traffic), so 1.5 GB can hold ~55 experts per layer of 256.
- **Read path:** per token, for each layer, the CPU mul_mat_id gets the 8 routed
  ids; read each missing slice (205/270 KB) with `pread` (or O_DIRECT) in a small
  worker pool (2-4 threads), into a free cache slot, then point the op at the slot.
  Hits need no I/O. Never touch the file with 4 KB mmap faults.
- **Expected speed from UFS numbers:** misses per token at 60-70% hit rate = 60-80 MB;
  at ~500 MB/s (256 KB random) that is 0.12-0.16 s/token I/O, so read ceiling
  ~6-8 token/s; CPU compute for 3B active params at 6 threads is likely the limit
  at 1-3 token/s. Without any cache, ceiling is ~2.6 token/s (192 MB / 500 MB/s).
  The current patch already gets 1.1 token/s; a custom pager mainly removes the
  remaining populate stalls and protects the dense path from page-cache eviction.

## 11.6 Custom expert pager: implementation and measurements (2026-12-22)

Built and run on the same Fedora host and phone (rooted rtwo, Magisk,
Android 16). No flash, wipe, install, or change to `/data/local/tmp/llama`,
`/data/local/tmp/models`, `/data/adb/service.d/99-tuning.sh`, or USB/Wi-Fi adb.
Only `/data/local/tmp/qwen4` was written (new binary `bin/llama-cli-pager`,
`bin/monitor`, `run_one.sh`, `runs/`).

### What the patch does

`patches/qwen4-expert-pager-cache.patch` (1333 lines, applies to clean llama.cpp
commit `30b3543c9`; it contains the earlier `qwen4-expert-pager.patch` plus the
pager). New files `ggml/src/ggml-cpu/expert-pager.c` and `expert-pager.h`; small
hooks in `ggml-cpu.c`, `llama-model-loader.cpp`, `ggml-cpu/CMakeLists.txt`.

- **Resident vs lazy:** dense weights and the PLE stay as before. The pager is
  off unless `LLAMA_EXPERT_PAGER_MB` > 0, so the old env-gated patch still works.
- **Expert reader:** at load, `llama_model_loader` registers the 120 routed
expert tensors (`blk.<n>.ffn_{gate,up,down}_exps.weight`, MTP and shared expert
  excluded) with path, file offset, `nb[2]` slice size and expert count.
  Measured max slice is 303,104 bytes (stride), not 205/270 KB; 0.5/1.0/1.5 GB
  give 1729/3459/5189 fixed slots. An 8-thread pool reads a missing slice with
  `pread`, using O_DIRECT into a 4 KiB-aligned staging buffer (fallback to
  buffered `pread` if direct I/O fails) and copies it into an anonymous RAM
  arena (`mmap`). No mmap page faults for experts.
- **Eviction and routing trace:** `LLAMA_EXPERT_PAGER_POLICY=lru|lfu` (default
  lru). Slots in use are pinned. `LLAMA_EXPERT_PAGER_TRACE=<file>` writes one
  line per `mul_mat_id` call: tensor name, `n_tokens`, `n_ids`, and the expert
  ids; `patches/qwen4-routing-trace.txt.gz` is one 1.5 GB LRU run (954 lines,
  244 KB raw). Other knobs: `LLAMA_EXPERT_PAGER_WORKERS` (default 8),
  `LLAMA_EXPERT_PAGER_PREFETCH` (default 1), `LLAMA_EXPERT_PAGER_DIRECT`
  (default 1), `LLAMA_EXPERT_PAGER_DEBUG` (default 0).
  `LLAMA_EXPERT_PAGER_POLICY=pinned` with `LLAMA_EXPERT_PAGER_PIN_TRACE=<file>`
  pins the top 42 experts per tensor from a saved trace (5040 slots at 1.5 GB)
  and keeps 149 slots as LRU reserve. `LLAMA_EXPERT_PAGER_NOREAD=1` is a
  ceiling probe: it returns a mapped arena slot for every expert with no I/O
  (output is garbage, timings are valid).
  `LLAMA_EXPERT_PAGER_PREFETCH_PREV=1` (default off) queues each layer's
  previous-token routed ids for the next layer; it was tested and rejected
  (see below). `LLAMA_MMAP_ADVICE=random` is still
  used for the lazy PLE. On a cold cache the loader also prefetches non-expert,
  non-lazy tensors into page cache sequentially (`LLAMA_DENSE_PREFETCH`, default
  on with the pager); without this the first cold token spent ~48 s in 4 KiB
  random faults.
- **Prefetch:** when one of a layer's gate/up/down ops runs, the same 8 expert
  ids are queued for the other two tensors of that layer, and all slices of
  the op are queued together; the workers read the next tensors while the
  current matmul computes. **Next-layer prefetch is not implemented:** the
  next layer's routing does not exist until its router matmul runs, so its ids
  are unknown. This is the difference between the design's "next layer" and
  what the patch can do on a single token stream.
- **Build:** same Podman image and flags as section 11.3:
  `podman run --rm --security-opt label=disable -v /home/user/src/llama.cpp:/src -w /src d4f828389f8a bash -lc "cmake --build build-android-cpu-qwen4 --target llama-cli -j 8"`
  produced `/home/user/src/llama.cpp/build-android-cpu-qwen4/bin/llama-cli`
  (203,228,944 bytes), pushed as `/data/local/tmp/qwen4/bin/llama-cli-pager`.
  Run helpers and the on-phone monitor source are in `patches/pager-run/`.

### Quiet measurement method

Each repeat did the full quiet sequence before the run: wait until the 1-minute
load average on the phone was below 1.0 and CPU thermal was 47 C or less, then
drop page cache as root (`sync; echo 3 > /proc/sys/vm/drop_caches`), clear
logcat, run the same prompt `Write a Python function is_palindrome.` with
`-c 512 -ngl 0 --fit off --no-mmproj --no-warmup --reasoning off --temp 0
--seed 1 -st -n 16`, and record pre/post load average, CPU temperature,
lowmemorykiller events, `/proc/<pid>/io`, faults, `VmHWM` and `MemAvailable`.
Every setting was run 5 times in a row; the load average before the runs was
0.92-0.99, pre-run CPU temperature was 36.4-41.2 C, and post-run CPU
temperature was 49.6-59.6 C. `--no-warmup` removes a ~50 s warmup pass that
does not change generation; the dense prefetch makes cold load repeatable.
The ceiling probe used `LLAMA_EXPERT_PAGER_NOREAD=1` (no expert reads, 1.5 GB
arena) at 4 threads, 5 repeats.

### Results (16 tokens, 512 context, quiet runs, 5 repeats each)

| Setting | Median token/s | Spread (5 runs) | Reads MB/token | Hit rate | Peak RSS MiB | App killed |
|---|---:|---:|---:|---:|---:|---|
| LRU 1.5 GB, 6 compute threads, 8 workers (starting point) | 0.80 | 0.60-1.00 | 58.7 | 0.607 | 3159 | No |
| LRU 1.5 GB, 4 compute threads, 8 workers | 4.70 | 4.50-4.70 | 58.6 | 0.592 | 3160 | No |
| LRU 1.5 GB, 8 compute threads, 8 workers | 1.00 | 1.00-1.60 | 58.7 | 0.624 | 3160 | No |
| Pinned trace 1.5 GB, 4 threads | 5.10 | 5.10-5.40 | 52.2 | 0.623 | 3107 | No |
| LRU 2.0 GB, 4 compute threads, 8 workers | 5.30 | 5.00-5.40 | 44.9 | 0.637 | 3538 | No |
| LRU 2.5 GB, 4 compute threads, 8 workers | 5.80 | 5.70-5.80 | 37.3 | 0.653 | 3894 | No |
| LRU 2.5 GB, 4 compute threads, 4 workers | 4.70 | 4.60-4.90 | 37.3 | 0.648 | 3893 | No |
| LRU 2.5 GB, 4 compute threads, 6 workers | 5.20 | 5.00-5.30 | 37.3 | 0.650 | 3893 | No |
| LRU 3.0 GB, 4 compute threads, 8 workers | 5.60 | 5.30-5.80 | 34.3 | 0.659 | 4261 | No |
| Pinned trace 2.5 GB, 4 threads, 8 workers | **6.00** | **5.90-6.10** | 34.9 | 0.658 | 3879 | No |
| Pinned trace 2.5 GB, 4 threads, 12 workers | 5.90 | 5.70-6.10 | 34.9 | 0.662 | 3880 | No |
| Pinned trace 2.5 GB, 4 threads, + prev-token prefetch | 5.80 | 5.70-6.10 | 34.9 | 0.657 | 3879 | No |
| NOREAD ceiling 1.5 GB, 4 threads (CPU only, 5 repeats) | 10.70 | 10.50-10.70 | 0 | 0 | 3359 | No |

All runs exited 0 with 0 lowmemorykiller kills. 16-token pre-run load average
was 0.36-0.99, pre-run CPU temperature 35.6-41.2 C, post-run 48.0-54.8 C
except the starting 6/8-thread rows (up to 59.6 C). Low `MemAvailable` median
was 1057 MiB at pinned 2.5 GB, 1088/1113 MiB at 4/6 workers, 1057-1088 MiB at
LRU 2.5 GB, 619 MiB at LRU 3.0 GB, and 1823 MiB at pinned 1.5 GB. A single
16-worker screen gave 5.9 token/s (not a 5-repeat row).

### Longer outputs: 64 and 128 tokens at 2.5 GB, 4 threads, 8 workers

The 16-token winner (pinned 2.5 GB) does not hold on long outputs: its 137-slot
LRU reserve thrashes after the trace hot set is used. LRU 2.5 GB holds steady.

| Cache / policy | Tokens | Median token/s | Spread (5 runs) | Reads MB/token | Hit rate | Peak RSS MiB | App killed |
|---|---:|---:|---:|---:|---:|---:|---|
| Pinned 2.5 GB | 64 | 4.80 | 4.40-4.90 | 35-66 (rising) | 0.727 | 3888 | No |
| Pinned 2.5 GB | 128 | 4.20 | 4.20-4.30 | 35-112 (rising) | 0.700 | 3892 | No |
| **LRU 2.5 GB** | 64 | **6.10** | **6.10-6.20** | 27-37 (stable) | 0.790 | 3985 | No |
| **LRU 2.5 GB** | 128 | **6.00** | **5.30-6.00** | 27-37 (stable) | 0.827 | 4059 | No |

Tokens per second per 16-token block (median of 5 repeats, with reads MB/token):

| Setting | Block 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LRU 2.5 GB, 64 tok | 5.70 / 36.8 | 6.19 / 31.5 | 6.46 / 27.4 | 6.39 / 30.0 | | | | |
| LRU 2.5 GB, 128 tok | 5.75 / 36.8 | 5.95 / 31.5 | 6.38 / 27.4 | 6.13 / 29.4 | 6.07 / 29.8 | 5.67 / 36.2 | 5.57 / 35.3 | 6.00 / 27.1 |
| Pinned 2.5 GB, 64 tok | 6.04 / 35.1 | 4.61 / 57.6 | 4.60 / 62.3 | 4.33 / 65.8 | | | | |
| Pinned 2.5 GB, 128 tok | 5.95 / 35.1 | 4.83 / 57.6 | 4.76 / 62.3 | 4.32 / 66.1 | 3.97 / 74.1 | 4.03 / 80.6 | 3.61 / 111.9 | 3.59 / 107.0 |

Long-run low `MemAvailable` was 947 MiB (64) and 703 MiB (128) for LRU 2.5 GB,
with no LMK kills. One 128-token repeat was slower at 5.30; the other four were
5.90-6.00. LRU reads fall as the cache warms and stay in the 27-37 MB/token band
to the end. Pinned reads nearly triple by block 7.

### Reading the numbers (round 2)

- **Best 16-token median: 6.00 token/s** with pinned trace at 2.5 GB, 4 compute
  threads, 8 workers (spread 5.90-6.10). **Best long-run median: 6.10 token/s
  on 64 tokens and 6.00 token/s on 128 tokens** with **LRU 2.5 GB, 4 compute
  threads, 8 workers**. That is **5.5x the 1.1 token/s pre-pager best**.
- **Workers:** at LRU 2.5 GB, 4 workers gave 4.70, 6 gave 5.20, 8 gave 5.80.
  12 workers with pinned gave 5.90 versus 6.00 with 8; 16 reached 5.9 in a
  single screen. 8 workers stays. Extra workers compete with the 4 compute
  threads and raise `pread` latency (0.95 -> 1.23 -> 1.44 ms), so more parallel
  reads does not buy more.
- **Prev-token prefetch:** implemented as `LLAMA_EXPERT_PAGER_PREFETCH_PREV=1`
  (default off). It prefetched 2274 next-layer requests with **0 misses**:
  previous-token ids are already in the 2.5 GB cache (which holds ~9 tokens of
  experts). Read bytes stayed byte-identical (2,712,035,328) and the median was
  5.80 versus 6.00 without it. The saved trace has 42.3% id reuse from one token
  to the next, but those ids are all hits; the 151 misses/token are mostly new
  experts whose ids do not exist until that layer's router runs. Rejected.
- **Pinned trace + 2.5 GB:** improves 16-token speed 5.80 -> 6.00 and cuts
  reads 37.3 -> 34.9 MB/token (151 -> 141 misses/token), but the 8511 pinned
  slots leave only 137 LRU slots. On long outputs it falls to 4.20 and reads
  rise to 112 MB/token. It must not be used without a much larger LRU reserve
  trained on a long trace.
- **Cache 3.0 GB:** median 5.60 (worse than 5.80 and 6.00), reads fall only to
  34.3 MB/token (-8%), and low `MemAvailable` falls to 619 MiB. No kills, but
  the extra 0.5 GB buys nothing and costs Android RAM. Backed off to 2.5 GB.
- **Wall and what it takes to reach 10.7:** at 2.5 GB, each token reads 37.3 MB
  (~151 misses) and takes 0.172 s; CPU-only takes 0.093 s, so exposed read wait
  is 0.079 s/token (46%). Storage runs at only ~216 MB/s of 2.7 GB/s capacity.
  To reach the 10.7 ceiling those read waits must be hidden or removed.
  - Bigger cache with less RAM for Android: tested 3.0 GB, lost speed and risked
    LMK; holds only 0.5 GB more of a 7.6 GB expert set, so it buys almost
    nothing. All experts do not fit in 7.1 GB with Android.
  - Hot-expert set pinned from the trace: buys the most of the four on short
    runs (+0.20 token/s, -6% reads), but needs a long trace and large reserve
    or it thrashes; still far from 10.7.
  - More parallel reads: 8 workers is already optimal; 12/16 do not help and
    raise latency. Storage is not bandwidth-limited.
  - Smaller dense part: routed-expert matmul is most of the active compute;
    dense attention/DeltaNet/shared expert is the smaller share. Shrinking it
    would raise the CPU ceiling but leave the 0.079 s read wait, so it buys
    least for this gap.
  - **Answer:** none of the four closes a 46% read-wait gap; pinned trace buys
    most but only ~3%. Reaching 10.7 needs a cache large enough to hold much
    more of the 7.6 GB experts (impossible on this phone) or a pipeline that
    overlaps reads with compute, which is blocked by routing: next-layer ids
    do not exist until the router matmul, and previous-token ids are already
    hits.

### 11.7 Can the Hexagon NPU take the dense part or the matmuls?

**Possible in principle, not available today, and not built in this turn.**

- The NPU path is proven on this phone for Qwen3 1.7B Q4_0 via
  `ggml-hexagon` (`HTP0`, 40 t/s decode, 40s prompt at 246 t/s; section on
  `docs/npu-build.md`). That proves HTP v73 works for standard transformer ops
  and Q4_0 weights. It does not prove Qwen4 support.
- On SM8550 the HTP v73 shares the same LPDDR5X and the same 7.13 GiB
  `MemTotal` as the CPU. Offloading the dense part (attention, Gated DeltaNet,
  QSA indexer, shared expert, output head, ~1.7 GB) to the NPU would not free
  RAM and would not hold the expert cache; its value is that the CPU could
  page routed experts while the NPU computes dense matmuls. That is the same
  split hexqwen used on a Galaxy S24 Ultra (SM8650 / HTP v75) to reach ~9 tok/s.
- What it would take here, none of which exists for this phone today:
  1. HTP v73 kernels/context binaries for Qwen4's ops (Gated DeltaNet scan,
     Qwen Sparse Attention + indexer, hyper-connections, MoE shared expert and
     router) - `ggml-hexagon` has no Qwen4 graph and reports `dspqueue_read`
     failures above ~2B models on v73 (issue #26123); hexqwen's NPU module is
     written for v75.
  2. HTP-compatible weight format for the dense tensors: IQ1_S is not an HTP
     quant; weights would have to be Q4/Q8 (or QNN/QAIRT context binaries
     compiled for SM8550, which is not in Qualcomm's published Qwen packs) with
     a quality or size cost.
  3. Host-side integration: FastRPC/RPCMEM buffers for dense weights sharing
     RAM with the CPU expert pager, plus a split graph (NPU dense layers, CPU
     MoE expert pager) and per-layer synchronization. No one has published
     Qwen4-35B-A3B on v73 or an 8 GB phone; Geode requires 12 GB, MobiInfer
     requires 8 Elite or newer.
- So the CPU expert pager stays the path for now. The NPU is a possible later
  speed-up for the dense half only after a Qwen4 v73 HTP backend exists; it
  cannot add memory or remove the expert reads.

## Sources (all accessed 2026-12-21 unless dated)

- Qwen4 announcement: <https://huggingface.co/blog/qwen4> (2026-12-04)
- Qwen4-35B-A3B model card: <https://huggingface.co/Qwen/Qwen4-35B-A3B>
- Unsloth guide: <https://unsloth.ai/docs/models/qwen4> (updated 2026-12-08)
- Unsloth engram README: <https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/engram/README.md>
- ImportStatic n-gram page-cache study: <https://importstatic.com/ai/qwen4-35b-a3b-engram-ssd-memory> (2026-12-04)
- llama.cpp MoE cache docs: <https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md>
- llama.cpp server README: <https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md>
- llama.cpp PRs: #15077 (2025-08-04), #22673 (2026-05-04), #26003 (2026-07-22), #27794 (2026-08-27), #28136 (2026-09-01), #29620 (2026-09-29), #30772 (2026-10-18), #30966, #33248 (2026-11-28, merged 2026-12-15), #33626 (merged 2026-12-03), #33698 (2026-12-01), #33976 (2026-12-07), #34015 (2026-12-07), #34318 (2026-12-10)
- llama.cpp discussions: #33665 (2026-12-04), #33910 (2026-12-06), #34502 (2026-12-12), #34818 (2026-12-15), #22791 (2026-05-07)
- llama.cpp issues: #26110 (2026-07-25), #26123 (2026-07-25), #7351 (2024-05-17)
- AtomicChat GGUF: <https://huggingface.co/AtomicChat/Qwen4-35B-A3B-GGUF>
- HackerNoon 16 GB CPU run: <https://hackernoon.com/i-ran-qwen4-on-a-cpu-with-16gb-ram-and-put-it-up-against-gemini-flash> (2026-12-10)
- penglei 15 GB CPU run: <https://penglei.dev/blog/2026-12-13-qwen4-35b-a3b-local-llama-cpp-claude-code> (2026-12-13)
- kextcache 8 GB VRAM run: <https://kextcache.com/qwen-4-local> (2026-12-15)
- senn-tech 12/16 GB tuning: <https://senn-tech.com/en/blog/qwen4-35b-12-16-gb-vram-llama-cpp> (2026-12-16)
- hexqwen: <https://github.com/MrOplus/hexqwen>, STATUS.md, PLAN.md (2026-12-10)
- off-grid-ai/qwen4-phone: <https://github.com/off-grid-ai/qwen4-phone>, BENCHMARKS.md, PIPELINE.md (2026-12-13)
- smolmaxxing phone docs: <https://github.com/hyperionaidev/smolmaxxing/blob/main/docs/phone.md>
- vollie overview: <https://github.com/hoeio/vollie/blob/main/docs/overview.md>
- Geode Qwen4 packs: <https://huggingface.co/Maximilian228/Geode-Qwen4-35B-A3B>
- MobiInfer Android: <https://github.com/IPADS-SAI/Mobiinfer-Android>
- BigMoeOnEdge issue #927: <https://github.com/Helldez/BigMoeOnEdge/issues/927> (2026-12-18)
- TensorFold issue #6714: <https://github.com/ashhart/TensorFold/issues/6714> (2026-12-06)
- Android memory docs: <https://developer.android.com/topic/performance/memory-management>, <https://developer.android.com/topic/performance/memory/guide/kswapd-lmkd-interaction>
- Edge+ 2023 review (UFS 4.0): <https://www.androidauthority.com/motorola-edge-plus-2023-review-3325720> (2024-02-24)
- Xiaomi 13 UFS 4.0 benchmark: <https://www.sensor360.org/news/detail/142169> (2022-12-16)
- Qualcomm Snapdragon 8 Gen 2 brief: <https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Snapdragon-8-Gen-2-Product-Brief.pdf>
- Harmony hexagon device matrix: <https://github.com/midhatn/harmony-hexagon-v81/blob/main/docs/SUPPORTED_DEVICES_MATRIX.md>
- Repo docs: `docs/npu-path.md`, `docs/qwen-fit.md`, `rescue/README.md`, `rescue/debloat/REPORT.md`
