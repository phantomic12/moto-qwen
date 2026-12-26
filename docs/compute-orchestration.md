# Compute orchestration on rtwo: CPU, NPU and GPU together

Date: 2026-12-26. Research only: this doc changes no engine code and runs nothing
on the phone. It uses the repo measurements in `docs/qwen4-chunk-profile.md`,
`docs/qwen4-speed.md`, `docs/qwen4-decode-cache.md`, `docs/npu-path.md`,
`docs/npu-accel.md`, `docs/gpu-offload.md`, `docs/blood-gpu.md`,
`tools/npu/npu-expert/STREAMING.md` and
`tools/npu/npu-expert/sweep40_results.md`.

Target: Motorola Edge+ 2023 (`rtwo`, Snapdragon 8 Gen 2 / SM8550, Adreno 740,
Hexagon v73, 7.13 GiB RAM, UFS 4.0) running Blood and Qwen4-35B-A3B (19.8 GiB
GGUF mix: IQ1_M gate/up, IQ2_XS down, IQ1_S, IQ2_XXS).

## 0. State today

| Item | Measured value | Source |
|---|---:|---|
| 1,024-token prefill chunk | **91,083 ms** | current profile |
| QKV projection | 27,772 ms (30.5%) | current profile |
| Routed MoE | 21,949 ms (24.1%) | current profile |
| Norm and elementwise | ~22,600 ms (24.8%) | current profile |
| Attention output projection | 10,580 ms (11.6%) | current profile |
| Dense shared FFN | 3,622 ms (4.0%) | current profile |
| Decode | 460-500 ms/token (2.14-2.40 t/s) | current profile |
| Decode weight bytes | ~1.80 GB read/token | `docs/qwen4-decode-cache.md` |
| CPU threads | `Q4_THREADS=4` | `tools/qwen4-chat/start.sh` |
| CPU clocks | 3 little max 2.016 GHz, 4 big max 2.803 GHz, 1 prime max 3.187 GHz | `docs/qwen4-speed.md` section 40 |
| Clock drop | big mean 2.880 -> 2.170 GHz after ~87 s, ~65 s lost per 259 s session | `docs/qwen4-chunk-profile.md` |
| NPU 40-block MoE pipeline | **13.02 s** (13.02 / 13.14 s runs) vs **21.81 s** CPU, 1.68x faster | `STREAMING.md` section 11d |
| GPU decode | closed: CPU off 457.46 ms/token was fastest in interleaved rounds | `docs/blood-gpu.md` section 10.6 |
| adb shell | uid 2000, production build, no root, `su` needs a tap on the absent screen | `docs/qwen4-speed.md` section 40 |

The five listed prefill sections sum to 86,523 ms of 91,083 ms. The rest is
attention scores/softmax, router/quant/group, KV write and remainder.

Decode split from the explicit-read profile (`docs/qwen4-decode-cache.md`): about
151.7 ms/token storage wait, 122.6 ms/token expert math and 193 ms/token
dense/attention/sampling work outside the expert matvecs. That 466.8 ms/token
profile is the model for the numbers below; today's 460-500 ms/token range is the
same state.

## 1. Running CPU, NPU and GPU at the same time

### 1.1 What each unit can actually do today

| Unit | Best proven work | Measured speed | Limit / status |
|---|---|---|---|
| CPU (4 threads) | Dense QKV, oproj, shared FFN, HC, PLE; routed MoE; decode | QKV 77-110 GFLOP/s wall, shared FFN 76-79, HC 85.5; per-token matvec 43-110 GFLOP/s; routed MoE 21.81 s/chunk | Heat drops big clock ~25% after ~87 s; 4 threads is best |
| NPU (HTP v73) | Routed MoE gate/up/down for a 1,024-token chunk, 40 blocks, B64 fixed-shape contexts | 13.02 s/chunk vs 21.81 s CPU (1.68x) | Not wired into the engine; dense files are expanded int8 W8; 25.99 GB read per chunk; 1.51 GB peak RSS; full 40-layer PPL gate not run |
| GPU (Adreno 740) | Dense prefill GEMMs in an earlier build | B=512: 311.1 vs 364.2 ms/token; B=1,984: 445.6 vs 479.7 ms/token (7.1%) | Decode closed; the CPU fast paths now move dense at 70-110 GFLOP/s, so the old GPU prefill win is probably gone and must be re-measured; layer logits drift (RMS rel 0.15-0.22) |

NPU details that matter for scheduling:

- The 13.02 s total is the overlapped pipeline: 13.90 s of UFS reads, 10.66 s
  of NPU execute, 3.21 s copy worker, 10.68 s prep workers (2 threads), 1.55 s
  accumulate worker, and 1.79 s main-thread waits plus lock/loop overhead.
  Without overlap the same 40 blocks take 35.98 s serial.
- Outputs were byte-identical to the older pipeline on all 40 blocks
  (`sweep40_overlap_out_sha256.txt`, 40/40 sha256 equal, `bad_tokens=0`).
- The dense files are **expanded int8 W8**, not the GGUF IQ codes. Per block
  the payload is 525-762 MB, total 25.99 GB for the chunk, **4.44x larger**
  than the 5.86 GB of GGUF expert bytes for the same routing. Reading that
  payload is the main cost.
- Real-weight accuracy on layer 11 (W8 per-row, B64, 1,024 tokens):
  max abs 0.000453, mean abs 0.000013, rel_L2 0.0190, 0 tokens over 0.01 max
  abs. The engine-level 4k PPL gate is still missing.
- The NPU pipeline needs CPU helper threads. Running it beside CPU matmuls will
  take cycles from the CPU pool unless those helpers are placed separately.

GPU details that matter:

- Decode is closed. Interleaved 8-token runs: CPU off mean 457.46 ms/token,
  GPU head 534.82, GPU dense async 2,117.96, GPU expert paths 1,556-1,643.
  GPU decode failed because pinned weights and buffers evicted the expert page
  cache and each layer needed synchronization.
- GPU prefill data path is cheap per call: `CL_MEM_USE_HOST_PTR` accepts the
  mmap pointer, copies run at 14-29 GB/s (full 286 MB head copy ~20 ms), no SVM,
  dmabuf is blocked (`EACCES` for uid 2000). Synchronous launch floor is
  0.77 ms; pipelined launch 0.118 ms. A batched kernel amortizes that.
- The earlier GPU prefill result predates the QKV/HC/FFN/MoE fast kernels. Do
  not plan a GPU duty until it is re-measured against the current CPU path.

### 1.2 Which work should go to which unit

- **CPU:** attention QKV and output projections, dense shared FFN, HC and PLE
  (including their elementwise parts), attention scores/softmax, router/quant/
  group, and all decode work. This is 69.13 s of the 91.08 s chunk plus all
  decode.
- **NPU:** routed MoE for 1,024-token prefill chunks. This is the one place
  where the NPU is measured faster than the CPU (21.95 s CPU -> 13.02 s NPU,
  saving 8.93 s, 9.8% of the chunk). Do not move dense layers to the NPU yet:
  the W8 head lost end to end because its 288-570 MB context evicted CPU pages
  and slowed every CPU phase by ~74 ms/token; the hot-expert W4/W8 context
  changed token IDs; the current dense payload is 4.44x larger than GGUF.
- **GPU:** keep idle for decode. For prefill, only consider a dense family
  (for example QKV Q4_K/Q5_K) after a same-build A/B against the current CPU
  fast kernels. The GPU uses the same 7.13 GiB LPDDR5X, so any weight cache it
  holds must stay small and be released before decode (`Q4_RELEASE_CACHE` is
  default on for this reason).

### 1.3 How to split one chunk across CPU and NPU

The useful split is **by layer, with a one-layer pipeline**:

1. CPU runs layer L attention, HC, PLE, router and shared FFN.
2. As soon as layer L's router has run, NPU runs layer L's routed MoE for the
   same token block (B64 context, ~325 ms/block average).
3. CPU starts layer L+1 dense work while the NPU finishes layer L routed MoE.
4. One barrier per layer joins the routed-expert output before layer L+1's
   shared FFN/mix needs it.

Per-layer work in today's chunk: CPU non-MoE is 69.13 s / 40 = 1.73 s/layer;
NPU routed MoE is 13.02 s / 40 = 0.326 s/layer; CPU routed MoE is 21.95 s / 40
= 0.549 s/layer. So the NPU is never the bottleneck inside a layer if its helper
threads do not steal CPU cycles. The theoretical chunk floor with perfect
overlap is 69.13 s + sync overhead, about **22 s saved (24%)**; a simple serial
swap to the NPU saves **8.93 s (9.8%)**. Both are estimates until wired.

Data per layer and per chunk:

| Movement | Size | Measured cost |
|---|---:|---:|
| Activation input x to NPU | 1,024 x 2,048 f32 = 8 MiB/layer (320 MB/chunk) | small beside weights; shared LPDDR5X |
| Routing ids/weights | 16 KiB ids + 32 KiB f32/layer | small |
| MoE output back to CPU | 8 MiB/layer | small |
| NPU dense weight payload read | 25.99 GB/chunk | 13.90 s at 1.87 GB/s, already overlapped |
| Copy payload to QNN weight buffer | 3.21 s/chunk | copy worker |
| Input quant/prep | 10.68 s/chunk in 2 workers | prep workers |
| Output accumulate | 1.55 s/chunk | accumulate worker |
| QNN setup between blocks | 1.71 s/chunk | per-block contexts |

The real transfer cost is **not** the 8 MiB activation; it is the 25.99 GB
expanded int8 weight read and the CPU helper work that supports it. On a
separate run, 1.51 GB peak RSS for the NPU pipeline plus 3.2 GiB engine RSS
leaves roughly 2.4 GiB of the 7.13 GiB phone before reserve. That is the risk:
the NPU head test showed a 550 MiB memory loss slowed every CPU phase through
page-cache eviction. A concurrent pipeline must watch `MemAvailable`, `Cached`
and major faults, and must stay out of the way of dense page cache.

Concrete next steps for section 1:

1. Build a **serial** engine path first: one function call from
   `q4_prefill_moe_layer` to the existing `qnn_stream_dense` overlap runner,
   using per-block routing dumps written by the engine. Gate it behind a new
   env flag, default off. Gate on 4k PPL and serve logits sha256.
2. If that gate passes, add the **layer pipeline**: run CPU layer L+1 dense
   work while NPU runs layer L routed experts. Keep only one routed-expert
   output buffer and one input buffer live per layer.
3. Bind NPU helper threads (reader, 2 prep, copy, accumulate) to little cores
   0-2 or a 2-thread cap with in-process `sched_setaffinity` (no root needed),
   and keep the 4 CPU compute threads unpinned. Measure the CPU chunk with and
   without the NPU running beside it.
4. Add a memory guard (for example skip the NPU path below 2.6 GB
   `MemAvailable`, the same style as the GPU guard) and record peak RSS,
   `MemAvailable`, `Cached` and major faults during the run.
5. Re-measure GPU dense prefill against the current CPU fast kernels only
   after the NPU path is gated. Start with a row split of one dense family,
   not the whole dense part, and check the 4k PPL gate as well as speed.

## 2. Threads and heat

### 2.1 Thread count and core mix

Measured on the phone (`docs/qwen4-speed.md` section 40, rotated 1,024-token
chunk bench):

| Setting | Median chunk | Median avg big clock | Median peak big temp |
|---|---:|---:|---:|
| `Q4_THREADS=8` (old default) | 128.71 s | 1.929 GHz | 86.0 C |
| **`Q4_THREADS=4`** | **106.84 s** | 2.256 GHz | 84.6 C |
| `Q4_THREADS=6` | 125.09 s | 2.034 GHz | 83.8 C |

Four threads beat eight by 17.0% and six by 14.6% even though its average
big-core clock looks higher only because some cores sleep. The win is fewer
slow/little-core stragglers and less thread-pool tail, not a higher peak clock.

Earlier placement tests (`docs/qwen4-speed.md`, phone optimization step 1):

- Unpinned all 8 CPUs as seen by `taskset ff`: 4 threads 489.6 ms/token.
- `Q4_CPUS=f8` (CPU3-7 big + prime): 590.0 ms/token, 20% slower.
- `Q4_CPUS=78` (CPU3-6 big only): 761.4 ms/token, 56% slower. Prime core
  matters: 1-thread `78` was 1,433 ms vs 752 ms unpinned.
- The affinity code was reverted. Do not re-add a global big-core pin.

So: keep `Q4_THREADS=4` and stay unpinned for compute. The in-process
`sched_setaffinity` helper in `qwen4_simd.c` is suitable only for I/O or NPU
helper threads, not for the compute pool.

### 2.2 Scheduler hints available without root

- **Affinity:** `taskset` and in-process `sched_setaffinity` work for own
  threads. Masks tested so far hurt compute. A useful new test is pinning only
  I/O/NPU helper threads to CPU0-2 and leaving the 4 compute threads free.
- **Priority:** no root. Raising thread priority needs `CAP_SYS_NICE`; lowering
  nice is allowed but was not tested. Do not claim a gain.
- **Cpusets:** `rescue/debloat/99-tuning.sh` keeps little cores for background
  and puts top-app on big cores. That applies to Android cpusets, not to this
  uid-2000 process. Treat its effect as untested for the engine.
- **Governor:** `walt` on all cores. No write access as uid 2000:
  `scaling_governor` is `root:root` 644, `scaling_min_freq`/`scaling_max_freq`
  are `system:system` 664. The Magisk `su` exists at `/debug_ramdisk/su`, but
  every root write needs a device approval tap and the screen is absent. No
  pinning test was run.

### 2.3 Keeping clocks higher longer

Measured thermal behavior in the 259.06 s 8-thread session
(`docs/qwen4-chunk-profile.md`):

- Start clocks at +3 s: big mean 2.880 GHz, little 2.016 GHz.
- Big temperature peaks at 86.2 C around +45 to +50 s.
- First sustained drop below 90% of start is at **+87 s**: big mean 2.170 GHz
  (75.3%). It stays there to the end.
- Time lost: post-drop 2.165 vs 2.880 GHz is 1.33x over 182 s, about 60 s;
  integrating 5 s samples gives **65.0 s (~25% of the session)**.
- Vendor thermal cap stepped to 2.1888 GHz (CPU3-6) and 2.0928 GHz (CPU7), and
  in hotter rotated runs to 1.92 GHz. It restores stock after cooldown.
- Cooling matters more than start temperature alone: back-to-back prefill runs
  without cooling drifted +15.8% (108.36 -> 125.50 s); cooling both zones below
  39 C before each run gave +0.97% drift. Cooled fresh prefill 121.96 s vs
  136-137 s at hotter starts in a later 8-turn series.

The loss is set by the vendor thermal engine, not by a missing Linux governor
choice. Without root clock writes, the only levers are load shape, helper
placement and idle gaps.

### 2.4 Shorter bursts vs one long run

This is **not measured**. The break-even math: a burst schedule must keep big
clocks closer to 2.88 GHz for enough of the job that the time saved beats the
idle gap. If a long run loses 65 s over 259 s (25%), then idle gaps totaling
more than ~25% of wall time cannot win unless they prevent the drop entirely or
also recover the lower 1.33x slope. A 20 s gap every 60 s is 25% idle and is at
best break-even.

Suggested experiment (no engine change for the 256-token split path):

1. Run one 1,024-token chunk as today (baseline) and the same prompt as four
   256-token chunks (batch 256) with 0, 10, 20 and 30 s idle gaps between
   chunks, rotated order, phone cooled to the same starting temperature.
2. Record wall time, 5 s big/little temperature and `scaling_cur_freq`, chunk
   section timers, and the PPL gate.
3. Keep the schedule only if net wall time goes down **and** the gate is
   identical.
4. Also test a natural burst: alternate CPU dense work and NPU MoE work (section
   1.3), because the CPU briefly idles on a different block while the NPU runs.
   That is work, not wasted idle time, and is the better form of burst if the
   shared-memory and thermal budget allows it.

### 2.5 Concrete next steps for section 2

1. Keep `Q4_THREADS=4` as the default; do not retest 6/8 without a new reason.
2. Add a reusable bench script for the burst experiment above. Record net wall
   time, not only clocks.
3. When the NPU path runs, test helper placement CPU0-2 vs spillover vs 2-helper
   cap; measure both the CPU chunk and the NPU wall.
4. If the user wants clock pinning, that needs the phone screen present for the
   Magisk tap. Until then, do not treat clock pinning as available.

## 3. What to prep while the CPU runs

### 3.1 What is actually read and waited on

- **Decode:** routed experts are 231.21 MB/token, 960 scattered spans of
  205-303 KiB. The rest (dense + attention 1.569 GB/token) stays in the
  resident set/page cache and is not re-read from UFS each token. Explicit-read
  profile shows **151.7 ms/token wait** and 122.6 ms/token expert compute; mmap
  lazy faulting gives the same wall as explicit synchronous `pread` (272.9 vs
  274.4 ms/token expert time).
- **Prefill CPU:** routing touches 8,113 distinct layer-expert slots in a
  1,024-token chunk; the packed GGUF bytes are **5.86 GB**, which is ~3.8 s at
  1.55 GB/s sequential UFS, against 21.95 s CPU routed MoE and 91.08 s chunk.
  Batched dense weights are read once per 128-token block (QKV drops from
  572.02 GB to 4.47 GB; HC 2.20 GB in 8.10 s = 63 MB/s). CPU prefill is not
  UFS-bound.
- **NPU prefill:** the 25.99 GB expanded int8 payload at 1.87 GB/s pipelined is
  13.90 s, against 10.66 s NPU execute. This **is** read-heavy and already
  overlaps read and execute with two full-block buffers and a reader thread.
- **Storage rates measured:** sequential O_DIRECT ~1.19-1.21 GB/s (older),
  cold sequential 8 MiB buffer ~1.50-1.58 GB/s, pipelined dense reader
  1.87 GB/s, random 256 KiB ~0.52 GB/s.

### 3.2 Existing overlap attempts and why they did not win yet

| Attempt | Result | Status |
|---|---|---|
| Decode coalesce (`Q4_EXPERT_COALESCE=1`) | Merges only 5.26% of layer bytes; decode 581.7 ms/token vs 415.9 off | Default off |
| Decode within-layer prefetch (`Q4_EXPERT_PREFETCH=1`) | 4 reader threads, still waits on gate/up then overlaps down; wait 78 vs 151.7 ms/token, but decode 450.9 vs 415.9 off | Default off |
| Both coalesce + prefetch | Wait 63.2 ms/token, expert wall 149.7 vs 272.9, decode 412.6 vs 415.9 off; tied with no proven win | Default off |
| Prefill MoE prefetch (`Q4_MOE_PREFETCH=1`) | Extra copy + ninth thread made MoE 26% slower at 1,008 tokens (54.26 -> 68.52 s) | Default off |
| `Q4_EXPERT_RAM_MB` hot-expert arena | Hit only 5.46-18.02% live (dump predicted 46-81%); 1,536/2,929 MiB collapsed decode; displaced page cache | Default 0 |
| `MADV_SEQUENTIAL` / `WILLNEED` on dense/NPU | `MADV_SEQUENTIAL` worse (667 vs 417 ms/token with NPU); dense WILLNEED prefetch hurt (527 vs 364) | Rejected |
| `mlock` dense range | RLIMIT_MEMLOCK 64 MiB; only 60 MiB lock possible and no benefit | Rejected |
| GPU dense cache retained | 1.38 GB pinned raised expert time 278 -> 414 ms/token and decode 0.835 -> 0.999 s/token | Release after prefill is default |

The common failure: the reader/prefetch threads compete with the 4 compute
threads and/or the extra buffers push useful pages out of the 7.13 GiB page
cache. Without separate cores and a small footprint, overlap loses more than it
hides.

### 3.3 Concrete prep plan

1. **Decode:** keep the existing within-layer split (gate/up first, down read
   overlapping gate/up compute), but run **1-2 reader threads bound to little
   cores 0-2** instead of 4 unpinned threads in `q4_eio_worker_main` (that
   function currently binds workers to CPUs 3-7, the same big cores the compute
   pool uses; change is a bench-only experiment). Measure wait/compute
   instrumentation, 8-turn decode, major faults and `MemAvailable`. Do not
   expect more than hiding part of the 151.7 ms/token wait; existing runs tied.
2. **Use the read time that is already known:** layer k+1 routing is not known
   before layer k+1 attention, and consecutive-layer expert overlap is only
   3.04%, so speculative next-layer prefetch is not useful. Prefetched bytes are
   mostly wasted.
3. **CPU prefill:** do not spend effort on UFS overlap; 5.86 GB of reads is
   small beside 69 s of dense compute. Protect page cache instead: keep the
   resident dense set hot, do not allocate large caches or buffers during a
   chunk, release GPU/NPU buffers after use, keep `Q4_EXPERT_RAM_MB=0`.
4. **NPU prefill:** keep the two-block payload double buffer and overlap
   pipeline (it already reduces 35.98 s serial to 13.02 s). If switching to
   smaller prepared blobs later, remember UFS read cost: 1.55-1.9 GB/s means
   16-32 GB of blobs costs 10-21 s per chunk. A design that reads blobs only
   for hot layers could cut bytes, but live routing is flat (top 30% of slots
   covered only 18% of live decode reads), so do not assume a static hot set.
5. **Async I/O APIs:** `io_uring` is not used or tested in this repo. Android
   kernel/syscall support and uid-2000 restrictions are unverified. Do not
   count on it before a phone probe; the existing `pread`-based double buffer
   already reaches 1.87 GB/s.

## 4. What can be cached or reused across turns

### 4.1 Already working

- **In-process prefix reuse:** `serve_loop` keeps token IDs, packed KV,
  recurrent state, conv history and PLE history. A longer prompt with the same
  prefix prefills only the suffix. Logs show `serve_prefix: cached=...
  lcp=... reuse=yes`. This held on turns 2-8 of the 8-turn agent session.
- **Automatic persistent KV cache:** `Q4_KV_DIR` (default `$DIR/kv`) stores
  `<prefix-hash>.kv` after each turn; the longest matching prefix is loaded at
  startup or before a turn. Directory is capped at **4 `.kv` files**, LRU by
  mtime. `Q4_KV_LOAD=0`/`Q4_KV_SAVE=0` disable it. Model/settings mismatch
  files are skipped or refused safely.
- **Measured reuse wins:**
  - 37-token smoke: prefill 14,620.3 ms vs restore 28 ms; same reply, logits
    byte-identical (`sha256 ecd00e43...`).
  - 32,725-token docs prompt: build prefill 8,194,202.8 ms; fresh-process
    restore 479 ms (about 17,100x faster); exact-prompt turn first token
    11,250.5 ms of which prompt encode 11,228.6 ms and prefill **21.9 ms**;
    logits sha256 `c87e2ba8...` identical.
  - Small 5-turn session: turn 5 prefix prefill 22.8 s vs 87.1 s baseline.
  - Tool loop with messages-array protocol: turn 2 prefill 107.7 -> 17.7 s;
    whole loop 199.7 -> 117.8 s.
- **Limits:** recurrent state cannot be rewound. Reuse needs
  `lcp >= cached_kv_n` and a longer prompt; a changed early token forces a full
  re-prefill. Raw-history clients broke reuse when the token stream changed;
  the messages-array protocol fixed that. The 4-file cap can evict a long
  stable system prefix when an agent explores several branches.

### 4.2 Reuse that is still on the table

- **Tokenization/encoding of long stable prefixes:** at 32k, the restored exact
  prompt spent **11.23 s in prompt encoding** vs 21.9 ms in prefill; the
  follow-up spent 12.36 s encoding + 32.85 s suffix prefill. Caching token IDs
  keyed by prompt-prefix bytes (or saving a tokenized prefix beside the KV
  cache) would remove most of that 11-12 s per restored turn. Low effort, no
  arithmetic change; verify by matching token ID hash and `encode_ms`.
- **Keep a stable system/tool prompt snapshot:** raise the `.kv` cap or mark
  the longest shared prefix as non-evictable. Measure cache directory size per
  token: 32k turbo4 cache is 316.8 MiB (252.6 MiB KV + 64.2 MiB recurrent
  state + logits/ids). A 16k cache is smaller; disk has 422 GB free. This is a
  config/eviction-policy change, not a speed change on every turn.
- **Do not RAM-cache expert weights:** `Q4_EXPERT_RAM_MB` live hit was only
  5-18%, and 1.5-2.9 GiB arenas displaced dense pages and collapsed decode.
  Cross-turn reuse of the 20 GiB prepared NPU blob set does not fit RAM; reading
  it each chunk is already the 13.9-21.5 s cost. Keeping a single layer's
  862 MiB blob set helps only if the same layer repeats without other layers,
  which a full forward never does.
- **Do not keep GPU/NPU weight caches across decode:** GPU dense cache pinning
  made decode slower; the NPU head context lost to page-cache eviction. Release
  transient buffers when prefill ends.

## 5. Top 3 changes: expected gain per effort

Ranked by measured evidence and effort. All speed claims are estimates until the
stated measurement is run.

### 1. Wire the NPU overlapped MoE pipeline into prefill, pipelined by layer with CPU dense work

- **Why first:** the NPU MoE pipeline is measured 13.02 s vs 21.81 s CPU on all
  40 blocks with byte-identical outputs. Serial swap saves **8.79 s (9.8% of the
  91,083 ms chunk)**. Layer overlap with CPU dense work has a floor near
  **69.1 s + sync (up to ~22 s, ~24%)** because CPU non-MoE work is 69.13 s per
  chunk. Decode is unchanged.
- **Effort:** medium-high. Engine integration of `qnn_stream_dense`, per-block
  routing handoff, 8 MiB activation/output buffers, memory guard, helper-thread
  placement, full accuracy gate.
- **Risks:** 25.99 GB expanded int8 read per chunk; 1.51 GB peak RSS can push
  dense pages out; helper threads steal CPU; full 40-layer PPL gate not yet run.
- **How to measure:**
  1. Cooled rotated chunk A/B, 3 runs per arm, `Q4_CHUNK_PROFILE=1` and
     `Q4_MOE_TIMING=1`: chunk total, routed MoE section, `Q4_THREADS=4`.
  2. Gate: B=31 (`sum_nll=148.5033031716549`), B=255
     (`sum_nll=708.2320104637785`), full 1,024
     (`sum_nll=2276.7647116676585`) and serve logits sha256
     `f5b48f8e3de0c1dcee8ecb74d05c4ead3e1fdd4536c744ba6b7b2dbda783f71c`.
  3. Resource/thermal log every 250 ms or 5 s: `VmHWM`, `MemAvailable`,
     `Cached`, major faults, big/little temp and `scaling_cur_freq`.
  4. Real 8-turn SERVE session before/after, fresh KV, cooled start, same
     prompt harness (`bench/agent_http.py --turns 8 --max-tokens 24`).
  5. Stop if PPL or token IDs change; the layer-11 W8 check passed 0.00045 max
     abs but that is not the full engine gate.

### 2. Thread/thermal orchestration: 4 CPU threads, helper threads on little cores, measured burst pacing

- **Why second:** 65 s (25%) of the 259 s session is lost to the big-clock drop
  after ~87 s, and the thermal cap is vendor-controlled. `Q4_THREADS=4` already
  gives 106.84 vs 128.71 s chunk and 240.01 vs 259.06 s session. Moving NPU/I/O
  helpers off the compute cores is needed for change 1 and low effort. Burst
  pacing has low effort to test and a clear break-even (~25% idle max).
- **Effort:** low for the burst bench and helper affinity; root clock pinning is
  blocked without the screen (Yoav decision).
- **How to measure:**
  1. 5 s sampler of CPU0-7 temperature and `scaling_cur_freq` plus wall time;
     rotated or cooled A/B, same prompt.
  2. Burst test: 1x1,024 vs 4x256 tokens with 0/10/20/30 s gaps; net wall time
     and fraction of time at >=90% start clock.
  3. Session test: same 8-turn harness; check decode is not slower; keep only
     if total and prefill drop.
  4. Helper placement: compare NPU chunk wall + CPU chunk time with helpers on
     CPU0-2 vs unpinned vs 2-helper cap.

### 3. Decode read overlap with little-core I/O workers (and keep RAM caches off)

- **Why third:** decode spends 151.7 ms/token (32.5% of 466.8 ms/token) in
  explicit storage wait; this is the largest single avoidable decode cost after
  expert math. Prior coalesce/prefetch tied (412.6 vs 415.9 ms/token) because
  I/O threads competed with compute and added memory pressure, so the expected
  gain is uncertain and probably smaller than the upper bound.
- **Effort:** low-medium (existing `Q4_EXPERT_PREFETCH` path; move reader
  affinity from CPU3-7 to CPU0-2 and reduce to 1-2 readers as a bench flag).
- **Risks:** random UFS reads at 256 KiB are ~0.52 GB/s; live routing is flat;
  extra buffers displace page cache; hidden waits may move rather than vanish.
- **How to measure:**
  1. `Q4_EXPERT_READ_PROFILE=1` wait/compute/wall per token and `reads/token`.
  2. 8-token decode pairs plus a real 8-turn session (decode ms/token, total),
     cooled start, `Q4_THREADS=4`, `Q4_EXPERT_RAM_MB=0`.
  3. Log `MemAvailable`, `Cached`, major faults per token; require exact logits
     gate sha256 before keeping any flag on.

### What not to restart without a new reason

- GPU decode (closed; CPU off was fastest in interleaved rounds).
- NPU dense head or hot-expert context (lost to memory pressure or changed
  token IDs; route parked).
- Global big-core affinity (`f8`/`78` were slower than unpinned).
- `Q4_THREADS=6/8` on this phone (slower at every rotated position).
- `Q4_EXPERT_RAM_MB`, dense `mlock`, `MADV_SEQUENTIAL`/`WILLNEED` prefetch,
  and prefill MoE prefetch (all measured worse or no gain).
- Keeping GPU weight caches pinned through decode (slows expert page-cache
  reads).
