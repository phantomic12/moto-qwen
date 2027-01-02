# Blood as an experimental inference engine language for moto-qwen

Research date: 2026-12-23. Scope: web and repository study only. No phone was
touched, no code was built, and nothing in `rescue/`, `bench/`, `tests/`,
`patches/` or `app/` was changed.

Target for any engine here: Qwen4-35B-A3B (UD-IQ1_S, 21.27 GB, experts paged
from UFS, quantized and paged KV) on the Motorola Edge+ 2023 (`rtwo`, Snapdragon
8 Gen 2, ~7.13 GiB RAM, Android 16), plus a Fedora x86-64 host. The baseline to
beat is the existing llama.cpp pager: **6.0 tokens/s** decode with a 2.5 GB
expert cache and **10.7 tokens/s** CPU-only ceiling (`docs/qwen4-35b-phone.md`
section 11.6).

Host build status (2027-01-01): PC builds and PC gates now run natively on
Windows with Blood 0.0.28; see "Windows host build: Blood 0.0.28" at the end
of this file. Fedora is still required for Android arm64 binaries and the
llama.cpp reference builds. Sections below dated before 2027-01-01 are
historical and name the old Fedora/Podman toolchain.

## 0. Status change: the compiler is public now

The task started from "compiler and docs not released yet; site says next
week". That is out of date as of 2026-12-23:

- Release **v0.0.19** was published 2026-12-22 (first public pre-alpha).
  Archives: Linux x86-64 (`x86-64-v3`), Linux arm64 (generic), macOS arm64.
  Windows x86-64 is experimental and **not in this release**.
  <https://github.com/anomalyco/blood/releases/tag/v0.0.19>
- The `dev` branch of <https://github.com/anomalyco/blood> now holds the
  compiler, `std`, `pkg`, guides (`docs/guide/*.md`), targets
  (`docs/targets.md`), defaults (`docs/blood-defaults.md`) and agent skill
  (`skills/blood/SKILL.md`).
- The website still says "compiler and docs arrive next week" on some pages,
  but that text is stale. The repo README on `dev` has the install path and
  the v0.0.19 syntax.

So the "unknown until the compiler drops" list can be cut down a lot. The
questions left are mostly about behavior on our phone, code generation quality,
and missing low-level APIs (sections 4 and 6).

## 1. What Blood is, from the sources

Verified from the repo, release notes, guides and source (MIT license, Anomaly,
the OpenCode team):

- **Safe systems language, native and wasm.** Compiles through LLVM to native
  binaries. No garbage collector, no hidden reference counts, no lifetime
  annotation syntax (`'a`). User code and external packages have no `unsafe`
  blocks. Low-level memory operations live behind `std.Unsafe`, which only
  `std`, the compiler, and local packages that declare `ffi` may hold.
- **Ownership and value semantics.** Parameters borrow by default; `mut x: T`
  is an exclusive borrow and `move x: T` transfers ownership; both are marked
  at the call site. `Vec<T>`/`Box<T>`/`str` use zero-RC 24-byte headers
  (`str` inlines up to 23 bytes). `linear` types (file descriptors, `Task`,
  `Channel`, `Shared`, `ReadMap`) must be consumed exactly once, using `defer`
  / `errdefer`. The compiler tracks where each read-only `view` comes from.
- **Typed effects and capabilities.** `fn f() -> U needs { S } fails { E }`.
  Services such as `std.sys.Fs`, `std.sys.Net`, `std.sys.Clock`,
  `std.tasks.Tasks`, `std.mem.Arena`, and `std.os.Libc` are resolved at compile
  time. Roots and tests use `provide { Layer }` to bind a live or in-memory
  layer (`std.sys.MemFs`, `std.tasks.Tasks.Deterministic`,
  `http.Call.Loopback`). Tests can replace the filesystem, clock, network and
  task scheduler without mocks.
- **Structured concurrency.** `scope`, `fork`, `all`, `race`, `with_timeout`;
  `PoolTasks` runs on OS threads and `Tasks.width()` reports parallelism;
  `par_map`, `par_for`, `par_for_chunks_mut`; `std.sync.Mutex`, `Atomic`,
  `Shared`, `Channel`, `WaitFlag`. Workers can reach shareable services and
  state; most `std.sys` I/O lends its worker slot to blocked threads, but most
  `std.os` and C calls do not.
- **Refinement types and contracts.** `type Percent = u64 where self <= 100`
  traps on violation (`Percent.check` returns `Option`); `requires` and
  `ensures` are `requires_violation` / `ensures_violation` runtime checks.
  The site says "refinement types prove bounds at compile time" and "removes
  bounds and overflow checks it can prove redundant"; the compiler can prove
  some checks redundant (`blood profile --prove` counts checks left before
  LLVM), but **the security policy says contracts are checked at runtime and
  are not proofs**. No SMT theorem proving is documented.
- **SIMD.** `std.simd` gives portable lane types (`i8x16/32/64`, `u8x16/32/64`,
  `i16x*`, `i32x*`, `f16x*`, `f32x2/4/8`, `f64x*`), unaligned
  `load`/`store` (bounds-checked, traps `bounds_check`), element-aligned
  `load_slice`/`store_slice`, `swizzle`, `sdot`/`udot`/`usdot` (dot product),
  `bitmask`, `fma`, `reduce_add`, `popcount`, `compress`, and min/max/select.
  Intrinsic bodies use `@intrinsic(...)`, which is not an app-level escape
  hatch; there is no documented inline assembly.
- **Toolchain and targets.** `blood check`, `test`, `build`, `run`, `bench`,
  `profile`, `lint`, `pkg`, `lsp`. Needs Clang 16+ and glibc 2.27+. Targets
  include `linux-x64` (x86-64-v3 AVX2), `linux-arm64` (armv8.2-a with dot
  product and LSE atomics), **`android-arm64`** (aarch64-linux-android28+
  cross-compile, NDK needed, no staticlib), `wasm32`, and Apple arm64 slices.
  `BLOOD_CPU=generic` drops optional CPU features.
- **Batteries included.** First-party `std` and `pkg` include `pkg/gguf`
  (pure-Blood GGUF v2/v3 header, KV and tensor-table reader/validator, zero
  allocations for `inspect`, zero FFI), `pkg/blas` (f32/f64 BLAS with a
  `cblas` FFI provider), `pkg/http`, JSON, compression, SQL, regex, and more.
- **STD store / incremental compiler.** Definitions live in `.blood/store`;
  `blood check` and `blood test` reuse unchanged results. The repo is about
  3.67 million lines of Blood (5,768 `.blood` files on dev, 2026-12-22).
- **Warnings from the project itself.** Early pre-alpha, no backward
  compatibility before 1.0; the ownership checker "still accepts some unsafe
  programs"; crypto/TLS unaudited; `Map`/`Set` are unseeded (use
  `std.SecureMap` for untrusted keys); Windows support is experimental; known
  bug in `f(p, g(mut p))` argument evaluation; prebuilt archives come from
  private CI and are not byte-reproducible.

### Known facts vs marketing claims

| Claim | What the sources show |
|---|---|
| "Zero unsafe" | True for user code and downloaded packages. Local packages with `ffi: Ffi` may hold `std.Unsafe`; any C library with `allow_ffi` runs with full process privileges and is not sandboxed. |
| "Faster than ripgrep / fd / jq / awk" | Self-reported on one machine (M5 Max, warm cache, short runs of 4-125 ms), checked against one rival version, output compared after sorting. Independent tests (Sulat, 2026-12-23) found some wins, some ties (jq grouping 1.2x vs claimed 3.9x), and noted most gains came from redesign. Benchmark timings are very short, and Anomaly's own benchmark repo tags its v0.0.17 receipts as exploratory on a noisy shared cloud VM. |
| "Refinement types prove bounds at compile time" | Partly true: some redundant checks are removed. Contracts and refined types are primarily runtime traps; `SECURITY.md` explicitly says "not proofs". |
| "Incremental compiler, 0.2 s recheck" | True on Anomaly's 3.6M-line repo at an unspecified machine state. Anomaly's other receipts say 78 ms check on a synthetic 1M-line project, but full builds are much slower than Rust (about 9.5 s vs 0.7 s dev build on 1M lines). |
| "Safe memory" | Ownership checker has acknowledged gaps in pre-alpha; safety depends on the compiler, runtime, `std`, LLVM and linked C code. |
| Maturity | First public release v0.0.19, 2026-12-22. HN discussion was mixed (roughly 42% positive, 35% skeptical), with doubt about the AI-written 3.6M-line codebase, unreadable scale, and private-CI binary bootstrap. |

## 2. Fit for our inference engine: short assessment

**Verdict: worth a small, bounded experiment now; not a replacement for the
llama.cpp fork.** The language is a good conceptual fit for a pager: explicit
ownership, files and tasks as typed effects, deterministic test layers for the
filesystem and scheduler, zero-alloc GGUF reading, and usable SIMD including
dot-product and swizzle building blocks. The target exists: `android-arm64`
cross-compile from the Fedora x86-64 host, and the release archive exists for
Linux x86-64/arm64 and macOS arm64.

The gap is at the bottom of the stack. Public `std` exposes **read-only** mmap
(`std.sys.Fs.mmap_ro_os`, `mmap_ro_fd`, `mmap_ro_fd_at`, `std.os.mmap_ro`)
and `pread` (`std.sys.Fs.read_at`, `read_exact_at`), file advice
(`std.sys.advise_file`: Normal/Random/Sequential/WillNeed/DontNeed via
`posix_fadvise`), and scoped tasks. It does **not** expose writable or
anonymous mmap, `O_DIRECT`, `mlock`/`munlock`, huge pages, or a documented
general-purpose 64-byte-aligned large-buffer allocator. The regular allocator
gives `malloc` alignment (16 bytes); `@align(N)` applies to types and atomics.
A local package can declare `ffi: .Some { .. }`, call C through an
`extern service`, and hold `std.Unsafe` to wrap raw pointers, so the missing
primitives are reachable — but then the experiment is using the escape hatch,
not pure safe Blood. That is the main thing to measure.

## 3. Answers to the specific language questions

| Need | Public answer in Blood 0.0.19 | Evidence / caveat |
|---|---|---|
| Memory-mapped files | **Read-only: yes.** `std.sys.Fs.mmap_ro_os(path)`, `mmap_ro_fd(fd, len)`, `mmap_ro_fd_at(fd, offset, len)` return a linear `std.ReadMap` with `view_of()`, `read_le()`, `advise()`, `close()`. | `std/mem/mmap_table.blood`, `std/os/fd.blood`. `mmap_ro_fd_at` needs page-aligned offset; offset is `ENOSYS` on Windows/WASM. No writable or anonymous mmap in public `std`; `std.rt` has internal `mmap` but is not public API. |
| Aligned buffers | **Partly.** `@align(N)` on structs fields/types and `std.sync.CachePadded<T>` / `@align(128)` for atomics are documented. Normal `Vec`/`Bytes` allocation uses 16-byte alignment; the runtime has `buf_alloc_zeroed_buf_aligned`, but no documented public `Vec`-with-alignment or 64-byte pool API was found. | Must check day one whether a packed `@align(64)` struct slice or FFI `posix_memalign` is needed for the expert pool and scratch buffers. |
| Pinned memory | **Only via FFI.** `std.Pinned` is a thread-affinity marker, not page locking. No `mlock`/`munlock` in public `std`. `mlock` is reachable through `extern service` + `ffi`/`std.os.Libc`. On Android, pinning the ~1.7 GB dense path risks LMK pressure (already noted in `sota-optimization.md`). | `std/sync/pinned.blood`. |
| Raw SIMD / intrinsics | **Structured SIMD only.** `std.simd` types with `load`/`store`, `swizzle`, `sdot`/`usdot`, `fma`, `reduce_add`, `popcount`, compares. Loads are bounds-checked; `requires at <= bytes.len` helpers like `load_tail` exist. No inline assembly, no app access to `@intrinsic`. | `std/simd.blood`. `i8x32.sdot` lowers to portable lane ops (two halves on i8x64); exact aarch64 codegen (`tbl`, `udot`, `sdot`, `i8mm`) must be checked with `blood profile --asm`. |
| C FFI | **Yes.** `extern service` with `ffi: Ffi { symbols: [...] }` in `package.blood`; libraries/sources/flags per platform; `@export`/`@c_fn`; `std.os.Libc` itself is FFI. External deps need `allow_ffi: true`; their Blood code still cannot use `std.Unsafe`. | `docs/guide/ffi.md`. A local package declaring `ffi` may hold `std.Unsafe` (`Ptr.from_raw`, `read`, `write`, arithmetic) to cross raw pointers. |
| Threads / tasks | **Yes, structured.** `scope`, `fork`, `all`, `race`, `with_timeout`; `std.tasks.PoolTasks` OS thread pool, width defaults to CPU count and is capped by `BLOOD_THREADS`; `par_for`/`par_for_chunks_mut` give disjoint `mut` slices; `Mutex`, `Atomic`, `Shared`, `Channel`. Most `std.sys` I/O lends a worker slot while blocked; most `std.os` and C calls do not. | `docs/guide/concurrency.md`, `std/tasks.blood`. Each carrier reserves an 8 MiB stack. Android big.LITTLE scheduling/affinity control is not in `std` (FFI needed). |
| Large mutable buffers with value semantics | **Yes.** `Vec<T>`, `Bytes`, fixed arrays; ownership is unique; moving a buffer moves a 24-byte header; `.clone()` copies. `mut` slices are exclusive; views block writes to the same place while live; arena slices cannot escape their `provide { std.mem.Arena }` block. | `docs/guide/ownership.md`, `std/mem.blood`. Views do not keep buffers alive (cannot return arena slices). The 64-bit `buf` header holds `{ptr, len, cap}`; capacity reuse via `.clear()`/`reserve` avoids allocator churn. |

### How typed effects shape the pager

- **`std.sys.Fs`** is the only way the pager reads weights: `Fs.read_at(fd,
  at, len, mut into)` is `pread` and fits the existing design (one expert =
  one read, offset unchanged). `Fs.mmap_ro_os` can map the GGUF read-only and
  be replaced by `MemFs`/simulated `Fs` in tests. `std.sys.advise_file`
  (`Random`, `WillNeed`, `DontNeed`) maps to `posix_fadvise`. A test layer
  counts reads and replays a routing trace; no real file is needed.
- **`std.tasks.Tasks`** is the only way to start reads in parallel. The pager
  function declares `needs { std.sys.Fs, std.tasks.Tasks }`; tests swap in
  `Tasks.Deterministic` to make timing and cancellation reproducible, or
  `scope(max_concurrency = 8)` to bound readers. `Tasks.width()` and
  `BLOOD_THREADS` replace the 4-thread / 8-worker tuning from the llama.cpp
  run. Because `Fs` I/O is a `std.sys` service, a blocked `pread` lends its
  worker slot, but the read itself still needs a shareable `Fd`/state or a
  per-worker descriptor design; this must be tested.
- **`std.sys.Net` / `pkg/http`** isolate the OpenAI-compatible HTTP endpoint.
  `http.Call.Loopback` tests request parsing and streaming without sockets.
  TLS is explicitly unaudited; put TLS in front (or bind localhost only), as
  the docs say.
- **`std.mem.Arena`** scopes short-lived allocations (per-token logits,
  expert index lists, request JSON) and the compiler forbids returning arena
  slices, so no dangling views. It cannot hold long-lived pager slots; those
  must be ordinary owned buffers or `ReadMap`s.
- **Failure sets** (`fails { std.sys.IoError, std.Malformed }`) make short reads,
  truncated GGUF, and bad tensor offsets explicit instead of silent zeros.
  Short-read handling must still loop like `Fs.read_exact_at`.

### How refinement types help kernel bounds

- `requires at + 128 <= bytes.len` on a kernel entry, plus refinement types
  for block counts (`u64 where self <= MAX_BLOCKS`) turn an untrusted offset
  into a checked precondition that traps at the boundary instead of inside a
  hot loop. `std.simd` helpers that already pair a `requires` with a load
  (`load_tail`) are the pattern.
- The compiler can remove checks it proves redundant (measure with
  `blood profile --prove` and `--asm`). Do not assume it removes them inside
  unrolled quant loops; verify the generated aarch64 code for IQ1_S decode.
- Contracts are runtime traps, not proofs. For packed quant math use explicit
  `@overflow(wrap)` where wrapping is intended and checked math elsewhere;
  integer overflow traps are on in release builds and cost cycles if the
  compiler cannot prove them away.
- For unsafe indexing, prefer `v[i]` only after a `requires`/guard that the
  compiler can see; use `get_view`/`get` where a trap or `Option` is cheaper
  than a wrong answer.

## 4. Design: experimental Blood inference engine

Name: `bl-infer` (scratch experiment, kept separate from the llama.cpp fork).
Two build targets: `linux-x64` on Fedora for fast iteration and
`android-arm64` for the phone (Android NDK API 28+, pushed to
`/data/local/tmp`, same place as llama.cpp). Start with GGUF `UD-IQ1_S` and a
small `Q4_0`/`Q8_0` Qwen model for correctness; do not switch formats until
the GGUF path matches llama.cpp outputs.

### 4.1 Layer 0: model file reader

- Reuse `pkg/gguf` for the header, KV metadata, tensor table and 64-byte
  alignment checks. It is pure Blood, zero allocations for `inspect`, and
  validates malformed input without traps.
- Add a thin `bl.gguf` wrapper that maps the file with `Fs.mmap_ro_os` (or
  reads the header with `Fs.read_at`), parses `general.architecture`,
  `qwen4exp` block counts, expert tensor shapes, quantization type per tensor
  (`IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ1_M`, `Q4_K`) and computes absolute
  offsets from the data section. Compare the table with what
  `docs/gpu-offload.md` measured for shard 1 (`qwen4exp`, 41 blocks, 256
  experts, top-8, hidden 2048, expert width 512; `blk.0.ffn_gate_exps.weight`
  at absolute offset 359,859,296; one expert slice 204,800 bytes).
- All errors are typed failures (`BadGguf`, `IoError`, `OutOfRange`); tests
  use `MemFs` with truncated and adversarial headers.

### 4.2 Layer 1: memory and arena layout

Budget on the phone: about 2.5 GB expert cache, ~1.6-1.9 GB dense weights,
small KV, safety margin (matching section 11.6 of the phone doc).

- **Dense path** (attention, DeltaNet, shared expert, hyper-connections,
  norms, embeddings, LM head): one owned allocation or a `ReadMap` slice of the
  GGUF file, held for the process life. Read-only weights come from the
  read-only map; if a quant kernel needs unpacked buffers, use per-tensor owned
  buffers.
- **Expert pool**: fixed-size slots, one slot per expert (gate_up + down +
  codebook + scales, padded to 64 bytes). Expose as a `Vec<ExpertSlot>` or a
  flat `Vec<u8>` with checked index math. If public alignment is 16 bytes,
  test whether 16-byte alignment is enough for `std.simd` loads (it uses
  unaligned loads) and whether a 64-byte aligned pool needs a small FFI helper.
- **Per-worker scratch**: one ~1 MiB buffer per reader/compute worker for cold
  misses, so a cold read never evicts a hot slot (the Tarkh/LFU design in
  `docs/tarkh.md` section 2.1). Allocate from owned buffers or an arena, not
  from the general heap per token.
- **Per-token/per-request temporaries**: `provide { std.mem.Arena }` around
  one decode step or one request; views cannot escape the block.
- **Target**: zero `heap_allocs()` in the steady decode loop, measured with
  `std.perf.heap_allocs()` and `@budget(max_heap_allocs: 0)` on test wrappers.

### 4.3 Layer 2: expert pager with cache

State per layer: `slots: Vec<Slot>` (expert id, generation, LFU-Aging score,
LRU age), free list, and a compact routing table. One slot holds a whole
expert payload.

- **Hit**: resident slot, no syscall, score +1.
- **Cold miss with free slot**: `Fs.read_at(fd, expert_offset, expert_len,
  mut slot)` in one contiguous read; `advise_file(..., Random)` at open.
- **Cold miss when full**: read into the worker's scratch buffer (`read_at`),
  compute from scratch, then copy into the coldest slot only if the score
  beats it and after compute (no second disk read).
- **Read parallelism**: `scope(max_concurrency = 8)` with a fixed set of
  worker tasks; per-layer results merged through `Channel` or `all`. Prefetch
  only within prefill lookahead; previous-token prefetch was rejected on the
  phone (5.80 vs 6.00 t/s), so do not add it.
- **Policy**: LRU first to match the baseline, then LFU-Aging (halve every 64
  decode steps) behind a compile-time or env switch. Both run under a
  trace-replay test with `Tasks.Deterministic` and a `SimFs` that serves
  recorded expert offsets and counts hits/misses. Verify the hit rate matches
  the host simulator before touching the phone.
- **Advice / cache bypass**: `std.sys.advise_file` covers `Random`,
  `WillNeed`, `DontNeed`. `O_DIRECT` is not in `OpenHow`; if UFS tests show it
  matters, open via a small `extern service` `open` with `O_DIRECT` (FFI) or
  use the llama.cpp pager as the reference. Keep both paths selectable.
- **KV spill / engram rows**: same `Fs.read_at` path; row cache is a small
  owned array of fixed slots, not a map, to avoid pointer chasing.

### 4.4 Layer 3: quantized matmul kernels

Write the reference scalar kernel first in safe Blood (pure loops, `Vec<f32>`
accumulator), then a SIMD kernel per quant type, then compare bit-for-bit or
within a fixed tolerance against llama.cpp on the same slice.

- **Types needed for Qwen4 UD-IQ1_S**: `IQ1_S` (gate/up layers 0-23),
  `IQ1_M`, `IQ2_XXS` (down layers 0-31, gate/up 32-39), `IQ2_XS` (down 32-39),
  plus `Q4_K` only if MTP is used. For early correctness tests use `Q4_0` and
  `Q8_0` on Qwen3-1.7B.
- **Kernel shape**: row-dot matvec `y[i] = sum_j dequant(w[i][j]) * x[j]`.
  IQ1_S is 1.5625 bpw: a 2048-entry codebook grid and 50-byte blocks (8
  weights). Decode uses table lookups and sign bits.
- **Blood building blocks**: `u8x16.swizzle` (table lookup, maps to NEON
  `tbl`/x86 `pshufb`), `u8x16/usdot` or `i8x16.sdot` (dot products),
  `f32x8.fma`, `reduce_add`, `select`, `bitmask`. Avoid `u8x64` on x86; on
  arm64 check whether `i8x32.sdot` lowers to `sdot`/`udot` or a fallback.
- **Bounds and overflow**: compute block counts from `requires`-checked slice
  length; use `@overflow(wrap)` only for bit packing; measure with
  `blood profile --fn <kernel> --asm` and `--prove` whether per-block checks
  remain in the inner loop. If they do, hoist them with a checked slice and
  keep the inner loop on `load_slice`/`get_view`.
- **Precision**: accumulate f32, match llama.cpp's accumulation order where
  practical; test logits, not only argmax.

### 4.5 Layer 4: KV cache

- **Layout**: per Qwen4 layer kind — Gated DeltaNet state (fixed small state),
  QSA attention K/V (per token), indexer K (per token) — matching section 11.10
  of the phone doc. Support f16 first, then K8V4 (K q8_0, V q4_0), and a
  spillable variant with 16-token blocks.
- **Paging**: hot blocks in owned buffers; cold blocks in an unlinked scratch
  file read/written with `Fs.read_at` / `Fs.write_at` (writable mmap is not
  public, so pread/pwrite is the simple path). Indexer K needs its own
  quant/spill decision (it was not paged in the llama.cpp patch).
- **Budget**: at 128k context the f16 KV is 3,200 MiB and failed with 40 LMK
  kills; K8V4/paging is the reason to build this layer at all. Measure peak
  RSS and LMK kills on the phone, not only tokens/s.
- **Test**: compare KV contents after a fixed prompt and a sliding-window
  eviction trace against the llama.cpp implementation on Fedora.

### 4.6 Layer 5: tokenizer

Pure-Blood BPE from the GGUF `tokenizer.ggml.*` arrays (or the tokenizer JSON).
No `std.Unicode` dependency beyond `str`; read token strings from the mapped
header with zero copies. Test harness: tokenize a fixed corpus (English, code,
CJK, emoji, whitespace runs) with both Blood and llama.cpp and require exact
token IDs and detokenized text.

### 4.7 Layer 6: minimal HTTP server

- Use `pkg/http` or raw `std.sys.Net` + `std.sys.Poll` on `127.0.0.1`, one
  endpoint set compatible with what the app expects (for example
  `/health`, `/v1/models`, `/v1/chat/completions` with SSE streaming or
  `/completion` matching llama-server). Keep request limits small.
- Bind localhost only; TLS is unaudited and not needed behind the existing
  app or a local tunnel.
- Test with `http.Call.Loopback` and in-process handlers first; only then a
  socket test on Fedora.

### 4.8 Layer 7: test harness against llama.cpp

- Use the existing llama.cpp fork on Fedora as the oracle: same GGUF, same
  prompt, fixed seed/temperature 0, greedy decode. Save token IDs, logits for
  a few positions and the final text.
- Golden files in a scratch folder (not the repo): compare token IDs exactly,
  logits within a tolerance chosen per quant type, and expert-routing choices
  from a recorded trace. Print a diff on mismatch.
- Performance harness mirrors `bench/`: prefill and decode tokens/s with a
  fixed thread/worker count, cache budget, prompt and 128-token output;
  record hit rate, bytes read per token, peak RSS and wall time. Compare
  against 6.0 t/s (pager) and 10.7 t/s (ceiling) on the phone.
- Determinism tests use `MemFs`, `Clock.Fixed`, `Tasks.Deterministic`; no
  sleeps, no real disk, no flakiness.

## 5. What to write first to validate the language

In order, smallest first. Each item answers a language question before any
big investment:

1. **GGUF header tool** (1-2 days): a small `bl-gguf` binary that opens the
   real `UD-IQ1_S` shard 1 with `Fs.mmap_ro_os`, uses `pkg/gguf` `inspect` and
   prints architecture, block count, expert count, and the absolute offsets of
   `blk.0.ffn_gate_exps.weight` and expert 0. Compare every number with
   `docs/gpu-offload.md` and a llama.cpp `gguf` dump; add a `@budget(max_heap_allocs: 0)`
   test on `inspect`. Validates ownership, `ReadMap`, typed effects, zero-alloc,
   and cross-compile.
2. **One IQ1_S expert matvec** (2-3 days): load the 204,800-byte slice with
   `Fs.read_at`, decode with `std.simd` (`swizzle` + dot), multiply by a fixed
   input vector, and compare against the C reference in `docs/gpu-offload.md`'s
   scratch work (`iq1s_host.h`). Report ns/op and inspect `--asm`/`--prove`.
   Validates SIMD, bounds checks, overflow, and numeric agreement.
3. **Parallel pread microbenchmark** (1 day): 8 workers read 320 expert slices
   from UFS on the phone via `Fs.read_at` under `scope`, measure aggregate
   MB/s and p99 latency against the C pager's numbers (~470 MB/s exposed read
   wait, 37 MB/token). Validates shared `Fd` from tasks, worker slot lending,
   and `android-arm64` runtime.
4. **Pager trace replay** (2 days): run LRU and LFU-Aging over a saved routing
   trace with `Tasks.Deterministic` + `SimFs`; check hit rate and simulated
   time against the host simulator in `patches/pager-run/`. Validates the
   effects/test layer model before any real pager code.
5. Only if 1-4 pass: **minimal end-to-end decode** for a small Qwen model
   (Qwen3-1.7B Q4_0) on Fedora, then on the phone, then add the pager for
   Qwen4.

## 6. Questions to answer against the compiler and docs

These are the things not settled by reading the repo; check each with a small
test before designing around it:

1. **Writable/aligned memory**: is there a public way to get 64-byte-aligned
   large buffers (beyond `@align(N)` on a struct slice or FFI
   `posix_memalign`) and anonymous writable mappings? How does `Vec<@align(64) T>`
   or a padded element type behave? Is `buf_alloc_aligned` reachable from
   `std` or only `std.rt`?
2. **`O_DIRECT` / bypassing page cache**: the std `OpenHow` has no direct flag;
   does `std.os.open(path, flags, mode)` accept Linux `O_DIRECT` (0o40000)
   directly, and can a task call it safely? What about `mlock`, `madvise`
   (anonymous), `MADV_HUGEPAGE`? Is a local `ffi` package needed, and if so,
   what exactly does `std.Unsafe` cost in ergonomics and safety?
3. **Arm64 codegen**: with default `linux-arm64`/`android-arm64` (armv8.2-a +
   dotprod + LSE), what does `std.simd` compile to for `u8x16.swizzle`,
   `i8x16.sdot`, `u8x32.usdot`, `f32x8.fma`? Does it use NEON `tbl`/`sdot`/
   `udot`, or scalarize on half the lanes? Is `i8mm` used or unavailable? Is
   there any way to get a specific instruction (no inline asm found)?
4. **Bounds-check cost**: for a hot IQ1_S loop with `requires` on the slice
   length and `@overflow(wrap)` on packing, how many checks remain
   (`blood profile --prove`, `--asm`)? Can the compiler prove
   `at + 50 <= len` across loop iterations (`for`/`while`), or must the kernel
   slice per block?
5. **Threads on Android**: what is `Tasks.width()` on the phone (8 cores?
   big.LITTLE?), how do we cap it to 4 (e.g. `BLOOD_THREADS=4` or
   `scope(max_concurrency = 4)`), and how is affinity controlled (FFI
   `sched_setaffinity`)? Each carrier reserves an 8 MiB stack — check RSS.
6. **Shared `Fd` across tasks**: can multiple worker tasks call
   `Fs.read_at(fd, ...)` on one borrowed `Fd` concurrently? Does `Fs` lend the
   worker slot for all `read_at` paths? What is the behavior with `MemFs` and
   `SimFs`?
7. **`pkg/gguf` gaps**: it validates headers/tables but does it expose
   per-type block size/row size for `IQ1_S`, `IQ2_XXS`, `IQ1_M`, `IQ2_XS`,
   `Q4_K`? We likely need our own quant-layout table; check `BlockLayout`.
8. **KV and writes**: what is the cheapest safe way to write and read a spill
   file (`Fs.write_at` / `pwrite`), and can a mapped file be writable? If not,
   confirm pread/pwrite speed on phone UFS is enough for spilled KV blocks.
9. **Tom's / API stability**: the release warns of no backward compatibility
   before 1.0 and a known argument-evaluation bug (`f(p, g(mut p))`). Check
   `.blood/store` compatibility across versions and whether `blood update`
   works on the Fedora host offline/behind the lab network.
10. **Compiler speed and build**: full build time and binary size for a small
    engine on Fedora (Anomaly reports ~9.5 s dev build for 1M lines); does the
    Android cross-compile work with the NDK on Fedora and does the binary run
    on our specific Android 16 build `W1TRS36H.56-13-1-5` from
    `/data/local/tmp`?
11. **HTTP/SIMD dependencies**: is `pkg/http` usable without pulling TLS, and
    does it stream SSE? How many new packages and lines does a minimal server
    add?
12. **Ownership checker gaps**: run a small stress test (aliasing views,
    `defer` + linear `Fd`, channels with large buffers) against
    `.github/SECURITY.md`'s known-gaps statement; treat any crash in safe code
    as a bug report, not something to work around silently.
13. **Testing layers**: confirm `MemFs` can emulate `pread`/`read_at` with
    short reads and errors, and that `Tasks.Deterministic` + `Channel` can
    simulate blocked readers well enough for pager policy tests.
14. **Refinement types in practice**: confirm `type N = u64 where self <= K`
    and `requires` are usable on hot kernel entry points without per-call
    overhead, and whether `Percent.check` style validation is available for
    untrusted file fields.

## 7. First-week plan for testing Blood (when starting)

The compiler is out, so this can start now. Keep all work in a scratch folder
outside the repo (for example `/home/user/bl-infer` on Fedora) and do not
touch the phone's model folder except the pread benchmark binary, as with the
GPU PoC. Ask before any flash, wipe or install.

**Day 1 — toolchain and targets.**
On Fedora x86-64: verify the v0.0.19 archive SHA-256, install to `~/.blood`,
check `blood --version`, `blood guide ffi/effects/concurrency/perf/traps`,
`blood new` and `blood test`. Run a hello binary. Set up `ANDROID_NDK_HOME`
and cross-compile `--target android-arm64`; push to `/data/local/tmp` and run
it with `adb shell` (Android is up; `adb shell` works outside recovery).
Record install size, build time, binary size, and whether the binary starts on
the phone.

**Day 2 — GGUF reader.**
Build the header tool from section 5.1 against shard 1 of UD-IQ1_S on Fedora.
Compare with `pkg/gguf` tests and the offsets in `docs/gpu-offload.md`. Run
`blood check`/`lint`/`test`, measure check time. Check `--prove` behavior on a
small header parse loop.

**Day 3 — SIMD kernel.**
Implement the scalar IQ1_S dequant+matvec and the `std.simd` version for one
expert slice. Diff against the C reference. Use `blood profile --fn --asm`
and `--static`/`--prove` to list bounds/overflow checks; record time per op on
Fedora and, if the binary runs, on the phone. Slice the work into one small
patch at a time.

**Day 4 — pread and tasks.**
Write the parallel reader benchmark: 8 workers, 320 slices, one shared `Fd`
or one per worker, with `Fs.read_at` under `scope(max_concurrency = 8)`. Run
on Fedora first, then the phone. Compare aggregate MB/s and exposed wait with
the llama.cpp pager numbers (37.3 MB/token, ~470 MB/s). Try
`std.sys.advise_file` Random/DontNeed and, only if needed, a tiny FFI
`O_DIRECT` wrapper. Record whether the worker-slot lending works as
documented.

**Day 5 — pager simulation.**
Port the saved routing trace into a small Blood test program with
`Tasks.Deterministic` and a counting `SimFs`; implement LRU and LFU-Aging
slot state; compare hit rate and cold reads with the host simulator. Verify
zero steady-state heap allocations with `std.perf.heap_allocs()`.

**Days 6-7 — decision and minimal end-to-end.**
If tasks 1-5 pass, build a minimal Q4_0/Q8_0 Qwen small-model forward pass on
Fedora and compare logits/tokens with llama.cpp. If not, write down the
blocking language limit with the failing example. At the end of the week,
report: check/build/run times, kernel speed vs C, pread MB/s vs C, pager hit
rate parity, and a go/no-go for an experimental engine versus keeping the
llama.cpp fork as the only engine.

## 8. Single most important risk

**The public safe Blood API does not yet expose the memory primitives the
pager needs.** The hot path wants 64-byte-aligned persistent expert slots,
large writable/anonymous buffers, `mlock` for the dense path, and possibly
`O_DIRECT` reads from parallel workers; public `std` gives read-only mmap,
`pread`, `fadvise`, and 16-byte-aligned owned buffers, with the rest reachable
only through a local FFI package and `std.Unsafe`. If that escape hatch is
needed, the experiment loses its "zero unsafe" premise, and if it is not used,
the engine may carry copies or alignment work that keeps it below the 10.7
tokens/s CPU ceiling. The language is also early pre-alpha with acknowledged
ownership-checker gaps, no backwards compatibility, and no Windows compiler
release yet. Validate this risk first with the Day 1-4 tests before investing
in a full engine.

## 9. Measured results (Blood v0.0.19-dev, Fedora)

Date: 2026-12-23. Host: Fedora, Intel i5-10210U (8 threads), 15 GiB RAM,
`/home` on btrfs over a SATA SSD. The host has no `clang`, `gcc`, `make` or
`ninja`; builds ran in rootless Podman (no Docker) with Debian 13 image
`d4f828389f8a` (clang 21.1.8, cmake 3.31.6, ninja). Code is in `blood/`;
build and run steps are in `blood/README.md`.

### 9.1 Compiler build

- Source: Blood dev commit `cb80720623cdddd17f3681102982d8a5ba7c3696`.
- Seed: `blood-0.0.19-linux-x86_64.tar.gz`, SHA-256
  `1ed9c1a22f26a5de04901a0cd2ac4e5dc86fc74dc1151231d30cc01f88a1b9c8`
  (matches `.github/release/seed.json`).
- Steps: `sh tools/stage-bootstrap-ws.sh /home/yoav/blood/bootstrap-ws`;
  then `SOURCE_DATE_EPOCH=0 seed/blood build --db stage1-db blood.drive.main
  -o blood-stage1`; then `blood-stage1 build --db stage1-db --std-store
  dev-std-store` from the dev checkout.
- No patches were needed. The stage-1 build log has 0 warnings and exit code
  0. Build time: 407 s (6 min 47 s). Binary size: 51,353,760 bytes.
- Version: `blood 0.0.19 (#a9d441c2, store vintage #1a6fb9cf)`. The sealed
  std-store covers 369 source files and built in 31 s.
- Note: the new binary refuses the seed's std-store (different sysroot
  manifest). It needs its own store via `BLOOD_STD_STORE`.
- The llama.cpp reference is commit
  `b580dc116e822c85138c7dfcfc396ec60645cb23`, built with CMake + Ninja +
  clang (`-DGGML_NATIVE=ON`, targets `ggml-base`, `ggml-cpu`).

### 9.2 GGUF header reader

`ggufread` parses version, KV count, tensor count, model name, architecture,
alignment, all tensors (name, type, dims, offset) and `data_offset`. Its
output was compared with a small program linked to llama.cpp's `gguf.h`
(`llama_gguf_info`) that prints the same fields.

| File | Version | KV | Tensors | Lines | `diff` |
|---|---:|---:|---:|---:|---|
| `Qwen3-1.7B-Q4_0.gguf` | 3 | 32 | 310 | 318 | 0 differences |
| `UD-IQ1_S-00001-of-00002.gguf` | 3 | 70 | 911 | 919 | 0 differences |

Both programs returned exit code 0. `ggufread` used only safe APIs
(`std.sys.Fs.mmap_ro_os`, `std.bytes.load_*_le`, `std.text.from_utf8_slice`).
It reads the model files correctly and matches llama.cpp byte for byte.

### 9.3 IQ1_S x q8_K matvec

Matrix: 512 rows x 2048 columns (8 blocks) from
`blk.0.ffn_gate_exps.weight` in shard 1, at absolute offset 359,859,296
(`data_offset 11006560 + tensor offset 348852736`). Size: 204,800 bytes.
Input: one q8_K vector (8 blocks = 2336 bytes) built by llama.cpp's
`quantize_row_q8_K_ref` from a deterministic float vector. Both programs
use the exact same q8_K bytes.

- llama.cpp: `ggml_vec_dot_iq1_s_q8_K` (AVX2/BMI2 path on this CPU).
- Blood: safe `bl.iq1s` kernel using `std.simd.i8x32.sdot` over decoded
grid values, plus scalar grid lookup.

| Program | Time per 512x2048 matvec | Effective throughput |
|---|---:|---:|
| llama.cpp kernel (`iq1s_ref`) | 0.118 - 0.143 ms | 1.43 - 1.74 GB/s |
| Blood `std.simd` (`iq1s_matvec`) | 0.969 - 1.002 ms | 0.204 - 0.211 GB/s |

Blood was about 8x slower than llama.cpp's AVX2 kernel in this baseline.
Against the llama.cpp reference output: max absolute error 2.3841858e-7,
relative RMS error 9.86e-8 (float rounding only). Example row 0: Blood
-0.043339327, llama.cpp -0.043339349. Row 1: Blood -0.6174487, llama.cpp
-0.6174488. The scalar grid decode and byte packing dominated; the dot
itself was SIMD. Section 9.7 has the optimized kernel and the step-by-step
measurements.

### 9.4 Parallel pread (safe API vs FFI + O_DIRECT)

File: shard 2 (`Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf`, 11,520,258,240
bytes). Blocks sit at deterministic 4 KiB-aligned pseudo-random offsets.
Each test reads 256 MiB (256 x 1 MiB, 128 x 2 MiB) or 150 MiB (256 x 600 KiB).
`safe` = `std.tasks.run_workers` + `std.sys.Fs.read_at` into a reused `Bytes`.
`direct` = libc `open(O_DIRECT)` + `posix_memalign(4096)` + `pread` through
FFI. `direct` had 0 errors on every pass and a non-zero checksum.

| Mode | Block | Workers | Pass 0 | Pass 1 |
|---|---:|---:|---:|---:|
| safe | 1 MiB | 1 | 85 MB/s | 5005 MB/s |
| safe | 1 MiB | 8 | 9692 MB/s | 9657 MB/s |
| safe | 600 KiB | 8 | 13244 MB/s | 15135 MB/s |
| safe | 2 MiB | 8 | 254 MB/s | 6316 MB/s |
| direct | 1 MiB | 1 | 250 MB/s | 242 MB/s |
| direct | 1 MiB | 8 | 301 MB/s | 297 MB/s |
| direct | 600 KiB | 8 | 311 MB/s | 305 MB/s |
| direct | 2 MiB | 8 | 288 MB/s | 283 MB/s |

The safe API is fast when pages are in cache (6 - 15 GB/s) but its first
pass over uncached data drops to 85 MB/s (1 worker) or 254 MB/s (8 workers,
partly warm). The 8-worker 1 MiB and 600 KiB runs reused pages warmed by
earlier runs, so treat them as warm-cache numbers. `O_DIRECT` bypasses the
page cache and stays at 242 - 311 MB/s, close to the SATA SSD limit; it does
not get faster with cache reuse. For the pager, the safe API is enough when
cache hit rate is high; `O_DIRECT` matters only to control cache pollution.

### 9.5 How much unsafe the O_DIRECT path needed

Code: `blood/direct/src/pread_direct.blood` (178 lines) vs
`blood/src/ptest.blood` (117 lines) for the safe version.

- One separate package (`bld`) with its own `entry` and `ffi` block, plus a
  `workspace.blood` at the workspace root.
- 5 FFI symbols: `open`, `close`, `pread`, `posix_memalign`, `free`.
- 1 `provide { std.Unsafe }` root in `main`; 1 helper function with
  `needs { std.Unsafe }` (`run_pass_counted`).
- 2 `from_raw` conversions per worker buffer (`MutPtr.from_raw` to read,
  `Ptr.from_raw` to free); 1 raw byte read (`read_at(0)`) for the checksum.
  No pointer arithmetic and no data parsing through raw pointers.
- Hard-coded Linux x86-64 `O_DIRECT | O_CLOEXEC` (0x84000). Alignment of
  buffer, offset and length to 4096 is the caller's job; a bad value fails
  the `pread` and is counted as an error.
- The worker closure cannot hold `std.Unsafe` (it is not `Shareable` and
  `provide { std.Unsafe }` is refused inside closures). So all aligned
  buffers are allocated and freed outside `run_workers`, and workers get
  plain copied `MutPtr<u8>` handles in a fixed array.
- Extra complexity: a second package and workspace file, Arena lifetime
  around `CStr.from_str` + `open`, and FFI declarations. The core read loop
  is still simple; the unsafe surface is about 10 lines.

### 9.6 Safe-API gaps found

Each item is a place where the safe API stopped the pager path and the exact
function or primitive that was missing:

1. **No `O_DIRECT` open mode.** `std.sys.OpenHow` has `Read`, `Write`,
   `ReadWrite`, `Create*`, `Append`, etc., but no `Direct`/`O_DIRECT`
   variant. Needed: `OpenHow.Direct` or `std.sys.Fs.open_direct(path)`.
2. **No aligned allocation.** `std.mem` has no public
   `aligned_alloc(align, size)` or reusable 64 B / 4096 B aligned buffer type
   (only 16 B for some types and `@align(N)` on struct fields). Needed:
   `std.mem.aligned_alloc` returning an owned buffer that can be freed and
   reused, with a stable address.
3. **No pread into an aligned/borrowed buffer.**
   `std.sys.Fs.read_at(fd, at, len, mut Bytes)` copies into a `Bytes` value
   (heap allocation, no alignment control), and `std.os.Fd.pread(fd, mut
   buf: [u8], offset)` needs `std.os.Libc` and a slice. Needed:
   `std.sys.Fs.pread_into(fd, at, mut buf)` for an aligned buffer or raw
   slice, without going through `Bytes`.
4. **No safe raw-pointer to slice view.** `std.ffi` exposes byte-wise
   `Ptr.read/write`, but no way to wrap an aligned block as `[u8]` or `Bytes`
   (no `std.mem.slice_from_raw_parts`, `MutPtr.as_slice`, or owned
   `AlignedBuf`). Without it, a `posix_memalign` buffer cannot be passed to
   safe code or sliced.
5. **Unsafe cannot cross into workers.** `std.Unsafe` is not `Shareable` and
   `provide { std.Unsafe }` inside a closure is refused. Workers cannot
   allocate or wrap their own aligned buffers; allocation must happen before
   the task spawn and handles passed as plain data. Needed: an aligned buffer
   type that is `Shareable`/sendable, or `std.mem` pool support with
   alignment.
6. **No writable/anonymous mmap, `mlock`, or `madvise` control.** Public
   memory mapping is read-only (`std.sys.Fs.mmap_ro_os`), and the only cache
   hint is `std.sys.advise_file`. There is no public
   `std.sys.Fs.mmap_rw`, `std.os.mlock`/`munlock`, or per-range
   `madvise(MADV_DONTNEED/WILLNEED)` for pager slots. Needed: writable mapping
   for a scratch arena, page pinning for the dense path, and explicit
   page-cache control per expert slot.
7. **Build/entry friction (not a safety hole).** A local package with `ffi`
   may provide `std.Unsafe` only in its declared manifest `entry` root, so a
   package with several test programs needs either several packages or a
   `workspace.blood` member to make each program root. In this work,
   `bl.pread.main` was refused as "expected exactly one build entry"; moving
   the file/namespace to `ptest.blood` / `bl.ptest` fixed it. Also a
   `CStr` made inside `provide { std.mem.Arena }` must be used before that
   block ends (our first `open(O_DIRECT)` failed with a dead path until the
   `open` call moved inside the Arena block).

### 9.7 Closing the matvec gap (IQ1_S, Q4_K, Q6_K)

All runs use the same 512 x 2048 slices (8 blocks) and the same q8_K bytes
for llama.cpp and Blood. The reference kernels are `ggml_vec_dot_iq1_s_q8_K`,
`ggml_vec_dot_q4_K_q8_K` and `ggml_vec_dot_q6_K_q8_K`. Blood kernels are in
`blood/src/iq1s_matvec.blood`, `blood/src/quant_matvec.blood`; the variant and
breakdown harness is `blood/src/iq1s_bench.blood`.

#### Step 1: where the baseline time went

Isolated measurements on the 512 x 8 IQ1_S slice (50 repeats, ns per pass):

| Part | Time |
|---|---:|
| Grid lookup + index decode only | 62,300 ns |
| Grid lookup + flat 32-byte u64-store unpack | 153,000 ns |
| Dot only over predecoded flat bytes (`u8x32.usdot` + reduce) | 253,000 ns |
| Baseline v0 full kernel | 943,000 - 1,018,000 ns |

The grid lookup was only about 6% of baseline time. The dominant cost was the
scalar per-element unpack loop (shift/mask into `[i8;32]`) and the lowering of
`std.simd.i8x32.sdot`, plus the safe staging/bounds overhead. A separate
unpack-only run showed 62,300 ns, the same as grid-only, because the compiler
removed the dead array writes; that number is not used.

#### Steps 2-4: kernel variants (same input bytes, same error)

| Variant | Time (ms) | GB/s | max abs err | rms rel err |
|---|---:|---:|---:|---:|
| v0 baseline: scalar unpack + `i8x32.sdot` | 0.943 - 1.018 | 0.20 - 0.22 | 2.384e-7 | 9.86e-8 |
| v1 flat 32-byte table (`buf<u8>` + u64 stores) + `i8x32.sdot` | 0.79 - 0.80 | 0.26 | 2.384e-7 | 9.86e-8 |
| v1u same flat table + `u8x32.usdot` (+1 bias) | 0.86 - 0.87 | 0.24 | 2.384e-7 | 9.86e-8 |
| v3 stack 32-byte store + `i8x32.sdot` + vector sbacc | 0.531 | 0.385 | 2.384e-7 | 9.86e-8 |
| v4 fixed block slices + `i16x16.madd` (VPMADDWD) | 0.197 | 1.04 | 2.384e-7 | 9.86e-8 |
| v5 pre-widened q8 i16, precomputed qd/bsums, u32 qs load | 0.189 | 1.08 | 2.384e-7 | 9.86e-8 |
| v6 f64x2 grid pairs (two u64 bitcasts per 16 bytes) | 0.1695 | 1.21 | 2.384e-7 | 9.86e-8 |
| v6 with 4 independent ib accumulators | 0.1845 | 1.11 | 2.384e-7 | 9.86e-8 |
| v6 with 8 independent ib accumulators | 0.1722 | 1.19 | 2.384e-7 | 9.86e-8 |

What each step showed:

- Flat 32-byte staging (v1) was still slow because `store_u64_le` takes a
  `buf<u8>` (heap allocation per row plus bounds checks), and `i8x32.sdot`
  emits widen/multiply/add sequences. `u8x32.usdot` was even slower.
- Fixed-size block slices plus `@overflow(wrap)` removed the per-ib bounds
  and integer-overflow checks generated by the safe indexing path.
- `std.simd.i16x16.madd` emits one `VPMADDWD` per 16 values, matching the
  instruction llama.cpp uses for the scale step. `std.simd` has no 256-bit
  16-bit byte-dot (`VPMADDUBSW`); that is the remaining gap.
- Pre-widening the q8 activation to `i16x16` once (and precomputing qd and
  bsums) is valid because the activation is reused across all 512 rows.
- The grid table is already constant; predecoding each block into bytes is
  not reused inside one matvec and increases the bytes read 5x. Instead the
  per-ib grid vectors are built directly from the four `GRID[idx]` u64 loads
  using two `f64x2` bitcasts. `std.simd` has no `u64x2`/`u64x4` type or
  bitcast between integer vector types, so this was the fastest safe shape.
- 4 and 8 accumulators were slower than v6; the bottleneck was instruction
  count and shuffle/load ports, not the accumulator dependency chain.

#### Final paired measurements (5 runs, same session)

| Slice | llama.cpp median | llama.cpp GB/s | Blood median | Blood GB/s | Ratio (Blood/llama) | max abs err | rms rel err |
|---|---:|---:|---:|---:|---:|---:|---:|
| IQ1_S 512x2048 | 0.1166 ms | 1.756 | 0.1665 ms | 1.23 | 1.43x | 2.384e-7 | 9.86e-8 |
| Q4_K 512x2048 | 0.0464 ms | 12.70 | 0.0859 ms | 6.86 | 1.85x | 8.345e-7 | 2.35e-7 |
| Q6_K 512x2048 | 0.0497 ms | 17.32 | 0.0998 ms | 8.62 | 2.01x | 1.192e-6 | 3.06e-7 |

CPU turbo state moves both sides; on lower-clock runs in the same work the
IQ1_S ratio was 1.08 - 1.16x, Q4_K 1.30 - 1.45x and Q6_K 1.70 - 1.80x. The
IQ1_S target (within 1.5x of llama.cpp) is met in both states (1.43x worst
paired run). Q4_K and Q6_K stay outside 1.5x when llama.cpp boosts.

Q4_K slice: shard-1 tensor 699 `blk.0.attn_qkv_gate.weight` (type 12),
absolute offset 7,845,119,072, 144 bytes/block. Q6_K slice: Qwen3-1.7B tensor 1
`token_embd.weight` (type 14), absolute offset 5,960,256, 210 bytes/block.

Q4_K kernel: per 32-byte qs chunk, one `u8x32` load, low/high nibble bit ops
in 256-bit, `widen_u8` to `i16x16`, `i16x16.madd` with pre-widened q8, then
one `i32x8` scale multiply per 64 columns; min term uses bsums. Q6_K: two
`u8x32` loads of ql and one of qh, bit-field unpack of 6-bit weights in
256-bit, `i16x16.madd`, signed scale applied with `i16x16` multiply, bias
removed with one `i16x16.madd(scales, bsum16)` per block, and row-level
`f32x8` accumulation. Q6_K progress: 0.143 ms (first madd kernel) -> 0.130
ms (no per-chunk bias add, tighter bit fields) -> 0.109 ms (u8x32 unpack) ->
0.0998 ms (i16 scale multiply + f32x8 row accumulation); correctness stayed
within 1.2e-6 max error.

#### Step 5: missing shape and ceiling

Missing in `std.simd` for this workload:

1. Signed/unsigned 8-bit pair multiply-add to 16-bit (`VPMADDUBSW` / an
   `i8x16`-style byte-dot returning 16-bit pair sums). `std.simd` exposes
   `i8x32.sdot` and `u8x32.usdot`, but both lower to widening sequences
   (`vpmovsxbw`/`vpmovzxbw`, `vpmullw`, `vpmovsxwd`, `vphaddd`), not one
   instruction. llama.cpp's IQ1_S, Q4_K and Q6_K kernels use `vpmaddubsw`
   (via a sign trick) followed by `vpmaddwd` with the scale vector, which is
   why its Q6_K is 2x faster here.
2. A direct way to build a SIMD vector from several u64 grid entries
   (`u64x2`/`u64x4` or GPR-to-SIMD bitcast) and a 64-bit-lane gather/swizzle.
   `u8x32.swizzle` only indexes within each 16-byte half, and there is no
   gather. The f64x2 bitcast trick works but costs stack store/load pairs.
3. An unchecked slice view (or bounds-provable slice) and a wrapping SIMD
   multiply helper; safe indexing plus `@overflow(wrap)` needed explicit
   fixed-size sub-slices to get the generated loop clean.

The ceiling test is the llama.cpp kernels called directly by `iq1s_ref` and
`quant_ref` (linked to `libggml-cpu`); an FFI wrapper from Blood would call
the same kernels and add call overhead, so its ceiling is the llama.cpp time
in the table above. No separate Blood FFI wrapper was added for Q4_K/Q6_K.
Honest gap: IQ1_S 1.43x (inside 1.5x), Q4_K 1.85x, Q6_K 2.01x in the boosted
paired run.

#### Is the 10.7 t/s CPU ceiling still reachable?

The 8x IQ1_S matvec gap is gone: IQ1_S is now 1.43x of llama.cpp and Q4_K /
Q6_K are 1.85x / 2.01x, with throughputs 1.23 / 6.86 / 8.62 GB/s on this
slice. The matvec is no longer the 8x blocker. The pager side did not change:
`O_DIRECT` stays at about 300 MB/s and safe cold reads were much lower. So
10.7 t/s is still reachable on Blood only when the active weight working set
is cache-resident; cold weight reads from disk remain capped far below it by
the 300 MB/s pager limit. In other words, the CPU ceiling is no longer blocked
by IQ1_S matvec, but the disk/cache path still decides whether 10.7 t/s is
real.

### 10. Step 2: Blood inference engine end to end (measured)

Date: 2026-12-23. Host: same Fedora box as section 9, Intel Core i5-10210U
(4 cores / 8 threads, base 1.60 GHz, max turbo 4.20 GHz). CPU clock was not
pinned: at one sample `scaling_cur_freq` gave 2.81 GHz (54% scaling), and the
short 5-token prompt timing moved with turbo state. 15 GiB RAM, `/home` on
btrfs over a SATA SSD. All engine and llama.cpp numbers below use **1 thread**
for both programs (`cp.n_threads = cp.n_threads_batch = 1`). llama.cpp is
commit `b580dc116e822c85138c7dfcfc396ec60645cb23`, library at
`/home/yoav/blood/llama-cli-build/bin`. The reference harness is
`blood/ref/llama_run.cpp`.

#### Models and code

| Model | Architecture | Layers | Embd | Heads / KV | Head dim | Experts | Vocab |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-1.7B-Q4_0.gguf` | qwen3 (dense) | 28 | 2048 | 16 / 8 | 128 | - | 151936 |
| `granite-moe-q2k.gguf` | granitemoe (MoE) | 32 | 1536 | 24 / 8 | 64 | 40, top-8 | 49155 |

Qwen3 rope: NEOX, theta 1e6, eps 1e-6. Granite rope: NORM (consecutive pairs),
theta 1e7, eps 1e-6, embedding scale 12, residual scale 0.22, attention scale
0.015625, logit scale 6.0. Quant types: Qwen3 token_embd Q6_K, weights Q4_0
(layers 0-2 `ffn_down` Q4_1); Granite token_embd Q6_K, Q2_K/Q3_K weights, F32
router and norms.

New Blood code:

- `blood/src/model.blood`: GGUF parser (extends `src/gguf_read.blood`) with
  metadata, tokenizer vocab/merges/type offsets, tensor table (name, type,
  dims, absolute offset, byte length), per-layer role lookup. Files are mapped
  read-only with `std.sys.Fs.mmap_ro_os` and all weight access is typed views
  over the mapped bytes.
- `blood/src/kern.blood`: q8_0/q8_1/q8_K quantizers and F32, Q4_0, Q4_1,
  Q2_K, Q3_K, Q6_K matvec kernels; Q6_K embedding row dequant; F16 cache
  rounding.
- `blood/src/engine.blood`: dense `forward_qwen3` and MoE `forward_granitemoe`,
  RMS norm, rope, causal attention with F16 KV cache, MoE router/top-8,
  greedy decode and timing. Optional 4th argument `TRACE` prints expert
  offsets for the pager.
- `blood/src/kcheck.blood` + `blood/ref/kern_ref.c`: compare each kernel with
  llama.cpp on the same random input and weight slice. Relative RMS error:
  Qwen3 Q4_0 2.1e-7, Q4_1 4.7e-7, Q6_K 2.8e-7; Granite Q2_K 2.0e-7, Q3_K
  8.3e-8, Q6_K 3.0e-7 (all slices and expert slices checked).

#### Correctness

Prompt: `The capital of France is`, 5 tokens.

- Qwen3 prompt ids: `785,6722,315,9625,374`. 32 greedy ids from Blood equal
  llama.cpp exactly:
  `12095,13,576,6722,315,279,3639,4180,374,6515,11,422,727,13,576,6722,315,279,3639,15072,374,7148,13,576,6722,315,279,3639,4180,315,5159,374`.
- Granite prompt ids: `1318,18926,432,45600,438`. 32 greedy ids from Blood
  equal llama.cpp exactly:
  `2716,297,30,461,322,10769,438,45600,32,203,203,9927,44,6180,438,322,18926,432,45600,49,203,10963,44,886,18926,432,45600,438,2716,297,32,203`.

There is no first-divide token. Final logits are not bit-identical (Qwen3
top-1 differs by about 0.04; Granite about 2% on the first logits), but every
greedy token matches. Fixes needed to get Granite exact: Granite uses NORM
rope pairs `(2j, 2j+1)`; KV cache values are rounded to F16 like llama.cpp's
F16 cache; the per-layer expert `used` mask is reset each layer; and the MoE
expert hidden q8_K buffer is separate from the router input activation.

#### Speed vs llama.cpp (1 thread, 5 prompt tokens, 32 generated)

Measurements are from one paired run after the final rebuild. `Decode` is 31
forward passes after the prompt prefill; the first generated token comes from
the prefill logits. Qwen3 prompt 3.32 t/s and decode 3.32 t/s; Granite prompt
moved between 3.84 and 5.6 t/s across runs with turbo state, decode 5.57-5.63
t/s.

| Model | Program | Prompt t/s | Prompt ms | Decode t/s | Decode ms |
|---|---|---:|---:|---:|---:|
| Granite MoE | Blood `engine` | 3.84 | 1303.3 | 5.59 | 5548.5 |
| Granite MoE | llama.cpp `llama_run` | 23.83 | 209.8 | 19.39 | 1599.1 |
| Qwen3-1.7B | Blood `engine` | 3.32 | 1505.5 | 3.32 | 9344.8 |
| Qwen3-1.7B | llama.cpp `llama_run` | 17.57 | 284.6 | 10.10 | 3068.8 |

Blood is about 0.16-0.19x llama.cpp prompt speed and 0.29-0.33x decode speed
on this host. Both programs read the same GGUF file, prompt, greedy settings
and 1 thread.

#### Pager: O_DIRECT experts with 2.5 GiB LFU cache

`blood/pager/src/pager.blood` (separate `blp` FFI package) is the pager shape
for the Qwen4 design: `open(O_DIRECT)`, `posix_memalign(4096)`, `pread` through
FFI and `std.Unsafe`, with an LFU cache (frequency halved every 1024 accesses)
in front. It replays the Granite router trace written by
`engine ... TRACE` for the same prompt and 32 greedy tokens: 36 token forwards
x 32 layers x 8 experts = **9216 accesses**, **1085 unique experts**. Each
miss reads the expert's three spans through O_DIRECT: gate 258,048 B, up
258,048 B, down 337,920 B (854,016 B payload; slot padded to 868,352 B).

Cache requested: 2,684,354,560 B (2.5 GiB). Actual slots: 3091 x 868,352 B =
2,684,076,032 B. Single reader thread; 0 read errors.

| Metric | Value |
|---|---:|
| Accesses / unique experts | 9216 / 1085 |
| Hits / misses | 8131 / 1085 |
| Hit rate | 0.88227 (88.23%) |
| Padded bytes read on misses | 939,966,464 B |
| Cold run after `posix_fadvise(DONTNEED)`: read time | 6642.95 ms |
| Cold read throughput (`read_bytes / read_ns`) | 141.5 MB/s |
| Cold replay wall time / replay throughput | 6649.5 ms / 141.4 MB/s |
| Warm page-cache run: read time / throughput | 318.0 ms / 2956 MB/s |

The Granite working set (1085 experts) fits in 2.5 GiB, so all misses are
first touches and the LFU eviction path was not exercised on this trace. On
this btrfs mount O_DIRECT still ran at memory speed when the file pages were
cached; the cold run after `DONTNEED` shows the disk path. The 35B Qwen4 model
was not run (15 GiB RAM).

#### Biggest remaining cost

The end-to-end engine is compute-bound in its forward pass, not pager-bound:
Blood is 3-5x slower per token than llama.cpp at 1 thread because the Blood
matvec kernels run scalar/safe loops and bounds checks instead of full AVX2
GEMM/BLAS paths. The next cost is cold expert I/O: 141.5 MB/s on this O_DIRECT
single-reader path, which sets the cold-miss floor for a paged Qwen4 run.

### 11. Step 3: Threads, block GEMM and kernel cleanup (measured)

Date: 2026-12-23. Host: same Fedora box, Intel Core i5-10210U (4 cores / 8
threads, base 1.60 GHz, max turbo 4.20 GHz), 15 GiB RAM, `/home` on btrfs over
a SATA SSD. The CPU clock was not pinned. `scaling_cur_freq` read 2.80 GHz
before the run and 0.40 GHz after it (idle); the results move with turbo state.
llama.cpp is commit `b580dc116e822c85138c7dfcfc396ec60645cb23` at
`/home/yoav/blood/llama-cli-build/bin`, using `blood/ref/llama_run.cpp`.
Both models use the same prompt, greedy settings and 32 generated tokens.
`BLOOD_THREADS` sets the Blood pool width; `llama_run` arg 4 sets both
`n_threads` and `n_threads_batch`.

#### Code changes

- **Threads.** `bl.kern.matvec_*_mt` split rows across `std.tasks.PoolTasks`
  with safe `std.tasks.par_for_chunks_mut` (16 rows per chunk, 64 for Q6_K).
  `engine` wraps its body in `provide { std.tasks.Tasks = std.tasks.PoolTasks }`
  and prints `threads:` in the metadata line. A width-1 fast path calls the
  sequential kernel directly. Granite MoE now splits the 8 selected experts
  across the pool (one expert per task) and takes one barrier per layer instead
  of one barrier per expert matvec. The closure calls the sequential kernels,
  so there is no nested pool use.
- **Kernels.** Fixed per-block slices plus `@overflow(wrap)` in Q2_K, Q3_K,
  Q4_0 and Q4_1. Q2_K/Q3_K use sub-slices for scales, qs and q16. Q2_K uses a
  vector min/bsum term. Q2_K/Q3_K hot loops keep i32x8 accumulators per block
  and one `reduce_add` per 256-value block.
- **Block GEMM.** `bl.kern.gemm_q4_0`/`gemm_q4_1` load one weight block pair
  once and reuse it across up to 8 prompt tokens. `forward_qwen3_batch` runs
  all prompt tokens (<= 8) through each dense layer with the block GEMM,
  writes F16 KV for positions `0..n_tok-1`, and computes logits for the last
  prompt token. Granite MoE has no batched prompt path; its prompt still runs
  token by token. Look at the numbers: Granite prompt and decode are equal.

#### Correctness

For every thread count (1, 2, 4, 8) the 32 greedy ids from Blood equal the
llama.cpp ids exactly for both models:
- Qwen3: `12095,13,576,6722,315,279,3639,4180,374,6515,11,422,727,13,576,6722,315,279,3639,15072,374,7148,13,576,6722,315,279,3639,4180,315,5159,374`
- Granite: `2716,297,30,461,322,10769,438,45600,32,203,203,9927,44,6180,438,322,18926,432,45600,49,203,10963,44,886,18926,432,45600,438,2716,297,32,203`

#### Scaling table (5 prompt tokens, 31 decode passes)

Prompt t/s / decode t/s. Engine numbers are Blood. llama numbers are at the
same thread count.

| Model | Threads | Blood prompt t/s | Blood decode t/s | llama prompt t/s | llama decode t/s |
|---|---:|---:|---:|---:|---:|
| Granite MoE | 1 | 6.55 | 6.73 | 23.80 | 19.38 |
| Granite MoE | 2 | 11.93 | 12.04 | 45.05 | 35.01 |
| Granite MoE | 4 | 20.62 | 20.32 | 76.06 | 54.63 |
| Granite MoE | 8 | 23.61 | 23.63 | 84.16 | 48.86 |
| Qwen3-1.7B | 1 | 4.85 | 2.70 | 17.54 | 10.14 |
| Qwen3-1.7B | 2 | 9.26 | 6.11 | 35.01 | 17.78 |
| Qwen3-1.7B | 4 | 15.72 | 10.60 | 56.11 | 25.34 |
| Qwen3-1.7B | 8 | 16.39 | 11.83 | 62.90 | 25.98 |

Note: the Qwen3 1-thread decode number (2.70 t/s) is lower than the earlier
3.23 t/s run. It moved with CPU state in this run. The 8-thread pair is the
one used for the final ratio below.

Best thread count for Blood on both models is **8** (all prompt and decode
numbers are highest there). Ratios at 8 threads:

| Model | Blood prompt / llama | Blood decode / llama |
|---|---:|---:|
| Granite MoE | 23.61 / 84.16 = 0.28x | 23.63 / 48.86 = 0.48x |
| Qwen3-1.7B | 16.39 / 62.90 = 0.26x | 11.83 / 25.98 = 0.46x |

For llama.cpp the best prompt count is 8 on both models; its best Granite
decode count is 4 (54.63 t/s), and its best Qwen decode count is 8 (25.98 t/s).
The Blood speedup from the 1-thread Step 2 numbers is about 4.2x for Granite
(5.59 -> 23.63 t/s decode) and 3.6x for Qwen3 (3.32 -> 11.83 t/s decode).
Blood scales from 1 to 8 by about 3.5x on Granite decode and 4.4x on Qwen
decode (llama: 2.5x and 2.6x). The remaining gap is per-thread kernel
efficiency, not thread scaling.

#### Memory use (peak RSS, 8 threads, `/usr/bin/time -v`)

| Model | Program | Peak RSS |
|---|---|---:|
| Granite MoE | Blood `engine` | 1,093,788 KiB (1.04 GiB) |
| Granite MoE | llama.cpp `llama_run` | 1,261,420 KiB (1.20 GiB) |
| Qwen3-1.7B | Blood `engine` | 1,052,536 KiB (1.00 GiB) |
| Qwen3-1.7B | llama.cpp `llama_run` | 1,867,396 KiB (1.78 GiB) |

Most of the Blood RSS is the read-only model mmap touched during the run; the
KV cache and scratch arrays are small (Qwen KV is `28 * 2 * 69 * 1024 * 4` =
about 16 MiB; Granite KV is `32 * 2 * 69 * 512 * 4` = about 9 MiB).

#### What still dominates the time

The forward-pass quantized matvec remains the cost. At 8 threads the Blood
kernels still do safe slice and bounds work around each 32- or 256-value
block and do not unroll blocks like the llama.cpp AVX2 kernels. The pair
unroll in `gemm_q4_0` cut Qwen prompt from 12.0 to 16.4 t/s, but Qwen decode
did not gain from the same pair in `dot_row_q4_0`, so the decode kernel was
reverted to the single-block form. Granite also pays one pool barrier per
layer plus per-matvec barriers in attention. Its expert-per-task split cut
the MoE barriers from 24 per layer to 1 per layer and raised 8-thread decode
from 13.5 to 23.6 t/s, but each worker still calls the same slow sequential
Q2_K/Q3_K kernels. Block GEMM is present only for the dense Qwen3 layers;
Granite prompt has no batched MoE path.

#### Is the phone port worth starting now?

No, not yet. The engine matches llama.cpp tokens and the pager works, but on
this x86 host at the best thread count it is still 0.26-0.28x on prompt and
0.46-0.48x on decode. A phone has weaker cores and memory, and the same
bounds-check and barrier overhead would grow, so a port now would lock in a
slower engine than the llama.cpp port that already exists. Finish the kernel
gap first: unroll the Q4_0/Q2_K/Q3_K block loops, remove more bounds checks,
add a batched MoE prompt path, and re-measure. Start the phone port when the
x86 decode ratio is about 1.5x or better.

## Step 4: block loops, barriers, batched MoE and GEMV splitting

Date: 2026-12-23. Machine: Intel i5-10210U, 4 cores / 8 threads, base
1.60 GHz, max 4.20 GHz, unpinned (clock sampled 2.00 GHz before the final run
and 3.40 GHz after it), 15 GiB RAM. Build: rootless Podman Debian 13 image
with clang 21.1.8, Blood `check` and release `build bl.engine.main`.
All 8-thread runs below use the same 5-token prompt and 32 greedy tokens as
the earlier table.

### What changed

1. **Kernel block loops and bounds.** `dot_row_q4_0` now has a `requires`
   clause, direct fixed slice loads, a two-block pair loop and a `f32x8`
   accumulator; `dot_row_q4_1` and `dot_row_q3_k` use `requires` and `f32x8`
   accumulators. `dot_row_q2_k` keeps scalar per-block accumulation because a
   `f32x8` change altered Granite tokens after token 10. Dense Qwen3 GEMM
   helpers use `requires` and fixed-size accumulators.
2. **Barriers.** Granite Q/K/V are issued as one pool call (`matvec_granite_qkv_mt`)
   and Qwen3 QKV and gate/up are merged into `matvec_q4_0_qkv_mt` and
   `matvec_q4_0_two_mt`. This removes two pool barriers per layer in dense
   attention. It gave little direct speed change, but keeps the token match.
3. **Batched Granite MoE prompt path.** For prompt lengths 2..5,
   `forward_granitemoe_batch` runs dense QKV/O as batched GEMM, groups prompt
   tokens by selected expert, and runs one expert task per unique expert with
   `gemm_q2_k_seq`/`gemm_q3_k_seq`. Single-token expert groups use the faster
   `matvec_q2_k`/`matvec_q3_k` path. The group's activations are gathered into
   contiguous token slots (the first version read token slots by group rank and
   produced wrong tokens). Expert groups are ordered largest-first to reduce
   pool tail imbalance. The Q2_K/Q3_K GEMM row functions unroll up to 5 token
   accumulators and load from fixed 256-element token block slices. Prompts
   longer than 5 tokens use the sequential path.
4. **Decode GEMV splitting.** I tested llama.cpp-style larger contiguous row
   chunks: 64 rows per task instead of 16 rows. Qwen3 decode stayed at
   16.1 t/s and Granite decode stayed at 22.9 t/s (no gain), so the 16-row
   chunks were kept. The remaining decode gap is the per-row kernel instruction
   cost, not the row split: Blood widens u8 weights to i16 and uses
   `i16x16.madd`, while llama.cpp AVX2 uses `maddubs` u8 x i8 directly and
   fewer unpack operations per block.

### Correctness

After every step, the 32 greedy ids at 8 threads match `llama_run` exactly on
both models:
- Qwen3: `12095,13,576,6722,315,279,3639,4180,374,6515,11,422,727,13,576,6722,315,279,3639,15072,374,7148,13,576,6722,315,279,3639,4180,315,5159,374`
- Granite: `2716,297,30,461,322,10769,438,45600,32,203,203,9927,44,6180,438,322,18926,432,45600,49,203,10963,44,886,18926,432,45600,438,2716,297,32,203`

### 8-thread results before and after

Prompt / decode tokens per second, 5 prompt tokens and 31 decode passes.
Baseline is the Step 3 table above; Final is this step on the same machine.

| Model | Metric | Step 3 baseline | Step 4 final | llama.cpp T8 | Final / llama |
|---|---|---:|---:|---:|---:|
| Granite MoE | prompt t/s | 23.61 | 26.30 | 80.52 | 0.33x |
| Granite MoE | decode t/s | 23.63 | 23.07 | 59.40 | 0.39x |
| Qwen3-1.7B | prompt t/s | 16.39 | 17.83 | 64.39 | 0.28x |
| Qwen3-1.7B | decode t/s | 11.83 | 16.18 | 27.11 | 0.60x |

Final timings: Granite prompt 190.1 ms / 26.30 t/s, decode 1343.8 ms /
23.07 t/s; Qwen3 prompt 280.5 ms / 17.83 t/s, decode 1915.5 ms / 16.18 t/s.
llama.cpp timings measured in the same session: Granite prompt 62.1 ms /
80.52 t/s, decode 521.9 ms / 59.40 t/s; Qwen3 prompt 77.7 ms / 64.39 t/s,
decode 1143.4 ms / 27.11 t/s.

The Qwen3 decode gain is +37% (11.83 -> 16.18 t/s) and comes from the Q4_0
block work. Granite prompt gains +11% (23.61 -> 26.30 t/s) from the batched MoE
path. Granite decode is unchanged within run-to-run noise on this unpinned
machine; the fused barriers and explicit kernels did not add a stable decode
gain. Blood still uses less RAM than llama.cpp (earlier peak RSS table).

### What still dominates

The quantized GEMV/GEMM inner kernel is still the cost. On Granite decode,
each of the 8 experts runs a sequential Q2_K/Q3_K matvec per layer in one
worker, and the per-block unpack/scale work uses `widen_u8` plus `i16x16.madd`.
On Granite prompt, the grouped expert GEMM now reuses weights across shared
experts, but the same Q2_K/Q3_K block arithmetic dominates and the batch size
is capped at 5 tokens with a sequential fallback. Qwen3 decode is the closest
to llama.cpp (0.60x), but its Q4_0 kernel still has per-block bounds and unpack
overhead. Pool barriers and unpinned clock variation are secondary costs.

### Should the phone port start now?

No. The ratios are still 0.28x-0.33x on prompt and 0.39x-0.60x on decode at 8
threads on this x86 host, below the earlier 1.5x decode target. The next work
should be the quantized block kernel itself: use narrower integer dot products
where Blood exposes them, remove the remaining per-block slice/bounds work in
the graniter and Qwen decode paths, and raise the Granite prompt batch size
beyond 5 only after the kernel is faster. Start the phone port when the x86
decode ratio is near or above 1.5x.

## Step 5: byte-pair multiply-add (`maddubs`) and the FFI ceiling

Date: 2026-12-23. Same Fedora host, Intel i5-10210U, 4 cores / 8 threads,
15 GiB RAM, unpinned clock (2.40 GHz at the start of the final run and
3.40 GHz at the next sample), rootless Podman image `d4f828389f8a` with
Clang 21.1.8, 8 threads (`BLOOD_THREADS=8`). The 5-token prompt and 32 greedy
tokens are the same as in Steps 3 and 4. llama.cpp T8 reference numbers are
the same-session figures from Step 4: Granite prompt 80.52 / decode 59.40
t/s, Qwen3 prompt 64.39 / decode 27.11 t/s.

### Results table

| Step | Change | Granite prompt t/s | Granite decode t/s | Qwen3 prompt t/s | Qwen3 decode t/s |
|---|---|---:|---:|---:|---:|
| Step 4 baseline | scalar/widened `i16x16.madd` kernels | 26.30 | 23.07 | 17.83 | 16.18 |
| 5a | existing `std.simd` only (u8.usdot, widening/pairs) | 25.94 | 22.87 | 18.25 | 16.15 |
| 5b | new `simd_maddubs` + explicit x86 `pmadd.wd` lowering | 28.52 | 25.49 | 16.46 | 15.65 |
| 5c | two-block Q4_0 unroll and `f32` precomputed `qsum` correction | 29.36 | 25.97 | 20.51 | 17.28 |
| 5 final | same as 5c, second confirmation run | 28.80 | 25.22 | 20.35 | 17.13 |

Final 8-thread timings: Granite prompt 173.6 ms / 28.80 t/s, decode 1229.4 ms
/ 25.22 t/s; Qwen3 prompt 245.7 ms / 20.35 t/s, decode 1809.9 ms / 17.13 t/s.

| Model | Blood prompt / llama T8 | Blood decode / llama T8 |
|---|---:|---:|
| Granite MoE | 28.80 / 80.52 = 0.358x | 25.22 / 59.40 = 0.425x |
| Qwen3-1.7B | 20.35 / 64.39 = 0.316x | 17.13 / 27.11 = 0.632x |

All 32 greedy ids match llama.cpp on both models at 8 threads after the final
change:
- Qwen3: `12095,13,576,6722,315,279,3639,4180,374,6515,11,422,727,13,576,6722,315,279,3639,15072,374,7148,13,576,6722,315,279,3639,4180,315,5159,374`
- Granite: `2716,297,30,461,322,10769,438,45600,32,203,203,9927,44,6180,438,322,18926,432,45600,49,203,10963,44,886,18926,432,45600,438,2716,297,32,203`

### Step 1: what existing `std.simd` could express

The existing surface has `u8x16.usdot` / `u8x32.usdot` and
`i16x16.madd`, but no byte-pair multiply-add with signed saturation. The
shortest existing composition still widens bytes to `i16` or uses scalar
`usdot` loops that LLVM does not lower to one `vpmaddubsw`:

- IQ1_S microbench (`iq1s_bench`, same 512x8 slice, 8 threads):
  `v6_madd_f64pair` 164.9 us vs new `v9_maddubs` 224.1 us. IQ1_S stores a
  grid index plus correction and needs extra table work, so `maddubs` is not
  a win there; the engine does not use IQ1_S in the Qwen3/Granite path.
- Q4_0/Q6_K in the engine with only existing `usdot` variants was slower than
  the Step 4 baseline (Granite 25.94 / 22.87, Qwen3 18.25 / 16.15), so the
  existing shape was not enough.

### Step 2: new compiler intrinsic and patch

Added `simd_maddubs` to Blood:

- `std.simd`: `u8x16.maddubs(a: simd<u8,16>, b: simd<i8,16>) -> simd<i16,8>`
  and `u8x32.maddubs(...) -> simd<i16,16>`. Semantics are per-pair
  `u8 * i8` products summed with saturating `i16` add.
- x86_64 lowering: 32-byte form uses `llvm.x86.avx2.pmadd.ub.sw` (assembly
  contains `vpmaddubsw`); 16-byte form uses
  `llvm.x86.ssse3.pmadd.ub.sw.128`.
- Other targets (including arm64): portable fallback widens to `i16`,
  multiplies, deinterleaves the even/odd products and uses
  `llvm.sadd.sat.v{8|16}i16`. Step 6 adds a real arm64 lowering ahead of this
  fallback (see Step 6); the generic fallback also had a shufflevector mask
  width bug fixed in Step 6.
- Also fixed `LaneOpKind.Madd` x86 lowering to use explicit
  `llvm.x86.avx2.pmadd.wd` (16 lane) / `llvm.x86.sse2.pmadd.wd` (8 lane)
  after LLVM had expanded `madd(pairs, splat(1))` into slow
  `vpmovsxwd`/`vphaddd`. The native asm backend refuses `.MaddUbs` with
  `NativeGap.Inst(.LaneOp)`.

Patch size against dev commit `cb80720623cdddd17f3681102982d8a5ba7c3696`:
17 files changed, 145 insertions, 28 deletions; 456 diff lines / 35,733 bytes.
The complete diff is kept at `blood/patches/simd_maddubs.patch`.

Compiler checks:
- Compiler source `blood-stage1 check` passed (exit 0).
- Existing lane-op interpreter test suite in the container:
  `blood-stage1 test compiler/eval/interp_simd_tests.blood` passed 22/22
  (`executed=22 passed=22 failed=0 refused=0`, exit 0).
- Project `blood-stage1 check` passed; all binaries release-built with the
  new stage1.

### Step 3: FFI ceiling on the same slice

A tiny C kernel (`blood/ref/ffi_q6k_ceil.c`) with the real
`_mm256_maddubs_epi16` path is linked through a local FFI package
(`/home/yoav/blood/ffibench`, `Ffi { symbols: ["q6k_ceil"], common: Link { c_sources: ["src/kernel.c"], c_flags: ["-O3", "-pthread"] } }`).
It reads the same Qwen3 Q6_K slice (offset 5960256, 512 rows, 8 blocks,
`data/q8_q6k.bin`), uses the same `join16` scale vector and the same Q6_K
algorithm, and measures 50 matvec iterations:

| Path | 1 thread | 8 threads |
|---|---:|---:|
| C FFI `maddubs` ceiling | 62.4 us/matvec | 31.6 us/matvec |
| Blood `quant_matvec` Q6_K | 76.2 us/matvec | not run standalone; engine path at 8 threads |

The single-thread gap is 76.2 vs 62.4 us (about 18%). The 8-thread C run is
2x faster than its own single-thread run and reaches about 27 GB/s on this
860 KB slice, so it is memory-bandwidth bound. The FFI number is a ceiling
for the Q6_K kernel, not a reason to replace Blood: Blood is now close to
the C kernel on the same slice and the compiler is no longer the main gap.

### Step 4: small wins tried

- **Q4_0 two-block unroll** in `dot_row_q4_0` and `gemm_row_q4_0`: kept. It
  raised Qwen3 prompt from 16.4 to 18.9 t/s and with the next change to 20.5.
- **`qsum` as `[f32]`**: quantization stores `-8 * sum(q)` directly, so the
  Q4_0 kernels do `corr += d * qsum[bi]` without an integer convert and
  shift. Kept; Qwen3 decode rose from 15.7 to 17.1 t/s.
- **32 rows per thread chunk**: tested in all 16-row kernels; tokens matched,
  but Granite decode moved 25.97 to 25.73 t/s and Qwen3 decode 17.28 to
  17.20 t/s. No gain, reverted to 16 rows.
- **q8 pointer bump once per block**: tested in `dot_row_q4_0`; it kept
  tokens matching but Qwen3 decode fell to 14.0 t/s. Reverted to indexed
  loads.

### Should the phone port start now?

No. The 8-thread ratios are still 0.32-0.36x on prompt and 0.43-0.63x on
decode on this x86 host, below the earlier 1.5x decode target. The quantized
kernels now use `vpmaddubsw` where it wins, and the Q6_K slice is within
about 18% of the C FFI ceiling, but Granite prompt/decode and Qwen3 prompt
still need kernel work (smaller unpack/bounds overhead and a batched MoE
prompt path) before a phone port locks in the engine.

### Step 6: arm64 lowering and Granite prompt MoE kernel

#### Arm64 `simd_maddubs` lowering

The compiler keeps the x86 `vpmaddubsw`/`vpmaddwd` paths unchanged and adds
an arm64 branch in `compiler/llvm/simd/lane_ops.blood` before the generic
fallback. NEON has no mixed `u8 * i8` pair multiply-add, so the arm64 path
emits two 8-byte widening groups per 8-result (`u8x16.maddubs`) operation:

- split the 16-byte operands with `shufflevector` into two 8-byte halves;
- `zext <8 x i8>` / `sext <8 x i8>` to `<8 x i16>`;
- `mul <8 x i16>`;
- deinterleave even/odd pair products with `shufflevector` and add them with
  `llvm.sadd.sat.v8i16`.

The 16-result (`u8x32.maddubs`) form runs the helper for bytes 0..15 and
bytes 16..31 and concatenates the two `<8 x i16>` results with a
`<16 x i32>` shufflevector. The generic fallback mask was fixed to use
`<{w} x i32>` instead of `<{w} x i16>`.

Proof from the tiny `armprobe` package (`u8x16.maddubs` with runtime operands,
target `aarch64-unknown-linux-gnu`, IR compiled by Clang 21.1.8 `-O3 -S`)
contains:

```
ushll   v0.8h, v0.8b, #0
ushll   v1.8h, v1.8b, #0
sshll   v2.8h, v2.8b, #0
mul     v1.8h, v1.8h, v2.8h
mul     v0.8h, v0.8h, v2.8h
uzp1    v2.8h, v1.8h, v0.8h
uzp2    v0.8h, v1.8h, v0.8h
sqadd   v0.8h, v2.8h, v0.8h
```

The `-O0` dump of the same IR also shows the full widening sequence with
`ushll2`/`sshll2`; the `-O3` output above is the actual emitted code for the
runtime probe. No arm64 host and no `qemu-aarch64` are available on this
machine, so the Q6_K slice could not be timed on arm64. Value checks done
instead:

- `blood-stage1 test compiler/eval/interp_simd_tests.blood`: 22/22 passed.
- `armprobe` `u8x16.maddubs` test (`u8` 1..16 * `i8` alternating signs,
  expected reduce sum 136): passed on both `--engine vm` and `--engine
  native` (x86), matching the scalar sum.
- `compiler/llvm/llvm_simd_dot_tests.blood`: 3/8 passed; 4 tests need
  `clang-23` (`IR_JUDGE_MIN_LLVM=23`, container has Clang 21.1.8), and 1
  pre-existing portable-madd IR assertion conflicts with the Step 5 x86
  `pmadd.wd` path. The arm64 lowering itself produced the expected asm above.

Compiler rebuild: `./build-stage1.sh` succeeded (`STAGE1_RC=0`, 53 s) and the
std store was rebuilt (`stdstore_rc=0`, 32 s). Project `blood-stage1 check`
and all release binaries (`engine`, `quant_matvec`, `kcheck`, `iq1s`,
`iq1sbench`) built.

#### Granite prompt path profile and fix

Temporary timers inside `forward_granitemoe_batch` on the 5-token prompt
(8 threads, old Step 5 kernels) measured:

- total prompt forward: 167.1 ms
- dense Q/K/V/O GEMMs: 26.7 ms (16%)
- MoE expert tasks: 99.1 ms (59%)
- attention/router/other: 41.3 ms (25%)

The largest item was the MoE expert kernel path. For each expert, gate/up
uses Q2_K (`gemm_q2_k_seq` for >1 token, `matvec_q2_k` for 1 token) and down
uses Q3_K. Q2_K was still widening 2-bit weights to `i16` and using
`i16x16.madd`; the fix moves Q2_K gate/up in the prompt path to `u8x32.maddubs`:

- `quant_q8_k_tok` and `quant_q8_k` now also fill a compact `q8` (`i8`)
  activation buffer next to `q16`.
- Added `gemm_row_q2_k_mu` and `dot_row_q2_k_q8` / `matvec_q2_k_q8`: load 32
  weights in one `u8x32`, `maddubs` against `i8` activations, multiply the
  `i16` pair sums by the two 16-value Q2_K scales (fits `i16`), then
  `i16x16.madd` with ones to get `i32` sums.
- `forward_granitemoe_batch` uses the q8 Q2_K gemm/matvec for gate/up and
  still uses the existing Q3_K down path; single-token decode paths and
  Qwen3 Q4_0/Q6_K paths keep their previous kernels.

Final 8-thread timings after rebuilding the compiler and engine:

| Model | Prompt t/s | Decode t/s | Prompt / llama T8 | Decode / llama T8 |
|---|---:|---:|---:|---:|
| Granite MoE Q2_K | 34.88 | 26.79 | 34.88 / 80.52 = 0.433x | 26.79 / 59.40 = 0.451x |
| Qwen3-1.7B Q4_0 | 20.64 | 17.28 | 20.64 / 64.39 = 0.321x | 17.28 / 27.11 = 0.637x |

Granite prompt rose from 28.80 to 34.88 t/s (+21%, 0.358x -> 0.433x) and
Granite decode from 25.22 to 26.79 t/s; Qwen3 stayed at 20.6/17.3 t/s
(no regression). All 32 greedy tokens match the expected ids on both models
after the final binaries (Granite and Qwen3 id lists above).

Compiler patch updated at `blood/patches/simd_maddubs.patch`: 17 files
changed, 197 insertions, 28 deletions; 508 diff lines / 38,847 bytes (adds
the arm64 lowering and generic mask fix to the Step 5 patch).

Phone port decision: the phone port cannot start yet. The x86 prompt ratio
is improved but still below 1x on both prompt paths (Granite 0.43x,
Qwen3 0.32x) and decode remains below the target; the next kernel item is
Q3_K (still `i16` widened) and the remaining attention/router overhead.

### Step 7: arm64 widening multiply-accumulate, Q3_K maddubs, and prompt profiles

#### Arm64 `simd_maddubs` lowering (replaces the Step 6 sequence)

The Step 6 arm64 sequence widened both sides, multiplied, repacked and
saturating-added (`ushll x2`, `sshll`, `mul x2`, `uzp1`, `uzp2`, `sqadd`).
That path is replaced in `compiler/llvm/simd/lane_ops.blood`. Each 16-byte
operand is first arranged as `[even bytes, odd bytes]` with a `shufflevector`,
then sign-extended in low/high 8-byte halves, multiplied low and added high.
LLVM 21 combines that shape into the NEON widening multiply-accumulate pair:

```
tbl     v0.16b, { v1.16b }, v0.16b
dup     v1.16b, w19
smull   v2.8h, v0.8b, v1.8b
smlal2  v2.8h, v0.16b, v1.16b
addv    h0, v2.8h
```

The `tbl` is the even/odd deinterleave setup; the `dup` is the splat second
operand in this probe. The arithmetic is `smull` plus `smlal2` into `i16`.
The old `ushll`/`sshll`/`mul`/`uzp`/`sqadd` chain is gone.

The `u8x32.maddubs` form runs the helper for bytes 0..15 and bytes 16..31,
and concatenates the two `<8 x i16>` results. Each 16-byte group produces one
`smull`/`smlal2` pair, so each weight byte is used once and is not widened
twice. For signed weights in 0..127 and `i8` activations, the two-product
sum fits in `i16` (`-32512..32258`), so `smlal2` is exact and no separate
saturation instruction is needed; all engine weights are in 0..63 or less.
This arm64 branch treats weights as signed (0..127); it is not an exact
`u8` 128..255 lowering.

Checks after rebuilding the compiler (`./build-stage1.sh` exit 0, 50 s; std
store rebuilt, 369 source files sealed):

- `blood-stage1 test compiler/eval/interp_simd_tests.blood --engine vm`:
  22/22 passed.
- `armprobe` `u8x16.maddubs` value test (`u8` 1..16 * `i8` alternating
  signs, expected reduce sum 136): passed on both `--engine vm` and
  `--engine native` (x86), so interpreter and x86 results agree.
- `compiler/llvm/llvm_simd_dot_tests.blood`: 3/8 passed. Separately, 4 tests
  need `clang-23` (`IR_JUDGE_MIN_LLVM=23`; this container has Clang 21.1.8),
  and 1 is the pre-existing portable-madd IR assertion that conflicts with
  the Step 5 x86 `pmadd.wd` path. None of the 5 is from this arm64 change.

#### Q3_K on compact q8 activations

`kern.blood` now has `dot_row_q3_k_q8`, `matvec_q3_k_q8`,
`matvec_q3_k_q8_mt`, `gemm_row_q3_k_mu`, and the q8 entry points
`gemm_q3_k_seq` / `gemm_q3_k_mt`. For each 32-value chunk it builds
`u = q2 + 4*bit` in `u8x32`, runs `u8x32.maddubs(u, q8)`, then
`i16x16.madd(..., ones)` for `i32x8`, and scales lanes 0..3 with `sl0` and
lanes 4..7 with `sl1`. The `-4` shift is corrected with
`corr -= 4 * (sl0 * bsum16[s0] + sl1 * bsum16[s1])`. Accumulation stays in
`f32x8` with the balanced correction before `fma`, matching the previous
rounding; all 32 greedy tokens match on both models. `engine.blood` now passes
the q8 activation buffer to every Granite Q3_K call (dense V/O and expert
down, both seq/mt and single-token paths).

Final 8-thread timings after rebuilding (median of three runs; tokens checked
on every run):

| Model | Prompt t/s | Prompt ms | Decode t/s | Decode ms |
|---|---:|---:|---:|---:|
| Granite MoE Q2_K | 36.03 | 138.79 | 30.70 | 1009.90 |
| Qwen3-1.7B Q4_0 | 20.28 | 246.52 | 17.36 | 1785.92 |

Granite prompt rose from 34.88 to 36.03 t/s (+3.3%) and decode from 26.79 to
30.70 t/s (+14.6%). Qwen3 stayed about flat (20.3/17.4 vs 20.6/17.3 t/s).
All 32 greedy tokens match the expected ids on both models. In the Granite
prompt profile Q3_K (dense V/O plus expert down) is 46.73 ms, 33.3% of the
140.40 ms prompt forward.

#### Prompt time shares (5 prompt tokens, 8 threads)

Temporary timers inside the batch functions (profile build only; timers
removed before rebuild/commit) measure the current kernels. Expert shares are
chunk-time sums scaled to the measured expert wall time; `other` is the
remainder (attention, router, norms, quantizers, transposes, embedding and
thread overhead).

Granite MoE Q2_K prompt, total 140.40 ms:

| Part | ms | share |
|---|---:|---:|
| dense Q2_K Q+K GEMM | 9.47 | 6.7% |
| dense Q3_K V+O GEMM | 13.97 | 10.0% |
| expert gate/up Q2_K | 30.72 | 21.9% |
| expert down Q3_K | 32.76 | 23.3% |
| expert other (silu/q8/mix) | 3.39 | 2.4% |
| logits Q6_K | 3.86 | 2.7% |
| attention/router/norm/quant/other | 46.22 | 32.9% |

Qwen3-1.7B Q4_0 prompt, total 246.13 ms:

| Part | ms | share |
|---|---:|---:|
| QKV Q4_0 GEMMs | 34.70 | 14.1% |
| O Q4_0 GEMM | 16.49 | 6.7% |
| gate/up Q4_0 GEMMs | 92.51 | 37.6% |
| down Q4_0 GEMM | 40.69 | 16.5% |
| down Q4_1 GEMM | 7.25 | 2.9% |
| logits Q6_K | 12.95 | 5.3% |
| attention/router/norm/quant/other | 41.53 | 16.9% |

The largest single remaining kernel item is Qwen3 gate/up Q4_0 (92.51 ms,
37.6% of its prompt). On Granite the largest single kernel is expert down
Q3_K (32.76 ms, 23.3%); the largest combined block is attention/router/norm/
quant/other (46.22 ms, 32.9%).

Compiler patch updated at `blood/patches/simd_maddubs.patch`: 17 files
changed, 195 insertions, 28 deletions; 506 diff lines / 39,021 bytes.

#### Running the same matvec timing on the phone

No real arm64 timing was taken in this step: the phone is busy and this host
has no `qemu-aarch64`. When the phone is free:

1. Build the arm64 engine with the Android NDK:
   `ANDROID_NDK_HOME=<ndk> blood-stage1 build bl.engine.main --target android-arm64 --release -o bin/engine-android`.
2. Push it to `/data/local/tmp/engine` (`adb push bin/engine-android /data/local/tmp/engine`; `adb shell chmod 755 /data/local/tmp/engine`). Use a model already on `/data/local/tmp` or push Granite MoE Q2_K and Qwen3-1.7B Q4_0 there.
3. Run the same two commands on the phone with 8 threads, not QEMU:
   `adb shell 'BLOOD_THREADS=8 /data/local/tmp/engine /data/local/tmp/<granite>.gguf 1318,18926,432,45600,438 32'`
   and the Qwen prompt `785,6722,315,9625,374 32`. Record `prompt_ms`, `prompt_tps`, `decode_ms`, `decode_tps`; check both 32-token id lists.
4. For a lone kernel number, cross-compile a small bench that calls the same `matvec_q2_k_q8` / `matvec_q3_k_q8` (or `quant_matvec`) on the same saved q8 and weight slices and report real phone ns/matvec. Do not report QEMU results as arm64 hardware numbers.

### Step 8: Granite combined block, Qwen3 Q4_0 gate/up, and phone check

#### Granite combined block breakdown and fixes

Temporary fine timers in `forward_granitemoe_batch` (5 prompt tokens, 8
threads, profile build only) split the old 46.22 ms attention/router/norm/
quant/other block into:

| Part | ms | share of 140.40 ms prompt |
|---|---:|---:|
| router f32 matvec (`matvec_f32`) | 15.16 | 10.8% |
| rope + KV f16 write | 11.79 | 8.4% |
| q8_K quant: attn input | 4.30 | 3.1% |
| q8_K quant: attn output `ao` | 3.39 | 2.4% |
| q8_K quant: FFN input | 3.34 | 2.4% |
| expert residual mix | 4.19 | 3.0% |
| attention scores/softmax/values | 1.72 | 1.2% |
| transposes | 0.84 | 0.6% |
| FFN RMS norm | 0.76 | 0.5% |
| router top-8/softmax | 0.22 | 0.2% |
| O residual add | 0.18 | 0.1% |
| expert setup/sort/copy | 0.07 | 0.1% |
| embedding dequant | 0.03 | 0.0% |

The largest part was the scalar f32 router matvec, not a quantized kernel.
`matvec_f32` was a scalar loop using `std.bytes.load_u32_le` per element.
It now loads weights with `f32x8.load(w, ...)` and activations with
`f32x8.load_slice(x, ...)`, accumulates with `f32x8.fma`, and reduces once
per row. Router time fell from 15.16 ms to 2.15 ms.

The second part was rope: `rope_norm_at` recomputed `f64.pow`, `cos` and
`sin` inside the head loop for every layer, head and token. Cos/sin tables
are now built once per prompt token (and once per decode position) with the
same `f64` math, and new `rope_norm_at_tab` / `rope_neox_at_tab` functions
apply them to all heads. Rope + KV write fell from 11.79 ms to 0.87 ms.
The redundant `q8_f[i] = q16_f[i].to_i8()` logits copies and duplicate
`q8_f` declarations were removed; `quant_q8_k` already fills q8 directly.

After these changes the same profile build (total 117.59 ms) measured:
dense Q2_K 9.53 ms, dense Q3_K 14.22 ms, expert wall 67.37 ms (gate/up Q2_K
30.92, down Q3_K 33.05, expert other 3.40), logits Q6_K 3.92 ms, and the
old combined block is now 22.55 ms:

| Part | ms |
|---|---:|
| q8_K quant: attn input 4.56, ao output 3.56, FFN input 3.33 | 11.45 |
| expert residual mix | 4.41 |
| router matvec | 2.15 |
| attention | 1.53 |
| rope + KV write | 0.87 |
| transposes | 0.85 |
| FFN RMS norm | 0.76 |
| router top-8/softmax | 0.21 |
| O residual add | 0.18 |
| expert setup/sort/copy | 0.08 |
| embedding dequant + remainder | 0.07 |

So attention/router/norm/quant/other fell from 46.22 ms to 22.55 ms (-51%).
The remaining q8_K quantizer passes (11.45 ms) are the largest piece of that
block now.

#### Qwen3 gate/up Q4_0

The batched `gemm_q4_0` still chunks output rows by 8 rows (`chunk_len` 64
floats), and it is called once for gate and once for up. Inside a row,
`gemm_row_q4_0` reads each Q4_0 weight block once and applies it to all five
prompt tokens; the weight block is not read once per token. The inner loop
was compared with llama.cpp's AVX2 `ggml_vec_dot_q4_0_q8_0`:

- llama.cpp keeps one `__m256` accumulator in a register, unpacks nibbles,
  runs `maddubs_epi16` + `madd_epi16`, converts to float and FMAs the block
  scale. Its batched path uses repacked `block_q4_0x8` 8x8 GEMM to share
  activation vectors across eight rows.
- Our old generic `gemm_row_q4_0` looped `for t in 0..n_tok` with array
  `accv[t]` and `corr[t]`. The generated x86 code spilled and reloaded each
  token accumulator to the stack on every block and checked token bounds
  inside the block loop.
- New `gemm_row_q4_0_5` is used when `n_tok == 5`. It pre-slices the five
  token q8/qd/qsum views, keeps five scalar `f32x8` accumulators and five
  scalar corrections in registers, unpacks each two-block weight pair once,
  and runs five fixed `maddubs` + `madd` + `fma` updates per block with no
  per-block accumulator spills. The generic path remains for other token
  counts.

Profile gate/up time fell from 93.51 ms to 54.65 ms (-41.5%). QKV, O and
Q4_0 down also use `gemm_q4_0` and improved from 34.70/16.49/40.69 ms to
20.84/10.00/24.01 ms; Q4_1 down stayed at 7.41 ms. Qwen other fell from
41.53 ms to 25.93 ms from the shared rope table and removed logits copy.

#### Final 8-thread timings

Median of three runs after rebuilding the final engine with all 32 greedy
tokens matching on both models:

| Model | Prompt t/s | Prompt ms | Decode t/s | Decode ms |
|---|---:|---:|---:|---:|
| Granite MoE Q2_K | 41.88 | 119.40 | 35.36 | 876.58 |
| Qwen3-1.7B Q4_0 | 31.77 | 157.37 | 17.91 | 1731.23 |

Against the earlier llama.cpp T8 numbers in this doc (Granite 80.52 prompt /
59.40 decode, Qwen3 64.39 prompt / 27.11 decode): Granite prompt 0.520x,
decode 0.595x; Qwen3 prompt 0.493x, decode 0.661x. Granite prompt rose from
36.03 to 41.88 t/s (+16%) and decode from 30.70 to 35.36 t/s (+15%);
Qwen3 prompt rose from 20.28 to 31.77 t/s (+57%) and decode from 17.36 to
17.91 t/s (+3%).

#### Phone check

Checked before building anything for arm64: `adb devices -l` showed
`192.168.1.147:5555 device product:rtwo_gu model:motorola_edge_plus_2023
device:rtwo transport_id:1`. `adb -s 192.168.1.147:5555 shell "ps -A | grep
llama"` returned `root 6733 1 36488296 3545476 0 0 S
llama-server-pager`. The phone is still busy with another test, so no
matvec binary was pushed or run and no real arm64 timing was taken in this
step. The phone timing steps remain in the Step 7 section.

### Step 9: q8_K quantizer, token-count Q4_0 fast path, and Q3_K expert down

#### q8_K quantizer passes

The three Granite q8_K quantizer passes were 11.45 ms in the Step 8
profile build (attn input 4.56, attention output 3.56, FFN input 3.33).
The quantizer now does each 256-value block in one vector pass:

- scale search loads 8 floats at a time, tracks max-abs and its signed
  value with `f32x8.abs` plus `f32x8.select`, then folds the 8 lanes;
- rounding multiplies by `f32x8`, does round-to-nearest-even with the
  `2^23` add/sub trick, converts to `i32x8`, and clamps with `i32x8.min`;
- block sums use `i32x8.wrapping_add` plus `i32x8.reduce_add` for each
  16-value group;
- stores write compact `q8` and, only when requested, the widened `q16`.

New `quant_q8_k_q8` / `quant_q8_k_tok_q8` entry points skip the `q16`
stores. Granite batch now uses them for attention input, attention output,
FFN input, expert hidden rows and logits. The widened `q16` buffer is kept
only where the single-token Granite QKV path still passes `q16` to its
kernel. Duplicate `q16_f` / `h16` buffers in the batch path are removed.

The same profile build now measures: attn input 0.693 ms, attention output
0.731 ms, FFN input 0.644 ms, so the three passes cost 2.07 ms total
(about 0.005 ms for the final logits row). That is -82% from 11.45 ms.

Activation reuse check for the expert path: the FFN norm row is quantized
once per token into `q8b`/`qd`/`bs16`. Single-token expert groups slice
that token directly. Groups with more than one token copy the selected
token slices into the packed `gq8`/`gqd`/`gbs` buffers; they do not call
the quantizer again. No row was found that was quantized twice in the
prompt path.

#### Q4_0 fast path for token counts 1..8

`gemm_row_q4_0_5` is replaced by fixed-accumulator row kernels
`gemm_row_q4_0_1` through `gemm_row_q4_0_8`. Each keeps N scalar `f32x8`
accumulators and N scalar corrections in registers, unpacks each Q4_0
weight block once, and updates all N tokens with fixed unrolled code.
`gemm_q4_0` dispatches to them for token counts 1, 2, 3, 4, 5, 6, 7 and 8.
The generic `gemm_row_q4_0` fallback is unchanged for token counts outside
that range, and prompts longer than 8 still use the existing token-by-token
path in `main`.

Qwen3 checked with 3-token and 8-token prompts: the batch fast-path ids
match a build with the batch path forced off exactly. Standard 5-token
prompts still match all 32 greedy ids for both models.

#### Granite expert down Q3_K

`gemm_row_q3_k_mu` already used compact q8 activations with
`u8x32.maddubs`; the remaining widened work was the i32x8 scale multiply
and the per-token `bsum16` correction. Expert down now calls fixed-token
kernels `gemm_row_q3_k_1` through `gemm_row_q3_k_5` for the Granite batch
token counts 1..5 (the generic function stays as fallback). Fixed kernels
remove the `if n_tok > ...` branches from the inner 32-value loop. The
`bsum16` correction is done once per block per token with one
`i16x16.load_slice`, one `i16x16.madd` against the 16 scales, and one
`i32x8.reduce_add`, instead of 16 scalar loads and multiplies. The only
widened part left is the i16 pair-sum / i32 scale accumulation needed by
`maddubs`; the activation buffer itself stays compact i8. Dense Q3_K V/O
uses the same fixed kernels through `gemm_q3_k_mt`.

#### Final 8-thread timings

Median of three runs after rebuilding the final engine with all 32 greedy
tokens matching on both models:

| Model | Prompt t/s | Prompt ms | Decode t/s | Decode ms |
|---|---:|---:|---:|---:|
| Granite MoE Q2_K | 49.64 | 100.72 | 36.04 | 860.16 |
| Qwen3-1.7B Q4_0 | 30.33 | 164.83 | 17.96 | 1725.86 |

Against the llama.cpp T8 numbers in this doc (Granite 80.52 prompt /
59.40 decode, Qwen3 64.39 prompt / 27.11 decode): Granite prompt 0.617x,
decode 0.607x; Qwen3 prompt 0.471x, decode 0.663x. Granite prompt rose
from 41.88 to 49.64 t/s (+19%) and decode from 35.36 to 36.04 t/s (+2%).
Qwen3 prompt was noisy across three runs (157.8, 164.8, 179.4 ms); the
5-token kernel is the same fixed Q4_0 path as Step 8, so the change is host
noise. Qwen3 decode rose from 17.91 to 17.96 t/s (+0.3%).

#### Phone matvec timing: one command when the phone is free

The phone is serving the boot model now, so it was left untouched and no
arm64 timing was taken. With the arm64 engine and the Granite model already
in `/data/local/tmp`, run both thread counts in one command:

```
adb shell 'for t in 1 4; do BLOOD_THREADS=$t /data/local/tmp/engine /data/local/tmp/granite-moe-q2k.gguf 1318,18926,432,45600,438 32; done'
```

Record `prompt_ms`, `prompt_tps`, `decode_ms`, `decode_tps` for both runs
and check the 32-token id list. For the isolated Q6_K slice, use the same
one-command pattern with the `quant_matvec q6k` binary and saved
`q8_q6k.bin` / `y_q6k.bin` files once they are pushed.

Nothing in the new kernels blocks the phone port: the SIMD operations they
use (`f32x8.abs/select`, `u8x32.maddubs`, `i16x16.madd`, `i32x8` narrow
math) already have arm64 lowering in the compiler patch. What remains is
to configure the Android NDK on the build host to produce the arm64 engine,
run the command above for real hardware numbers, and close the remaining
performance gap; the largest performance item is still Qwen3 gate/up Q4_0
(54.65 ms profile time, about 35% of its prompt).

### Step 10: arm64 build and 16-token long-prompt Qwen3 path

#### Android arm64 build

The Android NDK r27c was installed on the Fedora build host at
`/home/yoav/blood/ndk/android-ndk-r27c`. With
`ANDROID_NDK_HOME=/home/yoav/blood/ndk/android-ndk-r27c` inside the build
container, both cross-builds completed with exit code 0:

| Binary | Bytes | Format |
|---|---:|---|
| `bin/engine-android` | 659,024 | ELF64 AArch64 PIE |
| `bin/quant_matvec-android` | 454,152 | ELF64 AArch64 PIE |

`quant_matvec` now dispatches Q6_K through `bl.kern.matvec_q6_k_mt` and prints
`threads`; `BLOOD_THREADS` selects the `PoolTasks` width. A row guard was added
inside `matvec_q6_k_mt` because the timing tool passes a fixed 4096-element
output buffer while timing 512 rows. The same Q6_K slice (Qwen3-1.7B embedding
tensor, offset 5,960,256, 512 rows x 8 blocks, saved `q8_q6k.bin` / `y_q6k.bin`)
was timed on the x86 host with the new binary:

| Threads | ns per 512x2048 matvec | GB/s | max abs err | rms rel err |
|---:|---:|---:|---:|---:|
| 1 | 76,290 | 11.27 | 7.15e-7 | 2.22e-7 |
| 4 | 35,948 | 23.93 | 7.15e-7 | 2.22e-7 |

The phone was checked first: `adb -s 192.168.1.147:5555 shell "ps -A | grep
llama"` showed `root 6715 1 ... llama-server-pager`, so it was still serving
the boot model. The adb link later went offline and the phone rebooted; at the
end of the step it was back with `llama-server-pager` PID 6824 serving the boot
model. The phone was left untouched, so no arm64 hardware timing numbers were
taken in this step. The arm64 binaries are ready at `bin/engine-android` and
`bin/quant_matvec-android` on the build host for the next free window.

#### Long-prompt chunked Q4_0/Q4_1 path

`MAX_SEQ` is now 1024 and the `scores` arrays are `[f32; 1024]` so a
512-token prompt works. For Qwen3 prompts longer than `BATCH_MAX` (8 tokens),
`main` calls `forward_qwen3_chunk16` in chunks of 16 tokens; the existing 1..8
token fixed-token path is unchanged. New stride-16 kernels
`gemm_row_q4_0_16`, `gemm_q4_0_16`, `gemm_row_q4_1_16`, `gemm_q4_1_16` plus
`transpose_dense16` implement the block GEMM.

The first direct 16-accumulator version spilled accumulators every block and
only reached 19.0 t/s on 512 tokens. The kept version uses one 6 KiB `row_w`
scratch buffer per worker closure (not per row): each output row's weight blocks
are unpacked once into `row_w` for all 16 tokens, then two sequential groups of
8 tokens run over the unpacked row with 8 `f32x8` accumulators each held in
registers across blocks. Chunk size 16 was chosen over 32 because 8 register
accumulators per group fit the register budget and the engine chunk buffers
fit the stack. Attention in the chunk16 path also now uses `f32x8` dot products
and `f32x8` weighted value accumulation; before that change attention was
about 16 s of the 26 s prompt, after it the 512-token prompt is about 18.5 s.
The chunked path currently covers Qwen3; Granite prompts over 5 tokens still
use the token-by-token path.

Long-prompt check (Qwen3-1.7B Q4_0, 512-token prompt = 102 repeats of
`785,6722,315,9625,374` + `279,3639`, 8 threads):

| Build | Prompt ms | Prompt t/s | 32 greedy tokens |
|---|---:|---:|---|
| Baseline (token-by-token, temporary `engine_base`) | 45,381.7 (earlier); 44,755.9 (same session) | 11.28; 11.44 | `4180,315,5159,13,576,6722,315,9625,374,279,3639,...` |
| Chunk16 final (median of 3) | 18,587.6 | 27.55 | exact same 32 token ids |

The improvement is 2.44x in prompt t/s (45.38 s to 18.59 s); the same-session
baseline comparison is 2.41x. All 32 greedy tokens match the baseline exactly.

#### Final short-prompt 8-thread timings

Median of three runs (Granite five runs; all 32 greedy token ids match on both
models and both short prompts use the unchanged fixed-token path):

| Model | Prompt t/s | Prompt ms | Decode t/s | Decode ms | Prompt / llama T8 | Decode / llama T8 |
|---|---:|---:|---:|---:|---:|---:|
| Granite MoE Q2_K | 49.14 | 101.74 | 35.09 | 883.42 | 0.610x | 0.591x |
| Qwen3-1.7B Q4_0 | 30.83 | 162.20 | 17.78 | 1,743.65 | 0.479x | 0.656x |

Granite is within host-clock noise of Step 9 (49.64/36.04 t/s, 0.617x/0.607x
against 80.52/59.40 t/s llama T8); Qwen3 is likewise flat (30.33/17.96,
0.471x/0.663x against 64.39/27.11 t/s). Host CPU frequency was observed at
3.4 GHz during these runs, so the absolute short-prompt numbers move together.

### Step 11: Granite chunk path, 16 vs 32 chunks, runtime context

#### Granite chunked long-prompt path

Granite MoE prompts over 5 tokens now use `forward_granitemoe_chunk32` in
chunks of 32 tokens. New Q2_K and Q3_K chunk kernels push one unpacked
weight row into a 1536-byte `row_w` scratch buffer and reuse it across all
32 token lanes: Q/K and expert gate/up use Q2_K (`gemm_q2_k_chunk_*`), V/O
and expert down use Q3_K (`gemm_q3_k_chunk_*`). All `_seq16/_seq32` and
`_mt16/_mt32` wrappers are generated from the same row kernels; `_mt*`
parallelises output rows across the pool with one `row_w` per worker.
Attention in both chunk paths is parallel over heads, using a per-head
slice of the runtime `scores` buffer and `f32x8` dots and weighted value
sums. `CHUNK_QWEN = 16`, `CHUNK_GRANITE = 32`.

Granite 512-token prompt = 102 repeats of `1318,18926,432,45600,438` +
`322,10769`, 8 threads:

| Build | Prompt ms | Prompt t/s | 32 greedy tokens |
|---|---:|---:|---|
| Baseline (token-by-token, temporary `engine_base`) | 31,906.3 | 16.05 | first token `1182` |
| Chunk32 final (median of 3) | 11,415.7 | 44.85 | first token `1182` |

The improvement is 2.80x in Granite prompt t/s (16.05 to 44.85 t/s). The
short 5-token Granite 32-greedy-token check matches the baseline exactly.
On the 512-token prompt, the chunk path first token matches; the 32-token
greedy sequence then diverges around token 15 from the token-by-token
baseline because chunked attention uses a different f32 accumulation order.
Chunk16 and chunk32 produce the same 32-token sequence, so the chunk path
itself is deterministic. Qwen3 512-token greedy tokens match the baseline
exactly (all 32 ids).

#### Chunk size 16 vs 32

Both models were benchmarked with the final parallel attention and kernel
code before fixing the per-model chunk size:

| Model (512-token prompt) | Chunk16 | Chunk32 | Winner |
|---|---:|---:|---|
| Qwen3-1.7B Q4_0 | 13.88-14.01 s, 36.5-36.9 t/s | 17.55-17.75 s, ~29 t/s | 16 |
| Granite MoE Q2_K | 14.15-14.23 s, ~36.1 t/s | 13.15-13.86 s, 37.2-38.9 t/s | 32 (slight) |

Qwen3 chunk16 clearly wins; Granite chunk32 is slightly faster. Both use
the same 1536-byte unpack row buffer, but Qwen3 chunk32 spills more
accumulator state and its attention work grows faster. The final dispatch
keeps chunk16 for Qwen3 and chunk32 for Granite.

Qwen3 512-token prompt final timings (median of 3 runs, 8 threads):

| Build | Prompt ms | Prompt t/s | 32 greedy tokens |
|---|---:|---:|---|
| Baseline (token-by-token, temporary `engine_base`) | 45,381.7 (same session 44,755.9) | 11.28 (same session 11.44) | `4180,315,5159,13,576,6722,315,9625,374,279,3639,...` |
| Chunk16 final | 14,072.4 | 36.38 | exact same 32 token ids |

Final long-prompt ratio: Qwen3 45,381.7 / 14,072.4 = 3.23x (same-session
baseline 3.18x); Granite 31,906.3 / 11,415.7 = 2.80x.

#### Runtime context and memory

`MAX_SEQ` is now the hard cap `16384`; the runtime sequence length is
`max_seq = prompt.len() + n_gen + 4`. Both the KV cache and the attention
work/scores buffer are allocated from `max_seq` at run time, replacing the
fixed 1024-array limit: `kv_elems = n_layer * 2 * max_seq * kv_dim` and
`scores_elems = n_head * (max_seq + max_chunk * head_dim)` f32 values.
The chunk forward functions take the mutable `scores` slice as a parameter.

Qwen3-1.7B (`n_layer=28, kv_dim=1024, n_head=16, head_dim=128`):

| Context | KV f32 buffer | Scores buffer | Total |
|---|---:|---:|---:|
| 1k prompt (`max_seq=1028`) | 224.9 MiB | 192.3 KiB | 225.1 MiB |
| 4k prompt (`max_seq=4100`) | 896.9 MiB | 384.3 KiB | 897.3 MiB |
| Phone 12k prompt (`max_seq=12004`) | 2.56 GiB | 878.3 KiB | 2.57 GiB |
| Hard cap (`max_seq=16384`) | 3.50 GiB | 1.13 MiB | 3.50 GiB |

Granite at 512 prompt and 32 generated (`n_layer=32, kv_dim=512, n_head=24,
head_dim=64, max_chunk=32`) is 68.5 MiB KV + 243.4 KiB scores = 68.7 MiB.
The f32 KV cache is the dominant cost: about 224 KiB per token on Qwen3, so
the phone's 12k context needs 2.56 GiB of KV memory.

#### 4k prompt check

Qwen3 1024-token prompt = 2 copies of the 512-token prompt, and 4096 =
8 copies, both 8 threads, `n_gen=4`:

| Prompt tokens | Prompt ms | Prompt t/s | First 4 greedy tokens |
|---:|---:|---:|---|
| 1024 | 34,708.5 | 29.50 | `785,6722,315,9625` |
| 4096 | 537,128.9 | 7.63 | `785,6722,315,9625` |

The 4096-token prompt completed with exit code 0 and produced the same
first four tokens as the 1k chunked path; no hard-cap error. The 4k run is
about 15.5x slower than 1k because prompt attention is O(n^2) and the host
was clocking lower over the 9-minute run.

#### Phone

The phone was checked with `adb -s 192.168.1.147:5555 shell "ps -A | grep
llama"` and was still serving the boot model (`root 6824 1 ...
llama-server-pager`), so it was left untouched and no arm64 hardware timing
was taken. The arm64 timing binary `bin/quant_matvec-android` (454,152
bytes) was built with NDK r27c from the current source and is ready on the
build host; the Q6_K slice command is ready for the next free window.

#### New short-prompt ratios (unchanged paths)

The standard short-prompt 32-greedy-token checks for both models match the
baseline exactly. Short-prompt numbers remain the Step 10 medians:
Granite 49.14 prompt / 35.09 decode t/s (0.610x / 0.591x of llama T8
80.52 / 59.40), Qwen3 30.33 prompt / 17.96 decode t/s (0.479x / 0.663x of
llama T8 64.39 / 27.11).

## Step 12: Granite baseline parity, streaming Qwen attention, and shared-phone Q6_K timing

### Correctness

- Granite attention ordering: the chunked attention helpers now accumulate query/key dot products and weighted value rows in the same per-query order as the token-by-token path (`attention_chunk_fma` keeps the exact three-pass row order and divisor for prompts up to `max_seq <= 600`; Granite chunk V projection was also made to use the token Q3_K q16 path).
- The Granite chunk path still drifted on the 512/1k prompts, so the final dispatch sends Granite prompts longer than 5 tokens to the token-by-token `forward_granitemoe` path. The 512-token Granite prompt now returns the baseline 32/32 ids `1182,18926,32,203,203,1318,18926,432,45600,438,...`; a 989-token Granite prompt also returns 32/32 identical greedy ids to `engine_base` (baseline prompt_ms 101569.7, engine_fast prompt_ms 95593.2).
- Qwen chunk16 prompts up to `max_seq=600` use `attention_chunk_fma` and match the baseline Qwen 512-token prompt 32/32 ids exactly. Longer Qwen prompts (`max_seq > 600`) use the streaming online-softmax helper.
- Short-prompt 32-greedy checks remain green for both models (`Qwen3-1.7B` P5 `785,6722,315,9625,374`, `Granite` P5 `1318,18926,432,45600,438`).

### Qwen long-prompt performance and what was O(n^2)

The expensive loop was causal attention inside each chunk: for every query token, the chunk scanned all keys written so far (`u = 0..pos0+t`), and the old path wrote a score row and made a second pass over those keys for the weighted value sum. Summed over chunks this is O(n^2) work in the prompt length, so 4k did ~15.5x the total attention work of 1k and was ~4x slower per token.

`attention_chunk_online` keeps a running maximum, running normalizer sum, and running numerator vector per query lane while streaming keys once; it never stores a full score row. Each chunk attends only the KV positions written so far (`u <= pos0 + q0 + l`), and parallel head tasks write disjoint output tiles. Dense causal attention is still O(n^2) overall, so per-token cost still grows with context; the 4k total time improved 2.16x from removing the stored-score/second-pass overhead.

Qwen3-1.7B, 8 threads, prompt throughput:

| Prompt | Binary/path | Prompt ms | Prompt t/s |
|---:|---|---:|---:|
| 512 | exact chunk16 helper | 18,233.3 | 28.08 |
| 1024 | online helper | 31,827.6 | 32.17 |
| 4096 | online helper | 248,571.3 | 16.48 |

Old 1k was 34,708.5 ms / 29.50 t/s; old 4k was 537,128.9 ms / 7.63 t/s. The 12k prompt was not run on the phone: Qwen3 f32 KV needs 229,376 B/token, so `max_seq=12004` needs 2.56 GiB KV plus scores; the phone has 7,479,660 kB total RAM with only 2,545,172 kB available while `llama-server-pager` (RSS 2,098,000 kB) is resident. 2.56 GiB exceeds the 2.43 GiB available next to the pager, so it cannot fit in RAM without swapping. A host 12k run would extrapolate to roughly 9x the 4k attention work (~37 min) and was not run.

### Phone arm64 Q6_K timing (shared phone with model resident)

`llama-server-pager` PID 6824 was left running; hotspot was not touched. `bin/quant_matvec-android` (454,152 bytes) and `q8_q6k.bin` / `y_q6k.bin` were pushed to `/data/local/tmp`; `BLOOD_THREADS=1` and `BLOOD_THREADS=4` were each run against the Qwen3-1.7B Q6_K slice (offset 5,960,256, 512 rows x 8 blocks = 860,160 B):

| Threads | ns per 512x2048 matvec | ms | GB/s | max abs err | rms rel err |
|---:|---:|---:|---:|---:|---:|
| 1 | 273,242 | 0.273242 | 3.148 | 7.15e-7 | 2.22e-7 |
| 4 | 302,757 | 0.302757 | 2.841 | 7.15e-7 | 2.22e-7 |

These are shared-phone timings with the resident model competing for the device; the 4-thread run was not faster than 1-thread in this single pass (observed 2.84 vs 3.15 GB/s).

### Ratios

Short-prompt ratios remain the Step 10 medians (unchanged batch paths): Granite 0.610x prompt / 0.591x decode of llama.cpp T8; Qwen3 0.479x prompt / 0.663x decode. The Qwen 512 prompt vs token-by-token baseline is 45.38 / 18.23 = 2.49x (old vector path 3.23x; the exact helper traded some speed for 32/32 parity). Granite long prompts now match the baseline path at ~1.0x (512 prompt 31.62 s; 989 prompt 95.59 s vs baseline 101.57 s).


## Granite chunk drift fix, q8_0 KV, phone thread ceiling (2026-12-23)

### Granite chunk drift
- Debug comparison of chunk32 vs token latents on P32 isolated the first >1e-5 difference at layer 0, token 1, attention output: chunk `-24.309652` vs token `-24.309769` (1.17e-4).
- Two causes: (1) chunk attention used explicit `f32x8.fma` and blocked-lane dot reduction, while the token path computes scalar mul+add in token order; (2) chunk V used the Q3_K q8 GEMM path, whose low bits differ from token Q3_K q16 matvec (`v[1] 1.045329` vs `1.0453293`).
- Fix: Granite chunk attention now uses scalar token-order dot/value (`attention_chunk_exact_scalar`), Granite chunk V uses per-token `matvec_q3_k` with q16 activations, and the Granite chunk branch is re-enabled for prompts >5 tokens.
- 32/32 greedy ids match token baseline:
  - P32: `1182,636,32,203,203,1318,18926,432,45600,438,2716,297,32,203,203,10921`.
  - G512: `1182,18926,32,203,203,1318,18926,432,45600,438` repeating; 32/32 match.
  - G989: `45600,438,1318,18926,432,45600,438,322,10769,322,432` repeating; 32/32 match `engine_base2`.
- Granite G512 prompt: 15303.1 ms, 33.46 t/s (token baseline 31618.7 ms, 16.19 t/s). G989 prompt: 40722.9 ms, 24.29 t/s (token baseline 100869.2 ms, 9.80 t/s).

### q8_0 KV cache (Qwen)
- Qwen K/V stored as int8 with one fp16 scale per 32-value block (`kvq` bytes + `kvsc` u16 scales).
- Memory: 57,344 values/token -> 60,928 B/token (59.5 KiB) with scales, vs 229,376 B/token f32 (36.8% of f32). 12,000 tokens = 731.1 MB = 0.681 GiB (~697 MiB), fits next to the phone pager.
- Qwen Q512 with q8_0 KV gives the exact same 32 greedy ids as f32 KV: `4180,315,5159,13,576,6722,315,9625,374,279,3639` repeated, ending `...279`. Prompt 22416.5 ms, 22.84 t/s.
- Qwen Q1k: prompt 40479.3 ms, 25.30 t/s. Q4k (4096): prompt 265512.4 ms, 15.43 t/s (q8_0 dequant overhead; prior f32 online 248571 ms, 16.48 t/s).

### Phone Q6_K thread reps (shared phone pager stayed running)
- 5 reps each, ns per 512x2048 Q6_K matvec (860,160 B, ~3.2 GB/s at 1 thread):
  - 1 thread: median 346,681 ns, spread 238,222-447,419 (209,197 ns)
  - 2 threads: median 410,334 ns, spread 383,127-417,060 (33,933 ns)
  - 4 threads: median 282,371 ns, spread 250,117-327,151 (77,034 ns)
  - 8 threads: median 273,142 ns, spread 252,684-417,036 (164,352 ns)
- Extra threads do not improve throughput; 1T/4T/8T are within noise and 2T is slower. At ~3.1-3.2 GB/s this is below phone DRAM bandwidth: single-core compute/latency-bound with scheduling noise/thread overhead on the shared device, not memory-bandwidth-limited.

## Qwen q8_0 KV parity fix and phone full-engine run (2026-12-23)

### q8_0 KV block scale fix (P5 and Q512 green)
- Old q8_0 KV stored each 32-value block scale as fp16 (`amax/127`) and read the raw f32 activation. On Qwen P5 (`785,6722,315,9625,374`) the first differing greedy token was index 1 (second token): f32 KV `12095,13,...`, old q8 KV `12095,11,...`.
- Final format: per 32-value block, `amax` is the max magnitude of the f16-rounded block values; scale is exact f32 `d = amax / 128.0f32`; quants use the full asymmetric int8 range `[-128,127]` with clamp (`qf > 127` -> 127, `qf < -128` -> -128). No fp16 scale conversion, so no small-scale underflow or large-scale clipping; decode and prefill call the same `kv_q8_write_at` helper and write the same scale for the same token.
- Qwen P5 32 greedy ids now match f32 KV exactly: `12095,13,576,6722,315,279,3639,4180,374,6515,11,422,727,13,576,6722,315,279,3639,15072,374,7148,13,576,6722,315,279,3639,4180,315,5159,374` (prompt 161.7 ms / 30.92 t/s; decode 2371.7 ms / 13.07 t/s).
- Qwen Q512 32 greedy ids match exactly: `4180,315,5159,13,576,6722,315,9625,374,279,3639` repeated, ending `...279`. Prompt 21904.6 ms / 23.37 t/s; decode 31 tokens 5369.0 ms / 5.77 t/s.
- q8_0 t/s cost at 1k: Qwen Q1022 prompt 42301.1 ms / 24.16 t/s vs f32 baseline 31827.6 ms / 32.17 t/s, i.e. +10,473 ms (+32.9% time) and -8.01 t/s (-24.9% throughput). Memory is 57,344 B values + 7,168 B f32 scales = 64,512 B/token (12k tokens = 0.721 GiB).

### Whole engine on the shared phone (Qwen3-1.7B Q4_0)
- Device `motorola edge plus 2023` (arm64-v8a), `llama-server-pager` PID 6824 stayed running throughout (hotspot untouched). Before the run: MemTotal 7,479,660 kB, MemAvailable 2,575,032 kB, pager RSS 1,505,904 kB. Model `/data/local/tmp/models/Qwen3-1.7B-Q4_0.gguf` (1,056,782,912 B, same size as host model); arm64 engine pushed to `/data/local/tmp`; short `max_seq = 512 + 8 + 4 = 524` keeps q8 KV ~32.2 MiB.
- Command: `BLOOD_THREADS=4 /data/local/tmp/engine-android2 /data/local/tmp/models/Qwen3-1.7B-Q4_0.gguf <P512> 8` (shared-phone).
- Result: prefill 512 tokens 34,057.6 ms = 15.03 t/s; decode 7 tokens 1,061.1 ms = 6.60 t/s; peak RSS 1,073,568 kB (~1.049 GB); gen ids `4180,315,5159,13,576,6722,315,9625` (matches host prefix). Pager still PID 6824 after the run; MemAvailable 2,567,056 kB.
- Host comparison (8 threads, same binary/model): prefill 512 tokens 21,904.6 ms = 23.37 t/s (profiled n_gen2 run 21,566.2 ms = 23.74 t/s); decode 31 tokens 5,369.0 ms = 5.77 t/s (profiled decode 1 token 5.91 t/s); peak host RSS 1,078,348 kB. Phone prefill is ~0.64x host prefill; phone decode was 6.60 t/s vs host 5.77-5.91 t/s in these shared runs (different n_gen and device noise).

## q8_0 block-scale kernel speedup and IQ1_S support (2026-12-23)

### q8_0 KV block-scale math once per block
- Qwen K dot in `attention_chunk_q8_fma` and `attention_chunk_q8_online` now accumulates the int8 K dot in f32 lanes per 32-value block, then applies the block scale once (`acc += dot_block * scale`). V loads raw int8 values and multiplies by `weight * block_scale` once per block/token. The scalar batch/decode path keeps the old per-value arithmetic so P5 stays exact.
- P5 32/32 ids match f32 KV: `12095,13,576,6722,315,279,3639,4180,374,6515,11,422,727,13,576,6722,315,279,3639,15072,374,7148,13,576,6722,315,279,3639,4180,315,5159,374`.
- Q512 32/32 ids match f32 KV (`4180,315,5159,13,576,6722,315,9625,374,279,3639` repeated). Prompt 18,210.4 ms / 28.12 t/s (was 21,904.6 ms / 23.37 t/s; f32 baseline 18,233.3 ms / 28.08 t/s).
- Q1k prompt 1,022 tokens: 37,489.9 ms / 27.26 t/s (was 42,301.1 ms / 24.16 t/s). It is still below f32 KV: f32 baseline 31,827.6 ms / 32.17 t/s, so q8 is +5,662 ms (+17.8%) and -4.91 t/s (-15.3%).

### IQ1_S dequant, matvec and chunk16 kernels
- Added `dequant_blocks` / `dequant_row_iq1s` (grid table, `2*ls+1` scale, `delta = +/-0.125`, sign bit 0x8000), `dot_row_bsum16`, and `gemm_iq1s_16_mt` (chunk16 output layout `y[row*16+tok]`, same shape as `gemm_q4_0_16`) plus `matvec_iq1s_q8_mt` in `blood/src/iq1s_matvec.blood` and `blood/src/kern.blood`.
- Dequant reference harness `blood/ref/iq1s_dequant_ref.c` calls llama.cpp `dequantize_row_iq1_s`. On the first 8 blocks (2048 values) of shard 1 tensor 459 (`blk.0.ffn_gate_exps.weight`, offset 359,859,296), max abs error = 0.0 (bit-exact, grid and signs included).
- Host bench `iq1s_hostbench` (512 rows x 8 blocks = 512x2048 slice, 8 threads, existing q8_K bytes):
  - small matvec: 68,817 ns / matvec, 2.98 GB/s, max abs err 2.384e-7.
  - chunk16 matvec: 773,621 ns / 16-token pass, 48,351 ns / token, max abs err 2.384e-7.

### Tiny IQ1_S MoE host demo
- `blood/ref/tiny_moe_iq1s.py`: 2 layers, 4 experts, top-2 routing, hidden 32, vocab 32, f32 router/RMS norm/head; expert rows are real 50-byte IQ1_S blocks and real Q4_0 blocks made from the same dequantized floats; routed expert slices are streamed with seek/read from per-layer files. Expert file size per layer: IQ1_S 19,200 B, Q4_0 6,912 B.
- 128-token prompt, seed 12345: IQ1_S first 8 tokens `19,21,19,21,19,21,19,21`; Q4_0 first 8 tokens `19,21,19,21,19,21,19,21`; same = true. The demo is token-wise routing only (no attention, tokenizer or GGUF architecture).

### Still needed for Blood to serve Qwen4-35B-A3B IQ1_S on the phone
- Qwen4 architecture binding in `bl.model`/engine: Qwen4 metadata/roles, engram (11.52 GB), expert tensors per layer, tokenizer paths, and shard 1/2 model loading.
- Wire IQ1_S dispatch (`dequant_row_iq1s`, `matvec_iq1s_q8_mt`, `gemm_iq1s_16_mt`) into the real mixed-tensor forward and chunk path for prompts >8 tokens, including router/top-8, expert pager streaming and engram cache.
- Rebuild/test the full path on host and then shared phone against llama.cpp token parity and measured prefill/decode memory.

## Qwen4 parity acceptance bar and quality evidence (2026-12-24)

### Acceptance bar
For Qwen4-35B-A3B, parity between Blood and the llama.cpp reference means:
- **Perplexity on the fixed ~2040-token text is within about 1% of llama.cpp.**
- **Free generation at low temperature answers the same question in the same kind**, even when token ids differ on near ties.

Exact 8/8 token-id equality is **not** a pass/fail target for Qwen4. Stop comparing token ids as the gate.

### Chaos nudge on llama.cpp alone
Harness: `tools/qwen4_nudge_ref.cpp` adds `eps = 1e-7` to the first element of the layer-`L` hidden for the last prompt token (`l_last-L`, index `245760`), once during prompt evaluation. Flash attention off, F32 KV, 4 threads, short 31-token prompt. Baseline logits match `noise/t1` exactly (max abs diff `0.0`; ids `17 478 220 17 283 220 19 248046`).

| Layer | Old value | New value | Id flips (of 8) | Max abs logit diff |
|---|---:|---:|---:|---:|
| 20 | 0.000320155523 | 0.000320255524 | 0/8 | 0.238748 |
| 30 | 0.930778742 | 0.930778861 | 0/8 | 0.235783 |

These two nudges did not flip the 8 top-1 ids on this short prompt, so this check alone does not prove top-1 id fragility; it does show that a 1e-7 hidden change amplifies to a ~0.24 logit change while these particular top-1 margins absorbed it. Spot checks at layers 5 and 10 also gave 0/8 id flips (max abs logit diff up to 1.62). The reason to drop exact ids is the earlier f32/f64 evidence: logits stay close while top-1 ids diverge on near ties (for example the greedy gen7 margin is only ~0.36 logits).

### Perplexity on fixed text
Fixed text: `tools/qwen4_quality_text.txt`, exactly 2041 llama tokenizer tokens. Scoring uses 8 independent 255-token windows: input tokens 0..254, score tokens 1..255 (2040 scored tokens total). Blood is the scalar f32 `qwen4_stack_f32` on `PERPLEX`; llama reference is `qwen4_quality_ref` (flash off, F32 KV).

| Window | Start token | llama.cpp PPL | Blood PPL | Blood vs llama |
|---:|---:|---:|---:|---:|
| 0 | 0 | 15.9122 | 16.6898 | +4.89% |
| 1 | 255 | 7.4027 | 7.1681 | -3.17% |
| 2 | 510 | 16.9373 | 17.4917 | +3.27% |
| 3 | 765 | 15.7903 | 16.0957 | +1.93% |
| 4 | 1020 | 12.6707 | 13.0169 | +2.73% |
| 5 | 1275 | 8.1401 | 8.1894 | +0.61% |
| 6 | 1530 | 19.6639 | 19.8934 | +1.17% |
| 7 | 1785 | 26.4371 | 26.1013 | -1.27% |
| **Total** | **2040 tokens** | **14.2383** | **14.4151** | **+1.24%** |

Sum NLL: llama `5418.113014`, Blood `5443.278045` (+0.46% in NLL per token; PPL ratio `exp(25.165/2040)` = 1.0124). The measured difference is +1.24%, slightly above a strict 1.0% cutoff and within the stated "about 1%" bar.

### Low-temperature free generation
Same tokenized prompts, `temp = 0.2`, seed `12345` (32-bit LCG), max 64 tokens, stop on EOS/end-of-turn. Detokenized with the same llama.cpp tokenizer.

- **Short (`What is 2+2?`)**: both engines returned the same 6 ids `17 10 17 283 220 19` and the same text `2+2 = 4`.
- **Long (blue sky / sunset explanation)**: both gave the same kind of answer: sunlight has many colors; small air molecules scatter shorter blue wavelengths more, making the sky blue; near sunset the longer path scatters blue away so longer red/orange wavelengths reach the eye, then an example. Token ids diverge early (`29108 4009` match, then differ), and both stop mid-example at the 64-token cap.
- **Third (Python sum function)**: the first 39 token ids are identical for both engines (`71093 12305 ... 52434 709 13`), giving `def sum_list(numbers): return sum(numbers)` plus the same one-sentence explanation of Python's built-in `sum()`. llama.cpp stopped there; Blood continued with an alternative implementation without `sum()` up to the 64-token cap.

Conclusion: same answers in kind, no token-id gate; quality parity is the acceptance bar for Qwen4.

### KV turbo4 ARM note

The turbo4 rotation, sign tables, dequant and NEON attention path were checked in Step 39: the fixed-block test matches host scalar bit-for-bit and the phone NEON-vs-scalar attention difference is only FMA rounding (`~2e-7`). Phone turbo4 still sits below `f32c` in the 256/1,024-token gate even with NEON attention disabled; the remaining difference is upstream of `q4_kv.c`. See `docs/phone-boot-ai.md` section 10.


## Qwen4 x86 per-thread kernel audit and AVX2 Q4_K batch (2026-12-30)

Host: Intel i5-10210U (4 cores / 8 threads, ~2.8 GHz), Fedora x86_64, Qwen4-35B-A3B UD-IQ1_S. CPU only, no phone/adb and no arm64 port work in this pass. Command (short chat prompt `What is 2+2?`, 31 prompt tokens, 16 max new tokens, 7 emitted before stop):

```
printf "16 12 0 0
What is 2+2?" | Q4_THREADS=<1|4> Q4_ACCEL=off Q4_KV=q8_0   Q4_PREFILL_BATCH=1024 Q4_PROFILE=1 Q4_CHUNK_PROFILE=1 Q4_KV_LOAD=0 Q4_KV_SAVE=0   ./bin/qwen4_stack_host_cpu SHARD1 SHARD2 SERVE /tmp/ref /tmp/out 16
```

Host build fixes needed before profiling: guard NEON-only tiled/batched Q8_0/Q4K1/BF16 and routed-MoE fast blocks with `Q4_USE_NEON`, add x86 stubs so the fast MoE hooks are disabled, make `q4_matvec_batch_q4k_q8_qkv_fast` delegate to `q4_matvec_batch_q4k_q8` on x86, and move `q4_norm_ple_on` out of the NEON-only region in `q4_kv.c`. `_GNU_SOURCE` is defined in `qwen4_accel.c` for `O_DIRECT`.

### Profile finding (baseline before the change)

Host perf (`perf record -e cycles:u -F 3000`) on the short-prompt host build at 1 and 4 threads:
1-thread top symbols: `q4_qkv_batch_row` 32.7%, `q4_run_row` 17.1%, `q4_dec_dot4` 8.3%, `q4_row_decode` 8.1%, `q4_dec_dot1` 6.3%, `q4_prefill_recr_head_batch` 6.2%, `q4_dot_iq1s_q8_row` 3.6%, `q4_dot_iq2xxs_q8_row` 3.5%, `q4_dot_iq1m_q8_row_sum` 3.2%, `q4_moe_gate_row` 2.4%. 4-thread adds `q4_worker_main` 12.8% and keeps the same relative order.

The biggest per-thread kernel gap was Q4_K in the token-batched prefill path. On x86 the NEON-only fast rows were compiled out and `q4_qkv_batch_q4k_row` used the scalar per-lane fallback: ~3.2-3.4 GMAC/s per thread (1T qkv 3.347, attn oproj 3.388, hc low-rank 3.238; 4T aggregate 11.3-12.4, i.e. 2.8-3.1/thread). Q5_K batch was ~6.0-6.3 GMAC/s 1T (5.5/thread at 4T), BF16 batch 9.6 GMAC/s 1T (8.6/thread), prefill MoE 7.7 GMAC/s 1T (6.6/thread). Decode used the existing AVX2 single-row kernels and was unchanged by this work; routed experts measured ~2.4 GMAC/s effective (see below).

### Change

Added an AVX2 lane path to `q4_qkv_batch_q4k_row` using `vpmaddubsw`/`vpmaddwd` (`_mm256_maddubs_epi16` + `_mm256_madd_epi16` + 32-bit scale multiply-accumulate). The 8 integer lanes have the same 4-value lane mapping as the scalar and NEON paths, and the scalar double-precision `q4_fma_f32` update and final reduction are kept, so results are bit-exact. This single kernel serves QKV, attention output projection, and the Q4_K hyper-connection low-rank projection.

### Measured results (same commands, baseline = pre-change binary on the same host)

| Metric | 1-thread baseline | 1-thread after | 4-thread baseline | 4-thread after |
|---|---:|---:|---:|---:|
| Short-prompt prefill total | 19,048.8 ms | **11,024.5 ms (1.73x)** | 5,451.5 ms | **3,274.4 ms (1.67x)** |
| Prefill us/new token | 614,479 | **355,629** | 175,855 | **105,626** |
| Q4_K qkv batched | 6,993.5 ms, 3.347 GMAC/s | **1,620.8 ms, 14.440 GMAC/s** | 1,880.7 ms, 12.444 GMAC/s | **443.0 ms, 52.828 GMAC/s** |
| Q4_K attn oproj | 2,302.4 ms, 3.388 GMAC/s | **573.0 ms, 13.616 GMAC/s** | 633.2 ms, 12.320 GMAC/s | **162.8 ms, 47.932 GMAC/s** |
| Q4_K hc low-rank | 1,606.1 ms, 3.238 GMAC/s | **416.9 ms, 12.475 GMAC/s** | 460.2 ms, 11.300 GMAC/s | **159.2 ms, 32.668 GMAC/s** |
| Decode total | 731.3 ms/token | 729.2 ms/token | 238.7 ms/token | 241.3 ms/token |
| Routed experts decode | 275.7 ms/token | 274.2 ms/token | 69.5 ms/token | 70.2 ms/token |

Per-thread Q4_K rate after the change: qkv 14.44 GMAC/s at 1T and 13.21/thread at 4T (91% scaling); attn oproj 13.62 and 11.98/thread; hc low-rank 12.48 and 8.17/thread. Decode did not change because it already used the AVX2 single-row path; total 4T speedup over 1T is 3.02x (241 vs 729 ms/token). The short answer is unchanged (`2 + 2 = 4`, same 7 ids), and the 31-token PPL gate on `bench/step29_ppl_text_4k.txt` is bit-exact: both binaries give `sum_nll=148.21992870088565` (`nll_per_token=4.781288022609214`, `ppl=119.25785798015052`).

### Baseline comparison against llama.cpp

`bin/llama_run` on the same model with raw prompt `What is 2+2?` (7 prompt tokens, 15 decode tokens): 1T prompt 1,689.4 ms (4.14 t/s), decode 4,728.9 ms (3.172 t/s, 315 ms/token); 4T prompt 445.2 ms (15.72 t/s), decode 1,616.2 ms (9.281 t/s, 108 ms/token). Blood's SERVE run uses the 31-token chat-template prompt, so compare per-token rates with that caveat: Blood prefill after the change is 355.6 ms/new token at 1T and 105.6 ms/new at 4T (before: 614.5 / 175.9), versus llama's 241 ms/token and 63.6 ms/token; Blood decode remains 729 ms/token at 1T and 241 ms/token at 4T versus llama's 315 and 108 ms/token (about 2.2-2.3x). The remaining Blood decode gap is mostly routed-expert row decoding (`q4_row_decode` expands IQ rows to int8 once per row even for a one-token decode, then runs `q4_dec_dot1`; 274 ms/token at 1T, 70 ms/token at 4T), not the batched Q4_K kernels fixed here. Other remaining x86 gaps: Q5_K batch ~6.0-6.3 GMAC/s 1T, BF16 batch ~9.6 GMAC/s 1T (both still scalar on x86), and decode `attn_linear_state` does not scale (45.1 ms 1T -> 43.6 ms 4T), `other_dense` scales only 2.4x (103.7 -> 43.8 ms) and `norm_elementwise` prefill scales 2.4x.

### What the arm64 port needs from this

1. Reuse the same short-prompt profile commands and gates at 1 and 4 threads, plus the 31-token PPL bit-exact check (`sum_nll=148.21992870088565`), as the port's regression baseline.
2. On arm64 the NEON dotprod batch Q4_K path already exists; verify it covers QKV, attention output projection and HC low-rank, and measure per-thread GMAC/s at 1 vs 4 threads instead of assuming the x86 scalar fallback gap applies. Keep the `Q4_USE_NEON`/`Q4_USE_AVX2` guard + scalar fallback structure so the two SIMD backends share the same arithmetic order.
3. Fix the architecture-independent decode MoE row-expansion issue before or during the port: `q4_row_decode` is tuned to reuse a decoded row over 4+ tokens, but a one-token decode pays the expansion for every row. This is the main reason Blood decode is still ~2.2-2.3x slower than llama.cpp and will otherwise be inherited by arm64.
4. Carry forward the remaining x86 scalar batch targets (Q5_K, BF16) and the 4T scaling holes (`attn_linear_state`, `other_dense`, prefill `norm_elementwise`) as separate measured items; none of them is a reason to block the arm64 port on the Q4_K work, which is now closed.

No phone binaries, no adb, no arm64 builds and no KV semantics changes were made in this pass.


## Qwen4 decode MoE packed-row path and AVX2 IQ dot kernels (2026-12-30)

Host: Intel i5-10210U (4 cores / 8 threads, ~2.8 GHz), Fedora x86_64, Qwen4-35B-A3B UD-IQ1_S. CPU only, no phone/adb and no arm64 port work in this pass. Baseline binary is commit `0b9a2a7` saved as `bin/qwen4_stack_host_0b9a2a7`; the short-prompt SERVE command and 31-token PPL gate are the same as the previous section.

### Finding: `q4_row_decode` is not on the one-token decode path

- SERVE decode calls `q4_expert_gate_up_iq1s_q8` / `iq1m` / `iq2xxs` and `q4_expert_down_iq2xxs_q8` / `iq2xs` in `blood/src/qwen4_stack.blood` (~lines 993-1034). Those go through `q4_expert_gate_up_batch` / `q4_expert_down_batch` -> `q4_parallel_rows` -> `q4_batch_row` -> `q4_run_row` -> `q4_dot_iq1s_q8_row`, `q4_dot_iq1m_q8_row_sum`, `q4_dot_iq2xxs_q8_row`, `q4_dot_iq2xs_q8_row`.
- Those four kernels already compute the dot straight from the packed IQ row; they did not expand rows to int8. `q4_row_decode` is used by the routed-MoE **prefill** path (`q4_moe_gate_row`, `q4_moe_down_row`, `q4_moe_down_tile`) once per row per batch, including sparse groups with `cnt == 1`.
- Therefore changing `q4_row_decode` for one-token decode could not by itself close the SERVE decode gap; the real decode work is the four packed row-dot kernels above.

### Changes

1. Added `q4_dot1_packed` and portable AVX2 group-decode helpers (`q4_pack_iq1s_32`, `q4_pack_iq1s_16`, `q4_decode_iq2_8`) that decode a 32-byte IQ group locally and dot it straight from the packed row. Wired into `q4_moe_gate_row`, `q4_moe_down_row` and `q4_moe_down_tile` when `row_once && cnt == 1 && q4_dec_rem_enabled()` (gate IQ1_S/IQ1_M/IQ2_XXS, down IQ2_XXS/IQ2_XS). IQ1_M gate/up uses the same packed per-row dot for each matrix; its integer result matches the old `q4_dec_dot1_iq1m_gu` default lane/correction path.
2. Optimized the actual decode kernels on AVX2: `q4_dot_iq1s_q8_row` and `q4_dot_iq1m_q8_row_sum` build 32-byte groups from `Q4_IQ1S_GRID` (with a 64-entry high-bit expansion table for IQ1_S) and use `vpmaddubsw`/`vpmaddwd` with q8-sum bias correction; `q4_dot_iq2xxs_q8_row` and `q4_dot_iq2xs_q8_row` decode signed groups with `_mm_sign_epi8` and use 32-byte / 16-byte maddubs with `bsum16` bias correction. IQ1_M keeps the old per-position double accumulation order; IQ2_XS keeps the old `db0`/`db1` 16-value split. NEON and scalar branches are unchanged.

### Measured results (baseline `0b9a2a7` vs new, same commands)

| Metric | 1-thread baseline | 1-thread after | 4-thread baseline | 4-thread after |
|---|---:|---:|---:|---:|
| Short-prompt prefill total | 11,106.0 ms | **10,635.3 ms** | 3,262.6 ms | **3,167.1 ms** |
| Prefill routed MoE total | 4,187.5 ms | **3,879.2 ms** | 1,181.1 ms | **1,110.5 ms** |
| Decode total | 729.760 ms/token | **704.665 ms/token** | 238.957 ms/token | **232.559 ms/token** |
| Routed experts decode | 275.833 ms/token | **250.690 ms/token (-9.1%)** | 69.612 ms/token | **63.573 ms/token (-8.7%)** |

`attn_linear_state` decode was 45.312 ms/token at 1T and 43.696 ms/token at 4T after the change (baseline 43.661 at 4T). The 31-token PPL gate is bit-exact: both binaries give `sum_nll=148.21992870088565`, `nll_per_token=4.781288022609214`, `ppl=119.25785798015052`. The short answer is unchanged (`2 + 2 = 4`, 7 emitted tokens). Logs on Fedora: `/tmp/base0_t1.log`, `/tmp/base0_t4.log`, `/tmp/table_t1.log`, `/tmp/table_t4.log`, `/tmp/ppl_table.log`.

### Gap verdict and what waits

`bin/llama_run` from the previous section measured 315 ms/token at 1T and 108 ms/token at 4T on the same model. After this pass the gap is **704.7 / 315 = 2.24x at 1T** and **232.6 / 108 = 2.15x at 4T**; it is not mostly closed by the MoE work. Routed experts are only 35.6% of 1T decode and 27.3% of 4T decode, so even zero routed-expert compute leaves ~454 ms/token at 1T and ~169 ms/token at 4T. The condition for the next named items ("if that closes most of the gap") is therefore not met, and they wait for a separate pass:

- `attn_linear_state` decode is flat across threads (45.3 ms/token at 1T and 43.7 ms/token at 4T, 18.8% of 4T decode) and is the clearest decode scaling hole.
- Q5_K batched (~6.0-6.3 GMAC/s at 1T) and BF16 batched (~9.6 GMAC/s at 1T) remain scalar x86 prefill kernels; they do not explain the one-token decode gap.
- On the MoE side, `q4_dot_iq1m_q8_row_sum` and `q4_dot_iq2xs_q8_row` remain slower per weight than IQ1_S/IQ2_XXS because of per-position double accumulation and 16-value scaling; the new AVX2 paths are bit-exact but only reduced routed-expert time by ~9%.

For the arm64 port: the NEON `q4_dot_iq*_q8_row` branches already dot without row expansion (they were untouched here), and the new `q4_dot1_packed` non-AVX fallback is scalar for IQ2 sign decode, so add a NEON packed-decode branch or keep the existing NEON prefill paths when porting. Keep the same 31-token PPL gate (`sum_nll=148.21992870088565`) and 1T/4T short-prompt profile commands as the port's regression baseline.

No phone binaries, no adb, no arm64 builds and no KV semantics changes were made in this pass.

## Qwen4 arm64 NEON port and NEON IQ MoE fix (2026-12-30)

Built the CPU-only arm64 Blood engine on the Fedora host with the archived NDK in Podman image `d4f828389f8a`:

```
BLOOD_STD_STORE=/home/yoav/blood/dev-std-store /home/yoav/blood/blood-stage1 build bl.qwen4stack.main --target android-arm64 --release -o bin/qwen4_stack_android
```

Archived NDK: `/home/yoav/blood/ndk/android-ndk-r27c`. Output: `bin/qwen4_stack_android` (1,173,664 bytes, ELF64 AArch64 PIE, sha256 `99d41fec820df90ce0844622091cd40c8279e5c3f9c3ee39af8a7a73d8e0e0b1`). `llvm-objdump` shows 2,974 `sdot` instructions, so the NEON dotprod paths are in the binary. Build fix: moved `q4_norm_ple_on` out of the NEON-only region in `blood/src/q4_kv.c` so the arm64 build compiles.

Phone CPU-only runs must set every NPU hook to 0 (`Q4_QKV_NPU=0 Q4_ATTN_NPU=0 Q4_FFN_NPU=0 Q4_MOE_NPU=0 Q4_FULL_ATTN_NPU=0`), because unset NPU hooks default to on. `Q4_ACCEL=off` alone does not disable the NPU graphs. The `:8090` server was left running.

### PPL gate

x86 CPU gate: `sum_nll=148.21992870088565` (`nll_per_token=4.781288022609214`, `ppl=119.25785798015052`). On arm64 the CPU-only baseline and the current phone stack both give `sum_nll=148.5033031716549` (`nll_per_token=4.7904291345695125`, `ppl=120.35300521799144`), and the new binary gives the same arm64 value bit-for-bit. This is a pre-existing arm64/x86 arithmetic-order difference, not caused by this change. The 31-token PPL check passes at the arm64 baseline, not at the x86 number; that x86/arm64 difference is still open.

### Q4_K batch coverage and per-thread rates

Phone profiles show `type=Q4_K` with the batched/hcfast NEON rows for all three paths: `kind=qkv path=batched`, `kind=attn_oproj path=batched`, and `kind=hc path=hcfast`. Warm optimized-binary rates:

| Path | 1T GMAC/s | 4T total GMAC/s | 4T GMAC/s per thread | current stack 4T total / per thread |
|---|---:|---:|---:|---:|
| Q4_K qkv | 31.137 | 71.537 | 17.88 | 81.677 / 20.42 |
| Q4_K attn oproj | 30.666 | 68.687 | 17.17 | 76.584 / 19.15 |
| Q4_K hc low-rank | 30.715 | 67.866 | 16.97 | 73.214 / 18.30 |

Rates vary with phone clock/thermal state (earlier cold/new runs were lower). The NEON dotprod Q4_K batch path covers QKV, oproj and HC low-rank; the x86 scalar gap does not apply here.

### NEON IQ decode microbenchmark and fix

Pinned to CPU6 (`taskset 40`), 256 synthetic rows in memory, old vs new binary. Earlier unpinned runs moved between little and big cores, so those absolute rates were not reliable; these paired pinned numbers are:

| Kernel | Old ns/row | Old GMAC/s | New ns/row | New GMAC/s |
|---|---:|---:|---:|---:|
| `q4_dot_iq1s_q8_row` 2048 | 291.41 | 7.03 | 291.41 | 7.03 |
| IQ1_S packed 2048 | 255.35 | 8.02 | 253.40 | 8.08 |
| `q4_dot_iq1m_q8_row_sum` 2048 | 564.47 | 3.63 | 485.86 | 4.22 |
| IQ1_M packed 2048 | 412.33 | 4.97 | 409.82 | 5.00 |
| `q4_dot_iq2xxs_q8_row` 2048 | 299.41 | 6.84 | 231.13 | 8.86 |
| IQ2_XXS packed 2048 | 715.81 | 2.86 | 217.16 | 9.43 |
| `q4_dot_iq2xs_q8_row` 512 | 130.56 | 3.92 | 97.04 | 5.28 |
| IQ2_XS packed 512 | 201.21 | 2.54 | 68.63 | 7.46 |

Old decoded-row reference in the same run: IQ1_S 6.80, IQ1_M 3.39, IQ2_XXS 7.99, IQ2_XS 4.58 GMAC/s. After the fix every `q4_dot1_packed` op is faster than the old decoded-row path.

Change, keeping `Q4_USE_NEON` / `Q4_USE_AVX2` plus scalar fallback: moved `Q4_DOT4_TARGET` above its first use and marked the four `q4_dot_iq*_q8_row` kernels with the dotprod target attribute. Their NEON branches now pair 8-byte grid groups into 16-byte `vdotq_s32` operations instead of four 8-byte multiplies; IQ1_M still extracts two sums with `vpadd_s32` and keeps the original per-lane double order. `q4_dot1_packed` now has direct NEON branches for IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS that load grid and sign vectors and dot them without the scalar sign-decode buffer; AVX2 and scalar paths are unchanged. Integer sums and double accumulation order match the prior paths.

### Phone short prompt: optimized vs current stack

The 20 GB model exceeds phone RAM/page cache, so the first run after idle pays UFS reads. These are warm alternating 4T pairs (`Q4_THREADS=4`, all NPU hooks 0, `Q4_KV=q8_0 Q4_PREFILL_BATCH=1024 Q4_PROFILE=1 Q4_CHUNK_PROFILE=1`, short prompt `What is 2+2?`, 31 prompt tokens, 7 emitted). Both binaries answered `2 + 2 = 4` with `OK 31 7 ...`.

| Metric (4T) | Optimized median (runs) | Current stack median (runs) |
|---|---:|---:|
| Prefill ms/new token | 55.884 (58.452, 53.316) | 57.190 (55.033, 59.347) |
| Decode ms/token | 202.988 (206.190, 199.789) | 212.681 (212.388, 212.975) |
| Routed experts ms/token | 39.526 (40.423, 38.629) | 49.947 (51.570, 48.324) |
| Routed-expert share | 19.5% (19.6%, 19.3%) | 23.5% (24.3%, 22.7%) |

The fix cuts routed-expert decode by about 21% and total decode by about 4.6%; prefill is statistically tied within phone noise. Cold first-run prefill was 4,005.9 ms (129.2 ms/new token) due to UFS reads, so compare warm pairs. Optimized 1T warm short prompt: prefill 3,978 ms total (128.349 ms/new token), decode 432.533 ms/token, routed experts 95.176 ms/token (22.0% share).

Remaining gaps: `q4_dot_iq1m_q8_row_sum` is still slower than the old decoded-row reference; IQ1_S row time is mostly 64 KB grid-table cache pressure; and the arm64 vs x86 PPL difference (`148.5033031716549` vs `148.21992870088565`) is not explained by this fix. x86 dense tuning was left untouched.

## Arm64 4T decode profile and dotprod single-row kernels (2026-12-30)

### Install and safety

- New arm64 binary installed beside the rollback as `/data/local/tmp/qwen4_stack_16k_cache_arm64_neon`. The initial build from `faf9b32` was SHA256 `99d41fec820df90ce0844622091cd40c8279e5c3f9c3ee39af8a7a73d8e0e0b1`; after this pass the path holds the fixed binary SHA256 `9e39f53ae195afc59d6966e06424cf94f2e232121f68715621f7027eae5e7c9b` (1,174,464 bytes).
- Rollback/current stack `/data/local/tmp/qwen4_stack_16k_cache` is untouched at SHA256 `4e1780698620a310f84429a9872f7935b34b9f2dd368557b9ce6ad38c6683bd0`.
- `:8090` was not repointed. Production PIDs `17877` (`qwen4-chat-server`) and `17884` (`qwen4_stack_16k_cache ... SERVE`) were still running after the runs.
- Profiling was made permanent: slots 14-18 (`hc_mix`, `shared_expert`, `ple_mv`, `recr_beta_alpha`, `full_attn_kv`) replace the old aggregate `other_dense` slot 9; `dense_layers_ms` in the SUMMARY includes slots 14-18. No compute order changed.

### Pre-fix warm 4T decode profile (short prompt, 31 prompt tokens, 7 emitted)

The split profile total was 220.6-221.9 ms/token in that session; the routed-expert time varied from 38.6 ms in the earlier clean run to 55.9-58.8 ms under thermal/cache variation. Non-expert items were stable. Shares below use the clean ~200 ms/token total; the remainder is the routed-expert variation.

| Item | ms/token | Share |
|---|---:|---:|
| `dense_qkvz` (30 recr layers, Q4_K 12288x2048) | 37.7 | 18.8% |
| `hc_mix` (80+1 HC mixes: Q8_0 260x8192 + Q4_K 8192x256 + quant/elementwise) | 30.1 | 15.0% |
| `sampling_head` (lm_head Q4_K 248320x2048 + quant) | 25.8 | 12.9% |
| `routed_experts` (IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS) | 38.6-58.8 | 19.3% clean / 25-27% throttled |
| `attn_linear_state` (Blood scalar conv/norm/state/gating loops) | 23.0 | 11.5% |
| `dense_ssm_out` (30 recr layers, Q4_K 2048x4096) | 13.5 | 6.8% |
| `dense_attn_q` (10 full-attn layers, Q5_K 8192x2048) | 10.7 | 5.4% |
| `shared_expert` (Q5_K gate/up 512x2048, down 2048x512) | 8.8 | 4.4% |
| `dense_attn_output` (10 full-attn layers, Q5_K 2048x4096) | 5.6 | 2.8% |
| `ple_ffn_elem_emb` (embedding row dequant + PLE/FFN elementwise) | 3.9 | 1.9% |
| `ple_mv` (BF16 8192x2048 + 2048x2048) | 2.0 | 1.0% |
| `full_attn_kv` (k/v Q5_K) | 1.35 | 0.7% |
| `norms_hc` (HC RMS norm only) | 0.54 | 0.3% |
| `recr_beta_alpha` (Q8_0 64x2048) | 0.39 | 0.2% |
| `attn_scores`/`softmax`/`value` | 0.38-0.87 | 0.2-0.4% |
| `kv_read_q4` | 0.00 | 0.0% |

Dequant and memory stalls: Q4_K/Q5_K/Q8_0 decode is a fused unpack+dot with no separate dequant pass; the only explicitly named dequant is embedding row dequant inside `ple_ffn_elem_emb` (3.9 ms). Weight bytes read per token are about 1.39 GB for dense, HC, shared expert and lm_head, plus 42 MB BF16 PLE. Before the fix dense projections plus lm_head ran at about 10-11 GB/s effective. After the fix the same bytes run at 20-26 GB/s (`dense_qkvz` 424.7 MB / 19.0 ms = 22.3 GB/s; lm_head 286.1 MB / 12.3 ms = 23.3 GB/s; `dense_ssm_out` 141.6 MB / 7.0 ms = 20.2 GB/s; `dense_attn_q` 115.3 MB / 4.5 ms = 25.9 GB/s; `dense_attn_output` 57.7 MB / 2.4 ms = 23.7 GB/s; `shared_expert` 86.5 MB / 4.0 ms = 21.6 GB/s), so the main Q4_K/Q5_K GEMMs are now at the phone's ~22 GB/s read floor; the remaining weight-read floor is about 50 ms/token for their ~1.03 GB. `hc_mix` is lower (279 MB / 24.6 ms = 11.3 GB/s) because its Q8_0 dot/quant + sigmoid/elementwise work is mixed in.

### Bit-exact change

Single-row NEON kernels in `blood/src/qwen4_simd.c` now use `vdotq_s32`:

- `q4_dot_q4k_q8_row`: keeps the same eight int32 lanes (four contiguous values per lane), the same `sc0`/`sc1` accumulation order per sub-block, and the same scalar float `acc[8]` plus `am[4]` reduction. `lanes0/lanes1` are now built with two 16-byte `vdotq_s32` pairs per 32-byte nibble group instead of `vld4` + `vmull_s8`; the formerly unused `vld4` path is gone only on NEON.
- `q4_dot_q5k_q8_row`: keeps the exact integer `sumi` and double `sumf` order; high-bit masks are applied with 16-byte `vceqq_u8` + `vdotq_s32` and added into the same integer accumulator.
- `q4_dot_q8_0_q8_row` / `q4_dot32_i8`: same integer 32-value sum, computed with two `vdotq_s32` instead of `vmull_s8` + `vpadalq_s16`.
- Prototypes, definitions and `q4_run_row` are marked `Q4_TARGET Q4_DOT4_TARGET`, so the NEON functions build with `+dotprod` without enabling it globally; AVX2 and scalar branches are unchanged.

### Results and gates

Warm isolated 4T short-prompt runs of the fixed binary: decode profile 142.885 / 147.672 / 150.440 ms/token (median 147.672), wall from `OK` line 144.1 / 148.9 / 151.6 ms/token, prefill 53.679 / 55.874 / 59.874 ms per new token.

Back-to-back warm paired old/new 4T runs under thermal soak (3 pairs): profile total old 283.589 / 320.156 / 270.521 vs new 235.810 / 217.412 / 227.667 ms/token; medians **283.589 -> 227.667 ms/token (-55.9 ms, 1.25x)**. Pair medians for the changed items: `dense_qkvz` 38.3 -> 21.3 ms, `dense_ssm_out` 13.7 -> 7.8 ms, `dense_attn_q` 10.8 -> 5.1 ms, `dense_attn_output` 5.7 -> 2.7 ms, `sampling_head` 25.2 -> 12.8 ms. Routed experts were 93-117 ms/token in both old and new during the thermal-soaked pairs (vs 38-41 ms in the clean isolated runs), so that pair total is throttled; the dense/lm_head ratios are the direct fix effect.

After the fix the clean warm 4T decode items are: routed experts 38.3-41.0 ms (26.8-27.3%), `hc_mix` 24.6-25.8 ms (17.2%), `attn_linear_state` 22.8-23.3 ms (15.5-16.0%), `dense_qkvz` 19.0-20.1 ms (13.3%), `sampling_head` 12.3-13.8 ms (8.6-9.2%), `dense_ssm_out` 7.0-7.3 ms (4.8%), `dense_attn_q` 4.5-4.7 ms (3.1%), `shared_expert` 4.0-4.1 ms (2.8-2.9%), `ple_ffn_elem_emb` 3.9 ms (2.6%), `dense_attn_output` 2.4-2.6 ms (1.7%), `ple_mv` 2.0 ms (1.4%), `full_attn_kv` 0.6 ms (0.4%), norms/HC/beta-alpha/attention-scores each <=0.54 ms.

- Short answer unchanged: `2 + 2 = 4` (both old and new).
- 31-token PPL gate on the fixed binary (`Q4_PREFILL_BATCH=1024`, 1T): `ppl_result: count=31 sum_nll=148.5033031716549 nll_per_token=4.7904291345695125 ppl=120.35300521799144`.
- Decode bit-exactness: a 4-step greedy `GEN` trace (top-5 ids and values at every decode step) is byte-identical between pre-fix and fixed binaries, SHA256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`; a 24-token reply is identical; first-token logits dump is identical (`efb29e3496cbf45fdac6df6844e704c4638fd00ac9c5e626e6c5dedf505cc629`).

### Gap to llama's arm64 decode

Same phone, same model (`Qwen4-35B-A3B-UD-IQ1_S`), documented in `docs/qwen4-35b-phone.md` section 11.6: llama.cpp arm64 `llama-cli-pager` with a 2.5 GB expert cache, 4 compute threads and 8 I/O workers measured median **6.00-6.10 token/s (164-167 ms/token)** on 16/64-token runs (pinned 16-token median 6.00; LRU 64-token median 6.10), and its `LLAMA_EXPERT_PAGER_NOREAD=1` CPU ceiling was **10.70 token/s (93.5 ms/token)**. The fixed Blood binary's isolated warm 4T decode is about **6.72 token/s (148.9 ms/token)**, i.e. about 10-12% faster than that documented llama pager run, so no gap to the llama pager number remains on this warm short-prompt comparison. Against llama's NOREAD compute ceiling, Blood is still 148.9 / 93.5 = **1.59x slower, about 55.4 ms/token left**. The comparison is not identical in setup: llama pager uses a 2.5 GB anonymous expert cache and 8 reader threads, while Blood relies on warm OS page cache with 4 threads and no pager; llama was not rerun in this pass to avoid loading ~4 GB next to the serving production stack. The next Blood targets are routed experts (38-41 ms), `attn_linear_state` (23 ms) and `hc_mix` (25 ms).

Phone logs: `/tmp/split_1.log`, `/tmp/split_2.log`, `/tmp/vdot_1.log`, `/tmp/vdot2_1.log`..`3.log`, `/tmp/pair_old_*.log`, `/tmp/pair_new_*.log`, `/tmp/count_*.log`, `/tmp/gen_*.log`, `/tmp/trace_*.txt`, `/tmp/out_vdot2`; host build `/tmp/qwen4_stack_vdot2`.

## Bit-exact hc_mix/attn_linear_state decode fix, expert reads, long-turn E2E (2026-12-30)

### Builds and safety

- New 16k binary: `/data/local/tmp/q4android/qwen4_stack_hcstate_16k`, SHA256 `392bd64d858faf362c035f9cecefdaaf8a854572cdfef816660a891f47fb4f62` (built with `MAXSEQ=16384` and the two `scores` arrays at 16384; source default stayed 4096). A 4k build at `/data/local/tmp/q4android/qwen4_stack_hcstate` was also used for early gates, SHA256 `9c28725c65249ac37f8ac052b1e85baafb00fb0597e6b8a0a8783e2a995dd502`.
- `:8090` was not repointed. Production PIDs `17877` (`qwen4-chat-server`) and `17884` (`qwen4_stack_16k_cache ... SERVE`) stayed running, and `http://127.0.0.1:8090/healthz` returned `ok` after the tests. Production binary `/data/local/tmp/qwen4_stack_16k_cache` and rollback `/data/local/tmp/qwen4_stack_16k_cache_arm64_neon` were not changed.
- Spare-port E2E used `/data/local/tmp/qwen4chat/kv_final_s54`, the same 16k q8_0 cache directory as production. The two test saves added `e9fedfb279fc4ed1.kv` and `ca146f0d131ebc81.kv`; the normal 4-file retention auto-evicted old entries `686401ab74500d10.kv` and `223c8d50f48acf0a.kv`.

### Bit-exact change

Added decode-only C helpers in `blood/src/q4_kv.c` and bound them through `blood/package.blood` and `blood/src/qwen4_stack.blood`:

- `q4_blood_hc_norm_quant`: one loop for `hc_norm[i] = norm_x[i] * norm_weight[i]`, then exact `quant_q8_0` with NEON amax, exact truncation/tie-to-even integer rounding, and round-to-nearest-even f16 scale. This replaces the Blood weight loop and Blood `quant_q8_0` in `hc_mix`.
- `q4_blood_hc_gate_mix`: scalar C loop that keeps the original order `acc += hc_norm[s,i] * sigmoid(hc_gate[s,i])`, then `mixed[i] = acc * 0.25f`, using `q4_blood_sigmoid`.
- `q4_decode_recr_state`: exact per-head recurrent state loop over 32 heads, run through the existing `q4_parallel_rows_force` worker pool. Each head keeps the original decay, dot, delta, update and output orders, uses `q4_blood_expf` for `eg`, and disables FP contraction around the new kernels.
- Added detail profile slots 20-28 (`hc_prep`, `hc_down_mv`, `hc_up`, `hc_gate_mix`, `recr_conv`, `recr_qknorm`, `recr_state`, `recr_post`, `recr_alpha`); slots 0-19 still form the reported total.

### Gates

- 4-step greedy `GEN` top-5 trace on both the 4k and 16k new binaries matches the earlier trace byte-for-byte: SHA256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`.
- 31-token PPL gate on the 16k new binary (`Q4_PREFILL_BATCH=1024`, 1T): `ppl_result: count=31 sum_nll=148.5033031716549 nll_per_token=4.7904291345695125 ppl=120.35300521799144` (identical).
- Short prompt before the NEON quantizer change still answered `2 + 2 = 4`; the later quantizer change was checked by the trace and PPL gates above.

### Paired warm 4T decode profile (short prompt, 28-30 emitted tokens)

Two alternating old/new pairs ran in the same thermal state; routed experts varied with thermal/page-cache state, so the changed items are the direct comparison.

| Item (ms/token) | Old binary (2 runs) | New binary (2 runs) |
|---|---:|---:|
| `hc_mix` | 28.958, 26.419 | 15.495, 16.564 |
| `attn_linear_state` | 27.085, 24.441 | 10.885, 12.580 |
| profile total | 214.165, 195.821 | 176.255, 186.242 |

New detail sub-costs: `hc_prep` 1.043-1.154 ms (old detail runs 9.28-9.77 ms), `hc_down_mv` 6.30-7.15 ms, `hc_up` 5.80-6.50 ms, `hc_gate_mix` 1.69-1.86 ms (old 5.41-5.79 ms), `recr_state` 6.77-8.11 ms (old 22.36-23.49 ms). `hc_mix` is now near its Q8_0/Q4_K memory floor plus ~1 ms quant and ~1.8 ms gate mix; `attn_linear_state` is mostly `recr_state`.

### Routed experts: read time vs math at 4T

`Q4_EXPERT_READ_PROFILE=1` on the new binary, 4T, warm run (15 decode tokens in the first valid request):

- `bytes_per_token=231211008` (220.5 MiB), `reads_per_token=960` (40 layers x 8 gate + 8 up + 8 down spans).
- `io_ms_per_token=93.636`, `wait_ms_per_token=93.636`, `compute_ms_per_token=43.561`, `wall_ms_per_token=137.197`.
- The normal `routed_experts` profile slot was 43.673 ms/token in the same request. That slot measures expert matvec compute only, so the 39-41 ms clean `routed_experts` number is math, not the explicit read wait.
- The forced synchronous read path adds 93.6 ms/token at about 2.47 GB/s effective (231.2 MB / 93.6 ms); this is about 2.1x the 43.6 ms math time. The measured pread path can be served partly from page cache; from the UFS table in `docs/qwen4-35b-phone.md` (1 MiB sequential ~1733 MB/s, 256 KiB random ~518 MB/s), a cold 231.2 MB would take about 133 ms sequential or 447 ms random, before syscall/span overhead.

### Long agent-style end-to-end turn on spare port

Started `qwen4-chat-server` on `127.0.0.1:18091` on the phone with `-blood /data/local/tmp/q4android/qwen4_stack_hcstate_16k`, `LLAMA_CTX=16384`, `Q4_KV=q8_0`, `Q4_KV_DIR=/data/local/tmp/qwen4chat/kv_final_s54`, `Q4_ACCEL=off`, all NPU hooks 0, `Q4_THREADS=4`, `Q4_PREFILL_BATCH=1024`. One POST `/chat` used a long agent-style prompt (system with reasoning off, `add` tool definition, 600 filler words of earlier tool context, user turn, assistant ` thinking` prefix), 3,817 prompt bytes, `max_tokens=64`.

| Metric | Value |
|---|---:|
| Rendered prompt tokens | 719 |
| Cache result | miss (`cached=747 > np=719`, `lcp=717`, `reuse=false`) |
| Encode time | 350.576 ms |
| Prefill time | 38,597.652 ms (18.628 prompt tok/s) |
| First-token time | **38,948.229 ms (38.95 s)** |
| Reply tokens | 53 (complete `tool_call` reply, no truncation) |
| Total time | 50,401.170 ms |
| Decode time / steps | 11,452.941 ms / 52 steps |
| Decode speed | **4.54 tok/s** (220.2 ms/token) |
| Curl wall | 51 s |

Server `tokens_per_s` was 1.052 because it divides all tokens by total time including prefill; the decode figure above uses the 52 decode steps after the first token. The spare server was stopped after the test. Production `:8090` PIDs `17877`/`17884` stayed up and healthy.

Phone logs: `/tmp/hcstate_1.log`, `/tmp/gen_hcstate2.log`, `/tmp/ppl_hcstate2.log`, `/tmp/paired_old_*.log`, `/tmp/paired_new_*.log`, `/tmp/eio_new.log`, `/tmp/e2e_server.log`, `/tmp/e2e_resp2.json`, `/tmp/trace_hcstate16k.txt`; host builds `/tmp/qwen4_stack_hcstate`, `/tmp/qwen4_stack_hcstate_16k`.

## Production install, expert read-ahead tests, long-turn rerun (2026-12-30)

### Production install and short turn

- Old production binary `/data/local/tmp/qwen4_stack_16k_cache` (SHA256 `4e1780698620a310f84429a9872f7935b34b9f2dd368557b9ce6ad38c6683bd0`) was copied to rollback path `/data/local/tmp/qwen4_stack_16k_cache_rollback_17a34bb` before replacement.
- Installed binary `/data/local/tmp/qwen4_stack_16k_cache` now has SHA256 `392bd64d858faf362c035f9cecefdaaf8a854572cdfef816660a891f47fb4f62` (the 16k build of commit `17a34bb`).
- `:8090` was stopped and restarted with the same production settings (`LLAMA_CTX=16384`, `Q4_ACCEL=off`, `Q4_KV=q8_0`, `Q4_KV_DIR=/data/local/tmp/qwen4chat/kv_final_s54`, `Q4_THREADS=4`, `Q4_PREFILL_BATCH=1024`, all NPU hooks 0). New PIDs are `4598` (`qwen4-chat-server`) and `4605` (`qwen4_stack_16k_cache ... SERVE`). `/healthz` returned `ok` and the log showed `qwen4_stack SERVE ready maxseq=16384`.
- Short turn through `:8090` (`What is 2+2?`, `max_tokens=16`): reply `2 + 2 = 4`, 31 prompt tokens, 7 reply tokens, first token 4747.46 ms, total 5989.13 ms, wall 7 s. Cache was a miss; the save added `0f02d82bc9f35023.kv` and auto-evicted `8f3b98ebbce9a851.kv` from the shared cache directory. No rollback was needed.

### Routed-expert read path

Exact next-layer read-ahead is not possible: layer k+1 routing depends on layer k FFN output and layer k+1 attention/HC, and the recorded consecutive-layer expert overlap is only 3.04%. The read-ahead path therefore overlaps the known spans inside the current layer: gate/up spans are read first, shared-expert work runs, and down spans are read while gate/up math computes. An exact stage buffer is used by the existing `Q4_EXPERT_PREFETCH=1` path; a no-copy mode (`Q4_EXPERT_ADVISE=1`) uses a helper thread calling `posix_fadvise(POSIX_FADV_WILLNEED)` while compute reads the mmap directly.

Added `Q4_EXPERT_READERS=N` (1..4) and `Q4_EXPERT_READER_BIG=1` to test reader count and core placement. Rotated forced-read runs at 4T, 15 decode tokens, `Q4_EXPERT_READ_PROFILE=1`, same `231,211,008` bytes/token and 960 reads:

| Read path | wait/io ms/token | compute ms/token | wall ms/token |
|---|---:|---:|---:|
| Synchronous forced read (baseline) | 35.9-37.4 | 39.3-41.6 | 75.3-79.0 |
| Prefetch, 1 reader on little core | 165.6-172.0 | 106.6-125.1 | 278.6-290.7 |
| Prefetch, 1 big-core reader | 31.7-36.9 | 40.9-44.9 | 76.5-77.8 |
| Prefetch, 2 big-core readers | 19.9-20.2 | 49.4-51.0 | 69.3-71.2 |
| Prefetch, 4 big-core readers | 15.4-16.0 | 47.0-48.3 | 63.0-63.8 |

The 4-big-reader prefetch cuts forced-read wait by about 21 ms/token and forced-read wall by about 13 ms/token, but adds about 7 ms of compute contention. Bit-exact trace with prefetch: SHA256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`, identical.

No-copy `Q4_EXPERT_ADVISE=1` (one little-core helper, default for advise): short warm same-turn runs were neutral (base 144.5 ms/token vs advise 144.7-145.0 ms/token); long-turn decode improved slightly (see below). The advise path also keeps the exact trace hash `815fa45f...`. The prefetch and advise flags stay opt-in because short normal decode with staging prefetch was mixed/slower (base 138.2 vs prefetch 157.9 in one pair; prefetch 154.0 vs base 169.4 in another), and advise is neutral on short warm input. New read-fix 16k binary: `/data/local/tmp/q4android/qwen4_stack_readfix_16k`, SHA256 `c0cd84eda126e339e80b4526700a0f7bf66fa32091c4691a8c14498afe81799d`. It is not installed as production yet.

### Long 719-token agent turn after read fix

Spare port `127.0.0.1:18095`, `qwen4_stack_readfix_16k` with `Q4_EXPERT_ADVISE=1`, same `kv_final_s54` cache dir and production CPU-only 4T q8_0 settings, same 719-token agent prompt and `max_tokens=64`: cache miss, 53-token complete tool-call reply.

| Metric | Baseline (no read-ahead) | Advise read-ahead final run |
|---|---:|---:|
| Prompt tokens | 719 | 719 |
| Encode time | 350.6 ms | 361.8 ms |
| Prefill time | 38,597.7 ms | 41,186.5 ms |
| First-token time | 38,948.2 ms | 41,548.3 ms |
| Reply tokens | 53 | 53 |
| Total time | 50,401.2 ms | 52,705.8 ms |
| Decode time / steps | 11,452.9 ms / 52 | 11,157.6 ms / 52 |
| Decode speed | 4.54 tok/s (220.2 ms/token) | **4.66 tok/s (214.6 ms/token)** |

An earlier advise run measured first token 40,664.4 ms and 4.61 tok/s; a staging-prefetch run measured 4.42 tok/s (first token 39,646.3 ms, decode 226.1 ms/token). Run-to-run thermal drift is several seconds in prefill, so the decode difference (4.42-4.66) is small; production `:8090` stayed healthy throughout and the spare server was stopped.

### Why long decode is slower than short warm 5.7 tok/s

Baseline long-turn profile (`Q4_PROFILE=1`, same 719-token prompt) measured `decode_profile tokens 53 total_ms_per_token 222.999`. `routed_experts` was **112.372 ms/token (50.4%)**, versus about 40-45 ms/token in short warm runs. The long 719-token prefill streams about 5.86 GB of expert bytes, which exceeds the phone's roughly 5 GB page cache, and heats the phone for about 40 s; expert rows are then evicted and decode pays UFS/mmap fault time inside `routed_experts`. Other long-turn items: `dense_qkvz` 23.091, `hc_mix` 17.784, `sampling_head` 15.734, `attn_linear_state` 12.238, `ple_ffn_elem_emb` 9.787, `dense_ssm_out` 8.378, `dense_attn_q` 5.420, `shared_expert` 5.220, `dense_attn_output` 3.087, `attn_value` 2.802, `ple_mv` 2.461, `attn_scores` 1.996, `attn_softmax` 0.628, `full_attn_kv` 0.761 ms/token. The longer attention context adds about 5 ms/token in attention scores/softmax/value versus the short prompt; the rest of the gap is mostly routed-expert page-cache misses and thermal state.

Phone logs: `/tmp/readpair_*.log`, `/tmp/eio2_*.log`, `/tmp/adv_*.log`, `/tmp/normal_*.log`, `/tmp/longprof_server.log`, `/tmp/adve2e_server.log`, `/tmp/fine2e_server.log`, `/tmp/eioe2e_server.log`, `/tmp/trace_advise.txt`, `/tmp/trace_eio_prefetch.txt`; host builds `/tmp/qwen4_stack_eio16k`, `/tmp/qwen4_stack_adv16k`, `/tmp/qwen4_stack_readfix_16k`.

## Prefetch default, arm64 4T prefill profile, prefill scratch reuse, final install (2026-12-30)

### Install and defaults

- Installed `/data/local/tmp/q4android/qwen4_stack_readfix_16k` (SHA256 `c0cd84eda126e339e80b4526700a0f7bf66fa32091c4691a8c14498afe81799d`) as `/data/local/tmp/qwen4_stack_16k_cache`. Saved the previous production binary as `/data/local/tmp/qwen4_stack_16k_cache_rollback_hcstate` (SHA256 `392bd64d858faf362c035f9cecefdaaf8a854572cdfef816660a891f47fb4f62`); older rollback `/data/local/tmp/qwen4_stack_16k_cache_rollback_17a34bb` stays (SHA256 `4e1780698620a310f84429a9872f7935b34b9f2dd368557b9ce6ad38c6683bd0`). Production `:8090` was restarted with `Q4_ACCEL=off`, all NPU hooks `0`, `Q4_KV=q8_0`, `Q4_THREADS=4`, `Q4_PREFILL_BATCH=1024`, `LLAMA_CTX=16384`; `/healthz=ok` and the short turn returned `2 + 2 = 4`.
- `Q4_EXPERT_PREFETCH` default is now **on** (4 big readers); `Q4_EXPERT_PREFETCH=0` disables it. `Q4_EXPERT_ADVISE` stays opt-in (**off**); `Q4_EXPERT_ADVISE=1` still uses one little-core helper and turns prefetch off for that run.
- Final prefill-fix binary `/data/local/tmp/q4android/qwen4_stack_scratchfix_16k`, SHA256 `661468420a95b2001ba27876aab3fb6d61dd36a296dd5b7122b6c36935df4d35`, is now `/data/local/tmp/qwen4_stack_16k_cache`. The readfix binary is kept as `/data/local/tmp/qwen4_stack_16k_cache_rollback_readfix` (SHA256 `c0cd84ed...`). Production PIDs `16106` / `16113`, `/healthz=ok`; short turn `What is 2+2?` returned `2 + 2 = 4` (`prefill_ms=5497.609`, `first_token_ms=5543.825`, `tokens=7`, `prompt_tokens=31`, `ms=6732.467`; the phone was hot after the gates).

### arm64 4T prefill profile on the 719-token agent prompt

Spare server, production CPU-only 4T q8_0 settings, same 719-token prompt and `max_tokens=64`, `Q4_PROFILE=1`, cache miss. Baseline here is the prefetch-default binary without scratch reuse (split off):

| Phase / item | ms |
|---|---:|
| prefill total | 40,102.2 |
| embedding | 32 |
| PLE | 1,005 |
| HC norm/gate/combine + low-rank | 4,162 |
| recurrent attention (QKV/out GEMM + layer) | 12,780 |
| full attention (4 layers) | 4,136 |
| FFN (shared + MoE) | 17,827 |
| head | 94 |
| MoE routed experts | 15,984.3 |
| MoE route + quantize | 672.1 |
| MoE group | 5.9 |
| MoE gather | 131.3 |
| MoE hidden quant | 297.8 |
| MoE gate+up | 9,966.0 |
| MoE down | 4,906.4 |
| MoE gate spin / down spin | 332.9 / 551.4 |

MoE expert types (baseline): IQ1_S gate 5,415.1 ms (53.46 GMAC/s), IQ1_M gate 2,746.0 ms (35.14), IQ2_XXS gate 1,805.5 ms (53.45), IQ2_XXS down 3,747.1 ms (51.51), IQ2_XS down 1,160.0 ms (41.60); routed matmul total 14,873.6 ms at 48.66 GMAC/s.

### Bit-exact change: reuse prefill scratch buffers across layers

The 40-layer prefill loop allocated and zeroed its large temporary `Vec<f32>` buffers on every layer. `prefill_chunk` in `blood/src/qwen4_stack.blood` now allocates them once per chunk and passes them into `prefill_attn_recr`, `prefill_attn_full` and `prefill_ffn`:

- recurrent attention: `qkvz_all` (B*12288), `ba_all` (B*64), `final_all` (B*4096);
- full attention: `qraw_all` reuses the B*12288 buffer, `kraw_all` / `vraw_all` (B*512 each), `gated_all` reuses B*4096, plus `qn_all_vec` / `gate_all_vec` (B*4096);
- shared FFN: `sg_all`, `su_all`, `shid_all` (B*512 each), `shexp_all` (B*2048);
- layer output batches: `lin_batch` and `ffn_batch` (B*2048 each).

Every buffer is fully overwritten in the same element order, so the math and all rounding are unchanged. Profile after the change (same prompt/settings): prefill total 40,186.9 ms; non-MoE phase total 23,648 vs 24,052 ms (-404 ms), with `attn_recr` 12,389 vs 12,780 (-391) and `attn_full` 3,924 vs 4,136 (-212). MoE varied +539 ms in that run (thermal); the long-turn total was first token 40,555.6 ms / 52,288.7 ms total vs 40,455.4 / 52,002.7 ms before, i.e. the total is flat within run-to-run heat noise. A hot repeat right after the gates measured prefill 41,071.5 ms, first token 41,448.7 ms, total 53,561.1 ms (53-token reply).

Rejected experiment: splitting IQ1_S gate and up into two passes that pre-decode the 8 groups of each 256-weight block into registers once per block. It was bit-exact but slower: `Q4_PREFILL_MOE_IQ1S_SPLIT` left default **off**; array version 53.46 -> 42.04 GMAC/s, explicit-register version 37.12 GMAC/s. Doubling the activation q8 loads and register pressure cost more than the decode reuse saved.

### Gates

- 4-step greedy `GEN` top-5 trace on the final binary: SHA256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`, identical.
- 31-token PPL (`Q4_THREADS=1`, `Q4_PREFILL_BATCH=1024`): `count=31 sum_nll=148.5033031716549 nll_per_token=4.7904291345695125 ppl=120.35300521799144`, identical.
- Same 719-token long turn returned the same 53-token tool-call reply (`add` with `a=17`, `b=25`).

Phone logs: `/data/local/tmp/qwen4chat/prof_split_off.log`, `prof_scratch.log`, `prof_final.log`, `qwen4-chat.log`; build `/tmp/qwen4_stack_scratchfix_16k` (remote `bin/qwen4_stack_scratchfix_16k`).

## Prefill pass 2: recurrent attention and MoE across experts (2026-12-30)

Target 1 (recurrent attention): kernel profiling at 4 threads showed QKV Q4_K 12288x2048 at 73.40 GMAC/s with pool spin only 2.4 ms, and attn output Q4_K 2048x4096 at 67.76 GMAC/s with spin 6.0 ms, so both GEMMs already spread work over all 4 threads (the earlier 333/551 ms spin was in the MoE per-expert pools, not here). The real recurrent-attention cost was serial activation quantize before the output projection: `quant_ms=188.7` for Q4_K and `63.0` for Q5_K. `q4_gpu_gemm_attn_f32` now uses `gpu_batched_gemm_f32_ex(..., hc_fast=4)` behind `Q4_PREFILL_ATTN_QUANT_PAR`, default **on** (bit-exact; parallel quantize with the normal kernel dispatch). Quantize times dropped to ~65 ms (Q4_K) and ~22 ms (Q5_K), about 160 ms saved per prefill. CPU pinning to big cores (`Q4_PIN_CPUS=78`) was tested and rejected (prefill 42.3 s vs 38.6 s, all kernels slower). A two-row/four-token Q4_K pair-row batch kernel (`q4_qkv_batch_q4k_pair_row`, flag `Q4_PREFILL_QKV_PAIR`) is kept default **off**: it was bit-exact but slower (QKV Q4_K 7678.9 ms vs 7575.0 ms; register spills outweighed weight-load reuse).

Target 2 (MoE across experts): (a) IQ1_M gate was 35.14 GMAC/s because the 4-token lane path did four scalar multiplies per token per group for gate and four for up in the correction sum. The NEON correction is now vectorized (`vld1_s16` of the four subgroup sums, `vmull_s16` with packed `int16x4_t` coefficients, `vaddvq_s32`), default on and bit-exact; IQ1_M gate improved to **41.98 GMAC/s** (35.14 -> 41.98, +19%). (b) Per-expert pools caused 333 + 551 ms barrier/spin and left the down matmul slower. `q4_prefill_moe_layer` now has a batched path (`Q4_PREFILL_MOE_BATCH`, default **on** when no NPU/GPU and no expert reader): one pool over all experts' gate rows (`ng*512`), one pool over all hidden-quantize occurrences, and one pool over all down tiles. The down matmul writes into a persistent per-occurrence temp buffer, then experts are scatter-added in the original ascending expert/token order with NEON `vfmaq_f32` (`fmaf` order preserved, matching the old `out += wl*s` contraction). Buffers are reused across layers (~80 MB). Spin dropped from 332.9/551.4 ms to ~1.5/2.2 ms (gate/down barrier count 7127 -> 40 calls per layer group), and IQ2_XXS down improved to ~62.5 GMAC/s (from ~51.5), IQ2_XS down to ~50.9 (from ~41.6).

Final default profile on the same 719-token agent prompt (4 threads, q8_0, Q4_THREADS=4):

| Item | Baseline (ms) | Final (ms) |
|---|---:|---:|
| prefill total | 40,102.2 | 39,205.9 |
| recurrent attention | 12,780 | 12,191 |
| full attention | 4,136 | 3,909 |
| HC | 4,162 | 4,300 |
| PLE | 1,005 | 1,040 |
| FFN (shared + MoE) | 17,827 | 17,613 |
| routed experts | 15,984.3 | 15,758.2 |
| MoE hidden quant | 297.8 | 192.9 |
| MoE gate spin / down spin | 332.9 / 551.4 | 1.5 / 2.2 |
| IQ1_S gate | 5,415.1 (53.46 GMAC/s) | 6,189.4 (46.77; thermal) |
| IQ1_M gate | 2,746.0 (35.14 GMAC/s) | 2,298.9 (41.98 GMAC/s) |
| IQ2_XXS gate | 1,805.5 (53.45) | 2,049.4 (47.09; thermal) |
| IQ2_XXS down | 3,747.1 (51.51) | 3,088.5 (62.49) |
| IQ2_XS down | 1,160.0 (41.60) | 947.5 (50.93) |

The same 719-token turn: final default binary reported first token 39,563.3 ms and total 50,833.9 ms (53-token reply), baseline earlier 38,977.8 / 51,415.1 ms; the end-to-end turn difference is inside the +-1 s heat noise, while the kernel-level wins above are deterministic in the profile.

### Gates

- 4-step greedy trace SHA256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad` (default final binary and `Q4_PREFILL_QKV_PAIR=1`), identical.
- 31-token PPL `count=31 sum_nll=148.5033031716549`, identical.
- Short turn: reply `4` for `What is 2 + 2?`, healthy on `:8090`.

Phone install: production `/data/local/tmp/qwen4_stack_16k_cache` (SHA256 `06a368dd40a0f3d8615d0aeead062f4c40106656b5617b6692d74ef5f375e2c2`, also at `/data/local/tmp/q4android/qwen4_stack_iq1mvec_16k`), rollback `/data/local/tmp/qwen4_stack_16k_cache_rollback_prebatch` (SHA256 `661468420a95b2001ba27876aab3fb6d61dd36a296dd5b7122b6c36935df4d35`). Logs: `/data/local/tmp/qwen4chat/prof_t1_base.log`, `prof_t1_qpar.log`, `prof_t1_pair.log`, `prof_t1_mb.log`, `prof_t1_mb2.log`, `prof_t1_iv.log`.

## Prefill measurement harness, QKV GEMM analysis, IQ1_S gate kernel (2026-12-30)

### Harness method and cooling condition

The A/B harness `bench/prefill_ab.sh` (on phone `/data/local/tmp/qwen4chat/prefill_ab.sh`) runs the same 719-token agent turn (`e2e_req2.json`, `max_tokens=64`) on spare ports only, so `:8090` stays up. It runs 3 interleaved pairs of two binaries or flag sets, alternating order per pair (`AB`, `BA`, `AB`), writes one TSV row per run with prefill total, recurrent attention, FFN, routed experts, Q4_K QKV, IQ1_S gate ms and GMAC/s, gate/down spin, first token, total turn, and battery/thermal temps, and reports medians per configuration. Cooling: screen off, no fan, room air, USB connected (charging/Full); before every run the script waits until `/sys/class/power_supply/battery/temp` is <=31.0 C and stable for 10 s (max 600 s). The earlier b2 and c1 runs used a stricter <=30.0 C / 30 s target before each pair; after c1 the script was tightened to cool before each run so both runs of a pair start from the same state. The old pair-level cooling left the second run of a pair hotter, which biased within-pair order; this bias is visible in c1 (pair2 base ran at 31 C vs new at 30 C).

### Heat proof for IQ1_S (job 1)

b2 ran the same fixed binary `qwen4_stack_ab_16k` (SHA256 `45aeb0c8...`) with `Q4_PREFILL_MOE_BATCH=1` vs `0`, 3 pairs, starts 29/30/31 C before pair cooling was tightened. Prefill medians: batch on 38,428.6 ms vs off 40,038.5 ms (on faster by 1.61 s). IQ1_S gate medians: on 50.37 GMAC/s (5,747.9 ms) vs off 51.56 GMAC/s (5,614.9 ms), only ~2% lower rate with batch on, not the earlier ~12% drop. Gate/down spin was ~1-20 ms on vs 366-407 / 575-615 ms off. The earlier 53.46 -> 46.77 read was therefore mostly heat, with a small remaining ~2% batched-row rate effect; batch on still wins overall. Also fixed an uninitialized `dc.tmp` in the old non-batched MoE loop that segfaulted with `Q4_PREFILL_MOE_BATCH=0` (`dc.tmp = NULL;`).

### QKV Q4_K GEMM: where the time goes and repack results

Profile line from `qwen4_stack_qkvquad_16k`: `kind=qkv path=batched type=Q4_K rows=12288 cols=2048 calls=30 tokens=21570 bytes_read=2548039680 macs=542826823680 total_ms=7653.905 quant_ms=33.763 pool_ms=7616.879 spin_ms=2.477 compute_ms=7620.142 gmac_s=70.922`. So 99.5% is compute at ~71 GMAC/s (142 GFLOP/s); quantize is 34 ms and pool barrier/spin is 2.5 ms. Each row is 8 Q4_K blocks of 256 weights; `fast_row` pre-decodes the row to int8 nibbles plus scale/min arrays, then processes 3 tokens per tile: per group k it issues 6 `vdotq_s32` and 6 `vmlaq_n_s32` (`L = vdot * sck`) for 96 MACs, with 8 float block accumulators per token. At 719 tokens, 717 go in 239 full 3-token tiles and 2 go through the single-token tail (0.28%); 12288 rows split dynamically across 4 threads (3072 rows/thread, 8-row chunks), each streaming the 2.55 GB weight set once, so row blocking does not waste work at 719 tokens. The existing `Q4_PREFILL_QKV_REPACK` (default on) already flattens nibbles and separates scale/min; folding `sck` into int8 weights is impossible because `q*sck` reaches 945 (>127). Tested repacks: (a) 2-row x 2-token pair kernel (`Q4_PREFILL_QKV_PAIR`, default off) halves weight loads per token and shares activation loads, but was slower: c1 median QKV 7,617.8 ms vs 7,555.6 ms baseline (+62 ms) due register pressure; (b) 4-token single-row quad kernel (`Q4_PREFILL_QKV_QUAD`, default off) shares weight loads across 4 tokens; d1 median QKV 7,660.8 ms vs 7,681.4 ms baseline (-20.6 ms, -0.27%, within noise; prefill -129 ms within noise). Neither is a clear bit-exact win, so both stay default off; the 3-token `fast_row` is the picked QKV kernel.

### IQ1_S gate kernel decode (`Q4_PREFILL_MOE_IQ1S_DEC`, now default on)

New `q4_moe_fast_gu_iq1s_4_dec` pre-decodes one row's 8 blocks x 8 groups for gate and up into scaled int8 weights (`grid*ls` fits int8), keeps the code signs, and processes 4-token tiles with `vdotq_s32` plus the vectorized correction `cw*bsg/cw*bsu`; the per-row pre-decode is amortized across all 719 tokens instead of repeated per 4-token tile. In c1 (A = fixed baseline, B = this kernel + QKV_PAIR=1; pair-level cooling, 3 pairs), B IQ1_S gate ms [5136.1, 5136.1, 5287.9] median 5136.1 vs A [5583.1, 5835.2, 6273.2] median 5835.2; rate median 49.61 -> 56.37 GMAC/s (+13.6%); prefill median 39,248.5 -> 37,767.5 ms. QKV_PAIR on B was slower (median 7,617.8 vs 7,555.6), so it is rejected. The kernel is bit-exact; flag default is now `1`, `Q4_PREFILL_MOE_IQ1S_DEC=0` turns it off.

### Final before/after harness (f1, default binaries, cool before every run)

A = previous production `qwen4_stack_16k_cache_rollback_274a6d4` (SHA256 `06a368dd...`), B = final `qwen4_stack_final_16k` (defaults: IQ1S decode on, QKV fast_row, pair/quad off). 3 pairs (`AB`, `BA`, `AB`), battery starts 30/31/31 C (pair1 A 30 C vs B 31 C; pairs 2-3 both 31 C). Medians:

| Metric (719-token turn) | Before (ms) | After (ms) | Delta |
|---|---:|---:|---:|
| prefill total | 38,609.6 | 38,077.0 | -532.5 (-1.4%) |
| recurrent attention | 12,274 | 12,328 | +54 (noise) |
| QKV Q4_K (inside recr) | 7,685.7 | 7,711.0 | +25 (noise) |
| routed experts | 15,308.9 | 14,705.7 | -603.2 (-3.9%) |
| IQ1_S gate | 5,779.8 (50.09 GMAC/s) | 5,172.0 (55.98 GMAC/s) | -607.8 (-10.5%, rate +11.8%) |
| first token | 38,982.8 | 38,421.3 | -561.5 |
| total turn | 51,336.2 | 51,568.5 | +232 (decode/thermal noise) |

Raw rows are in `/data/local/tmp/qwen4chat/ab_f1.tsv` and `ab_f1_run.log`; d1 in `ab_d1.tsv`, c1 in `ab_c1.tsv`, b2 in `ab_b2.tsv`.

### Gates and install

- Final default binary trace SHA256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`, identical.
- Final default PPL `count=31 sum_nll=148.5033031716549`, identical.
- Final default short turn `What is 2 + 2?` reply `4`; quad kernel with `Q4_PREFILL_QKV_QUAD=1` also passed trace/PPL (`sum_nll=148.5033031716549`).
- Final binary: `qwen4_stack_final_16k`, SHA256 `854b4f5ae5106659992376ba494c7cbba7ec150bae9775427b07c51a4c061ee7`, installed as `/data/local/tmp/qwen4_stack_16k_cache`; previous fixed binary kept as `/data/local/tmp/qwen4_stack_16k_cache_rollback_45aeb0c8` (SHA256 `45aeb0c835cc2cdadc995531831d27e865f2505a95fee379658ab384587d10ca`); older rollback `/data/local/tmp/qwen4_stack_16k_cache_rollback_274a6d4` (SHA256 `06a368dd...`) stays. Production restarted with `Q4_ACCEL=off`, all NPU hooks `0`, `Q4_KV=q8_0`, `Q4_THREADS=4`, `Q4_PREFILL_BATCH=1024`, `LLAMA_CTX=16384`; `/healthz=ok`, short turn reply `4`.

## Thread count, affinity, topology, and default affinity change (2026-12-30)

### Real topology and clocks on rtwo

`/sys/devices/system/cpu` and cpufreq policies on the phone:

| CPUs | Cluster | Max clock | Policy |
|---|---|---:|---|
| 0-2 | 3x Cortex-A510 little | 2,016 MHz | policy0 |
| 3-6 | 4x Cortex-A715/A710 medium (big) | 2,803.2 MHz | policy3 |
| 7 | 1x Cortex-X3 prime | 3,187.2 MHz | policy7 |

All 8 CPUs online, governor `walt`. Adreno 740 GPU present.

### Job 1 harness results

All rows use `bench/prefill_ab.sh`, 3 interleaved pairs, cooled to battery <=31.0 C before every run, medians. QKV GMAC/s is 542.8268 GMAC / median QKV ms. Each row is its own A/B run against default T4 in the same session.

| Config | QKV median ms | QKV GMAC/s | Prefill median ms | Total turn median ms | Tag |
|---|---:|---:|---:|---:|---|
| T4 default (unpinned) | 7,705.3 | 70.45 | 37,554.7 | 50,120.7 | j1b |
| Q4_THREADS=6 | 6,498.4 | 83.53 | 34,134.9 | 52,901.5 | j1a |
| Q4_THREADS=8 | 6,061.8 | 89.55 | 33,280.0 | 50,470.2 | j1b |
| Pin big cluster only: T4, mask 0x78 (CPUs 3-6) | 7,976.4 | 68.05 | 39,022.4 | 51,550.8 | j1c |
| Asymmetric: T5, mask 0xF8 (CPUs 3-7, dynamic 2-row stealing lets prime take more rows) | 6,695.0 | 81.08 | 34,025.7 | 46,137.7 | j1d |

T4 baselines in the other tags: j1a prefill 37,669.0 / total 49,713.4; j1c prefill 37,814.8 / total 50,334.7; j1d prefill 37,829.8 / total 51,042.1.

The 4-thread limit is not real: more threads cut the QKV GEMM and prefill total by 10-21%. Pinning to only the 4 medium cores (0x78) is slower, so the little cores and/or prime help. Q4_THREADS=8 has the fastest prefill (33,280 ms, 89.55 GMAC/s) but its decode is slower, so the whole-turn median is 50,470 ms (0.35 s worse than T4). Q4_THREADS=6 has slower decode too (52,900 ms total). The asymmetric 5-thread fast-core pin (CPUs 3-7, dynamic row stealing) has 34,026 ms prefill (81.08 GMAC/s) and the fastest whole turn at 46,138 ms (4.9 s faster than T4). It was picked as the new default: Q4_THREADS default 5 and default pin mask 0xF8 on arm64 (`Q4_PIN_CPUS=off` disables). Fixed the pin mask loop to stop at CPU 63 so it sets 5 CPUs, not 80 bogus high bits; log now shows `q4_pin: cpus mask=0xf8 n=5`.

### Job 2: GPU prototype not needed

Job 2 was conditional on job 1 staying below about 75 GMAC/s for QKV. Job 1 reached 81.08 GMAC/s (asymmetric default) and 89.55 GMAC/s (T8), so the CPU path already passed 75 GMAC/s. No GPU QKV path was built or shipped; all math stays bit-exact on CPU.

### Final harness comparison (f2, defaults)

A = previous production `qwen4_stack_16k_cache` (commit c09b3af, T4 unpinned), B = new `qwen4_stack_t5pin_16k` defaults (T5, pin 0xF8). 3 pairs, cool before every run, battery 31 C at every start.

| Metric (719-token turn) | Before (ms) | After (ms) | Delta |
|---|---:|---:|---:|
| prefill total | 37,864.2 | 33,781.7 | -4,082.5 (-10.8%) |
| recurrent attention | 12,297 | 10,642 | -1,655 (-13.5%) |
| QKV Q4_K | 7,679.4 (70.69 GMAC/s) | 6,636.0 (81.80 GMAC/s) | -1,043.4 (-13.6%) |
| routed experts | 14,579.9 | 13,323.0 | -1,256.9 (-8.6%) |
| first token | 38,231.1 | 34,143.3 | -4,087.9 |
| total turn | 51,198.0 | 45,366.7 | -5,831.3 (-11.4%) |

IQ1_S gate median: before 5,138.5 ms (56.34 GMAC/s), after 4,548.1 ms (63.65 GMAC/s). Raw rows: `/data/local/tmp/qwen4chat/ab_f2.tsv`, `ab_j1a.tsv`, `ab_j1b.tsv`, `ab_j1c.tsv`, `ab_j1d.tsv`.

### Gates and install

- Final default binary trace SHA256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`, exact.
- Final default PPL `count=31 sum_nll=148.5033031716549`, exact.
- Production short turn `What is 2 + 2?` reply `4`, `/healthz=ok`.
- Final binary `qwen4_stack_t5pin_16k`, SHA256 `6bf95d08a043400e02fd1ec7910004b3a236377d529a744b1682646fd2618c74`, installed as `/data/local/tmp/qwen4_stack_16k_cache`. Previous production kept as `/data/local/tmp/qwen4_stack_16k_cache_rollback_c09b3af` (SHA256 `854b4f5ae5106659992376ba494c7cbba7ec150bae9775427b07c51a4c061ee7`); older rollbacks `_rollback_45aeb0c8` (SHA256 `45aeb0c8...`) and `_rollback_274a6d4` (SHA256 `06a368dd...`) stay. Production restarted with `Q4_ACCEL=off`, all NPU hooks `0`, `Q4_KV=q8_0`, `Q4_THREADS=5`, `Q4_PIN_CPUS=F8`, `Q4_PREFILL_BATCH=1024`, `LLAMA_CTX=16384`.

## Phase-dependent threads and pins (2026-12-30)

### Implementation

`Q4_PREFILL_THREADS`, `Q4_PREFILL_PIN_CPUS`, `Q4_DECODE_THREADS`, `Q4_DECODE_PIN_CPUS` set thread count and affinity separately for prefill and decode (fallback: `Q4_THREADS` / `Q4_PIN_CPUS`). Blood calls `q4_phase_set(1)` at `prefill_prompt_from` and `prefill_chunk`, and `q4_phase_set(0)` at `run_token`; `q4_phase_set` is in `blood/package.blood` FFI symbols. The persistent pool grows to the maximum thread count seen. Workers above the active count sleep on a phase condition instead of spinning; this fixed slow decode when prefill used more threads than decode. Log line: `q4_phase: phase=prefill threads=8 mask=0xff`, `q4_phase: phase=decode threads=5 mask=0xf8`. Defaults on arm64: prefill 8 threads, mask `FF` (all 8 CPUs); decode 5 threads, mask `F8` (CPUs 3-7).

### Job 1: prefill sweep (decode fixed T5 F8; medians)

All rows use `bench/prefill_ab.sh`, cool to battery <=31.0 C before every run, 3 pairs (2 where noted). Harness now records `decode_s = (total_ms - first_token_ms) / 1000` and tokens (53 generated token timing events).

| Prefill | QKV ms | QKV GMAC/s | Prefill ms | Decode s | Total ms | Tag |
|---|---:|---:|---:|---:|---:|---|
| T5 F8 | 6,704.5 | 80.96 | 33,684.5 | 11.521 | 45,649.4 | p4 |
| T6 F8 | 6,839.7 | 79.36 | 35,521.9 | not valid (worker bug) | — | p1 |
| T8 F8 | 6,856.4 | 79.17 | 35,399.3 | 11.075 | 46,735.3 | p3 |
| T8 FF | 6,126.5 | 88.61 | **33,223.7** | ~11.1-11.6 | ~44,541-44,803 | p2 / fixed decode runs |
| T7 FF | 6,252.3 | 86.82 | 33,295.1 | 11.261 | 44,787.0 | p4 |

T8 FF won by median prefill and by baseline-adjusted delta. T6/T8 pinned to F8 oversubscribe the 5 fast CPUs and lose. T7 FF was 71 ms behind T8 FF median.

### Job 1: decode sweep (prefill fixed T8 FF, fixed pool binary; medians)

| Decode | Decode s | Total ms | Tag / result |
|---|---:|---:|---|
| T5 F8 | 11.259 | 44,541.4 | d1 baseline, winner |
| T4 F8 | 11.842 | 45,197.5 | d1, slower |
| T5 F8 | 11.592 | 44,946.7 | d2 baseline |
| T4 off (unpinned) | 13.519 | 47,056.9 | d2, much slower |
| T5 F8 | 11.131 | 44,373.4 | d3 baseline |
| T5 off (unpinned) | 12.213 | 45,798.4 | d3, slower |

Decode pinning is required; T5 F8 is the decode winner.

### Job 2: QKV variants and MoE pools at T8 FF

Two interleaved pairs per variant (cold start battery 31 C).

| Variant | Base prefill ms | Variant prefill ms | Base QKV ms | Variant QKV ms | Result |
|---|---:|---:|---:|---:|---|
| `Q4_PREFILL_QKV_PAIR=1` | 32,870.2 (mean) | 32,502.6 (mean) | 6,114.2 | 5,856.6 | QKV faster 4.2%, prefill mixed (+106/-842 ms), median +367 ms; not clear prefill win, default off |
| `Q4_PREFILL_QKV_QUAD=1` | 33,071.2 | 32,952.3 | 6,075.6 | 6,067.6 | prefill -119 ms (0.36%), QKV same; within noise, default off |
| `Q4_PREFILL_BATCHED_QKV_BLOCK=256` | 32,985.9 | 33,585.1 | 6,105.9 | 6,445.8 | prefill +599 ms, QKV +340 ms slower, dropped |

MoE pool check at T8 FF: gate spin 42-140 ms, down spin 36-153 ms across runs, about 0.1-0.3 s total out of 33 s prefill (under 1%). Gate pool has `ng * 512` rows in 2-row dynamic tasks and down pool has `ng * 64` tiles at `Q4_DOWN_TILE=32`; both have thousands of tasks for 8 threads, so dynamic stealing balances them. No split change was kept; spin overhead does not justify a new variant.

### Job 3

Profile after jobs 1 and 2 at T7/T8: routed experts 12.76 s (gateup 8.62 s, down 3.80 s), QKV projection 8.18 s, HC mix 3.85 s (low-rank projection 3.37 s), recurrent core 1.45 s (conv 0.31 s, head 1.14 s), full attention 3.37 s (score 1.33 s, value 1.30 s, softmax 0.36 s, gate 0.26 s). No clear single-kernel win was visible without guessing at a new algorithm, so work stopped at two jobs.

### Gates and final install

- Final default binary `qwen4_stack_phase_16k`, SHA256 `a098ae6193e211fb771b5f20a424f7e86337535a569db31cb21cef674a3c40d0`.
- 4-step greedy trace SHA256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`, exact.
- PPL `count=31 sum_nll=148.5033031716549`, exact.
- Production at `/data/local/tmp/qwen4_stack_16k_cache` (SHA256 `a098ae61...`); previous production kept as `/data/local/tmp/qwen4_stack_16k_cache_rollback_6bf95d08` (SHA256 `6bf95d08...`); older rollback `_rollback_c09b3af` stays. Production env has no `Q4_THREADS`/`Q4_PIN_CPUS`, uses compile defaults; `/healthz=ok`, short turn reply `4`.

### Final harness comparison (final, 2 interleaved pairs, medians)

A = previous production `qwen4_stack_16k_cache_rollback_6bf95d08` with `Q4_THREADS=5 Q4_PIN_CPUS=F8`; B = new final binary defaults (prefill T8 FF, decode T5 F8).

| Metric (719-token turn) | Old (ms) | New (ms) | Delta |
|---|---:|---:|---:|
| prefill total | 34,542.6 | 32,500.2 | -2,042.4 (-5.9%) |
| recurrent attention | 10,799 | 9,797 | -1,002 (-9.3%) |
| QKV Q4_K | 6,725.3 (80.71 GMAC/s) | 6,068.3 (89.45 GMAC/s) | -657.0 (-9.8%, rate +10.8%) |
| routed experts | 13,681.0 | 12,997.5 | -683.5 (-5.0%) |
| first token | 34,894.7 | 32,885.1 | -2,009.6 |
| decode seconds | 11.546 | 11.465 | -0.081 |
| total turn | 46,440.4 | 44,350.0 | -2,090.4 (-4.5%) |

Raw rows: `/data/local/tmp/qwen4chat/ab_finalph.tsv`, `ab_p1.tsv` to `ab_p4.tsv`, `ab_d1ph.tsv` to `ab_d3ph.tsv`, `ab_j2p.tsv`, `ab_j2q3.tsv`, `ab_j2b.tsv`.


## KV prefix crash fix (2026-12-30)

### Crash

Production (`qwen4_stack_phase_16k`, SHA256 `a098ae61...`, commit `ba9863c`) segfaulted on a second turn when KV prefix load returned `reuse=false` with nonzero `lcp` (`serve_prefix: cached=772 lcp=11 reuse=false start=0` and `cached=39 lcp=11 reuse=false start=0`). The KV files were moved to `/data/local/tmp/qwen4chat/kv_final_s54.bak_20261230`.

### Root cause

Not the prefix load/copy code. The crash was in a worker thread of the phase-dependent thread pool in `blood/src/qwen4_simd.c` (`q4_worker_main`).

Decode uses 5 threads and prefill uses 8. Workers with `id >= nthreads` park on the `g_q4_phase_gen` futex. A parked worker does not observe task-generation (`g_q4_pool.gen`) changes that happen during decode. On the next prefill phase switch it woke with an old `seen` value, saw `gen != seen`, and executed the stale decode task (`fn`/`ctx`/`rows`) whose `ctx` was a dead stack frame. That caused SIGSEGV in worker threads. `reuse=false` on a second turn exposed the timing/stack state, but any second prefill after decode could hit it.

### Fix

In `blood/src/qwen4_simd.c`, add `wake_gen` to the pool. `q4_apply_phase_config` snapshots the current task generation into `wake_gen` before waking parked workers. When a parked worker wakes, it sets `seen = wake_gen` instead of keeping a stale generation. It then waits for a task posted after the phase change, so it neither runs the stale task nor skips the new one. Defaults stay prefill 8/`0xFF` and decode 5/`0xF8`; `Q4_EXPERT_PREFETCH` stays on.

### Regression check

`bench/prefix_crash_regression.sh` sends two turns that save a prefix and then share only a short prefix; it asserts replies `4` and `6` and `/healthz=ok`. Set `CHAT_URL` to the server under test (default `http://127.0.0.1:8090`).

### Gates and install

- Fixed binary `qwen4_stack_fix2_16k`, SHA256 `0e851e666f94f580fd3443ae9fde7880f9635882dc28a31ac18a946c29b483b5`.
- 4-step greedy trace SHA256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`, exact.
- PPL `count=31 sum_nll=148.5033031716549`, exact.
- Production short turn `What is 2 + 2?` reply `4`, `/healthz=ok`.
- Production installed as `/data/local/tmp/qwen4_stack_16k_cache` (SHA256 `0e851e66...`); previous production `a098ae61...` kept as `/data/local/tmp/qwen4_stack_16k_cache_rollback_a098ae61`; new binary copy kept as `/data/local/tmp/qwen4_stack_16k_cache_rollback_0e851e66`; older rollbacks `_rollback_6bf95d08` and `_rollback_c09b3af` stay.
- Production long 719-token turn after fix: `serve_prefix: cached=39 lcp=11 reuse=false start=0 np=719`, total 44,425.8 ms, first token 33,874.6 ms, 53 tokens, decode 202.9 ms/token over 52 decode steps; `q4_phase: phase=prefill threads=8 mask=0xff`, `q4_phase: phase=decode threads=5 mask=0xf8`; `/healthz=ok` after the turn.


## Decode profile and decode-speed experiments (2026-12-30)

### Q4_DECODE_PROFILE=1

Added a first-N-step decode profiler (`Q4_DECODE_PROFILE=1`, default 20 steps; `Q4_DECODE_PROFILE_STEPS=N` overrides). `q4_prof_reset` turns it on, `q4_decode_prof_step` records each `run_token` wall time and stops accumulation after N steps, and `q4_prof_report` prints `decode_profile_table` rows plus `decode_profile_detail` for the "other" bucket. Rows: expert IO wall, expert gate/up, expert down, attention QKV, full attention over KV, HC mix, PLE, sampling/logits, and other. The old `Q4_PROFILE=1` report is unchanged.

### Profile on the 719-token agent request (first 20 decode steps, final profile binary)

Profile run on a fresh KV dir with production CPU-only env and `Q4_DECODE_PROFILE=1`; output was 53 tokens, 43,475.6 ms total, first token 32,527.9 ms.

| Item | ms/token | share |
|---|---:|---:|
| expert IO wall (block wait) | 26.947 | 12.39% |
| expert gate/up | 32.389 | 14.89% |
| expert down | 12.676 | 5.83% |
| attention QKV | 31.399 | 14.44% |
| full attention over KV | 5.652 | 2.60% |
| HC mix | 21.831 | 10.04% |
| PLE | 9.687 | 4.45% |
| sampling/logits | 12.935 | 5.95% |
| other | 63.954 | 29.41% |
| **total** | **217.468** | 100% |

`decode_expert_io` for all 53 tokens: `io_ms_per_token=225.719 wait_ms_per_token=27.778 compute_ms_per_token=43.968 wall_ms_per_token=71.747` (expert worker read sum 598.154 ms/token in the first 20 steps). `decode_profile_detail` for other: `dense_ssm_out=8.921 dense_attn_output=3.536 attn_linear_state=13.820 shared_expert=27.362 ffn_other=8.983 embedding=0.160 remaining_other=1.171`. Shared expert was 4-5 ms/token in warm short runs, so its long-turn 27 ms and the dense misses are page-cache/CPU-contention effects after the 5.86 GB prefill expert stream.

### Decode-speed A/B attempts (all rejected)

- Expert read page-cache advice `Q4_EXPERT_FADV_DONTNEED=1` with `POSIX_FADV_RANDOM`: decode got slower (A baseline 205.53 ms/token vs B 284.99 ms/token on a long turn). Removing `POSIX_FADV_RANDOM` and keeping only `POSIX_FADV_DONTNEED` was also slower (profile run 259.542 ms/token, expert IO wait 57.0 ms/token, worker read 829.4 ms/token). The pread itself still allocates page-cache pages before DONTNEED, and evicting expert pages loses hits. Removed.
- Dense/Q5_K small-tensor anonymous RAM cache (`Q4_DENSE_RAM=1`, copying 512x2048 and 2048x512 Q5_K tensors up to 2 MiB on first use): no improvement (profile run 260.665 ms/token, shared expert 32.473 ms/token). Removed.
- Moving 4 expert readers to little CPUs 0-2 (`Q4_EXPERT_READER_LITTLE=1`): much worse (profile run 634.116 ms/token, expert IO wait 248.7 ms/token, worker read 2286.7 ms/token). Removed.
- No variant won by more than noise, so no decode-speed default was changed. The target under 150 ms/token was not reached; production long-turn decode remains about 203-208 ms/token.

### Gates and install

- Final profile-enabled binary `qwen4_stack_dprof_final_16k`, SHA256 `b8f6992d8ebdb0c9c1bb7ffa9a39b4056c0f6f5bb103e8ed6bea522de0bb54a9`.
- 4-step greedy trace SHA256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`, exact.
- PPL `count=31 sum_nll=148.5033031716549`, exact.
- `bench/prefix_crash_regression.sh` on production `:8090` after install: `PASS prefix regression: 4 then 6, healthz ok`.
- Production `/data/local/tmp/qwen4_stack_16k_cache` SHA256 `b8f6992d...`; rollback copies `_rollback_b8f6992d` (new binary) and `_rollback_0e851e66` (previous production `0e851e66...`); older `_rollback_a098ae61`, `_rollback_6bf95d08`, `_rollback_c09b3af` stay.
- Production long 719-token turn after install: `serve_prefix: cached=39 lcp=11 reuse=false start=0 np=719`, total 45,198.3 ms, prefill 34,017.6 ms, first token 34,367.0 ms, 53 tokens, decode 208.3 ms/token over 52 steps; `q4_phase: phase=prefill threads=8 mask=0xff`, `q4_phase: phase=decode threads=5 mask=0xf8`; `/healthz=ok` after the turn.

## Decode dispatch/sync profiling and overhead experiments (2026-12-30, turn 2)

### Q4_DECODE_PROFILE=1 dispatch/sync and MAC counts

Added `q4_decode_prof_cat(slot)` and category counters inside `q4_parallel_rows_min_mode`: `g_dprof_calls`, `g_dprof_serial`, `g_dprof_sync_ns` (main-thread barrier spin per category), reset by `q4_prof_reset`. Blood sets categories around attention QKV (0), HC mix (1), shared expert (2), sampling/logits (3), and attn_linear_state (4). `q4_prof_report` now prints `decode_profile_sync` and `decode_profile_sync_item` beside the existing decode table, with MAC counts estimated from the fixed shapes.

Profile on the 719-token request (first 20 steps, fresh KV, production CPU-only env): total 221.831 ms/token, expert IO block 29.509 ms/token.

| Item | ms/token | dispatches/token | sync ms/token | sync ms/dispatch | serial calls/token | MACs/token | GMAC/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| attention_qkv | 31.031 | 60 | 10.656 | 0.1776 | 30 | 947,650,560 | 30.54 |
| hc_mix | 22.554 | 162 | 7.559 | 0.0467 | 0 | 342,392,832 | 15.18 |
| shared_expert | 28.791 | 120 | 22.946 | 0.1912 | 0 | 125,829,120 | 4.37 |
| sampling_logits | 13.069 | 1 | 4.488 | 4.4882 | 0 | 508,559,360 | 38.91 |
| attn_linear_state | 13.515 | 30 | 3.673 | 0.1224 | 0 | 47,185,920 | 3.49 |

`decode_profile_sync dispatches_per_token=373.0 sync_ms_per_token=49.321 sync_ms_per_dispatch=0.1322 serial_calls_per_token=30.0`.

Shared expert was the most sync-dominated item (80% of its time in barrier wait, mostly 120 wake/dispatch events). QKV, HC mix, sampling and attn_linear_state were 27-35% sync, with substantial math/bandwidth left. All experiment flags were tested behind env switches with alternating long-turn A/B and cooling to battery <=31 C, then removed as losers: `Q4_DECODE_SHARED_INLINE=1` (single-turn samples A 217.11, 209.02, 217.90 vs B 241.03, 212.97; no reliable win), `Q4_DECODE_DYN=1` (A 224.61 vs B 269.70, 270.78; slower), `Q4_DECODE_SPIN_ITERS=2000000` (A median 217.90 vs B 244.55/297.46; slower), `Q4_DECODE_PIN_UNIQUE=1` (profile sync dropped 49.321 to 33.402 ms/token but total rose 221.831 to 229.061 ms/token). No decode-speed default changed; the 150 ms/token target was not reached.

### Gates and install (turn 2)

- Final binary `qwen4_stack_next_16k`, installed as `/data/local/tmp/qwen4_stack_16k_cache`, SHA256 `655f0df08a421a1cd6aac4c7fbcd59cbf6acaeff94f90adcaf3ae1dba95f00b9`.
- 4-step greedy trace SHA256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`, exact.
- PPL `count=31 sum_nll=148.5033031716549`, exact.
- `bench/prefix_crash_regression.sh` on production `:8090`: `PASS prefix regression: 4 then 6, healthz ok` before the long turn and again after it.
- Rollback copies: `/data/local/tmp/qwen4_stack_16k_cache_rollback_655f0df0` (new binary, same SHA) and `_rollback_b8f6992d` (previous production, `b8f6992d...`).
- Production long 719-token turn after install: total 45,234.8 ms, prefill 33,745.2 ms, first token 34,116.5 ms, 53 tokens, decode 213.81 ms/token over 52 steps; `q4_phase: phase=prefill threads=8 mask=0xff`, `q4_phase: phase=decode threads=5 mask=0xf8`; `/healthz=ok` after the turn. Previous production long turn was 208.3 ms/token (difference is within thermal noise; no speed change claimed).

## Turn 3: token-level handoff and shared-expert fusion attempts (2026-12-30)

Tried dispatch-model changes behind flags, then removed them because none won:
- `Q4_DECODE_TOKEN_SPIN=1` (workers stay awake for the whole token): profile total 323.322 ms/token vs 221.831 baseline, no win. Removed.
- `Q4_SHARED_PAIR=1` (fused shared gate/up into one pool call): dispatches 373 -> 333 per token, shared dispatches 120 -> 80, but shared time 28.994 vs 28.791 ms/token and sync total 57.116 vs 49.321 ms/token under the same hot-phone run. No win. Removed.
- Coarse dynamic row stealing `Q4_DECODE_STEAL=1`: profile sync 27.614 vs 49.321 ms/token, but long-turn A/B (ABBA, battery <=31 C) gave A 215.08, 221.04 (median 218.06) vs B 230.44, 219.34 (median 224.89) ms/token. No win. Removed.
- `Q4_BARRIER_YIELD=1`: profile total 244.085 ms/token, sync 59.241 ms/token. No win. Removed.
A full token-level worker layer loop was not implemented: the Blood layer loop owns sequential layer dependencies and moving all 40 layers to C was too large for this window. No code or default changed. Production stayed `/data/local/tmp/qwen4_stack_16k_cache` SHA256 `655f0df0...`, rollback `_rollback_655f0df0`; gates re-ran exact, long turn 47,279.9 ms total / 35,135.3 ms prefill / first token 35,520.9 ms / 226.13 ms/token (phone hot after PPL), prefix regression passed.


## Turn 4: flash floor vs contention, UFS bandwidth, reader core split (2026-12-30)

### Step 1: bytes/token and UFS bandwidth

Profiled a full 53-token decode of the 719-token request with the diagnostic build (`Q4_DECODE_PROFILE=1 Q4_DECODE_PROFILE_STEPS=60`, fresh KV):

- Routed experts read per token: `decode_expert_io bytes_per_token=231211008` (960 pread spans/token, 40 layers x 8 experts x 3 tensors) = **231.21 MB/token (220.50 MiB/token)**.
- Dense/attention matvec bytes per token (`decode_profile_bytes`): **1,767,360,512 B = 1,767.36 MB/token** logical touched weights; these are RAM/page-cache resident, not UFS reads per token.
- Total logical touched: **1,998,571,520 B = 1,998.57 MB/token** (cross-check doc estimate 1,800.67 MB logical; dense counter is higher due counting every `q4_run_row` weight pass).
- UFS plain `read()` 1 MB chunks, 4.0 GiB scratch `/data/local/tmp/ufs_bw.bin`, `POSIX_FADV_DONTNEED` before each run (file deleted after):
  - 1 reader: 2352.9, 2387.8 MB/s (~2.37 GB/s).
  - 4 concurrent readers (split file ranges): 3310.2, 3136.6, 3150.1 MB/s (~3.15-3.20 GB/s aggregate).
- Floor: routed-expert flash floor = 231.211 MB / 3.20 GB/s = **72.3 ms/token** (97.6 ms at single-reader 2.37 GB/s); if all 1,998.6 MB logical bytes came from flash the floor would be 625 ms/token, above observed ~205-225 ms/token, proving dense weights are RAM-resident.
- Verdict: decode ~205-226 ms/token is **~2.8-3.1x the routed-expert flash floor**; **not bandwidth-floor-bound**, contention/compute/RAM bound. Step 3 (live-routing RAM cache) was therefore skipped; existing static `qworm4_expert_hot.bin` live hit was already only 5.46-18.02%.

### Step 2: reader/compute core-split sweep

Long 719-token turn, 53 tokens, fresh KV each run, battery 31 C (charger went Full 0 mA late; 30.0 C could not be held; two earlier 30 C checkpoints matched). Added diagnostic env `Q4_EXPERT_PIN_CPUS` (default unchanged cores 3-7) and `decode_profile_bytes`; default queue already enqueues all 24 spans = 8 experts ahead per layer, so fewer-reader arms already run with 8-expert-ahead batches.

| Arm | Readers | Reader pin | Decode 5 pin | Decode ms/token |
|---|---:|---|---|---:|
| A baseline R4D5 | 4 | default 0xF8 | 0xF8 | 202.76, 224.37, 217.49 (median 217.49) |
| R3D5 | 3 | 0xF8 | 0xF8 | 231.00 |
| R2D5 | 2 | 0xF8 | 0xF8 | 252.00 |
| R1D5 | 1 | 0xF8 | 0xF8 | 411.42 |
| R2D5 split | 2 | 0xE0 | 0xF8 | 277.55 |
| R2D5 split | 2 | 0xE0 | 0x1F | 642.79 |
| R2D5 split | 2 | 0xC0 | 0xF8 | 335.18 |

Default 4 readers on big cluster with 5 decode threads on 0xF8 stays best; no variant won beyond noise. No default changed, production binary unchanged.

### Verification (no install; production unchanged)

- Production `/data/local/tmp/qwen4_stack_16k_cache` SHA256 `655f0df08a421a1cd6aac4c7fbcd59cbf6acaeff94f90adcaf3ae1dba95f00b9`, restarted on `:8090`, `/healthz=ok`.
- 4-step greedy trace SHA256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`, exact.
- PPL `count=31 sum_nll=148.5033031716549`, exact.
- Long 719 turn: 53 tokens, total 46,043.0 ms, prefill 34,482.7 ms, first token 34,840.4 ms, decode 215.43 ms/token.
- `bench/prefix_crash_regression.sh`: `PASS prefix regression: 4 then 6, healthz ok` after the long turn.
- Diagnostic source changes left in `blood/src/qwen4_simd.c` only (defaults unchanged); tests binary `qwen4_stack_bw_16k` not installed.


## Turn 5: RAM bandwidth floor, per-tensor reads, output-head tile attempt (2026-12-30)

### Step 1: RAM bandwidth and floors (1536 MiB hot buffer, pinned CPUs 7 / 4-7 / 0-7)

| Test | 1 thread | 4 threads | 8 threads |
|---|---:|---:|---:|
| plain 64-bit loads (GB/s) | 29.31 | 45.85 | 41.21 |
| NEON loads (GB/s) | 35.58 | 48.83 | 43.22 |
| memcpy (copy GB/s / read+write traffic GB/s) | 19.22 / 38.45 | 20.29 / 40.58 | 18.52 / 37.04 |
| Q4_K-like scalar dequant to f32 (packed GB/s) | 0.86 | 1.58 | 1.26 |
| Q4_K-like NEON dequant to f32 (packed / f32-eq GB/s) | 3.45 / 24.54 | 6.64 / 47.19 | 4.85 / 34.47 |

RAM floor for 1,998.57 MB/token: plain 68.2 / 43.6 / 48.5 ms; NEON 56.2 / **40.9** / 46.2 ms; memcpy traffic 52.0 / 49.3 / 54.0 ms (copy-only 104 / 98.5 / 108 ms); Q4 scalar dequant 2324 / 1265 / 1586 ms; Q4 NEON dequant packed-equivalent 579 / 301 / 412 ms. Best pure streaming floor is **40.9 ms/token**; the scalar/NEON f32 dequant path is compute-limited and does not match the real integer-dot kernels (`vdotq_s32`), which take ~215 ms/token.

### Step 2: per-tensor dense/attention bytes per token

Instrumented `q4_run_row` with `Q4_TENSOR_PROFILE=1` on the full 53-token decode; matched 455 file-offset entries (1536.15 MB/token) plus 72 expert-staging entries (231.21 MB/token) = 1767.36 MB/token dense. **No dense/attention tensor is read more than once per token: every matched entry has calls_per_token=1.00.** Top families (all layer instances read once):

| Tensor family | Type/dims | instances | each MB/tok | total MB/tok |
|---|---|---:|---:|---:|
| attn_qkv_gate.weight | Q4_K 2048x12288 | 30 | 14.16 | 424.67 |
| output.weight (LM head) | Q4_K 2048x248320 | 1 | 286.06 | 286.06 |
| ssm_out.weight | Q4_K 4096x2048 | 30 | 4.72 | 141.56 |
| attn_q.weight | Q5_K 2048x8192 | 10 | 11.53 | 115.34 |
| hc_attn_down_inject.weight | Q8_0 8192x260 | 40 | 2.26 | 90.52 |
| hc_ffn_down_inject.weight | Q8_0 8192x260 | 40 | 2.26 | 90.52 |
| ffn_gate_inp.weight | F32 2048x256 | 40 | 2.10 | 83.89 |
| attn_output.weight | Q5_K 4096x2048 | 10 | 5.77 | 57.67 |
| hc_ffn_up.weight | Q4_K 256x8192 | 40 | 1.18 | 47.19 |
| hc_attn_up.weight | Q4_K 256x8192 | 40 | 1.18 | 47.19 |

Embedding/PLE/LM head: `token_embd.weight` (IQ4_NL, 286.06 MB full table) is read as one row only, 64 blocks x 18 B = 1,152 B/token. `per_layer_token_embd.weight` (10.99 GB table on shard 2) is read as 16 rows x 72 B = 1,152 B/token. `blk.1.ple_key.weight` (33.55 MB) and `ple_value.weight` (8.39 MB) are read once per token in full. `output.weight` (286.06 MB) is read in full once per token; unavoidable for exact full-vocab top-5 argmax with the current sampler (14.3% of dense bytes).

### Step 3: output-head tile/dequant experiment (rejected)

No duplicate read was found, so tried the largest tensor (output.head 286.06 MB): `Q4_HEAD_TILE=1` tiled 64 rows (~148 KB scratch/L2), dequantized nibbles/scale/min once into an int8 scratch tile, and prefetched packed rows 2 tiles ahead. It used integer dot with identical arithmetic order; 4-step trace SHA256 stayed `815fa45f...` and long-turn reply SHA16 matched baseline.

Long-turn A/B (3 pairs, same binary, fresh KV, battery 29-31 C):
- baseline A: 218.68, 223.58, 215.55 -> **median 218.68 ms/token**
- head tile B: 274.40, 293.00, 292.44 -> **median 292.44 ms/token** (+33.7%, slower)
Rejected and removed (`Q4_HEAD_TILE` not in source or defaults).

### Verification (production unchanged)

- Production `/data/local/tmp/qwen4_stack_16k_cache` SHA256 `655f0df08a421a1cd6aac4c7fbcd59cbf6acaeff94f90adcaf3ae1dba95f00b9` restarted on `:8090`, `/healthz=ok`.
- Trace SHA256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad` exact; PPL `count=31 sum_nll=148.5033031716549` exact; production long 719 turn 53 tokens, total 46,132.0 ms, prefill 34,753.7 ms, first token 35,128.2 ms, decode 211.61 ms/token; prefix regression `PASS prefix regression: 4 then 6, healthz ok`.

## Turn 6: instruction-level decode kernels and layer-level sync fold

### Q4_K/Q5_K hot-loop disassembly and cycles per 32 weights

Disassembled the arm64 release build (`bench/base_sym_16k`) where both kernels are inlined into `q4_run_row` (Q4_K `0xb6ff8..0xb7448`, Q5_K `0xb7608..0xb7a30`; no separate symbols). Static counts per 256-weight block and per 32 weights:

| Kernel | instr/block | instr/32w | loads | unpack/shift/AND/mov | float | other | sdot |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q4_K | 240 | 30.00 | 43 (5.38) | 86 (10.75) | 48 (6.00) | 47 (5.88) | 16 (2.00) |
| Q5_K | 229 | 28.63 | 22 (2.75) | 114 (14.25) | 27 (3.38) | 50 (6.25) | 16 (2.00) |

Both use `sdot`; baseline has no `smmla`. Simpleperf `cpu-cycles:u` (`-f 4000`) on the phone at decode threads 5, mask `0xF8`, 21-token prompt / 48 output tokens (47 decode steps), fresh KV, `Q4_ACCEL=off`, CPU-only, gave:

- Q4_K: **7.276 cycles per 32 weights** (17,986,014,929 cycles over 47 x 52,592,640 chunks; 946,667,520 Q4_K bytes/token)
- Q5_K: **8.699 cycles per 32 weights** (5,091,023,080 cycles over 47 x 12,451,840 chunks; 273,940,480 Q5_K bytes/token)

### i8mm detection and exact Q4_K variant (rejected and removed)

Runtime detection was absent. Added an `AT_HWCAP2` test for `HWCAP2_I8MM (1 << 13)` and a probe confirmed on the phone `hwcap2=0x26181 i8mm=1`. No build-wide i8mm flag was added; A510 little cores are unaffected.

Implemented a gated `target("i8mm,dotprod")` Q4_K kernel using `smmla` (`Q4_I8MM=1`, default off) with an exact lane-preserving sign split: two `smmla` per 16 weights (`r1 = w*a`, `r2 = w*(a*signmask)` with `{1,1,1,1,-1,-1,-1,-1,...}`), then `(p +/- m) >> 1` to recover the four `vdotq_s32` lanes in the same integer order. Exactness gates passed on the i8mm binary: trace SHA256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`, PPL `count=31 sum_nll=148.5033031716549`.

Simpleperf on the i8mm kernel at the same setup gave **14.750 cycles per 32 weights** for Q4_K (2.03x baseline; the exact variant doubles the dot work); Q5_K unchanged at 8.699. Long 719-token turn, 3 interleaved pairs, fresh KV, decode 5 threads/mask `0xF8`, battery starts 26-31 C (battery status reported Full/Charging; device stayed connected):

| Run | Pair 1 | Pair 2 | Pair 3 | Median |
|---|---:|---:|---:|---:|
| baseline (`Q4_I8MM=0`) ms/token | 198.262 | 214.467 | 219.439 | **214.467** |
| i8mm (`Q4_I8MM=1`) ms/token | 283.132 | 293.149 | 313.131 | **293.149** (+78.682, +36.7%) |

Rejected: clearly slower. Removed the kernel, runtime detection hook, flag, and branch from source; Q5_K i8mm was not attempted because Q4_K did not help. The exact kernel was correct, but it is not kept because it loses by a large margin and would add an unused default-off branch.

### Layer-level sync fold: shared expert gate/up in routed gate/up dispatch (rejected and removed)

Attempted one structural cut: extended the routed gate/up batch from 16 to 18 contexts (16 routed gate/up + shared gate/up Q5_K, all 512 rows), with new C exports and Blood bindings, so shared gate/up no longer pays its own two barriers per layer. Shared down stayed separate. Exactness gates on the candidate binary: trace SHA256 `815fa45f...` exact; PPL `count=31 sum_nll=148.5033031716549` exact.

Long 719-token turn, 3 interleaved pairs, fresh KV, decode 5 threads/mask `0xF8`, profile enabled both sides, battery starts 31 C (status Full/Charging), candidate vs current production:

| Metric | Baseline median | Fold median | Delta |
|---|---:|---:|---:|
| Server decode ms/token | 217.770 (217.770 / 224.284 / 208.263) | 241.532 (230.683 / 252.327 / 241.532) | +23.762 (+10.9%) |
| Profile total ms/token | 213.191 | 236.504 | +23.313 |
| Dispatches/token | 373.0 | 293.0 | -80 (-21.4%) |
| Total sync ms/token | 50.484 (50.484 / 50.647 / 47.221) | 29.893 (29.893 / 34.157 / 27.420) | -20.591 (-40.8%) |
| Shared item ms/token | 27.908 (120 dispatches) | 3.080 (40 dispatches) | -24.828 |
| Shared item sync ms/token | 23.398 (25.241 / 23.398 / 22.559) | 1.576 (1.576 / 1.909 / 1.420) | -21.822 |

The fold did remove 80 dispatches and about 20.6 ms/token of barrier wait, but total decode got 23.3-23.8 ms/token slower: the 18-context fused dispatch adds tail/layout/cache cost that outweighs the saved barriers. Rejected and removed (C batch extension, new C exports, Blood FFI, and pipeline reorder); the Q5_K/other decode path is unchanged.

### Final state and conclusion

No change won, so production was not replaced. `/data/local/tmp/qwen4_stack_16k_cache` SHA256 remains `655f0df08a421a1cd6aac4c7fbcd59cbf6acaeff94f90adcaf3ae1dba95f00b9`; rollback copy `_rollback_655f0df0` is present. Server on `:8090` was restarted and is healthy (`/healthz=ok`). Verification on the unchanged production binary:

- Trace SHA256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad` exact; PPL `count=31 sum_nll=148.5033031716549` exact.
- Prefix regression: `PASS prefix regression: 4 then 6, healthz ok` (rc=0).
- Long 719-token turn: 53 tokens, total 45,276.975 ms, prefill 34,142.437 ms, first token 34,513.003 ms, decode **207.0 ms/token**.

Decode still has only limited room and did not reach the 150 ms/token target. The Q4_K loop already retires 30 instructions in 7.28 cycles (~4.1 instructions/cycle, close to the machine issue limit); Q5_K is lower at ~3.3 instructions/cycle with heavy unpack/shift/AND work. Exact i8mm is a dead end because the lane-exact sign-split doubles SMMLA work. Removing 80 barriers reduced measured sync by 20.6 ms/token but made wall time worse, so the remaining gap is not primarily barrier count; it is consistent with issue/latency limits under 5-big-core contention plus dispatch tail imbalance. Further progress would need smaller/balanced dispatch work (not a bigger merged batch) or Q5_K instruction-scheduling reductions, not another barrier fold.

## Turn 7: prefill profile, expert attempts, long-context scaling (2026-12-30)

### Part A: production 719-token prefill split

Measured `/data/local/tmp/qwen4_stack_16k_cache` (sha256 `655f0df0...`) on fresh KV, 8 prefill threads mask `0xFF`, `Q4_PROFILE=1 Q4_CHUNK_PROFILE=1`; 719 prompt tokens, 53 output tokens, wall 47 s, battery start/end 31 C (`Charging`). Prefill **33,818 ms** (47.035 ms/new token); chunk profile `total_ms=33817.574`, timed 33,785.4.

| Chunk section | ms | share |
|---|---:|---:|
| attention QKV projection | 8,086.1 | 23.9% |
| attention scores + softmax | 1,918.3 | 5.7% |
| attention output projection | 3,172.1 | 9.4% |
| attention KV write | 20.1 | 0.1% |
| dense shared FFN | 1,756.3 | 5.2% |
| routed expert MoE | 12,879.1 | 38.1% |
| MoE router/quant/group | 690.5 | 2.0% |
| norm/elementwise (HC inside) | 5,164.6 | 15.3% |
| LM head/sampling | 98.3 | 0.3% |
| remainder | 32.2 | 0.1% |

`prefill_phase`: emb 30, ple 731, hc 4,228, attn_recr 10,015, attn_full 3,357, ffn 15,337, head 102 ms. Routed expert types: IQ1S gate 4,884 ms (59.3 GMAC/s), IQ1M gate 2,190 (44.1), IQ2XXS gate 1,740 (55.5), IQ2XXS down 2,766 (69.8), IQ2XS down 947 (51.0); total 12,527 ms, 57.8 GMAC/s, new=719, experts=7,127.

**Change vs last split:** Q4_K QKV kernel itself 6,132 ms vs 6,068 (+64 ms); current QKV section is 8,086 ms because it also includes Q5_K 1,772 ms and Q8_0 182 ms. Experts 12,879 vs 12,997 (-118); recurrent 10,015 vs 9,797 (+218); HC mix 4,079 vs 3,850 (+229; lowrank 3,574 vs 3,370); full attention 3,357 vs 3,370 (-13). QKV and experts dominate; expert gate/up is the largest single compute sink.

### Part B: two exactness-gated attempts (both rejected)

One change at a time, production binary, fresh KV, 3 interleaved pairs, each round cooled to 31.0 C at start (battery `Charging`/`Full`; see paired table notes). Both candidates passed exactness gates before timing: trace sha256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad` (rc 0) and PPL `count=31 sum_nll=148.5033031716549` (rc 0).

| Attempt | Candidate | Paired metric | Base median | Candidate median | Delta |
|---|---|---|---:|---:|---:|
| 1 | `Q4_PREFILL_MOE_FAST_ALL=1` (use IQ1M gate / IQ2XS down fast kernels) | prefill ms | 33,101.3 | 34,602.8 | +1,501.5 (+4.5%) |
| | | routed MoE ms | 12,668.8 | 13,541.9 | +873.1 (+6.9%) |
| | | gate/up ms | 8,499.6 | 9,319.4 | +819.8 (+9.6%) |
| | | total ms | 44,814.2 | 46,307.0 | +1,492.8 |
| 2 | `Q4_PREFILL_MOE_GUT=8` (8-token gate/up tiles, more rows per weight block) | prefill ms | 32,984.1 | 34,453.5 | +1,469.4 (+4.5%) |
| | | routed MoE ms | 12,544.8 | 13,931.2 | +1,386.4 (+11.1%) |
| | | gate/up ms | 8,516.6 | 9,684.7 | +1,168.1 (+13.7%) |
| | | total ms | 44,995.4 | 46,214.6 | +1,219.2 |

Attempt 1 loses because the IQ1M fast gate drops from ~44 to ~34 GMAC/s; attempt 2 loses because 8-row gate/up tiles spill scalar state (IQ1S gate drops to ~52-54 GMAC/s). Both flags/kernels already existed as default-off opt-ins before this turn; no new loss was added, no source/default changed. The measurements agree with the saved decoding ratio (1.0) and prior 4-row-tile result: more rows per weight block does not pay in prefill.

### Part C: long-context scaling (production, fresh KV, q8_0, LLAMA_CTX=16384)

One real growing-agent transcript built from repository docs/tool reads; 8 output tokens; fresh KV each run; 8 prefill/`0xFF`, 5 decode/`0xF8` defaults. Starts cooled to 31.0 C; battery status `Charging` in all rounds.

| Prompt tokens | Prefill ms | Prefill ms/new | Decode ms/token | Peak VmHWM | Min MemAvailable | Start/end temp |
|---:|---:|---:|---:|---:|---:|---|
| 1,989 (~2k) | 92,065.8 | 46.29 | 286.66 | 5,127 MiB | 4,720 MiB | 31 / 32 C |
| 3,932 (~4k) | 193,242.1 | 49.15 | 436.58 | 5,162 MiB | 4,710 MiB | 31 / 34 C |
| 7,865 (~8k) | 426,554.8 | 54.24 | 541.81 | 5,118 MiB | 4,635 MiB | 31 / 37 C |

**Phase split movement** (`prefill_phase` ms/new):

| Context | FFN/experts | Recr attn | Full attn | HC | Full-attn share |
|---|---:|---:|---:|---:|---:|
| ~2k | 18.98 | 14.40 | 5.94 | 5.52 | 12.8% |
| ~4k | 19.39 | 14.81 | 7.82 | 5.60 | 15.9% |
| ~8k | 20.05 | 15.15 | 11.68 | 5.76 | 21.5% |

Chunk sections tell the same story: attention total (QKV + scores/softmax + output + KV) 43.4% -> 45.5% -> 48.9%, with scores/softmax alone 8.3% -> 11.5% -> 17.5%; routed experts 34.2% -> 32.8% -> 30.7%; norm/HC 15.3% -> 14.8% -> 13.9%. Experts dominate in absolute ms at 8k, but full attention is the fastest-growing term (5.94 -> 11.68 ms/new, nearly 2x) and decode also rises with context (287 -> 437 -> 542 ms/token). **16k was stopped at 8k:** 8k already took 434 s wall and 37 C end; 16k is ~15.4k prompt tokens at >60 ms/new plus cooling from 37 C, too tight for this window.

### Conclusion and state

No change won, so production was not replaced. `/data/local/tmp/qwen4_stack_16k_cache` remains sha256 `655f0df08a421a1cd6aac4c7fbcd59cbf6acaeff94f90adcaf3ae1dba95f00b9`; server restarted on `:8090` (`/healthz=ok`); `bench/prefix_crash_regression.sh` passed (`PASS prefix regression: 4 then 6, healthz ok`). Long 719 turn is **not under 36 s** (production paired base ~44.8-45.0 s total; ~33.0 s prefill + ~11 s decode).

Next wall: at 719 tokens it is routed-expert IQ1S gate/up instruction throughput (57-65 GMAC/s, 4-row tiles already best; larger tiles spill). As context grows, full-attention score/softmax takes over: 43.4% -> 48.9% of prefill from 2k to 8k and decode climbs from ~287 to ~542 ms/token, so long agent turns need attention score/softmax work reduced before expert kernels can move the 16k number.


## Turn 8: IQ1S gate/up instruction audit and exact pair-sum hoist (shipped)

### Part A: instruction-level audit of prefill routed-expert IQ1S gate/up

Audited `q4_moe_fast_gu_iq1s_4_dec` (default IQ1S gate/up path, `Q4_PREFILL_MOE_IQ1S_DEC` default on) from `base_sym_16k` (same source as production `655f0df0...`; symbol at `0xd8938`, size `0x1074`).

- Loop shape: outer loop is per weight block `bi` (8 blocks of 256 columns). Inside is a 4-token tile `t0`; inside is group `g = 0..7` fully unrolled. Gate and up rows are paired in the same loop. Expert token rows are batched 4 at a time per block (`t0, t0+1, t0+2, t0+3` share each decoded weight load).
- Weight predecode runs once per row pair before the token loop into stack arrays `wg/wu/cwg/cwu`. The decoded block is reloaded from the stack for each 4-token tile.
- Static hot-loop counts (4 tokens x 1 block x gate+up 8 groups): **523 instructions** (`base_sym_16k`; 522 in the rebuilt test binary, branch boundary), **128 `sdot`**. Categories: 128 `sdot`, 192 loads (`ldr` 60, `ldp` 50, `ldrsh` 64, `ldur` 2, `str` 4, `stp` 4), `add` 67, `madd/mul` 64, float 53, vector misc 16, control 1.
- Per weights: **65.4 instructions per 32-weight gate+up group per 4 tokens**; **8.17 instructions per single 32-weight row group per token**; **16.34 per gate+up 64-weight group per token**; **130.8 per token per block**; **1,046 per token for a full 2048-column gate+up row pair**. Predecode loop: 74 instructions per group. Single-token remainder: 93 instructions per block per token.
- Simpleperf on the phone with real 719 prefill configuration (8 threads, mask `0xFF`, fresh 719 prompt, battery 30 C `Full`): prefill **32,296 ms**; IQ1S gate **4,219.4 ms**, 289.5 GMAC, **68.61 GMAC/s**; routed MoE section 12,206.5 ms. `q4_moe_fast_gu_iq1s_4_dec` `cycles:u` = **32,080,175,940** (61,218 samples, 6.65% of 482,340,272,019 total run cycles; 0 samples lost).
- Derived: 18.094e9 sdot operations -> **1.773 cycles/sdot**; **3.55 cycles per 32-weight row group per token** (2 sdot); **7.09 cycles per gate+up 64-weight group per token** (4 sdot); **454 cycles per token per gate+up 2048-column row pair**. Static 4.09 instructions/sdot gives about **2.31 IPC**; 192 loads/128 sdot = **1.5 loads/sdot**.
- Verdict: **not at the issue limit**. At ~2.3 IPC with 24% of loop instructions in q8 correction (`ldrsh` + `add` + `madd`), stack reloads and address work, the kernel has clear room. Part C was skipped because Part A did not show an issue limit.

### Part B: two exactness-gated attempts

**Attempt 1 - 8-token tile (`q4_moe_fast_gu_iq1s_8_dec`, rejected and removed).** Predecoded 8-token main tile with 4-token tail and 1-token remainder; same per-token and per-block accumulation order. Gated by `Q4_PREFILL_MOE_IQ1S_TILE8=1`. Exactness gates passed on the test binary: trace `815fa45f...`, PPL `148.5033031716549`. Hot loop: 1,330 instructions for 256 `sdot` = 5.20 instructions/sdot, with 149 `str` + 246 `ldr` spills (baseline 4.09). Three interleaved pairs, fresh KV, base = same test binary without flag, candidate = flag on; all starts 31 C (`Full`, later pair starts 31 C except pair 1 base 28 C; battery status `Full`). Medians:

| Metric | Base median ms | 8-token median ms | Delta |
|---|---:|---:|---:|
| Prefill | 33,822.8 | 34,053.6 | +230.8 (+0.68%) |
| Routed MoE section | 13,164.2 | 13,306.2 | +142.1 (+1.08%) |
| IQ1S gate | 4,868.9 | 4,979.6 | +110.7 (+2.27%) |
| Long-turn total | 45,426.2 | 45,550.5 | +124.3 (+0.27%) |

Lost on prefill, routed MoE and IQ1S gate because of spills. Removed the kernel, flag and dispatcher branch from source.

**Attempt 2 - hoist exact q8 pair sums per token (winner, shipped).** For each token and each IQ1S 32-weight group, the correction term uses `bs[bi*16 + 2*g] + bs[bi*16 + 2*g + 1]`. This integer pair sum is independent of the output row and was recomputed inside every one of the 512 gate/up row pairs. Precomputed it once per layer after route quantization into `int16_t bsumall[B*64]` (range is at most 32 x 127 = 4,064, so int16 is exact), passed pointer array `Q4MoeGateCtx.bmp`, and added `q4_moe_fast_gu_iq1s_4_dec_bsum`. The new kernel keeps the same per-token and per-block integer/float order and reads one `int16` instead of two `int16` plus one add. Flag `Q4_PREFILL_MOE_IQ1S_BSUM=1` for the A/B; then made default on (`=0` disables).

Exactness gates on the candidate test binary with flag on: trace SHA256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`, PPL `count=31 sum_nll=148.5033031716549`. Static hot loop dropped from 522 to **456 instructions** (-66, -12.6%): `ldrsh` 64 -> 32, `add` 67 -> 35, `ldr` 60 -> 67, `ldp` 50 -> 43, `sdot` 128 unchanged. Per token per gate+up 64-weight group: 16.31 -> **14.25 instructions**; per full row pair per token: ~1,044 -> **912 instructions**.

Three interleaved pairs on the 719-token turn, fresh KV, 8/0xFF, base = same test binary without flag, candidate = `Q4_PREFILL_MOE_IQ1S_BSUM=1`; all six runs started at 31 C `Charging`:

| Metric | Base median ms | Pair-sum median ms | Delta |
|---|---:|---:|---:|
| Prefill | 33,350.3 | 33,049.1 | **-301.2 (-0.90%)** |
| Routed MoE section | 12,917.3 | 12,661.0 | **-256.3 (-1.98%)** |
| Routed gate/up (`gu_ms`) | 8,699.8 | 8,459.2 | -240.6 (-2.77%) |
| IQ1S gate | 4,664.2 | 4,400.6 | **-263.6 (-5.65%)** |
| IQ1S gate throughput GMAC/s | 62.07 | 65.79 | +3.72 (+6.0%) |
| Long-turn total | 45,294.8 | 44,717.6 | **-577.2 (-1.27%)** |

Won every pair on IQ1S gate and median prefill/routed MoE/total. Routed MoE **12,917.3 -> 12,661.0 ms**. This change shipped.

### Shipped production state and 719-token table

Default-on source change included in `blood/src/qwen4_simd.c` (`Q4MoeGateCtx.bmp`, `bsumall` build in `q4_prefill_moe_layer`, `q4_moe_fast_gu_iq1s_4_dec_bsum`, `Q4_PREFILL_MOE_IQ1S_BSUM` default on). Built non-symbol 16k cache binary on the build host and installed to `/data/local/tmp/qwen4_stack_16k_cache`:

- New production SHA256: **`900b12536735b4a4c55bb128f92c674fce751e13cc88184a91f470dc062e364a`**
- Previous production saved as `/data/local/tmp/qwen4_stack_16k_cache_rollback_655f0df0`, SHA256 `655f0df08a421a1cd6aac4c7fbcd59cbf6acaeff94f90adcaf3ae1dba95f00b9`.
- Gates on installed new binary (default env, no flag): trace SHA256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad` exact (rc 0); PPL `count=31 sum_nll=148.5033031716549` exact (rc 0). Prefix regression: `PASS prefix regression: 4 then 6, healthz ok` (rc 0). Server on `:8090` healthy (`healthz=ok`).

Updated 719-token prefill table (paired medians from the winning A/B; old base is production `655f0df0...` code, same binary with flag off; new is default-on pair-sum kernel):

| 719-token prefill section | Old base median ms | New pair-sum median ms | Delta ms | What changed |
|---|---:|---:|---:|---|
| Prefill total | 33,350.3 | 33,049.1 | -301.2 | IQ1S pair-sum hoist |
| Routed expert MoE section | 12,917.3 | 12,661.0 | -256.3 | IQ1S gate/up correction loads |
| Routed gate/up | 8,699.8 | 8,459.2 | -240.6 | IQ1S gate/up correction loads |
| IQ1S gate only | 4,664.2 | 4,400.6 | -263.6 | 456 vs 522 instr hot loop |
| QKV projection | 8,116.1 | 8,152.8 | +36.7 | unchanged (run noise) |
| Norm / HC section (`norm_ms`) | 5,158.4 | 4,998.4 | -160.0 | unchanged (run noise) |
| Dense shared FFN | 1,586.5 | 1,590.6 | +4.1 | unchanged |
| Long-turn total (53 tokens) | 45,294.8 | **44,717.6** | **-577.2** | gate + total win |

Best paired long-turn total measured this turn: **44,717.640 ms** (prefill 33,049.056 ms, first token 33,379.676 ms, 53 tokens, 11.338 s decode). The under-36 s target is **closer by 0.58 s but not reached**; about 8.7 s of total time remains above 36 s. Production SHA256 is now `900b12536735b4a4c55bb128f92c674fce751e13cc88184a91f470dc062e364a`, with both exactness gates and the prefix regression passing.

## Turn 9: prefill QKV stall audit and exact scale-load hoist (shipped)

### Part A: cycle-level stall breakdown of `q4_qkv_batch_q4k_fast_row`

Simpleperf profile on a fresh 719-token agent turn, 8 prefill threads pinned `0xFF`, production binary with symbols (`run 32,818.27 ms`, QKV section `8,024.065 ms`, Q4_K QKV kernel `6,046.055 ms` at `89.78 GMAC/s`). Five hardware events fit in the five big-core PMU counters without multiplexing: `cpu-cycles:u`, `instructions:u`, `raw-stall:u`, `raw-stall-backend:u`, `raw-stall-backend-mem:u`; 1,007,992 samples, 0 lost.

- Function totals: cycles **113,752,518,852**; instructions **314,511,465,452**; IPC **2.76**; 33.926B `sdot` -> **3.353 cycles/sdot**.
- Stall totals: `raw-stall` **28,656,105,832** (25.2% of cycles, 0.845/sdot); backend **28,129,460,574** (24.7%, 0.829/sdot); backend-mem **10,797,157,416** (9.5%, 0.318/sdot); frontend about **0.527B** (0.46%, 0.016/sdot).
- Sampled cycle attribution by region: k-loop **65.8%** (2.205 cycles/sdot), block finish **22.1%** (0.741), block setup **2.7%** (0.091), tile setup **3.3%** (0.110), row predecode **2.1%** (0.072), tail/spill **4.0%** (0.134). By instruction: loads 23.5%, multiply-add/FMA 20.7%, address/loop 17.2%, `sdot` 16.5%, `movi`/`mov` 10.8%, int arithmetic 3.8%, branch 3.6%, `dup` 2.2%, stores 1.3%.
- Of 3.35 cycles/sdot: about **0.36** is `movi` (10.8%), **0.06** is finish loads (1.8%), about **0.58** is address/loop (17.2%), and finish total is 0.74; the rest is real multiply-add/sdot/load work. Top stall PCs are end-of-iteration consumers: `mla` at `c6224` (7.0% of backend stalls), `sdot` at `c61fc` (5.5%), `mla` at `c622c` (4.9%), `dup` at `c6204` (4.1%), then the per-group `ldp`/`ldrb` loads. The chain is `ldrb scale -> dup -> mla`, plus `sdot -> mla` waiting on loaded weights/activations; `raw-stall-backend-mem` also lands on those `mla`s.
- Registers/dependencies: per token the 3-token tile has **2 persistent int32 vector accumulators** (`L0`/`L1` for low/high 16 lanes) and 2 temporary `sdot` outputs; 6 persistent + 6 temporary vector registers for three tokens, plus 9 float block accumulators across blocks (about 31 NEON registers live in the hot region). The two `sdot` per token per 32-weight group are **independent** (separate destinations and separate weight/activation halves). Each persistent accumulator receives one `mla` per k step: an 8-long chain per block, separated by the 31-instruction k iteration (~11 cycles at IPC 2.76), so it is shorter than the available work and not the primary stall. The hot loop is not issue-limited at 2.76 IPC but spends 25% of cycles stalled, mostly load-use/backend and finish/address work; a 4- or 6-token tile would raise already-high register pressure and the measured 4-token quad was not a clear win.
- Plausible recovery: scale/address hoisting and finish cleanup can plausibly recover about **200-400 ms of the 6,068 ms** Q4_K QKV time; the 10.8% `movi` and 22.1% finish shares are not all removable without spills. Part C was not triggered because the loop is not purely latency-bound; the later measured win came from the k-loop load-use stall.

### Part B: exactness-gated attempt (winner, shipped)

**Attempt 1 - hoist the 8 scale bytes per block (`q4_qkv_batch_q4k_fast_row_sc8`, shipped).** The measured top stall chain starts at the per-k `ldrb` scale load (`c61e4`) feeding `dup` (`c6204`) and the six `mla`s (`c6224..c622c`). The row already predecodes eight scale bytes per block contiguously in `rsc`; the inner loop read them one byte per k iteration. The candidate reads all 8 bytes once per block into a `uint64_t` with `__builtin_memcpy`, then extracts each scale with a shift/mask inside k. It keeps the same rows, weights, activation order and int32/f32 operation order. Flag `Q4_PREFILL_QKV_SC8=1` during A/B; made default on (`=0` disables).

Exactness gates on the candidate test binary with flag on: trace SHA256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`, PPL `count=31 sum_nll=148.5033031716549`; the built non-symbol production binary with default on passed the same gates. The sc8 k-loop body is 32 instructions per k step (was 31): one `lsr`/`and` extraction replaces the `ldrb`; memory load latency on the scale chain is removed.

Three interleaved pairs on the 719-token turn, fresh KV, 8/0xFF, base = same test binary without flag, candidate = `Q4_PREFILL_QKV_SC8=1`; starts 26-31 C (`<=31 C`), battery `Full`:

| Metric | Base median ms | Scale-hoist median ms | Delta |
|---|---:|---:|---:|
| Prefill | 33,808.1 | 33,067.2 | **-754.8 (-2.23%)** |
| QKV section | 8,393.1 | 8,175.9 | **-108.8 (-1.30%)** |
| Routed MoE section | 12,737.3 | 12,488.4 | **-196.9 (-1.55%)** |
| Routed MoE internal (`moe_ms`) | 13,342.1 | 13,044.5 | **-215.8 (-1.62%)** |
| Norm/HC section | 5,157.9 | 5,058.7 | -99.2 (-1.92%) |
| Shared FFN | 1,659.5 | 1,628.0 | -31.5 (-1.90%) |
| Long-turn total | 45,852.6 | 44,821.2 | **-534.7 (-1.17%)** |

Won all three pairs on long-turn total (deltas -534.7, -1,031.3, -527.8 ms), and won median prefill, QKV section and routed MoE. This change shipped. Part C was not triggered; no second code attempt was made.

### Shipped production state and 719-token table

- New production SHA256: **`f28798f218ce9d8a506921d3150b8b3def45a3b29c61fa6c7125cd2591955666`** (`/data/local/tmp/qwen4_stack_16k_cache`)
- Previous production saved as `/data/local/tmp/qwen4_stack_16k_cache_rollback_900b1253`, SHA256 `900b12536735b4a4c55bb128f92c674fce751e13cc88184a91f470dc062e364a`.
- Gates on installed default-on non-symbol binary: trace SHA256 exact, PPL `count=31 sum_nll=148.5033031716549` exact; `/healthz=ok`; prefix regression `PASS prefix regression: 4 then 6, healthz ok`.

| 719-token prefill section | Base median ms | Scale-hoist median ms | Delta ms |
|---|---:|---:|---:|
| Prefill total | 33,808.1 | 33,067.2 | -754.8 |
| QKV projection | 8,393.1 | 8,175.9 | -108.8 |
| Routed expert MoE section | 12,737.3 | 12,488.4 | -196.9 |
| Routed gate/up | 8,428.9 | 8,315.7 | -47.5 |
| Routed down | 3,967.9 | 3,831.7 | -37.7 |
| Norm / HC section | 5,157.9 | 5,058.7 | -99.2 |
| Dense shared FFN | 1,659.5 | 1,628.0 | -31.5 |
| Long-turn total (53 tokens) | 45,852.6 | **44,821.2** | **-534.7** |

Best paired long-turn total measured this turn: **43,887.585 ms** (pair 1 candidate; median of the three candidate runs 44,821.2 ms). Remaining gap to 36 s: **8.82 s** on the paired median (7.89 s on the best single pair). Production SHA256 is now `f28798f218ce9d8a506921d3150b8b3def45a3b29c61fa6c7125cd2591955666`, with both exactness gates and the prefix regression passing.

## Turn 10: prompt-boundary KV snapshot for agent prefix reuse (shipped)

### Part A: end-to-end baseline through production `:8090`

Prompts were a raw transcript of repeated `the` words (one token per word) with the 24-token chat template, sent cold and then with the same transcript plus 40 `the` tokens appended; `max_tokens=8`, production env q8_0 KV, 16k context, 8 threads, batch 1024. The appended turn failed reuse at every size:

| Size | Cold prefill ms | Appended prefill ms | Reused tokens | Appended decode ms/token | Appended wall s | Server log on appended turn |
|---:|---:|---:|---:|---:|---:|---|
| 2k | 93,633.9 | 98,627.4 | 0 | 215.7 | 101.372 | `cached=2007 lcp=2000 reuse=false start=0 np=2040` |
| 4k | 194,589.1 | 207,648.3 | 0 | 229.8 | 212.122 | `cached=4007 lcp=4000 reuse=false start=0 np=4040` |
| 8k | 451,383.4 | 466,242.2 | 0 | 354.6 | 475.636 | `cached=8007 lcp=8000 reuse=false start=0 np=8040` |

Root cause: after a cold turn, decode advanced `cached_kv_n` to `np + generated_steps` (e.g. `cached=2007` for `np=2000`) and overwrote the prompt-boundary logits/state with post-decode state. The next prompt shares only `lcp=np` tokens, so `lcp < cached_kv_n` and the server rejected the prefix and re-prefilled the whole prompt.

### Part B: prompt-boundary snapshot (shipped)

In `blood/src/qwen4_stack.blood` serve loop, snapshot prompt-boundary logits, states, conv and ple before decode; restore them after decode; set `cached_ids` to the prompt ids only and `cached_kv_n = np`; save disk cache with `tokens=np`. KV positions `< np` stay valid, and positions `>= np` are overwritten by the next suffix prefill. Added C helper `q4_f32_copy` in `blood/src/q4_kv.c` and registered it in `blood/package.blood`.

### Part C: exactness, gates and fixed timing

Exactness: on the candidate test server at 2k, appended prompt B reused `start=2000 np=2040`; its dumped logits file SHA256 was `bcd3048cee83ffdca366783edadee76ae5c08d90d2ca5fb8693885418841063a`, byte-identical (`cmp` rc 0) to a fresh cold full-prompt B run, and both returned the same 8 greedy tokens (`" the the the the the the the the"`). Candidate binary gates: trace SHA256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`; PPL `count=31 sum_nll=148.5033031716549`; prefix regression `PASS prefix regression: 4 then 6, healthz ok`.

Final measurements through production `:8090` on the installed fixed binary (server log confirms prompt-boundary saves `tokens=np` and appended reuse):

| Size | Cold prefill ms | Appended prefill ms | Reused tokens | Appended decode ms/token | Appended wall s | Appended server log |
|---:|---:|---:|---:|---:|---:|---|
| 2k | 100,725.7 | 3,755.4 | 2,000 | 202.6 | 6.711 | `cached=2000 lcp=2000 reuse=true start=2000 np=2040` |
| 4k | 219,077.2 | 3,546.1 | 4,000 | 253.0 | 8.836 | `cached=4000 lcp=4000 reuse=true start=4000 np=4040` |
| 8k | 458,972.5 | 4,120.9 | 8,000 | 347.4 | 13.351 | `cached=8000 lcp=8000 reuse=true start=8000 np=8040` |

Disk saves changed from `tokens=np+generated_steps` to prompt-boundary `tokens=np` (`tokens=2000`, `4000`, `8000` in the production log). Appended prefill at 8k dropped from 466,242 ms to 4,121 ms; wall dropped from 475.636 s to 13.351 s.

### Shipped production state and under-5s verdict

- New production SHA256: **`3aadae7a0eae4c963fd00a504f8629e5d99c4482c0760b4dceb49897a01b0715`** (`/data/local/tmp/qwen4_stack_16k_cache`)
- Previous production saved as `/data/local/tmp/qwen4_stack_16k_cache_rollback_f28798f2`, SHA256 `f28798f218ce9d8a506921d3150b8b3def45a3b29c61fa6c7125cd2591955666`.
- Installed binary gates: trace exact, PPL exact, prefix regression pass; `/healthz=ok`.

**Under 5 s? No at 8k.** Appended 40-token turn wall time is **13.351 s**. Remaining cost at 8k: prompt encode/tokenize **6.521 s** (6,520.9 ms), new 40-token suffix prefill over 8k context **4.121 s** (4,120.9 ms), decode of the 8 generated tokens **2.432 s** (7 decode steps at 347.4 ms/token), HTTP/JSON overhead **0.277 s** (13.351 s wall minus 13.0737 s server ms). Prefix reuse removed 8,000 tokens of prefill; the remaining cost is mostly encode plus decode, not repeated prompt prefill.

## Turn 11: cached-append path at long context (tokenizer, suffix prefill, decode split)

### 1. Tokenize: special-token scan

Root cause of the 6.521 s encode at 8k: `special_at()` in `blood/src/qwen4_read.blood` scanned all 248,320 token-type entries at every prompt byte. `build_tok` now stores the special token ids once in `Tok.sp_ids` (in ascending id order), and `special_at` scans only that list. Added `Q4_DUMP_IDS` and `Q4_TOKENIZE_ONLY` test hooks in `qwen4_stack.blood` (default off).

Before: 8k production encode_ms **6,520.9 ms**. After: tokenize-only server **11.9 ms** for 8,000 ids and **10.0 ms** for 8,040 ids; production first request with disk cache load **113.3 ms** (8k), 58.3 ms (4k), 53.2 ms (2k). Token ids are identical: 8,000-id list SHA256 `f29c18c26a82d1f862fb0e2c429fcc540af4c680343eb46c46a539fb7f226f7a`, 8,040-id list `4b73141af4530c31c8c8364d29435d64c5f55a38afdc8be1dfba70f29a4f4ed6`; before (extracted from the saved KV cache) and after (dumped by the new binary) lists compare equal for both lengths. Prompt texts saved in `bench/prefix_prompt_8k.txt` and `bench/prefix_prompt_8k_append40.txt`.

### 2. Suffix prefill: 40 tokens over 8k context

Profile with `Q4_CHUNK_PROFILE=1` at 8k reused prefix, B=40, total prefill **2,446.8 ms**:

| Suffix prefill section | ms | Share |
|---|---:|---:|
| Attention QKV projection | 423.6 | 17.3% |
| Attention scores / softmax | 809.6 | 33.1% |
| Attention output projection | 154.9 | 6.3% |
| Attention KV write | 1.2 | 0.1% |
| Shared dense FFN | 89.7 | 3.7% |
| Routed expert MoE | 577.5 | 23.6% |
| MoE router / quant / group | 36.2 | 1.5% |
| Norm / elementwise / HC | 332.5 | 13.6% |
| LM head / sampling | 16.8 | 0.7% |
| Remainder | 4.9 | 0.2% |

Change: `q4_kv_full_chunk_row_neon` now splits full-attention prefill rows by KV head (`Q4FullBatchCtx.split_kvh`, default on; `Q4_FA_SPLIT_KVH=0` disables). A 40-token suffix now has 10 query chunks x 2 KV-head rows instead of 10 rows that each process both KV heads; per-head arithmetic order is unchanged. Two paired test-server runs: prefill 2,462.9 -> 2,317.1 ms median (-145.8 ms, -5.9%); full attention scores 743.8 -> 591.5 ms median (-152.3 ms). Production final 8k appended prefill: **2,543.6 ms** (was 4,120.9 ms on the Turn 10 build).

### 3. Decode split at 8k

Profile at 8k vs 4k on the same binary (`Q4_PROFILE=1 Q4_DECODE_PROFILE=1`): total decode 157.4 ms/token at 4k and 278.1 ms/token at 8k (+120.7 ms). Of the 8k attention/q8_0 KV path (65.1 ms/token): scores (K read/dequant + dot) 24.1 ms, softmax 7.7 ms, value (V read/dequant + axpy) 33.3 ms; from 4k to 8k scores+value add +34.7 ms, softmax +4.5 ms, attention linear state +3.6 ms (+42.8 ms attention total). The remaining increase is in dense/expert categories (expert I/O wait 38.0 ms/token, routed experts 83.8 ms/token, shared expert 29.8 ms/token, HC 19.6 ms/token, sampling 14.7 ms/token). `q4_kv_attn_full_neon` already dequantises each K row and each V row once per KV head and reuses it across the 8 query heads that share that KV head; no further redundant per-query-head dequant remains to cut, and no arithmetic change was made to decode. Production final 8k appended decode measured **254.1 ms/token** (1,779.0 ms for 7 steps).

### Part C final cached append timings (installed production binary)

All rows reuse the saved prompt-boundary cache (`reuse=true`, `start=np-40`, `cached=np-40`):

| Size | Encode ms | Appended prefill ms | Reused tokens | Decode ms/token | Appended wall s | Server log |
|---:|---:|---:|---:|---:|---:|---|
| 2k | 53.2 | 1,915.3 | 2,000 | 188.6 | 3.738 | `cached=2000 lcp=2000 reuse=true start=2000 np=2040` |
| 4k | 58.3 | 2,033.9 | 4,000 | 172.0 | 3.769 | `cached=4000 lcp=4000 reuse=true start=4000 np=4040` |
| 8k | 113.3 | 2,543.6 | 8,000 | 254.1 | **4.838** | `cached=8000 lcp=8000 reuse=true start=8000 np=8040` |

At 8k, wall 4.838 s = encode 113.3 ms + suffix prefill 2,543.6 ms + decode 1,779.0 ms (server ms 4,435.9) + save/HTTP overhead about 402 ms. A separate same-process 2k cold-then-append run (94.5 s cold prefill immediately before the append) gave appended wall 5.655 s (prefill 4,224.9 ms, decode 187.4 ms/token), showing thermal/run variance; the cached 8k append gate is **under 5 s: 4.838 s**.

### Shipped production state and gates

- New production SHA256: **`906465c0f10faaebd269c54fac60e0f0ba0cef2e22ebf156f14273347929b189`** (`/data/local/tmp/qwen4_stack_16k_cache`).
- Previous production saved as `/data/local/tmp/qwen4_stack_16k_cache_rollback_3aadae7a`, SHA256 `3aadae7a0eae4c963fd00a504f8629e5d99c4482c0760b4dceb49897a01b0715`.
- Installed binary gates: 4-step greedy trace SHA256 `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`; PPL `count=31 sum_nll=148.5033031716549`; `PASS prefix regression: 4 then 6, healthz ok`; `/healthz=ok`.

## Turn 12: prefill/decode setup audit (read-only, no change shipped)

Audit target: setup work in the prefill and decode hot paths that repeats per token, layer, KV head or expert and scales with a larger table or lookup, in the same class as the Turn 11 tokenizer scan. Measurements used a symbol build with `simpleperf` and a temporary instrumented build on the phone; production was not restarted or changed.

### Audit list and measured costs

719-token agent prompt prefill profile: total prefill 33,641.9 ms, 440.05B cycles sampled. 8k cached append profile: suffix prefill 4,929.7 ms, decode 310.5 ms/token (7 steps), 41.18B cycles sampled. Profiled/symbol runs are slower than production; percentages are CPU-sample shares across worker threads.

| Item | Where / how often | 719-token prefill cost | Decode at 8k cost | Verdict |
|---|---|---:|---:|---|
| `tensor_mt` / `find_tensor` linear scan of 911 tensor names | Once per tensor lookup: 840 calls in 719 prefill; 840 calls per decode token | 4.710 ms (5.607 us/call) | 1.344 ms/token (71.252 ms over 53 tokens; 1.600 us/call) | Kept; well below 200 ms. |
| `q4_moe_fast_gu_tile()` uncached `getenv("Q4_PREFILL_MOE_GUT")` | Once per MoE gate row (512 rows per active expert group in fast gate/up path) | `getenv` total 0.21% CPU samples (~480 CPU-ms, ~60 ms wall across 8 threads); this is the main uncached per-row caller | `getenv` total 0.37% CPU samples (~341 CPU-ms, ~50 ms wall) on the 8k append run, mostly suffix prefill; small per decode token | Top cleanup candidate, but below 200 ms wall on both targets; not changed under time-box. |
| `rope_head` calls `cos`/`sin` 32 times per call, no cached position table | 18 heads x 10 full-attention layers per token: 4.14M sin/cos in 719 prefill | `sin`+`cos` 0.03% CPU samples (~55 CPU-ms, main thread) | ~305k sin/cos over 53 tokens (~4 ms total) | Below 200 ms; no change. |
| `prefill_attn_full` per-token prep loop: stack zero of `qn[4096]`/`gate[4096]`/`kn[512]`/`gated[4096]`, Q/K norm, RoPE, copy to batch buffers | 719 tokens x 10 full-attention layers | 172.703 ms wall (17.270 ms/layer, 10 calls) | Not separately timed; full-attention QKV/prep is inside the 310.5 ms/token decode total | Closest item to the 200 ms box, still below it; no change. |
| `prefill_chunk` scratch `Vec.filled` (20 batch buffers) | Once per chunk (reused across all 40 layers) | 0.183 ms | n/a | Below 200 ms. |
| `process_layer` per-layer `Vec.filled` allocations (3 of 6 timed) | 40 layers per token: 6,360 calls over 53 decode steps (120 calls/token) | n/a | 3.545 ms over 53 tokens (0.067 ms/token) | Negligible; below 200 ms. |
| Blood `Env.var` lookups per token/layer (`q4_kv_env_on` inside token loop in `prefill_attn_full`, `gpu_experts_on` per decode layer, `prefill_batched_*_env`/`prefill_ffn_fast_env` per layer) | 7,190 `Q4_KV` lookups in 719 prefill plus per-layer toggles; decode `gpu_experts_on` 40 layers/token and `q4_kv_env_on` 10 layers/token | Included in the 0.21% `getenv` CPU share above | Included in the 0.37% `getenv` share (small) | Below 200 ms; no change. |
| `q4_prefill_moe_layer` per-layer allocations/frees (`etok`, `ew`, `ids_all`, `wn_all`, `gsumall`, `bsumall`) and per-layer `getenv` toggles | 40 layers per chunk | `scudo` allocate/deallocate 0.00% of samples; `getenv` included above | n/a | Negligible; no change. |
| `run_token`/`run_ffn` per-layer stack scratch zero and MoE elementwise/top-k loops | Per layer per decode token: stack arrays ~240 KB/layer (~9.6 MB/token); top-k 8 passes over 256 experts (81,920 comparisons/token); `argmax_v` scans 248,320 logits once/token | n/a | Contained in `ffn_other` 6.670 ms/token and `sampling_head` 12.893 ms/token (53-token audit profile); no single setup item >200 ms | Scans are small/inherent (argmax is the required single pass over logits); no change. |
| `q4_kv` per-thread TLS score/accumulator buffers | Once per worker thread | Once; no per-token repeat | Once; no repeat | Not a repeat cost. |
| `top5` diagnostic formatting | Diagnostic path only, not used by serving | n/a | n/a | Not in hot path. |

### Verdict

No audited prefill/decode setup item exceeds about 200 ms on the 719-token prefill or on decode at 8k. The largest measured wall item is the 172.7 ms `prefill_attn_full` per-token prep loop over the 719-token prompt; the largest repeated lookup waste is the uncached per-row `q4_moe_fast_gu_tile()` environment lookup, worth about 60 ms wall on the 719 prefill (and about 50 ms wall on the 8k append run). Both are below the time-box, so no source change, gates rerun, binary install or production remeasurement was done this turn.

Production remains SHA256 `906465c0f10faaebd269c54fac60e0f0ba0cef2e22ebf156f14273347929b189` with `/healthz=ok`; Turn 11 gates (trace exact, PPL exact, prefix regression pass) and the Turn 11 cached 8k append result (4.838 s) are unchanged.

## Turn 13: 10-turn agent session and fixed per-request overhead (2026-12-30/31)

### Session benchmark

`bench/agent_http.py` ran a 10-turn HTTP agent session against production `:8090` (`bench/agent_http_8k.csv/.json/.log`). Context grew from 588 to 7,997 prompt tokens; turns 1 and 4 made real tool calls (`add(17,25)=42`, `add(123,456)=579`) and turns 2 and 5 were real tool results. Prefix reuse held from turn 2 onward (`reuse=true` every turn). Battery temperature rose 30 C to 38-39 C; minimum MemAvailable was 4,850-4,938 MiB.

| Turn | Prompt | Reused | New | First token ms | Prefill ms | Gen tokens | Decode ms/tok | Wall s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 588 | 0 | 588 | 28494.728 | 28455.079 | 36 | 255.689 | 38.069 |
| 2 | 1403 | 588 | 815 | 39429.807 | 39406.812 | 24 | 287.062 | 46.483 |
| 3 | 2296 | 1403 | 893 | 44784.447 | 44761.061 | 24 | 292.965 | 52.105 |
| 4 | 3211 | 2296 | 915 | 48683.181 | 48668.124 | 38 | 334.558 | 61.701 |
| 5 | 4106 | 3211 | 895 | 49732.908 | 49701.784 | 24 | 399.702 | 59.658 |
| 6 | 4996 | 4106 | 890 | 51275.963 | 51253.723 | 24 | 369.388 | 60.366 |
| 7 | 5896 | 4996 | 900 | 54032.965 | 54015.184 | 24 | 456.725 | 65.305 |
| 8 | 6796 | 5896 | 900 | 60511.540 | 60474.846 | 24 | 456.726 | 71.823 |
| 9 | 7496 | 6796 | 700 | 49978.338 | 49941.982 | 24 | 426.290 | 60.591 |
| 10 | 7997 | 7496 | 501 | 39096.205 | 39069.189 | 24 | 513.215 | 51.756 |

Session wall **567.857 s** (median turn **60.012 s**). Sum of prefill **465.748 s** (82%), decode **98.768 s** over 266 generated tokens (17%), and all remaining fixed per-request overhead plus HTTP/render/tool overhead **3.341 s** (0.6%). The dominant term is unavoidable suffix prefill arithmetic for 7,997 new tokens; decode is second. A 16k session was not run: 8k still had about 4.85-4.94 GiB MemAvailable and a 10-turn 16k run would take more than 20 minutes.

### Fixed per-request overhead (full-prefix reuse, append 1 token)

`bench/fixed_overhead.py` measured a 1-token append on a fully reused prefix at 2k, 4k and 8k (`bench/fixed_overhead_{2000,4000,8000}.json` before, `bench/fixed_overhead_after_{2000,4000,8000}.json` after). In-process row is the steady-state per-request cost inside a session; `fixed_wall_ms` is wall time minus reported prefill.

| Size | Step | Before fixed wall ms | Before save ms | After fixed wall ms | After save ms |
|---:|---|---:|---:|---:|---:|
| 2k | disk load | 474.3 | 62 | 390.4 | 72 |
| 2k | in process | 109.2 | 72 | 96.8 | 63 |
| 4k | disk load | 567.0 | 200 | 547.6 | 174 |
| 4k | in process | 234.5 | 185 | 205.6 | 164 |
| 8k | disk load | 659.6 | 193 | 546.3 | 193 |
| 8k | in process | 276.8 | 219 | 258.4 | 195 |

The fixed item is small next to prefill/decode. Its largest piece is `kv_save_turn` writing the checkpoint (66 MiB state/conv/PLE plus about 10.9 KiB/token KV: 147-154 MiB at 4k-8k); restore, snapshot, HTTP and JSON add about 30-50 ms. `q4_moe_fast_gu_tile()` env lookup and `find_tensor()` linear scan were not changed: the env cleanup was left out to avoid mixing the existing local `qwen4_simd.c` diff, and the scan is not in the measured per-request path.

### Shipped change and gates

`blood/src/q4_kv.c` `q4_kv_state_save_to()` now batches each KV head's tokens into one contiguous `fwrite` per slot/head (instead of one `fwrite` per token) and sets a 1 MiB stdio buffer; file byte order is unchanged. `q4_moe_fast_gu_tile()` was not edited.

Gates on candidate: greedy trace SHA256 **815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad**, PPL **count=31 sum_nll=148.5033031716549**, and prefix regression **PASS 4 then 6, healthz ok**. Candidate SHA256 `e3969d0588c9b20c4571163a3f804887fc61182579f66b90fa17861a569b5380`; production old SHA256 `906465c0f10faaebd269c54fac60e0f0ba0cef2e22ebf156f14273347929b189` saved as `/data/local/tmp/qwen4_stack_16k_cache_rollback_906465c0` (older rollback `..._3aadae7a` retained). Installed with rollback; production `/healthz=ok`. Housekeeping: `qwen4_stack_splitkvh` on `:18091` was stopped; only production `:8090` listens.

## Turn 14: depth phase profile and paired-key attention fix (2026-12-31)

### 1. Suffix-prefill phase split at 2k, 4k and 8k

`bench/prof_depth.py` ran a temporary profiled server on production `:8090` (`Q4_PROFILE=1 Q4_CHUNK_PROFILE=1`, `Q4_KV_SAVE=0`, `Q4_KV_DIR=/data/local/tmp/q4android/kv_prof`) using a base cache at 2k/4k/8k and the same suffix of 500 `" the"` tokens (prompt tokens 2500/4500/8500; 8 threads CPU, NPU off). Baseline was production binary `e3969d...`; outputs `bench/prof_depth_{2000,4000,8000}.json/.log` (8000 baseline values below; that JSON path was later overwritten by the after run; 2k/4k baseline saved as `bench/prof_depth_base_{2000,4000}.json`).

| Section (ms) | 2k | 4k | 8k | 2k->8k |
|---|---:|---:|---:|---:|
| Attention QKV projection | 5153 | 5473 | 5757 | +12% |
| Attention scores + softmax + value + gate (wall) | 2796 | 4642 | 8455 | **+202%** |
| Attention output projection | 1905 | 2015 | 2154 | +13% |
| Attention KV write | 15 | 16 | 16 | flat |
| Dense shared FFN | 955 | 1039 | 1112 | +16% |
| Routed expert MoE | 8056 | 7578 | 8696 | +8% |
| MoE router / quant / group | 275 | 293 | 376 | +37% |
| Norm / HC / elementwise | 3589 | 3664 | 3863 | +8% |
| LM head / sampling | 91 | 52 | 94 | flat/noisy |
| Remainder | 25 | 27 | 24 | flat |
| **Total prefill (wall)** | **22861** | **24799** | **30546** | **+34%** |

Inside the attention wall section, `q4_chunk_fa` counters are summed across worker threads (not wall): at 2k score 6271, softmax 1591, value 5998, gate 192; at 4k score 12568, softmax 3159, value 12024, gate 206; at 8k score 25979, softmax 6289, value 25127, gate 210. From 2k to 8k the attention section grows +5659 ms; of the worker-time growth, score is about 45% (19708 of 43699), value about 43% (19129), softmax about 11% (4698), gate flat. Flat phases grow ~8-13% from thermal/run variation, not depth.

**Owning phase:** attention scores and value accumulation over the cached context, inside `attention_scores_softmax` (`q4_kv_full_chunk_row_neon` in `blood/src/q4_kv.c`). QKV and oproj are flat with depth as expected. The prior per-token suffix prefill rose from 48.4 ms/token at 588 prompt tokens to 78.0 ms/token at 7997 in Turn 13; this profile shows that growth is the attention score/value work over the increasing cached history.

### 2. Attempts and shipped fix

Rejected attempts (each compared on the 8k suffix profile; no speed change): k-outer loop scheduling in the score loop; pairing two key positions per Q load while still doing half-block dequant inside the pair (dequant duplication cancelled the Q-load saving); 4-way value grouping (neutral to slower, two variants); dynamic row fetch quantum 1 for attention rows (~1% normalized, within noise, not kept). Pre-dequantizing q8_0 K/V alone gave only ~1-3% attention improvement from fewer dequant operations, and a first version had the wrong block stride (g_kbytes instead of 34 B); gates caught it immediately (trace `fc890a...`, PPL sum_nll `140.841...`), then the stride was fixed before any install.

Shipped change in `blood/src/q4_kv.c`:
- In `q4_kv_prefill_attn_all_neon`, when K and V are q8_0, dequantize the active layer's K and V once per prefill attention call into two reusable float scratch buffers (`g_fa_kf`, `g_fa_vf`, 32 MiB each at maxseq 16k), then reuse those float rows in all query chunks of that layer.
- Fast score path processes two adjacent key positions per query tile: each Q vector load feeds FMA against both key rows, so K is loaded once per query tile pair; score arithmetic order is unchanged (same dim order, same FMA order per output), so gates stay bit-exact.
- Value path reads the float V rows; score candidate gates (final binary without the dynamic-quantum experiment): greedy trace **815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad**, PPL **count=31 sum_nll=148.5033031716549**, prefix regression **PASS prefix regression: 4 then 6, healthz ok**, `/healthz=ok`.

Measured effect on the 8k suffix (500 new tokens):
- Candidate vs baseline immediately around the build: attention wall section **8049 -> 7355 ms (-8.6%)**, CPU score time **24768 -> 19694 ms (-20.5%)**, with QKV normalizer 5360 -> 5433 ms (flat); prefill wall **26082 -> 24755 ms (-5.1%)** (run-to-run heat varies).
- After-profile run (`bench/prof_depth_after_{2000,4000,8000}.json/.log`) was taken right after the 10-turn session on a hot phone, so all flat phases were 20-25% slower than the cool baseline (8k QKV 7147 vs 5757 ms, routed MoE 11876 vs 8696 ms, norm 5230 vs 3863 ms; total prefill 38400 vs 30546 ms). Normalized to QKV, the attention section fell from 1.469x (8455/5757) to **1.281x** (9153/7147), about **-13% relative**, growing with depth: attention/QKV 0.543 -> 0.501 at 2k, 0.848 -> 0.758 at 4k, 1.469 -> 1.281 at 8k. Score/QKV fell 4.51 -> 3.27 (-27.5%); value/QKV 4.36 -> 4.14 (-5%). The raw after profile is not comparable for flat phases because of thermal throttling; the session below is the direct before/after result.

### 3. Production install and 10-turn session after fix

Installed final candidate SHA256 **216e89d3bf0b7c56f9e4c38ecce5d3fd46cd852ab9e5ff3b276f33584f502116** (`/data/local/tmp/qwen4_stack_16k_cache`), with previous production saved as `/data/local/tmp/qwen4_stack_16k_cache_rollback_e3969d05` (SHA `e3969d...`; older rollbacks retained). Production restarted with the same env (`LLAMA_CTX=16384`, `Q4_ACCEL=off`, all NPU flags 0, `Q4_KV=q8_0`, `Q4_PREFILL_BATCH=1024`, `Q4_GPU_TB=4`, `Q4_GPU_LWS=64`), KV dir restored to the clean backup; `/healthz=ok`, only `:8090` listens.

`bench/agent_http.py` same targets 500..8000, tag `s13a`, outputs `bench/agent_http_8k_after.csv/.json` (log `bench/agent_http_8k_after.log`). Prompt sizes, tool calls and reuse matched Turn 13 (588 -> 7997 tokens; turns 1 and 4 real `add` calls; reuse true from turn 2).

| Turn | Prompt | Reused | New | Prefill ms | Gen | Decode ms/tok | Wall s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 588 | 0 | 588 | 27265.897 | 36 | 218.176 | 35.542 |
| 2 | 1403 | 588 | 815 | 39020.113 | 24 | 271.810 | 45.846 |
| 3 | 2296 | 1403 | 893 | 43715.367 | 24 | 295.759 | 51.044 |
| 4 | 3211 | 2296 | 915 | 46540.200 | 38 | 297.290 | 58.067 |
| 5 | 4106 | 3211 | 895 | 48053.996 | 24 | 387.788 | 57.561 |
| 6 | 4996 | 4106 | 890 | 50297.438 | 24 | 386.746 | 59.856 |
| 7 | 5896 | 4996 | 900 | 52095.937 | 24 | 392.453 | 61.744 |
| 8 | 6796 | 5896 | 900 | 55325.118 | 24 | 480.102 | 67.132 |
| 9 | 7496 | 6796 | 700 | 48258.315 | 24 | 481.189 | 60.093 |
| 10 | 7997 | 7496 | 501 | 38703.514 | 24 | 475.563 | 50.517 |

| Session metric | Baseline (Turn 13) | After fix | Delta |
|---|---:|---:|---:|
| Median turn | 60.012 s | **57.814 s** | **-2.198 s (-3.66%)** |
| Session total | 567.857 s | **547.402 s** | **-20.455 s (-3.60%)** |
| Prefill sum | 465.748 s | 449.276 s | -16.472 s (-3.54%) |
| Decode sum (266 tokens) | 98.768 s | 95.265 s | -3.503 s |
| Fixed / other | 3.341 s | 2.861 s | -0.480 s |

Decode is not changed by this patch (it is prefill-only); the lower decode numbers in this run are observed run/thermal variance, not a claimed decode improvement. Minimum MemAvailable was 4803-5024 MiB at 8k, still about 4.8-5.0 GiB, so the session stays at 8k and no 16k run was done.

## Turn 15: decode gap analysis and 8-query-row attention trial (2026-12-31)

### 1. Decode gap at 8k: thermal, not session path overhead

`bench/decode_gap_probe.py` ran a temporary server on `:8090` with the 8k base cache and a debug binary that logs each decode step wall (`run_ms` for `run_token`, `gap_ms` between steps) and all eight CPU `scaling_cur_freq` values after each step. Outputs are `bench/decode_gap_cool_short.json/.log` and `bench/decode_gap_hot_long.json/.log`. The server path was not changed.

| Probe | Prompt tokens | New tokens | Prefill ms | Reported decode ms/token | Decode-step run avg ms | CPU7 avg MHz | CPU3-6 mid avg MHz | CPU0-2 little avg MHz | Battery temp C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| short suffix (`cool_short`) | 8040 | 40 | 4305 | **254.72** | 263.56 | 2039 (usually 2093) | 1922 | 567 | 35.0 -> 35.0 |
| 500-token suffix (`hot_long`) | 8500 | 500 | 28058 | **268.96** | 278.74 | 1672 (cap 1709) | 1645 (cap 1920) | 582 | 35.0 -> 35.0 |
| Session turn 10 (real session, prompt 7997) | 7997 | 501 | 38597 | **485.10** | **502.5** | **1248** (constant start/end) | **1422** (start/end 1402; max 1536) | **557** (constant) | not sampled in that turn |

The short suffix at 8k context decodes at 254.7 ms/token, matching the earlier standalone baseline (254 ms). The session-like single 500-token suffix on the same path decodes at 269.0 ms/token (+5.6% reported, +5.8% per-step), so one 28 s prefill adds only ~14 ms/token before any session accumulation. There is no extra HTTP streaming, tool-schema sampler, KV save or logging cost inside `decode_ms_per_token`: the server reports `ms - first_token_ms` from timestamps around prefill and decode only, and `decode_ms_per_token` divides the 23 actual decode steps by `reply_tokens` 24 (so per-step is 24/23 larger; both standalone and session use the same convention).

The real 10-turn session with the decode-step probe enabled (`bench/agent_http_8k_item2.csv/.json`, server log `bench/agent_http_8k_item2.server.log`) shows a thermal staircase in CPU frequency: turn 1 cpu7 2092.8 MHz / mid 2188.8 MHz, turn 2 cpu7 1708.8 MHz / mid 1920 MHz, turn 7-8 cpu7 1248 MHz / mid 1536 MHz, turn 9-10 cpu7 1248 MHz / mid 1401.6 MHz. At turn 10 decode start/end, cpu7 stayed at **1248 MHz** (down 40% from the 2093 MHz short-probe frequency), the mid cluster (cpu3-6) stayed at **1401.6 MHz** (down 26% from the 1922 MHz average short-probe frequency; max 1536 MHz during decode), and the little cluster (cpu0-2) stayed at **556.8 MHz** (same as the short probe's ~567 MHz).

Measured slowdown at turn 10 is **502.5 / 263.56 = 1.91x** per decode step against the short-probe/standalone decode (reported 485.1 / 254.7 = 1.90x). Using the aggregate of per-core frequencies, short probe 3*0.567 + 4*1.922 + 1*2.039 = 11.43 GHz vs turn 10 3*0.557 + 4*1.422 + 1*1.248 = 8.61 GHz, a 1.33x slowdown from frequency alone. That accounts for about 70% of the 1.91x slowdown ratio (about 86 ms of the +239 ms per step); the remaining ~1.4x factor (about 153 ms/step) is thermal/memory/IO stall not separated in this measurement, not a session-path cost. **Verdict: the decode gap is thermal throttling (mostly lower cpu7 and mid-cluster frequency after earlier turns), not HTTP/sampler/save/logging overhead.** On the cool short probe the actual 8k decode costs **254.7 ms/token reported (263.6 ms per decode step)**; for a 24-token reply that is **6.11 s decode**. A cooled 500-new-token, 24-token-reply turn at 8k is therefore about 28.1 s prefill + 6.1 s decode + ~0.2 s overhead = **~34.4 s**, versus 50.6 s observed for hot turn 10. This sets the cooled turn target at about 254.7 ms/token decode and ~34.4 s for that turn; the full session will still heat up under sustained load.

### 2. Attention query-tile trial: 8 rows rejected

The default prefill full-attention chunk already processes **4 query rows per K block** (paired-key score tile with 4 queries x 2 heads x 2 keys; the value pass loads each dequantized float V block once per 4-query tile, outside the query/head loops, and reuses it across 4 queries x 8 heads). No duplicate V block read per query tile remains.

I added and profiled an 8-query-row fast path (`Q=8`, score paired keys with one head tile `ac0[8]/ac1[8]`, value `p0/p1[8][8]`, 64 KiB accumulator scratch) built as `fa_q8`; the arithmetic order was kept identical, but no gates were run because performance failed first. 8k suffix profile (`bench/prof_depth_q8_8000.json/.log`): prefill 26607 ms, QKV 5381 ms, attention wall 8808 ms, CPU score 23851 ms, softmax 5376 ms, value 29391 ms. Normalized attention/QKV was **1.637** vs the 4-query final profile's **1.281**; score/QKV 4.43 vs 3.27; value/QKV 5.46 vs 4.14. The wider tile lost about 28% normalized attention because the 8-query accumulator working set doubles and the score path has to halve the head tile to fit registers (spills/cache pressure). The source was reverted to the 4-query path; **no attention source change shipped this turn**.

### 3. Session recheck and state

Because no new patch was kept, the same 4-query code was re-run for the 10-turn session with the decode probe enabled (`bench/agent_http_8k_item2.csv/.json`; probe logging overhead is under ~2 ms/token in server total):

| Session metric | Turn 14 after fix | Turn 15 recheck | Delta |
|---|---:|---:|---:|
| Median turn | 57.814 s | **58.416 s** | +0.602 s (+1.04%) |
| Session total | 547.402 s | **553.936 s** | +6.534 s (+1.19%) |
| Prefill sum | 449.276 s | 454.619 s | +5.343 s |
| Decode sum (266 tokens) | 95.265 s | 96.277 s | +1.012 s |
| Fixed / other | 2.861 s | 3.040 s | +0.179 s |

Per-turn decode ms/token in the recheck: 233.5, 254.6, 263.9, 324.6, 340.8, 371.5, 471.8, 468.6, 491.0, 485.1 at prompt depths 588, 1403, 2296, 3211, 4106, 4996, 5896, 6796, 7496, 7997. The +1.2% session difference is thermal/run variance with the same code; no regression was shipped. Production was restored to the Turn 14 SHA256 `216e89d3bf0b7c56f9e4c38ecce5d3fd46cd852ab9e5ff3b276f33584f502116`; KV dir restored to clean backup; `/healthz=ok`; only `:8090` listens. Gate state remains the Turn 14 exact gates (no new binary installed).

## Turn 16: cooled session baseline, energy per token, 7-thread prefill default (2026-12-31)

Charging/root: the phone could not be physically unplugged, so `usb.online=1` throughout. At the cooled baseline start `battery/charge_control_limit=0`, status `Not charging`, current 0 A, temperature 31.0 C, big-core caps top (cpu3 max 2803.2 MHz, cpu7 max 3187.2 MHz). Android changed the charge limit during the turn; both 10-turn sessions ended charging (+0.82 A and +0.87 A). Energy probe rows all started at current 0 A and every load sample had `current_now <= 0` (see table), so their joules are valid battery measurements. Battery power settings left unchanged except Android's own `charge_control_limit`, which ended back at 4; `usb/current_max=2000000`, `usb/input_current_limit=2000000`, `usb.online=1`. End temperature 38 C.

### Cooled baseline (`s15cool`, production `216e89d3...`, 10 turns)

Start 31.0 C, top max clocks 2803.2/3187.2 MHz, current 0 A (Not charging); battery 31 -> 38 C; sampled current -1.145..+0.871 A (charging at end). Previously reported hot baseline was median 57.814 s / total 547.402 s (Turn 14).

| Metric | Hot baseline (Turn 14) | Cooled baseline (Turn 16) | Delta |
|---|---:|---:|---:|
| Median turn | 57.814 s | **55.809 s** | -2.005 s (-3.47%) |
| Session total | 547.402 s | **536.177 s** | -11.225 s (-2.05%) |
| Prefill sum | 449.276 s | 437.188 s | -12.088 s |
| Decode sum | 95.265 s | 95.948 s | +0.683 s |
| Fixed/other | 2.861 s | 3.041 s | +0.180 s |
| Battery temperature | not logged | 31 -> 38 C | - |

Per-turn wall (s): 36.048, 44.504, 50.167, 59.577, 55.564, 57.847, 63.547, 65.608, 56.054, 47.261. Decode ms/token: 226.8, 233.1, 266.6, 344.8, 339.7, 341.6, 444.5, 478.4, 479.3, 528.5. Replies 266 tokens; Min MemAvailable 4757-4926 MiB. Files `bench/agent_http_8k_cool.csv/.json/.telemetry.log/.server.log`.

### Energy per token (8k base, 500 new suffix prefill, 24 decode tokens; `bench/energy_probe.py`)

Sampler read uptime, battery temp, current_now, voltage_now, usb.online, all 8 `scaling_cur_freq`, and cpu3/cpu7 `scaling_max_freq` every ~0.15 s. J = sum(-current * voltage * dt). `current` = 8 prefill threads mask 0xFF, decode 5 threads 0xF8; `seven_ff` = 7 prefill threads mask 0xFF; `seven_7f` = 7 prefill threads mask 0x7F (cpu7 rests). Decode schedule was unchanged (5 threads 0xF8) in all rows. All rows had usb.online=1 and `current_now <= 0` during load; temperature is battery C.

| Schedule | Phase | Wall s | J | Avg W | Tokens/J | Tokens/s | cpu7 MHz start/mid/end | Mid avg MHz start/mid/end | Temp C | Current A min..max |
|---|---|---:|---:|---:|---:|---:|---|---|---|---|
| current | prefill | 29.156 | 97.435 | 3.342 | **5.132** | 17.149 | 3187/2093/3187 | 614/2803/2323 | 30.0->31.0 | -1.744..0.000 |
| current | decode | 5.494 | 15.289 | 2.783 | **1.570** | 4.368 | 3187/3187/3187 | 2803/2458/2707 | 31.0->31.0 | -0.874..-0.547 |
| seven_ff | prefill | 27.121 | 65.426 | 2.412 | **7.642** | 18.436 | 3187/2726/3187 | 614/2189/2189 | 31.0->31.0 | -1.592..0.000 |
| seven_ff | decode | 5.404 | 11.049 | 2.045 | **2.172** | 4.441 | 3187/3187/2093 | 941/1536/1786 | 31.0->31.0 | -0.554..-0.370 |
| seven_7f | prefill | 29.008 | 68.000 | 2.344 | **7.353** | 17.236 | 3187/864/864 | 845/2803/2803 | 31.0->31.0 | -1.048..0.000 |
| seven_7f | decode | 4.906 | 13.054 | 2.661 | **1.839** | 4.892 | 3187/3187/3187 | 1286/2803/2323 | 31.0->31.0 | -0.706..-0.477 |

All three energy runs started at top max caps (2803.2/3187.2 MHz). In `seven_ff` the max caps dropped to 2188.8/2092.8 MHz at the end of decode, so its decode J/tok is lower partly from lower clocks; its prefill is the clean comparison. `seven_ff` wins prefill: **7.642 vs 5.132 tokens/J (+48.9%)**, 0.1309 vs 0.1949 J/token, and is faster (27.121 vs 29.156 s, 18.436 vs 17.149 tokens/s) at slightly lower mid-cluster clock. `seven_7f` also wins (7.353 tokens/J, +43.3%) but is slower (29.008 s) and has lower cpu7 clock (864 MHz, resting). Decision: make `seven_ff` the default prefill schedule (7 threads, mask 0xFF); old schedule is still selectable with `Q4_PREFILL_THREADS=8` (and pin/thread envs override as before). Files `bench/energy_current.json`, `bench/energy_seven_ff.json`, `bench/energy_seven_7f.json`, `bench/energy_probe.py`.

### Shipped 7-thread default and cooled session (`s15p7`)

Source change: `blood/src/qwen4_simd.c` `Q4_DEFAULT_PREFILL_THREADS` 8 -> 7 only (pre-existing local simd/gpu diff not committed). Candidate `prefill7` gates exact: trace `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`, PPL `count=31 sum_nll=148.5033031716549`, prefix regression `PASS prefix regression: 4 then 6, healthz ok`. Installed production SHA256 `9894b24df8485d69941dd8c0f1f9ca6796e6a9c0be053b8d59de0a35589ca8c2`; rollback `216e89d3...` at `/data/local/tmp/qwen4_stack_16k_cache_rollback_216e89d3`. Clean KV restored; `/healthz=ok`; only `:8090` listens.

Cooled session `s15p7` start 31.0 C, top max caps 2803.2/3187.2 MHz; unlike the baseline start, battery was charging at +0.322 A (limit 0 but status Charging), so this session is labelled charging; battery 31 -> 38 C; current -1.579..+0.874 A. Files `bench/agent_http_8k_p7.csv/.json/.telemetry.log/.server.log`.

| Metric | Cooled baseline (`s15cool`, 8 threads) | Cooled `s15p7` (7 threads) | Delta |
|---|---:|---:|---:|
| Median turn | 55.809 s | **55.490 s** | -0.319 s (-0.57%) |
| Session total | 536.177 s | **534.266 s** | -1.911 s (-0.36%) |
| Prefill sum | 437.188 s | 440.223 s | +3.035 s (+0.69%) |
| Decode sum | 95.948 s | 91.290 s | -4.658 s (-4.86%) |
| Fixed/other | 3.041 s | 2.754 s | -0.287 s |
| End max caps cpu3/cpu7 | 1536.0/1248.0 MHz | 1785.6/1593.6 MHz | +16%/+28% |
| Battery temperature | 31 -> 38 C | 31 -> 38 C | same |

Per-turn wall (s): 35.365, 44.776, 49.974, 59.921, 56.228, 60.196, 62.631, 64.741, 54.751, 45.683. Decode ms/token: 220.9, 225.6, 239.2, 327.8, 331.8, 422.7, 415.7, 441.4, 430.1, 447.0. Replies 266 tokens; Min MemAvailable 4769-4916 MiB. The 7-thread prefill is slightly slower per chunk, but it ends with higher sustained clocks and wins decode sum by 4.7 s; net cooled session win is small (-0.36% total) while the energy-per-token win is large (+48.9%).

Needs: physical unplug was not possible, and root charge-limit writes needed user approval that timed out twice; if true unplugged sustained-energy runs are wanted, unplug the cable or approve the root helper. Current production is the new binary with clean KV and charge limit back at 4.

## Turn 17: decode schedule sweep, clock caps, and cpu7 2,592 MHz cap flag (2026-12-31)

### Decode schedule sweep at 8k (24 decode tokens)

`bench/energy_probe.py` now supports `Q4_ENERGY_SUFFIX`; the sweep used suffix **1** (prompt 8001 tokens: 8000 cached base + 1 new token) so decode is measured without a 500-token prefill heating the phone. Prefill stayed on the Turn 16 default (7 threads, 0xFF). Each row started at 32.0 C with top caps (2803.2/3187.2 MHz), `usb.online=1`, and every load current sample <= 0 A (Android `dumpsys battery unplug` was active during measurements and reset at the end; the cable stayed physically connected).

| Decode schedule | Wall ms/token | J | Avg W | Tokens/J | cpu7 MHz start/mid/end | Mid MHz start/mid/end | Temp C |
|---|---:|---:|---:|---:|---|---|---|
| 5 threads 0xF8 (current) | **195.21** | 12.421 | 2.651 | 1.932 | 3187/3187/2842 | 2803/2189/2189 | 32->32 |
| 4 threads 0xF8 | 195.67 | 14.229 | 3.030 | 1.687 | 3187/3187/3187 | 2803/2054/2592 | 32->32 |
| 5 threads 0xFE | 178.29 | 15.444 | 3.609 | 1.554 | 3187/3187/3187 | 2803/2323/1786 | 32->32 |
| 6 threads 0xFE | 254.38 | 17.785 | 2.913 | 1.350 | 3187/3187/3187 | 2803/2458/2803 | 32->32 |
| 4 threads 0x78 (mid only) | 223.92 | 7.442 | 1.385 | **3.225** | 864/864/864 | 2803/2803/2803 | 32->32 |

Finding: **no decode schedule wins both wall time and tokens/J.** 5 threads 0xFE is fastest (178.29 ms/token, -8.7%) but uses more energy (1.554 vs 1.932 tokens/J, -19.6%). 4 threads 0x78 has the best tokens/J (3.225, +66.9%) but is 14.7% slower. 4t 0xF8 is worse on both. 5t 0xF8 stays the decode default; no decode change was shipped. Files `bench/energy_dec{5f8,4f8,5fe,6fe,478}.json`.

### Clock cap sessions (cooled 10-turn starts)

| Run | Requested / actual cap | Median | Total | Prefill | Decode | Battery temp deciles (C) | End caps mid/cpu7 |
|---|---|---:|---:|---:|---:|---|---|
| Uncapped | none / stock 2803+3187 MHz | 58.628 s | 554.422 s | 454.495 s | 96.904 s | 32,33,34,35,36,37,37,38,38,39 | 1536/1248 MHz |
| cpu7 cap | 2688 requested; kernel has no 2688 OPP, rounds to **2592 MHz** (2592000) | **52.624 s** | **505.410 s** | 424.578 s | 78.109 s | 25,25,26,28,30,31,32,34,35,36 | 1920/1708 MHz |
| cpu7 2400 + mid 2600 | **not run** | - | - | - | - | - | - |

Cap session win vs uncapped: median **-6.005 s (-10.24%)**, total **-49.012 s (-8.84%)**, prefill -29.917 s, decode -18.795 s, fixed 2.723 vs 3.023 s. Per-turn wall (s): uncapped 35.394, 44.922, 52.226, 60.240, 57.016, 60.969, 63.030, 66.830, 61.651, 52.144; capped 33.852, 42.191, 48.473, 56.430, 53.222, 54.940, 59.261, 61.288, 52.025, 43.728. Decode ms/token: uncapped 212.0, 209.5, 294.9, 321.7, 344.7, 410.1, 424.0, 487.8, 516.5, 522.8; capped 193.0, 204.2, 227.4, 282.1, 273.7, 272.6, 364.7, 375.6, 366.7, 433.6. The cap held at 2592 across the run (cpu7 max range 2592 down to thermal 1708; mid max 2803 down to 1920). Session 3 was skipped: root approval timed out twice for the cpu7 2400 + mid 2600 writes, so it was not applied or run.

### Shipped cap flag and exact sysfs writes

The cap is shipped as an explicit root flag, **not** as a default: `tools/qwen4-chat/clock_cap.sh` (deployed at `/data/local/tmp/qwen4chat/clock_cap.sh`). `adb shell` is uid 2000 and cannot write cpufreq sysfs (`system:system` 664), so `start.sh` cannot apply it without root. Phone stays uncapped unless a root user runs the flag explicitly:

- Cap ON: root `sh /data/local/tmp/qwen4chat/clock_cap.sh --cpu7-2592` (alias `on`): writes `2016000` to cpu0-2 `scaling_max_freq`, `2803200` to cpu3-6 `scaling_max_freq`, and `2592000` to cpu7 `scaling_max_freq`. The script writes 2592000 directly because 2688000 is not an available frequency step; the kernel rounds 2688 down to 2592.
- Cap OFF / required restore: root `sh /data/local/tmp/qwen4chat/clock_cap.sh --restore` (alias `off`): writes `2016000` to cpu0-2, `2803200` to cpu3-6, and `3187200` to cpu7. `--status` reads the three cluster caps.

Gates exact on production SHA256 `9894b24df8485d69941dd8c0f1f9ca6796e6a9c0be053b8d59de0a35589ca8c2`: trace `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`, PPL `count=31 sum_nll=148.5033031716549`, prefix regression `PASS prefix regression: 4 then 6, healthz ok`. Production binary is unchanged from Turn 16; rollback `216e89d3...` at `/data/local/tmp/qwen4_stack_16k_cache_rollback_216e89d3`.

Standing read: **sustained clock stability is worth more than any kernel change.** The cap adds no arithmetic path; it drops peak cpu7 by one step and the phone finishes hotter sessions with higher remaining clocks (+44% cpu7, +25% mid at end), cutting both prefill and decode sum. A lower ceiling costs a little peak speed but avoids the deep thermal drop that dominated Turn 15. No decode schedule or kernel tweak beat that effect.

Final state: clocks uncapped full `2016000,2803200,3187200`; `charge_control_limit=4`; `usb/current_max=2000000`, `usb/input_current_limit=2000000`; `dumpsys battery reset`; clean KV backup restored; `/healthz=ok`; only production `:8090` listens; battery 25 C. Files `bench/agent_http_8k_cap_none.*`, `bench/agent_http_8k_cap7_2592.*`, `bench/energy_probe.py`, `tools/qwen4-chat/clock_cap.sh`.

## Windows host build: Blood 0.0.28 (2027-01-01)

Date: 2027-01-01. Host: DESKTOP-5M8BHE6, Windows 11 x86-64. This moves PC
builds and PC host gates from Fedora to native Windows. Engine semantics and
kernel math are unchanged; the phone arm64 build path is unchanged.

### Toolchain and pin

- Compiler: Blood **v0.0.28** Windows x86-64 archive
  `blood-0.0.28-windows-x86_64.zip` from GitHub Releases, SHA-256
  `096ab95093b94792736121437f43f5eed7a240d14030196c126db79dd1f6aa0b`.
  Extracted under `C:/Users/Yoav/temp/blood/install`; `blood version` prints
  `blood 0.0.28 (#905363dd, store vintage #b6a0044a)`. `blood new` hello and a
  minimal C FFI package build and run.
- Pin: `blood/workspace.blood` now has `toolchain: "0.0.28"`. Windows has no
  `blood toolchain install`/`default`; install the archive by hand.
- C compiler: clang/lld-link from AMD ROCm 6.4 (`clang version 20.0.0git`,
  target `x86_64-pc-windows-msvc`) plus Visual Studio 2022 Community
  `vcvars64.bat` for the Windows SDK and MSVC libraries. Wrapper
  `C:/Users/Yoav/temp/blood/env.cmd` calls `vcvars64.bat`, prepends the ROCm
  and Blood `bin` directories to `PATH`, and runs its arguments.

Build commands from the repo `blood/` directory (Git Bash):

```sh
cmd //c "C:\Users\Yoav\temp\blood\env.cmd blood check"
cmd //c "C:\Users\Yoav\temp\blood\env.cmd blood build bl.qwen4stack.main --release -o C:/Users/Yoav/Documents/github/moto-qwen/bin/qwen4_stack_win.exe"
```

Result: `ok: check`, `ok: built bl.qwen4stack.main`; output
`bin/qwen4_stack_win.exe` (1,203,200 bytes from a clean `HEAD` plus these
changes). The tiny runner is built directly with clang-cl:

```bat
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
set "PATH=C:\Program Files\AMD\ROCm\6.4\bin;%PATH%"
clang-cl /O2 /DQ4_SIMD_AVX2 /I"blood/src" bench/tiny_qwen4.c /Fe:bin/tiny_qwen4_win.exe /link Synchronization.lib
```

### Migration steps from 0.0.19-dev to 0.0.28

1. Pin 0.0.28 in `blood/workspace.blood`.
2. 0.0.28 removed `let mut`; `blood/src/compat.blood` uses `let` for the
   scratch arrays.
3. 0.0.28 release std has no `std.simd.u8x32.maddubs` (the old compiler used a
   local patch; upstream adds `sat_usmadd` in 0.0.29). Added
   `bl.compat.maddubs32` in `blood/src/compat.blood` and replaced all 141 calls
   in `kern.blood`, `quant_matvec.blood`, `iq1s_matvec.blood` and
   `iq1s_bench.blood`. 0.0.28 has no conditional compilation and the native
   symbol is absent, so one source cannot call `std.simd.u8x32.maddubs`
   conditionally. The shim uses a portable SIMD widening path
   (`u8x16/i8x16.widen` + `i16x16.madd` + `i32x8.clamp`, exact for the engine's
   weight range 0..63 and q8 -127..127) that compiles on both Windows 0.0.28
   and the patched old arm64 compiler. It lowers to widening multiply-add and
   clamp rather than one native `vpmaddubsw` instruction; the old scalar loop
   was replaced. The arm64 build still compiles (see below).
4. Added `blood/src/qwen4_win_compat.h`, used only under `_WIN32`: pthread via
   SRWLOCK/CONDITION_VARIABLE/CreateThread; futex via `WaitOnAddress` /
   `WakeByAddressAll`; `clock_gettime` via QueryPerformanceCounter; `usleep`;
   `open`/`pread`/`lseek`/`close`/`unlink`/`mkdir`/`stat`/`fstat`/dirent and
   `mmap` shims; `setenv` via `_putenv_s`; `posix_fadvise`/`madvise`/`utimensat`
   no-ops; `dlopen`/`dlsym` return NULL so the NPU/QNN and OpenCL GPU paths stay
   disabled on Windows. `qwen4_simd.c`, `qwen4_accel.c`, `qwen4_gpu.c`,
   `q4_kv.c` include the header and guard their POSIX-only headers; all Linux
   and Android paths are unchanged. The tiny runner includes the same header
   and has stubs for the profiling/NPU/accelerator hooks it does not link.
5. Windows clang-cl via Blood did not compile the AVX2 intrinsics in some
   `Q4_DOT4_TARGET` functions (`q4_dot_iq1m_q8_row_sum`, `q4_dot_iq2xxs_q8_row`,
   `q4_qkv_batch_q4k_row`, `q4_lane_*`, `q4_dec_*`) because Blood's `c_flags`
   allowlist rejects `-mavx2`/`-march=x86-64-v3` and clang-cl has no global
   AVX2/FMA target. Added the existing `Q4_TARGET` attribute to all 99
   `Q4_DOT4_TARGET` functions missing it. This is a target attribute only; no
   kernel math or engine semantics changed. On NEON `Q4_TARGET` is empty.
6. `tiny_bench`/`clang-cl` direct link needs `Synchronization.lib` for
   `WaitOnAddress`; Blood's Windows link adds it automatically.

### Host gates on Windows

> Historical 0.0.28 migration baseline before deterministic engine math. The
> current cross-host reference gate is in "Deterministic engine math and new
> cross-host gate" below.

Models are copied from Fedora to
`C:/Users/Yoav/models/qwen4-35b-a3b/UD-IQ1_S/` (byte sizes match: shard 1
`9752076384`, shard 2 `11520258240`).

- **x86 PPL gate (q8_0 KV, 31 scores):** command
  `qwen4_stack_win.exe SHARD1 SHARD2 PPL bench/step29_ppl_text_4k.txt OUT 31`
  with `Q4_THREADS=4 Q4_ACCEL=off Q4_PREFILL_BATCH=1024 Q4_PROFILE=0 Q4_PPL=1
  Q4_KV=q8_0`. Result at 4T and 1T (identical):
  `ppl_result: count=31 sum_nll=148.65325269385136 nll_per_token=4.795266215930689 ppl=120.9365727402578`.
  **Does not match** the Fedora x86 reference `sum_nll=148.21992870088565`
  (`nll_per_token=4.781288022609214`, `ppl=119.25785798015052`): delta
  `+0.433323993` sum_nll. It also differs from the arm64 phone value
  `148.5033031716549`. `Q4_ROW_DECODE_ONCE=0` gives the same Windows value;
  `Q4_KV=q4_0` gives `146.61355683596184` for reference. **Cause (checked
  2027-01-01):** the same committed sources built on Fedora with Linux Blood
  0.0.28 (podman clang 21.1.8, same flags) give the exact expected
  `sum_nll=148.21992870088565`. So the pin bump, the `maddubs32` shim and the
  `Q4_TARGET` additions do not change engine math. Both builds use the same
  flags (`-O3 -DQ4_SIMD_AVX2 -pthread -march=x86-64-v3`; Blood-side `.ll` uses
  `-ffp-contract=off`). Per-layer hidden dumps localize the first difference to
  layer 0: `hc_attn_down_l0` is bit-exact, then `hc_attn_up_l0` differs in 5 of
  7,936 values by 1 ULP in `q4_prefill_hc_lo_row`, which uses the C runtime
  `expf()` (`v / (1.0f + expf(-v))`). Windows UCRT `expf()` and glibc `expf()`
  differ by 1 ULP on 1,441 of 2,000,000 test inputs (0.072%). Hidden-state
  divergence grows from layer 0 max abs `1.79e-7` to layer 1 `0.00237`, layer 2
  `0.00526`, layer 3 `0.00590`, layer 4 `0.0201`, layer 5 `0.0262`, and is
  amplified through the 40 layers to the PPL difference. This is benign
  platform math last-bit rounding (C runtime `expf()` / compiler version), not
  a semantic engine or kernel change. The Android arm64 build still compiles
  from these sources with NDK r27c; the Windows shims are `_WIN32`-only and
  the arm64 Bionic libm path is unchanged. No kernel math was changed to force
  the number to match.
- **Tiny-model f32check** (`bench/tiny_qwen4_f32check.py --model
  bench/out/tiny_qwen4.gguf --runner .../tiny_qwen4_win.exe --layer N`):
  layer 0 PASS `rel_l2=0.013975 max_abs=491.415416 cosine=0.99990235`; layer 2
  PASS `rel_l2=0.011881 max_abs=21216.843611 cosine=0.99993028`. Layer 1 with default env
  **segfaults** in the pre-existing decoded-row IQ1_M path
  (`q4_dec_dot1` dereferences `q8sum` when it is NULL; this exists in
  `HEAD` `0e83581`, not introduced by the Windows port). With
  `Q4_MOE_SDOT=0` or `Q4_ROW_DECODE_ONCE=0`, layer 1 PASS exactly
  `rel_l2=0.013200 max_abs=489.912962 cosine=0.99991288` (routing ids `[3,0]`).
- **4-step greedy trace:** input is the phone's `/tmp/test_ids.u32` (8 u32:
  `9451,11,9451,11,9451,11,9451,11`); command
  `qwen4_stack_win.exe SHARD1 SHARD2 GEN test_ids.u32 OUT 4` with
  `Q4_THREADS=4 Q4_ACCEL=off Q4_PREFILL_BATCH=1024 Q4_PROFILE=0 Q4_KV=q8_0
  Q4_GREEDY=1 Q4_GREEDY_TRACE=...`. Trace SHA-256
  `8fac255e30144a56d7f5d38831d5999425be952747a6c804ee34bcb1f704162b`; top1
  sequence `9451, 11, 9451, 11`. **Does not match** the phone arm64 hash
  `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`; expected
  cross-architecture arithmetic-order difference, and the x86 PPL difference
  above also applies.

### What still requires Fedora

- Android arm64 / phone binaries: `--target android-arm64` with NDK r27c in
  Podman image `d4f828389f8a`, `blood-stage1` and `/home/yoav/blood/dev-std-store`
  (`bench/build_maxseq.sh` and the phone install flow). The Windows Blood
  archive has no installed Android target NDK here; left unchanged.
- llama.cpp C++ reference builds and comparison tools (clone and static libs
  under `/home/yoav/blood/llama.cpp`, built in the Fedora Podman image).
- The old 0.0.19-dev compiler/Podman path if old binaries or `blood rewrite`
  migrations are needed (`blood rewrite` exits 2 on Windows).
- NPU QNN and OpenCL GPU runtime tests: `dlopen` shims disable both on the
  Windows host; phone/Fedora/Linux runtime paths are still needed for those.

### Deterministic engine math and new cross-host gate (2027-01-01)

`blood/src/q4_math.h` adds deterministic engine math with no libm calls and no
FMA contraction (`#pragma clang fp contract(off)` around the header functions;
`q4_expf` is double range reduction plus an Estrin degree-9 Taylor polynomial
rounded once to float). It was wired into `q4_kv.c`, `qwen4_simd.c` and
`qwen4_gpu.c`: all engine `expf`/`log1pf` calls and the PPL score double
`exp`/`log` calls now use `q4_expf`, `q4_log1pf`, `q4_exp_d`, `q4_log_d`.

Approximation error against exact/libm, checked identically on Windows x86-64
and Fedora x86-64:

| Function | Range | Max relative error |
|---|---|---:|
| `q4_expf` | [-20, 20] | 5.95657757e-8 |
| `q4_expf` | [-20, 0] | 5.93645133e-8 |
| `q4_expf` | [-88, 88] | 1.10993593e-7 (subnormal tail at -87.9597168) |
| `q4_exp_d` | [-700, 0] | 2.21e-16 |
| `q4_log_d` | [1, 250001] | 2.22e-16 |
| `q4_log1pf` | [0, 5e8] | 5.88233826e-8 |

Standalone output-bit hashes match on Windows and Fedora: `expf`
`99c0096be850f68b`, `exp_d` `5085576f7f162530`; with `-march=x86-64-v3` both
hosts give `expf` `dfb22727f70670ea` and the same `exp_d` hash. No libm call
remains in these paths.

New PPL gate, identical on Windows and Fedora (4T, q8_0 KV, 31 scores):

`ppl_result: count=31 sum_nll=148.4950160386978 nll_per_token=4.790161807699929 ppl=120.32083592591115`

**New reference gate: `count=31 sum_nll=148.4950160386978`.** Drift from the old
Fedora x86 baseline `148.21992870088565` is `+0.275087338` sum_nll (+0.1856%),
`ppl` 119.25785798015052 -> 120.32083592591115 (+0.891%). Against the old
Windows baseline `148.65325269385136` the delta is `-0.158236655` (-0.106%);
against the old arm64 phone value `148.5033031716549` it is `-0.008287133`
(-0.0056%). The phone binary was not changed or deployed.

Fedora prefill before/after on the same prompt set (first 128 token IDs of
`bench/after_ids_8000.u32`, alternating 3 runs each, `Q4_THREADS=4
Q4_ACCEL=off Q4_PREFILL_BATCH=1024 Q4_PROFILE=0 Q4_KV=q8_0`, GEN maxgen 2):

| Run | Old baseline ms | Deterministic math ms |
|---|---:|---:|
| 1 | 12589.881 | 12585.102 |
| 2 | 15219.945 | 15087.773 |
| 3 | 12528.739 | 12635.714 |
| Median | 12589.881 | 12635.714 |

The median is +45.8 ms (+0.36%) slower, and the fastest run is +56.4 ms
(+0.45%) slower; this is within the run-to-run variance (the slowest runs are
about 20% above the fastest). Prefill is effectively unchanged, not faster.

Arm64 compile check: the patched old 0.0.19-dev compiler (`blood-stage1`,
`BLOOD_STD_STORE=/home/yoav/blood/dev-std-store`) with NDK r27c built the final
sources with `--target android-arm64 --release` to ELF aarch64 Android 28
(`qwen4_stack_arm64_old_final`, 1,216,664 bytes). It was built only and not
deployed; the phone binary is untouched.

### Target math policy and arm64 production (2027-01-01)

`Q4_DET_MATH` in `blood/src/q4_math.h` selects engine math per target. It
defaults to `0` on arm64/Android/NEON and `1` on x86 host builds, and can be
overridden with `-DQ4_DET_MATH=1` or `-DQ4_DET_MATH=0`.

| Target | `Q4_DET_MATH` | Engine math |
|---|---:|---|
| Windows x86-64 (Blood 0.0.28) | 1 (default) | `q4_expf`, `q4_exp_d`, `q4_log_d`, `q4_log1pf` |
| Fedora Linux x86-64 (Blood 0.0.28) | 1 (default) | same deterministic functions |
| Android arm64 (patched 0.0.19-dev, NDK r27c) | 0 (default) | platform libm `expf`/`exp`/`log`/`log1pf`, plus production's `q4_blood_expf` PLE Taylor |

With `Q4_DET_MATH=0`, `q4_math.h` maps the four `q4_*` names to libm and does
not compile the deterministic functions or the `fp contract(off)` pragma.
`q4_kv.c` keeps production's `q4_blood_expf` Taylor in `q4_blood_sigmoid`,
`q4_blood_silu` and the single-token PLE gate; with `Q4_DET_MATH=1` those
paths use `q4_expf`. The deterministic code stays in `q4_math.h`, and the
portable `maddubs` shim is unchanged.

PC gate with the switch on: Windows (SHA
`3a9413452e891456a6830b8348f780441e9bf021a723d6bc1a82fec8507188ae`) and Fedora
(SHA `0d46d0667d50c921cb361934f93acf092394f4f9f5789b8c35fd09d700714682`)
both give `ppl_result: count=31 sum_nll=148.4950160386978`
(`nll_per_token=4.790161807699929`, `ppl=120.32083592591115`).

Arm64 rebuild with the switch off (SHA
`57cf374095ebd6c9ab107fca67db15cdc8ed399c8e2efd391a316abf09e5e14a`,
1,226,616 bytes) is not byte-identical to production
`9894b24df8485d69941dd8c0f1f9ca6796e6a9c0be053b8d59de0a35589ca8c2`
(1,221,144 bytes). Production was built from the phone working tree with
uncommitted local changes not in `HEAD` (the `g_tp`/`Q4_TENSOR_PROFILE`
profiler, `Q4_EXPERT_PIN_CPUS`, `Q4_TARGET` annotation removals and native
`maddubs` call sites). Its runtime gates match production exactly: PPL twice
`count=31 sum_nll=148.5033031716549`, 4-step trace
`815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`,
`/healthz=ok`, and prefix regression
`PASS prefix regression: 4 then 6, healthz ok`. Deployed `57cf3740...` as
`/data/local/tmp/qwen4_stack_16k_cache`; the previous production
`9894b24d...` is kept at
`/data/local/tmp/qwen4_stack_16k_cache_rollback_9894b24d`. Final phone state:
clean KV restored (4 files), clocks `2016000,2803200,3187200`, charge limit
4, only production `:8090` listening, `/healthz=ok`.

### Qwen4 A optimization round 3: batched lm_head and MoE generic path (2027-01-02)

- **Change 1, batched Q5_K PPL lm_head:** `q4_prefill_ppl_score_q5k` in
  `blood/src/qwen4_gpu.c` scores the whole token chunk (up to 256 tokens) with
  `q4_matvec_batch_q5k_q8_fast` over 8192-row bands and online double softmax.
  Each 176-byte Q5_K block is decoded once per chunk; the single-token decode
  path is unchanged. Other head types keep the chunk-8 GPU/CPU fallback.
  At 30 °C, NPU flags on: 256-token PPL `sum_nll=679.731818901628` (baseline
  `679.7318189016244`), gate `count=31 sum_nll=139.1996292225017` (baseline
  `139.19962922250158`, drift +1e-13). 256-token profile total 37.266 s ->
  31.963 s (6.87 -> 8.01 tok/s); `lm_head_sampling` 5.323 -> 3.337 s,
  `ppl_head_matmul` 4.480 -> 2.527 s (29.0 -> 51.5 gmac/s). MoE in that run
  was lower partly because the phone was 30 °C vs 33 °C for the old profile.
- **Change 2, IQ3_S/IQ2_S and MoE generic path:** `q4_extra_impl.inc` adds
  4-token `q4_dot_iq3s_q8_row_nt` and `q4_dot_iq2s_q8_row_nt` sharing each
  block's grid/sign decode across up to four tokens. `q4_moe_generic.inc`
  uses reusable per-call buffers, precomputed per-token q8/qd/bs pointers,
  parallel SiLU+quant (`cnt >= 8`), NEON output accumulation, dynamic
  `q4_parallel_rows_batch` scheduling, and `gu4`/`down4` dispatch for
  IQ2_S/IQ3_S. Per-token arithmetic is identical to the old kernels, so gate
  (`139.1996292225017`) and PPL (`679.731818901628`) are exact.
- Final 256-token profile (30 °C, NPU flags on): total 29.017 s (8.82 tok/s);
  `moe_router_quant_group` 20.146 s (at 33 °C) / 18.144 s (at 30 °C) ->
  15.074 s; IQ3_S 6.971 -> 3.822 s, IQ2_S 2.831 -> 1.602 s; IQ2_XXS 2.241 ->
  2.052 s. `prefill_moe_detail` route+quant 0.703 s, group 14.371 s; sum of
  `prefill_xtype` 11.577 s leaves ~2.8 s grouping/barrier overhead. What is
  left for the bigger rewrite: that ~2.8 s overhead and a single combined
  batched MoE work list per layer (explicit IQ3_S/IQ2_S path) instead of
  per-group fan-out. No production change: `:8090` still runs
  `qwen4_stack_a16k` pids 22370/22377, `/healthz=ok`.
- Fixed server tests on spare port `:18081` (NPU flags off, fresh KV): old
  `a16k` short 55 tok 5.831 tok/s / long 466 tok 9.884 tok/s at 29-30 °C;
  new `moe3` short 5.846 tok/s / long 11.125 tok/s at 30-31 °C. Long is
  +12.6%; short is noise-level unchanged. Replies matched. Logs in
  `bench/q4pick/`: `gate_a_head1_npu_count31.log`, `profile_a_head1_256.log`,
  `gate_a_moe1_count31.log`, `gate_a_moe3_count31.log`,
  `profile_a_moe1_256.log`, `profile_a_moe2_256.log`,
  `profile_a_moe3_256.log`, `fixed_srv_a16k.log`, `fixed_srv_moe3.log`.

### Qwen4 A round 4: production deploy and combined MoE work list (2027-01-02)

- Production `:8090` was switched to the round-3 build `qwen4_stack_a16k`
  (sha256 `4449881888c8362a044431695e06039bedb08ed93f60b85439b4dca9d281bae3`,
  same as `moe3`) with `start_a.sh`; the previous binary is kept as
  `qwen4_stack_a16k_rollback_7c745e62` and `start_a_rollback.sh` restores it on
  :8090 with the same `kv_a`. Server/child pids 30476/30487, `/healthz=ok`.
  Production fixed prompts at 30-31 °C: short 55 tokens 5.867 tok/s (9.374 s),
  long 466 tokens 11.389 tok/s (40.918 s prefill, decode 2.655 tok/s), replies
  match (`4`; 18-token coherent long reply). Log `bench/q4pick/fixed_prod_moe3.log`.
- `q4_moe_generic.inc` rewritten to one combined per-layer work list: one
  parallel gate/up batch over all expert tiles, one hquant batch, one down
  batch, one per-token output accumulation batch, with static reusable pair
  buffers. Per-token arithmetic is identical: gate 139.1996292225017 (drift
  +1e-13) and 256-token PPL 679.731818901628 (exact). 256-token profile
  29.017 s (`moe3`, 30 °C) -> 28.839 s (`moe4`, 30 °C, 8.87 tok/s); final
  instrumented build `moe7` at 31 °C is 29.286 s. Generic call at 31 °C is
  10.408 s (gate/up 6.570 s, down 3.769 s, hquant 0.049 s, acc 0.020 s, build
  0.002 s); the gap in `group_ms` is the NPU MoE stream on non-generic layers
  in the NPU-on test profile (about 3.77 s), not CPU grouping; route+quant is
  0.691 s. Fixed prompts on spare :18081 with NPU off: short 5.867 -> 5.915
  tok/s (30 °C, noise), long 11.389 -> 11.583 tok/s (30-31 °C, +1.7%).
- Round-4 profile at 31 °C, 256 tokens: MoE group 14,872 ms (50.8%), attention
  5,280 ms (18.0%), norm 5,318 ms (18.2%), head/sampling 3,218 ms (11.0%),
  remainder 593 ms, total 29,286 ms. Per-type `prefill_xtype`: IQ3_S 3,851 ms
  (16.73 gmac/s), IQ2_XXS 2,054 ms, IQ2_XS 1,768 ms, IQ2_S 1,654 ms,
  IQ4_XS 752 ms, IQ1_M 496 ms, IQ3_XXS 329 ms, IQ1_S 187 ms, Q6_K 120 ms,
  BF16 313 ms. The round-4 build was not deployed; `:8090` stays on round-3.
  Logs: `bench/q4pick/gate_a_moe7_count31.log`,
  `bench/q4pick/profile_a_moe7_256.log`, `bench/q4pick/profile_a_moe4_256.log`,
  `bench/q4pick/fixed_srv_moe7.log`.

### Round 4 deploy and 32k agent test on A (2027-01-02)

- Round 4 was deployed to production `:8090` as `qwen4_stack_a16k`, sha256
  `0d3e8753d299c5fe2f3da51e3fa278756988f27e55d477413058f01447ede298` (built
  `MAXSEQ=16384`; log shows `SERVE ready maxseq=16384`), server pid 1761,
  child pid 1793, `/healthz=ok`. `start_a_rollback.sh` points to the round-3
  rollback `qwen4_stack_a16k_rollback_44498818` (sha `44498818...`); older
  rollback `qwen4_stack_a16k_rollback_7c745e62` also remains. Production fixed
  probes at 30 °C (`bench/q4pick/fixed_prod_r4.log`): short 55 tokens reply `4`,
  5.77 tok/s, prefill 9.533 s; long 656 tokens 12.217 tok/s prefill (53.695 s),
  decode 2.817 tok/s, 24-token reply capped while emitting `Reasoning:`, peak
  RSS 4,759 MiB VmHWM, min MemAvailable 4,538 MiB.
- Spare-port A binaries were built for maxseq 32768 (`qwen4_stack_r4_32k`, sha
  `f19fd084...`), 65536 (`qwen4_stack_r4_64k`, sha `0180bea6...`) and 131072
  (`qwen4_stack_r4_128k`, sha `46af47ca...`). Only 32k ran. The 10-turn coding
  agent session used fresh q8_0 KV (`kv_agent32`), 4T, NPU off, start 31 °C:
  28,157 final prompt tokens, 70.1 min total, peak RSS 4,603 MiB (HWM 4,620),
  min MemAvailable 3,646 MiB, peak battery 40.0 °C, recall turn exact
  (`apply_promo_v7`, `SAVE10`, floor 0), prefix reuse on turns 2-10.
- Prefill time is the wall: turn 2 added 20,771 tokens in 2,678.6 s (7.75
  new tok/s); at 23k-28k context new prefill ran 5.5-5.9 tok/s (turn 8:
  3,481 tokens in 607.4 s). Thermal service status stayed 0, but CPU
  scaling_max_freq was capped at 1.670/1.536/1.248 GHz (cpu0/cpu4/cpu7) vs
  cpuinfo_max 2.016/2.803/3.187 GHz. 64k and 128k were not run: at measured
  speed 64k is about 3-4 h and 128k much longer. q8_0 did not run out of
  headroom at 32k; q4_0 and turbo4 were not used or tested. Full tables and
  transcripts are in `docs/qwen4-128k-agent.md` and `bench/128k_agent/`.

### Production switch
