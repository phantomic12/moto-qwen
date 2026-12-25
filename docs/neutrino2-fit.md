# Neutrino-2 as the fallback for Qwen4-35B-A3B on rtwo: fit check

Research date: 2026-12-25. Research only. No Blood changes, no phone runs, no
downloads. This doc answers whether FermionResearch/Neutrino-2 is a sane
fallback if Blood's Qwen4 tuning does not reach a usable speed.

Sources used (all read on 2026-12-25):
- Neutrino-2 model card: <https://huggingface.co/FermionResearch/Neutrino-2>
- Neutrino-2 release post: <https://fermionresearch.com/research/neutrino-2>
- Neutrino-2 `config.json`: <https://huggingface.co/FermionResearch/Neutrino-2/blob/main/config.json>
- Fermion llama.cpp fork (`fermion-fv5`) and `FORK_NOTES.md`:
  <https://github.com/fermionresearch/llama.cpp>,
  <https://github.com/fermionresearch/llama.cpp/blob/fermion-fv5/FORK_NOTES.md>
- Third-party port `danslo/neutrino2-vulkan` and its `FORMAT.md`:
  <https://github.com/danslo/neutrino2-vulkan>,
  <https://github.com/danslo/neutrino2-vulkan/blob/main/FORMAT.md>
- Inkling-2-Mini (base model) card: <https://huggingface.co/thinkingmachines/Inkling-2-Mini>
- Qwen4-35B-A3B card: <https://huggingface.co/Qwen/Qwen4-35B-A3B>
- Independent RTX 4080 test (Miya-Gadget, 2026-12-25):
  <https://miyagadget.page/en/blog/2026/12/25/neutrino-2-rtx4080-claims-check-en>
- Fermion head-to-head chart transcription (One AI API Key, 2026-12-24):
  <https://oneaiapikey.com/resources/blog/neutrino-2-vs-qwen4-35b-a3b>
- Qwen4 phone facts: `docs/qwen4-35b-phone.md`, `docs/ternary-models.md`.

## 0. Short answer

- **Intelligence:** close, but a little below Qwen4-35B-A3B. On Fermion's own
  nine-benchmark harness, Neutrino-2 (4.80 GB) scores 86.97% against Qwen4 at
  16 bits at about 86.4%: **+0.6 points on average, but -3.4 on MMLU-Pro and
  -8.3 on GPQA-Diamond**, and better on IFEval (+9.7), MBPP+ (+5.6), HumanEval+
  (+2.4) and MATH-500 (+0.8). An independent test on an RTX 4080 found
  Neutrino-2 **3.3 points below Qwen4 on common items**. This is a small
  intelligence drop on general knowledge/science, not an astronomical one.
- **Android:** no working path today. Fermion's runtime has no Android build.
  The FV5 Fork does not run Neutrino-2 (it is for the Neutrino-0.6B/8B
  Qwen3-geometry models). The only working CPU path for Neutrino-2 is the
  third-party `danslo/neutrino2-vulkan` patch, at ~0.6 tok/s on an x86_64
  desktop CPU, never built or tested for arm64/Android. It would be a new
  bring-up, not a download and run.

## 1. Intelligence next to Qwen4-35B-A3B

### 1.1 What each card publishes

Qwen4-35B-A3B card (`huggingface.co/Qwen/Qwen4-35B-A3B`) publishes: GPQA 86.9,
DeepSWE v1.1 61.8, Terminal Bench 4.1 21.2, FrontierCode-AA 16.1, NL2Repo 51.7,
Work360 42.9, APEX-Agents 59.0, AA-Briefcase 1486 Elo, AutomationBench 57.9,
HealthBench Professional 47.4, Chartography 27.8, VideoIndex 52.9.

Neutrino-2's card publishes nine: MATH-500 98.40, GSM8K 96.36, HumanEval+ 93.29,
MGSM 89.78, IFEval (prompt-strict) 89.65, MMLU-Pro 82.20, GPQA-Diamond 78.79,
BFCL (single-turn) 78.06, MBPP+ 76.19. Average 86.97% (official 19.53 GB
Inkling-2-Mini: 88.01%, 98.8% retained).

**The two cards share only one benchmark: GPQA-Diamond.** Qwen4 card 86.9 vs
Neutrino-2 78.79 = **-8.11 points** for Neutrino-2. Note Qwen's 86.9 is
self-reported (card does not state the source for that row).

### 1.2 Closest proxy: the same nine benchmarks on both

Fermion says it ran Qwen4-35B-A3B at 16 bits on its own nine-benchmark harness
(release post text: "beats Qwen4-35B on sandboxed coding and instruction
following"). The per-benchmark numbers are read from the chart in that post,
transcribed by One AI API Key on 2026-12-24 (secondary source; the release post
text itself only states the win, not every value). Fermion's harness uses
11,689 prompts, a 30,000-token thinking budget, prompt-strict IFEval.

| Benchmark | Neutrino-2 (4.80 GB) | Qwen4-35B-A3B (16-bit) | Gap (Neutrino - Qwen4) |
|---|---:|---:|---:|
| IFEval (strict) | 89.7 | 80.0 | **+9.7** |
| MBPP+ | 76.2 | 70.6 | **+5.6** |
| HumanEval+ | 93.3 | 90.9 | **+2.4** |
| MATH-500 | 98.4 | 97.6 | **+0.8** |
| GSM8K | 96.4 | 96.5 | -0.1 |
| MGSM (11 languages) | 89.8 | 90.3 | -0.5 |
| BFCL (single-turn) | 78.1 | 79.0 | -0.9 |
| MMLU-Pro | 82.2 | 85.6 | **-3.4** |
| GPQA-Diamond | 78.8 | 87.1 | **-8.3** |
| Average | 87.0 | 86.4 | +0.6 |

Caveats: Qwen4 was 16-bit (113.6 GB), not the 21 GB IQ1_S the phone uses; the
harness is Fermion's, and the 9-test average weights a 164-question test like
the 3,641-question BFCL. Qwen4 rows on this harness are from Fermion, not Qwen.

### 1.3 Independent check (RTX 4080, 2026-12-25)

Miya-Gadget ran both on the same shuffled items (Neutrino-2 `fermion-research
0.3.29`, thinking budget 4,096; Qwen4 UD-Q5_K_XL on llama.cpp; common items
only, fewer items for Qwen4):

| Benchmark | Common items | Neutrino-2 | Qwen4-35B-A3B | Gap |
|---|---:|---:|---:|---:|
| GSM8K | 277 | 96.4 | 95.7 | +0.7 |
| MATH-500 | 112 | 94.6 | 99.1 | -4.5 |
| MMLU-Pro | 81 | 76.5 | 82.7 | -6.2 |
| Average | | | | **-3.3** |

The same test measured Neutrino-2 against its own card: GSM8K 97.2 (+0.8),
MATH-500 94.7 (-3.7), MMLU-Pro 78.3 (-3.9), with a shorter thinking budget than
the card.

### 1.4 Third-party index proxies

- Artificial Analysis Intelligence Index: Qwen4-35B-A3B = 25 (Qwen cites AA;
  also listed as 24.7 on aggregators, source AA). Inkling-2-Mini (Neutrino-2's
  base) = 20.1 on its own card. Neutrino-2's AA Index is **not published
  (unknown)**. If the 98.8% average retention carries over, the proxy is ~20,
  i.e. about 5 points below Qwen4. That is a guess.
- Epoch AI ECI: Qwen4-35B-A3B = 151, Inkling-2-Mini = 151 (tie). Epoch has no
  Neutrino-2 row (unknown).
- LongBench v2 (base Inkling-2-Mini card): 66.9 vs Qwen3.8-27B 52.3. No Qwen4
  number for LongBench v2 was found.

**Verdict for Qwen4's level:** a little below Qwen4, not a large drop. It is
close on math, coding and instruction following, and weakest on science and
knowledge (GPQA-Diamond -8.3, MMLU-Pro -3.4). Weakest points are exactly where
the base model card itself warns of weaker factual recall.

## 2. Agentic and long-context fitness

### 2.1 What Neutrino-2 / Inkling-2-Mini architecture is

From the Inkling-2-Mini card, HF blog and `FORMAT.md`:
- 24 stored layers; the middle 12 layers (6-17) run 3 times with shared
  weights = 48 layer applications per token. 128 experts, top-8 per token.
  26.4B total, 3.4B uniquely active, **~5.4B effective active per token**
  (each extra loop pass adds ~1.0B).
- Attention: GQA, 24 Q heads, 8 KV heads, head dim 128. Of 24 layers, **20 use
  a 1,024-token sliding window and 4 are global** (layers 5, 11, 17, 23; one
  per 6-layer block). Learned relative-position bias, learned sink, output
  gate; full-attention layers use dynamic key and value convolutions (HF blog).
- Context: Inkling-2-Mini supports 1M; Neutrino-2 `config.json` and manifest
  list **131,072 max** (`max_position_embeddings: 131072`). Fermion-KV
  compresses the KV cache: 0.85 GB compact / 4.48 GB FP16 at 131K on the card.

Qwen4-35B-A3B (card, `docs/qwen4-35b-phone.md`): 40 layers in 10 blocks of
3x Gated DeltaNet + 1x sparse attention (indexer top-2048 tokens above 2048);
256 experts top-8+1 shared; 3B active; 20B n-gram table; native 1M context;
10 full-attention layers, 2 KV heads.

### 2.2 Tool calling and instruction following

- BFCL single-turn: Neutrino-2 78.06 vs Qwen4 79.0 on Fermion's harness (tie,
  -0.9); Qwen4 independently 79% on CArouter (394/500). Neutrino-2 is at
  least Qwen4's level on single-turn tool calls. **Multi-turn BFCL for
  Neutrino-2: unknown** (not run on the card or found elsewhere).
- IFEval (prompt-strict): Neutrino-2 89.65-89.7 vs Qwen4 79.9-80.0 (CArouter
  432/541; Fermion 80.0). Neutrino-2 is clearly ahead on strict instruction
  following.
- Collider: Fermion Collider (Apache-2.0 Hermes-based agent with MCP support)
  works with Neutrino-2, but runs against the local OpenAI API, not on a
  phone.

### 2.3 Long prompts and multi-turn risk

- Local window is only 1,024 tokens; 20 of 24 layers cannot see further than
  that. Four global layers carry all long-range memory. This is the same
  family of design as Qwen4's sparse attention (top-2048) and DeltaNet, but
  Qwen4 has 20,000+ token blocks and 1M context; Neutrino-2 stops at 131K.
- Measured recall is good at 131K under Fermion's runtime: RTX 4080 test found
  6/6 needles at ~126K tokens with Fermion-KV defaults (and 6/6 at 32K);
  Fermion reports 6/6 needles at 131K. Base Inkling-2-Mini card: LongBench v2
  66.9%, MRCR 8-needle 256K-512K 46.4%, GraphWalks BFS 256K 69.7% (beyond
  Neutrino-2's 131K cap).
- The base model card lists these limitations explicitly: **"degraded
  performance in long multi-turn conversations"**, repetitive reasoning /
  long reasoning loops (especially when debugging code; Fermion added a
  thinking-loop circuit breaker and recommends output and turn caps), and
  agentic reliability (less reliable at following project conventions; may
  take destructive actions without confirmation). This is the biggest
  multi-turn agent risk, bigger than the context window.
- On the phone specifically, even the 131K promise needs 4.48 GB FP16 KV or
  0.85 GB Fermion-KV; Fermion-KV is a closed compiled binary, so a phone would
  not get it.

**Multi-turn agent verdict:** single-turn tool use and instruction following
are fine (equal to or better than Qwen4). Long multi-turn sessions would
suffer: 131K cap, 1,024-token local window in 20/24 layers, and documented
loop and long-conversation degradation in the base model.

## 3. Can it actually run on rtwo (Snapdragon 8 Gen 2, ~7.13 GiB RAM, 3.85 GiB
available, Android, no CUDA/Metal)?

### 3.1 Fermion official runtime

- Supported: Apple silicon Macs (Metal 4 + ARM64 NEON CPU binaries shipped in
  `fermion-research`) and Linux/Windows x86_64 with an NVIDIA GPU. The model
  card says Windows 10/11, Turing or newer, 8 GB+ VRAM; Fermion's quickstart
  search result also says Linux x86_64, Ampere or newer, 16 GB+ (the two
  Fermion pages disagree slightly; both were seen). No Android, no arm64
  Linux, no Vulkan, no NPU.
- The "arm64 NEON path" is the macOS Apple-silicon CPU path (17.3 tok/s on an
  M5). It is **not** an Android/ARM Linux build. There is no public Android
  package, and the kernels are closed source.
- Weights files: `neutrino-2-mac.weights` 4,841,920,896 B (4.84 GB),
  `neutrino-2-server.weights` 4,795,427,584 B (4.80 GB); no GGUF, no
  safetensors.

### 3.2 FermionResearch/llama.cpp fork (`fermion-fv5`) and FV5/FV5B

- FV5 (id 43, block 256, 104 B = 3.25 bpw) for attention/MLP linears; FV5B
  (id 44, block 256, 260 B = 8.125 bpw) for embedding/output.
- Scope: **Neutrino-0.6B and Neutrino-8B only** (TRTC v4 five-value ternary
  containers, stock Qwen3 geometry). The fork's base is upstream llama.cpp
  `d67c0b41` (2026-07-25), before the looped `inkling2_loop` architecture
  existed. It has **no Neutrino-2 GGUF and cannot load the looped graph**.
  Neutrino-8B's GGUF is 4.09 GB; Neutrino-2 has no official GGUF (unknown if
  one will come; as of 2026-12-24 none published).
- Backends: CPU and CUDA. CPU `ggml_vec_dot_fv5_f32` / `fv5b_f32` is
  **portable scalar C with an AVX2 fast path inside**; `FORK_NOTES.md` says
  "no `arch/*/quants.c` or `arch-fallback.h` churn". So there is **no NEON
  fast path** for FV5/FV5B; on arm64 it would fall to scalar code and be
  slow. Activation type is raw F32 (`vec_dot_type = F32`), not Q8, which
  costs more CPU time.
- Android build: in principle yes (it is llama.cpp CMake; `-DGGML_CUDA=OFF`,
  Android NDK arm64 like the Qwen4 build in `docs/qwen4-35b-phone.md`), but
  it was **not tested** on Android and, more importantly, it does not support
  Neutrino-2 at all.

### 3.3 Third-party `danslo/neutrino2-vulkan` (packed Neutrino-2)

- Unofficial port, MIT, one commit, 2026-12-24. Patches llama.cpp v1.1.1
  (which already has `inkling2_loop` graph support) with a new operation
  `ggml_mul_mat_id_tb` for the packed trellis experts, **for CPU and Vulkan**.
- Packed GGUF: README says "writes a 6 GB GGUF" (another site says 5.2 GB;
  README is the primary source). Dense variant: 18.6 GB, runs on stock
  `inkling2_loop` llama.cpp.
- Speed: packed 38 tok/s generation, 710 tok/s prefill on Radeon 8060S
  (Strix Halo, Vulkan); dense 36 / 750. **CPU path: correct but slow, about
  0.6 tok/s** (x86_64 Linux desktop). Tested on one x86_64 Linux machine,
  needs Nix or manual patch + `-DGGML_VULKAN=ON`, and requires the
  `fermion-research` wheel only for the converter. Weights are still under
  Fermion Community License 1.1.
- ARM/Android: the patch adds CPU and Vulkan code; the CPU path uses generic
  llama.cpp CPU ops plus the new trellis-decode op. It is **not tested on
  arm64 or Android** and no NEON version is mentioned. It should compile with
  the NDK in principle, but speed on a phone is **unknown** and almost
  certainly far below 0.6 tok/s (phone cores are slower than a Strix Halo
  CPU, and the op is scalar/trellis decode with rotation).
- Other ports: a `JLuethe/snapdragon-x2-neutrino` NPU backend exists for
  Snapdragon X2 under ARM64 Linux (no CPU fallback); `incoai/splash` PR #1489
  adds native Neutrino-2 support (platform unknown). Neither targets rtwo.

### 3.4 Memory on rtwo

Neutrino-2 is 4.80 GB packed. rtwo has ~3.85 GiB available (`docs/qwen4-35b-phone.md`),
so even the full packed file does not fit resident, before KV cache or
runtime. It would need mmap streaming from `/data` like Qwen4, or a pager.
KV at 131K is 4.48 GB FP16 (card); Fermion-KV (0.85 GB) is closed and Mac/NVIDIA
only. Active compute per token is 5.4B effective parameters (3 loop passes)
vs Qwen4's 3B active, and there is no GPU/NPU kernel for the packed format.

**Android CPU verdict:** no working CPU path on ARM today. The only proven
CPU path is the x86_64 `danslo` patch at ~0.6 tok/s. An arm64/Android build is
untested and would need the trellis-decode op optimized with NEON; no speed
number exists.

## 4. What a phone bring-up would honestly need

Options, smallest to largest:

1. **Port the `danslo` llama.cpp patch to Android arm64 (most realistic).**
   Build the patched llama.cpp v1.1.1 with the NDK for arm64-v8a (the same
   toolchain/commands used for Qwen4 in `docs/qwen4-35b-phone.md`), run the
   packed 6 GB GGUF with CPU only. Size: **days** to get a build running (CMake
   + NDK, no Vulkan on rtwo unless Adreno Vulkan path is attempted; note the
   port's Vulkan kernel requires integer-dot-product support, rtwo Adreno 740
   support unknown). Then **days to weeks** for a NEON version of the rotation
   + trellis decode, and a Qwen4-style pager for the 4.8 GB file if mmap page
   faults are the bottleneck. Expected speed: far below 0.6 tok/s initially;
   target unknown.
2. **New Blood backend for `inkling2_loop` + trellis weights.** Needs: looped
   core with 3 passes and gated messages, 20 sliding-window + 4 global layers
   with relative-position bias, sink, output gate, dynamic key/value convs,
   128-expert top-8 MoE, rotated trellis expert decode. Size: **weeks to
   months**; larger than Qwen4 because Blood already has Qwen4's geometry but
   nothing for inkling2_loop or the trellis codec.
3. **Ask Fermion for an Android/ARM Linux build.** Not available; runtime is
   closed; no timeline.

Verdict: do not count Neutrino-2 as a cheap fallback for the phone. Blood's
Qwen4 path is already 4 t/s; Neutrino-2 on rtwo is at best a new engine
project.

### 4.1 Trying it on Yoav's Windows PC first

- Model card: runs on Windows 10/11 with a Turing-or-newer NVIDIA GPU and
  8 GB+ VRAM (16 GB+ holds the full 131K context per the card). Install
  PyTorch with CUDA first (`pip install torch --index-url
  https://download.pytorch.org/whl/cu126`), then `pip install -U
  fermion-research`, then `fermion chat neutrino-2`. Fermion's quickstart
  snippet also lists Linux x86_64, Ampere or newer, 16 GB+; so with an
  Ampere-or-newer 16 GB card he meets both statements. Windows support is
  stated on the model card but no Windows speed number was found (unknown).
- Speed on a 16 GB Ampere card: expected fast, not slow. Measured points:
  RTX 4080 32 GB (modded): 106.5 tok/s decode, 3,816 tok/s prefill at 32K;
  RTX 3090 rented: 201.7 tok/s total across 8 requests; Fermion quickstart:
  about 40 tok/s single-stream on A100/L4 short context. This is roughly
  10-50x the phone's current 4 t/s.
- VRAM caveat: the independent RTX 4080 test measured peak VRAM increase of
  19,766 MiB at 32K and 25,602 MiB at 131K, well above the card's 8 GB/16 GB
  guidance (may include upfront reservation). On a 16 GB card, 32K context may
  be tight; start at short/32K context and watch VRAM.
- Downloads: 4.80 GB weights + 136 MB draft head + pip packages; small next to
  the 21 GB Qwen4 download.

## 5. Final verdicts

- **Intelligence:** a little below Qwen4-35B-A3B, not a large drop (-3.4
  MMLU-Pro, -8.3 GPQA-Diamond vs Qwen4 16-bit on Fermion's harness; +0.6 avg;
  -3.3 avg on independent common items; ahead on IFEval, MBPP+, HumanEval+).
- **Android feasibility:** no working ARM/Android path today; the only working
  CPU path is the x86-only `danslo` patch at ~0.6 tok/s, so rtwo would need a
  new NDK build + NEON trellis kernels (days-weeks), not a drop-in.
- **PC trial:** do it first; on a 16 GB Ampere Windows PC with `fermion
  install` it should be fast (~40-100+ tok/s short context expected), with
  VRAM at 32K+ context and Windows support unverified.
- **What to test next:** on the Windows PC, run `fermion doctor`, then compare
  Neutrino-2 and the phone's Qwen4 IQ1_S on the same 20-30 agent, tool-calling,
  science and long-prompt tasks, record tok/s and peak VRAM at 8K/32K, and
  test multi-turn tool loops for repetition. Only if that trial shows it is
  clearly better than the phone Qwen4, build the `danslo` patch with the
  Android NDK on Fedora and run 16 tokens at 512 context on rtwo to get the
  first real arm64 tok/s number.
