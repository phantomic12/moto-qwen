# Ternary MoE models for rtwo (research, 2026-12-27)

Research only. No phone access, no phone changes. Hardware and budgets are from
`docs/ternary-models.md`, `docs/ternary-capability.md`, `docs/compute-budget.md`
and `docs/qwen4-35b-phone.md`: Motorola Edge+ 2023 (`rtwo`, Snapdragon 8 Gen 2,
Hexagon v73 NPU with native int4, **7.13 GiB RAM** shared with Android, about
**3.85 GiB available**, keep **6 GB for weights**, UFS 4.0, CPU flash paging at
about **470 MB/s**). Current baseline per token: Qwen4-35B-A3B reads **1.80 GB**
(decode), and dense Ternary-Bonsai-2-9B reads **2.00 GB** (`PTQ1_0`) or
**2.56 GB** (`Q2_0`) of **all** weights every token.

Question: which **ternary-trained sparse MoE** reads fewer bytes per token than
the dense 9B and fits rtwo? A sparse MoE reads only the shared path plus the
active experts, and {-1, 0, +1} weights map exactly into int4 (no weight loss
on the v73 NPU), so a ternary MoE is the shape Yoav asked for.

## Answer first

**No ternary MoE found is both under 6 GB and clean enough for agent use.**
The best one that fits and runs is **Maple-Preview 20B-A1B** (deepgrove):
trained ternary, 20.21B total / 1.49B active, 256 experts top-8, 131K context,
MIT, **4.98 GB** `TQ1_0` file, in mainline llama.cpp, and already measured on
rtwo at about **24 tok/s** up to 65K context. Its active int4 estimate is about
**0.77 GB/token** (about **0.39 GB/token** stored, about **2.56 GB/token** for
the dense Bonsai 9B). But on rtwo its output control is **broken**: it rambles,
repeats code and emits fake tool calls (`docs/ternary-models.md`, measured
section). So Maple wins on bandwidth and speed, and fails on agent quality.

The more capable ternary MoEs (Millie-1.1-35B-A3B, Nemotron 30B-A3B, edama
31B-A3B, Millie-2 177B-A6.7B, T-Qwen3.8-Flash-Next 37.8 GB core) are all **over
6 GB**. Millie-1.1 was measured on rtwo: correct answers and clean stops, but
**0.3 gen tok/s**, 190-284 GB flash reads and 17-45 LMK kills at every context.

## Ranked table (candidates that fit the 6 GB weight rule)

"Bytes/token at int4" is an estimate for the NPU path: active params x 0.5 byte
+ about 3% scales, no embeddings/head adjustment. "Bytes/token at 2 bit" is
active params x 0.25 byte + 3%. "Stored bytes/token" is what a CPU runtime
really reads at the stored format. "Total size" is the real HF blob bytes.

| Rank | Model | Params total / active | Experts | Bytes/token int4 est. | Bytes/token 2 bit est. / stored | Total size | Training | Capability evidence | rtwo fit | License | Link |
|---:|---|---|---|---:|---|---|---|---|---|---|---|
| **1** | **Maple-Preview 20B-A1B** (deepgrove) | 20.21B / 1.49B | 256, top-8, 24 layers, 3:1 SWA-512:GA, 131K ctx | **~0.77 GB** | ~0.38 GB / **~0.39 GB** stored (`TQ1_0` + Q4_K head; ~126 MB active experts) | **4,984,016,416 B (4.98 GB)** `maple-preview-TQ1_0-head-Q4_K.gguf` | Trained ternary (19.58B of 20.21B ternary, ~1.65 bpw) | Vendor: LCBv6 75.1, AIME 26 87.5, HMMT 78.8, GPQA-D 73.5, avg 78.7 vs Qwen3.5 35B-A3B 82.9. Card: "reasoning focus, may underperform agentic". Independent KL vs BF16 0.0511, top-1 91.9%. **Measured on rtwo:** 55 prompt / 24 gen tok/s (4k-65k, q4_0 KV), 131K works, but **output control broken** (rambles, repeats, fake tool calls); 0-5 LMK kills | **Yes by size** (4.98 GB, expert pool ~4.04 GB, dense ~1.0-1.3 GB). Speed proven. No pager needed; file mostly in page cache. Agent use blocked by broken output control. | MIT | [GGUF](https://huggingface.co/deepgrove/maple-preview-GGUF) |
| **2** | **Maple-Preview 20B-A1B pruned vocab** (nmint727) | same body 20.21B / 1.49B | 256, top-8, 131K ctx, vocab 151,936 -> 96,000 (EN/Code/JP/CJK) | ~0.77 GB | ~0.38 GB / **~0.32 GB** (Q4_K head 110.6 MB) or **~0.26 GB** (TQ1_0 head 41.5 MB, WIP) | **4,688,148,288 B (4.69 GB)** `maple-preview-pruned-Q4_K.gguf` | Same trained-ternary weights, vocab sliced + **head-only KL QAT** (frozen body); zero-retraining slice is bit-exact on kept tokens | Same body as Maple; card says pruning/head QAT preserve upstream capability and add no agentic training. Head traffic cut 175.0 MB -> 110.6 MB (Q4_K) or 41.5 MB (TQ1_0 WIP) | **Yes by size**, 0.3 GB smaller and 10-23% faster on PC (GTX 1060). Same output-control risk as Maple. Card targets `maple-engine` (CUDA); llama.cpp use needs the remapped tokenizer patch | MIT | [GGUF](https://huggingface.co/nmint727/Maple-Preview-20B-A1B-pruned-GGUF) |
| **3** | **Bombe-LFM2.5-24B-A2B v0** (thenukegun10x) | ~24B / 2.45B | 64, top-4, 40 blocks (30 short-conv + 10 GQA), 131K ctx | **~1.26 GB** | ~0.63 GB / ~0.56-0.8 GB stored (1.84 bpw) | **5,515,420,736 B (5.52 GB)** `Bombe-LFM2.5-24B-A2B-v0-SDHT-TQ1_0_128.gguf` | Post-training: fitted ternary `TQ1_0_128` + smooth discrete Hartley transform + selective precision + **quantization-aware distillation** (not from-scratch ternary) | Vendor-local vs BF16 LFM2.5-24B: IFEval strict prompt 83.55 vs 94.27 (-10.7 pp), IFBench strict prompt 49.33 vs 74.67 (-25.3 pp), ARC-C chat 56.57 vs 80.29 (-23.7 pp), WinoGrande 52.64 vs 57.54. Card: "substantial room to improve instruction following, exact tool calls and task accuracy"; tool calls not tested | **Yes by size** (5.52 GB), 131K verified. **Runtime gap:** needs `llama.cpp-SDHT` fork, tested only CUDA/HIP; no Android arm64 build. Weak agent quality | LFM Open License v1.0 (card `other`/lfm1.0) | [GGUF](https://huggingface.co/thenukegun10x/Bombe-LFM2.5-24B-A2B-v0-GGUF) |
| **4** | **UDream-1.0-Base RCO 1.58-bit** (AntonDziuin) | 4.14B / ~1.44B | MoE, 32 experts, 22 layers + 4 global BF16 NoPE layers, 32K ctx | **~0.74 GB** | ~0.37 GB / ~0.52 GB stored (2.84 bpw file 1.47 GB) | **1,472,848,448 B (1.47 GB)** `UDream-1.0-Base-RCO-1.58bit-Q2_0-FWHT.gguf` | QAT ternary {-1,0,1} g=128 with blockwise FWHT rotation + KL distill (17.7M tokens); 4 global layers stay BF16 | Vendor: UK held-out PPL@1K 17.76 vs 16.42 BF16, KL 0.1927, top-1 76.37%, NIAH 48/48 up to 16K, 75% at 32K. **Base model** (no chat), Ukrainian/English, academic MCQA near chance in earlier notes | **Yes by size** (1.47 GB), fits with lots of RAM left. Not agent-ready quality. Needs custom `udream-rco-1.58bit` llama.cpp fork (no upstream support, no Android prebuilt); FWHT rotation | Apache-2.0 | [GGUF](https://huggingface.co/AntonDziuin/UDream-1.0-Base-RCO-1.58bit-GGUF) |
| 5 | MiniCPM5-15B-A2.5B Bonsai-style ternary Q2_0 (dionaditya) | 15B / 2.5B | MoE (MiniCPM5, 160E top-16) | ~1.29 GB | ~0.64 GB / 4.68 GB file | 4,684,640,288 B (4.68 GB) | **Pure PTQ** ternarization + folded Hadamard (no QAT in this file) | **Collapsed:** PPL 74,640 vs BF16 8.801, greedy gibberish. QAT follow-up (48 steps, 25k tokens) still PPL 13,225 vs 18.72 teacher. Card says "not a usable model" | Size fits (4.68 GB), **quality unusable** | `other` | [GGUF](https://huggingface.co/dionaditya/minicpm5-bonsai-ternary-gguf) |
| 6 | OLMoE-1B-7B-0125-Instruct ternary TQ1_0 (tarekfurthy) | 7B / 1B | 64, top-8, 16 layers, 4K ctx | ~0.52 GB | ~0.26 GB / 2.33 GB file | 2,327,007,360 B (2.33 GB) | Post-training ternary experts only (data-free quant) | **Broken:** PPL 28.22 vs FP16 9.15 (3.08x worse) | Size fits, **quality unusable**; needs patched fork with rotation | Apache-2.0 | [GGUF](https://huggingface.co/tarekfurthy/OLMoE-1B-7B-0125-Instruct-ternary-tq1_0) |

## Larger / not fitting the 6 GB weight rule (same fields, for the record)

These are real, trained-ternary (or ternary-quantized) MoEs, but the file is over
6 GB or the measured speed on rtwo is unusable. None fits the weight budget.

| Model | Params total / active | Experts | Bytes/token int4 / 2 bit (est.) | Total size | Training | Capability evidence | rtwo fit | License | Link |
|---|---|---|---:|---|---|---|---|---|---|
| **Millie-1.1-35B-A3B-Ternary** (LLMs For All) | 35B / 3B | 256, top-8, Qwen3.6-35B-A3B, long ctx | ~1.55 GB / ~0.77 GB | **8,310,684,160 B (8.31 GB)** (+0.30 GB vision) | **Recovery-trained** ternary (~90% of weights ternary per earlier notes; fixed weight codes + trained group scales, paper 2611.41874; custom `Q4_sym`/`Qt_sym` types; not raw PTQ) | Vendor: MMLU-Redux 91.62 vs 93.94, HumanEval+ 90.24 vs 93.29, GPQA-D 75.76 vs 86.36, IFBench loose 62.0 vs 68.33; SWE-bench Verified 55.8% (ternary 9GB variant). **Measured rtwo:** clean answers and stops, but **7 prompt / 0.3 gen tok/s**, 190-284 GB flash reads, 17-45 LMK kills at every context 1K-131K | **No:** 8.31 GB > RAM; custom fork; measured unusable | Apache-2.0 | [HF](https://huggingface.co/llmsforall/Millie-1.1-35B-A3B-Ternary) |
| **Millie-35B-A3B-7GB** (LLMs For All, older) | 35B / 3B | 256, top-8, Qwen3.5-35B-A3B (from Agents-A1), 262K ctx | ~1.55 GB / ~0.77 GB | **6,297,417,760 B (6.30 GB)** | Low-bit expert compression at ~1.2 bits/weight; card does **not** say binary ternary {-1,0,+1} | No benchmark table on card | **No:** 6.30 GB is just over the 6 GB rule and reads more than the 3.85 GiB available; needs Millie llama.cpp fork | Apache-2.0 | [HF](https://huggingface.co/llmsforall/Millie-35B-A3B-7GB) |
| **Millie-2-Ternary** (LLMs For All) | ~177B / 6.7B | Qwen3.8-Flash-Next MoE, 262K ctx | ~3.45 GB / ~1.73 GB | **36,892,250,112 B (36.89 GB)** (+0.55 GB MTP) | Ternary routed experts + ternary n-gram embeddings, recovery-trained (Millie 2 paper 2611.41874) | No benchmark table on this card; designed for Millie Runtime expert streaming | **No:** 36.89 GB, streaming runtime | Qwen Community License 1.0 | [HF](https://huggingface.co/llmsforall/Millie-2-Ternary) |
| **Ternary Nemotron 3.5 Lightning 30B-A3B** (Nota AI) | 30B / 3B | 128, top-6 + shared, 52 Mamba-2+MoE blocks, 262K | ~1.55 GB / ~0.77 GB | **9,472,656,320 B (9.47 GB)** | Post-training ternary + recovery training | Vendor 7-task avg 83.82 vs 93.80 BF16; GSM8K 89.31/95, HumanEval 90.85/96.34; independent oMLX HumanEval 81% | **No:** >6 GB, Mamba+MoE graph has no QNN path | OpenMDW-1.1 | [GGUF](https://huggingface.co/boro64/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF) |
| **edama-petit-0.1-31b-a3b-roleplay-ja-ternary** (StudioYebisu) | 31B / ~3B | NemotronH hybrid, 23 MoE layers, top-6, engram | ~1.55 GB / ~0.77 GB | **11,960,624,918 B (11.96 GB)** + 0.56-0.57 GB engram adapters | Sequential block-64 ternary GPTQ + KL self-distillation (not full QAT); all 23 MoE layers ternary, shared/attn distilled | Vendor (all on held-out JP RP): KL 0.0722, top-1 match 83.90%, top-5 99.23%, PPL 4.159 vs 4.270 v1, 10/10 JP scenarios. Japanese roleplay only; no agent/tool evidence | **No:** 11.96 GB, Edama Studio engine (CUDA/AVX2), not ARM | Apache-2.0 | [HF](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-ternary) |
| **T-Qwen3.8-Flash-Next** (TernaryNet) | Qwen3.8-Flash-Next MoE (~6.7B active) | MoE, 262K core, 28.8 GB n-gram table | ~3.45 GB / ~1.73 GB | **37,806,475,264 B (37.81 GB)** core + **28.80 GB** n-gram | Composed/compressed: 96% three- or five-level weights, **not** pure trained ternary; TernaryNet llama.cpp fork | Vendor: mean of 6 benchmarks 92.76 vs original 93.77 (98.9%), RealWorldQA 84.0 vs 85.9; 160 tok/s on RTX PRO 6000 | **No:** 37.81 GB core + 28.8 GB n-gram, fork-only | Qwen Community License 1.0 | [HF](https://huggingface.co/TernaryNet/T-Qwen3.8-Flash-Next-GGUF) |
| **T-DeepSeek-V4.1-Flash-1214** (TernaryNet) | DeepSeek V4.1 Flash MoE | MoE (hybrid n-gram/engram) | n/a | **~210.1 GB** (5 shards, 44976871712 + 44601922688 + 39805787136 + 110595290592 + 1941889856) + 8.51 GB dspark + 0.97 GB mmproj | Quantized/compressed (TernaryNet fork) | Card not read in full; too big for rtwo | **No** | MIT | [HF](https://huggingface.co/TernaryNet/T-DeepSeek-V4.1-Flash-1214-GGUF) |
| **T-Inkling2-Mini** (TernaryNet) | 26B / 3.4B | 128, top-8, looped, 1M ctx | ~1.75 GB / ~0.88 GB total int4 ~13 GB | **7,776,561,984 B (7.78 GB)** | Trained ternary (TernaryNet) | Vendor 17-bench avg 82.92 vs 84.68 original; GPQA 85.2, IFEval 92.0 | **No:** 7.78 GB > 6 GB, fork only (previously listed) | Apache-2.0 | [HF](https://huggingface.co/TernaryNet/T-Inkling2-Mini-GGUF) |
| **T-Qwen4-35B-A3B / Ternberry / MonkeyPuzzle / ManniX Coder / Slomin Potato / Tdamre Bonsai-3 / Scion-35B-A3B / Ternii Qwen3.6-35B / OrneryD hybrid / Vaachas 30B / kabcnd Flint-40B / FesarovLab Huihui / Qwen3.6-35B tq3a / Qwen3-Next-80B-A3B / Maple-Pro** | 20-80B MoE | 128-512 | >1 GB | **6.35-37 GB** (all >6 GB) | Trained ternary, ternary quant, or composed | See `docs/ternary-models.md` (Millie, Maple, Cat-Q, tq3a, MonkeyPuzzle, Nota) and `docs/ternary-capability.md` (Ternberry, ManniX, Tdamre, Scion) | **No:** over 6 GB; most need forks | MIT / Apache-2.0 / other | [Ternberry](https://huggingface.co/aidevgen/Ternberry-Qwen4-35B-A3B-Ternary-GGUF), [MonkeyPuzzle](https://huggingface.co/MonkeyPuzzle/MonkeyPuzzle-Qwen4-35B-PTQ1.0-Ternary), [ManniX](https://huggingface.co/ManniX-ITA/Qwen4-27B-A3B-Coder-Ternary-GGUF), [Scion](https://huggingface.co/SkyIsNotGreen/Scion-35B-A3B), [T-Qwen4](https://huggingface.co/TernaryNet/T-Qwen4-35B-A3B-GGUF), [Potato](https://huggingface.co/Slomin/Qwen4-35B-A3B-Potato-Ternary), [Ternii](https://huggingface.co/Ternii/Qwen3.6-35B-A3B-TR2.25-G-GGUF), [Flint](https://huggingface.co/kabcnd/Ternary-Flint-40B-GGUF), [Vaachas](https://huggingface.co/VaachasLabs/Ternary-Vaachas-1.0-30B-GGUF), [Maple Pro](https://huggingface.co/madebywest/maple-pro) |
| **LFM2.5-8B-A1B-Ternary-Hybrid / LFM2.5-24B-A2B ternary MLX / LFM2-24B-A2B Cascadia / NemoChonk Nano 95B-A7B / NemoChonk Flash 422B-A24B / Tdamre Bonsai-3.1/3.2 95B-A7B** | 8-422B | 32-256 | n/a | **5.49-24.65 GB** | Mixed or not ternary; see notes | See notes | **No:** over 6 GB except Cascadia, which is not ternary | various | [Cascadia 8B](https://huggingface.co/ZTFlynn/LFM2.5-8B-A1B-Cascadia-ternary3), [hybrid](https://huggingface.co/milk-vc/LFM2.5-8B-A1B-Ternary-Hybrid), [MLX](https://huggingface.co/Jakevin/LFM2.5-24B-A2B-abliterated-ternary-mlx), [NemoChonk](https://huggingface.co/TernaryNet/T-NemoChonk-Nano-95B-A7B-Preview-GGUF) |

### Notes on the strange entries

- **Millie-1.1 ternary evidence:** the repo card says it is compressed from
  Qwen3.6-35B-A3B with custom tensor types `Q4_sym_g16_sq8_sg8` and
  `Qt_sym_ms_g32_sq4_sg8`. The card itself does not print "ternary" or "90%" on
  the lines we read; the **~90% ternary** and recovery-training claim comes from
  `docs/ternary-models.md`, the Millie 1.1 blog, and paper 2611.41874. So it is
  a trained/recovered ternary MoE, not raw PTQ, but not a clean from-scratch
  1.58-bit training.
- **Millie-35B-A3B-7GB** stores experts at "~1.2 bits per weight" and does not
  claim ternary {-1, 0, +1} on the card. Treat it as low-bit compressed, not a
  proven ternary MoE.
- **Millie-2-Ternary** is ternary for routed experts **and** the n-gram
  embeddings; 177B total, 6.7B active.
- **edama-petit** is a Japanese roleplay model; its benchmarks are JP
  roleplay-only, so do not read them as agent capability.
- **Bombe-LFM2.5-24B-A2B** is the only fitting MoE with full published local
  benchmarks (ifeval/IFBench/ARC/WinoGrande with the BF16 baseline on the same
  harness), and they show large loss (-25 pp IFBench strict prompt). Tool calls
  are "outside this suite"; card warns "experimental v0 ... substantial room to
  improve instruction following, exact tool calls and task accuracy".
- **Cascadia LFM2.5-8B-A1B** (5.49 GB) is named "ternary3" but the card says a
  spline manifold + per-band LUT at **5.18 bits/weight** (0.647 bytes/weight).
  That is not ternary {-1,0,+1} (it is 5 bits, not 2), uses its own Cascadia C
  runtime, and got 1.72 tok/s decode on a 12-thread Jetson Thor CPU. Not a
  ternary MoE; do not count it.
- **LFM2.5-8B-A1B-Ternary-Hybrid** is 9.55 GiB packed (>6 GB), only odd layers
  ternary, and the card says quality drift and that a full ternarization
  collapsed.
- **Live check note:** every file above returned HTTP **206** on a range GET
  from `https://huggingface.co/<repo>/resolve/main/<file>` on 2026-12-27
  (Maple, pruned Maple, Bombe, Millie-1.1, Millie-7GB, Millie-2, Maple Pro,
  Nemotron 30B-A3B, MiniCPM5, hybrid LFM, Cascadia, edama, T-Qwen3.8,
  T-DeepSeek, T-Inkling2, T-Qwen4, OLMoE, UDream). All public, `gated: false`
  (checked on API for the checked repos; T-Qwen4/T-Inkling2/T-DeepSeek/T-Qwen3.8
  also `gated: false`).

## Bytes read per token next to the dense Bonsai 9B

Dense Ternary-Bonsai-2-9B reads **all** 2.00 GB (`PTQ1_0`) or **2.56 GB**
(`Q2_0`) every token.

| Model | Active params | Stored read/token (CPU) | int4 read/token (NPU est.) | 2-bit read/token (est.) | Gain vs dense Bonsai 9B (2.56 GB stored) |
|---|---:|---:|---:|---:|---:|
| **Dense Ternary-Bonsai-2-9B** | 8.95B (all) | **2.00-2.56 GB** | ~4.48 GB (all, > 3.5 GB window) | ~2.00-2.56 GB | 1x |
| **Maple-Preview 20B-A1B** | 1.49B | **~0.39 GB** (`TQ1_0`, Q4_K head) | **~0.77 GB** | ~0.38 GB | **~6.6x less** stored / 3.3x less int4 |
| **Maple pruned (Q4_K head)** | 1.49B | **~0.32 GB** | ~0.77 GB | ~0.38 GB | **~8x less** |
| **Maple pruned (TQ1_0 head, WIP)** | 1.49B | **~0.26 GB** | ~0.77 GB | ~0.38 GB | **~10x less** |
| **Bombe LFM2.5-24B-A2B** | 2.45B | ~0.56-0.8 GB (1.84 bpw) | ~1.26 GB | ~0.63 GB | ~3-4.5x less |
| **UDream 4.14B MoE** | ~1.44B | ~0.52 GB (2.84 bpw file 1.47 GB) | ~0.74 GB | ~0.37 GB | ~5x less |
| **Millie-1.1-35B-A3B** (too big) | 3B | ~0.7-0.8 GB ideal, **190-284 GB/run measured** (thrash) | ~1.55 GB | ~0.77 GB | ideal 3.3x; real phone thrash |
| **Qwen4-35B-A3B today** | ~3B | **1.80 GB** measured | n/a | n/a | 1.4x (baseline pager) |

Why Maple reads so little: only 0.612B of expert weights (8 of 256 x 24 layers)
are active, at ~1.65 bit that is about **126 MB**; the rest is the small dense
path and the output head (175 MB Q4_K unpruned, 110.6 MB pruned, 41.5 MB with
pruned TQ1_0 head). At int4 on the NPU the active weights would be ~0.77 GB
because int4 is 4 bits even when the values are ternary; int4 matters there only
for NPU speed, not for least bytes.

## Engine gap: what each top pick needs

The Blood engine supports the Qwen4 graph and our cached Qwen4 weights
(`docs/ternary-capability.md`). None of the ternary MoEs below is that graph.

- **Maple-Preview 20B-A1B:** `maple` architecture (24 layers, 256 experts
  top-8, 3:1 SWA-512:GA, TQ1_0/TQ2_0 group-scale int kernels, Qwen2-style
  tokenizer with 151,936 vocab). Not in Blood today; mainline llama.cpp has it
  (PR #27000) and our Android llama.cpp build (commit `30b3543c9`) already
  loads it, so the fast path is llama.cpp + a model-download entry, no engine
  rewrite. For Blood it needs a new MoE graph (router + top-8 gather + expert
  GEMM), SWA/GQA hybrid mask and the TQ1_0 kernel.
- **Maple pruned vocab:** same graph, plus a remapped tokenizer/vocab (96,000)
  and a patched GGUF; the card targets `maple-engine` (CUDA). For llama.cpp it
  needs the tokenizer remap patch verified on arm64. Q4_K head 110.6 MB or the
  WIP TQ1_0 head (needs ternary LM-head GEMV).
- **Bombe LFM2.5-24B-A2B:** `lfm2moe`-family graph with gated short
  convolutions, 64 experts top-4, plus the custom SDHT transform and
  `TQ1_0_128` type in `llama.cpp-SDHT`. Tested HIP/CUDA only; would need an
  Android arm64 CPU build of that fork (not available), and an SDHT inverse
  transform in the kernel. Weak quality makes this not worth porting yet.
- **UDream 4.14B MoE:** custom `udream` hybrid SWA/NoPE MoE graph, 32 experts,
  blockwise FWHT rotation, BF16 protected layers; only in
  `antondziuin/llama.cpp` `udream-rco-1.58bit` branch (no upstream, no Android
  build). Not agent-capable (base model, Ukrainian), so low priority.

**QNN on v73 as-is: no for all of them.** From `docs/ternary-models.md` (QAIRT
2.53, v73): int4 static weights are per-tensor/per-channel for FullyConnected,
MatMul and 1x1 Conv2D, and block-wise int4 (A16W2) is v81+ only. A ternary
group scale (one FP16 scale per 64 or 128 weights) is not per-channel; it needs
either a matmul split per group or a lossy per-channel approximation. And
**dynamic MoE routing (top-8 of 256, top-4 of 64/top-6 of 128) is not a QNN
op**: each expert would have to be a separate static graph with routing on the
CPU around QNN calls. On top of that, Maple's SWA/GQA is fine but its router and
gather are not; Bombe's short conv + SDHT and UDream's FWHT + NoPE bridge have
no native QNN op. So **no candidate converts to a QNN graph on v73 as it is**;
the NPU int4 win is still unproven for ternary MoEs until an expert-split graph
and group-scale split are built.

## Sources

- Maple: [deepgrove GGUF](https://huggingface.co/deepgrove/maple-preview-GGUF),
  [pruned variant](https://huggingface.co/nmint727/Maple-Preview-20B-A1B-pruned-GGUF),
  [Maple Pro](https://huggingface.co/madebywest/maple-pro),
  [maple-engine](https://github.com/neuralmint/maple-engine).
- Bombe: [thenukegun10x Bombe v0](https://huggingface.co/thenukegun10x/Bombe-LFM2.5-24B-A2B-v0-GGUF),
  [llama.cpp-SDHT](https://github.com/Thenukegun10x/llama.cpp-SDHT).
- UDream: [AntonDziuin UDream RCO 1.58bit](https://huggingface.co/AntonDziuin/UDream-1.0-Base-RCO-1.58bit-GGUF).
- MiniCPM5 ternary prototype: [dionaditya](https://huggingface.co/dionaditya/minicpm5-bonsai-ternary-gguf).
- OLMoE ternary: [tarekfurthy](https://huggingface.co/tarekfurthy/OLMoE-1B-7B-0125-Instruct-ternary-tq1_0).
- Millie: [1.1](https://huggingface.co/llmsforall/Millie-1.1-35B-A3B-Ternary),
  [7GB](https://huggingface.co/llmsforall/Millie-35B-A3B-7GB),
  [2 Ternary](https://huggingface.co/llmsforall/Millie-2-Ternary),
  [paper 2611.41874](https://arxiv.org/html/2611.41874v2).
- edama-petit: [StudioYebisu](https://huggingface.co/StudioYebisu-ship-it/edama-petit-0.1-31b-a3b-roleplay-ja-ternary).
- TernaryNet: [T-Qwen3.8-Flash-Next](https://huggingface.co/TernaryNet/T-Qwen3.8-Flash-Next-GGUF),
  [T-DeepSeek-V4.1-Flash](https://huggingface.co/TernaryNet/T-DeepSeek-V4.1-Flash-1214-GGUF),
  [T-Inkling2-Mini](https://huggingface.co/TernaryNet/T-Inkling2-Mini-GGUF),
  [T-Qwen4-35B-A3B](https://huggingface.co/TernaryNet/T-Qwen4-35B-A3B-GGUF).
- Nota Nemotron: [boro64 GGUF](https://huggingface.co/boro64/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF),
  [Nota MLX](https://huggingface.co/nota-ai/Nemotron-3.5-Lightning-30B-A3B-Nota-Ternary-MLX-1014).
- LFM2.5 variants: [Cascadia ternary3](https://huggingface.co/ZTFlynn/LFM2.5-8B-A1B-Cascadia-ternary3),
  [milk-vc hybrid](https://huggingface.co/milk-vc/LFM2.5-8B-A1B-Ternary-Hybrid),
  [Jakevin MLX](https://huggingface.co/Jakevin/LFM2.5-24B-A2B-abliterated-ternary-mlx).
- Budgets and measured rtwo numbers: `docs/ternary-models.md`,
  `docs/ternary-capability.md`, `docs/compute-budget.md`,
  `docs/qwen4-35b-phone.md`.
- HF API checks on 2026-12-27: search (`ternary`, `bitnet`, `1.58`, `TQ1_0`,
  `TQ2_0`, `moe`, `mixture-of-experts`, `PTQ1_0`) plus tag filters; all listed
  files range-GET 206. No model was downloaded and no phone run was done.
