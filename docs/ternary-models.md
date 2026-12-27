# Ternary models for the rtwo phone (research, 2026-12-22; MoE update)

Research only. No phone access and no changes to the phone. Hardware facts are from
`docs/qwen-fit.md` and `docs/qwen4-35b-phone.md`. Current baseline: Qwen4-35B-A3B,
**6.0 tok/s** (2.5 GB expert cache, LRU, 4 threads, 128 tokens), **10.7 tok/s**
CPU-only ceiling with expert reads off (section 11.6). Pager storage rate measured:
37.3 MB/token misses cost 0.079 s/token, about **470 MB/s** effective; CPU token
time 0.093 s. So `time/token ≈ 0.093 s (or scaled CPU time) + missed_bytes / 470 MB/s`.
All speed numbers below are estimates, not measured on rtwo, except where marked
measured.

**Capability pointer (2026-12-27):** see `docs/ternary-capability.md` for the
most capable ternary model that runs on rtwo (pick: **Ternary-Bonsai-2-9B**,
trained ternary, 2.00 GB PTQ1_0 / 2.56 GB Q2_0, MMLU-Redux 86.95, BFCL v4 Mobile
78.02, 262K ctx; runner-up on capability is Bonsai 2.5 27B at 5.99 GB, which
is too dense/large to run at usable speed).

**Ternary MoE pointer (2026-12-27):** see `docs/ternary-moe.md` for the fresh
search for ternary-trained sparse MoEs that fit rtwo. No ternary MoE found is
both under 6 GB and clean for agent use. Best fitting pick: **Maple-Preview
20B-A1B** (20.21B / 1.49B active, 256E top-8, 4.98 GB TQ1_0, MIT; ~0.39 GB
stored / ~0.77 GB int4 per token vs 2.56 GB for dense Bonsai 2 9B; measured
24 tok/s on rtwo but broken output control). Pruned-vocab variant is 4.69 GB
and ~0.26-0.32 GB/token. Larger trained ternary MoEs (Millie-1.1, Nemotron
30B-A3B, edama 31B-A3B, Millie-2, T-Qwen3.8-Flash-Next) are all over 6 GB.

**Measured pointer (commit `e67ea92`):** Maple-Preview 20B-A1B ran on the rtwo at
about **55 prompt / 24 gen tok/s up to 32k** context (q4_0 KV), got one **0-kill run
at 98k**, and its **output control is broken** (rambles, repeats code, fake tool
calls). Full numbers and logs are in the measured section at the end and in
`patches/pager-run/maple/results/`.

**Millie measured pointer:** Millie-1.1-35B-A3B-Ternary also ran on rtwo with a
plain `llama-cli` built from its custom runtime fork. It is much slower than
Maple or the Qwen4 pager (**about 7 prompt / 0.3 gen tok/s**), kept its output
control clean in three tests, and caused **17-45 LMK kills at every tested
context**, so it had **no 0-kill context**. Full numbers and logs are in the last
section and in `patches/pager-run/millie/results/`.

## Int4-on-NPU shortlist (2026-12-25)

Question: which ternary-trained models run best as **int4 on the Hexagon v73 NPU** (not on
CPU pager speed). Facts used: the NPU has native int4 MatMul/FC; our QAIRT 2.53.0.261127
test on the model head ran W4A16 in 10.75 ms vs 19.05 ms for W8A16 (about 1.8x, see
`docs/npu-accel.md`). Working window is about **3.5 GB** next to Android. Ternary weights
(-1, 0, +1) fit int4 exactly, so a true ternary model has **no weight-side quant loss** at
int4. Bytes at int4 below are **estimates**: params x 0.5 byte (4 bits) plus about 2-4%
for group scales; embeddings/heads and any F32/BF16 protected layers add more.

QAIRT 2.53 converter limits that decide the verdicts:
- int4 static weights are supported per-tensor and per-channel for **FullyConnected,
  MatMul and 1x1 Conv2D** (`out_channels > 32`) on v73. Block-wise int4 (`A16W2`,
  `BW_BLOCK_MAPPED`) is **v81+ only** per the 2.53 release notes, so it is **not** on v73.
- A ternary group scale (one FP16 scale per 64 or 128 weights, along the input row block)
  is **not** a per-channel scale. It cannot be folded into one activation scale because
  the scale changes per output row block. Options: split the matmul per group (2 matmuls
  per 128 inputs) and apply the scale after each int matmul, or approximate with one
  per-channel scale (lossy on large scale spread). Per-tensor scale (BitNet `i2_s`) folds
  cleanly.
- Standard transformer ops (MatMul, add/mul, RMSNorm, SiLU, RoPE) decompose to supported
  ops. **Gated DeltaNet / linear-attention state paths, SSM/Mamba, Conv1D short conv, and
  blockwise Hadamard rotations have no native QAIRT 2.53 op** and are not listed in the
  supported-ops table, so those graphs do not convert as-is.

Fresh HF check 2026-12-25: every repo below is public (`gated: false`) and every listed
file returned HTTP 206 on a range GET (file exists, not 404). New finds since 2026-12-22:
`ManniX-ITA/Qwen4-27B-A3B-Coder-Ternary-GGUF` (24.8B trained-ternary routed experts, QAD,
13.78 GB PTQ1_0), `lavendercomputing/Muse-Glimmer-1.5-30B-Ternary-GGUF` (7.03 GB PTQ1_0,
distilled), `aidevgen/Ternberry-Qwen4-35B-A3B-Ternary-GGUF` (17.27 GB split, license
`other`), `litert-community/Ternary-Bonsai-2-2B` int4 `.litertlm` (2.15 GB, Android
GPU/CPU; NPU not supported per card). Ternix-9B still has **no** weights or runtime (HF
search for `Ternix` returns nothing).

| Rank | Model | Params | Bytes at int4 (est.) | Dense/MoE | Scale layout | QNN fit verdict (v73, QAIRT 2.53) | Phone fit verdict (3.5 GB window) | License | Link |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **Ternary-Bonsai-2-4B** (PrismML) | 4.21B dense (+0.33B vision, optional) | **~2.17 GB** | Dense, hybrid 3 linear-attn : 1 full-attn, 262K | Trained ternary {−1,0,+1}; one FP16 scale per 128 weights (+ F32 norm/state path); litert card confirms 1 scale/128 and exact trits | **Needs graph rewrite:** MatMul/MLP convert, but Gated DeltaNet linear-attention state path (`ssm_alpha`, `ssm_beta`, F32) has no QNN op. Not as-is. | **Yes** by size (2.2 GB + KV). Best quality/size of the true-ternary dense set. | Apache-2.0 | [GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf), [litert int4 2B](https://huggingface.co/litert-community/Ternary-Bonsai-2-2B) |
| 2 | **Boole-1.7B** | 1.7B dense, Qwen3-1.7B arch, 16K-40K ctx | **~0.90 GB** | Dense, standard Qwen3 | **1-bit binary** ±1 (not ternary); Q1_0 GGUF block FP16 scale (128 weights). Binary fits int4 exactly. | **Best as-is chance:** plain Qwen3 ops (MatMul, RMSNorm, SiLU, RoPE) decompose to supported ops; only group scales need per-group matmul split or per-channel approximation. | **Yes**, smallest, leaves RAM for KV. | Apache-2.0 | [GGUF](https://huggingface.co/precision-numerics/Boole-1.7B-GGUF), [model](https://huggingface.co/precision-numerics/Boole-1.7B) |
| 3 | **Triolet-1.7B** (LISNlab) | 1.7B dense, LFM3 hybrid, 262K | **~0.90 GB** | Dense, conv + sliding/full attention | Trained ternary (4-stage QAD from LFM3-1.7B); TQ2_0/Q2_0 block scale (64 weights, FP16) / PTQ1_0 128 | **Needs rewrite:** 1D short conv (`conv_L_cache=7`) must be reshaped to Conv2D and the conv state handled; not as-is. | **Yes** by size. 67.3% mean vs 78.8% teacher; stronger than BitNet and Bonsai-2-2B on its 9-bench run. | LFM Open License v1.0 | [HF](https://huggingface.co/LISNlab/Triolet-1.7B), [TQ1_0 GGUF](https://huggingface.co/mradermacher/Triolet-1.7B-GGUF) |
| 4 | **BitNet b1.58 2B4T** | 2.4B dense, 4K ctx only | **~1.25 GB** | Dense, Llama-like (ReLU^2, RMSNorm) | **Trained from scratch at 1.58 bit**; `i2_s` per-tensor scale (folds cleanly); TQ2_0 64-block scale | **Fits converter ops well** (MatMul + square Mul + RMSNorm); 4K KV only. Per-tensor scale is the cleanest layout. | **Yes** by size. Old/small: 36.1% on Triolet's 8-bench table; 4K ctx limits agent use. | MIT | [HF](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T) |
| 5 | **Ternary-Bonsai-2-2B** | 2.1B dense (+0.33B vision) | **~1.10 GB** | Dense, Qwen3.5 hybrid linear/full attention | Trained ternary; 1 scale per 128 weights (litert card checked every tensor); litert int4 file 2.15 GB including int8 embed + fp16 vision | **Needs graph rewrite** for Gated DeltaNet linear attention, same as 4B. | **Yes** by size. 62.3% mean (per Triolet card), below 4B. Ready `.litertlm` int4 is GPU/CPU only; NPU not supported. | Apache-2.0 | [HF](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf), [litert int4](https://huggingface.co/litert-community/Ternary-Bonsai-2-2B) |
| 6 | **Falcon3-7B-Instruct-1.58bit** | 7B dense, 32K ctx | **~3.60 GB** (just over window) | Dense, Llama arch | Trained ternary (TII); TQ2_0 blocks / `i2_s` original; edge emb/head requantized Q4_K/Q6_K in GGUF | **Clean ops** (Llama: MatMul, RoPE, SwiGLU, RMSNorm); scale split as above. | **Borderline:** 3.6 GB + KV + Android exceeds the 3.5 GB window; 2.28 GB TQ2_0 file is 2.06 bpw, not int4. | Falcon LLM License | [TQ2_0 GGUF](https://huggingface.co/mouddane/Falcon3-7B-Instruct-1.58bit-TQ2_0-GGUF), [base](https://huggingface.co/tiiuae/Falcon3-7B-Instruct-1.58bit) |
| 7 | **UDream-1.0-Base RCO 1.58-bit** | 4.14B MoE (32 experts, 22 layers), 32K | **~2.5 GB** (2.07 ternary + 0.47 BF16 protected) | MoE + 4 global BF16 NoPE layers | QAT ternary g=128 with **blockwise FWHT rotation**; Q2_0 64-block scale | **Skip:** MoE dynamic routing + FWHT rotation + custom fork; converter will not take it as-is. | **Yes by size only.** Base model (no chat), Ukrainian/English, academic MCQA near chance. Not agent-clean. | Apache-2.0 | [HF](https://huggingface.co/AntonDziuin/UDream-1.0-Base-RCO-1.58bit-GGUF) |
| 8 | **Feather-3B-Ternary** | 3B dense (from Nanbeige4.3-3B) | **~1.55 GB** | Dense | Post-hoc ternary with custom rotations; quality 56.25% vs 73.65% parent | **Skip:** custom rotation + patched ik_llama.cpp, x86-64-v3/CUDA runner only; quality poor. | **Yes by size, no by quality.** | Apache-2.0 | [HF](https://huggingface.co/TobiasLogic/Feather-3B-Ternary) |
| - | **Ternary-Bonsai-2-9B** | 8.95B dense (+0.46B vision) | ~4.62 GB | Dense, 24 linear + 8 full attn | Trained ternary, FP16 group scale | Needs Gated DeltaNet rewrite; **over window**. | **No** at int4 (4.6 GB > 3.5 GB). | Apache-2.0 | [GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf) |
| - | **Maple-Preview 20B-A1B** | 20.21B / 1.49B active, 256E top-8, 131K | ~10.4 GB all experts | MoE | Trained ternary TQ1_0 groups + Q4_K head | **Skip / expert split:** dynamic MoE routing is not a QNN op; all 256 experts per layer would need separate static graphs and stay in RAM. | **No** at int4 in 3.5 GB; CPU pager measured 24 t/s but broken output control. | MIT | [GGUF](https://huggingface.co/deepgrove/maple-preview-GGUF) |
| - | **Tarkh MiniCPM5-15B-A2.5B v2-S** | 15B / 2.5B active, 160E top-16 | ~7.8 GB | MoE | Tarkh `.tarkh` format, own engine | **Skip / split:** MoE routing + proprietary container; not a GGUF/ONNX source for QNN. | **No** at int4 all experts (7.8 GB); 3.66 GiB `.tarkh` tier is for Tarkh engine only. | Apache-2.0 model, AGPL-3.0 engine | [HF](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) |
| - | **Tarkh Qwen4-35B-A3B v2** | 35B / 3B active, 256E top-8 | ~17.5 GB | MoE | `.tarkh` + PLE sidecar | **Skip:** too big + MoE + container. | **No** (8.79 GiB file alone > 6 GB). | Apache-2.0 model, AGPL-3.0 engine | [HF](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2) |
| - | **Millie-1.1-35B-A3B-Ternary** | 35B / 3B active, 256E top-8 | ~17.5 GB | MoE | ~90% ternary, custom Q4_sym/Qt_sym types | **Skip:** MoE + custom block types; no converter path. | **No** at int4. Phone run measured 0.3 gen t/s, LMK kills. | Apache-2.0 | [HF](https://huggingface.co/llmsforall/Millie-1.1-35B-A3B-Ternary) |
| - | **ManniX Qwen4-27B-A3B-Coder-Ternary** | 27B / 3B active (256-64=192E), 40K+ | ~13.5 GB | MoE | 24.8B routed experts trained ternary (QAD), PTQ1_0 1/128 or PQ2_0; rest higher precision | **Skip:** MoE routing; PTQ1_0 only in xOllama/opencoti. | **No** at int4 (13.78 GB file). | Apache-2.0 | [HF](https://huggingface.co/ManniX-ITA/Qwen4-27B-A3B-Coder-Ternary-GGUF) |
| - | **Muse-Glimmer-1.5-30B-Ternary** | 30B VLM | ~15 GB | Dense? (Muse Glimmer VLM; shape not verified) | Distilled ternary, PTQ1_0, 1 FP16 scale/128, Hadamard 512 rotation | **Skip:** over window; needs PrismML fork + Glimmer Hadamard patch. | **No** at int4. | Apache-2.0 (+ usage policy) | [HF](https://huggingface.co/lavendercomputing/Muse-Glimmer-1.5-30B-Ternary-GGUF) |
| - | **Inkling 2 Mini ternary** | 26B / 3.4B active, 128E top-8 | ~13 GB | MoE | TernaryNet trained ternary | **Skip:** MoE routing, custom fork. | **No** at int4 (7.78 GB file). | Apache-2.0 | [HF](https://huggingface.co/TernaryNet/T-Inkling2-Mini-GGUF) |
| - | **Loyal 6GB** | 26.9B dense, 262K | ~13.9 GB | Dense | TQ1_0 ternary decoder, block scales | **Skip:** over window; per-group scale matmul split would be huge. | **No** at int4. 6.16 GB file is over the 6 GB rule. | Apache-2.0 | [LoyalAI](https://huggingface.co/LoyalAI/loyal-6gb), [TQ1_0](https://huggingface.co/paulccg/Loyal-6GB-TQ1_0-GGUF) |
| - | **Ternary-Bonsai-2.5-27B** | 27.36B dense, 262K | ~14.1 GB | Dense, hybrid attn | Trained ternary, PTQ1_0 group scales | **Skip:** over window; hybrid attn rewrite. | **No** at int4. | Apache-2.0 | [GGUF](https://huggingface.co/nokkela-ai/Ternary-Bonsai-2.5-27B-GGUF) |

**Which one to test first on the NPU:** test **Boole-1.7B** first. It is the only
small candidate whose graph is plain Qwen3 (MatMul, RMSNorm, SiLU, RoPE) with no
DeltaNet, conv or MoE op to rewrite, and its ~0.9 GB int4 footprint leaves room in the
3.5 GB window; its 292 MB Q1_0 GGUF is already public. Caveat: it is **1-bit binary,
not ternary**, and its card does not detail the training method. Use this run to prove
the int4 weight + group-scale path on v73. Then take **Ternary-Bonsai-2-4B** as the
quality pick once its Gated DeltaNet state path is rewritten for QAIRT; it is true
trained ternary, fits at ~2.2 GB at int4, and has the best size/quality balance here.

## MoE-first shortlist

Yoav is right: for this phone a dense model reads its whole file every token, while
an MoE reads only the few experts a token routes to (plus the resident dense path).
So the shortlist is built around ternary MoEs.

### 1. Real ternary MoE releases (files exist) vs papers

| Model / repo | Type | Total / active | Experts | File (real bytes) | Context, license | Runtime |
|---|---|---|---:|---|---|---|
| **Maple-Preview 20B-A1B** [deepgrove](https://huggingface.co/deepgrove/maple-preview-GGUF), [card](https://deepgrove.ai/maple-preview) | Trained ternary (19.58B of 20.21B ternary, ~1.65 bpw), 2026-08-04 | 20.21B / **1.49B** | 256, top-8, 24 layers, 3:1 SWA-512:GA | `maple-preview-TQ1_0-head-Q4_K.gguf` **4,984,016,416 B (4.98 GB)**; TQ2_0+Q4_K 5,901,782,560 B; TQ1_0+F16 5,431,316,000 B | 131,072, MIT | **Mainline llama.cpp** since v0.4.1 (PR [#27000](https://github.com/ggml-org/llama.cpp/pull/27000), merged 2026-09-14), CPU |
| **Millie-1.1-35B-A3B-Ternary** [HF](https://huggingface.co/llmsforall/Millie-1.1-35B-A3B-Ternary) | Compressed from Qwen3.6-35B-A3B, ~90% ternary | 35B / 3B | 256, top-8 | `Millie-1.1-35B-A3B-Ternary.gguf` **8,310,684,160 B (8.31 GB)** (+0.30 GB vision optional) | long ctx (evals to 64K), Apache-2.0 | Custom [Millie Runtime](https://github.com/llmsforall/millie-runtime) (custom quant formats); low-memory hot-experts mode Metal only; Android arm64 CPU `llama-cli` built from the fork, measured slow (0.3 gen tok/s) |
| **Ternary Nemotron 3.5 Lightning 30B-A3B** [GGUF](https://huggingface.co/boro64/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF), [Nota](https://huggingface.co/nota-ai/Nemotron-3.5-Lightning-30B-A3B-Nota-Ternary-MLX-1014) | Post-training ternary + recovery training (Nota AI) | 30B / 3B | 128, top-6 + shared, 52 Mamba-2+MoE blocks | `Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf` **9,472,656,320 B (9.47 GB)** | 262K native (verified 341K), OpenMDW-1.1 | Stock llama.cpp b11555+ (`nemotron_h_moe`), CPU; original is MLX |
| **Triq-27B-A3B-v1** [HF](https://huggingface.co/Shadoq/Triq-27B-A3B-v1) | Converted + distilled ternary Qwen4-style research model | 27.6B / 3.4B | 180, top-8, 40 layers | `Triq-27B-A3B-v1-Q2_0.gguf` **12,983,000,512 B (12.98 GB)** | long ctx, Apache-2.0 | llama.cpp b11556+ (Q2_0 rotated); research release |
| **MonkeyPuzzle Qwen4-35B PTQ1.0 Ternary** [HF](https://huggingface.co/MonkeyPuzzle/MonkeyPuzzle-Qwen4-35B-PTQ1.0-Ternary) | Post-training ternary quant of Qwen4-35B-A3B | 56.82B incl. engram (35B-A3B trunk) | same as Qwen4 | trunk **9,610,551,328 B (9.61 GB)** + engram **11,520,258,240 B (11.52 GB)** = 21.13 GB | Qwen4 ctx, Apache-2.0 | Patched PrismML llama.cpp only (Hadamard/qwen4 patch) |
| **CAT-Q Qwen3-30B-A3B W1.58A16** [HF](https://huggingface.co/IntelLabsChina/CAT-Q), [BitTern](https://github.com/IntelChina-AI/BitTern) | Post-training ternary quantization (learnable scales) | 30B / ~3.3B | 128, top-8 | `qwen3-moe-30B-A3B/Qwen3-30B-A3B-catq-q2_0.gguf` **9,243,195,360 B (9.24 GB)** | Qwen3 ctx, Apache-2.0 | Packed Q2_0 GGUF; see CAT-Q deployment docs |
| **Qwen3.6-35B-A3B TQ1_0 / TQ2_0** [mad-lab-ai](https://huggingface.co/mad-lab-ai/Qwen3.6-35B-A3B-tq-gguf) | Standard ternary quant, no retrain | 35B / 3B | 256, top-8 | TQ1_0 **7,895,073,024 B (7.90 GB)**; TQ2_0 **9,471,070,464 B (9.47 GB)** | Qwen3.6 ctx | Stock llama.cpp TQ1_0/TQ2_0 |
| **Qwen3.6-35B-A3B tq3a-tqTe-g64** [HF](https://huggingface.co/manjunathshiva/Qwen3.6-35B-A3B-tq3a-tqTe-g64) | Data-free ternary experts + 3-bit attention | 35B / 3B | 256, top-8 | MLX safetensors 9.40 GB | long ctx, Apache-2.0 | MLX only (Apple); no GGUF |
| **OLMoE-1B-7B ternary TQ1_0** [HF](https://huggingface.co/tarekfurthy/OLMoE-1B-7B-0125-Instruct-ternary-tq1_0) | Post-training ternary experts only | 7B / 1B | 64, top-8 (16 layers) | **2,327,007,360 B (2.33 GB)** | 4K, Apache-2.0 | Forked patched llama.cpp (rotation patch) |
| **Qwen3-Next-80B-A3B ternary** [HF](https://huggingface.co/Schackay3/Qwen3-Next-80B-A3B-Instruct-ternary-GGUF) | Post-training ternary experts, bf16 trunk | 80B / 3B | 512, top-10 | `...ternary-Q2_K.gguf` **29,269,665,952 B (29.27 GB)** | Qwen3-Next ctx | llama.cpp; too big for phone |
| **Tern-1.5** [HF](https://huggingface.co/Gugu8/Tern-1.5) | Native ternary sparse hourglass | 236M / 118M | 8, top-2 | deployable `ternova_ternary.npz` 71.1 MB | short, custom | Custom NumPy/TPU training kernel; not useful for coding |

Only papers, no usable release found: **BitNet** itself has no official MoE release
(only dense b1.58 2B4T and embeddings, [repo](https://github.com/microsoft/BitNet)).
**MoTE** ([arXiv 2506.14435](https://arxiv.org/html/2506.14435v2)) trains ternary
experts for multimodal models (research). **TC-MoE** ([ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/bda8f7ac4c3ccc494b5206ee3fd92771-Paper-Conference.pdf))
uses {-1,0,1} for *routing choice*, not weights. "BitNet ternary MoE" repos are a
dense BitNet 2B-4T plus two LoRA adapters called experts ([UlukaDev](https://huggingface.co/UlukaDev/bitnet-ternary-moe-gguf)),
not an MoE.

### 2. Trained ternary vs a ternary quant of a normal MoE

- **Trained ternary / recovered**: weights are ternary during training or recovery
  (BitNet, Bonsai, Maple, Millie, Nota Nemotron recovery). They keep most quality.
- **Raw ternary quant of a normal MoE**: just round trained BF16/FP16 weights to
  {-1,0,+1}. Nota AI measured this: right after BF16 -> ternary, GSM8K 95.00 -> 0.00,
  HumanEval 96.34 -> 0.00, IFEval-ko 89.46 -> 10.36. Only distillation/recovery
  training brought the 7-benchmark average to 83.82 vs 93.80 (89.4%).
  ([Nota blog](https://blog.nota.ai/insights/local-llm-ternary-quantization), [codebridge](https://codebridge-ai.com/en/blog/nota-ai-ternary-quantization-30b-local))
- Quality reports for ternary quants of MoEs:
  - **CAT-Q Qwen3-30B-A3B**: paper average 62.55 vs base 72.64 (~86%; PIQA 74.97 vs
    80.14, ARC-c 43.17 vs 56.23). No independent evaluation found.
    ([CAT-Q paper](https://arxiv.org/html/2606.26650), [BitTern](https://github.com/IntelChina-AI/BitTern/blob/main/projects/cat-q/README.md))
  - **Qwen3.6-35B-A3B tq3a-tqTe (ternary experts, data-free)**: MMLU-Redux 80.1 vs
    93.3 (~86-90% with 8K think); "not for agent harnesses (measured)": failed 4/4
    OpenCode fix-the-failing-test runs with top-8, while its 3-bit sibling passed in
    33 s. Author says multi-step tool use does not survive 1.58-bit.
    ([HF card](https://huggingface.co/manjunathshiva/Qwen3.6-35B-A3B-tq3a-tqTe-g64))
  - **MonkeyPuzzle Qwen4-35B**: WikiText-2 PPL 9.32 vs UD-IQ2_XS 6.69; GSM8K-250
    171/250; HumanEval 56% (original extractor) to 71% (logit-bias protocol);
    "quality well below BF16/IQ2_XS; multi-step reasoning is the weak spot".
    ([HF card](https://huggingface.co/MonkeyPuzzle/MonkeyPuzzle-Qwen4-35B-PTQ1.0-Ternary))
  - **Triq-27B-A3B**: chat test 137/250 vs teacher Qwen3.8 27B 244/250; code with
    tests 10/20 vs 20/20; T8 0.855 vs 0.767 bits/byte.
  - **mad-lab TQ1_0/TQ2_0 of Qwen3.6-35B**: no quality table on the card. Standard
    TQ1_0/TQ2_0 were made for ternary-trained models, so expect raw-quant damage.
  - **OLMoE-1B-7B ternary**: PPL 28.22 vs FP16 9.15 (3.08x worse). Quality is broken.
  - **Nota Nemotron 30B-A3B (trained recovery)**: 7-task average 83.82 vs 93.80
    BF16; GSM8K 89.31/95, MATH500 81.60/97.6, HumanEval 90.85/96.34, IFEval
    83.36/92.05. Independent oMLX run: HumanEval 81% (100/164 sampled).
    ([Nota card](https://huggingface.co/nota-ai/Nemotron-3.5-Lightning-30B-A3B-Nota-Ternary-MLX-1014), [oMLX](https://omlx.ai/benchmarks/intelligence/5vcxbewx))
  - **Millie 35B-A3B (vendor)**: MMLU Redux 91.62 vs teacher 93.94, HumanEval+
    90.24 vs 93.29, GPQA Diamond 75.76 vs 86.36, IFBench loose 62.0 vs 68.33; low-memory
    mode 91.68 / 91.46 / 74.75 / 60.33.
  - **Maple-Preview (vendor)**: LCBv6 75.1, AIME 26 87.5, HMMT 78.8, GPQA-D 73.5,
    average 78.7 (Qwen3.5 35B-A3B 82.9, GPT-OSS 20B 76.3). Vendor: "focused primarily
    on raw reasoning, may underperform on agentic benchmarks". Independent KL vs
    BF16 0.0511, top-1 agreement 91.9% ([hipfire](https://huggingface.co/hipfire-models/maple-preview)).
  These are vendor or small-sample results; no one has run them on rtwo.

### 3. Bandwidth arithmetic for each real candidate

Rules: a dense/embedding/head/attention part must stay in RAM (or be read every token);
only routed experts use the pager. Baseline pager fits ~2.5 GB cache in the 3.85 GiB
available, gets 65% hit on Qwen4's 7.6 GB expert set, 37.3 MB/token misses, 6.0 tok/s.
For each MoE: `raw_expert_bytes_per_token ≈ active_expert_params × bits/8`,
`misses ≈ raw × (1 - hit)`, `wait = misses / 470 MB/s`, and CPU time scales with
active params (Qwen4 ~3B active = 0.093 s, 10.7 tok/s).

| Candidate (ranked by usable tok/s) | File / expert pool | Active / raw expert bytes per token | Est. misses with 2.5 GB cache | Est. tok/s | Context fit / verdict |
|---|---:|---:|---:|---:|---|
| **1. Maple-Preview 20B-A1B** (TQ1_0+Q4_K) | 4.98 GB / ~4.04 GB experts; dense ~1.0-1.3 GB resident | 1.49B / ~126 MB (8 of 256 × 24 layers) | 32K-64K: 1.5-2 GB cache → 19-32 MB; 128K: ~0.75 GB KV leaves ~0.8-1.2 GB cache → 38-57 MB | **8-12 tok/s** (32K-64K); **6-8 tok/s** (128K) | 131K native; KV 12 KiB/token f16 at 6 global layers → 128K ~1.5 GiB f16 / ~0.75 GiB q8. Fits at 32-64K; 128K tight but possible. **Best candidate.** |
| 2. Millie-1.1-35B-A3B-Ternary | 8.31 GB / ~7 GB experts; dense ~1.3 GB | 3B / ~218 MB | ~60-75 MB (65% hit) | **4-5 tok/s** | Long context, but 128K KV + 2.5 GB cache + dense is tight. Custom runtime; plain Android CPU build measured at 7 prompt / 0.3 gen tok/s with heavy LMK kills (see last section). |
| 3. MonkeyPuzzle Qwen4-35B PTQ1.0 | 21.13 GB (9.61 trunk + 11.52 engram) / same layout as current | ~3B / ~2-bit ternary experts (slightly larger than current IQ1_S) | similar to current ~37-50 MB | 5-7 tok/s, but quality much worse | Same 128K engram layout as current; needs Prism patches; ternary trunk is not smaller than current UD-IQ1_S. |
| 4. Qwen3.6-35B-A3B TQ1_0 / TQ2_0 | 7.90 / 9.47 GB / ~7 GB experts | 3B / ~218 MB | ~60-75 MB | **4-5 tok/s** | Stock llama.cpp; raw quant quality bad/unknown; only slightly below Millie. |
| 5. CAT-Q Qwen3-30B-A3B | 9.24 GB / ~7 GB experts; dense ~1.5 GB | ~3.3B / ~300 MB (8 of 128) | ~110 MB | **2.5-3 tok/s** | Fits with pager, but 10-point quality drop and slower than 6.0. |
| 6. Ternary Nemotron 30B-A3B | 9.47 GB / ~7.5 GB experts; dense ~1.5 GB | 3B / ~343 MB (6 of 128, 52 blocks) | ~130-150 MB | **2.3-2.7 tok/s** | Stock llama.cpp, best long-context proof (341K on GPU), but top-6 of 128 reads more per token and is far below 6.0 on phone. |
| 7. OLMoE-1B-7B ternary | 2.33 GB / fits whole file in RAM | 1B / whole file in RAM | 0 (RAM) | 15-25 tok/s | Fits easy, but PPL 3.08x worse: unusable quality. |
| - Triq-27B-A3B-v1 | 12.98 GB; ~7.3 GB non-expert (card: 9.3 GB GPU + 4.8 GB system) | 3.4B / ~250 MB | n/a | <1 tok/s | Non-expert part > 3.85 GiB available; cannot keep resident. Quality 137/250 vs 244/250. No. |
| - Qwen3-Next-80B-A3B ternary | 29.27 GB, bf16 trunk | 3B / huge | n/a | too slow | Does not fit resident or cache. No. |

Why even the 30B-class MoEs lose: top-6/top-8 of a large expert set reads ~125-340 MB
raw per token. Their experts are fewer but larger per expert, so the 2.5 GB cache
holds a smaller share than on Qwen4, and misses grow 2-4x. Maple wins because it is
4.98 GB total, only 1.49B active, and 19.6B ternary experts in a 4.04 GB pool.

**Can any beat 6.0 at 128k?** Maple-Preview is the only realistic one: estimate
6-8 tok/s at 128K, and 8-12 tok/s at 32-64K. At 128K it needs quantized KV (~0.75 GiB)
and a smaller expert cache (~0.8-1.2 GB); that is at the phone's memory limit, so
this is a maybe, unproven until measured. Millie and Nemotron do not beat 6.0.
Small-device data point: a fork-based validation of Maple TQ2_0 at 128K on a CPU
under an 8 GB cap ran at 11.9 tok/s with 5.58 GiB peak ([turbofit](https://github.com/SouthpawIN/turbofit/blob/main/docs/maple-small-device-validation.md)),
but that CPU is not rtwo and peak 5.58 GiB exceeds rtwo's 3.85 GiB available.

### 4. What the ideal ternary MoE for this phone must look like

To beat 6.0 tok/s at 128K context on rtwo:

- **Total file 4-5 GB**, expert pool <= 4 GB so a 1.5-2.5 GB cache holds 40-60%.
- **Active experts**: top-4 to top-8 of 64-128 (not 256), active expert bytes
  <= ~100 MB/token raw, misses <= ~30-40 MB/token at 470 MB/s.
- **Active weights <= 1.5-2B** so the CPU ceiling is ~17-25 tok/s, not 10.7.
- **Resident dense <= 1.0-1.5 GB**; hybrid attention (sliding/linear + few global
  layers) so 128K KV <= ~0.75 GiB with q8 KV.
- **Trained ternary or fully recovered**, not raw post-training quantization.
- **Mainline llama.cpp support** (TQ1_0/TQ2_0) or an Android arm64 build.

No model matches all of this today. Closest: **Maple-Preview 20B-A1B** (4.98 GB,
1.49B active, 131K, mainline llama.cpp), but it has 256 experts top-8 and a 4.04 GB
expert pool, so the 128K + cache fit is tight. It is the first to try.

### 5. First download (replaces the old dense first test)

Download **`maple-preview-TQ1_0-head-Q4_K.gguf`**, **4,984,016,416 bytes (4.98 GB /
4.64 GiB)**, from `deepgrove/maple-preview-GGUF` (MIT, public, no HF token):
<https://huggingface.co/deepgrove/maple-preview-GGUF/resolve/main/maple-preview-TQ1_0-head-Q4_K.gguf>.
- Cost: 4.98 GB download + 4.98 GB phone `/data`; at the measured 37-38 MB/s adb push
  that is about **2 min 10 s** to copy to the phone. No vision file needed.
- Our Android build (commit `30b3543c9`, 2026-12-21) includes Maple since v0.4.1 and
  TQ1_0/TQ2_0 kernels. No fork and no Prism binary needed for Maple.
- Test run (no pager yet; plain `llama-cli`, 4 threads, 8K context first):
  ```sh
  ./bin/llama-cli -m /data/local/tmp/models/maple-preview-TQ1_0-head-Q4_K.gguf \
    -c 8192 -t 4 -ngl 0 --no-mmproj --fit off \
    --reasoning off --temp 0 --top-p 0.8 --top-k 20 --presence-penalty 1.5 \
    -st -n 128 --seed 1 -p "Write a Python function is_palindrome."
  ```
  Also run `llama-bench -m ... -t 4 -ngl 0 -p 512 -n 128`. Measure decode tok/s,
  prompt tok/s, `MemAvailable` before/low/after, `VmHWM`, `/proc/<pid>/io` `read_bytes`
  per token, major faults/token, LMK kills, and the same at `-c 32768` and `-c 131072`
  with `--cache-type-k q8_0 --cache-type-v q8_0`.
- If plain mmap is slow (4.98 GB > 3.85 GiB available), port the Qwen4 expert pager
  to Maple's expert tensor names, start with ~1.5 GB cache, and measure. Compare with
  6.0 tok/s and the 10.7 ceiling. The old dense first test (Bonsai 2 4B, 1.21 GB)
  stays below as the fallback if Maple does not fit or is too slow.

## Newer finds (2026-12-22)

Each entry has name, real size, params / active params, shape, license, link, and a
fit line for rtwo (7.13 GiB RAM total, keep 6 GB for weights).

| Model / engine | Size (real bytes or GiB) | Params / active | Shape | License | Link | Fits rtwo (6 GB weights)? |
|---|---|---|---|---|---|---|
| **Tarkh engine + Qwen4-35B-A3B Tarkh v2** | `Qwen4-35B-A3B-Tarkh-v2.tarkh` **9,438,519,104 B (8.79 GiB)** + required PLE sidecar `qwen4_ple.tarkh` 5,440,180,992 B (5.07 GiB). Tier M-Compact `v2-M`: 8,544,550,912 B (7.96 GiB) | 35.04B / ~3B active, 256 experts top-8, 0% pruned | MoE | Model Apache-2.0; **engine AGPL-3.0** | [HF](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2), [engine](https://github.com/RubenTorney/tarkh) | **No:** 8.79 GiB > 6 GB, plus 5.07 GiB sidecar. Tier M-Compact 7.96 GiB still > 6 GB. Not tested on rtwo. |
| **Tarkh MiniCPM5-15B-A2.5B v2-S** | `MiniCPM5-15B-A2.5B-Tarkh-v2-S.tarkh` **3,927,350,144 B (3.66 GiB)**; v2 M 4,342,055,296 B (4.04 GiB); v2-L 6,068,018,048 B (5.65 GiB) | 15B / 2.5B active, 160 experts top-16, 28 layers | MoE | Apache-2.0 (model); AGPL-3.0 (engine) | [HF](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) | **Yes** by size: 3.66 GiB (and 4.04 GiB) is under 6 GB. Needs the Tarkh v2.1+ engine, not llama.cpp. |
| **Ternix-9B** | **2.53 GB** CPU execution weight file (paper claim; no file released) | 9B dense, distilled from Qwen3.5-9B | Dense | No weights/code license; paper arXiv license | [arXiv 2611.36480](https://arxiv.org/abs/2611.36480) | **No file to run:** 2.53 GB would fit 6 GB, but no weights and no runtime are published (search found none). |
| **Boole-1.7B** | GGUF `Boole-1.7B-Q1_0.gguf` **292,142,912 B (292 MB)**; packed safetensors 247.1 MB | 1.7B dense, 1-bit binary, derived from Qwen3-1.7B | Dense | Apache-2.0 | [GGUF](https://huggingface.co/precision-numerics/Boole-1.7B-GGUF), [card](https://huggingface.co/precision-numerics/Boole-1.7B) | **Yes:** 292 MB, well under 6 GB. |
| **Triolet-1.7B** | GGUF Q2_0 **496,578,304 B**; TQ1_0 534,130,464 B; engine file 354,512,800 B (354.5 MB) | 1.7B dense ternary, distilled from LFM3-1.7B | Dense | LFM Open License v1.0 | [HF](https://huggingface.co/LISNlab/Triolet-1.7B), [GGUF](https://huggingface.co/mradermacher/Triolet-1.7B-GGUF) | **Yes:** 0.50 GB or less, well under 6 GB. |
| **RegLUT** (kernels, not a model) | No model file; patch for llama.cpp | Runs 1B-7B ternary models (Falcon3 1B/3B/7B, BitNet b1.58 2B4T) | Kernel | MIT | [GitHub](https://github.com/oadtq/reglut), [arXiv 2612.08817](https://arxiv.org/abs/2612.08817) | No model to fit. Faster ternary prefill; not on our build. |
| **Millie-1.1-35B-A3B-Ternary** | `Millie-1.1-35B-A3B-Ternary.gguf` **8,310,684,160 B (8.31 GB)** (+0.30 GB vision optional) | 35B / 3B active, ~90% ternary, 256 experts top-8 | MoE | Apache-2.0 (card and `LICENSE` file) | [HF](https://huggingface.co/llmsforall/Millie-1.1-35B-A3B-Ternary) | **No:** 8.31 GB > 6 GB. Custom Millie runtime; ships in the Millie iPhone app. Measured on rtwo with a fork-built plain `llama-cli`: runs, but 0.3 gen tok/s and 17-45 LMK kills at every tested context. |
| **BitNet b1.58 2B4T** (BiTNet) | `i2_s` **1.19 GB** | 2.4B dense ternary, 4K ctx | Dense | MIT | [HF](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T) | **Yes:** 1.19 GB. Needs bitnet.cpp (main has known bugs) or an `i2_s` loader. |
| **CAT-Q Qwen3-30B-A3B W1.58A16** | `Qwen3-30B-A3B-catq-q2_0.gguf` **9,243,195,360 B (9.24 GB)** | 30B / ~3.3B active, 128 experts top-8 | MoE | Apache-2.0 | [HF](https://huggingface.co/IntelLabsChina/CAT-Q) | **No:** 9.24 GB > 6 GB (unless paged). Research quant: 32.9% zeros, ~2.1 bits. |
| **Geode Ternary Bonsai 2 2B NPU pack** | `T2/` pack **0.9 GB** (0.50 GiB ternary weights + 0.33 GiB vision; `T2/dense.bin` 533,363,968 B) | 2B-class dense hybrid (Bonsai 2 2B, Qwen3.5-2B base) | Dense | Apache-2.0 | [HF](https://huggingface.co/Maximilian228/Geode-Ternary-Bonsai-2-2B), [Geode](https://geode.tifu.xyz) | **Yes** by size (about 0.9 GB), but it is a Geode app pack, not GGUF. |

Notes on the newer finds:

- **Tarkh is an engine, not only a model.** It is a C++20 ARM64 engine (`quanta_core`,
  AGPL-3.0) with its own `.tarkh` format and Android/iOS app. Tricks: a **hot-expert
  RAM pool** (hot experts pinned in RAM) while **cold experts are read from disk with
  `pread()`** (cold bypass, no page-cache pollution); the Qwen4 PLE sidecar is also
  streamed with `pread()` using only 8.1 MiB RAM; and **compact KV** (`MFlashKV-Edge`,
  about 170.5 MiB KV at 128K on S24 Ultra, -85%). Claims are **self-reported**: about
  **17.0 tok/s at 128K** on Galaxy S24 Ultra (12 GB) for Qwen4 256E, and 3.66 GiB
  MiniCPM5 v2-S for 6-8 GB phones. No independent rtwo run exists. Also keep in mind
  the engine uses its own runtime, so our llama.cpp build and pager do not run it.
- **Ternix-9B:** paper only. Paper reports 50.16 mean score (76.9% of the Qwen3.5-9B
  teacher; some summaries say 77%) with 2.53 GB CPU weights, 32.19 tok/s on Intel Core
  Ultra 5 and 51.85 tok/s on Apple M6. Methods: 1.67-bit connection encoding, SIMD
  table lookup, dependency-aware parallel scheduling. No weights, runtime or license
  are published (checked 2026-12-22).
- **Boole-1.7B:** binary (1-bit) model; 85.9% benchmark average vs Qwen3-1.7B
  (50.55 vs 58.83). Use the GGUF for llama.cpp (292 MB); 247 MB is the packed
  safetensors for vLLM/Humming.
- **Triolet-1.7B:** 67.3% over 9 benchmarks vs 78.8% for teacher LFM3-1.7B, and
  above Ternary-Bonsai-2-2B (62.3%). Browser engine file is 354.5 MB; GGUF Q2_0 is
  496.6 MB.
- **RegLUT:** faster ternary prefill kernels inside llama.cpp (ARM NEON, x86 AVX2).
  Paper reports up to **2.97x** over llama.cpp's ternary kernel (up to 1.69x over
  Vec-LUT) on 512-token prefill, and up to 28% less energy than Vec-LUT. On the
  Snapdragon 8 Elite phone it ties or trails i8mm Q4_0 (0.94-1.02x) but is 1.19-2.22x
  faster than other ternary kernels. It is batched prefill only, uses a second
  TQ2_0 copy for decode, and is not in our build. MIT code.
- **Millie:** about 90% ternary derivative of Qwen3.6-35B-A3B, ships in the Millie
  iPhone app; custom runtime, not stock llama-server. The card and `LICENSE` file
  are Apache-2.0. Measured on rtwo (see last section): output control holds, but it
  is very slow and causes heavy LMK kills.
- **CAT-Q:** research post-training quant with learnable scales; 32.9% zeros and
  about 2.1 bits per weight. Quality about 86% of base (62.55 vs 72.64).
- **Geode NPU pack:** Geode 0.10.4+ reads PrismML's ternary codes directly in its
  own format (not GGUF). The card reports about **500 prompt tok/s on the Hexagon
  NPU** and about **53 answer tok/s** on a Snapdragon 8 Elite phone. The **NPU reads
  the prompt and the CPU writes the answer**. rtwo uses Snapdragon 8 Gen 2, not
  8 Elite, so expect lower NPU speed on rtwo (estimate). Fits RAM easily.

## Candidates for the phone (2026-12-22 evening)

Second search pass on Hugging Face and papers for models besides Qwen4-35B-A3B.
Same fit rule: **7.13 GiB RAM total, keep about 6 GB for weights** (34-50 GB/s
RAM read; flash paging at the measured 470 MB/s). Speeds below are estimates unless
marked measured. Checked on 2026-12-22: every entry has a public, ungated file.
Gated models (JiRack Ternary Precision 16B) were skipped.

Ranked shortlist (MoE and ternary-trained first, then strongest small dense):

| # | Model | Params / active | Size at our quant | Good at | Why it fits rtwo | License | Engine | Link |
|---|---|---|---|---|---|---|---|---|
| 1 | **Nanbeige4.3-3B Hexagon NPU GGUF** (tiggychan) | 3B dense, 22-layer looped transformer (44 logical) | `HEX-IQ4_NL` **2,684,932,928 B (2.50 GiB)**; `HEX-MXFP4` **2,251,553,600 B (2.10 GiB)** | Bilingual (zh/en) agent work, tool calling, coding, HTML; imatrix calibrated on agent data; long context (base model to 512K) | Fits RAM with room for KV; **runs on the Hexagon HTP NPU** through our `ggml-hexagon` build. Card reports 935 tok/s prefill and 9.2 tok/s decode on Snapdragon 8 Gen 3 (HTP v75). rtwo is v73: backend supports v73 but this file is unproven on v73. | Apache-2.0 | llama.cpp with `ggml-hexagon` (our build) | [HF](https://huggingface.co/tiggychan/Nanbeige4.3-3B-Hexagon-NPU-GGUF) |
| 2 | **Qwen3.5-4B NPU GGUF** (fraQtl) | 4B dense, hybrid Gated DeltaNet + attention | `Qwen3.5-4B-fraQtl-Q4_0-v2.gguf` **2,583,180,384 B (2.58 GB)**; split file 2,549,797,984 B | Tool calling (official BFCL v4 live 1,729/2,251 vs 1,751 BF16), coding, instruction following, 262K context, vision (add mmproj); HF: 75.6, GSM8K 93.1, IFEval 81.0 | Q4_0 with every op accepted by the HTP backend (0 of 32,165 ops rejected, measured on 8 Elite Gen 5). Fits RAM; text-only file, no vision projector here. Stock `qwen35` architecture, so it runs in our build (NPU path unproven on v73). | Apache-2.0 | llama.cpp Hexagon backend (our build) or CPU | [HF](https://huggingface.co/fraQtl/Qwen3.5-4B-NPU-GGUF) |
| 3 | **LFM2.5-8B-A1B** (Liquid AI) | **MoE 8.3B / 1.5B active** | Q4_0 **4.84 GB**; Q4_K_M **5.16 GB**; Q5_K_M 6.03 GB | On-device tool calling and agents, instruction following, 128K context, 8 languages; vendor: quality near 3-4B dense at faster speed | MoE fits under 6 GB, reads only active path + resident dense; stock llama.cpp `lfm2moe`; size is like Maple's 4.98 GB so it should mostly sit in page cache. Not ternary-trained. | LFM Open License v1.0 | Stock llama.cpp | [HF](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF) |
| 4 | **Ternary Bonsai 2.5 27B** (PrismML) | 27.36B dense ternary (24.35B LM + 2.54B embed/head + 0.47B vision) | `PTQ1_0` **5.93 GB**; stock `Q2_0` **7.25 GB**; mmproj vision ~0.6 GB | Agentic tool calling (tau3 73.9, BFCL v3 72.6, AppWorld 90.5), agentic coding (SWE-bench Verified 75.6, Terminal-Bench 2.1 60.1), vision, 262K context | **Trained ternary** with near-FP16 agent scores. PTQ1_0 is under 6 GB but dense: reads the full 5.93 GB each token, so expect a few tok/s, not Maple speed. PTQ1_0 needs the PrismML llama.cpp fork (Android arm64 prebuilts exist); Q2_0 runs on stock llama.cpp b11556+ (our build is newer). | Apache-2.0 | PrismML llama.cpp fork (PTQ1_0) or stock llama.cpp (Q2_0) | [HF GGUF](https://huggingface.co/nokkela-ai/Ternary-Bonsai-2.5-27B-GGUF), [PrismML](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) |
| 5 | **Loyal 6GB** (Loyal AI) | 26.90B dense ternary (TQ1_0 decoder, Q3_K head, Q2_K embed) | `loyal-6gb.gguf` **6,163,839,520 B (6.16 GB)** | Tool calls and instructions (BFCL v4 75.0, tau2 82.4, tau3 84.2, IFEval 91.8), thinking mode, 262K context; first checkpoint, training continues | Ternary dense, one 6.16 GB file; sits at the 6 GB limit, so page cache pressure is a risk (like Maple, which is 4.98 GB). Dense reads full file per token. | Apache-2.0 | llama.cpp at pinned commit **plus repo patch** (`runtime/llama-cpp-explicit-post.patch`, rotated TQ1_0); no Android prebuilt | [HF](https://huggingface.co/LoyalAI/loyal-6gb) |
| 6 | **MiniCPM5-15B-A2.5B Tarkh v2-S** (known, for rank) | **MoE 15B / 2.5B active**, 160 experts top-16 | `MiniCPM5-15B-A2.5B-Tarkh-v2-S.tarkh` **3,927,350,144 B (3.66 GiB)** | On-device agent MoE, 512K context, native tool calling | Best MoE fit after Maple (see Tarkh entry above). Apache-2.0 model, AGPL-3.0 engine; needs Tarkh, not llama.cpp. | Apache-2.0 model; AGPL-3.0 engine | Tarkh v2.1+ | [HF](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) |
| 7 | **Nanbeige4.3-3B Tarkh v2** | 3B dense | `Nanbeige4.3-3B-v2.tarkh` **1,770,403,840 B (1.65 GiB)** | Same Nanbeige 3B model as rank 1; Tarkh hot/cold expert paging (dense here) | Small enough for RAM; license Apache-2.0; engine already studied in `docs/tarkh.md`. | Apache-2.0 model; AGPL-3.0 engine | Tarkh v2.1+ | [HF](https://huggingface.co/RTorney) (see `docs/tarkh.md`) |
| 8 | **Inkling 2 Mini ternary** (TernaryNet) | **MoE 26B / 3.4B active**, 128 experts top-8, looped, 1M ctx | `T-Inkling2-Mini.gguf` **7.78 GB** | Strong reasoning, coding, long context and tool calls (17-bench average 82.92 vs 84.68 original; GPQA 85.2, IFEval 92.0), 1M context | Apache-2.0, MoE; 7.78 GB is **over 6 GB**,   so it needs paging (mmap) and misses; needs TernaryNet's llama.cpp fork (source only, no prebuilt). Tarkh's Inkling-2-Mini v2 is 6.63 GiB (also over). | Apache-2.0 (+ Thinking Machines AUP) | TernaryNet llama.cpp fork (`inkling` branch) | [HF](https://huggingface.co/TernaryNet/T-Inkling2-Mini-GGUF) |
| 9 | **VisionPsy2-850M / 490M** (QVAC) | 850M / 490M dense VLM (from Qwen3.5-0.8B) | 850M: **~578 MB** total (464 MB LM + 114 MB mmproj); 490M: **~358 MB** total (244 + 114) | Image Q&A on phone, 131K context, multilingual (850M); vendor: 69.30 avg over 26 multimodal benchmarks, best under 4B | Tiny vision add-on; fits RAM with no pressure. Stock llama.cpp (`qwen35` + `qwen3vl_merger`, b11938+; our build is newer), no patch needed. Research/education licence note on vendor page. | Apache-2.0 | Stock llama.cpp (llama.cpp `libmtmd`) | [850M GGUF](https://huggingface.co/qvac/VisionPsy2-850M-GGUF), [490M GGUF](https://huggingface.co/qvac/VisionPsy2-490M-GGUF) |
| 10 | **MiniCPM5-2B** (OpenBMB) | 2.6B dense, Llama architecture | Q4_K_M **1.56 GB**; Q8_0 2.68 GB | Tool calling (XML style), code, math, long text, agent tasks, 128K context, Think/No-Think | Small and fast; fits RAM easily; strong 2B-class agent model (vendor 53.9 avg, ahead of LFM2.5-2.6B / Qwen3.5-2B); needs llama.cpp with MiniCPM5 tool-call handler (merged 2026-06; our build is newer). | Apache-2.0 | Stock llama.cpp | [HF GGUF](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF) |
| 11 | **Geode Ternary Bonsai 2 4B NPU pack** | 4.21B dense ternary (+0.33B vision) | `T2/` pack **1.7 GB** (1.26 GiB weights + 0.34 GiB vision) | Vision + text, 262K context, ternary weights, MTP draft | Newer sibling of the known 2B Geode pack; fits 6 GB phones. NPU reads prompt, CPU writes answer (measured on 8 Elite); rtwo v73 speed unproven. Geode app format, not GGUF. | Apache-2.0 | Geode app only (no llama.cpp) | [HF](https://huggingface.co/Maximilian228/Geode-Ternary-Bonsai-2-4B) |
| 12 | **Feather-3B-Ternary** (TobiasLogic) | 3B dense ternary (from Nanbeige4.3-3B) | `Feather-3B-Ternary.gguf` **917 MB** | Research compression baseline under 1 GB | Fits RAM easily, but quality is 56.25% vs 73.65% parent (GSM8K 16/64 vs 53/64) and the bundled runner is x86-64-v3 / NVIDIA CUDA only (patched ik_llama.cpp); custom rotations, no ARM build. | Apache-2.0 | Custom x86 runner / patched ik_llama.cpp | [HF](https://huggingface.co/TobiasLogic/Feather-3B-Ternary) |

Notes on the evening finds:

- **Two Hexagon NPU files are new and useful.** Nanbeige4.3-3B (2.50 GiB IQ4_NL /
  2.10 GiB MXFP4) and fraQtl Qwen3.5-4B (2.58 GB Q4_0) are built for
  `ggml-hexagon`, the backend our Android build already has. Both use types the
  HTP kernels accept (IQ4_NL/MXFP4/Q4_0/Q8_0; K-quants fall back to CPU). Both
  were measured only on Snapdragon 8 Gen 3 (v75) or 8 Elite Gen 5 (v81); rtwo is
  Hexagon v73, which llama.cpp's Hexagon backend supports (`libggml-htp-v73.so`),
  but no one has run these two files on v73. Treat as first NPU tests, unproven.
- **LFM2.5-8B-A1B is the best new MoE that fits under 6 GB.** 8.3B total, 1.5B
  active, 128K context, stock llama.cpp `lfm2moe`, Q4_K_M 5.16 GB. Not ternary,
  so it is a speed/agent fit, not a ternary find. LFM2-8B-A1B (older, 4.73 GB
  Q4_0, same licence) is the fallback.
- **Ternary Bonsai 2.5 27B beats the other ternaries on agent scores** (tau3
  73.9, SWE-bench Verified 75.6, AppWorld 90.5) and is trained ternary, but it is
  dense. 5.93 GB PTQ1_0 reads the whole file each token, so expect a few tok/s on
  rtwo (unmeasured); 262K context and vision mmproj (~0.6 GB) are extra.
- **Loyal 6GB** (26.90B ternary, 6.16 GB) is the new trending ternary assistant
  model. Strong tool numbers, 262K context, Apache-2.0, but dense, at the RAM
  limit, and requires a patched llama.cpp build from its repo; no Android
  prebuilt was found.
- **Nanbeige4.3-3B** is the base of Feather, the tiggychan NPU quants and the
  Tarkh v2 file. One model, three engines; the NPU IQ4_NL file is the cheapest
  way to test it on rtwo.
- **Skipped or rejected:** JiRack Ternary Precision 16B (4.11-4.78 GB TQ1_0/TQ2_0,
  good tool scores, but **gated**, manual approval); Flint 1.1 GGUF (39.8B / 2.5B
  active MoE, Q2_K 14.65 GB, too big); TernaryNet T-Qwen4-35B-A3B (10.14 GB core
  + 21.76 GB engram, custom fork); MiniCPM5-15B-A2.5B stock Q4_K_M 8.49 GiB
  (over 6 GB; Tarkh v2-S 3.66 GiB is the phone tier); Xylolabs Nanbeige4.3-3B-QC
  QNN binaries (context fixed at 1,024); BitCPM-CANN 0.5B-8B (Ascend-trained
  ternary, needs bitnet.cpp); paper-only models with no weights (such as Ternix-9B).

## Dense ternary landscape (kept from the first report)

All models here are dense, so they read the full file per token. Real names and sizes:
Bonsai 2.5 27B (5.93 GB PTQ1_0, 27.36B params, 262K, Apache-2.0,
[docs](https://docs.prismml.com/models/bonsai-2-5-27b));
Bonsai 2 9B (2.00 GB, 8.95B LM, [docs](https://docs.prismml.com/models/bonsai-2-9b)),
4B (0.95 GB, 4.21B LM, [HF](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf)),
2B (0.43 GB, 2.1B LM, [HF](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf));
BitNet b1.58 2B4T (2.4B, 1.19 GB `i2_s`, 4K ctx, MIT,
[HF](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T));
JiRack Ternary Precision 36B (35.78B, 8.31 GB TQ1_0 / 9.91 GB TQ2_0, proprietary,
[HF](https://huggingface.co/CMSManhattan/JiRackTernaryPrecision-36B-chat));
Llama3-8B-1.58 research checkpoint; TriLM 99M-3.9B base models
([SpectraSuite](https://github.com/NolanoOrg/SpectraSuite)); Qwen3.8-27B Loyal 6GB
(5.73 GiB TQ1_0, cited in [PR #35093](https://github.com/ggml-org/llama.cpp/pull/35093)).
None fits the phone as a whole dense file with room for context, and streaming a dense
27B/36B from flash gives 0.12-0.5 tok/s.

Dense fit arithmetic (48 GB/s RAM proxy, 32-50B params/s compute band): Bonsai 2B
0.43-0.55 GB → 15-25 tok/s; 4B 0.95-1.21 GB → 8-12 tok/s; 9B 2.00-2.56 GB → 4-6 tok/s
(2.5 GB RSS comfortable / 3.2 GB ceiling); 27B/36B do not fit. The dense shortlist was:
1) Bonsai 2 4B, 2) Bonsai 2 9B, 3) Bonsai 2 2B; none beats 6.0 for agentic work.

## Toolchain on ARM

- Mainline llama.cpp has **TQ1_0/TQ2_0** since PR
  [#8151](https://github.com/ggml-org/llama.cpp/pull/8151) (Sep 2024); TQ1_0 1.69 bpw,
  TQ2_0 2.06 bpw. Cortex A72 NEON per-core `vec_dot`: TQ1_0 11.81 GB/s, TQ2_0
  15.78 GB/s vs Q4_K 9.26; AWS t4g DOTPROD: TQ1_0 40.44, TQ2_0 65.76 GB/s. Issue
  [#27276](https://github.com/ggml-org/llama.cpp/issues/27276) adds ARM i8mm TQ2_0
  GEMM (+85.6% prompt processing on M2 Pro); PR
  [#22836](https://github.com/ggml-org/llama.cpp/pull/22836) adds STQ1_0.
- Our Android build (commit `30b3543c9`, 2026-12-21, `-march=armv8.7a+fp16+dotprod+i8mm`)
  includes TQ1_0/TQ2_0, the Bonsai 2 Hadamard runtime ([PR #29600](https://github.com/ggml-org/llama.cpp/pull/29600),
  build `b11556`+), and Maple ([PR #27000](https://github.com/ggml-org/llama.cpp/pull/27000)).
  It does not include Prism `PTQ1_0`/`PQ2_0` ([PR #29672](https://github.com/ggml-org/llama.cpp/pull/29672)
  open) or bitnet.cpp TL1/I2_S. PrismML publishes Android arm64 prebuilts for its
  fork ([releases](https://github.com/PrismML-Eng/llama.cpp/releases)).
- bitnet.cpp ([microsoft/BitNet](https://github.com/microsoft/BitNet)) is separate:
  1.37x-5.07x ARM speedup, 55-70% less energy, but **main is wrong**: FFN uses SiLU
  instead of ReLU² (issue [#588](https://github.com/microsoft/BitNet/issues/588),
  PPL 99.8 vs 17.1), ARM I2_S layout garbage (issue
  [#585](https://github.com/microsoft/BitNet/issues/585), #470), fixes in unmerged
  PRs [#633](https://github.com/microsoft/BitNet/pull/633)/[#642](https://github.com/microsoft/BitNet/pull/642).
  Do not use bitnet.cpp main on the phone. Independent checks:
  [lowbit-atlas](https://github.com/matheus-c-feitosa/lowbit-atlas),
  [AI Wiki](https://aiwiki.equalexperts.ai/entries/i-checked-bitnet-and-bonsai-on-cpu-against-references-bitnet).

## Sources

- Int4 NPU (2026-12-25): [QAIRT 2.53 int4 encodings](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_guidelines_int4_weights.html),
  [QAIRT 2.53 HTP op revision history](https://docs.qualcomm.com/nav/home/htp_opdef_version_history.html?product=924033590759186372&version=2.53.0),
  [QAIRT 2.53 supported ops](https://docs.qualcomm.com/nav/home/SupportedOps.html?product=924033590759186372),
  `docs/npu-accel.md` (our W4A16/W8A16 head measurements), `docs/npu-path.md`.
  New files: [ManniX Qwen4-27B-A3B-Coder-Ternary](https://huggingface.co/ManniX-ITA/Qwen4-27B-A3B-Coder-Ternary-GGUF),
  [Muse-Glimmer-1.5-30B-Ternary](https://huggingface.co/lavendercomputing/Muse-Glimmer-1.5-30B-Ternary-GGUF),
  [Ternberry Qwen4-35B-A3B-Ternary](https://huggingface.co/aidevgen/Ternberry-Qwen4-35B-A3B-Ternary-GGUF),
  [litert Bonsai-2-2B int4](https://huggingface.co/litert-community/Ternary-Bonsai-2-2B),
  [UDream RCO 1.58-bit](https://huggingface.co/AntonDziuin/UDream-1.0-Base-RCO-1.58bit-GGUF),
  [Falcon3-7B-1.58bit TQ2_0](https://huggingface.co/mouddane/Falcon3-7B-Instruct-1.58bit-TQ2_0-GGUF).
- Newer finds: [Tarkh engine](https://github.com/RubenTorney/tarkh),
  [Tarkh Qwen4 v2](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2),
  [Tarkh MiniCPM5 v2](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2),
  [Ternix paper](https://arxiv.org/abs/2611.36480),
  [Boole-1.7B GGUF](https://huggingface.co/precision-numerics/Boole-1.7B-GGUF),
  [Triolet-1.7B](https://huggingface.co/LISNlab/Triolet-1.7B),
  [RegLUT](https://github.com/oadtq/reglut),
  [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF),
  [Millie](https://huggingface.co/llmsforall/Millie-1.1-35B-A3B-Ternary),
  [CAT-Q](https://huggingface.co/IntelLabsChina/CAT-Q),
  [Geode pack](https://huggingface.co/Maximilian228/Geode-Ternary-Bonsai-2-2B).
- Maple: [GGUF card](https://huggingface.co/deepgrove/maple-preview-GGUF),
  [model card](https://deepgrove.ai/maple-preview), [PR #27000](https://github.com/ggml-org/llama.cpp/pull/27000),
  [v0.4.1](https://github.com/ggml-org/llama.cpp/releases/tag/v0.4.1),
  [small-device validation](https://github.com/SouthpawIN/turbofit/blob/main/docs/maple-small-device-validation.md).
- MoE models: [Millie](https://huggingface.co/llmsforall/Millie-1.1-35B-A3B-Ternary),
  [Millie runtime](https://github.com/llmsforall/millie-runtime),
  [Ternary Nemotron GGUF](https://huggingface.co/boro64/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF),
  [Nota Nemotron](https://huggingface.co/nota-ai/Nemotron-3.5-Lightning-30B-A3B-Nota-Ternary-MLX-1014),
  [Nota blog](https://blog.nota.ai/insights/local-llm-ternary-quantization),
  [Triq](https://huggingface.co/Shadoq/Triq-27B-A3B-v1),
  [MonkeyPuzzle](https://huggingface.co/MonkeyPuzzle/MonkeyPuzzle-Qwen4-35B-PTQ1.0-Ternary),
  [CAT-Q](https://huggingface.co/IntelLabsChina/CAT-Q),
  [CAT-Q paper](https://arxiv.org/html/2606.26650),
  [mad-lab TQ](https://huggingface.co/mad-lab-ai/Qwen3.6-35B-A3B-tq-gguf),
  [TurboQuant ternary](https://huggingface.co/manjunathshiva/Qwen3.6-35B-A3B-tq3a-tqTe-g64),
  [OLMoE ternary](https://huggingface.co/tarekfurthy/OLMoE-1B-7B-0125-Instruct-ternary-tq1_0),
  [Qwen3-Next ternary](https://huggingface.co/Schackay3/Qwen3-Next-80B-A3B-Instruct-ternary-GGUF).
- Dense and kernels: [PrismML formats](https://docs.prismml.com/download/formats),
  [Bonsai 2 4B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf),
  [BitNet-b1.58-2B-4T](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T),
  [llama.cpp PR #8151](https://github.com/ggml-org/llama.cpp/pull/8151),
  [issue #27276](https://github.com/ggml-org/llama.cpp/issues/27276),
  [PR #22836](https://github.com/ggml-org/llama.cpp/pull/22836),
  [PR #29672](https://github.com/ggml-org/llama.cpp/pull/29672),
  [BitNet issue #588](https://github.com/microsoft/BitNet/issues/588),
  [BitNet issue #585](https://github.com/microsoft/BitNet/issues/585).
- Evening finds (2026-12-22): [Nanbeige4.3-3B Hexagon NPU GGUF](https://huggingface.co/tiggychan/Nanbeige4.3-3B-Hexagon-NPU-GGUF),
  [fraQtl Qwen3.5-4B NPU GGUF](https://huggingface.co/fraQtl/Qwen3.5-4B-NPU-GGUF),
  [LFM2.5-8B-A1B GGUF](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF),
  [Ternary Bonsai 2.5 27B GGUF](https://huggingface.co/nokkela-ai/Ternary-Bonsai-2.5-27B-GGUF),
  [Loyal 6GB](https://huggingface.co/LoyalAI/loyal-6gb),
  [Inkling 2 Mini ternary](https://huggingface.co/TernaryNet/T-Inkling2-Mini-GGUF),
  [VisionPsy2-850M GGUF](https://huggingface.co/qvac/VisionPsy2-850M-GGUF),
  [VisionPsy2-490M GGUF](https://huggingface.co/qvac/VisionPsy2-490M-GGUF),
  [MiniCPM5-2B GGUF](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF),
  [Geode Ternary Bonsai 2 4B](https://huggingface.co/Maximilian228/Geode-Ternary-Bonsai-2-4B),
  [Feather-3B-Ternary](https://huggingface.co/TobiasLogic/Feather-3B-Ternary),
  [Hexagon backend kernels](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/developer.md).
- Phone facts: `docs/qwen-fit.md`, `docs/qwen4-35b-phone.md` section 11.6.

## Measured on rtwo (2026-12-22): Maple-Preview 20B-A1B, plain llama-cli

This section is measured on the real phone, not an estimate. Raw logs, CSVs,
swap traces, scripts, prompts and states are in `patches/pager-run/maple/results/`.

**Download and push.** The repo `deepgrove/maple-preview-GGUF` is still present
(main `f5466f918e0c50cdb9d4d47a6f35813509a42a30`, MIT). File
`maple-preview-TQ1_0-head-Q4_K.gguf`: 4,984,016,416 bytes. The PC download hash
`54016e4d543bd688829e67103fc85b8396db94b7f8eb3f81fa95884e44393872` matches the HF
LFS oid and `X-Linked-ETag`. It was pushed over WiFi adb (20.8 MB/s, 228 s) to
`/data/local/tmp/models/`; the phone hash is the same. Free space on
`/data/local/tmp` (same `/data` filesystem as `/data/local/tmp/qwen4`):
451,783,060 KiB before (430.9 GiB) and 446,890,468 KiB after (426.2 GiB).

**Method.** Plain `llama-cli` (build `b13584`, commit `30b3543c9`, no pager patch),
4 threads, `-ngl 0 --fit off --no-mmproj --no-warmup --reasoning off --temp 0
--top-p 0.8 --top-k 20 --presence-penalty 1.5 --seed 1 -ctk q4_0 -ctv q4_0`.
Quiet method as in `docs/qwen4-35b-phone.md`: wait until 1-min load < 1.0 and CPU
temperature <= 47 C, settle 5 s, drop caches, clear logcat, log process RSS /
MemAvailable / swap / read_bytes every ~100 ms, count LMK kills. `-t 4`,
`oom_score_adj -1000`. Prompt is `short_session.txt` (4,065 tokens) unless noted.
Post-run temperature is not limited by the method (it reached 55-85 C).

**Speed at smallest context, 16k and 32k (q4_0 KV).**

| Context | Prompt / tokens gen | Prefill t/s | Gen t/s | Wall s | Peak RSS MiB | Max swap MB | Kills |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2,048 | QA 19 tok / 128 | 11.4 | 0.7 | 198.0 | 4,396 | 37.4 | 4 |
| 4,096 | QA 19 tok / 160 | 65.6 | 38.4 | 8.4 | 4,977 | 0 | 0 |
| 4,096 | coding 30 tok / 320 | 63.7 | 36.6 | 12.7 | 4,849 | 37.2 | 2 |
| 4,096 | session 4,065 / 32 | 56.2 | 24.4 | 74.4 | 4,979 | 22.6 | 0 |
| 4,096 | agent_4k 3,939 / 32 | 55.0 | 23.6 | 74.3 | 4,924 | 23.0 | 2 |
| 16,384 | session 4,065 / 32 | 55.8 | 23.8 | 75.3 | 4,861 | 0 | 0 |
| 32,768 | session 4,065 / 32 | 55.4 | 23.7 | 76.4 | 4,966 | 17.9 | 2 |
| 98,304 | session 4,065 / 16 | 33.2 | 22.5 | 122.2 | 4,854 | 0 | 0 |
| 131,072 | session 4,065 / 16 | 49.3 | 19.9 | 84.5 | 5,003 | 20.3 | 5 |
| 131,072 repeat | session 4,065 / 16 | 42.9 | 0.5 | 127.1 | 5,075 | 39.4 | 2 |

The 2,048 run was the first cold run right after the push: 0.7 t/s and 4 kills,
not repeated later. All later short-prompt runs decode at 24-40 t/s. The repeat
131,072 run ended at 81.2 C CPU and decoded at 0.5 t/s (thermal throttle); the
first 131,072 run at 19.9 t/s ended at 58 C. `-lm dio` at 4,096 gave the same
peak RSS (4,933 MiB), 54.8/23.7 t/s, 0 swap and 0 kills: it did not lower memory.
The model reads the 4.98 GB file once per run (5.0-5.9 GB total read_bytes), then
reuses the page cache; the full model fits in the 7.1 GiB phone as file-backed
pages.

**Context fit and LMK kills (short 4k prompt, 16 generated tokens).**

| Context cap | Wall s | Prefill t/s | Gen t/s | Peak RSS MiB | Max swap MB | Kills |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 (32 tok) | 74.4 | 56.2 | 24.4 | 4,979 | 22.6 | 0 |
| 16,384 (32 tok) | 75.3 | 55.8 | 23.8 | 4,861 | 0 | 0 |
| 32,768 (32 tok) | 76.4 | 55.4 | 23.7 | 4,966 | 17.9 | 2 |
| 49,152 | 82.6 | 50.3 | 24.2 | 4,622 | 19.1 | 1 |
| 65,536 | 75.4 | 55.4 | 23.8 | 4,974 | 30.1 | 4 |
| 98,304 | 122.2 | 33.2 | 22.5 | 4,854 | 0 | 0 |
| 131,072 (run 1) | 84.5 | 49.3 | 19.9 | 5,003 | 20.3 | 5 |
| 131,072 (run 2) | 127.1 | 42.9 | 0.5 | 5,075 | 39.4 | 2 |

All tested contexts, up to the native 131,072 limit, completed and generated.
The largest context with a 0-kill run was **98,304**. However, kills also happened
at 2,048, 4,096, 32,768, 65,536 and 131,072, and peak RSS stayed 4.6-5.1 GiB at
every context because the 4.98 GB mmap dominates memory and q4_0 KV is small
(Maple has 3:1 SWA-512:GA layers, so only a few layers keep full-context KV).
Max swap never exceeded 40 MB. `MemAvailable` stayed above 4.2 GiB in the fit
runs because the model pages are clean file cache, yet lmkd still killed 0-5
background apps on most runs. So no context is reliably 0-kill with default plain
mmap; 98,304 is only the largest clean run observed, and 131,072 completes but
did not get 0 kills in two runs.

**Quality checks (q4_0 KV, 4k context).**

- Short real-answer prompt: `What is 17 * 23? Reply with only the number.`
  The model thinks `17*23 = 391` and outputs `391` (correct). It then does not
  stop: it emits spurious `<tool_call>` blocks (`python`, `stateful_python`),
  repeats `391`, and runs to the token cap.
- Small coding task: `Write a Python function is_palindrome. Keep it short and
  include one line of explanation.` The thinking and output give the correct
  function:
  `def is_palindrome(s): """Return True if s is a palindrome, else False.""" return s == s[::-1]`.
  It then repeats the code block and explanation and runs to the token cap
  instead of stopping.

Plainly: the content is not garbage (both answers are correct), but the output
control is broken. The model rambles, repeats code, and adds fake tool calls, so
it is not clean for agent use without a template/prompt fix. No long-coding or
agent-session quality test was run yet.

**Comparison with Qwen4-35B-A3B pager (2.5 GB LRU, 4 threads, q4_0 KV).**
Qwen4 rows were measured in the same quiet method with `compare_qwen.py`
(`kv_run.sh`); 65k row is the earlier `fitq4_64k` run from section 11.10.

| Context / prompt / gen | Model | Prefill t/s | Gen t/s | Wall s | Peak RSS MiB | Low MemAvailable MiB | Max swap MB | Kills | Read |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 / agent_4k 3,939 / 32 | Maple | 55.0 | 23.6 | 74.3 | 4,924 | 4,595 | 23.0 | 2 | 5.21 GB |
| 4,096 / agent_4k 3,939 / 32 | Qwen4 | 13.4 | 4.1 | 308.2 | 4,687 | 526 | 0 | 0 | 53.87 GB |
| 16,384 / session 4,065 / 32 | Maple | 55.8 | 23.8 | 75.3 | 4,861 | 4,524 | 0 | 0 | 5.29 GB |
| 16,384 / session 4,065 / 32 | Qwen4 | 12.8 | 4.1 | 331.1 | 4,771 | 472 | 0 | 0 | 52.57 GB |
| 32,768 / session 4,065 / 32 | Maple | 55.4 | 23.7 | 76.4 | 4,966 | 4,495 | 17.9 | 2 | 5.21 GB |
| 32,768 / session 4,065 / 32 | Qwen4 | 12.5 | 4.1 | 340.7 | 4,884 | 392 | 71.1 | 0 | 52.61 GB |
| 65,536 / session 4,065 / 16 | Maple | 55.4 | 23.8 | 75.4 | 4,974 | 4,389 | 30.1 | 4 | 5.21 GB |
| 65,536 / session 4,065 / 16 | Qwen4 | 12.1 | 4.1 | 348.0 | 5,046 | 250 | 224 | 0 | 49.01 GB |

Maple is about 4.2-4.6x faster on prefill and 5.8x faster on generation than
Qwen4 with the pager at the same context. It reads 5.0-5.3 GB from flash instead
of 49-54 GB, because the 4.98 GB file stays in page cache. Peak RSS is similar
(4.6-5.1 GiB both). Swap is far lower for Maple (0-39 MB vs 0-224 MB at 16k-65k).
Qwen4 had 0 LMK kills in all four comparison runs; Maple had 0-4 kills depending
on the run, because its clean file pages fill nearly all free RAM while lmkd still
reacts to reclaim pressure. Against Qwen4's 0-kill clean limit (49,152 q8_0 /
65,536 q4_0), Maple reaches 131,072 at the same speed but does not keep 0 kills
reliably.

**Bottom line.** Maple-Preview 20B-A1B runs well on rtwo: 24 t/s decode at 4k-65k
context with q4_0 KV, 4.2-4.6x faster than Qwen4 pager, full 131,072 context
works. The costs are: LMK kills background apps on most runs (not reliably 0
kills at any context), output is correct but rambles/repeats and emits fake tool
calls, and 131,072 did not get a 0-kill run in two tries (largest clean run was
98,304). The model file is kept on
the phone at `/data/local/tmp/models/maple-preview-TQ1_0-head-Q4_K.gguf`
(4.98 GB); test scripts, prompts and run files were removed, and no process is
left running.

## Measured on rtwo (2026-12-22): Millie-1.1-35B-A3B-Ternary, plain llama-cli

This section is measured on the real phone. Raw logs, CSVs, swap traces, scripts,
prompts and state are in `patches/pager-run/millie/results/`.

**Download, hash and push.** The repo `llmsforall/Millie-1.1-35B-A3B-Ternary`
(HF commit `86408ede6ef932a47ad99141565e2dbe6b5e7643`, Apache-2.0) has
`Millie-1.1-35B-A3B-Ternary.gguf` **8,310,684,160 bytes** and an optional vision
file of 295,428,032 bytes. The model is GGUF v3 (`qwen35moe`, 733 tensors) with
custom tensor types `Q4_sym_g16_sq8_sg8` and `Qt_sym_ms_g32_sq4_sg8`; stock
llama.cpp does not load them. The fork `llmsforall/millie-runtime` (MIT, commit
`41dd179b6367531e075ed001981d6b03ff90f3f1`) adds both types. The PC download hash
`9758b69fa24715580249c4879a20bbbe8eb5fff3c94c8cce7110d20eea195db9` matches the HF
LFS oid and `SHA256SUMS`; the phone hash is the same. It was pushed over WiFi adb
(9.5 MB/s, 833.5 s) to `/data/local/tmp/models/`. Free space on `/data`: before
446,902,476 KiB (426.2 GiB), after 438,679,328 KiB (418.4 GiB).

**Runtime build.** No Android binary was published. We built the fork's
`llama-cli` CPU-only for Android arm64 in WSL Ubuntu with NDK r29 (API 28,
`-march=armv8.7a+fp16+dotprod+i8mm`), 129,459,752 bytes, Clang 21.0.0, hash
`ec92f65b50482de7c78071305b6e018bcb4edd2f092d2ce0c1fe9e855ec4b013`; `--version`
reports `1 (41dd179)`. It loads the model and runs on the phone.

**Method.** Plain `llama-cli` (the Millie fork binary, no pager), 4 threads,
`-ngl 0 --fit off --no-mmproj --no-warmup --jinja --reasoning off`, `-ctk q4_0
-ctv q4_0`, `oom_score_adj -1000`. Quiet method as in `docs/qwen4-35b-phone.md`:
wait until 1-min load < 1.0 and CPU temperature <= 47 C, settle 5 s, drop caches,
clear logcat, log RSS / MemAvailable / swap / `read_bytes` every ~100 ms, count LMK
kills. Timing runs use the card's non-thinking sampling at `--temp 0` with
`--ignore-eos` to force a fixed token count; prompt is `short_session.txt`
(4,065 tokens). The first 4k run finished (exit 0, 7.5 prompt / 0.3 gen tok/s,
217.6 GB read) but its state line was lost when the PC disconnected; `t4k_r2`
was run again with the same method and is the row in the tables below.

**Speed and context fit (q4_0 KV, short_session prompt, 32 tokens at 4k/16k/32k,
16 tokens at 65k-131k).**

| Context | Wall s | Prefill t/s | Gen t/s | Peak RSS MiB | Low MemAvailable MiB | Max swap MB | Read GB | Kills |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 (run 2) | 668.2 | 6.9 | 0.3 | 5,006 | 4,720 | 327.7 | 218.6 | 31 |
| 16,384 | 617.6 | 7.9 | 0.3 | 4,827 | 4,471 | 396.4 | 284.2 | 45 |
| 32,768 | 660.4 | 7.3 | 0.3 | 5,044 | 4,580 | 483.8 | 282.8 | 33 |
| 65,536 | 655.0 | 6.9 | 0.3 | 5,084 | 4,473 | 667.5 | 189.5 | 37 |
| 98,304 | 656.0 | 6.8 | 0.3 | 5,196 | 4,267 | 843.6 | 190.3 | 42 |
| 131,072 | 653.0 | 6.9 | 0.3 | 5,015 | 4,100 | 1,035.1 | 190.0 | 26 |

All runs exited 0 and generated every requested token. Prompt processing is
6.8-7.9 tok/s and generation is 0.3 tok/s at every context, so 32 tokens take
about 10-11 minutes wall time. Memory breakdown reports Host total 8,497 MiB =
model 7,915 + context 497 + other. Because the 8.31 GB file is larger than RAM,
the model pages cycle: `read_bytes` reached 190-284 GB per run (vs 5 GB for
Maple) and swap reached 0.33-1.04 GB. Kills are 17-45 in every Millie run,
including the short quality tests at 1,024 context. **No 0-kill context was
found:** tested contexts from 1,024 to 131,072 all had LMK kills.

**Quality checks (q4_0 KV, card sampling, no `--ignore-eos`, so the model can
stop).**

- Short real-answer prompt, context 1,024: `What is 17 * 23? Reply with only the
  number.` Output `391`, correct, clean stop (`Exiting...`). Prompt 4.0 / gen
  0.5 t/s, wall 23.3 s, 17 kills.
- Small coding task, context 4,096, 384-token cap: `Write a Python function
  is_palindrome. Keep it short and include one line of explanation.` Output:
  ```python
  def is_palindrome(s):
      # Checks if the string reads the same forwards and backwards by comparing it to its reverse.
      return s == s[::-1]
  ```
  Correct, clean stop, no repetition or fake tool calls. Prompt 4.1 / gen 0.3
  t/s, wall 133.2 s, 38 kills.
- Two-turn test, context 4,096, stdin turns then `/exit`: turn 1 `391`, turn 2
  `782`, both correct and both stopped cleanly. Prompt 3.9 / gen 0.5 t/s and
  6.1 / 0.4 t/s, wall 41.1 s, 28 kills.

So output control holds with the card's sampling settings and the fork's
`--jinja --reasoning off` template: the answers are correct, it stops on its own,
and it does not emit fake tool calls. Forced timing runs (`--ignore-eos`) did
emit a fake `<tool_call>` tail, as expected when EOS is ignored.

**Comparison with the Qwen4-35B-A3B pager (same quiet method, q4_0 KV).** The
Qwen4 rows are from the Maple comparison table above (`agent_4k` at 4k, session
at 16k/32k).

| Context / prompt / gen | Model | Prefill t/s | Gen t/s | Wall s | Low MemAvailable MiB | Max swap MB | Kills | Read |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4,096 / session 4,065 / 32 | Millie | 6.9 | 0.3 | 668.2 | 4,720 | 328 | 31 | 218.6 GB |
| 4,096 / agent_4k 3,939 / 32 | Qwen4 pager | 13.4 | 4.1 | 308.2 | 526 | 0 | 0 | 53.9 GB |
| 16,384 / session 4,065 / 32 | Millie | 7.9 | 0.3 | 617.6 | 4,471 | 396 | 45 | 284.2 GB |
| 16,384 / session 4,065 / 32 | Qwen4 pager | 12.8 | 4.1 | 331.1 | 472 | 0 | 0 | 52.6 GB |
| 32,768 / session 4,065 / 32 | Millie | 7.3 | 0.3 | 660.4 | 4,580 | 484 | 33 | 282.8 GB |
| 32,768 / session 4,065 / 32 | Qwen4 pager | 12.5 | 4.1 | 340.7 | 392 | 71.1 | 0 | 52.6 GB |

The Qwen4 pager is about 1.7-1.9x faster on prefill and 13-14x faster on
generation. Millie reads 3.5-5.4x more bytes from flash (218-284 GB vs 49-54 GB),
swaps 328-1,035 MB (vs 0-224 MB), and gets 17-45 LMK kills (vs 0 in the Qwen4
comparison runs). Millie's `MemAvailable` stays high only because lmkd kills
background apps while the 8.31 GB model thrashes page cache. Maple is far faster
still (about 55 prompt / 24 gen tok/s, 5 GB read).

**Bottom line.** Millie-1.1-35B-A3B-Ternary loads and runs on rtwo with a
fork-built plain `llama-cli`, answers correctly and stops cleanly under the card's
sampling settings. But it is too slow for use: about 7 prompt / 0.3 gen tok/s,
10-11 minutes per 32 tokens, 190-284 GB of flash reads, 0.3-1.0 GB swap, and
17-45 LMK kills. No context from 1,024 to 131,072 had 0 kills. It is slower than
the Qwen4-35B pager at the same context and much slower than Maple. The Millie
model (8.31 GB) and binary were removed from the phone after the tests; the
Maple and Qwen model files are untouched.
