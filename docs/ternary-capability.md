# Most capable ternary model for rtwo (research, 2026-12-27)

Research only. No phone access, no phone changes. Hardware facts and budgets are
from `docs/ternary-models.md`, `docs/compute-budget.md`,
`docs/qwen4-35b-phone.md` and `docs/blood-engine.md`: Motorola Edge+ 2023
(`rtwo`, Snapdragon 8 Gen 2, Hexagon v73 NPU with native int4, **7.13 GiB RAM**
shared with Android, about **3.85 GiB available**, UFS 4.0, keep 6 GB for
weights), NPU working window about **3.5 GB**, CPU flash paging about
**470 MB/s**, CPU-only ceiling **10.7 tok/s** at ~3B active. Qwen4-35B-A3B
baseline is **6.0 tok/s** (pager) and **2.14-2.40 tok/s** in Blood today.

Answer first: **Ternary-Bonsai-2-9B** is the most capable ternary model that
actually runs on rtwo today. It is trained ternary, 8.95B dense, uses only
**2.00 GB** (`PTQ1_0`) or **2.56 GB** (`Q2_0`) of storage, has 262K context,
Apache-2.0, and vendor benchmarks near the Qwen3.5-9B parent (MMLU-Redux 86.95,
BFCL v4 Mobile 78.02, HumanEval+ 89.02). The bigger Bonsai 2.5 27B is more
capable on paper but is a 5.99 GB dense file that does not run at usable speed
on rtwo.

## Ranked table

"Bytes at int4" is the NPU int4 packing estimate (params x 0.5 byte + ~2-4%
scales). "Stored ternary file" is what a CPU runtime actually reads today.
Ternary weights fit int4 exactly, but int4 is **larger** than the stored 1.7-2.3
bit ternary formats, so int4 only matters for the NPU path.

| Rank | Model | Params / active | Bytes at int4 (est.) / stored ternary file | Dense or MoE | Training | Capability evidence | rtwo fit | License | Link |
|---:|---|---|---|---|---|---|---|---|---|
| **1** | **Ternary-Bonsai-2-9B** (PrismML) | 8.95B dense (+0.46B vision optional) | ~4.48 GB int4; **1,997,486,976 B (2.00 GB) PTQ1_0**, 2,416,851,840 B PQ2_0, 2,556,640,128 B Q2_0 | Dense, Qwen3.5-9B arch (24 linear-attn + 8 full-attn), 262K ctx | Trained ternary g128, FP16 group scale, Hadamard rotation folded into weights (whitepaper) | **Author (whitepaper, 2026-10-15):** MMLU-Redux 86.95 (Qwen3.5-9B 91.11), GPQA-D 69.90, MATH-500 98.60, GSM8K 95.07, HumanEval+ 89.02, IFEval 90.02, BFCL v3 71.81, BFCL v4 Mobile 78.02, tau2 73.02. **Independent (sampatt.com, 2026-11-11):** GSM8K 93%, MMLU-Pro 68%, IFEval 78%; says it matches Qwen 9B on math and is within a few points on instruction following. No independent agent-harness run found. | **Yes.** ~2.0-2.6 GB + KV fits 3.85 GiB available. Runs on our llama.cpp build via `Q2_0` (stock), or `PTQ1_0` with PrismML fork. Not int4-on-NPU: 4.48 GB > 3.5 GB window. | Apache-2.0 | [GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf), [docs](https://docs.prismml.com/models/bonsai-2-9b) |
| 2 | **Ternary-Bonsai-2.5-27B** (PrismML) | 27.36B dense (+0.47B vision) | ~13.7 GB int4; **5,993,834,848 B (5.99 GB) PTQ1_0** | Dense, Qwen3.8-27B arch, hybrid attn, 262K ctx | Trained ternary g128 (whitepaper 2026-11-24) | **Author:** SWE-bench Verified 75.6 (FP16 80.6), tau3 73.9 (72.8), AppWorld 90.5 (93.2), Terminal-Bench 2.1 60.1, agentic tool-calling avg 77.2 vs 77.7 FP16. **Independent (heldoutlab, HF discussion #102):** 94.1% vs 95.8% easy, 67.8% vs 77.8% hard vs 4-bit Qwen3.8 27B; 820 tool calls, none needed repair; tool calls slightly better (96.7% vs 90.0%). | **Borderline no.** File is under the 6 GB weights rule but larger than the ~3.85 GiB available, and dense reads the full file per token. Est. 1-2 tok/s at best, with page-cache misses from flash. Not measured on rtwo. | Apache-2.0 | [GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-gguf), [docs](https://docs.prismml.com/models/bonsai-2-5-27b) |
| 3 | **Ternary-Bonsai-2-4B** (PrismML) | 4.21B dense (+0.33B vision) | ~2.17 GB int4; **949,549,920 B (0.95 GB) PTQ1_0**, 1,146,465,120 B PQ2_0, 1,212,103,520 B Q2_0 | Dense, Qwen3.5-4B arch, 262K ctx | Trained ternary g128 | **Author:** MMLU-Redux 81.98, GPQA-D 63.84, GSM8K 94.54, HumanEval+ 85.37, IFEval 88.91, BFCL v3 70.16, BFCL v4 Mobile 76.49, tau2 61.87. **Independent:** sampatt GSM8K 93%, MMLU-Pro 59%, IFEval 77%; 6 GB VRAM test reached 106,496-token context before spill. | **Yes, best NPU int4 fit.** ~1.0-1.2 GB stored, ~2.2 GB at int4 (inside 3.5 GB window). | Apache-2.0 | [GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf), [docs](https://docs.prismml.com/models/bonsai-2-4b) |
| 4 | **Millie-1.1-35B-A3B-Ternary** (LLMs For All) | 35B / 3B active, 256E top-8 | ~17.5 GB int4; **8,310,684,160 B (8.31 GB)** custom quant | MoE | **Recovery-trained ternary** (~90% ternary; paper: fixed weight codes + trained group scales, 2611.41874; not raw PTQ) | **Author:** MMLU-Redux 91.62, HumanEval+ 90.24, GPQA-D 75.76, IFBench loose 62.0 vs Qwen3.6-35B-A3B 93.94/93.29/86.36/68.33; SWE-bench Verified 55.8% (ternary 9GB variant). **Measured on rtwo:** clean output, correct answers, stops cleanly, but 7 prompt / 0.3 gen t/s, 17-45 LMK kills every context. | **No.** 8.31 GB > RAM, measured unusable speed and kills on rtwo. | Apache-2.0 | [HF](https://huggingface.co/llmsforall/Millie-1.1-35B-A3B-Ternary) |
| 5 | **Ternary Nemotron 3.5 Lightning 30B-A3B** (Nota AI) | 30B / 3B active, 128E top-6 + shared | ~15.5 GB int4; **9,472,656,320 B (9.47 GB)** | MoE + Mamba-2 | Post-training ternary + recovery training | **Author:** 7-task avg 83.82 vs 93.80 BF16 (GSM8K 89.31/95, HumanEval 90.85/96.34, IFEval-ko 83.36/92.05). **Independent (oMLX):** HumanEval 81% (100/164 sampled). | **No.** > 6 GB, Mamba-2+MoE graph has no QNN path. | OpenMDW-1.1 | [GGUF](https://huggingface.co/boro64/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF), [Nota](https://huggingface.co/nota-ai/Nemotron-3.5-Lightning-30B-A3B-Nota-Ternary-MLX-1014) |
| 6 | **Loyal 6GB** (Loyal AI) | 26.9B dense | ~13.9 GB int4; **6,163,839,520 B (6.16 GB)** | Dense | Ternary decoder (TQ1_0), trained ternary per card (recovery method not detailed) | **Author:** BFCL v4 75.0, tau2 82.4, tau3 84.2, IFEval 91.8, 262K ctx. No independent agent run found. | **No.** 6.16 GB is over the 6 GB rule; dense; needs patched llama.cpp (no Android prebuilt found). | Apache-2.0 | [HF](https://huggingface.co/LoyalAI/loyal-6gb), [TQ1_0](https://huggingface.co/paulccg/Loyal-6GB-TQ1_0-GGUF) |
| 7 | **Maple-Preview 20B-A1B** (Deepgrove) | 20.21B / 1.49B active, 256E top-8 | ~10.4 GB int4; **4,984,016,416 B (4.98 GB)** | MoE | Trained ternary | **Author:** LCBv6 75.1, GPQA-D 73.5, avg 78.7. **Measured on rtwo:** 24 t/s at 4k-65k, 131K works, but output control is broken: rambles, repeats code, emits fake tool calls. | Speed yes, **agent reliability no** (measured broken output control). | MIT | [GGUF](https://huggingface.co/deepgrove/maple-preview-GGUF) |
| 8 | **Triolet-1.7B** (LISNlab) | 1.7B dense | ~0.9 GB int4; **496,578,304 B Q2_0 / 534,130,464 B TQ1_0** | Dense, LFM3 hybrid, 262K ctx | Trained ternary (4-stage QAD from LFM3-1.7B) | **Author:** 67.3% over 9 benchmarks vs 78.8% teacher; above Bonsai 2 9B? No: below Bonsai 2 2B? Card compares to 2B (62.3%). No independent agent run. | Yes by size, but weaker than the 4B/9B Bonsai models. | LFM Open License v1.0 | [HF](https://huggingface.co/LISNlab/Triolet-1.7B) |
| 9 | **Boole-1.7B** (precision-numerics) | 1.7B dense | ~0.9 GB int4; **292,142,912 B (292 MB)** | Dense, Qwen3 arch, 16K-40K ctx | **1-bit binary, not ternary**; training method not detailed on card | **Author:** 50.55 avg vs Qwen3-1.7B 58.83 (85.9%). | Yes by size; lowest capability; plain Qwen3 graph, best as-is QNN test. | Apache-2.0 | [GGUF](https://huggingface.co/precision-numerics/Boole-1.7B-GGUF) |
| 10 | **BitNet b1.58 2B4T** (Microsoft) | 2.4B dense | ~1.25 GB int4; **1.19 GB `i2_s`** | Dense, Llama arch, 4K ctx | Trained from scratch at 1.58 bit | **Author:** old/small, 4K context limits agent use; below Triolet on its 8-bench table. | Yes by size, but 4K context and weaker than Bonsai 2 4B/9B. | MIT | [HF](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T) |

Not ranked (over 6 GB or no runnable file): Tarkh Qwen4-35B-A3B (8.79 GiB + 5.07 GiB
sidecar, engine-only), Tarkh MiniCPM5-15B (3.66 GiB `.tarkh`, Tarkh engine only,
not ternary-trained), ManniX Qwen4-27B-A3B-Coder-Ternary (13.78 GB), Inkling 2
Mini ternary (7.78 GB), Muse-Glimmer 1.5 30B (7.03 GB), CAT-Q Qwen3-30B-A3B
(9.24 GB, research 86% of base), Ternix-9B (paper only, no weights), Mask/others
in `docs/ternary-models.md`.

## Fresh Hugging Face check (2026-12-27)

HF API (`/api/models?sort=createdAt`, searches `ternary`, `bitnet`, `TQ1_0`,
`TQ2_0`, `1.58`, `bonsai`) and file listing (`?blobs=true`) show these newer
releases since 2026-12-22 (all public, `gated: false`; sizes are the real HF
blob sizes):

- `Tdamre/Ternary-Bonsai-3-35B-A3B-GGUF`: PTQ1_0 **21,894,475,968 B (21.89 GB)**,
  Q2_0 23.96 GB. Too big, license unset on card.
- `TernaryNet/T-NemoChonk-Nano-95B-A7B-Preview-GGUF`: **24,653,557,888 B
  (24.65 GB)**, 95B-A7B, license `other`. Too big.
- `VaachasLabs/Ternary-Vaachas-1.0-30B-GGUF`: **13,121,219,456 B (13.12 GB)** +
  3.85 GB mmproj, license `other`. Too big.
- `SkyIsNotGreen/scion-qwen4-ternary-native`: 12.96-14.76 GB research files
  (Qwen4 ternary distill). Too big.
- `ManniX-ITA/Qwen4-27B-A3B-Coder-Ternary-GGUF`: 13.78 GB PTQ1_0, 14.94 GB
  PQ2_0 (already noted 2026-12-25). Too big.
- `lavendercomputing/Muse-Glimmer-1.5-30B-Ternary-GGUF`: **7,025,880,416 B
  (7.03 GB)** PTQ1_0. Over 6 GB.
- `ternary-bonsai-2-9B` ecosystem (litert int4 `litert-community/Ternary-Bonsai-2-9B`,
  `NhPro/Ternary-Bonsai-2-9B-MTP-GGUF`, `dwnw/Ternary-Bonsai-2-9B-litert-lm`):
  same 9B model in other formats. No new capability.
- `netprojects/Nemotron-3.5-Lightning-30B-A3B-Nota-Ternary-MLX-1.9bit`:
  7.86 GB MLX, Apple only, over 6 GB.
- `BroomAI/Qwen4-35B-A3B-1.58-Bitnet-CPU`, `BroomAI/Gemma-4-26B-A4B-1.58-Bitnet-CPU`,
  `BroomAI/BroomAI-27B-BitNet-1.58`: conversions/quants, no card evidence of
  trained ternary or agent quality; not new trained bases.
- `T-NemoChonk-Flash-422B-A24B-Preview-GGUF`: 422B MoE, too big.

No fresh release is both more capable than Ternary-Bonsai-2-9B and smaller than
6 GB. The only more capable fitting rule candidate remains Ternary-Bonsai-2.5
27B at 5.99 GB.

## Most capable ternary model for rtwo

**Ternary-Bonsai-2-9B.** It is the largest trained-ternary model whose stored
file leaves real room in the phone: 2.00 GB (`PTQ1_0`) or 2.56 GB (`Q2_0`) against
the 3.85 GiB available, so it runs on CPU today with our llama.cpp build and
leaves room for long KV. Its capability is a clear step over the 4B/2B Bonsai,
Triolet, Boole and BitNet, and close to a normal Qwen3.5-9B on tool calling and
instruction following (BFCL v4 Mobile 78.02, IFEval 90.02, 262K context). The
27B Bonsai beats it on agent benchmarks but is a 5.99 GB dense file that cannot
stay resident next to Android; Millie is 35B-A3B and more capable on paper but
measured 0.3 tok/s with LMK kills on rtwo. The 9B is the best capability that
actually runs.

## Run plan for the top pick (Ternary-Bonsai-2-9B)

- **File:** use `Ternary-Bonsai-2-9B-Q2_0.gguf` (**2,556,640,128 B, 2.56 GB**,
  Apache-2.0, public) on our existing Android llama.cpp build (aarch64,
  `-march=armv8.7a+fp16+dotprod+i8mm`), because `Q2_0` is stock llama.cpp.
  Optional better size/quality file: `Ternary-Bonsai-2-9B-PTQ1_0.gguf`
  (**1,997,486,976 B, 2.00 GB**), which needs PrismML's llama.cpp fork
  Android arm64 prebuilt (PR #29672 not in our build). Skip mmproj (0.62 GB) for
  text-only agent use.
- **Bytes at int4:** ~4.48 GB estimated (8.95B x 0.5 + scales). That exceeds
  the 3.5 GB NPU working window, so int4-on-NPU is **not** the path for 9B;
  the NPU path stays **Ternary-Bonsai-2-4B** (~2.17 GB int4).
- **Memory needed:** model 2.0-2.6 GB + KV. Arch is hybrid 3 linear-attn : 1
  full-attn, so only 8 of 32 layers keep full-context KV; expect a few hundred
  MB at 32K-128K with `q8_0`/`q4_0` KV. Stays under the 3.85 GiB available.
- **QNN conversion:** not as-is. MatMul/MLP/RMSNorm/RoPE/SiLU convert, but the
  Gated DeltaNet linear-attention state path (`ssm_alpha`, `ssm_beta`, F32) and
  the 1-scale-per-128 group scale have no QAIRT 2.53 op on v73. No conversion
  attempt is planned for 9B.
- **Expected speed:** estimate, not measured on rtwo. Dense 8.95B ternary with
  TQ/Q2 NEON kernels: RAM read 2.56 GB at ~36-48 GB/s = 53-71 ms/token, and
  ternary kernel rate for 9B active is about 3-5x slower in compute than
  Qwen4's 3B active (10.7 tok/s ceiling), so expect **about 2-4 tok/s decode**
  and **about 8-15 tok/s prefill** on CPU, with `Q2_0`; `PTQ1_0` should be
  somewhat faster. No pager is needed (file fits in RAM).
- **First test on the phone (read-only download and run, no flash):** push the
  Q2_0 file to `/data/local/tmp/models/`; run `llama-bench` for `-p 512 -n 128`
  at `-t 4 -ngl 0`, then the 8-turn agent harness with `--jinja --reasoning off`
  and `-ctk q8_0 -ctv q8_0`; record decode/prefill tok/s, `VmHWM`,
  `MemAvailable`, LMK kills, and the tool-call / multi-turn pass rate. Gate:
  must beat 6.0 tok/s? No (expect 2-4), so the gate is **does it answer tool
  calls cleanly at a usable 2-4 tok/s and 0 LMK kills**, compared with Millie
  (0.3 tok/s) and Maple (broken output control).
- **Engine gap:** the Blood engine supports the Qwen4 graph (Gated DeltaNet +
  QSA + 256-expert MoE + PLE engram) and our cached Qwen4 weights. Bonsai 2 9B
  needs a different work path: a dense Qwen3.5 graph (no MoE router, no PLE
  engram, hidden 4096, 32 blocks, 24 linear + 8 full attn), the `Q2_0` (or
  Prism `PTQ1_0`) group-scale int kernel, and the Qwen3.5 tokenizer/chat
  template. None of that exists in Blood today. The fast path is llama.cpp,
  which already has the graph and kernels; only a model-download entry and a
  phone test are missing.

## Sources

- PrismML Bonsai 2 whitepapers and docs: [Bonsai 2 family](https://prismml.com/news/bonsai-2-family),
  [small whitepaper](https://raw.githubusercontent.com/PrismML-Eng/Bonsai-demo/main/bonsai-2-small-whitepaper.pdf),
  [9B docs](https://docs.prismml.com/models/bonsai-2-9b),
  [4B docs](https://docs.prismml.com/models/bonsai-2-4b),
  [27B docs](https://docs.prismml.com/models/bonsai-2-5-27b),
  [27B whitepaper](https://raw.githubusercontent.com/PrismML-Eng/Bonsai-demo/main/bonsai-2-5-27b-whitepaper.pdf),
  [formats/support](https://docs.prismml.com/download/formats).
- Independent Bonsai tests: [sampatt.com](https://sampatt.com/notes/ternary-bonsai-2-vs-normal-quantized-models),
  [Girish Kumar Adari](https://girishkumaradari.com/writing/bonsai-2-on-a-6gb-vram-gpu),
  [localailab.org](https://localailab.org/ternary-bonsai-2-4b-9b-vram-6gb),
  [heldoutlab discussion #102](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/discussions/102).
- Millie: [HF card](https://huggingface.co/llmsforall/Millie-1.1-35B-A3B-Ternary),
  [Millie 1.1 blog](https://www.llmsforall.com/blog/millie-1-1),
  [Millie CLI SWE-bench](https://www.llmsforall.com/blog/millie-cli),
  [Millie 2 paper](https://arxiv.org/html/2611.41874v2),
  [runtime](https://github.com/llmsforall/millie-runtime).
- Others: [Nota Nemotron](https://huggingface.co/nota-ai/Nemotron-3.5-Lightning-30B-A3B-Nota-Ternary-MLX-1014),
  [Loyal 6GB](https://huggingface.co/LoyalAI/loyal-6gb),
  [Maple](https://huggingface.co/deepgrove/maple-preview-GGUF),
  [Triolet](https://huggingface.co/LISNlab/Triolet-1.7B),
  [Boole](https://huggingface.co/precision-numerics/Boole-1.7B-GGUF),
  [BitNet 2B4T](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T).
- HF API checks on 2026-12-27: repos and file sizes listed above; all repos
  public (`gated: false`). No model file was downloaded and no phone run was done.
