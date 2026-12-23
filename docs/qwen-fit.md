# Qwen fit for the Motorola Edge+ 2023 (`rtwo`, SM8550)

Research date: 2026-12-21. Target: Motorola Edge+ 2023 (`rtwo`, XT2301, Android 16,
build `W1TRS36H.56-13-1-5`, Magisk root, about 8 GB RAM, most apps removed).
No change was made to the phone. All memory figures marked "estimate" are calculated,
not measured on this phone.

## 1. Real usable memory

### Hardware

- **Chip: Snapdragon 8 Gen 2 (SM8550-AB / Kalama).**
  - CPU: 1x Cortex-X3 up to 3.2 GHz + 2x Cortex-A715 2.8 GHz + 2x Cortex-A710 2.8 GHz
    + 3x Cortex-A510 2.0 GHz, 8 MB L3. Armv9-A, 4 nm TSMC.
  - RAM: LPDDR5X, 4x16-bit, 4200 MHz, up to 67.2 GB/s.
  - NPU: Hexagon (HTP v73 on this SoC), with INT4 and INT8 support. Qualcomm states
    up to 4.35x AI performance vs the previous generation and 60% better performance/watt
    for INT4.
  - Sources: Qualcomm product page
    <https://www.qualcomm.com/smartphones/products/8-series/snapdragon-8-gen-2-mobile-platform>,
    AnandTech/Notebookcheck spec page
    <https://www.notebookcheck.net/Qualcomm-Snapdragon-8-Gen-2-Processor-Benchmarks-and-Specs.670032.0.html>
    (2022-11-23), NanoReview
    <https://nanoreview.net/en/soc/qualcomm-snapdragon-8-gen-2>,
    MNN NPU table (8 Gen 2 = SOC ID 43, Hexagon arch 73)
    <https://github.com/alibaba/MNN/wiki/npu>.
- **Phone: Motorola Edge+ (2023), XT2301.**
  - 8 GB LPDDR5X, 512 GB UFS 4.0 (one RAM size only), 6.7" pOLED 2400x1080 165 Hz,
    5100 mAh, Snapdragon 8 Gen 2, released May 2023.
  - Sources: Motorola support spec sheet
    <https://en-us.support.motorola.com/app/answers/detail/a_id/175444>,
    GSMArena <https://www.gsmarena.com/motorola_edge+_(2023)-12251.php>,
    Android Authority review (2024-02-24)
    <https://www.androidauthority.com/motorola-edge-plus-2023-review-3325720>.

### Measured on this phone (repo files, 2026-12-21)

From the phone's `/proc/meminfo` (measured 2026-12-21):

| Field | Value |
|---|---:|
| `MemTotal` | 7,479,660 kB = **7.13 GiB** (8 GB minus kernel and reserved memory) |
| `CmaTotal` | 655,360 kB = 640 MiB (camera/CMA reservation) |
| `SwapTotal` | 5,609,740 kB = 5.35 GiB (zram swap) |
| `MemAvailable` (before debloat) | 3,690,140 kB = 3.52 GiB |

From `rescue/debloat/REPORT.md` (2026-12-21, after debloat, idle 2 min; the raw logs are not published):

| Metric | After batch 2 |
|---|---:|
| `MemAvailable` | 3,944 MB (3.85 GiB) |
| `dumpsys meminfo` free | 4,678 MB |
| `dumpsys meminfo` used | 3,125 MB |
| Lost RAM | 514 MB |

Notes:

- The phone really exposes **7.13 GiB**, not 8 GiB. The rest is kernel and reserved
  memory (including a 640 MiB CMA pool).
- `dumpsys meminfo` free (~4.5 GB) counts reclaimable page cache and cached app
  processes. The stable peak-memory headroom for a new process is **`MemAvailable`
  (~3.8–3.9 GB after debloat)**; the repo notes it moves about 200 MB between idle runs.
- Under memory pressure, Android's low-memory killer (`lmkd`) kills cached apps.
  The 5.35 GiB of zram swap absorbs some pressure, but a model that swaps on CPU
  inference gets much slower. Leave about 1 GB free.
- **Budget for a model: about 2.5 GB steady RSS for comfort; 3.2 GB is the
  practical ceiling.** A 1.5B Q4 model at ~1.5 GB is safe. A 3B Q4 model at ~2.5 GB
  fits with ~1.3 GB left. A 4B Q4 model at ~3.0–3.4 GB is risky.

### Is the NPU memory budget separate from the app budget?

**No separate memory pool exists on this SoC.** The Hexagon NPU uses the same LPDDR5X
as the CPU and GPU. The llama.cpp Hexagon backend docs say "Snapdragon unified memory
where all DDR buffers are accessible by CPU, GPU, and NPU"
(<https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/developer.md>).
NPU buffers are allocated in shared DDR through `RPCMEM` and mapped into the NPU
session. They count against the same 7.13 GiB `MemTotal` and the same `MemAvailable`.

Two things make the NPU look separate in practice:

1. **The NPU session has a ~3.5 GB virtual address window** (32-bit view of the mapped
   buffers). Weights and KV cache must fit in that window or be mapped in and out
   dynamically. All the models in this doc fit one session.
2. **A native process (Termux, `adb shell`, root) is not bound by the Android app heap
   limit.** Only `lmkd` and total RAM limit it. An NPU model loaded by a normal APK
   still counts toward that app's memory and the system total.

So the model budget is the same ~2.5–3.2 GB whether it runs on CPU or NPU.

## 2. Which Qwen text models fit

### File sizes (GGUF, from the Hugging Face model cards and repos, 2026-12-21)

Sources: Qwen official cards
[0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF),
[1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF),
[3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF),
Coder [0.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF) /
[1.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF) /
[3B](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF),
[Qwen3-0.6B/1.7B/4B](https://huggingface.co/unsloth/Qwen3-4B-GGUF) (unsloth),
[Qwen3-0.6B](https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF) (ggml-org).

| Model | Q4_0 | Q4_K_M | Q5_K_M | Q8_0 |
|---|---:|---:|---:|---:|
| Qwen2.5 0.5B | 429 MB | 491 MB | 522 MB | 676 MB |
| Qwen2.5 1.5B | 1.07 GB | 1.12 GB | 1.29 GB | 1.89 GB |
| Qwen2.5 3B | 2.00 GB | 2.10 GB | 2.44 GB | 3.62 GB |
| Qwen2.5-Coder 0.5B | 0.43 GB | 0.49 GB | 0.52 GB | 0.68 GB |
| Qwen2.5-Coder 1.5B | 1.07 GB | 1.12 GB | 1.29 GB | 1.65 GB |
| Qwen2.5-Coder 3B | 2.00 GB | 2.10 GB | 2.44 GB | 3.62 GB |
| Qwen3 0.6B (unsloth) | 0.38 GB | 0.40 GB | 0.44 GB | 0.80 GB |
| Qwen3 1.7B (unsloth) | 1.06 GB | 1.11 GB | 1.26 GB | 1.83 GB |
| Qwen3 4B (unsloth) | 2.38 GB | 2.50 GB | 2.89 GB | 4.28 GB |

Note: the official `Qwen/Qwen3-0.6B-GGUF` repo has only `Q8_0` (0.64 GB); the
`ggml-org` repo has `Q4_0` (429 MB) and `Q8_0` (805 MB). The official
`Qwen/Qwen3-1.7B-GGUF` repo has only `Q8_0` (1.83 GB). For Qwen3 other quants,
use unsloth or bartowski repos.

### Runtime memory method (estimate)

Runtime = file size + KV cache + compute/overhead buffer. Overhead is set to about
0.25 GB (0.5–0.6B), 0.30 GB (1.5–3B), 0.35 GB (4B). This matches a measured
1.5B Q4_K_M RSS of 1,474 MB in TinyMobileLLM
(<https://github.com/m4vic/TinyMobileLLM>: model file 1.12 GB + ~350 MB).

KV cache per token at FP16 (from each model's layers and KV heads):

| Model | KV per token | At 2K | At 4K |
|---|---:|---:|---:|
| Qwen2.5 0.5B / Coder 0.5B | 12 KiB | 24 MiB | 48 MiB |
| Qwen2.5 1.5B / Coder 1.5B | 28 KiB | 56 MiB | 112 MiB |
| Qwen2.5 3B / Coder 3B | 36 KiB | 72 MiB | 144 MiB |
| Qwen3 0.6B and 1.7B (8 KV heads) | 112 KiB | 224 MiB | 448 MiB |
| Qwen3 4B (36 layers, 8 KV heads) | 144 KiB | 288 MiB | 576 MiB |

Fit is judged against **~3.9 GB `MemAvailable`**: "Yes" = 2.5 GB or less (room to
spare), "Tight" = 2.5–3.2 GB, "No" = over 3.2 GB.

### Runtime memory per model and quant (GB, estimate)

| Model | Quant | File | 2K ctx | 4K ctx | Fits? |
|---|---|---:|---:|---:|---|
| Qwen2.5 0.5B | Q4_0 | 0.43 | 0.70 | 0.73 | Yes |
| | Q4_K_M | 0.49 | 0.76 | 0.79 | Yes |
| | Q5_K_M | 0.52 | 0.79 | 0.82 | Yes |
| | Q8_0 | 0.68 | 0.95 | 0.98 | Yes |
| Qwen2.5 1.5B | Q4_0 | 1.07 | 1.43 | 1.48 | Yes |
| | Q4_K_M | 1.12 | 1.48 | 1.53 | Yes |
| | Q5_K_M | 1.29 | 1.65 | 1.70 | Yes |
| | Q8_0 | 1.89 | 2.25 | 2.30 | Yes |
| Qwen2.5 3B | Q4_0 | 2.00 | 2.37 | 2.44 | Yes |
| | Q4_K_M | 2.10 | 2.47 | 2.54 | Yes (about 1.3 GB left) |
| | Q5_K_M | 2.44 | 2.81 | 2.88 | Tight |
| | Q8_0 | 3.62 | 3.99 | 4.06 | No |
| Qwen2.5-Coder 0.5B | Q4_0 / Q4_K_M / Q5_K_M / Q8_0 | 0.43 / 0.49 / 0.52 / 0.68 | 0.70–0.95 | 0.73–0.98 | Yes |
| Qwen2.5-Coder 1.5B | Q4_0 | 1.07 | 1.43 | 1.48 | Yes |
| | Q4_K_M | 1.12 | 1.48 | 1.53 | Yes |
| | Q5_K_M | 1.29 | 1.65 | 1.70 | Yes |
| | Q8_0 | 1.65 | 2.01 | 2.06 | Yes |
| Qwen2.5-Coder 3B | Q4_0 / Q4_K_M / Q5_K_M | 2.00 / 2.10 / 2.44 | 2.37–2.81 | 2.44–2.88 | Yes to tight |
| | Q8_0 | 3.62 | 3.99 | 4.06 | No |
| Qwen3 0.6B | Q4_0 | 0.38 | 0.85 | 1.08 | Yes |
| | Q4_K_M | 0.40 | 0.87 | 1.10 | Yes |
| | Q5_K_M | 0.44 | 0.91 | 1.14 | Yes |
| | Q8_0 | 0.80 | 1.27 | 1.50 | Yes |
| Qwen3 1.7B | Q4_0 | 1.06 | 1.58 | 1.81 | Yes |
| | Q4_K_M | 1.11 | 1.63 | 1.86 | Yes |
| | Q5_K_M | 1.26 | 1.78 | 2.01 | Yes |
| | Q8_0 | 1.83 | 2.35 | 2.58 | Yes |
| Qwen3 4B | Q4_0 | 2.38 | 3.02 | 3.31 | Tight / risky |
| | Q4_K_M | 2.50 | 3.14 | 3.43 | Tight / risky |
| | Q5_K_M | 2.89 | 3.53 | 3.82 | No |
| | Q8_0 | 4.28 | 4.92 | 5.21 | No |

Caveats:

- Qwen3 models have a "thinking" mode that can write long outputs. Disable it
  (`/no_think`) or cap output tokens to avoid long KV growth.
- Qwen3's 8 KV heads make its cache 4–8x larger than Qwen2.5's at the same size.
  That is why Qwen3 0.6B at 4K uses more memory than Qwen2.5 0.5B.
- On a real device, add the file's page cache and `llama.cpp` buffers; use
  `--no-mmap` or keep the model file hot to avoid flash reads during generation.
- A measured data point on a Snapdragon 8 Gen 2 (Galaxy S23, 8 GB) in
  llama.cpp discussion #22791: Llama 3.2 3B Q4_K_M and Qwen3.5 2B worked;
  Gemma 4 caused OOM reboots (RAM constraint). This supports 3B Q4 as the ceiling.
  <https://github.com/ggml-org/llama.cpp/discussions/22791>

## 3. Which quants make sense

### (a) CPU on the SM8550 arm64 cores

- **Q4_0** or **Q4_K_M** are the sweet spot. The 4 big cores (one X3, four A715/A710)
  are memory-bandwidth limited during decode, so 4-bit weights are about twice as fast
  as 8-bit. Q4_K_M has slightly better quality per byte; Q4_0 has a faster ARM repack
  path in llama.cpp and is the format used by most phone benchmarks.
- **Q5_K_M** is a reasonable choice for 0.5–1.5B models if memory is not tight
  (a small quality gain for ~15% slower decode).
- **Q8_0** is near-lossless and worth it for 0.5B/0.6B (under 1 GB). It costs speed on
  1.7B and is usually too big or too slow on 3B+.
- Threads: use **6 threads** (`-t 6`), which maps to the big/prime cores on this chip.
  The 3 little A510 cores add sync overhead and can slow generation. llama.cpp's
  Android/Snapdragon docs default to `-t 6`.
- Qwen2.5-Coder is the same architecture and sizes as Qwen2.5, so the same quant
  choice applies.

### (b) Hexagon NPU (HTP v73)

- **NPU runtimes want low-bit weights with 16-bit or 8-bit activations.**
  - Qualcomm QNN / AI Hub / AIMET notation: **W4A16** = INT4 weights + INT16
    activations, "common for LLMs" and the default for prebuilt LLM bundles on AI Hub;
    W8A16 = INT8 weights + INT16 activations; W8A8 = both INT8; W4A8 = INT4 weights,
    INT8 activations. HTP supports A8, A16 and FP16 activations.
    Sources:
    <https://qualcomm.github.io/aimet-pages/releases/latest/get_started/essentials.html>,
    <https://geniex.aihub.qualcomm.com/en/models/supported>,
    <https://docs.qualcomm.com/doc/80-63442-10/topic/htp_backend.html> (2026-11-09),
    <https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_guidelines_int4_weights.html> (2026-12-01).
  - **llama.cpp Hexagon backend** takes ordinary GGUF files, repacks weights into
    2D tiles, and supports **Q4_0, Q5_0/1, Q8_0, IQ4_NL, IQ4_XS, MXFP4, K-quants,
    Q1_0, Q2_0**. Its default matmul is **W8A8 HMX** (8-bit activations) with FP16
    intermediates, and it can use FP16 HMX. Q4_0 is the best-tested and smallest;
    Q4_K_M/Q5_K_M also work.
    Source: <https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/developer.md>
    and <https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/README.md>.
- **What is known for Qwen specifically on SM8550:**
  - llama.cpp's Hexagon backend ran Qwen3 0.6B/1.7B/4B on Snapdragon 8 Elite Gen 5
    (Q4_0) and Qwen3.5 2B on Snapdragon 8 Gen 2 (discussion #22791). So the Qwen
    architecture works on HTP.
  - A prebuilt **Qwen3-1.7B `a16w8` LiteRT-LM bundle for SM8550** exists (2.0 GB,
    HTP v73):
    <https://huggingface.co/orcal-alarm/orcal-alarm-litertlm-qualcomm>. That is
    W8A16 (8-bit weights, 16-bit activations).
  - MNN's QNN backend maps 8 Gen 2 to Hexagon v73 and supports Qwen on NPU.
    Qualcomm AI Hub LLM bundles are usually W4A16.
  - I found **no published benchmark of Qwen2.5/Qwen3 W4A16 on this exact phone**.
    Treat the NPU speed below as an estimate.
- **Quantization loss (brief):** Going from FP16 to 4-bit generally costs a small
  amount of quality; Q5_K_M/Q6_K and Q8_0 recover most of it, and Q4_K_M is usually
  close to FP16 on small models. Qwen publishes a quantized-vs-bf16 evaluation at
  <https://qwen.readthedocs.io/en/latest/benchmark/quantization_benchmark.html>.
  One caveat from research on NPUs: the fixed hardware format (per-channel INT4
  weights, per-tensor INT16 activations) can lose more accuracy than good CPU
  quantization; the T-MAN paper reports 1.45x worse perplexity using the NPU's native
  format (<https://arxiv.org/html/2511.11248>, 2025-11-14). Test quality before
  trusting a hard quant on the NPU.
- **Practical NPU policy:** use **Q4_0** for the NPU now (it is supported, small, and
  the default in Hexagon examples). For a QNN/AI Hub path, prepare a **W4A16** build
  of the model, or use the prebuilt Qwen3-1.7B `a16w8` bundle.

## 4. Expected speed on this chip

All CPU numbers are decode (generation) tokens/s unless noted. Prefill is the
prompt-processing rate.

| Source | Device / chip | Model | Result |
|---|---|---|---|
| llama.cpp discussion #22791 (2026-05-07) | Galaxy S23, Snapdragon 8 Gen 2, 6 threads | Qwen3.5 2B Q4_K_M | CPU 14.63 t/s decode, 25.60 pp512; HTP 4.73 t/s decode, 39.22 pp512 |
| same | same | Llama 3.2 3B Q4_K_M | CPU 9.78 t/s decode, 30.47 pp512; HTP 8.40 t/s decode, 28.50 pp512 |
| np2-llm-bench (2026-08-15) | Nothing Phone 2, Snapdragon 8+ Gen 1, 4 threads | Qwen2.5-1.5B Q4_K_M | CPU 21.2 t/s decode, 94.9 pp512 |
| saksham-991/hexagon-v73-npu-llm | Xiaomi Pad 7, Hexagon v73 (Snapdragon 7+ Gen 3, not 8 Gen 2) | Qwen3-1.7B Q4_0 | HTP ~40 t/s decode, ~250 t/s prefill (author's numbers, not reproduced by a committed script) |
| openweights snapdragon-pd-matrix (2026-10-24 to 11-10) | Snapdragon 8 Elite Gen 5 (SM8850), not 8 Gen 2 | Qwen3 1.7B Q4_0 | CPU 33.1, NPU 29.9 t/s decode; 4B CPU 15.27, NPU 15.35 |
| ertas.ai blog (2026-04-01) | Snapdragon 8 Gen 2, ranges | 1B-class Q4_K_M | CPU 25–35 t/s; 3B-class 12–18 t/s |

Links:
<https://github.com/ggml-org/llama.cpp/discussions/22791>,
<https://github.com/xiziphus/np2-llm-bench>,
<https://github.com/saksham-991/hexagon-v73-npu-llm>,
<https://github.com/ExperimentalMachines/openweights/blob/main/docs/research/snapdragon-pd-matrix.md>,
<https://www.ertas.ai/blog/llm-android-benchmarks-snapdragon-tensor>.

### Realistic expectations for this phone

- **CPU, Qwen2.5 1.5B Q4_K_M: about 15–25 t/s decode (guess).** Basis: 21.2 t/s on
  the slower 8+ Gen 1, and Qwen3.5 2B at 14.6 t/s on the same 8 Gen 2 class. The
  1.5B model has fewer parameters and standard attention, so it should land in this
  range with `-t 6`. Prefill should be about 60–120 t/s (guess).
- **CPU, Qwen2.5 0.5B Q4: about 40–60 t/s decode (guess).**
- **CPU, Qwen2.5 3B Q4: about 10–14 t/s decode (guess).** The measured Llama 3.2 3B
  was 9.78 t/s on the Galaxy S23.
- **NPU, Qwen3 1.7B / Qwen2.5 1.5B Q4_0: about 20–40 t/s decode and 150–300 t/s
  prefill (guess).** Basis: the Pad 7 HTP v73 result (~40 t/s) and the fact that the
  same-generation 8 Gen 2 HTP in llama.cpp measured below the Pad 7. On the Galaxy S23
  with the current llama.cpp build, HTP was slower than CPU for both tested models
  (4.73 vs 14.63 t/s for Qwen3.5 2B). **Do not assume the NPU is faster yet**; it
  must be measured on this phone.
- **Thermals:** heavy CPU decode raises the SoC temperature and the kernel can cap
  big-core clocks. The 8 Gen 2 throttles under sustained load; shorter chats hold
  full speed longer.

## 5. How to get and run it on the phone today (CPU, no NPU)

Nothing here was run on the phone.

### Hugging Face repos, gating and tokens

| Model | Repo |
|---|---|
| Qwen2.5 0.5B | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` |
| Qwen2.5 1.5B | `Qwen/Qwen2.5-1.5B-Instruct-GGUF` |
| Qwen2.5 3B | `Qwen/Qwen2.5-3B-Instruct-GGUF` |
| Qwen2.5-Coder 0.5B | `Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF` |
| Qwen2.5-Coder 1.5B | `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF` |
| Qwen2.5-Coder 3B | `Qwen/Qwen2.5-Coder-3B-Instruct-GGUF` |
| Qwen3 0.6B | `Qwen/Qwen3-0.6B-GGUF` (Q8_0 only) or `unsloth/Qwen3-0.6B-GGUF` (all quants) or `ggml-org/Qwen3-0.6B-GGUF` (Q4_0, Q8_0) |
| Qwen3 1.7B | `Qwen/Qwen3-1.7B-GGUF` (Q8_0 only) or `unsloth/Qwen3-1.7B-GGUF` (all quants) |
| Qwen3 4B | `Qwen/Qwen3-4B-GGUF` or `unsloth/Qwen3-4B-GGUF` (all quants) |

- **Gating:** Checked on 2026-12-21 through the Hugging Face API:
  `Qwen/Qwen2.5-3B-Instruct` and `Qwen/Qwen2.5-3B-Instruct-GGUF` return
  `"gated": false`, `"private": false`. The 0.5B/1.5B and Coder repos are Apache-2.0
  and also public. Qwen3 0.6B/1.7B/4B are Apache-2.0 and public. **No Hugging Face
  token is needed for any of these downloads.** A token only raises rate limits.
- **License exception:** Qwen2.5 **3B** uses the `qwen-research` license (custom terms,
  see the `LICENSE` file in the repo), not Apache-2.0. It is public but read the
  license before commercial use. Qwen2.5 0.5B/1.5B and Qwen2.5-Coder are Apache-2.0.

### Build llama.cpp for Android arm64

Two documented routes (from <https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md>):

**A. Termux on the phone**

```sh
apt update && apt upgrade -y
apt install git cmake libandroid-spawn
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build
cmake --build build --config Release -j4
```

Binaries land in `build/bin/`. This builds on the phone and warms it up; expect a
slow build and some battery use.

**B. Cross-compile on a Linux host with the Android NDK**

```sh
cmake \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 \
  -DGGML_NATIVE=OFF \
  -DGGML_OPENMP=OFF \
  -DGGML_LLAMAFILE=OFF \
  -DLLAMA_OPENSSL=OFF \
  -B build-android
cmake --build build-android --config Release -j4
cmake --install build-android --prefix <install-dir> --config Release
```

Copy `bin/` and `lib/` to the phone (for example `/data/local/tmp/llama`) and set
`LD_LIBRARY_PATH` to `lib/`. The repo's `bench/gate1.sh` already documents this layout
(`/data/local/tmp/llama/bin`, `/data/local/tmp/llama/lib`).

### Download and run

```sh
# On a host with huggingface_hub:
pip install -U huggingface_hub
hf download Qwen/Qwen2.5-1.5B-Instruct-GGUF qwen2.5-1.5b-instruct-q4_k_m.gguf --local-dir .
adb push qwen2.5-1.5b-instruct-q4_k_m.gguf /data/local/tmp/models/

# On the phone:
./build/bin/llama-cli -m /data/local/tmp/models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  -c 2048 -t 6 -ngl 0 -co -cnv \
  -p "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
```

- `-c 2048` (or `4096`) sets context; keep it at 2K for the first test.
- `-t 6` uses the big/prime cores.
- `-ngl 0` keeps it on the CPU. Omit `-ngl` flags; there is no GPU/NPU needed today.
- For Qwen3, add `/no_think` to the prompt or limit `-n` to avoid long thinking output.
- Optional check before real use: `bench/gate1.sh` runs `llama-bench` over quants and
  memory/thermal sampling. It is a repo script and was not run for this doc.

### For the NPU later (do not do this yet)

- llama.cpp's Hexagon backend docs: build with
  `scripts/snapdragon/build.py --target adb --push` (uses Docker with the Hexagon SDK
  and Android NDK), then run with `-ngl 99 --device HTP0` and a Q4_0 model. The phone
  needs `libggml-hexagon.so` and `libggml-htp-v73.so`.
  Source: <https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/README.md>.
- Alternative: the prebuilt SM8550 (HTP v73) Qwen3-1.7B `a16w8` LiteRT-LM file:
  <https://huggingface.co/orcal-alarm/orcal-alarm-litertlm-qualcomm>.

## Summary table

Speed values marked "guess" are estimates from other phones; none were measured on
this `rtwo`.

| Model | Quant | File size | Fits | Best target | Expected speed (decode) |
|---|---|---:|---|---|---|
| Qwen2.5 0.5B | Q4_K_M | 0.49 GB | Yes | CPU or NPU | ~40–60 t/s CPU (guess) |
| Qwen2.5 0.5B | Q8_0 | 0.68 GB | Yes | CPU | ~25–45 t/s CPU (guess) |
| Qwen2.5 1.5B | Q4_K_M | 1.12 GB | Yes | CPU | ~15–25 t/s CPU (guess) |
| Qwen2.5 1.5B | Q4_0 | 1.07 GB | Yes | NPU (Q4_0 format) | ~20–40 t/s NPU (guess) |
| Qwen2.5 1.5B | Q5_K_M | 1.29 GB | Yes | CPU | ~12–20 t/s CPU (guess) |
| Qwen2.5 1.5B | Q8_0 | 1.89 GB | Yes | CPU (quality) | ~8–14 t/s CPU (guess) |
| Qwen2.5 3B | Q4_K_M | 2.10 GB | Yes (~1.3 GB left) | CPU | ~10–14 t/s CPU (guess) |
| Qwen2.5 3B | Q8_0 | 3.62 GB | No | — | — |
| Qwen2.5-Coder 1.5B | Q4_K_M | 1.12 GB | Yes | CPU | ~15–25 t/s CPU (guess) |
| Qwen3 0.6B | Q4_K_M | 0.40 GB | Yes | CPU or NPU | ~50–70 t/s CPU (guess) |
| Qwen3 1.7B | Q4_K_M | 1.11 GB | Yes | CPU | ~14–22 t/s CPU (guess) |
| Qwen3 1.7B | Q4_0 | 1.06 GB | Yes | NPU (Q4_0 format) | ~20–40 t/s NPU (guess) |
| Qwen3 1.7B | Q8_0 | 1.83 GB | Yes | CPU | ~8–12 t/s CPU (guess) |
| Qwen3 4B | Q4_K_M | 2.50 GB | Tight / risky (~3.4 GB at 4K) | CPU | ~9–13 t/s CPU (guess) |
| Qwen3 4B | Q8_0 | 4.28 GB | No | — | — |

**Recommended pick for CPU now:** **Qwen2.5-1.5B-Instruct Q4_K_M**
(`Qwen/Qwen2.5-1.5B-Instruct-GGUF`, 1.12 GB, ~1.5 GB RAM with 2K context). It fits
with about 2.4 GB to spare, runs on 6 threads, and has the best speed/quality balance
for this phone. Use Qwen2.5-Coder-1.5B Q4_K_M if the job is code, or Qwen2.5 3B
Q4_K_M only for short 2K contexts when better answers matter more than speed.

**Recommended pick to prepare for the NPU:** **Qwen3-1.7B Q4_0** (1.06 GB,
`unsloth/Qwen3-1.7B-GGUF` or build from the official repo) for the llama.cpp Hexagon
path, or a **W4A16** QNN build of **Qwen2.5-1.5B** for the QNN/AI Hub path.
Qwen2.5-1.5B at Q4_0 is the safe fallback if Qwen3's 8 KV heads make the 4K cache too
large. Test both with `llama-bench` on the phone before committing.

## Measured Qwen4-35B-A3B IQ1_S with paged KV on this phone (2026-12-23)

These are measured numbers on `rtwo` (`ZY22JH55BV`), replacing estimates for
the Qwen4 MoE model. Model: `Qwen4-35B-A3B-UD-IQ1_S` (2 GGUF files,
`/data/local/tmp/qwen4/models`), arm64 `llama-cli-pager`, `-ngl 0 -t 4
--fit off --no-mmproj --no-warmup --reasoning off --temp 0 --seed 1`, expert
pager 2500 MiB LRU (8 workers), `q4_0` KV with `LLAMA_KV_PAGED=1`,
`LLAMA_KV_PAGED_INDEXER_COMPACT=1`, `HOT_MB=32`, `INDEXER_HOT_MB=16`, `SINK=4`,
`TOPK=64`. Raw logs and table: `patches/pager-run/phone-kv/results/`.

| Run (ctx, prompt) | Prompt t/s | Gen t/s | Peak RSS MiB | Low avail MiB | Max swap MiB | LMK kills |
|---|---:|---:|---:|---:|---:|---:|
| 4k full prompt (ctx 16384) | 12.8 | 4.9 | 4693.0 | 492.9 | 71.4 | 0 |
| 16k full prompt (ctx 16384) | 11.0 | 4.1 | 4595.1 | 512.4 | 532.3 | 0 |
| 32k full prompt (ctx 32768) | 10.1 | 3.9 | 4628.6 | 409.6 | 3112.2 | 3 |
| 65k short prompt (ctx 65536) | 11.1 | 4.2 | 4440.0 | 503.8 | 2378.8 | 8 |
| 128k short prompt (ctx 131072) | 11.6 | 4.0 | 4630.4 | 568.0 | 425.4 | 0 |

Safety verdict: on this 7.1 GiB phone the safe full-context limit is **16k**
(usable, 0 kills, ~0.5 GiB swap, ~0.5 GiB available; use 4k for comfort, 71 MiB
swap). **32k is not safe** (3.1 GiB swap, 3 LMK kills) and 65k is worse (8 LMK
kills, 2.4 GiB swap). The 128k run exits 0 with 425 MiB swap and 0 kills only
because it prefilled the short prompt (~4k tokens); it is not a full 128k
prompt result and is expected to fail like 32k or worse under full load or app
memory pressure. Dense vs paged at 32k (short prompt) was 4577 vs 4590 MiB peak
RSS, but paged used 170.7 MiB less logical KV (54.30 vs 225.00 MiB), had 63.5
MiB more low available RAM, and 187 MiB less swap (587 vs 400 MiB), both 0
kills. K sweep at 32k: K64/128/256 fit with 0 kills and identical 47.97 MiB hot
+ 6.33 MiB compact, saving 170.7 MiB (~6.2 whole-expert slots/layer, ~248
total; or ~4.8 LRU slices/layer). K2048 fits on the short prompt with 0 kills
but is all blocks (320+6.33 MiB) and gives no saving. LFU vs LRU at 16k: LRU
won (median gen 3.6 vs 2.1 t/s, 3982 vs 4375 MiB peak, hit rate 0.789 vs
0.755). Two-turn agent prompt at the best setting produced one clean
`edit_file` tool call with no repetition or invented test output (truncated at
the 64-token cap).

Recommended defaults on this phone: `-c 16384` (4096 for headroom), `-ctk q4_0
-ctv q4_0`, `LLAMA_KV_PAGED=1 LLAMA_KV_PAGED_INDEXER_COMPACT=1
LLAMA_KV_PAGED_TOPK=64 LLAMA_KV_PAGED_SINK=4 LLAMA_KV_PAGED_HOT_MB=32
LLAMA_KV_PAGED_INDEXER_HOT_MB=16`, 2500 MiB LRU expert pager, `-t 4`, `-ngl 0
--fit off --no-mmproj --no-warmup`.
