# Running Qwen on the Hexagon NPU of the Motorola rtwo (Snapdragon 8 Gen 2)

Research date: 2026-12-21. Target: Motorola Edge+ 2023 (`rtwo`), Snapdragon 8 Gen 2
(`kalama`, SM8550, Hexagon v73, SoC model 43), Android 16, build
`W1TRS36H.56-13-1-5`, Magisk root, 8 GB RAM.

Nothing here was run on the phone. This is a web study of public sources. Each
path says what is proven on a stock (often non-root) Android phone and what is
not. Where a source is silent or conflicting, it says "unconfirmed".

## Short summary

- The phone's NPU is Hexagon HTP v73. Qualcomm's QAIRT/QNN lists SM8550 as a
  supported Android target (QAIRT overview v2.53.0, 2026-12-01).
- The low-level work is the same in most paths: an HTP-compiled model
  (context binary, `.pte`, or HTP skeleton library) runs on the cDSP through
  FastRPC (`libcdsprpc.so`), with runtime libraries pushed by `adb` to
  `/data/local/tmp` or bundled in an app. Root is not normally needed.
- Qualcomm's own prebuilt Qwen NPU bundles (AI Hub / Genie / GenieX) stop at
  Snapdragon 8 Elite and newer for phones. They do not list SM8550. You can ask
  AI Hub Workbench to compile one for SM8550 (free account), but that result on
  SM8550 is unconfirmed in the sources.
- `llama.cpp` `ggml-hexagon` is experimental but has real reports on SM8550 /
  Android 16 with Qwen (small models, `Q4_0`). It needs no account, no license
  acceptance, and no root. It is the easiest first try.
- ExecuTorch's Qualcomm backend has the clearest Qwen support list for v73
  (Qwen2.5 0.5B/1.5B, Qwen3 0.6B/1.7B) and is verified by the project on SM8550
  (Galaxy S23), but it needs Linux, the QNN SDK, and a large host for export.

---

## 1. Qualcomm AI Engine Direct / QNN SDK (QAIRT) and context binaries

**What it is.** Qualcomm's low-level NPU API ("Qualcomm AI Engine Direct",
"QAIRT", formerly "QNN SDK"). A model is compiled into an HTP-specific context
binary (`.bin`) or model library (`.so`) using `qnn-context-binary-generator`
or the offline converter. On the device `libQnnHtp.so`, `libQnnHtpPrepare.so`,
`libQnnHtpV73Stub.so` (CPU side) and `libQnnHtpV73Skel.so` (Hexagon side)
execute it on the NPU.
Sources:
- Backend library names: <https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/backend.html> (2026-11-09)
- Supported SoCs table: <https://docs.qualcomm.com/doc/80-63442-10/topic/QNN_general_overview.html> (v2.53.0, 2026-12-01): `SD 8 Gen 2 (SM8550) | aarch64-android | 43 | V73`
- Context binary generator tool: <https://docs.qualcomm.com/doc/80-63442-10/topic/general_tools.html> (2026-09-03)

**Qwen support and quantization.**
- QNN itself has no Qwen runtime. Qwen support comes from the layer that builds
  the graphs (AI Hub, ExecuTorch, ONNX Runtime, Genie).
- HTP runs quantized graphs. Qualcomm AI Hub's GenieX docs list `w4a16`
  (int4 weights, int16 activations, the most common) and `w4` (int4 weights,
  float activations) for the HTP; AI Hub's summary table lists NPU precision
  FP16*, INT16, INT8, and Qwen2.5-1.5B used "w4 + w8 (few layers) with fp16
  activations" (<https://github.com/qualcomm/ai-hub-models>, accessed
  2026-12-21; archived Qwen2.5-1.5B card 2025-11-10).
- So the accepted formats are int4/int8/int16 weights with int8/int16/fp16
  activations. Plain GGUF K-quants are not QNN formats.

**What you need.**
- Download QAIRT Community SDK. Qualcomm publishes a direct download link on
  the product page:
  <https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk>
  (or <https://softwarecenter.qualcomm.com/catalog/item/Qualcomm_AI_Runtime_Community>,
  or QPM with a Qualcomm account). Accept the Qualcomm AI Engine Direct SDK
  Product License Agreement.
- For a CPU-run demo, push the aarch64 Android libs and the matching
  `hexagon-v73/unsigned/libQnnHtpV73Skel.so` plus the `.bin` to
  `/data/local/tmp`, set `LD_LIBRARY_PATH` and `ADSP_LIBRARY_PATH` to
  `.../lib/hexagon-v73/unsigned`, and run `qnn-net-run` or the Genie CLI.
- For a real LLM you normally use Genie / AI Hub (see sections 2 and 3), not
  raw `qnn-net-run`, because you need the prefill/decode loop, KV cache, and
  tokenizer.

**Android 16 / root.** No ROM rebuild. Official QAIRT Android toolchain is
`aarch64-android`. Runs from `adb shell` in `/data/local/tmp` or from an app.
Root is not required (it uses the public `libcdsprpc.so` FastRPC path; an
Android app must declare `<uses-native-library android:name="libcdsprpc.so"/>`).
Not tested on this phone.

**Limits and risks.**
- License is proprietary (Qualcomm AI Engine Direct SDK Product License
  Agreement, text mirrored at
  <https://gist.github.com/nbatchelder/89a2a2463dc68f987d183be42249214d>).
  Redistribution of the QAIRT runtime `.so` files in a public app is not
  clearly allowed: an open question on GenieX asks exactly this and was not
  answered in the excerpt (<https://github.com/qualcomm/GenieX/issues/1735>,
  2026-12-12). GenieX's own third-party notices say the QAIRT runtime is under
  the QAIRT EULA and is not BSD-3-Clause
  (<https://github.com/qualcomm/geniex-qairt-plugin/blob/main/THIRD_PARTY_NOTICES.md>).
  For personal use on your own phone this is a non-issue; for shipping, check
  the license.
- You must match QAIRT runtime version and the version used to compile the
  context binary. AI Hub notes binaries compiled for an older HTP can run on
  newer chips but performance suffers; the reverse (newer binary on SM8550) is
  not guaranteed.
- The Hexagon SDK itself is not fully public. QAIRT Community is public, but
  the full Hexagon SDK needs a Qualcomm developer account. This matters for
  custom op packages and for direct HTP kernels, not for running a QNN context
  binary.

## 2. Qualcomm AI Hub (models and compiler) + Genie / GenieX runtime

**What it is.**
- Qualcomm AI Hub Models (<https://github.com/qualcomm/ai-hub-models>) and AI
  Hub Workbench (<https://workbench.aihub.qualcomm.com/>) provide Qwen model
  recipes, quantization, and hosted compilation into QNN context binaries /
  Genie bundles.
- Genie is Qualcomm's on-device LLM runtime (`libGenie.so`, `genie-t2t-run`,
  Android ChatApp) that runs a Genie bundle (context binaries + `genie_config.json`
  + tokenizer) on HTP.
- GenieX (<https://github.com/qualcomm/GenieX>, formerly NexaSDK) is the
  open-source (BSD-3-Clause) community runtime: a CLI/Python/Android SDK with
  two runtimes: `llama_cpp` (GGUF via ggml-hexagon NPU, or GPU/CPU) and
  `qairt` (precompiled AI Hub bundles, NPU only). Qualcomm says Genie support
  will be deprecated in favor of GenieX
  (<https://github.com/qualcomm/ai-hub-models/blob/main/src/qai_hub_models/models/qwen3_4b/README.md>).

**Qwen models that exist on AI Hub (as of 2026-12-21).**
- Qwen2-7B-Instruct, Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct, Qwen3-0.6B,
  Qwen3-1.7B, Qwen3-4B, Qwen3-4B-Instruct-2507, Qwen3-8B, Qwen3.5 variants,
  Qwen2.5-VL-7B-Instruct (listed in the AI Hub Models README and release notes
  v0.60.0, 2026-08-13; and model pages).
- Precision is `w4a16` (Qwen3-4B, Qwen3-8B) or `w4 + w8` with fp16 activations
  (Qwen2.5-1.5B). Quantization is baked into the bundle at compile time; there
  is no runtime precision switch.

**SM8550 support: the important gap.**
- The QAIRT and AI Hub device tables do list Snapdragon 8 Gen 2 / SM8550:
  `qualcomm-snapdragon-8gen2`, `htp_version: 73`, reference device Samsung
  Galaxy S23, `supports_fp16: true`
  (<https://raw.githubusercontent.com/qualcomm/ai-hub-models/v0.64.0/src/qai_hub_models/devices_and_chipsets.yaml>).
- But the published pre-exported Qwen bundles do not include SM8550:
  - `qualcomm/Qwen3-4B` on Hugging Face lists GENIE / GENIEX_QAIRT `w4a16`
    bundles only for Snapdragon 8 Elite, 8 Elite Gen 5, X/X2 Elite, X Plus,
    Dragonwing IQ-8275/IQ-9075/Q-8750 (accessed 2026-12-21).
  - Qwen3-1.7B AI Hub page (v0.68/v0.69) says "Not supported ... on any Mobile
    chipset"; its supported devices are 8 Elite / 8 Elite Gen 5 Galaxy, X
    Elite/X2, Dragonwing (accessed 2026-12-21).
  - An independent test notes: "the `geniex_qairt` W4A16 Qwen3 1.7B bundles for
    phone chips are the Snapdragon 8 Elite for Galaxy and 8 Elite Gen 5 for
    Galaxy ones; there is none for the Galaxy S23's SM8550"
    (<https://github.com/a-ghorbani/xebench/blob/main/docs/experiments/geniex-inapp.md>).
- Qualcomm AI Hub Workbench is free to use and can compile a model for a device
  you choose; you need a Qualcomm account (<https://myaccount.qualcomm.com/signup>).
  The Qwen model recipes accept a target device
  (`qai-hub-models export qwen3_0_6b ...`). Whether a Qwen LLM export for
  SM8550 compiles and runs on this phone is **unconfirmed** in the sources.
  An older ai-hub-apps answer said there are no ready-made Qwen 2.5 context
  binaries and you must compile them yourself
  (<https://github.com/qualcomm/ai-hub-apps/issues/89>, 2025-08-01).

**GenieX Android support.**
- The GenieX Android SDK is on Maven Central
  (`com.qualcomm.qti:geniex-android`), pulls weights from Hugging Face/AI Hub
  in-app (needs `INTERNET` permission), and requires `minSdk 27`.
- Official Android support: Snapdragon 8 Elite (SM8750) or 8 Elite Gen 5
  (SM8850) only (<https://geniex.aihub.qualcomm.com/en/get-started/platforms>
  and `.../run/android/install`, accessed 2026-12-21). It says "GenieX may run
  on other Snapdragon parts within the same families" but SM8550 is not in the
  validated set. Running GenieX on SM8550 is **unconfirmed**.
- The `llama_cpp` runtime inside GenieX accepts GGUF and can target the NPU
  with `Q4_0`; that uses the same ggml-hexagon stack as section 4.

**Genie tutorial requirements.**
- Hexagon v73 or newer (SM8550 qualifies), Android 15+, QAIRT SDK v2.29.0+,
  `qai-hub-models`. RAM guidance: 16 GB+ for 7B+ or 4096 context, **12 GB+ for
  3B+ models**. This 8 GB phone should stay at 0.5B-1.7B and short context.
  Sources: <https://github.com/qualcomm/ai-hub-apps/blob/main/tutorials/llm_on_genie/README.md>
  (accessed 2026-12-21), model cards.

**Deployment on a stock rooted phone.** Push a Genie bundle and QAIRT libs to
`/data/local/tmp`, run `genie-t2t-run -c genie_config.json`, or use the GenieX
Android SDK in an app. No ROM rebuild and no root needed for adb shell. Matches
Android 16.

**Limits and risks.**
- No stock SM8550 Qwen bundle today.
- AI Hub Workbench compile step needs a Qualcomm account and depends on their
  hosted service (free today, no SLA).
- Genie is being deprecated in favor of GenieX.
- Same QAIRT license/redistribution caveat as section 1.
- 8 GB RAM is below Qualcomm's 12 GB guidance for 3B+ models.

## 3. ONNX Runtime QNN execution provider

**What it is.** ONNX Runtime's QNN EP builds a QNN graph from an ONNX model and
runs it on HTP/GPU/CPU through the QNN SDK. It supports a QNN context binary
cache so the compiled graph can be reused.
Source: <https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider>
(accessed 2026-12-21).

**Qwen support and quantization.** ORT QNN EP itself has no LLM loop and no Qwen
example. It runs QDQ ONNX models (int8/int4 QDQ) and needs static shapes.
Qwen would have to be converted to ONNX, quantized to QDQ, and combined with a
tokenizer/KV-cache loop (e.g. ONNX Runtime GenAI, not verified here). These
sources do not show a working Qwen-on-HTP recipe for SM8550; **unconfirmed**.

**What you need.** Download QAIRT/QNN SDK, build ONNX Runtime for Android with
`--use_qnn static_lib --qnn_home <QNN_SDK>` (Linux build host, NDK), and push
libs plus the model to the phone. Or use the `com.qualcomm.qti:qnn-runtime`
Maven artifact in an Android app with the ONNX Runtime Android QNN package.

**Limits and risks.** High effort for an LLM; most community Qwen-on-Snapdragon
work uses ExecuTorch or llama.cpp instead. QAIRT license applies.

## 4. llama.cpp Hexagon / QNN backends (`ggml-hexagon`)

**What it is.** An experimental backend in upstream llama.cpp
(`ggml/src/ggml-hexagon`) that runs GGML matmuls and LLM ops on the Hexagon NPU
through Qualcomm's dspqueue/FastRPC. It is not the QNN stack: it ships its own
HLOS library `libggml-hexagon.so` and HTP skeleton libraries
`libggml-htp-v73.so` (and v75/v79/v81).
Sources:
- <https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/README.md>
  (accessed 2026-12-21)
- <https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/developer.md>

**Qwen support and quant formats.**
- Any GGUF Qwen model works at the GGUF level. For the NPU, the project and
  GenieX docs say **`Q4_0` is the best-supported format**; `Q8_0`, `MXFP4`,
  `FP32` are listed in the backend PR; K-quants (`Q4_K_M`, `Q5_K_M`,
  `UD-*`) are not optimized for the NPU and usually land on GPU/CPU
  (<https://geniex.aihub.qualcomm.com/en/models/supported>, accessed
  2026-12-21; PR #16547, 2025-10-13).
- Internally the backend defaults to `W8A8` integer HMX for batched matmul with
  fp16 intermediates (`--hex-mm-select 3`, `--hex-oplower 1`). So the runtime
  format is W8A8 on HTP even when the file is `Q4_0`.
- Small Qwen sizes seen working: Qwen3-0.6B Q4_0 on stock Galaxy S24/S25
  (SM8650/SM8750, non-root APK) (llamadart issue #260, 2026-12-01); Qwen3.5-2B
  and Qwen3.5-4B Q4_0 on Galaxy S23 SM8550 / Android 16 (discussion #22791,
  2026-05-07, and PocketPal PR #1125, 2026-12-01).

**SM8550 evidence (measured by others).**
- Galaxy S23 (SM8550, Android 16, HTP v73) with Qwen3.5-2B Q4_K_M:
  HTP 39.22 pp512 t/s / 4.73 tg128 t/s vs CPU 25.60 / 14.63. Llama 3.2 3B
  Q4_K_M: HTP 8.40 vs CPU 9.78 tg128 t/s. K-quants are the slow case
  (<https://github.com/ggml-org/llama.cpp/discussions/22791>, 2026-05-07).
- Galaxy S23 with Qwen3.5-4B Q4_0 on Hexagon: app aborted at load until
  `GGML_HEXAGON_HOSTBUF=0` was set, then loaded and ran at pp ~483 t/s
  (PocketPal PR #1125, 2026-12-01). The upstream README documents
  `GGML_HEXAGON_HOSTBUF=0` / `--no-host` for older drivers/firmware.
- Upstream issue #26123 (2026-07-25): on SM8550, 1B works but 4B+/7B hits
  `dspqueue_read failed: 0x0000002e` during graph compute. So 4B on v73 is
  not yet reliable.
- Upstream RFC #26227 (2026-08-22) lists Snapdragon 8 Gen 2 v73 as "Not tested"
  in the fastrpc variant table.
- Mainline Linux (not Android) report on SM8550 handheld: Hexagon backend works
  with async dspqueue, Qwen3.5-0.8B Q4_0 pp512 2463 t/s, tg64 55 t/s vs CPU 50
  (discussion #23887, 2026-12-07).

**What you need.**
- Build host with Docker. llama.cpp's `scripts/snapdragon/build.py --target adb`
  uses a Qualcomm Snapdragon Toolchain container (Android NDK r29, Hexagon SDK
  6.7 community, CMake 4, Ninja). The minimal Hexagon SDK is downloaded
  automatically from <https://github.com/snapdragon-toolchain/hexagon-sdk/releases>;
  no Qualcomm account is needed for that (the full Qualcomm Hexagon SDK needs
  an account, but this build path does not).
- Cross-compile `libggml-hexagon.so` and `libggml-htp-v73.so` (plus
  `llama-cli`/`llama-bench`/`llama-server` or `llama.rn` for an app).
- Push `pkg-android` and a `Q4_0` GGUF to `/data/local/tmp` (or app
  `nativeLibraryDir` / app files; the developer doc notes `ADSP_LIBRARY_PATH`
  must point to a readable path, e.g. app `files/htp`, not `nativeLibraryDir`).
- Run: `./scripts/snapdragon/run.py --target adb --devices HTP0 -- llama-cli -m model-Q4_0.gguf -ngl 99` (or `--device HTP0`).
- An app needs `libcdsprpc.so` declared, and on Android 12+ may need unsigned
  PD / FastRPC permissions; reports show normal signed, non-root APKs work on
  stock Galaxy S24/S25.

**Android 16 / root.** No ROM rebuild, no root. Reports explicitly say no root
and no signed skeleton needed: "runs from a normal app ... no root, no signed
skel" (<https://github.com/fanakai/den/issues/110>, 2026-11-27) and
non-root signed APK on stock S24/S25 (llamadart issue #260, 2026-12-01). The
unsigned HTP skeletons load through the on-device FastRPC driver.

**Limits and risks.**
- Upstream labels it experimental. SM8550 (v73) is less tested than v75/v79;
  4B+ can hit dspqueue errors and 8 GB RAM limits model size.
- Requires Docker on a Linux host (the Fedora 192.0.2.10 machine can do
  this; the Windows PC would need Docker Desktop).
- No measured power numbers in the sources found. Do not assume lower power
  until measured on the phone; the low-power claim is plausible for the NPU
  but **unverified** here. Reports on v73 show HTP slower than CPU for
  K-quant 3B models; `Q4_0` numbers on v73 are only from the PocketPal PR
  (~483 t/s prefill, decode not quoted in the excerpt).
- `libggml-hexagon.so` must be built with `GGML_BACKEND_DL=ON` if loaded
  dynamically from an app (fanakai/den issue #110).

## 5. ExecuTorch Qualcomm backend

**What it is.** PyTorch ExecuTorch's Qualcomm backend (`backends/qualcomm`)
lowers a PyTorch model, quantizes it, and exports a `.pte` containing QNN
context binaries, then runs it on HTP through QNN.
Sources:
- <https://github.com/pytorch/executorch/blob/main/examples/qualcomm/oss_scripts/llama/README.md>
- <https://github.com/pytorch/executorch/blob/main/.wiki/backends/qnn/overview.md>
- <https://docs.pytorch.org/executorch/main/backends-qualcomm>

**Qwen support and quantization.**
- Text LLMs listed: **Qwen2.5 0.5B / 1.5B, Qwen3 0.6B / 1.7B** (also 3B/4B
  families are not in the list; Qwen3-4B is not listed).
- Quantization is weight-activation integer, not weight-only. For v73+
  (SM8550+) the default and best recipe is `use_16a4w_block` (16-bit
  activations, 4-bit per-block weights, LPBQ, group size 32); `16a8w`,
  `16a4w` per-channel, `16a16w` also exist. LPBQ needs V69+; weight sharing
  needs V73+.
  Sources: `.wiki/backends/qnn/quantization.md` and `soc-compatibility.md`.

**SM8550 support.** Officially listed: SM8550 is V73, "first arch with 16-bit
matmul". The llama example README says validated on **Samsung Galaxy S23**
(SM8550), S24, S25, OnePlus 12. The main Qualcomm backend guide says it is
verified with SM8550 and SM8450. So SM8550 is an officially tested target,
unlike AI Hub Qwen bundles.

**What you need.**
- Linux host (or WSL2) with Android NDK, Python; QAIRT/QNN SDK (Community zip,
  accept EULA) — build the QNN backend with
  `./backends/qualcomm/scripts/build.sh`, or use the Maven
  `executorch-android` `-qnn` AAR plus `com.qualcomm.qti:qnn-runtime:2.51.0`.
- Export on host with
  `python examples/qualcomm/oss_scripts/llama/llama.py --soc_model SM8550 ... --decoder_model qwen3-1_7b --model_mode hybrid --prefill_ar_len 128 ...`
  (hybrid mode can use 80-100 GB host RAM for 1B; `--model_mode kv` is lighter).
- On device, push `libQnnHtp.so`, `libQnnSystem.so`, `libQnnHtpV73Stub.so`,
  `libQnnHtpPrepare.so` (if used) and `hexagon-v73/unsigned/libQnnHtpV73Skel.so`
  plus the `.pte` to `/data/local/tmp`, then run with `LD_LIBRARY_PATH` and
  `ADSP_LIBRARY_PATH`, or build them into an Android app.
- A community pre-export exists for Qwen3-1.7B
  (<https://huggingface.co/huluhuluu/qwen3-1.7b-executorch-qnn-htp>) but it
  targets SM8650/SM8750, not SM8550.

**Android 16 / root.** No ROM rebuild; runs from `/data/local/tmp` or an
Android app with the QNN runtime dependency. Root not required. Not tested on
this phone or Android 16 here.

**Limits and risks.**
- Export/calibration is heavy: 1-4 hours for hybrid mode, large host RAM/swap,
  Linux-only tooling.
- QAIRT license applies to the runtime libs; the ExecuTorch Android AAR does
  not ship Qualcomm libs (you add `qnn-runtime` from Maven or SDK).
- 8 GB phone RAM: Qwen3-1.7B with moderate context is realistic; 4B is not in
  the supported example list.
- Cross-version matching: `.pte` must match the QNN runtime version.

## 6. Google LiteRT / LiteRT-LM NPU accelerator

**What it is.** Google's LiteRT (`CompiledModel` API) supports Qualcomm NPU
through QNN, and LiteRT-LM runs `.litertlm` LLM packages on NPU with
`--backend=npu`. Supported SoCs include SM8550 / 8 Gen 2
(<https://developers.google.com/edge/litert/next/qualcomm>).
Sources:
- <https://ai.google.dev/edge/litert/next/litert_lm_npu> (accessed 2026-12-21)

**Qwen support and quantization.** None found. The published Qualcomm
`.litertlm` NPU model table has only **Gemma3-1B** (4-bit per-channel, 1280
context) for SM8750, SM8650, SM8550. A third-party comparison confirms: "The
only NPU model published for Qualcomm is Gemma3-1B" and LiteRT-LM NPU does not
list Qwen (<https://docs.ailia.ai/en/llm/qnn.html>, accessed 2026-12-21).
Converting Qwen to `.litertlm` for QNN HTP yourself is **not documented** here.

**What you need.** QAIRT libraries, Linux + Android NDK r28b+, Bazel build of
`litert_lm_main` and the Qualcomm dispatch library, push `.litertlm` + QAIRT
libs to `/data/local/tmp`. No root, no ROM rebuild.

**Known issue on SM8550.** LiteRT-LM issue #2079 (2026-04-27) reports NPU init
failing on Snapdragon 8 Gen 2 with "No usable Dispatch runtime found" using
Gemma3-1B SM8550 model and QAIRT 2.44. So even the one supported model has a
reported SM8550 problem; resolution not confirmed.

**Verdict.** Not a Qwen path today unless you build a Qwen LiteRT conversion
yourself (unconfirmed).

## 7. MLC-LLM

**What it is.** TVM-based LLM compiler/runtime with Android OpenCL Adreno GPU
support. There is no maintained Hexagon NPU backend in MLC-LLM's current
platform table (Android row lists OpenCL Adreno), and maintainers said in 2024
that MLC uses Adreno GPU, not the NPU
(<https://github.com/mlc-ai/mlc-llm/issues/2648>, 2024-07-11).
Earlier community experiments with Hexagon DSP were very slow (more than 60 s
per token for a 1.1B model, 2024-01-31,
<https://github.com/mlc-ai/mlc-llm/issues/1689>). No Qwen-on-Hexagon path is
available. **Not recommended** for NPU.

## 8. ailia LLM QNN (commercial middleware)

**What it is.** ailia LLM (ailia Inc.) is proprietary middleware with a QNN NPU
backend since 1.5.0. On a PC, "ailia LLM Compiler" converts a GGUF model (Q4)
into an SoC-specific `.qnn` context binary; the device runs only the `.qnn`.
Sources:
- <https://docs.ailia.ai/en/llm/qnn.html>
- <https://docs.ailia.ai/llm/unity/en/api.html>
- <https://pypi.org/project/ailia-llm/> (1.5.3, 2026-11-09)

**Qwen support and quantization.** Qwen and Qwen3 are listed as supported
GGUF families; NPU path uses Q4-quantized GGUF converted to `.qnn` per SoC.
Android QNN supports Snapdragon 8 Gen 1 or later (Hexagon v69+), so SM8550 is
in range; a specific SM8550 `.qnn` is not shown in the docs found.

**What you need.** Paid license (30-day free evaluation, no credit card;
"basically paid software"), compiler on PC, build `.qnn` for the phone SoC,
bundle `libailia.so` + `libailia_qnn.so` in an app and declare
`libcdsprpc.so` in the manifest. No root, no ROM rebuild.

**Limits and risks.** Closed source, license fee, per-SoC precompiled model
must match runtime/plugin versions. ailia's own benchmark on Snapdragon 8+ Gen 1
showed NPU decode slower than CPU for one model (Gemma 4 E2B: NPU 8.06 vs CPU
9.97 t/s; <https://docs.ailia.ai/en/llm/qnn-bench.html>) — that is not a Qwen
number, but it warns that NPU is not automatically faster. Not tested on rtwo.

## 9. "Qualcomm Neo" / other official on-device LLM runtimes

No Qualcomm product named "Neo" was found in the sources searched. The official
on-device LLM runtimes found are Genie (being deprecated) and GenieX (formerly
NexaSDK), plus the generic QAIRT QNN runtime. Genie/GenieX is covered in
section 2. If "Neo" refers to something newer, it was not confirmed here.

---

## Ranked short list for this phone

### 1. First try: llama.cpp `ggml-hexagon` with a small Qwen `Q4_0` GGUF

Why:
- No Qualcomm account, no QAIRT license acceptance, no root, no ROM rebuild.
- Real public reports on **SM8550 Android 16** with Qwen Q4_0 (PocketPal PR
  #1125, 2026-12-01) and Qwen3.5 on HTP (discussion #22791, 2026-05-07).
- Works from `/data/local/tmp` with `llama-cli`/`llama-bench`, which matches
  this repo's bench workflow (`bench/gate1.sh`).
- Build tools are public: Docker + Snapdragon toolchain image; the Fedora
  machine can build it.

Model choice (practical for 8 GB RAM): Qwen3-0.6B Q4_0 or Qwen3-1.7B Q4_0
first; then Qwen3.5-2B Q4_0. Avoid Qwen3-4B on v73 until issue #26123 is fixed.
Set `GGML_HEXAGON_HOSTBUF=0` if load aborts with `dspqueue_read` on v73.
Use `Q4_0`, not K-quants, so the model lands on the NPU.

Risks to accept: experimental backend, no measured power numbers in the
sources, v73 less tested than newer chips. Measure tokens/s, temperature, and
battery current on the phone before claiming low power.

### 2. Fallback (more setup, more official): ExecuTorch Qualcomm backend

Why:
- Officially lists SM8550 (V73), validated by project on Galaxy S23, and names
  **Qwen2.5 0.5B/1.5B and Qwen3 0.6B/1.7B** explicitly.
- Uses the official QNN HTP path with `16a4w_block` quantization, which is the
  intended LLM recipe for V73.
- Runs from `/data/local/tmp` or an app, no root, no ROM rebuild.

Costs: Linux build host, QAIRT SDK download/EULA, Python export, and heavy
host RAM for hybrid mode. Good fallback if the llama.cpp Q4_0 result is too
slow or unstable, or if you want the more standard Qualcomm stack.

### 3. Later / only if 1 and 2 fail: QAIRT + self-compiled AI Hub Qwen bundle (Genie / GenieX)

Why not first: Qualcomm's published Qwen bundles have no SM8550 target, and
GenieX Android is validated only on 8 Elite and 8 Elite Gen 5. A self-compiled
SM8550 Qwen bundle via AI Hub Workbench (free Qualcomm account) is plausible
(the platform lists SM8550/V73) but **unconfirmed**. Keep as an experiment.

Not recommended now: LiteRT-LM (no Qwen model for Qualcomm), ONNX Runtime QNN
EP (no ready LLM loop), MLC-LLM (no NPU backend), ailia LLM (closed paid
license; useful only if you want a supported commercial product).

## What is proven on a stock rooted Android phone vs. developer-only

Proven on stock non-root Android (by public reports, not on this phone):
- llama.cpp Hexagon on SM8550 Android 16 with Qwen Q4_0 (Galaxy S23 reports).
- llama.cpp Hexagon from a non-root signed APK on SM8650/SM8750.
- ExecuTorch QNN on SM8550 (project says validated on Galaxy S23).

Unconfirmed on SM8550 / Android 16:
- Qualcomm AI Hub prebuilt Qwen QNN bundles (none published for SM8550).
- GenieX Android SDK on SM8550 (validated only on 8 Elite / 8 Elite Gen 5).
- Self-compiled AI Hub Qwen bundle for SM8550.
- Qwen on LiteRT-LM NPU (only Gemma3-1B published; init issue reported).
- Anything on this exact Motorola build `W1TRS36H.56-13-1-5`. No test has run
  on the phone.

Developer-only / needs Qualcomm tools:
- Raw QNN context binary generation (QAIRT SDK + Hexagon compiler through
  `qnn-context-binary-generator`).
- Custom HTP op packages and full Hexagon SDK (requires Qualcomm account).
- AI Hub Workbench compilation (Qualcomm account).
- ExecuTorch export (QAIRT SDK + Linux + long export).

## Qwen4-35B-A3B hybrid verdict (2026-12-22)

A CPU-pager + Hexagon dense-path hybrid is possible in principle but not
available on this phone today. The proven HTP v73 path (`ggml-hexagon`, Qwen3
1.7B Q4_0 at 40 tok/s decode) does not cover Qwen4's Gated DeltaNet, QSA
indexer, hyper-connections, or IQ1_S weights, and `ggml-hexagon` reports
failures above ~2B on v73; hexqwen's NPU code targets v75. Such a hybrid
would need HTP v73 kernels for the Qwen4 dense ops, HTP-compatible dense
weights (Q4/Q8 or QNN/QAIRT context binaries compiled for SM8550), and
FastRPC buffers sharing the same 7.13 GiB LPDDR5X as the CPU expert pager. It
would speed up the dense compute, not add RAM or remove expert reads. See
`docs/qwen4-35b-phone.md` section 11.7.

## Weight-sharing expert MLP test (2026-12-26)

Measured on the phone with QAIRT 2.53.0.261127. Files and raw logs:
`tools/npu/npu-expert/` (`REPORT.md`, `results/`).

- **What QAIRT 2.53 supports.** HTP has no weight mem-handle at graph
execution. `QNN_HTP_CONTEXT_CONFIG_OPTION_WEIGHT_SHARING_ENABLED`
(`weight_sharing_enabled` at offline prepare) deduplicates identical weight
blobs across up to 64 graphs in one context; it does not map a file.
`QNN_HTP_MEM_WEIGHTS_BUFFER` (external weights buffer with
`DEFER_GRAPH_INIT`) is a client `rpcmem` DMA buffer that QNN fills with all
graph weights at `contextFinalize`; it is a copy, not an in-place mapping.
- **Graph.** One Qwen4 routed expert: `x[B,2048] -> gate/up[512] ->
silu(gate)*up -> down[2048]`, 3,145,728 MACs per token, ternary weights with
per-row scale (exact in per-row INT4/INT8), INT16 activations, B=256 and
B=512.
- **RAM cost.** Per expert the weights cost one copy in NPU memory: context
binary 1.61 MiB (W4) / 3.11 MiB (W8); external weights buffer 2 MiB (W4) /
4 MiB (W8). Weight sharing gave the same binary size and speed for one graph
(nothing to deduplicate). MemAvailable drop was 60-70 MB in every variant,
dominated by the fixed QNN/HTP runtime (~60 MB), not the weights.
- **Speed and accuracy (embedded context, median of 20 runs).** B=256: W4
1.90 ms (423 GMAC/s), W8 1.98 ms (406 GMAC/s); B=512: W4 3.09 ms
(521 GMAC/s), W8 2.87 ms (561 GMAC/s). CPU NEON float32, same weights and
de-quantized inputs, 4 threads: 39.2 ms (20.6 GMAC/s) at B=256 and 76.2 ms
(21.1 GMAC/s) at B=512. NPU is 20-26x faster than the float32 NEON
reference. Error vs NEON reference: W4 max abs 0.166 (B=256) / 1.950
(B=512), RMS rel 0.169% / 0.116%, cos 0.9999986 / 0.9999993; W8 max abs
0.160 / 1.950, RMS rel 0.149% / 0.083%, cos 0.9999989 / 0.9999997. External
weights buffer was 1.8-3.2x slower at the same accuracy.
- **Can the memory rule be beaten?** No. Every weight must sit in
NPU-accessible memory; one expert is cheap (~60 MB total), but 256 experts
per layer at W4 would need ~400 MiB resident and 40 layers ~16 GB. Weight
sharing does not reduce distinct expert weights and HTP cannot read the
mapped GGUF file in place. Not worth building for prefill unless weights can
be streamed or paged into HTP without holding all experts per layer.

## Streamed expert weights on HTP (2026-12-26)

Question: can streamed weights beat the CPU pager now that one expert graph
runs 20-26x faster than NEON? Raw logs and tools: `tools/npu/npu-expert/`
(`STREAMING.md`, `results/`).

### Routing density (expert-major grouped prefill, Q4_MOE_ROUTE_STATS=1)

Measured with `blood/proj/bin/step38_final_16k` on the same 1,024-token PPL
text as `bench/step32_route.log` (`results/routing_B*_moe_route.txt`). The
older `patches/qwen4-routing-trace.txt.gz` has only 50 tokens and was too
short. Distinct experts out of 256 per layer, averaged over chunks:

| Batch | Distinct/layer avg | min | max | Tokens per hit expert |
|---:|---:|---:|---:|---:|
| 256 (4 chunks) | **143.66** | 77 | 211 | 14.26 |
| 512 (2 chunks) | **172.99** | 122 | 222 | 23.68 |
| 1,024 (1 chunk) | **202.40** | 161 | 238 | 40.47 |

Per-layer averages for 256 and 512 are in `tools/npu/npu-expert/STREAMING.md`.
A 256-token batch touches 56% of experts per layer, 512 touches 68%, 1,024
touches 79%.

### Context load, refill, execute (W4 expert graph, 1.57 MB raw int4)

Phone medians (ranges in `STREAMING.md`): plain context create (embedded
weights) 19.6 ms at B=256 / 15.3 ms at B=512; defer create + getProperty +
rpcmem_alloc + memRegister 0.8 / 0.4 ms; `contextFinalize` into the external
weights buffer 36.1 / 26.1 ms for the first context and 11.3 / 8.8 ms for a
later context in the same process; raw copy of 1.57 MB from a mapped file into
the buffer 0.17 ms; copy of a prepared 2 MiB blob 0.21 ms; execute-only
embedded 1.59 / 2.53 ms, external buffer 2.36 / 5.26 ms.

What works: filling the external buffer with **raw int4 weights fails**
(`rc=0x3eb`). The buffer needs QNN's prepared weight format. Swapping a
**prepared 2 MiB blob** into a prepared graph works bit-exactly: an expert-2
blob in the expert-1 graph gave byte-identical expert-2 output at B=256 and
B=512 (`maxdiff=0.000`), and restoring expert-1's blob restored expert-1
output. So one prepared graph can serve any expert if a prepared blob exists;
making that blob costs one `contextFinalize` (8.8-36.1 ms) per expert.

### Break-even with measured numbers

CPU NEON float32 4 threads: B=256 39.18 ms (20.6 GMAC/s), B=512 76.16 ms
(21.1 GMAC/s), ~0.151 ms/token.

| Path | B=256 per expert | vs CPU | B=512 per expert | vs CPU |
|---|---:|---:|---:|---:|
| finalize (steady) + exec | 14.5 ms | 2.7x faster | 14.9 ms | 5.1x faster |
| finalize (first) + exec | 39.3 ms | 1.0x | 32.2 ms | 2.4x faster |
| prepared blob copy + exec | 2.74 ms | 14.3x faster | 5.53 ms | 13.8x faster |

Per layer at real density (CPU grouped work = 313 ms at B=256, 610 ms at
B=512, 1,221 ms at B=1024): with a fixed 256/512-token graph per distinct
expert, NPU finalize path is 2,083 ms / 2,578 ms / 3,016 ms per layer (4.2-6.7x
slower); prepared-blob path is 394 ms / 957 ms / 1,119 ms per layer (1.26x
and 1.57x slower at 256/512, 1.09x faster at 1,024). The waste comes from
running all 256/512 tokens through each expert when it only has 14-41 routed
tokens (18-23x extra MACs at 256/512).

Whole 1,024-token chunk (40 layers): CPU NEON 48.8 s (engine `moe_ms` 54.5 s);
NPU finalize path 120.6 s (2.5x slower); NPU prepared-blob path 44.8 s (1.09x
faster than NEON, 1.2x faster than engine) but needs 20.5 GB of prepared 2 MiB
blobs and 404 MiB staged per layer, which breaks the 250 MB memory rule and
adds ~2 s of UFS reads per chunk.

### Verdict

**Streamed weights do not beat the CPU pager with the measured load path.**
Per-expert full-batch ratios win, but real layer density (14-24 tokens/expert)
plus QNN's 8.8-36.1 ms `contextFinalize` make per-layer streaming 2.5-6.7x
slower; the prepared-blob cache path only ties at B=512 and wins 1.09x on a
1,024 chunk while needing 20.5 GB. Per step 4 the one-layer prototype was not
run. Streaming needs a faster prepared-blob producer or much smaller batch
graphs plus a blob cache before it can win.

### Small graphs and multi-shape weight sharing (2026-12-26, second test)

Tested whether small graphs fix the fixed-batch waste: one expert at B=8/16/32/64
embedded, and 4 shapes in one context with `weight_sharing_enabled`. Inputs are
64 real layer-11 activation rows (from `moe_l11_x.bin`); CPU NEON reference:
B=8 3.287 ms, B=16 5.391, B=32 6.999, B=64 11.343. NPU vs NEON on those rows:
max abs 0.0011-0.0014, rel L2 0.0006-0.0007; multi-shape output is byte-identical
to single-shape output.

- Embedded execute medians: **B=8 0.755 ms** (33.3 GMAC/s, 94.3 us/token),
  **B=16 0.766 ms** (65.7 GMAC/s), **B=32 0.848 ms** (118.7 GMAC/s),
  **B=64 0.969 ms** (207.8 GMAC/s). Per-call overhead is ~0.7 ms; cost is
  almost flat from 8 to 64 tokens.
- Multi-shape context with weight sharing: binary **1.892 MB** (4 graphs) vs
  6.697 MB without sharing (save 4.80 MB, 3.5x). External weights buffer
  **6 MiB** vs 8 MiB without sharing (25% less). Sharing works and removes
  duplicate weight copies, but the prepared blob is not flat at 2 MiB: it is
  6 MiB for 4 shapes. Execute in the multi-shape context: B8 0.78-0.79 ms,
  B16 0.78-0.85, B32 0.80-0.87, B64 0.88-0.89 (embedded); 0.91/0.87/0.93/1.08 ms
  with an external buffer. Multi-shape QNN finalize: 39-76 ms first, 54.4 ms
  steady.
- Corrected break-even (bucketing experts at the logged average tokens:
  14.3->B16, 23.7->B32, 40.5->B64; logs have no per-expert histogram):

| Case | CPU NEON/layer | exec only | blob copy + exec | finalize + exec | chunk CPU vs blob vs exec |
|---|---:|---:|---:|---:|---|
| 256 chunk (143.66 experts x B16) | 313 ms | 114.9 ms (2.72x) | 225.5 ms (1.39x) | 7,943 ms | 12.52 vs 9.02 vs 4.60 s |
| 512 chunk (172.99 x B32) | 610 ms | 143.6 ms (4.25x) | 280.2 ms (2.18x) | 9,573 ms | 24.4 vs 11.21 vs 5.74 s |
| 1,024 chunk (202.4 x B64) | 1,221 ms | 180.1 ms (6.78x) | 360.3 ms (3.39x) | 11,233 ms | 48.8 vs 14.41 vs 7.21 s |

- Blob sizes: single-shape 2 MiB/expert -> 287 MiB/layer (256), 20.0 GiB for
  all 40 layers; multi-shape ws 6 MiB/expert -> 862 MiB/layer, 60.0 GiB total;
  no sharing 8 MiB/expert -> 1,149 MiB/layer, 80.0 GiB. Phone free storage:
  **422G of 465G at /data** — both 20 GiB and 60 GiB fit on disk. RAM does not:
  MemAvailable ~3.0-3.1 GiB, one chunk of 1,024 tokens touches 33.7-47.4 GiB of
  blobs, so blobs must be generated once (finalize 54.4 ms ws / 11.3 ms stable
  single) and read from UFS per chunk (measured fresh read 0.2-0.9 GB/s: 36-230 s
  extra per chunk), which makes it slower than CPU again.
- Verdict: bucketing fixes the MAC waste (execute-only 2.7-6.8x faster than CPU;
  blob copy 1.4-3.4x faster only when RAM-resident). Weight sharing cuts the
  binary 3.5x but keeps the blob at 6 MiB. Finalize per expert (54 ms) is dead.
  No layer prototype was built. Raw logs and scripts: `tools/npu/npu-expert/`,
  section 5 of `STREAMING.md`.

### Single-shape streaming, real UFS read, full layer test (2026-12-26, third test)

Real cold sequential read on the phone (`readbench.c`, 8 MiB buffer,
`posix_fadvise(DONTNEED)` before each pass, files since removed): **256 MiB
1.50-1.58 GB/s, 862 MiB 1.76-2.13 GB/s, 16 GiB 1.50-1.57 GB/s** -> about
**1.55 GB/s**. The earlier 0.2-0.9 GB/s was open/cache noise on small files.

Single-shape design (one 2 MiB blob per expert, shape B16 for 256 / B32 for 512
/ B64 for 1,024, overflow experts run another pass; pass factor from new real
layer-11 dumps: 1.533 at 256, 1.354 at 1,024):

| Chunk | Blob/layer | Blob/chunk | Read 1.55 GB/s | Exec | Copy+prep+acc | Total | vs CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256 | 287 MiB | 11.22 GiB | 7.77 s | 7.84 s | 2.21 s | **17.83 s** | 1.42x slower (CPU 12.52 s) |
| 512 | 346 MiB | 13.51 GiB | 9.36 s | 9.43 s | 2.67 s | **21.46 s** | 1.14x faster (CPU 24.4 s) |
| 1,024 | 405 MiB | 15.81 GiB | 10.95 s | 12.06 s | 3.23 s | **26.24 s** | 1.86x faster (CPU 48.8 s) |

With full 512 MiB per-layer blob files (one sequential stream per layer,
20 GiB total) and a double buffer: **2 full layers = 1.0 GiB** (fits the
3.0-3.1 GiB free RAM). Double-buffered overlap gives 13.85 / 13.85 / 15.29 s
per chunk: 1.11x slower at 256, 1.76x / 3.19x faster at 512 / 1,024.

Full-layer prototype, 256-token batch, layer 11 real routing (`qnn_layer.c`,
152 experts, 233 B16 passes, 304 MiB blobs read from disk per run, RAM VmRSS
20.7 MB): median **643 ms/layer** (read 397 ms 62%, exec 181 ms 28%, copy 30 ms,
quantize 22 ms, accumulate 7 ms) vs **313 ms CPU NEON** -> **2.05x slower**;
40 layers would be 25.7 s vs 12.52 s. The read in the layer tool is only
0.8 GB/s because it preads 2 MiB per expert instead of one sequential stream.

Accuracy of the layer output vs CPU NEON reference (same weights, same
quantized inputs, real routing): **max_abs 0.146740, mean_abs 0.001136,
rel_L2 0.026124** (max|ref| 2.00, rms 0.297). 245/256 tokens have max_abs <=
0.002; 11 tokens with large hidden peaks (up to 5.6 vs 3.0) read 0.85-0.98x of
the reference from 16-bit activation range clipping; broader calibration gave
the same error. All experts share one synthetic ternary weight set in this
test (one blob copied 256 times).

Verdict: single-shape streaming still loses on a 256-token chunk and wins
1.9-3.2x on a 1,024-token chunk. Details in section 6 of
`tools/npu/npu-expert/STREAMING.md`.

### Per-token activation scaling test (2026-12-26, fourth test)

Tried the proposed fix for the 0.147 error on 11/256 tokens: scale each token
row before the graph and divide the output back. It does not work: the expert
MLP has silu, so y(s*x) is not s*y(x) and the output cannot be scaled back.
Measured layer error vs raw float32 NEON: off max_abs 0.1469, rel_L2 0.0261;
scaled to maxabs=1 max_abs 1.389, rel_L2 0.242; scaled to graph limit T=3.289
max_abs 1.377, rel_L2 0.933. Extra cost was negligible (maxabs scan 4.4 ms per
layer, two multiplies per element per call).

Isolation showed the clip is on an internal activation, not the input: row 248
(max abs 1.44, inside input range) reads 0.849x NEON as is, matches NEON to
0.0007 when the row is scaled by 0.5, and row 0 scaled by 2 clips (slope 0.58,
max_abs 4.66). The hidden activation reaches 5.6 on row 248 vs 3.0 on row 0.
A real fix needs per-token range control inside the graph or a wider range for
that tensor (ruled out by the instruction). Steps 2-4 (152 real-weight blobs,
1,024-token run, sequential double-buffer streaming) were not started because
the fix did not reach the target accuracy. Test blobs removed; /data free
422G of 465G. Details in section 7 of `tools/npu/npu-expert/STREAMING.md`.

### FP16 activations with int4 weights: build gate (2026-12-26, fifth test)

Tried option (c): int4 weights with float16 activations for the expert graph.
`qnn-onnx-converter` 2.53 with a calibration list always produces fixed-point
activations for W4: `--act_bitwidth 16` gives UFIXED16 (int16), the same with
`--keep_weights_quantized`; without `--act_bitwidth` it gives UFIXED8. Without
a calibration list and `--float_bitwidth 16` it gives pure FP16 (weights FP16
too), and `--weights_bitwidth 4 --keep_weights_quantized` without a list skips
quantization. The HTP supplement says FP16 activations with 2/4/8-bit weights
need `QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK` (block size multiple of 8 for
4-bit), and the mixed-precision docs say a float override on MatMul makes the
whole op float. So W4+FP16 requires the DLC/qairt-converter block-encoding
override path, not wired in our scripts. Gates 1 and 2 (speed, accuracy) were
not reached; nothing ran on the phone this test. Details in section 8 of
`tools/npu/npu-expert/STREAMING.md`.

### Hidden-tensor range fix from real activations (2026-12-26, sixth test)

Measured true float32 ranges of all activation tensors on the real 256-token
layer-11 batch and overrode the three whose default range the data exceeds:
gate [-4.3164, 4.4743] (default -3.6720/3.8630), silu [-0.2785, 4.4238]
(default -0.2785/3.7835), h [-4.8996, 5.5782] (default -4.5582/3.9468). x,
up, sig, y kept defaults. Built with `--quantization_overrides` (bitwidth 16,
real min/max for those 3 tensors).

Layer-11 256-token prototype vs raw float32 NEON (synthetic weights, real
routing): max_abs 0.146881 -> **0.001498**, mean_abs 0.001141 -> 0.000232,
rel_L2 0.026124 -> **0.001001**; 0 of 256 tokens exceed 0.002 (row 248:
0.1467 -> 0.0013; row 0: 0.0010). Accuracy gate passed. Step 3 (152
real-weight blobs, real-weight layer, 1,024-token double-buffer stream) was
not done this turn. Details in section 9 of `tools/npu/npu-expert/STREAMING.md`.

## Sources (all accessed 2026-12-21)

- QAIRT supported devices / backends (2026-12-01, 2026-11-09):
  <https://docs.qualcomm.com/doc/80-63442-10/topic/QNN_general_overview.html>,
  <https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/backend.html>
- QAIRT SDK download / license:
  <https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk>
- Genie LLM tutorial:
  <https://github.com/qualcomm/ai-hub-apps/blob/main/tutorials/llm_on_genie/README.md>
- AI Hub Models and devices:
  <https://github.com/qualcomm/ai-hub-models>,
  <https://raw.githubusercontent.com/qualcomm/ai-hub-models/v0.64.0/src/qai_hub_models/devices_and_chipsets.yaml>,
  <https://workbench.aihub.qualcomm.com/docs/hub/faq.html>
- Qualcomm Hugging Face Qwen cards:
  <https://huggingface.co/qualcomm/Qwen3-4B>,
  <https://huggingface.co/qualcomm/Qwen3-0.6B>,
  <https://huggingface.co/qualcomm/Qwen2.5-1.5B-Instruct>
- Qwen3-1.7B AI Hub page: <https://aihub.qualcomm.com/models/qwen3_1_7b>
- GenieX docs and repo:
  <https://github.com/qualcomm/GenieX>,
  <https://geniex.aihub.qualcomm.com/en/get-started/platforms>,
  <https://geniex.aihub.qualcomm.com/en/models/supported>,
  <https://geniex.aihub.qualcomm.com/en/run/android/install>
- GenieX license Q&A: <https://github.com/qualcomm/GenieX/issues/1735> (2026-12-12)
- llama.cpp Snapdragon docs:
  <https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/README.md>,
  <https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/developer.md>
- llama.cpp SM8550 reports:
  <https://github.com/ggml-org/llama.cpp/discussions/22791> (2026-05-07),
  <https://github.com/ggml-org/llama.cpp/issues/26123> (2026-07-25),
  <https://github.com/ggml-org/llama.cpp/discussions/26227> (2026-08-22),
  <https://github.com/a-ghorbani/pocketpal-ai/pull/1125> (2026-12-01),
  <https://github.com/leehack/llamadart-native/issues/260> (2026-12-01),
  <https://github.com/fanakai/den/issues/110> (2026-11-27)
- ExecuTorch Qualcomm:
  <https://github.com/pytorch/executorch/blob/main/examples/qualcomm/oss_scripts/llama/README.md>,
  <https://github.com/pytorch/executorch/blob/main/.wiki/backends/qnn/overview.md>,
  <https://github.com/pytorch/executorch/blob/main/.wiki/backends/qnn/quantization.md>,
  <https://docs.pytorch.org/executorch/main/backends-qualcomm>
- ONNX Runtime QNN EP:
  <https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider>
- LiteRT-LM NPU:
  <https://ai.google.dev/edge/litert/next/litert_lm_npu>,
  <https://developers.google.com/edge/litert/next/qualcomm>,
  <https://github.com/google-ai-edge/LiteRT-LM/issues/2079> (2026-04-27)
- MLC-LLM: <https://github.com/mlc-ai/mlc-llm/issues/2648>,
  <https://github.com/mlc-ai/mlc-llm/issues/1689>
- ailia LLM QNN: <https://docs.ailia.ai/en/llm/qnn.html>,
  <https://docs.ailia.ai/en/llm/qnn-bench.html>


### 1,024-token streamed W8 layer 11 (2026-12-26)

Built 192 B64 W8 real expert contexts/blobs (4 MiB each, 768 MiB) with a
shared activation envelope covering both 256 and 1,024 batches. New
`qnn_stream` tool reads one 1 GiB per-layer file with a 512 MiB double buffer
(reader thread overlaps next chunk read with execute). Layer 11 ran (only
layer with real routing dumps/contexts): max_abs 0.000453, mean_abs 0.000013,
rel_L2 0.019025, worst token 0.000453, 0 tokens >0.01; wall 899-941 ms
(median/ best 899 ms), achieved read 1.39-1.55 GB/s, execute 236-245 ms (260
B64 calls), peak RSS 544 MiB. 40-layer extrapolation (not measured; other
layers not run): 35.95 s vs CPU 48.8 s, 1.36x faster. Details in section 10e
of `tools/npu/npu-expert/STREAMING.md`.


### Dense layer file (padding strip), layer 11 (2026-12-26)

Checked 11 W8 blobs: trailing bytes above the real payload end 3,203,840 are
all zero; bytes 3,145,728..3,203,835 are live scales/metadata (45,824 B beyond
the raw weights). Dead padding is 990,464 B/expert (23.6%). Dense layer-11 file
(4 KB index header + 192 payloads of 3,203,840 B): 615,141,376 B. New
`qnn_stream_dense` with 195.6 MiB double buffer gives identical accuracy
(max_abs 0.000453, rel_L2 0.019025), wall 377-729 ms (median 427 ms), read
1.37-2.07 GB/s (median 1.84), peak RSS 228 MiB. Projected 40 layers: 24.61 GB
read in ~13.4 s, overlapped total ~14-18 s vs CPU 48.8 s (2.7-3.5x faster).
Details in section 10d of `tools/npu/npu-expert/STREAMING.md`.
