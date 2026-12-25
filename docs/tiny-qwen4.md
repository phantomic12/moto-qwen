# Tiny synthetic Qwen4 for kernel-math experiments

Date: 2026-12-25. This is a scaled-down Qwen4-35B-A3B layout for running the real
Blood `q4` quantized kernels and the `Q4_PROFILE=1` MoE profiler without the
19.8 GiB real shards, the 16 MB head file, or the phone. It is not a coherent
model. It exists to unblock kernel experiments on the Fedora build box and to
make profiling repeatable without UFS reads or phone heat drift.

New files:

- `bench/mk_tiny_qwen4.py` - deterministic generator (stdlib only).
- `bench/tiny_qwen4.c` - tiny runner using `blood/src/qwen4_simd.c`.
- `bench/tiny_bench.sh` - local and phone prefill/decode harness.
- `bench/tiny_qwen4_f32check.py` - independent f32 reference check.

## Model format and size

- One shard, GGUF v3: **145,888,128 bytes = 139.13 MiB** (limit 200 MB).
- Hidden 2048, expert FFN 512, shared FFN 512, 16 heads, 2 KV heads.
- 4 blocks, layers 0-3: layers 0-2 recurrent, layer 3 full attention
  (`full_attention_interval=4`, the real blocks 3, 7, ... class).
- 8 experts, top-2 (real: 256 experts, top-8). Expert tensor types cover all
  three pairs in the real model:
  - layer 0: `IQ1_S` gate/up + `IQ2_XXS` down (recurrent)
  - layer 1: `IQ1_M` gate/up + `IQ2_XXS` down (recurrent)
  - layer 2: `IQ2_XXS` gate/up + `IQ2_XS` down (recurrent)
  - layer 3: `IQ1_S` gate/up + `IQ2_XXS` down (full attention)
- Same tensor names, types, block sizes and group sizes as the real model.
  `q4` grid/list sizes match the real kernels.
- No PLE metadata/tensors and no MTP block. Vocab is 1024 (`token_embd` IQ4_NL,
  `output` Q4_K), so the file stays small.
- Weights are deterministic pseudo-random bytes (default seed 1363426868);
  quant scale fields are forced finite. The 4 blocks and 92 tensors are the
  same on Windows and Fedora (`bench/out/tiny_qwen4.gguf` is not committed).

The head/embedding cost is **not measured** by the tiny runner; it only times
routed MoE prefill and decode expert matvecs.

## Build and run on Fedora alone

On the Fedora box, from `/home/yoav/blood/proj` (with the model generated
locally and copied there; no phone and no real shards are used):

```sh
python3 bench/mk_tiny_qwen4.py /home/yoav/tiny_out/tiny_qwen4_fedora.gguf
podman run --rm --security-opt label=disable --userns=keep-id \
  -v /home/yoav:/home/yoav -e HOME=/home/yoav -w /home/yoav/blood/proj \
  d4f828389f8a sh -c \
  "clang -O3 -DQ4_SIMD_AVX2 -pthread -Isrc bench/tiny_qwen4.c -o bin/tiny_qwen4 -lm"
bench/tiny_bench.sh --model /home/yoav/tiny_out/tiny_qwen4_fedora.gguf \
  --bin ./bin/tiny_qwen4 --decode 8
```

`qwen4_read` parses it as: arch_id 3, layer_count 4, expert_count 8,
expert_used_count 2, ple_ngram_size 0, token_count 1024, 92 tensors.

Fedora x86 AVX2 loop check (one pass, 1008 tokens): IQ1S 12.34, IQ1M 9.92,
IQ2XXS gate 13.71 / down 12.56, IQ2XS 11.55 GMAC/s. These are AVX2 desktop
rates, only proof that the loop runs; they are not phone rates.

## Phone build and harness

Build for Android arm64 with NDK r27c (same clang 18.0.3 and flags as the real
Blood binary):

```sh
/home/yoav/blood/ndk/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64/bin/\
aarch64-linux-android28-clang -O3 -pthread -Isrc \
  bench/tiny_qwen4.c -o bin/tiny_qwen4_android -lm
```

Run locally or on the phone (`--phone` kills any `qwen4_stack` server, waits
for thermal zones 0 and 1 below 39 C, and kills the server again after):

```sh
bench/tiny_bench.sh --model bench/out/tiny_qwen4.gguf --bin bin/tiny_qwen4
bench/tiny_bench.sh --phone --adb /home/yoav/platform-tools/adb \
  --serial 192.168.1.147:5555 --bin bin/tiny_qwen4_android \
  --model bench/out/tiny_qwen4.gguf
```

It passes the real prefill flags (`Q4_THREADS=4`, `Q4_EXPERT_CACHE=0`,
`Q4_ACCEL=off`, `Q4_PREFILL_BATCH=1024`, `Q4_PROFILE=1`, phone `taskset ff`),
runs a fresh 1008-token prefill and decode, and prints the `prefill_moe_types:`
line with per-type GMAC/s. `--repeat N` repeats fresh 1008-token passes.

**Important limitation:** the current `blood/src/qwen4_stack.blood` hardcodes
40 layers, 256 experts top-8, vocab 248320 and layer-1 PLE, so it cannot load
the tiny GGUF. `bench/tiny_qwen4.c` is a sibling C entry that `#include`s
`qwen4_simd.c` and calls the same `q4_moe_gate_row`/`q4_moe_down_expert` and
`q4_moe_pref_stats_print()` code, with only layer/expert/top-k and tensor types
read from GGUF. It does **not** literally run the `qwen4_stack_128k` binary.
Making the real stack accept a tiny model would require editing existing Blood
source, which this chat did not do.

## Tiny vs real cooled phone rates

Tiny phone runs are `taskset ff`, 4 threads, cooled zones <39 C, server killed
before/after. Real paired run used the existing `qwen4_stack_128k` and
`bench/prefill_bench.py --mode fresh --words 980` (1008 prompt tokens, 1 token,
experts=6033, zones 38.4/37.4 C before start, 106.7 s prefill).

| type | task target (docs step25) | real paired cooled | tiny 1 pass | tiny 120 sustained | delta tiny 1p vs task target | delta tiny 1p vs paired | usable? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| IQ1_S gate | 34.8 | 35.74 | 38.91 | 41.28 | +11.8% | +8.9% | no |
| IQ1_M gate | 23.6-24.2 | 25.75 | 27.62 | 28.09 | +15.6% | +7.3% | no |
| IQ2_XXS gate | 33.6-34.6 | 38.92 | 54.75 | 50.50 | +60.6% | +40.7% | no |
| IQ2_XXS down | 31.4 | 32.01 | 35.17 | 39.31 | +12.0% | +9.9% | no |
| IQ2_XS down | 19.2-20.1 | 22.57 | 28.25 | 26.53 | +43.8% | +25.2% | no |

Rates in GMAC/s. Tiny 1 pass was at zones 38.3/38.8 C; repeat-120 was at
37.0/38.9 C before start (phone reached 44/46 C during the run) and shows the
same >5% gap, so it is not a short-run burst artifact. The real paired run is
2-13% above the docs step25 target, so both references are shown.

All five types are **not usable** for absolute real-rate claims on the tiny
model (every type is off by more than 5% against both references):

- The tiny runner executes only routed MoE back-to-back. The real engine
  interleaves CPU MoE with GPU attention/HC work, CPU route/quant/gather and
  6033 expert calls per prefill, which changes CPU boost state, shared
  CPU/GPU power and L2/L3 cache pollution around the MoE calls.
- 8 experts top-2 with random router weights cannot reproduce the real
  ~150 active experts/layer and token-count distribution with trained router
  weights. The effect is type-dependent: IQ2_XXS gate is +30-41% and IQ2_XS
  +18-25%, while IQ1_M is only +7-9%.
- A separate build of the kernels cannot model the real binary's code
  footprint, memory layout or the real engine's call sequence.

Use the tiny model for kernel-math correctness, layout changes and profile
structure on Fedora. Do not quote its GMAC/s as the real model's rate.

## f32 reference check

`bench/tiny_qwen4_f32check.py` uses an independent Python dequantizer for
`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS` that follows the llama.cpp block layouts
and the grids in `blood/src/qwen4_grids.inc`. It checks the B=1 routing ids and
weights, then compares the quantized runner output with exact f32 matmuls on
the tiny weights. Command:

```sh
Q4_THREADS=4 python3 bench/tiny_qwen4_f32check.py \
  --model /home/yoav/tiny_out/tiny_qwen4_fedora.gguf \
  --runner ./bin/tiny_qwen4 --layer 0   # or --layer 1 / 2 / 3
```

- Layer 0 (IQ1_S + IQ2_XXS): `rel_l2=0.013975`, cosine `0.99990235`, routing
  ids `[1, 6]` match - **PASS**.
- Layer 2 (IQ2_XXS + IQ2_XS): `rel_l2=0.011881`, cosine `0.99993028` -
  **PASS**.
- Layer 1 (IQ1_M + IQ2_XXS): `rel_l2=0.343044`, cosine `0.94197490` -
  **FAIL** (threshold `rel_l2 <= 0.02`). The Python dequantizer is bit-identical
  to llama.cpp's `dequantize_row_iq1_m` on the same tiny row (`max_abs=0.0`).
  The existing IQ1_M dot code (`q4_dot_iq1m_q8_row`, `q4_dot4_iq1m`) adds each
  8-element `delta` sign term times the full 32-element q8 sum
  (`bs16[2*ib] + bs16[2*ib+1]`) instead of the per-half/per-8 activation sums.
  That is a pre-existing kernel math approximation, not a tiny generator bug,
  and it was not changed here (existing `blood/src` is owned by other chats).

So the tiny model can serve as a correctness fixture for IQ1_S, IQ2_XXS and
IQ2_XS blocks (layers 0, 2, 3). Do not use IQ1_M output as an exact f32
correctness fixture until the IQ1_M delta-term bug is fixed.

## Validity limits

- Random weights do not model cache or branch behaviour of real trained
  weights; router expert distribution and activation scale differ.
- The tiny model cannot judge output quality or task accuracy. Logits and text
  are meaningless.
- The tiny runner measures only routed MoE kernels; embedding, head, HC,
  attention, routing overhead and GPU work are not measured.
- Every real performance claim still needs the paired cooled real-model run on
  the phone (kill server between runs, both thermal zones <39 C, fresh 1008
  tokens, same binary/flags).
- The harness currently overestimates all five per-type rates by >5%, so it is
  not a trusted stand-in for the real cooled phone numbers.
- `qwen4_stack` does not load the tiny model; this is a sibling runner sharing
  `qwen4_simd.c`.
