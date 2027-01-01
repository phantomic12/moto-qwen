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
- `blood/tests/tiny_iq1m_row.c` - standalone engine IQ1_M row-dot test.
- `bench/tiny_iq1m_rowcheck.py` - Python vs engine vs llama.cpp row check.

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

## Build and run on Windows (host)

On the Windows PC with VS 2022 `vcvars64.bat` and clang-cl (ROCm 6.4) in
`PATH`, from the repo root:

```bat
clang-cl /O2 /DQ4_SIMD_AVX2 /I"blood/src" bench/tiny_qwen4.c /Fe:bin/tiny_qwen4_win.exe /link Synchronization.lib
```

Use an absolute runner path with Python on Windows:

```sh
python bench/tiny_qwen4_f32check.py --model bench/out/tiny_qwen4.gguf \
  --runner C:/Users/Yoav/Documents/github/moto-qwen/bin/tiny_qwen4_win.exe --layer 0
```

Layers 0 and 2 PASS with the same values as the x86 reference. Layer 1 with
default env hits the pre-existing decoded-row IQ1_M NULL `q8sum` crash in
`q4_dec_dot1` (`HEAD` `0e83581`, not a Windows port change); use
`Q4_MOE_SDOT=0` or `Q4_ROW_DECODE_ONCE=0` to get the exact PASS
(`rel_l2=0.013200 max_abs=489.912962 cosine=0.99991288`). Details are in
`docs/blood-engine.md`, section "Windows host build: Blood 0.0.28".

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
  **FAIL** (threshold `rel_l2 <= 0.02`). See the row-level isolation below.

So the tiny model can serve as a correctness fixture for IQ1_S, IQ2_XXS and
IQ2_XS blocks (layers 0, 2, 3). **Layer 1 is not usable as a fixture** until the
IQ1_M kernel delta-term error is fixed.

## IQ1_M row-level isolation (2026-12-25)

Three checks on layer 1 of the tiny model, plus one real-weight row from
`blk.24.ffn_gate_exps.weight` (shard 1 at offset 2876441696, expert 0 row 0)
pulled from the phone. New test only; no kernel source was changed.

Build and run on Fedora:

```sh
podman run --rm --security-opt label=disable --userns=keep-id \
  -v /home/yoav:/home/yoav -e HOME=/home/yoav -w /home/yoav/blood/proj \
  d4f828389f8a sh -c \
  "clang -O3 -DQ4_SIMD_AVX2 -pthread -Isrc tests/tiny_iq1m_row.c -o bin/tiny_iq1m_row -lm"
python3 bench/tiny_iq1m_rowcheck.py --model /home/yoav/tiny_out/tiny_qwen4_fedora.gguf \
  --layer 1 --row-index 0 --test-bin ./bin/tiny_iq1m_row --label tiny
python3 bench/tiny_iq1m_rowcheck.py --row-file /tmp/real_iq1m_row.bin \
  --cols 2048 --label real --test-bin ./bin/tiny_iq1m_row
```

1. **Row-level kernel check.** Same q8_K activation for Python, engine
   `q4_dot_iq1m_q8_row`, engine `q4_dot4_iq1m`, and llama.cpp
   `ggml_vec_dot_iq1_m_q8_K_generic`. Values are the dot product of one
   IQ1_M 2048-element row with the masked q8_K activation.

   | row | case | Python exact | engine row | rel error | engine dot4 | llama vec_dot |
   | --- | --- | ---: | ---: | ---: | ---: | ---: |
   | tiny | half16 | 4.1399613 | 3.56135893 | 1.398e-1 | 3.56135893 | 4.13996172 |
   | tiny | group32 | 10.8155013 | 9.3823185 | 1.325e-1 | 9.3823185 | 10.8155022 |
   | tiny | full | 2.37403721 | 27.0250015 | 1.038e1 | 27.0250015 | 2.37403417 |
   | real | half16 | 0.0834161352 | 0.0628433004 | 2.466e-1 | 0.0628433004 | 0.0834161341 |
   | real | group32 | -0.21875959 | -0.253090143 | 1.569e-1 | -0.253090143 | -0.218759596 |
   | real | full | -0.187051472 | -0.147889987 | 2.094e-1 | -0.147889987 | -0.187051445 |

   Headline full-row numbers: tiny Python `2.37403721`, engine `27.0250015`,
   rel error `10.38`; real Python `-0.187051472`, engine `-0.147889987`,
   rel error `0.2094`. `engine_dot4` gives the same value as `engine_row`.
   Python matches llama.cpp vec_dot to <=1.3e-6 on every case.

2. **Reference check.** The f32 reference uses `dequant_row` for IQ1_M in
   `tiny_qwen4_f32check.py`. Its output on the tiny row and the real row is
   bit-identical to llama.cpp `dequantize_row_iq1_m` (`max_abs=0`,
   `rel_l2=0`). It does not mix q8 sums; it applies each 8-element delta sign
   separately and scales l0/l1 with dl1 and l2/l3 with dl2, exactly like
   llama.cpp.

3. **Where the error is.** A Python copy of the engine formula reproduces the
   engine row output to <=1.8e-7 on both rows (`model_rel` in the script). The
   existing engine IQ1_M code (`q4_dot_iq1m_q8_row`, `q4_dot4_iq1m`, and the
   `q4_dec_dot4` IQ1_M branch) computes the delta term as
   `delta[l] * 0.125 * (bs16[2*ib] + bs16[2*ib+1])`. That is the q8 sum over
   all 32 elements of the sub-block, used for each 8-element `l`. The correct
   value is the q8 sum over the 8 elements of that `l` (llama.cpp computes
   `sum2[l/2] += lsum2 * delta[l]` while walking each 8-element grid).

**Wrong side: the engine kernel IQ1_M dot code is wrong, not the reference and
not the tiny file layout.** The real row shows the same error as the tiny row
(20.9% full-row error on this real row), so it is a real-model kernel math bug,
not a tiny-random-weight effect. It was not fixed here because
`blood/src/qwen4_simd.c` belongs to the Blood chat.

**What this means for real-model PPL.** The current PPL numbers (16.8218 vs
llama.cpp 17.0320) do not prove the IQ1_M kernel matches llama.cpp. The delta
term is only +/-0.125 of the grid scale and appears in 8 of 40 layers (gate/up
only), so PPL is insensitive to part of this perturbation and can stay close
while row dots differ by 20% on real weights. The kernel still disagrees with
the llama.cpp reference on real IQ1_M weights and should be fixed before exact
math, correctness fixtures, or strict PPL claims use those layers.

**Next fix (Blood chat, not this chat):** in `blood/src/qwen4_simd.c`, change
the IQ1_M delta term in `q4_dot_iq1m_q8_row`, `q4_dot4_iq1m`,
`q4_dot4_iq1m_f32` and the `q4_dec_dot4` IQ1_M branch to use the per-8-element
q8 sums for each `l` (or sum the 8 products with a delta vector, as llama.cpp
does). Then rerun `tiny_qwen4_f32check.py --layer 1` and the real accuracy/PPL
gate.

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
- Layer 1 (IQ1_M + IQ2_XXS) is **not usable** as a correctness fixture until
  the IQ1_M kernel delta-term bug is fixed; layers 0, 2, 3 pass.
- The tiny rate gap (7-40% above paired real rates) has no simple cause proven
  yet. It is not short-run heat drift: 120 sustained passes stayed higher. The
  missing real engine memory/cache pressure and CPU/GPU context is a plausible
  cause, but removing it needs a real-stack integration or a deliberate
  cache/memory-pressure model, which was not done.
