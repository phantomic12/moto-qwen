# Qwen4 phone model pick: Candidate A vs Candidate B

Date: 2027-01-01. Phone: Motorola `rtwo` (`ZY22JH55BV`), Wi-Fi adb
`192.168.1.147:5555`, 16k context, 4 CPU threads, production Blood server on
`:8090` left running.

## Pick

**Candidate A** wins on the llama.cpp/pager path:

- A: `phantomic12/Uni-Merge-Qwen4-35B-A3B-GSQ-RCO-GGUF`
  `phantomic-IQ2_S.gguf` (13,386,407,296 B) plus the required
  `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` PLE table (21,760,490,208 B).
- B: `shurenberg23/Neutrino-2-GGUF` `neutrino-2-packed.gguf`
  (5,230,669,216 B) — **rejected**.

A is much faster for the same fixed test set: 10.7 tok/s prefill and 3.5 tok/s
decode on the long prompt vs 3.1/0.34 for B, and 6.0 min vs 31.4 min for the
10-turn session. A still throttles late in the session when the phone reaches
35–36 °C and leaves only 139 MiB minimum `MemAvailable` with this pager cache
size, so the 1500 MiB pager cache is tight alongside production.

Neither candidate runs in Blood yet:

- B fails at load: `qwen4_stack: PLE table not found`.
- A is now fixed and runs in Blood: see the Blood A section below.

**The working production default remains the current IQ1_S model on Blood
until Blood supports A's quant types/PLE path.** No production process or KV
cache was changed.

## Candidate A in Blood (fixed)

Date: 2027-01-02. The prefill SIGSEGV was in `gpu_quant_q8k` on
`blk.0.attn_qkv_gate.weight` (IQ4_XS, type 23, `bs=NULL`), fixed by adding
generic quant support for A's types. Coherence also required fixing the
`blk.1.ple_conv1d.weight` path: A stores this tensor as BF16, but Blood read it
as FP16 in both decode and prefill.

A now loads and answers short and long prompts in Blood with the default fast
paths, and **A is the Blood default on production port 8090** (switched
2027-01-02; see "Production switch" below). Measurements on the phone
(16k context, 4 threads, phone at 32-33 °C):

| Metric | A in Blood (after all NEON kernels) | A first working | A after first 3 kernels | IQ1_S in Blood | A on llama.cpp pager |
|---|---:|---:|---:|---:|---:|
| Accuracy gate `count=31` sum_nll | **139.1996** | 139.2211 | 139.0742 | 148.5033 | n/a |
| Short prefill tok/s (55 tok) | **5.98** | 1.309 | 5.19 | 5.93 | 7.83 |
| Long prefill tok/s (466 tok) | **9.45** | 1.236 | 7.35 | 5.93 | 10.71 |
| Long TTFT | **49.4 s** | 377.0 s | 63.4 s | ~65 s | 45.5 s |
| Decode tok/s (18-token long reply) | **2.47** | n/a | 2.14 | ~1.04 | 3.52 |
| Peak RSS | 4,651 MiB | 4,432 MiB | 4,523 MiB | n/a | 4,642 MiB |
| Peak battery temperature | 33.0 °C | 35.0 °C | 33.0 °C | n/a | 36.0 °C |

- Production measurements after the switch on `:8090` (temp 32-33 °C):
  - Short fixed prompt (55 tokens): reply `4`, prefill 9.20 s, 5.976 tok/s,
    TTFT 9.27 s, peak RSS 4,233 MiB.
  - Long fixed prompt (466 tokens): reply 18 tokens coherent ("All 32 project
    note entries passed with status pass across the src module."), prefill
    49.33 s, 9.446 tok/s, TTFT 49.36 s, decode 2.47 tok/s, peak RSS 4,651 MiB.
- Gate numbers: final A `sum_nll=139.19962922250158` (`ppl=89.1491`, count=31)
  vs first working A `139.2211026418676` (-0.0215, -0.02%) and production
  arm64 IQ1_S `148.5033031716549` (-9.3037, -6.26%, model-quant difference).
  The production greedy trace hash `815fa45f...` is model-specific to IQ1_S
  and does not apply to A.
- 256-token PPL profile: total prefill 144.0 s -> 34.4 s (small-type kernels,
  float accum) -> 37.3 s (final build with double accumulation, temp 33 °C).
  PPL sum_nll 686.0259 -> 683.3409 -> **679.7318** (-0.92%, PPL 14.56 ->
  14.23). Accuracy stayed within +0.3% on the gate; the integer NEON dot
  matches the scalar reference to about 1e-8 per row, and routing makes the
  31-token gate move by ~0.5 when rounding changes. Double accumulation in
  the first three kernels lands the gate at 139.1996 (under 139.2).

### Final prefill split by tensor type (256 tokens, final build)

| Type | Baseline | Final | Final gmac/s |
|---|---:|---:|---:|
| IQ3_S | 57.31 s | 6.97 s | 9.24 |
| IQ2_S | 28.59 s | 2.83 s | 11.38 |
| IQ4_XS | 21.41 s | 0.93 s | 37.06 |
| IQ2_XXS | 3.56 s | 2.24 s | 19.16 |
| IQ2_XS | 3.54 s | 1.92 s | 17.88 |
| Q6_K | 3.30 s | **0.16 s** | 27.23 |
| IQ3_XXS | 3.50 s | **0.38 s** | 11.35 |
| IQ1_M | 0.83 s | 0.61 s | 7.05 |
| IQ1_S | 0.40 s | 0.27 s | 16.08 |
| BF16 | 0.38 s | 0.35 s | 3.12 |

- Kernels added in the second round: fused ARM NEON q8_K dots for Q6_K,
  IQ3_XXS, IQ2_XXS and IQ2_XS in `blood/src/q4_extra_impl.inc`, dispatched by
  type (and in `q4_moe_generic.inc` cases 16/17); scalar path remains the
  fallback. Q6_K got 17x faster and IQ3_XXS 7x; IQ2_XS 1.3x; IQ2_XXS stayed
  the same (2.02 -> 2.24 s, its earlier NEON kernel was already similar).
- Remaining 256-token sections: `moe_router_quant_group` 20.15 s (54%),
  `norm_elementwise` 5.50 s, `lm_head_sampling` 5.32 s, `attention_qkv` 4.10 s,
  `attention_scores_softmax` 1.07 s, `attention_output` 0.52 s.

### Where the two big remaining blocks go

- Routed MoE / group (20.15 s for 256 tokens; short 55-token profile: 5.02 s):
  route + quant is 0.95 s (256) / 0.07 s (55); the rest is expert matvec and
  grouping. Per-type expert time (256): IQ3_S 6.97 s (~36% of the block),
  IQ2_S 2.83 s, IQ2_XXS 2.24 s, IQ2_XS 1.92 s, IQ1_M 0.61 s, IQ3_XXS 0.38 s,
  IQ1_S 0.27 s; about 4 s is grouping/parallel/barrier overhead. Short prompt
  fast-path detail: gate/up 1.03 s, down 0.54 s, generic group 4.94 s.
  Findings: IQ3_S runs at only ~9.2 gmac/s (vs 37-42 for IQ4_XS) because its
  grid lookup uses scalar `Q4_IQ3S_GRID` gather; next step would be a wide
  vqtbl/vld grid lookup and larger tokens-per-group batching, then reducing
  the ~4 s grouping barriers. This is a medium rewrite, not done in this turn.
- lm_head / sampling (5.32 s for 256 tokens; 0.12 s in a server request,
  which only scores the last token): `ppl_head_matmul` is 4.48 s (84%) on
  `output.weight` (Q5_K, 248,320 x 2048) with `ppl_head_prep` 0.36 s and
  `ppl_softmax` 0.36 s; `lm_head_final` 0.12 s. At ~29 gmac/s the output
  matmul is per-token weight-bandwidth-bound (reads the 248k-row Q5_K table
  for each token). Next step would be a batched head matmul that reads each
  Q5_K block once for the whole B-token chunk (or tiles rows and tokens),
  which should cut the 4.48 s substantially without touching MoE.

### Optimization round 3: batched lm_head Q5_K (change 1)

- `q4_prefill_ppl_score_q5k` in `blood/src/qwen4_gpu.c` scores the whole
  Q5_K head chunk with `q4_matvec_batch_q5k_q8_fast` over 8192-row bands so
  each Q5_K block is decoded once for up to 256 tokens; single-token decode
  is unchanged. Other head types keep the old chunk-8 path.
- 256-token PPL (NPU flags on, phone 30 °C): `sum_nll=679.731818901628`,
  exact match with baseline `679.7318189016244` (drift +3.6e-12); gate
  `count=31 sum_nll=139.1996292225017` vs `139.19962922250158` (drift
  +1e-13, still below 139.2).
- 256-token profile at 30 °C: total prefill 37.266 s -> **31.963 s**
  (6.87 -> 8.01 tok/s). `lm_head_sampling` 5.323 s -> **3.337 s**;
  `ppl_head_matmul` 4.480 s -> **2.527 s** (29.0 -> 51.5 gmac/s), prep
  0.361 -> 0.339 s, softmax 0.365 -> 0.353 s. MoE also reads lower in this
  run (20.15 -> 18.14 s) because the phone was 30 °C vs 33 °C for the old
  profile; compare the head numbers directly. Logs:
  `bench/q4pick/gate_a_head1_npu_count31.log`,
  `bench/q4pick/profile_a_head1_256.log`.

### Optimization round 3: IQ3_S/IQ2_S and MoE generic path (change 2)

- `q4_extra_impl.inc`: added 4-token `q4_dot_iq3s_q8_row_nt` and
  `q4_dot_iq2s_q8_row_nt`, decoding the grid/sign block once and reusing it
  for up to four tokens. `q4_moe_generic.inc`: reusable per-call buffers,
  precomputed per-token q8/qd/bs pointers, parallel SiLU+quant (`cnt >= 8`),
  NEON output accumulation, dynamic `q4_parallel_rows_batch` scheduling, and
  `gu4`/`down4` dispatch for IQ2_S/IQ3_S.
- Gate `count=31` (NPU flags on, 30 °C): `sum_nll=139.1996292225017` (same
  as baseline `139.19962922250158`, drift +1e-13, below 139.2). 256-token
  PPL: `sum_nll=679.731818901628` (exact baseline `679.7318189016244`,
  drift +3.6e-12). Gate and PPL are bit-identical because the per-token dot
  arithmetic matches the old kernels.
- 256-token profile at 30 °C, final `moe3`: total **29.017 s** (8.82 tok/s)
  vs 37.266 s at 33 °C for the old final build and 31.963 s for change 1 at
  30 °C. `moe_router_quant_group` 20.146 s (33 °C) / 18.144 s (30 °C) ->
  **15.074 s**; inside `prefill_moe_detail`, route+quant 0.703 s and group
  14.371 s. Per-type: IQ3_S 6.971 s -> **3.822 s** (10.60 -> 16.86 gmac/s),
  IQ2_S 2.831 s -> **1.602 s** (20.11 gmac/s); IQ2_XXS 2.241 -> 2.052 s.
  Sum of `prefill_xtype` is 11.577 s, so about 2.795 s of group time is still
  barriers/scheduling/quant/accumulation overhead, and route+quant is 0.703 s.
- Fixed server prompts on spare port `:18081` with fresh KV, NPU flags off
  like production: old `qwen4_stack_a16k` at 29-30 °C: short 55 tok 5.831
  tok/s, long 466 tok 9.884 tok/s, decode 2.652 tok/s. New `moe3` at 30-31 °C:
  short 55 tok **5.846 tok/s** (no real change, within run noise), long 466
  tok **11.125 tok/s** (+12.6%), decode 2.575 tok/s (noise). Short and long
  replies matched (`4`; 18-token coherent long reply). Logs:
  `bench/q4pick/gate_a_moe1_count31.log`,
  `bench/q4pick/gate_a_moe3_count31.log`,
  `bench/q4pick/profile_a_moe1_256.log`,
  `bench/q4pick/profile_a_moe2_256.log`,
  `bench/q4pick/profile_a_moe3_256.log`,
  `bench/q4pick/fixed_srv_a16k.log`,
  `bench/q4pick/fixed_srv_moe3.log`.
- Left for the bigger rewrite: the remaining ~2.8 s grouping/barrier overhead,
  per-group launch/fan-out costs, and the explicit batched MoE path for
  IQ3_S/IQ2_S (single combined work batch per layer instead of per-group
  fan-out). No production change this round: `:8090` still runs
  `qwen4_stack_a16k` (pids 22370/22377) untouched.

### Round 3 build deployed to production A (2027-01-02)

- `qwen4_stack_a16k` on production `:8090` was replaced atomically with the
  tested round-3 build (sha256
  `4449881888c8362a044431695e06039bedb08ed93f60b85439b4dca9d281bae3`,
  same as `qwen4_stack_moe3`). The previous binary is kept at
  `/data/local/tmp/qwen4chat/qwen4_stack_a16k_rollback_7c745e62` (sha256
  `7c745e62f22e844dc5447e8713801d3e4a6236a15c59fb2075dccabb01dc3c2a`).
- Rollback script: `sh /data/local/tmp/qwen4chat/start_a_rollback.sh`; it
  stops the server from the pid file and starts the backup binary on :8090
  with the same `kv_a` directory and NPU flags off. `start_a.sh` is unchanged.
- Production after deploy: pids 30476/30487, `/healthz=ok`. Fixed prompts:
  short 55 tokens reply `4`, 5.867 tok/s, prefill 9.374 s at 30 °C; long 466
  tokens reply 18 tokens coherent, 11.389 tok/s, prefill 40.918 s, decode
  2.655 tok/s at 30-31 °C. Peak RSS 4,268/4,624 MiB, peak temp 31 °C.
  Logs: `bench/q4pick/fixed_prod_moe3.log`.

### MoE rewrite round 4: one combined per-layer work list (2027-01-02)

- `q4_moe_generic.inc` now replaces the per-expert fan-out with one work list
  per layer: one parallel gate/up batch over all expert tiles, one hquant
  batch, one down batch, and one per-token output accumulation batch. Static
  reusable buffers hold the per-layer pair state. Per-token arithmetic is
  unchanged: gate and PPL are bit-identical.
- Gate `count=31` (30 °C, NPU flags on): `sum_nll=139.1996292225017`
  (drift +1e-13, below 139.2). 256-token PPL: `679.731818901628` (exact).
- 256-token profile: 29.017 s at 30 °C (`moe3`) -> **28.839 s at 30 °C**
  (`moe4`, 8.87 tok/s), -0.178 s; final build `moe7` at 31 °C is 29.286 s.
  `prefill_moe_detail` group 14.371 s -> 14.150 s (30 °C) / 14.181 s
  (31 °C). The combined generic call itself is 10.408 s at 31 °C, and its
  timed phases add up exactly: gate/up 6.570 s, down 3.769 s, hquant 0.049 s,
  acc 0.020 s, build 0.002 s. The remaining gap in `group_ms` is the NPU MoE
  stream on non-generic layers in this NPU-on test profile (about 3.77 s),
  not CPU grouping. Route+quant is 0.691 s (router matmul + q8 quant).
- Fixed server prompts on spare port `:18081` (fresh KV, NPU flags off):
  short 55 tokens 5.867 -> **5.915 tok/s** at 30 °C (+0.8%, noise); long 466
  tokens 11.389 -> **11.583 tok/s** at 30-31 °C (+1.7%); decode 2.593 tok/s.
  Replies matched. The rewrite was not deployed to production; `:8090` still
  runs the round-3 build (pids 30476/30487).
- Profile after rewrite (`moe7`, 31 °C, 256 tokens): MoE group 14,872 ms
  (50.8%), attention 5,280 ms (18.0%; qkv 3,893, softmax 949, out 431,
  kv write 6.5), norm 5,318 ms (18.2%), head/sampling 3,218 ms (11.0%),
  remainder 593 ms (2.0%), total 29,286 ms. `prefill_xtype`: IQ3_S 3,851 ms
  (16.73 gmac/s), IQ2_XXS 2,054 ms, IQ2_XS 1,768 ms, IQ2_S 1,654 ms,
  IQ4_XS 752 ms, IQ1_M 496 ms, IQ3_XXS 329 ms, IQ1_S 187 ms, Q6_K 120 ms,
  BF16 313 ms. Logs: `bench/q4pick/gate_a_moe7_count31.log`,
  `bench/q4pick/profile_a_moe7_256.log`, `bench/q4pick/profile_a_moe4_256.log`,
  `bench/q4pick/fixed_srv_moe7.log`.

### Round 4 deploy to production A (2027-01-02)

- `qwen4_stack_a16k` on production `:8090` was replaced with the round-4
  build, sha256
  `0d3e8753d299c5fe2f3da51e3fa278756988f27e55d477413058f01447ede298`, built
  with `MAXSEQ=16384` (the restart log confirms `SERVE ready maxseq=16384`).
  Server pid **1761**, child pid **1793**, `/healthz=ok`.
- Rollback in place: `start_a_rollback.sh` now points at the round-3 binary
  `/data/local/tmp/qwen4chat/qwen4_stack_a16k_rollback_44498818` (sha256
  `4449881888c8362a044431695e06039bedb08ed93f60b85439b4dca9d281bae3`); the older
  `/data/local/tmp/qwen4chat/qwen4_stack_a16k_rollback_7c745e62` is kept too.
- Production fixed prompts after deploy at 30 °C (`bench/q4pick/fixed_prod_r4.log`):
  short 55 tokens reply `4`, prefill 9.533 s, **5.77 tok/s**, peak RSS 4,259 MiB,
  min MemAvailable 4,874 MiB; long 656 tokens prefill 53.695 s, **12.217 tok/s**,
  decode 2.817 tok/s, 24 reply tokens (hit the 24-token cap while emitting a
  `Reasoning:` prefix), peak RSS 4,608 / VmHWM 4,759 MiB, min MemAvailable
  4,538 MiB, peak battery 30 °C.
- The 64k/128k A test binaries were built but not run as full sessions. The
  completed 32k agent test and its limits are in `docs/qwen4-128k-agent.md`.

### Production switch

- A is now the Blood default on `0.0.0.0:8090` (pid file
  `/data/local/tmp/qwen4chat/qwen4-chat.pid`; after the round-3 deploy server
  pid is 30476, child `qwen4_stack_a16k` pid 30487, with rollback binary
  `/data/local/tmp/qwen4chat/qwen4_stack_a16k_rollback_7c745e62` and
  `start_a_rollback.sh`; see the round-3 deploy section). It uses 16k context, q8_0 KV in
  `/data/local/tmp/qwen4chat/kv_a`, and A's PLE table
  `/data/local/tmp/q4pick/models/ngram-Q8_0.gguf`.
- Start/switch script: `sh /data/local/tmp/qwen4chat/start_a.sh`.
  It starts `/data/local/tmp/qwen4chat/qwen4_stack_a16k` with
  `phantomic-IQ2_S.gguf` + `ngram-Q8_0.gguf`, log
  `/data/local/tmp/qwen4chat/qwen4-chat-a.log`.
- IQ1_S is kept in place: models under `/data/local/tmp/qwen4/models/`,
  binary `/data/local/tmp/qwen4_stack_16k_cache`, KV
  `/data/local/tmp/qwen4chat/kv_final_s54` (untouched), and the exact IQ1_S
  command in `/data/local/tmp/qwen4chat/start_iq1s.sh`. Original `start.sh`
  is also unchanged.
- **One-command undo:** `adb -s 192.168.1.147:5555 shell sh /data/local/tmp/qwen4chat/start_iq1s.sh`.
  It stops the current server from `qwen4-chat.pid` and starts IQ1_S on
  `0.0.0.0:8090` with `kv_final_s54`.
- Logs: `bench/q4pick/blood_a_sym_crash.log`, `bench/q4pick/gate_a_count31.log`,
  `bench/q4pick/blood_a_fixed_measure.json`,
  `bench/q4pick/profile_a_base_256.log`,
  `bench/q4pick/profile_a_type_256.log`,
  `bench/q4pick/profile_a_simd1_256.log`,
  `bench/q4pick/gate_a_simd1_count31.log`,
  `bench/q4pick/profile_a_simd2_256.log`,
  `bench/q4pick/gate_a_simd2_count31.log`,
  `bench/q4pick/gate_a_simd2b_count31.log`,
  `bench/q4pick/gate_a_simd2c_masks.log`,
  `bench/q4pick/profile_a_simd3_256.log`,
  `bench/q4pick/gate_a_simd3_count31.log`,
  `bench/q4pick/gate_a_head1_npu_count31.log`,
  `bench/q4pick/profile_a_head1_256.log`,
  `bench/q4pick/gate_a_moe1_count31.log`,
  `bench/q4pick/gate_a_moe3_count31.log`,
  `bench/q4pick/profile_a_moe1_256.log`,
  `bench/q4pick/profile_a_moe2_256.log`,
  `bench/q4pick/profile_a_moe3_256.log`,
  `bench/q4pick/fixed_srv_a16k.log`,
  `bench/q4pick/fixed_srv_moe3.log`.

## Multi-threaded phone transfer

Tool: `tools/phone-push.py` (default `--workers 8`, `--chunk-mb 64`).

- Splits the source into chunks and keeps `<file>.manifest.json` next to the
  source with sha256 per chunk and for the whole file.
- `--transport http`: starts a range server on the PC (default port 18099) and
  the phone pulls chunk byte ranges with parallel `curl -r` waves. The tool
  removes its server when done.
- `--transport adb`: slices local chunk files and runs parallel `adb push`
  chunk pushes.
- Resume: hashes existing remote chunk files, skips complete chunks and sends
  only missing/corrupt ones. A finished destination is size- and
  sha256-verified and skipped.
- Join and verify: concatenates parts in order on the phone, checks the whole
  file sha256 on the phone, then removes the chunk files.

Example:

```bash
python tools/phone-push.py C:/Users/Yoav/q4pick_tmp/ngram-Q8_0.gguf \
  /data/local/tmp/q4pick/models/ngram-Q8_0.gguf \
  --transport http --workers 8 --http-host 192.168.1.130 --port 18099 \
  --adb 'C:\Users\Yoav\android-toolchain\sdk\platform-tools\adb.exe' \
  --serial 192.168.1.147:5555
```

### Transfer benchmark, 1 GiB file

Phone: Wi-Fi adb `192.168.1.147:5555`. USB adb was **not available**: both the
Windows and Fedora adb clients listed only the Wi-Fi transport, so USB was not
measured.

| Transport | 1 worker | 8 workers | Speedup |
|---|---:|---:|---:|
| Wi-Fi adb push (`--transport adb`) | 5.8 MB/s (185.8 s) | 6.8 MB/s (157.1 s) | +17% |
| Wi-Fi HTTP range pull (`--transport http`) | 6.7 MB/s (159.4 s) | 6.9 MB/s (156.4 s) | +3% |

The Wi-Fi link is capped near 7–8 MB/s here, so 8 workers did not give a large
gain; adb chunk push benefited more than HTTP. The 21.76 GB ngram transfer with
HTTP 8 workers sustained **8.3 MB/s** (2,630.1 s = 43.8 min), including join
(64.1 s) and phone sha256 verification (33.6 s).

Verified transfers:

- `phantomic-IQ2_S.gguf` on phone: 13,386,407,296 B, sha256
  `f75e5b28d07572b0aa3fa5634fa089add7a5c3b2d6e63e65c260b6f90548c677`
  (complete; re-verified on phone).
- `ngram-Q8_0.gguf` on phone: 21,760,490,208 B, sha256
  `86919bde512bb6c2291e0c51fe620b3f50115e305ca5b5c6251dd6fbc9ab1afc`
  (transferred with HTTP 8 workers, verified on phone, chunks removed).

Logs: `bench/q4pick/transfer_bench_*.log`, `transfer_ngram.log`,
`transfer_verify_A.log`, and the two `.manifest.json` files.

## Test setup

Both candidates used the same harness (`bench/model_pick.py`) and fixed set:
short chat, 400-word long prefill, and 10-turn session at targets
`150,300,450,600,750,900,1050,1200,1350,1500`.

- Candidate A server: `/data/local/tmp/qwen4/bin/llama-server-pager`,
  `phantomic-IQ2_S.gguf` + `--ple ngram-Q8_0.gguf`, `--load-mode mmap
  --lazy-mode on -ot per_layer_token_embd=CPU --perf`, `-c 16384 -t 4 -ngl 0`,
  `--cache-ram 0 --no-cache-idle-slots`, `LLAMA_MMAP_ADVICE=random`,
  `LLAMA_EXPERT_PAGER_MB=1500`, `LLAMA_EXPERT_PAGER_POLICY=lru`, port 18081.
  Started at 33 °C phone battery temperature.
- Candidate B server: patched Android llama.cpp `v1.1.1` with the four
  Neutrino patches (`llama.cpp-neutrino2.patch`, `opt-1-merged-ops.patch`,
  `opt-2-expert-shader.patch`, `opt-3-native-bits.patch`), CPU path, 16k
  context, 4 threads, port 18082.
- Phone: production Blood `:8090` stayed up throughout; no clock cap was set;
  screen timeout was temporarily raised for transfers/tests and restored after.

## Side-by-side results (llama.cpp path)

| Metric | Candidate A (pager + PLE) | Candidate B (patched llama.cpp) |
|---|---:|---:|
| File size | 35.15 GB total (13.39 GB + 21.76 GB PLE) | 5.23 GB |
| Load time | 11.42 s initial start; 5.39 s restart (warm page cache) | 11.76 s cold / 6.39 s warm |
| Short chat tokens | 58 prompt, 2 output | 66 prompt, 3 output |
| Short wall / TTFT | 7.73 s / 7.73 s | 44.14 s / 44.14 s |
| Short prefill / decode | 7.83 / 7.04 tok/s | 1.67 / 0.68 tok/s |
| Long prompt (400 words) | 443 new prompt tokens, 18 output | 432 new prompt tokens, 16 output |
| Long wall / TTFT | 46.59 s / 45.47 s | 188.33 s / 173.17 s |
| Long prefill / decode | 10.71 / 3.52 tok/s | 3.07 / 0.34 tok/s |
| 10-turn session wall | **360.83 s (6.0 min)** | 1,886.59 s (31.4 min) |
| Session prefill / decode time | 198.66 s / 160.93 s | 752.90 s / 1,131.19 s |
| Session reply tokens | 91 | 160 |
| Session turn 1 prefill / decode | 10.32 / 4.45 tok/s | 2.68 / 0.44 tok/s |
| Session turn 10 prefill / decode | 3.14 / 0.11 tok/s | 1.32 / 0.08 tok/s |
| Peak battery temperature | 36.0 °C | 40.0 °C |
| CPU7 max frequency | 3,187,200 → 1,708,800 kHz | 1,708,800 → 1,248,000 kHz |
| Peak RSS (`VmHWM`) | 4,642 MiB | 4,220 MiB |
| Min `MemAvailable` | 139 MiB | 1,365 MiB |

Both throttled in later turns; A starts much faster, then drops sharply from
turn 8 when battery temperature reaches 35 °C. A produced shorter replies
(91 tokens vs 160), but its prefill was ~3.8x faster per session second and
decode was ~10x faster per token before throttling. A's memory headroom is the
main risk (139 MiB minimum available while production Blood was running).

## Blood tests

| Candidate | Load | Short prompt | Result |
|---|---|---|---|
| A | OK: `chat_template` loaded, `qwen4_stack SERVE ready maxseq=16384` | 24 prompt tokens via `POST /chat` on spare port 18081 | **Failure:** `blood crash: SIGSEGV (signal 11) addr=0x0` during prefill; HTTP `502`; child exited signal 11 |
| B | **Failure:** `qwen4_stack: PLE table not found`; child exit status 1 | not run | **Failure at load** |

Blood A log: `bench/q4pick/blood_a.log`. Blood B log:
`bench/q4pick/blood_b.log`. A did not reply to the prompt and peak RSS was not
captured before the crash.

## Artifacts

All in `bench/q4pick/`:

- `model_pick_A.json`, `model_pick_A_session.csv`, `model_pick_A_run.log`,
  `llama_a.log`, `blood_a.log`
- `model_pick_B.json`, `model_pick_B_session.csv`, `model_pick_B_run.log`,
  `llama_b.log`, `blood_b.log`
- `transfer_bench_http_w1.log`, `transfer_bench_http_w8.log`,
  `transfer_bench_adb_w1.log`, `transfer_bench_adb_w8.log`,
  `transfer_ngram.log`, `transfer_verify_A.log`
- `phantomic-IQ2_S.gguf.manifest.json`,
  `ngram-Q8_0.gguf.manifest.json`

## Cleanup and current phone state

- Test pager stopped; no q4pick test server running.
- Temporary HTTP servers on port 18099 stopped on both Windows and Fedora.
- adb forwards removed on Windows and Fedora (`tcp:18091`, `tcp:18092`).
- Screen timeout restored to `60000`; stay-awake restored to `0` (`svc power
  stayon false`); phone put to sleep.
- Production Blood PIDs `2104`/`2114` still running on `:8090`; `/healthz`
  returns `ok`; `/data/local/tmp/qwen4chat/kv_final_s54` untouched.
- Phone models remain in `/data/local/tmp/q4pick/models/`; benchmark scratch
  files were removed.

## Follow-ups / needs

- USB adb benchmark needs a working USB adb transport (only Wi-Fi adb was
  visible on this host); with USB the 8-worker claim should be re-measured.
- Blood needs work before A can replace production IQ1_S: support for A's
  quant types/stride layout and the PLE table, then fix the A prefill SIGSEGV.
- Pager cache size (1500 MiB) leaves very little RAM headroom; a lower cache or
  a phone without production running should be tested before making A a
  default.
