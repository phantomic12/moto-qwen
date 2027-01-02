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

A now loads and answers short and long prompts in Blood on the spare port with
the default fast paths. Measurements on the phone (16k context, 4 threads,
production Blood remained running):

| Metric | A in Blood (after NEON kernels) | A in Blood (first working) | IQ1_S in Blood | A on llama.cpp pager |
|---|---:|---:|---:|---:|
| Accuracy gate `count=31` sum_nll | **139.0742** | 139.2211 | 148.5033 | n/a |
| Short prefill tok/s | 5.19 | 1.309 | 5.93 | 7.83 |
| Long prefill tok/s | 7.35 | 1.236 | 5.93 | 10.71 |
| Long TTFT | 63.4 s | 377.0 s | ~65 s | 45.5 s |
| Decode tok/s (long 13-token reply) | 2.14 | n/a | ~1.04 | 3.52 |
| Peak RSS | 4,523 MiB | 4,432 MiB | n/a | 4,642 MiB |
| Peak battery temperature | 33.0 °C | 35.0 °C | n/a | 36.0 °C |

- Gate numbers: A `sum_nll=139.07417880623584` (`ppl=88.7891`, count=31) vs
  first working A `sum_nll=139.2211026418676` (drift -0.1469, -0.11%) and
  production arm64 IQ1_S `sum_nll=148.5033031716549` (difference -9.2822,
  -6.25%, consistent with the different model quant). The production greedy
  trace hash `815fa45f...` is model-specific to IQ1_S and does not apply to A.
- Short fixed prompt: 55 tokens, reply `4`, TTFT 10.6 s. Long fixed prompt:
  466 tokens, prefill 63.4 s, TTFT 63.4 s. A separate 219-token passage long
  prompt replied coherently.
- Prefill speedup: added fused ARM NEON q8_K dot kernels for IQ3_S, IQ2_S and
  IQ4_XS in `blood/src/q4_extra_impl.inc` (dispatched by type in
  `q4_dot_generic_q8_row`; scalar path remains fallback). On the 256-token PPL
  profile, total prefill time dropped from 144.0 s to 40.5 s:
  - IQ3_S 57.31 s -> 6.08 s (9.4x, 1.12 -> 10.60 gmac/s)
  - IQ2_S 28.59 s -> 2.60 s (11.0x, 1.13 -> 12.40 gmac/s)
  - IQ4_XS 21.41 s -> 0.82 s (26.1x, 1.60 -> 41.84 gmac/s)
  - Remaining hot scalar types: Q6_K 2.67 s, IQ3_XXS 2.75 s, IQ2_XXS 2.02 s,
    IQ2_XS 2.47 s; lm_head 5.53 s and norm/elementwise 5.11 s.
- Accuracy effect of the integer NEON accumulation: `count=31` sum_nll
  -0.11%; 256-token PPL sum_nll 686.0259 -> 682.4508 (-0.52%, PPL
  14.56 -> 14.38).
- A in Blood now beats IQ1_S on long prefill (7.35 vs 5.93 tok/s) and is close
  on short prefill (5.19 vs 5.93 tok/s); decode is ~2.1-2.6 tok/s vs IQ1_S
  ~1.04 tok/s. Production still stays on IQ1_S pending a decision to switch.
- Logs: `bench/q4pick/blood_a_sym_crash.log`, `bench/q4pick/gate_a_count31.log`,
  `bench/q4pick/blood_a_fixed_measure.json`,
  `bench/q4pick/profile_a_base_256.log`,
  `bench/q4pick/profile_a_type_256.log`,
  `bench/q4pick/profile_a_simd1_256.log`,
  `bench/q4pick/gate_a_simd1_count31.log`.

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
