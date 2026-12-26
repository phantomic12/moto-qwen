# Qwen4 1,024-token prefill chunk profile

Date: 2026-12-26. One 1,024-token prefill chunk on the phone, section timers
behind `Q4_CHUNK_PROFILE=1` (off by default). Updated with the three-run
baseline, the token-batched QKV projection experiment
(`Q4_PREFILL_BATCHED_QKV=1`, default off), and the follow-up token-batched HC,
PLE and attention-output sections plus last-token-only logits
(`Q4_PREFILL_BATCHED_HC`, `Q4_PREFILL_BATCHED_PLE`,
`Q4_PREFILL_BATCHED_ATTN`, `Q4_PREFILL_LAST_LOGITS`, all default off). The
earlier single-run profile from commit `2fa1216` is kept below for reference.

## Measurement setup

- Binary: Fedora build `bench/build_maxseq.sh 65536 chunkprof` from this tree,
  `/data/local/tmp/q4_chunkprof`, 882,064 bytes, sha256
  `5aaf3d75ac0bd7f2074f73703e8c119828a8bb36dcef94706b43da03b101b6b0`.
- Phone: `:8090` chat server stopped; no other load intentionally started.
- Prompt: `step29_ppl_text_4k.txt`, arg 1024, mode `PPL`.
- Environment: `Q4_THREADS=8 Q4_ACCEL=off Q4_PREFILL_BATCH=1024 Q4_PROFILE=0
  Q4_PPL=1 Q4_KV=q8_0 Q4_CHUNK_PROFILE=1`.
- One flag-on run completed in 215 s wall (start 1798283270, end 1798283485).
  The in-chunk timer (`tot_ms`) is **212,773.866 ms = 212.774 s**.
- Gate with flag on: `ppl_result: count=1024
  sum_nll=2276.7647116676585 nll_per_token=2.2234030387379478
  ppl=9.23871714356183`, identical to the existing gate.
- Flag-off default check (`Q4_CHUNK_PROFILE` unset): one run completed in
  221 s wall with the same gate `count=1024 sum_nll=2276.7647116676585` and
  only `ppl_result`/`ppl_done` on stderr; no `q4_chunk_*` output is printed
  when the flag is off.

## 286 s vs 212.77 s, and the current truth

- **286 s:** `STREAMING.md` and `sweep40_results.md` say "chunk about 286 s
after the sdot kernels". Commit `d59a3dd` introduced that as a provisional
whole-chunk note; there is no matching 1,024-token chunk log with
`tot_ms ~= 286000`. The nearest documented 286.27 s is an 8-turn HTTP session
baseline (`bench/agent_128k.json`, `docs/blood-agent.md` line 725: prefill
183.30 s + decode 100.00 s, server settings `LLAMA_CTX=16384 Q4_KV=q8_0`), not
a single 1,024-token chunk. Older B=1024 logs in
`bench/s38_logs/s38_ppl4k.log` used an old binary and settings
(`Q4_THREADS=4 Q4_ACCEL=off Q4_PREFILL_BATCH=1024 Q4_PROFILE=0 Q4_PPL=1
Q4_KV=q8_0`) and measured 157-204 s per chunk, also not 286 s. **286 s is not a
current 1,024-token chunk measurement.**
- **212.77 s:** one real 1,024-token chunk on the previous binary
`/data/local/tmp/q4_chunkprof` (sha256 `5aaf3d75...`) with
`Q4_THREADS=8 Q4_ACCEL=off Q4_PREFILL_BATCH=1024 Q4_PROFILE=0 Q4_PPL=1
Q4_KV=q8_0 Q4_CHUNK_PROFILE=1`, phone idle, `:8090` server stopped. The gate was
`count=1024 sum_nll=2276.7647116676585`. The fresh three-run baseline below
uses the exact same binary and settings and gives 226.031 / 229.627 /
229.901 s. The 8% spread is phone thermal/session drift.
- **Current truth before this change:** three-run baseline median
**229.627 s** (range 226.031-229.901 s), QKV section median **66.680 s**
(63.446 / 67.081 / 66.680 s). Of the two old figures, 212.77 s is the real
chunk number and 286 s is not; after the fresh repeats, 229.627 s median is
our current baseline truth and 212.774 s is the earlier faster single run.

## Measurement setup for the three-run baseline and after runs

- Baseline binary (unchanged code, commit `2fa1216`):
  `/data/local/tmp/q4_chunkprof`, 882,064 B, sha256
  `5aaf3d75ac0bd7f2074f73703e8c119828a8bb36dcef94706b43da03b101b6b0`.
- After binary (batched QKV path): Fedora build
  `bench/build_maxseq.sh 65536 qkvbatch`, `/data/local/tmp/q4_qkvbatch`,
  890,384 B, sha256
  `75a1d2c3864ee2f3f8737a164a3c9fd46922f815887d92773c0514cb9cfaea5a`.
- Phone idle, `:8090` chat server stopped; same prompt
  `step29_ppl_text_4k.txt`, arg 1024, mode `PPL`.
- Environment: `Q4_THREADS=8 Q4_ACCEL=off Q4_PREFILL_BATCH=1024 Q4_PROFILE=0
  Q4_PPL=1 Q4_KV=q8_0 Q4_CHUNK_PROFILE=1`; after runs add
  `Q4_PREFILL_BATCHED_QKV=1` (block size default 128 tokens).

## Three-run baseline section table (flag off, unchanged code)

All values in ms from `q4_chunk_section`. Wall time from start/end files was
228 / 233 / 233 s. Median is used for comparison because run 3 is about 8%
slower across all sections.

| section | run 1 ms | run 2 ms | run 3 ms | median ms | median share |
|---|---:|---:|---:|---:|---:|
| attention: QKV projection | 63,446.181 | 67,081.023 | 66,679.600 | 66,679.600 | 29.04% |
| attention: scores and softmax | 3,815.975 | 4,198.805 | 4,252.177 | 4,198.805 | 1.83% |
| attention: output projection | 25,233.680 | 27,088.808 | 27,208.358 | 27,088.808 | 11.80% |
| attention: KV write | 33.449 | 42.760 | 41.805 | 41.805 | 0.02% |
| dense FFN (shared expert outside MoE) | 25,689.833 | 17,210.790 | 17,209.299 | 17,210.790 | 7.50% |
| routed expert MoE | 20,989.754 | 21,839.350 | 22,024.158 | 21,839.350 | 9.51% |
| MoE router, token quant and grouping | 2,939.814 | 2,351.177 | 2,451.154 | 2,451.154 | 1.07% |
| norm and elementwise ops | 54,512.202 | 58,839.200 | 59,078.479 | 58,839.200 | 25.62% |
| lm_head and sampling | 29,191.327 | 30,777.644 | 30,758.789 | 30,758.789 | 13.40% |
| remainder (everything else) | 178.975 | 197.232 | 197.009 | 197.009 | 0.09% |
| **measured chunk total** | **226,031.191** | **229,626.788** | **229,900.827** | **229,626.788** | **100.00%** |

Gate in all three baseline runs: `ppl_result: count=1024
sum_nll=2276.7647116676585 nll_per_token=2.2234030387379478
ppl=9.23871714356183`.

## Token-batched QKV projection (behind `Q4_PREFILL_BATCHED_QKV=1`)

- **Scope:** only the attention QKV projections go through the new path:
  recurrent layers `attn_qkv_gate` (Q4_K, 2048 -> 12288) and
  `ssm_beta_alpha` (Q8_0, 2048 -> 64); full-attention layers `attn_q`, `attn_k`,
  `attn_v` (Q5_K, 2048 -> 8192/512/512). All other GEMMs still use the old
  path. Flag unset/off is the original code path.
- **Kernels:** new SIMD C functions `q4_matvec_batch_q4k_q8`,
  `q4_matvec_batch_q5k_q8`, `q4_matvec_batch_q8_0_q8` in
  `blood/src/qwen4_simd.c`, called by `q4_gpu_gemm_qkv_f32` in
  `blood/src/qwen4_gpu.c`; service declaration in `qwen4_stack.blood` and
  symbol in `package.blood`. One worker owns an output row; for each weight
  block it decodes the weights once into small int8 vectors and applies the
  same integer lane dot (ARM SDOT with the same lane mapping as the existing
  vmull path) and the same per-block float accumulation to a token block. It
  shares `q4_scale_min`, `q4_fma_f32`, f16 decode and the persistent row pool
  with the existing kernels. IQ dequant is not reused here because the QKV
  tensors are K-quants (Q4_K/Q5_K/Q8_0), not IQ.
- **Block size chosen: 128 tokens.** The q8 activation tile is
  128 x 2048 = 262,144 B (256 KiB); per-worker row state is about 7 KiB
  (128 x 8 acc + 128 x 4 am floats plus decoded weight vectors). It fits in
  cache per worker and far below phone RAM. The 1,024-token chunk runs as 8
  token blocks, so QKV weights are read 8 times per chunk instead of 1,024
  times: weight traffic drops from 572.02 GB to 4.47 GB per chunk (128x less).
- **Temporary buffer bytes per layer call:** Q4_K/Q5_K: q8 262,144 B + qd
  128 x 8 x 4 = 4,096 B + bs 128 x 8 x 16 x 2 = 32,768 B = **299,008 B
  (292 KiB)**. Q8_0: q8 262,144 B + qd 128 x 64 x 4 = 32,768 B = **294,912 B
  (288 KiB)**. Row stack per worker is at most about 7 KiB; eight workers add
  about 56 KiB of stack, not heap.
- **Peak RSS of the batch:** polled `VmHWM` over the three after runs was
  3,154,516 / 3,194,424 / 3,162,432 KiB. Peak **3,194,424 KiB = 3,119.6 MiB =
  3.05 GiB** total process RSS high-water mark (includes the mapped model
  pages), about 4.08 GiB below the phone's 7.13 GiB. Peak `VmRSS` samples were
  3,138,204 / 3,186,344 / 3,143,456 KiB.

## Three-run after section table (`Q4_PREFILL_BATCHED_QKV=1`, block 128)

| section | run 1 ms | run 2 ms | run 3 ms | median ms | median share |
|---|---:|---:|---:|---:|---:|
| attention: QKV projection | 22,314.249 | 23,083.093 | 25,089.889 | 23,083.093 | 11.97% |
| attention: scores and softmax | 4,050.631 | 4,147.925 | 4,567.536 | 4,147.925 | 2.15% |
| attention: output projection | 27,424.572 | 28,096.248 | 31,520.297 | 28,096.248 | 14.57% |
| attention: KV write | 40.646 | 43.447 | 48.427 | 43.447 | 0.02% |
| dense FFN (shared expert outside MoE) | 17,777.889 | 17,084.324 | 22,114.258 | 17,777.889 | 9.22% |
| routed expert MoE | 22,169.643 | 22,575.970 | 24,409.948 | 22,575.970 | 11.71% |
| MoE router, token quant and grouping | 2,723.249 | 2,531.337 | 3,265.378 | 2,723.249 | 1.41% |
| norm and elementwise ops | 58,925.487 | 60,390.173 | 66,732.177 | 60,390.173 | 31.32% |
| lm_head and sampling | 31,517.515 | 34,680.451 | 35,355.484 | 34,680.451 | 17.98% |
| remainder (everything else) | 191.752 | 197.952 | 212.946 | 197.952 | 0.10% |
| **measured chunk total** | **187,135.632** | **192,830.920** | **213,316.340** | **192,830.920** | **100.00%** |

All three after runs gave the identical gate `count=1024
sum_nll=2276.7647116676585 nll_per_token=2.2234030387379478
ppl=9.23871714356183`.

## Before and after (median of 3 runs each)

| metric | before (flag off) | after (flag on, block 128) | change |
|---|---:|---:|---:|
| attention QKV projection | 66,679.600 ms | 23,083.093 ms | -43,596.507 ms, **2.889x faster** |
| measured chunk total | 229,626.788 ms | 192,830.920 ms | -36,795.868 ms, **1.191x faster** |
| QKV share of chunk | 29.04% | 11.97% | -17.07 pts |

Run-by-run QKV speedups are 63.446/22.314 = 2.843x, 67.081/23.083 =
2.906x, and 66.680/25.090 = 2.658x; whole-chunk speedups are 226.031/187.136
= 1.208x, 229.627/192.831 = 1.191x, and 229.901/213.316 = 1.078x. Run 3 is
heat-drifted across every section, so the median is the fair comparison; the
code did not change any section other than QKV.

**Output identity:** the PPL gate (`count=1024
sum_nll=2276.7647116676585`) is byte-for-byte identical on/off in all six
runs; a B=31 chunk gate (`sum_nll=148.5033031716549`) and a B=255 chunk gate
(`sum_nll=708.2320104637785`) also matched, including across block sizes
64/128/256. A serve `Q4_DUMP_LOGITS` dump of the same fixed prompt with flag
off vs on was byte-identical (`cmp` exit 0, 993,280 B, sha256
`aee0cb122f26fd8acd78819def4cc7ea8a561a6b31bab3c5c6c197190b11d156`). Because
outputs stayed identical, the f32 reference fallback comparison was not
needed.

## Token-batched HC, PLE and attention output (follow-up flags, default off)

### Binaries, phone state and measurement protocol

- Binary: Fedora build `bench/build_maxseq.sh 65536 allbatch` from this tree,
  `/data/local/tmp/q4_allbatch`, **895,200 B**, sha256
  `d21b27ea2cc1ac749f6e7980d5c7be4ff8b39b9209f26f763fe201abc6aa6d12`.
- Phone idle, `:8090` chat server stopped at start and restarted after the
  runs (`LLAMA_CTX=16384 sh start.sh`, `/healthz` returned `ok`). Same prompt
  `step29_ppl_text_4k.txt`, arg 1024, mode `PPL`, env
  `Q4_THREADS=8 Q4_ACCEL=off Q4_PREFILL_BATCH=1024 Q4_PROFILE=0 Q4_PPL=1
  Q4_KV=q8_0 Q4_CHUNK_PROFILE=1`, block size default 128 for every batch flag.
- **Thermal note:** the phone reaches 84-93 C CPU and ~1.6-1.8 GHz under
  sustained prefill. The first flag-off run in an earlier sequential attempt
  measured 234 s, while later runs under load drifted to ~270 s. The final
  three-run sets were therefore measured in three **interleaved cycles with
  rotated order** (`off,hc,ple,attn,last`, then `hc,ple,attn,last,off`, then
  `ple,attn,last,off,hc`). Each flag's median is from its three interleaved
  runs; off1 was the cooler transient run, off2/off3 and the flag runs are the
  steady ~270 s state. Unaffected sections in each comparison agree closely
  (QKV ~78.2 s, FFN ~28.0 s, MoE ~24.1 s, lm_head ~35.2 s), so the section
deltas below are not thermal drift.
- **Flag scope:**
  - `Q4_PREFILL_BATCHED_HC=1`: `hc_*_down_inject` (Q8_0, 260 x 8192) and
    `hc_*_up` (Q4_K, 8192 x 256), two mixes per layer over 40 layers.
  - `Q4_PREFILL_BATCHED_PLE=1`: BF16 `ple_key` (8192 x 2048) and
    `ple_value` (2048 x 2048) projections. New SIMD kernel
    `q4_matvec_batch_bf16` keeps the same NEON f64 accumulation order as
    `q4_dot_bf16_row`, so outputs stay byte-identical. The remaining ~6.7 s
    of PLE (n-gram lookup, RMS norms, conv, gates) is elementwise/norm work,
    not a per-token weight matmul, and is left unchanged.
  - `Q4_PREFILL_BATCHED_ATTN=1`: only the attention output projections
    (`ssm_out` in 30 recurrent layers and `attn_output` in 10 full layers,
    Q4_K 2048 x 4096). Section timers first split attention into QKV
    (batched previously), scores/softmax (`attn_recr_core_ms` ~3.07 s +
    `attn_full_scores_ms` ~1.46 s, already token-batched by
    `q4_prefill_recr_layer` and `Q4_FULL_BATCH=4` chunked KV), KV write
    (~45 ms), and output projection (~31.2 s, still per-token before this
    flag). Scores/softmax and KV are unchanged.
  - `Q4_PREFILL_LAST_LOGITS=1`: skips the all-token PPL head block so prefill
    computes only the last-token `logits` (the serving path). Full-logits
    runs keep Q4_PPL=1; last-token-only runs have no 1024-token PPL gate.
- **Implementation:** shared batch driver and `Q4_PREFILL_BATCHED_BLOCK`
  (falls back to `Q4_PREFILL_BATCHED_QKV_BLOCK`, default 128, cap 256) in
  `qwen4_gpu.c`; wrappers `q4_gpu_gemm_hc_f32`, `q4_gpu_gemm_ple_f32`,
  `q4_gpu_gemm_attn_f32`. Existing Q4_K/Q5_K/Q8_0 batch kernels are reused;
  the only new kernel is the BF16 batch kernel in `qwen4_simd.c`.

### Answer to the lm_head question

During a prefill chunk with `Q4_PPL=1`, the code computes logits for **all
1,024 tokens** (the PPL block: per-token head HC mix + head GEMM in groups of
8 + softmax/log-probability), and also computes the final single-token head
into `logits`. With `Q4_PPL` off (the serving server), prefill computes only
the **last token's logits** (one single-token head call, ~93 ms). The section
timer `lm_head_sampling` is the full-logits number (~35.2 s here, ~28-31 s in
cooler runs) because all profile runs use `Q4_PPL=1`.

- Full logits: `lm_head_sampling` median **35,244.770 ms**; inside it
  `ppl_head_matmul_ms` 32,502.371, `ppl_softmax_ms` 1,806.246,
  `ppl_head_prep_ms` 838.965, `lm_head_final_ms` 93.046.
- Last-token only (`Q4_PREFILL_LAST_LOGITS=1`): `lm_head_sampling` median
  **96.235 ms** (`lm_head_final_ms` 96.235; the three PPL head timers are 0).
  Saves 35,148.535 ms of the section, **366x faster**; measured chunk total
  drops 270,817.121 -> 235,128.556 ms (1.152x).
- PPL gate accounting: the full-logits gate (`count=1024
  sum_nll=2276.7647116676585`) was produced by the off, HC, PLE, ATTN and
  combined-all runs (all Q4_PPL=1, last-token flag off). The LAST runs and the
  combined-all+LAST run used last-token-only logits and produced no 1024-token
  PPL gate by design.

### Median section table for all variants (ms, median of 3 runs; combined = 1 run)

| section | off | HC | PLE | ATTN | LAST | all batch flags | all + LAST |
|---|---:|---:|---:|---:|---:|---:|---:|
| attention: QKV projection | 78,215.828 | 77,966.670 | 78,344.026 | 78,466.274 | 78,441.380 | 25,419.425 | 25,379.866 |
| attention: scores and softmax | 4,548.201 | 4,534.552 | 4,489.525 | 4,549.464 | 4,532.388 | 4,528.806 | 4,489.606 |
| attention: output projection | 31,207.639 | 31,243.894 | 31,097.751 | 10,919.001 | 31,119.851 | 10,968.121 | 10,973.245 |
| attention: KV write | 45.483 | 46.176 | 45.678 | 45.954 | 46.408 | 45.775 | 46.590 |
| dense FFN (shared expert) | 28,159.171 | 28,236.926 | 27,883.353 | 28,029.109 | 28,034.736 | 27,847.397 | 27,989.284 |
| routed expert MoE | 24,238.456 | 23,979.006 | 24,138.335 | 23,893.077 | 24,111.636 | 24,110.915 | 24,325.836 |
| MoE router, quant, grouping | 3,244.549 | 3,223.967 | 3,345.566 | 3,178.565 | 3,270.506 | 3,192.056 | 3,230.628 |
| norm and elementwise ops | 65,398.828 | 46,156.747 | 65,016.584 | 65,795.508 | 65,242.835 | 48,743.022 | 49,053.317 |
| lm_head and sampling | 35,244.770 | 35,232.633 | 35,189.563 | 35,257.660 | 96.235 | 35,253.514 | 93.822 |
| remainder | 210.946 | 207.977 | 211.356 | 212.359 | 211.092 | 218.087 | 219.983 |
| **measured chunk total** | **270,817.121** | **251,277.611** | **270,043.722** | **250,329.989** | **235,128.556** | **180,327.119** | **145,802.177** |
| peak VmHWM KiB (max in set) | 3,203,272 | 3,196,860 | 3,198,292 | 3,205,232 | 3,208,736 | 3,173,604 | 3,176,752 |

Raw per-run chunk totals (ms): off 234,019.776 / 271,432.762 / 270,817.121;
HC 225,652.378 / 251,448.828 / 251,277.611; PLE 269,703.642 / 270,133.274 /
270,043.722; ATTN 250,329.989 / 250,285.341 / 250,690.353; LAST 235,128.556 /
234,802.282 / 235,472.814; all 180,327.119; all+LAST 145,802.177. Wall times
were 237-275 s for full-PPL runs, 238-239 s for LAST, 184 s for all, 149 s
for all+LAST. Peak VmRSS samples max 3,194,920 KiB; overall peak VmHWM
**3,208,736 KiB = 3,133.5 MiB = 3.06 GiB**, about 4.07 GiB below the phone's
7.13 GiB total.

### Detail timers (ms, median)

| detail | off | HC | PLE | ATTN | LAST | all | all + LAST |
|---|---:|---:|---:|---:|---:|---:|---:|
| hc_lowrank_proj_ms | 50,983.079 | 31,845.775 | 50,959.952 | 51,490.094 | 50,973.240 | 34,489.451 | 34,951.774 |
| hc_mix_ms | 53,700.080 | 34,746.035 | 53,660.639 | 54,232.023 | 53,670.959 | 37,467.434 | 37,954.305 |
| hc_norm_ms | 1,461.303 | 1,443.161 | 1,471.539 | 1,482.340 | 1,465.153 | 1,525.775 | 1,515.052 |
| ple_ms | 10,657.777 | 10,439.231 | 10,350.194 | 10,662.888 | 10,557.670 | 10,345.787 | 10,211.548 |
| ple_proj_ms | 3,178.333 | 3,146.719 | 2,848.116 | 3,138.633 | 3,101.803 | 2,855.861 | 2,866.111 |
| attn_recr_core_ms | 3,071.478 | 3,051.498 | 3,006.617 | 3,058.185 | 3,038.579 | 3,006.996 | 2,977.387 |
| attn_full_scores_ms | 1,462.305 | 1,483.054 | 1,485.283 | 1,491.279 | 1,498.310 | 1,521.811 | 1,512.218 |
| lm_head_final_ms | 93.046 | 96.652 | 97.586 | 94.934 | 96.235 | 94.256 | 93.822 |
| ppl_head_prep_ms | 838.965 | 848.800 | 854.971 | 854.926 | 0.000 | 857.555 | 0.000 |
| ppl_head_matmul_ms | 32,502.371 | 32,450.073 | 32,417.549 | 32,484.283 | 0.000 | 32,504.735 | 0.000 |
| ppl_softmax_ms | 1,806.246 | 1,813.468 | 1,831.915 | 1,821.654 | 0.000 | 1,796.968 | 0.000 |

### Before and after summary (median, each flag alone)

| change | section before | section after | section change | chunk before | chunk after | chunk change |
|---|---:|---:|---:|---:|---:|---:|
| HC low-rank (`Q4_PREFILL_BATCHED_HC`) | `hc_lowrank_proj_ms` 50,983.079 | 31,845.775 | -19,137.304 ms, **1.601x**; `norm_elementwise` 65,398.828 -> 46,156.747 (1.417x) | 270,817.121 | 251,277.611 | -19,539.510 ms, **1.078x** |
| PLE (`Q4_PREFILL_BATCHED_PLE`) | `ple_proj_ms` 3,178.333 | 2,848.116 | -330.217 ms, **1.116x**; `ple_ms` 10,657.777 -> 10,350.194 (1.030x) | 270,817.121 | 270,043.722 | -773.399 ms, **1.003x** |
| attention output (`Q4_PREFILL_BATCHED_ATTN`) | output projection 31,207.639 | 10,919.001 | -20,288.638 ms, **2.859x** | 270,817.121 | 250,329.989 | -20,487.132 ms, **1.082x** |
| last-token logits (`Q4_PREFILL_LAST_LOGITS`) | `lm_head_sampling` 35,244.770 | 96.235 | -35,148.535 ms, **366x** | 270,817.121 | 235,128.556 | -35,688.565 ms, **1.152x** |
| all batch flags (QKV+HC+PLE+ATTN, full PPL gate) | QKV 78,215.828; output 31,207.639; HC lowrank 50,983.079 | QKV 25,419.425; output 10,968.121; HC lowrank 34,489.451 | QKV 3.077x, output 2.845x, HC lowrank 1.478x, PLE proj 1.113x | 270,817.121 | 180,327.119 | -90,490.002 ms, **1.502x** |
| all flags + LAST (last-token-only, no 1024 gate) | chunk 270,817.121 | 145,802.177 | -125,014.944 ms, **1.858x** | 270,817.121 | 145,802.177 | -125,014.944 ms, **1.858x** |

**Output identity:**
- Full 1,024-token PPL gate: `ppl_result: count=1024
  sum_nll=2276.7647116676585 nll_per_token=2.2234030387379478
  ppl=9.23871714356183` is identical in all three off runs, all three HC
  runs, all three PLE runs, all three ATTN runs, and the combined-all run.
- LAST and all+LAST have no 1024-token PPL gate by design; they use the
  last-token logits only.
- Small gates: B=31 `count=31 sum_nll=148.5033031716549` and B=255
  `count=255 sum_nll=708.2320104637785` matched off vs HC vs PLE vs ATTN vs
  all flags.
- Serve logits sha256 for the fixed prompt `What is 2+2?` (993,280 B) was
  `f5b48f8e3de0c1dcee8ecb74d05c4ead3e1fdd4536c744ba6b7b2dbda783f71c`, identical
  for flag off, HC, PLE, ATTN, all batch flags, and LAST (`cmp`-equivalent
  sha256 match across all six dumps).

## Earlier single-run profile (212.774 s, commit 2fa1216)

### Sections over the whole chunk (summed over all 40 layers)

`Q4_CHUNK_PROFILE=1` prints one `q4_chunk_section` line per section; values
below are from that run. Shares use the measured chunk total 212,773.866 ms.

| section | ms | share |
|---|---:|---:|
| attention: QKV projection | 61,380.866 | 28.85% |
| attention: scores and softmax | 3,697.914 | 1.74% |
| attention: output projection | 23,277.768 | 10.94% |
| attention: KV write | 26.223 | 0.01% |
| dense FFN (shared expert outside MoE) | 22,418.314 | 10.54% |
| routed expert MoE | 22,322.462 | 10.49% |
| MoE router, token quant and grouping | 3,671.882 | 1.73% |
| norm and elementwise ops | 47,818.677 | 22.47% |
| lm_head and sampling | 28,001.557 | 13.16% |
| remainder (everything else) | 158.203 | 0.07% |
| **measured chunk total** | **212,773.866** | **100.00%** |

Notes on the lines:

- **Attention scores and softmax (3,697.914 ms)** is the sum of the recurrent
  layer core (`q4_prefill_recr_layer`, gated delta net, 30 layers,
  2,433.803 ms) and the full-attention scores/softmax/value/gate core
  (`q4_kv_prefill_attn_all`, 10 layers, 1,264.111 ms). Recurrent layers have
  no softmax.
- **KV write (26.223 ms)** is only the `q8_0` KV cache store for the 10
  full-attention layers (K and V for 1,024 positions). With `Q4_KV=q8_0`, KV
  writes are tiny compared with the compute sections.
- **Dense FFN (22,418.314 ms)** is the shared expert in `prefill_ffn`:
  `ffn_gate_shexp` + `ffn_up_shexp` (2048 -> 512), SiLU*up, and
  `ffn_down_shexp` (512 -> 2048), over all 40 layers. The model's routed MoE
  FFN is the next line.
- **Routed expert MoE (22,322.462 ms)** uses the same interval as
  `Q4_MOE_TIMING=1` (`[moe_t]` block sum, only the grouped routed-expert loop:
  gather, gate/up, hidden quant, down, free, accumulate). It is 0.51 s above
  the prior 21.81 s median; that median was over three runs and the prior
  block sums ranged 20.14 to 23.43 s, so this single run is inside that
  scatter. Routing, token quantization, grouping, shared-expert gate and
  buffer setup happen before that timer and are reported separately as
  **MoE router, token quant and grouping (3,671.882 ms)**.
- **Norm and elementwise ops (47,818.677 ms)** is larger than its name
  suggests because it contains two dense projection sets:
  - `hc_mix` total 38,192.921 ms; inside it the low-rank HC projections
    (`hc_*_down_inject` Q8_0 8192 -> 260 and `hc_*_up` Q4_K 256 -> 8192, two
    mixes per layer, 40 layers) cost 36,124.089 ms; HC RMS norm costs
    1,120.522 ms; the remaining HC gate/sigmoid mixing is about 948 ms.
  - `hc_combine` 171.935 ms.
  - PLE block (`prefill_ple_batch`) 9,046.631 ms; inside it the BF16
    `ple_key`/`ple_value` projections cost 2,293.140 ms and the remaining
    n-gram lookup, RMS norms, conv and gates cost 6,753.491 ms.
  - full-attention Q/K norm, RoPE and gated copies in the token loop
    289.569 ms.
  - token embedding dequant and `hc_batch` setup 117.621 ms.
- **lm_head and sampling (28,001.557 ms)** is inside the same measured chunk:
  - PPL `lm_head` matrix-vector work in `q4_prefill_ppl_score` (1,024 tokens
    against `output.weight` Q4_K 248,320 x 2048, called in groups of 8):
    25,857.362 ms.
  - PPL softmax/log-probability loop: 1,464.665 ms.
  - PPL per-token head HC mix prep (`hc_mix` for the head, 1,024 tokens):
    585.160 ms.
  - final single-token `lm_head` and head HC mix: 94.369 ms.
- **Remainder 158.203 ms** is untimed allocations, buffer zeroing and other
  code between section timers; `timed_ms=212,615.663` plus remainder equals
  the measured total.

## Ranked five biggest sections

| rank | section | ms | share of chunk |
|---:|---|---:|---:|
| 1 | attention: QKV projection | 61,380.866 | 28.85% |
| 2 | norm and elementwise ops | 47,818.677 | 22.47% |
| 3 | lm_head and sampling | 28,001.557 | 13.16% |
| 4 | attention: output projection | 23,277.768 | 10.94% |
| 5 | dense FFN (shared expert) | 22,418.314 | 10.54% |

Routed expert MoE is sixth at 22,322.462 ms (10.49%), 96 ms behind the dense
FFN line.

## Top three sections in detail

Weight bytes are the tensor bytes read per chunk under the measured CPU path.
With `Q4_ACCEL=off`, the dense GEMM entry point falls back to one matvec per
token, so each dense weight matrix is streamed 1,024 times per chunk; dense
bytes below are therefore `weight bytes per token x 1,024`. FLOPs are
`2 x MACs`. Activation traffic and elementwise traffic are not included in
the byte figures.

### 1. Attention QKV projection (61,380.866 ms, 28.85%)

- **Made of:** 30 recurrent layers of `attn_qkv_gate` (Q4_K, 2048 -> 12288)
  plus `ssm_beta_alpha` (Q8_0, 2048 -> 64); 10 full-attention layers of `Q`,
  `K`, `V` (Q5_K, 2048 -> 8192, 2048 -> 512, 2048 -> 512). Includes the small
  output-buffer allocations in the projection timer.
- **Is it matmul that could go to the NPU:** yes, 100% dense matmul. No NPU
  run was done for this profile.
- **Bytes per chunk:** 558,612,480 B weights per token x 1,024 =
  **572,019,179,520 B (572.02 GB)**.
- **FLOPs per chunk:** 970,394,173,440 MAC x 2 =
  **1,940,788,346,880 FLOP (1.941 TFLOP)**.

### 2. Norm and elementwise ops (47,818.677 ms, 22.47%)

- **Made of:** 38,192.921 ms `hc_mix` (36,124.089 ms HC low-rank projections
  + 1,120.522 ms HC RMS norm + about 948 ms gate/sigmoid mixing), 171.935 ms
  `hc_combine`, 9,046.631 ms PLE (2,293.140 ms BF16 key/value projections +
  6,753.491 ms PLE elementwise/norm/conv), 289.569 ms full-attention Q/K
  norm+RoPE+copy, and 117.621 ms embedding dequant/setup.
- **Is it matmul that could go to the NPU:** the matmul parts are 38,417.229 ms
  (80.3%): the HC low-rank Q8_0/Q4_K projections and the PLE BF16
  key/value projections; these are dense matmuls and could go to the NPU in
  principle. The remaining 9,401.448 ms (19.7%) is not matmul (HC norm/gate/
  combine, PLE per-token elementwise, Q/K norm+RoPE, embedding).
- **Bytes per chunk (matmul parts):** HC low-rank weights 275,415,040 B per
  token x 1,024 = 282,025,000,960 B (282.03 GB); PLE projection weights
  41,943,040 B per token x 1,024 = 42,949,672,960 B (42.95 GB); total
  **324,974,673,920 B (324.97 GB)**.
- **FLOPs per chunk (matmul parts):** HC low-rank 346,281,738,240 MAC x 2 =
  692,563,476,480 FLOP (692.56 GFLOP); PLE projections 21,474,836,480 MAC x
  2 = 42,949,672,960 FLOP (42.95 GFLOP); total **735,513,149,440 FLOP
  (735.51 GFLOP)**. The non-matmul 9,401.448 ms is not included in these
  FLOPs.

### 3. lm_head and sampling (28,001.557 ms, 13.16%)

- **Made of:** 25,857.362 ms PPL `lm_head` matmul in
  `q4_prefill_ppl_score`, 1,464.665 ms softmax/log-probability loop,
  585.160 ms PPL head HC mix prep for all 1,024 tokens, and 94.369 ms final
  single-token head.
- **Is it matmul that could go to the NPU:** the `lm_head` matmul is 93.3% of
  the line (25,857.362 ms) and is dense matmul; the per-token head HC
  projections also contain matmul. The softmax/log-probability loop
  (1,464.665 ms) is not matmul.
- **Bytes per chunk:** `output.weight` Q4_K 286,064,640 B per token x 1,024 =
  292,930,191,360 B (292.93 GB); head HC weights 4,489,216 B per token x
  1,024 = 4,596,957,184 B (4.60 GB); total **297,527,148,544 B (297.53 GB)**.
- **FLOPs per chunk:** PPL `lm_head` 520,764,784,640 MAC x 2 =
  1,041,529,569,280 FLOP (1.042 TFLOP); head HC projections 4,328,521,728
  MAC x 2 = 8,657,043,456 FLOP (8.66 GFLOP); total
  **1,050,186,612,736 FLOP (1.050 TFLOP)**. Softmax exp/logsumexp is not in
  these matmul FLOPs.

## Where the rest of the chunk goes

Summing only the dense per-token matmul work in the measured run: attention
QKV 61.38 s, attention output 23.28 s, dense shared FFN 22.42 s, HC low-rank
36.12 s, PLE projections 2.29 s, PPL `lm_head` 25.86 s and the small head
pieces about 0.68 s gives about **172 s (about 81% of the 212.77 s chunk)**.
The routed expert MoE is 22.32 s (10.5%), the MoE router/quant/group is
3.67 s (1.7%), recurrent and full attention cores are 3.70 s (1.7%), and the
remaining PLE/norm/combine/softmax/embedding/remainder work is about 11.05 s.
