# Qwen4 1,024-token prefill chunk profile

Date: 2026-12-26. One 1,024-token prefill chunk on the phone, section timers
behind `Q4_CHUNK_PROFILE=1` (off by default). No implementation change was
made; this file records numbers only.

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

The 286 s figure in earlier notes is the old 8-turn session baseline; this
measured 1,024-token chunk on the current binary is 212.774 s. The 21.81 s CPU
MoE result is 10.49% of this chunk.

## Sections over the whole chunk (summed over all 40 layers)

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
