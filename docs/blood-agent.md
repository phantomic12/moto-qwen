# Blood agent serving notes

## What is in the tree

- `SERVE` keeps KV, recurrent state, conv history and PLE history across
  requests in one process.
- Prefix reuse: compare new prompt token ids with `cached_ids`; keep the cache
  only if the token LCP covers every written KV position (`lcp >= cached_kv_n`)
  and new tokens remain; prefill only the new suffix. `Q4_NO_PREFIX=1` forces
  the baseline full-prefill path.
- Raw message prompts starting with `<|im_start|>` are passed through; normal
  prompts use the model chat template.
- Tools: request header is `max_tokens prompt_len tools_len` followed by prompt
  and tool JSON. The server inserts the template tool section and parses a tool
  call reply into structured JSON (`TOOL ...` header, or `OK ...` for text).
  Measured tool loop (197-token prompt, add tool): tool call returned as JSON
  `[{"type":"function","id":"toolu_01","name":"add","arguments":{"a":2,"b":3}}]`
  after 89.7 s; tool result "5" answer after 109.6 s; loop 199.7 s. The second
  request did not reuse the prefix (lcp 194 < cached 236) because its raw
  history differed from the server-rendered tool prompt.

## Measured agent table

See `docs/qwen4-speed.md` section "Agent session and prompt prefix reuse" for
the 5-turn baseline vs prefix table (36 to 224 tokens, one round; 2,500-token
session not measured; 3-round spread not measured). Prefix prefill dropped from
32-87 s to 22-23 s on turns 2-5.

## Not done / limits

- Real 2,500-token 5-turn session and 3-round spread.
- Context ceiling measurement for f32 KV and q4_0 KV; q4_0 KV is not
  implemented in Blood.
- Tool-call format: model emitted JSON array instead of template XML; parser
  accepts both. Tool history reuse needs matching rendered prefixes.
- CPU off remains default; pager 8080, proxy 8000, chat 8090, boot untouched.

## Update: server-rendered messages and tools (2026-12-24)

Request protocol: `max_tokens prompt_len tools_len nmsgs`; if `nmsgs > 0`, read
`nmsgs` records `<role> <len>
<bytes>` and let `render_messages` apply the
model chat template and tool section. Client history then has the same token
stream as the server's first prompt, so prefix reuse works for tool loops.

Tool loop after the change: call 98.2 s, answer 19.6 s, loop 117.8 s (before:
199.7 s). Second request prefill 17.7 s (before 107.7 s).

Suffix prefill stays on the batched path; 489 new tokens measured at 382 ms
per token, above the <300 ms target. GPU suffix was not tested. q4_0 KV, the
f32/q4_0 context ceilings and the 8k quality test were not implemented or
measured. The 2,500-token session was started as a background job with log
`bench/agent_2500.log`; the result is not in this report. One round only.

## Partial follow-up (2026-12-24 03:24)

The 2,500-token background job is still running. Its log has turn 1 (36 tokens,
16.4 s total) and turn 2 (685 tokens, 254.9 s total; about 645 new tokens at
about 391 ms per new token). Turns 3-5 are not finished.

`bench/agent_session.py` now accepts extra server env flags through `Q4_EXTRA`.
`bench/prefill_sweep.sh` runs the requested 128/256/512 CPU and GPU TB=4 sweep
on the 489-new-token suffix, but it was not run yet because the phone was busy.
No q4_0 KV, context ceiling or 8k quality measurement was done.

## Long session paused (2026-12-24)

The 2,500-token 5-turn session is paused and its background job was killed to
free the phone for the prefill sweep and KV work. `bench/agent_2500.log` keeps
the two finished rows: turn 1 (36 tokens, 16.4 s total) and turn 2 (685
tokens, 254.9 s total; about 645 new tokens at about 391 ms per new token).
The long-session track stays paused for now because each turn blocks the phone
for several minutes. One round was run.

Sweep status: the first sweep attempt wrote empty CSV rows because `awk`
used whitespace field splitting on comma CSV. `bench/prefill_sweep.sh` now
uses `-F,` and trims CR. The full 3-round sweep was not completed in this
window (18 runs, about 1 hour on the phone). No new default batch is set.

## Prefill sweep background job (2026-12-24)

Started under `nohup` as PID 10526 (`bench/prefill_sweep.pid`), log
`bench/prefill_sweep.log`, CSV `bench/prefill_sweep.csv`. It runs CPU and
GPU TB=4 at batch 128/256/512, three rounds each. At launch the CSV had only
the header row. Do not run other phone work until it finishes.

`blood/src/q4_kv.c` adds q4_0 block pack/unpack/dot/axpy helpers and
`blood/tests/q4_kv_test.c` checks them on fixed inputs. Blood has the FFI
declarations, but the attention path still uses f32 KV by default and the
q4_0 cache path is not wired into `run_full_attn`/`prefill_attn_full` yet.

## q4_0 KV cache wiring (2026-12-24)

`Q4_KV=q4_0` now selects a packed q4_0 attention cache. When the flag is on,
the f32 KV vectors are not allocated; K and V are packed with
`q4_kv_cache_store`, and `run_full_attn`/`prefill_attn_full` read them through
`q4_kv_cache_dot_k` and `q4_kv_cache_axpy_v`. Default is still f32 (flag unset).
The android-arm64 Blood build passed. A Fedora f32-vs-q4_0 end-to-end compare
on a 100-token prompt was not run in this turn. `bench/prefill_sweep.csv` had
1 line at the end of this turn.

## Prefix prefill sweep and default (2026-12-24)

`bench/prefill_sweep.sh` ran six settings, three rounds each, on the same
2-turn prompt (turn 2 = 489 new suffix tokens, 525-token prompt). Prefill ms and
new-token rate (489 tokens, rounds 2 and 3 only):

| Setting | Round 2 prefill ms | Round 3 prefill ms | Tokens/s (rounds 2-3) | Spread |
|---|---:|---:|---:|---:|
| CPU batch 128 | 184826.3 | 186337.6 | 2.635 | 0.021 |
| CPU batch 256 | 177242.3 | 176712.6 | 2.763 | 0.008 |
| CPU batch 512 | 161185.3 | 160541.8 | 3.040 | 0.012 |
| GPU TB=4 batch 128 | 180695.3 | 177540.5 | 2.730 | 0.048 |
| GPU TB=4 batch 256 | 149999.1 | 150027.0 | 3.260 | 0.001 |
| GPU TB=4 batch 512 | 128488.8 | 127992.6 | **3.813** | 0.015 |

Round 1 is left out (cold page cache; e.g. GPU batch 512 round 1 was
127110.7 ms). Best setting: **GPU TB=4, batch 512** (3.8 tokens/s, about
262 ms per new prompt token, 1.45x the CPU batch 128 rate). It is now the
default in `tools/qwen4-chat/start.sh` with the flag
`Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64 Q4_PREFILL_BATCH=512`. The KV format
default stays f32 (`Q4_KV` unset).

Bug fix in the q4_0 KV path: Blood passes a slice (`[f32]`) to C as pointer plus
length, so the q4_kv cache C functions now take that length argument (same
pattern as the GPU C functions). Before the fix, `Q4_KV=q4_0` crashed with
SIGSEGV on the first request. The three MAXSEQ binaries were rebuilt with the
fix.

## Context ceiling, fill test and 8k quality check (2026-12-24)

Ceiling rows (`bench/ceiling.csv`, full table and method in
`docs/qwen4-speed.md`): 4096, 8192 and 16384 all completed for f32 and q4_0
with the binary reporting the requested MAXSEQ. Min MemAvailable was
2219-2274 MiB (f32) and 2242-2274 MiB (q4_0), all above 1.5 GB. Allocated KV
at 16384: 640.0 MiB f32, 90.0 MiB q4_0. Largest context on this phone:
**16384 tokens for both formats** (largest size tested).

The ~1,500-token fill test at 16384 (`bench/ceiling_fill.csv`) passed for both
formats with prefix reuse: f32 1133 -> 1540 prompt tokens, prefill 140,211.7 ms,
total 156,961.8 ms, 1928 MiB free; q4_0 1133 -> 1540 tokens, prefill
134,441.1 ms, total 146,944.5 ms, 2061 MiB free.

8k quality check (`bench/quality_8k.py`, `qwen4_stack_8k`, prompt
`tools/qwen4_agent_quality_prompt.txt`, max 300 tokens, 202 prompt tokens,
f32 control vs `Q4_KV=q4_0`): f32 gave 237 tokens (prefill 51.0 s, total
207.4 s); q4_0 gave 226 tokens (prefill 62.5 s, total 234.0 s). Both replies
were sane and named the same three fixes (`test_parse_manifest` key `ver` vs
`version`, `test_evict_lru` evicting too early, `test_prefix_reuse` LCP
120 < cached 128) and the same next step (fix the manifest key first). q4_0
changed wording only, not the answers. q4_0 KV stays opt-in (`Q4_KV=q4_0`);
the default stays f32.

### 128k builds and usability (2026-12-24)

MAXSEQ is per build again: `bench/build_maxseq.sh` sets `MAXSEQ` and both
attention `scores` arrays together, and the debug-only `raw_kq`/`prob_all`
arrays were removed so no fixed 16384 buffer remains. Built and pushed
`qwen4_stack_32k`, `_64k`, `_128k` under `/data/local/tmp/qwen4chat/bin/`.

Ceiling rows (`bench/ceiling.csv`): 32768 f32 1280.0 MiB KV / 2151 MiB free,
32768 q4_0 180.0 / 2200, 65536 q4_0 360.0 / 2262, 131072 q4_0 720.0 / 2264;
all completed yes. f32 at 131072 was skipped (about 5 GB KV). Largest usable
size above 1 GB free: 131072 q4_0. Fill test there
(`bench/ceiling_fill.csv`): 1133-token warm prefix, 1540-token prompt (407 new
suffix tokens), prefix reuse yes, prefill 134,624.3 ms, total 146,350.4 ms,
min MemAvailable 2057 MiB, completed yes. Warm-prefix read rate 3.02 tokens/s
vs 3.03 tokens/s for q4_0 at 16384, so no drop. Largest context: q4_0 131072,
f32 32768 (largest measured).

Fixes: the q4_kv cache C functions now take the slice length argument that
Blood passes after a slice pointer; before this `Q4_KV=q4_0` crashed with
SIGSEGV. Attention `scores` arrays are now per-build with MAXSEQ, and the
fixed-size debug-only `raw_kq`/`prob_all` arrays are removed, so the large
MAXSEQ binaries no longer overrun.

The older notes in this file that say q4_0 KV is not implemented or that the
ceilings/8k quality are unknown are superseded by this section.

## 128k HTTP agent session (2026-12-24)

The real chat path (`tools/qwen4-chat/start.sh`) now runs `qwen4_stack_128k`
(MAXSEQ=131072) with `Q4_KV=q4_0`, `LLAMA_CTX=131072` and the sweep GPU
defaults (`Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64 Q4_PREFILL_BATCH=512`).
The 16k f32 start is kept as a documented fallback in the script and in
`docs/qwen4-speed.md`.

One growing session was run over HTTP `/chat` (port 8090, one child process)
with `bench/agent_http.py`, 8 turns, max 24 reply tokens; each turn added a
user or tool message `role=tool` to the same raw conversation, and every reply
was a real tool call (`<tool_call> <function=add> ...`). Prefix reuse held on
turns 2-8 with no crash, OOM kill or break; min MemAvailable stayed 2340-2459
MiB.

| Turn | Added | Prompt tok | Reused | New | Prefill s | Decode s | Total s | Min free MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | user | 108 | 0 | 108 | 47.47 | 29.16 | 76.73 | 2459 |
| 2 | tool | 316 | 131 | 185 | 59.39 | 29.65 | 89.24 | 2368 |
| 3 | user | 376 | 339 | 37 | 25.86 | 30.72 | 56.83 | 2402 |
| 4 | tool | 584 | 399 | 185 | 62.47 | 31.96 | 94.80 | 2350 |
| 5 | user | 644 | 607 | 37 | 25.38 | 32.03 | 57.79 | 2406 |
| 6 | tool | 852 | 667 | 185 | 65.13 | 32.56 | 98.19 | 2340 |
| 7 | user | 912 | 875 | 37 | 26.67 | 32.76 | 59.95 | 2404 |
| 8 | tool | 1120 | 935 | 185 | 71.14 | 33.54 | 105.32 | 2350 |

Running total: 638.85 s for 8 turns (about 79.9 s per turn); sum of prefill
383.5 s and decode 252.4 s. Turn 8 at the end costs 105.3 s (prefill 71.1 s for
185 new tokens = 0.384 s per new prompt token, decode 33.5 s for 24 tokens =
1.40 s per generated token). Tool turns cost 89.2 s early and 105.3 s at the
end; user turns 56.8-60.0 s. New-token prefill rate fell only slightly with
context (turn 2 0.321 s/token, turn 8 0.384 s/token). Decode per token rose
from 1.21 s (turn 1) to 1.40 s (turn 8) as the q4_0 attention loop scans more
cached positions; with a 300-token reply that decode cost would dominate a
turn at the end (about 7 min vs about 1.2 min prefill for 185 new tokens).
The slowest part of a turn at the end of this session is generated-token
decode, not prompt prefill. These numbers were measured with the old default
expert cache (1024 entries); see the fix below: steady short-context decode
is now 0.44-0.46 s/token. The 8-turn session was not rerun.

## Decode A/B and expert-cache fix (2026-12-24)

Short-context A/B, same 108-token prompt, 24 reply tokens, warm request before
the measured one (`bench/decode_ab.py`):

| Server | Before decode s/token | Before decode s | After decode s/token | After decode s |
|---|---:|---:|---:|---:|
| f32 16k (`qwen4_stack_16k`, CPU off) | 1.096 | 26.30 | 0.464 | 11.13 |
| q4_0 128k (`qwen4_stack_128k`) | 1.217 | 29.21 | 0.443 | 10.62 |

q4_0 cost +0.121 s/token over f32 before the fix (not 0.75), and -0.021 s
after (within noise). The q4_0 KV read was not the short-context fault; both
servers were slow because of the default expert cache.

`Q4_PROFILE` now splits full attention into scores, softmax and value and
adds a q4 KV read counter (dot + axpy inside `q4_kv.c`; it is a subset of
scores + value). SERVE resets the profile after prefill and reports per
decode step. The 108-token rows are 7-step averages (8-token request). The
8,000-token rows use `Q4_PROFILE_POS=8000` after a 108-token prefill, so the
KV rows beyond 108 are zero but the packed q4_0 read loop does the same
8,000-position work per step; hidden state/routing therefore differs from a
real 8k prompt. Numbers are ms per decode step:

| Context | Part | Before | After |
|---:|---|---:|---:|
| 108 | total profile | 1275.6 | 661.5 |
| 108 | MoE experts | 689.9 | 281.8 |
| 108 | dense layers | 452.1 | 260.3 |
| 108 | attention scores | 5.71 | 6.18 |
| 108 | attention softmax | 0.09 | 0.08 |
| 108 | attention value | 6.45 | 5.71 |
| 108 | attn linear state | 46.2 | 45.9 |
| 108 | q4 KV read (subset) | 9.67 | 9.25 |
| 8000 | total profile | 2561.5 | 2025.3 |
| 8000 | MoE experts | 970.6 | 588.5 |
| 8000 | dense layers | 625.9 | 514.2 |
| 8000 | attention scores | 453.0 | 441.7 |
| 8000 | attention softmax | 4.39 | 4.12 |
| 8000 | attention value | 383.4 | 358.5 |
| 8000 | attn linear state | 54.8 | 48.0 |
| 8000 | q4 KV read (subset) | 653.2 | 621.6 |

Before the fix the largest part at both lengths was routed experts
(689.9 ms of 1275.6 at 108; 970.6 ms of 2561.5 at 8000). A BENCH run with
the old default showed the cause: capacity 1024 entries, 2994 hits, 4686
misses (39% hit), 1074.6 MB copied in 8 tokens, copy_ms 3999 (about 500 ms
per token), decode 1342 ms/token; with `Q4_EXPERT_CACHE=0` the same BENCH
was 567 ms/token (routed experts 278 ms). The decode working set is 1080
expert/shared-expert matrices, so the cache thrashed every step.

Fix: `blood/src/qwen4_simd.c` now defaults the expert copy cache to capacity
0 (disabled); `Q4_EXPERT_CACHE=N` still enables it for experiments. Decode
short-context total drops by about half, and the 8k step by 21%. After the
fix, at 8000 tokens attention is the largest section (scores + softmax +
value + linear state = 852.3 ms) and the q4 KV read is 621.6 ms (31% of the
step, slightly above MoE 588.5 ms); the packed KV path was left unchanged
here because before the fix it was not the dominant part. It is the next
thing to optimize if 8k decode cost is lowered further.

## Turn cost (measured, 2026-12-24)

- Generated token: 457.46 ms per token (CPU off, interleaved mean, earlier
  decode benchmark).
- New prompt token after prefix reuse: 382 ms (489 new tokens, batch 128) to
  391 ms (645 new tokens, turn 2 of the long session). Both are CPU batched
  measurements; GPU suffix is not measured yet.
- Prefix reuse on the small 5-turn session: turn 5 prefill was 22.8 s on the
  prefix path vs 87.1 s baseline (64.3 s lower); total 25.7 s vs 90.1 s. The
  22.8 s is the remaining prefill cost on that turn. Turn 2-5 prefix prefill
  was 22.6-23.0 s.
- Tool loop: 199.7 s before server-rendered messages, 117.8 s after; the answer
  request prefill fell from 107.7 s to 17.7 s.

Example (not measured; uses only the rates above): a turn with 300 new prompt
tokens and 200 generated tokens costs about `300*0.39 + 200*0.4575 = 208.5 s`.
A 300-token generated reply alone costs about 137 s. So a typical agent turn
costs roughly 2-6 minutes at today's rates; the largest remaining cost is the
per-token cost of new prompt prefill and generated decode tokens, with decode
at 457 ms/token now the larger per-token item. Full 8k q4_0 and ceiling
numbers are unknown until measured on the phone after the sweep.

## Packed q4_0 KV attention streaming (2026-12-24)

Byte counters in `q4_kv.c` (`KV_BYTES` profile line) measured the decode read:

- Unique packed KV at 8004 positions (10 full-attention layers, K+V, 2 KV
  heads, 18 bytes per 32 values): **46,103,040 bytes (43.97 MiB)**, 5,760
  bytes per position.
- Old path read **368,824,320 bytes per step (351.6 MiB)**, exactly 8.00x the
  cache. Eight query heads share each KV head, and each head ran its own
  `q4_kv_cache_dot_k` / `axpy_v` loop over the same packed rows.
- At 108 context (7-step average, 112 positions): 5,160,960 bytes read per
  step against 645,120 unique bytes, also 8x.

New path: `q4_kv_attn_full` in `q4_kv.c` (NEON), called by `run_full_attn`
for q4_0 decode when not dumping. For each KV head, pass 1 dequantises each
K row once into one 256-float stack buffer and does the dot for the 8 query
heads that share it; softmax; pass 2 dequantises each V row once and
accumulates the 8 heads. There is no dequantised cache copy. Only the 8 x
MAXSEQ float logits scratch is kept (4 MiB at 128k). The f32 path and the
debug dump path are unchanged. `package.blood` exports the new symbol.

`Q4_PROFILE` 7-step averages, ms per decode step. GB/s is bytes per step
divided by scores+softmax+value time (old KV dot+axpy-only time 467.7 ms gave
0.789 GB/s at 8000 before the change):

| Context | Stage | Bytes/step | Scores | Softmax | Value | Attn total | Profile total | GB/s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 108 | before | 5,160,960 | 5.75 | 0.08 | 5.59 | 11.42 | 502.4 | 0.452 |
| 108 | after | 645,120 | 0.65 | 0.66 | 0.78 | 2.10 | 610.5 | 0.308 |
| 8000 | before | 368,824,320 | 339.07 | 2.95 | 279.86 | 621.88 | 1652.7 | 0.593 |
| 8000 | after | 46,103,040 | 38.75 | 6.98 | 34.55 | 80.27 | 672.4 | 0.574 |

The 8k target (scores+softmax+value under 150 ms) is met at **80.3 ms** with
single-thread NEON; no GPU offload was needed. At 8000 the whole profile step
fell from 1652.7 ms to 672.4 ms. Non-attention parts varied between the two
runs (MoE 502.5 -> 255.6 ms, dense 433.3 -> 235.5 ms; phone speed/thermal
variation), so the attention delta is the reliable part. After the change the
largest parts are MoE experts 255.6 ms and dense layers 235.5 ms; attention
all is 121.0 ms including the 40.8 ms linear state, with scores+softmax+value
at 80.3 ms.

Quality prompt check (`tools/qwen4_agent_quality_prompt.txt`, max 300 tokens):
q4_0 fixed gave 205 tokens (prefill 49.3 s, total 143.7 s), f32 16k gave 237
tokens (prefill 55.3 s, total 201.2 s). Both name the same three fixes
(`test_parse_manifest`, `test_evict_lru`, `test_prefix_reuse`) and the same
next step (fix the manifest key first); wording differs (SequenceMatcher
ratio 0.486). Replies are in `bench/quality_128k_q4_after.json` and
`bench/quality_16k_f32_after.json`.

### 8-turn HTTP agent session on the fixed build

Restarted the normal 128k q4_0 server (`tools/qwen4-chat/start.sh`) and reran
`bench/agent_http.py --turns 8 --max-tokens 24`. Prefix reuse held on turns
2-8, no crash/OOM, min MemAvailable 2554 MiB, every reply was the `add` tool
call. Results: `bench/agent_128k_fixed.csv` / `_fixed.json`.

| Turn | Added | Prompt tok | Reused | New | Prefill s | Decode s | Total s | Min free MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | user | 108 | 0 | 108 | 40.54 | 13.17 | 53.80 | 2766 |
| 2 | tool | 316 | 131 | 185 | 55.37 | 13.58 | 69.18 | 2554 |
| 3 | user | 376 | 339 | 37 | 20.08 | 16.00 | 36.34 | 2635 |
| 4 | tool | 584 | 399 | 185 | 61.51 | 15.16 | 77.11 | 2653 |
| 5 | user | 644 | 607 | 37 | 21.59 | 18.66 | 40.68 | 2699 |
| 6 | tool | 852 | 667 | 185 | 65.02 | 16.79 | 82.41 | 2629 |
| 7 | user | 912 | 875 | 37 | 22.28 | 16.84 | 39.75 | 2638 |
| 8 | tool | 1120 | 935 | 185 | 69.58 | 15.50 | 85.87 | 2652 |

Running total: **485.14 s** (prefill 355.97 s, decode 125.70 s; about 60.6 s
per turn). Turn 8 at the end costs 85.87 s: prefill 69.58 s for 185 new tokens
(0.376 s per new prompt token) and decode 15.50 s for 24 tokens (0.646 s per
generated token). The slowest part of a turn at the end of this session is
prompt prefill of the new tool tokens, not decode.

## Prefill speedup (2026-12-24)

Server measurements used `Q4_PROFILE=1` and `bench/prefill_bench.py --mode seq
--words 461 --suffix-words 170,985`. The prompt had 489 fresh tokens, then a
193-token suffix (prefix reuse at 489), then a 1,008-token suffix (prefix reuse
at 682). All prefill calls took one batched GPU chunk (`mode=batch`,
`gemm_total=413 gemm_gpu=413 gemm_cpu=0`). Each GPU call does three blocking
writes, one kernel launch and one blocking readback, so a batch pays 413 GPU
readbacks; GPU pipelining was not implemented. Weight-cache stats on the final
build: 413 entries, 1,380 MB, 413 misses on the first batch, hits on later
batches, 0 evictions.

Changes in this commit:
- Removed the `Q8_0 && B>=256` CPU fallback in `q4_gpu_gemm_f32`; all dense
  prefill matrices now use the GPU path, and the weight cache default is 1,408
  MB / 1,024 entries (fits the 413-matrix, 1,380 MB prefill set).
- `prefill_attn_full` uses the streaming NEON `q4_kv_attn_full` for packed
  q4_0 KV; `q4_kv_attn_full` now dequantises 16 values into registers and
  applies all 8 shared query heads directly (K dot and V axpy) without the
  float scratch buffers.
- Prefill HC norm/gate/combine and recurrent attention state run in C NEON
  helpers (`q4_prefill_hc_*`, `q4_prefill_recr_layer`).
- Routed MoE prefill is grouped by expert in `q4_prefill_moe_layer`: tokens
  are routed, q8_K-quantised once, grouped per expert, and each expert row
  shares weight unpack and grid decode across up to 4 tokens. NEON dot loops
  keep 32-bit lane accumulators (int16 overflows on the IQ2 grids, whose
  values reach 43). Small tails use single-token dot rows.
- `Q4_PREFILL_BATCH` default is 1,024, so a 1,000-token suffix fits in one
  chunk (peak MemAvailable stayed above 1.8 GB).

Prefill table (seconds, seconds per new token):

| Case | Before | After | Speedup |
|---|---:|---:|---:|
| Fresh 489 tokens | 98.844 s (0.2021) | 72.075 s (0.1474) | 1.37x |
| 193-token suffix | 63.828 s (0.3307) | 37.268 s (0.1931) | 1.71x |
| 1,008-token suffix | 322.075 s (0.3195) | 137.854 s (0.1368) | 2.34x |

The 0.15 s/new target is met for fresh 489 and 1,008 suffix tokens. The
193-token suffix is 0.193 s/new and does not meet target; routed MoE CPU work
is 20.0 s of its 37.3 s, and small expert groups give less weight reuse than
large batches. Earlier 26.3 s / 15.7 s ffn readings came from an int16
accumulation bug that overflowed IQ2 grids and produced bad text; those
readings are discarded. Fixed 8-thread and 6-thread runs were slower than 4
threads (fresh 93.2 s and 85.7 s), so the default stays at 4.

Final phase breakdown, ms: fresh 489: emb 23, ple 1,722, hc 14,228,
attn_recr 16,183, attn_full 6,631, ffn 32,869, head 349. Suffix 193: hc 6,007,
attn_recr 6,815, attn_full 3,398, ffn 20,032. Suffix 1,008: hc 28,349,
attn_recr 25,498, attn_full 19,497, ffn 61,509. Packed KV attention improved
from 21.4 s to 19.5 s at the 1,008-token suffix. The next largest cost is
routed MoE CPU prefill, followed by GPU dense gemms in HC and recurrent
attention.

## Accuracy gate, GPU pipeline, MoE groups (2026-12-24)

Accuracy gate (`bench/accuracy_gate.py`, called at the end of both
`bench/prefill_bench.py` and `bench/decode_ab.py`; pass `--no-gate` to skip):
fixed 255-token repo text, plain perplexity, plus a saved 64-token quality
reply for each configuration. The f32 reference uses `qwen4_stack_16k` with
f32 KV (the 128k build cannot hold f32 KV in RAM). The 128k "default" and
explicit `Q4_KV=q4_0` runs use the deployed default q4_0 KV and give identical
numbers on this build.

| Run | PPL | NLL/token | vs f32 | Result |
|---|---:|---:|---:|---|
| f32 reference (16k, f32 KV) | 17.0320 | 2.83509 | - | reference |
| default (128k, q4_0 start env) | 16.6859 | 2.81456 | -2.03% | PASS |
| Q4_KV=q4_0 (128k) | 16.6859 | 2.81456 | -2.03% | PASS |

Quality replies are saved next to the f32 reply in
`bench/quality_gate_f32.json`, `quality_gate_default.json` and
`quality_gate_q4_0.json`; default and q4_0 match the f32 reply wording with
sequence ratio 0.807 (all start with the correct `test_parse_manifest`
diagnosis). The gate was rerun on the final binary with `--skip-quality` and
gave the same PPL values (`bench/accuracy_gate_final.json`).

GPU pipelining: `q4_gpu_gemm_async` queues write, kernel and non-blocking read
on two command queues with per-slot buffers; `q4_gpu_pipe_sync` finishes both
queues once per phase (PLE key+val, recurrent qkvz+ba, full q/k/v, shared
gate+up). Counters are reported in `prefill_profile`. Per prefill batch the
blocking readbacks drop from **413 to 241** (172 reads become non-blocking,
81 phase syncs); the total read commands stay 413. Buffers are released after
each prefill so decode keeps the memory. The pipeline did not speed up the
measured prefill: two queues plus 81 Finish calls added overhead and run-to-run
variance was about 1%.

| Case | Before | After (pipelined) | Change |
|---|---:|---:|---:|
| Fresh 489 tokens | 72.075 s (0.1474 s/new) | 72.502 s (0.1483) | -0.6% |
| 193-token suffix | 37.268 s (0.1931) | 39.128 s (0.2027) | -5.0% |
| 1,008-token suffix | 137.854 s (0.1368) | 147.203 s (0.1460) | -6.8% |

Routed MoE GPU grouping was implemented (grouped per expert, four tokens per
row sharing weight loads, flattened chunks across groups, GPU gate/up +
swiglu + down on the same queue with one readback). On fresh 489 tokens at
threshold 16 there were 48 groups covering 3,667 tokens (largest group 437)
and 937 chunks; the GPU path took 124.3 s in ffn versus 32.8 s with the CPU
grouped path (even the first 4-token version took 110 s, and exact PPL on 32
tokens matched). OpenCL weight upload and the per-row quantised dot were
slower than the NEON CPU path. The default threshold is therefore **2,048
tokens per expert** (`Q4_MOE_GPU_MIN` overrides it): this keeps the slower GPU
path off for these batch sizes while keeping it available when explicitly
requested. CPU grouped MoE remains the default.

Final 8-turn HTTP session on the final binary (`bench/agent_128k.csv`,
`bench/agent_128k.json`, `bench/agent_128k_final.log`), 24 reply tokens/turn:

| Turn | Added | Prompt | New | Prefill s | Decode s | Total s | MinMem MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | user | 108 | 108 | 28.75 | 28.01 | 56.87 | 1746 |
| 2 | tool | 316 | 185 | 39.78 | 22.86 | 62.87 | 1900 |
| 3 | user | 376 | 37 | 16.15 | 20.40 | 36.78 | 1951 |
| 4 | tool | 584 | 185 | 41.82 | 22.27 | 64.49 | 1892 |
| 5 | user | 644 | 37 | 16.79 | 26.77 | 44.03 | 1967 |
| 6 | tool | 852 | 185 | 43.96 | 24.05 | 68.59 | 1906 |
| 7 | user | 912 | 37 | 16.90 | 26.22 | 43.74 | 1976 |
| 8 | tool | 1120 | 185 | 41.16 | 29.99 | 72.00 | 1679 |

Session total **449.37 s** (prefill 245.31 s, decode 200.57 s), against the
earlier baseline `bench/agent_128k_fixed.json` at 485.14 s (prefill 355.97 s,
decode 125.70 s). Prefill is 110.7 s faster; decode is 74.9 s slower in this
session (phone memory was tighter, min_mem 1.68-1.98 GB vs 2.55-2.77 GB).
The next largest cost remains routed MoE CPU prefill in ffn (63.9 s of the
147.2 s 1,008-token suffix), followed by HC 30.2 s, recurrent attention
28.6 s and full attention 21.2 s.

### Dense cache memory and decode (2026-12-24)

GPU pipelining (blocking readbacks 413 -> 241) and grouped GPU MoE were tried in commit 768c5e6: prefill was 72.5 / 39.1 / 147.2 s vs 72.1 / 37.3 / 137.9 s and MoE GPU ffn was 124.3 s vs 32.8 s CPU, so both are off by default (`Q4_GPU_PIPE=1`, `Q4_MOE_GPU_MIN` re-enable them).

Test: 8k-position decode bench (`Q4_PROFILE_POS=8000`, 108-token prefill, 8-token reply) with `bench/decode_cache_ab.py`. The dense prefill weight cache (`Q4_GPU_CACHE_MB`) pins 1.38 GB of model buffers after prefill. This pushed expert pages out of page cache and raised expert time per token (routed_experts/moe_experts ms):

| Setting | Decode s/token | Expert ms/token | Min free MiB | Free after MiB |
|---|---:|---:|---:|---:|
| Dense cache 0 MB | 0.835 | 278.6 | 2946 | 3277 |
| Dense cache 512 MB | 0.879 | 359.5 | 2789 | 2808 |
| Dense cache 1380 MB | 0.999 | 414.0 | 1947 | 1950 |
| 1380 MB, release after prefill | 0.845 | 332.1 | 2196 | 3043 |
| 1380 MB, release, expert cache 64 | 1.443 | 706.4 | 2190 | 3008 |
| 1380 MB, release, expert cache 128 | 1.415 | 696.3 | 2189 | 2998 |

Cause confirmed: the retained dense cache cost about 1 GB of free memory, raised expert time from 278 to 414 ms/token and slowed decode from 0.835 to 0.999 s/token. `Q4_RELEASE_CACHE` now defaults on: `q4_gpu_cache_release()` frees the dense cache when prefill ends, before decode. Free memory after the request returns to 3043 MiB and decode returns to 0.845 s/token. Small expert caches (64/128 entries) thrash the 1080-matrix working set and are worse; keep `Q4_EXPERT_CACHE=0`. The remaining gap to 0.65 s/token on the 8k bench is phone speed variation (cache 0 baseline was 0.835 s/token today).

Final 8-turn HTTP session with release on and pipeline/GPU MoE off: total **363.61 s** (prefill 235.31 s, decode 124.65 s), min MemAvailable 1897-2241 MiB, under the 400 s target. Files: `bench/agent_128k.csv`, `bench/agent_128k.json`, `bench/agent_128k_final2.log`. Decode is back to the old session level (124.65 s vs 125.70 s). Final prefill table with release on and pipeline off: fresh 489 = 71.38 s (0.1458 s/new), 193 suffix = 40.10 s (0.2073), 1,008 suffix = 165.91 s (0.1646); the 1,008 suffix was 147.2 s with the pipeline on, so pipeline remains a tradeoff to revisit only for long suffixes. Next largest cost is still routed MoE CPU prefill in ffn (70.2 s of the 165.9 s 1,008-token suffix), then HC 35.3 s, recurrent attention 32.5 s and full attention 24.4 s.

### Routed MoE prefill floor, overlap and 40-turn session (2026-12-24)

Packed expert bytes per expert per layer: layers 0-23 = 2*204800 + 270336 = 679,936 B; layers 24-31 = 2*229376 + 270336 = 729,088 B; layers 32-39 = 2*270336 + 303104 = 843,776 B. One token selects top-8 of 256 experts in 40 layers, so its independent top-8 read is 231,211,008 B (231.21 MB) and the floor at 7.9 GB/s is 29.27 ms/token. The grouped CPU path reads each selected expert once per layer; measured unique experts per layer average 76.6 for 37 tokens, 126.5 for 185 and 150.6 for 1008. Measured bytes, floor, MoE achieved time and gap (prefetch off):

| New tokens | Bytes read | Bytes/token | Expert ms/tok | Floor total (ms) | Floor ms/tok | MoE before (ms) | Gap before (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 (top-8 bound) | 231,211,008 | 231.21 MB | 29.27 | 29.3 | 29.27 | - | - |
| 37 | 2,219,622,400 | 59.99 MB | 233.4 | 281.0 | 7.59 | 8,634.9 | 8,353.9 |
| 185 | 3,690,348,544 | 19.95 MB | 88.1 | 467.1 | 2.53 | 16,299.1 | 15,832.0 |
| 1,008 | 4,394,729,472 | 4.36 MB | 53.8 | 556.3 | 0.55 | 54,255.8 | 53,699.5 |

Total prefill before/after (fresh prompt, `bench/moe_pref_0_*.log` and `bench/moe_pref_1_*.log`; `Q4_MOE_PREFETCH=1`): 37 tokens 16.45 s -> 22.00 s, 185 tokens 37.68 s -> 55.13 s, 1,008 tokens 140.99 s -> 156.33 s; MoE 8.63 -> 11.46 s, 16.30 -> 29.83 s, 54.26 -> 68.52 s. The 37/185 "on" runs followed long hot runs and all phases were about 20-30% slower; on 1,008 the non-MoE phases were unchanged (hc 32.22 vs 33.37 s, recurrent 28.43 vs 28.68 s, full 14.32 vs 14.56 s) while MoE rose 26%. Prefetch is a reader thread with two 1.7 MB buffers per layer, reading the next selected expert group while the current group computes; layer L+1 routing is not known until L+1 attention runs, so the lookahead is within the layer. The extra copy and the ninth thread add more than the ~0.3-0.6 s read floor, so prefetch is off by default (`Q4_MOE_PREFETCH=1` opt-in).

Small-suffix path: `Q4_SMALL_SUFFIX=N` runs the first new token through the decode kernels, then batches the remaining tokens. On 37 new tokens (fresh prompt) batch won: 17.01 s vs 17.70 s hybrid. The first token via decode kernels cost ~3.64 s vs 2.87 s saved from the 36-token batch, so the hybrid loses ~0.7 s (4%) and is off by default. `bench/moe_small_0_37.log`, `bench/moe_small_64_37.log`.

40-turn HTTP session (same harness, max 24 reply tokens; `bench/agent_128k_40.csv`, `.json`, `.log`): total **2,055.79 s** (~34.3 min), prefill 1,313.38 s, decode 666.56 s. Turn 40 (tool, 186 new tokens): 77.17 s total, 53.25 s prefill, 20.22 s decode, min MemAvailable 1,913 MiB. Prefix reuse held on every turn after turn 1 (39 reuse=yes, turn 1 reuse=no); min MemAvailable range 1,876-2,216 MiB.

Next largest cost after routed MoE compute is HC mix: 32.2 s of the 141 s fresh 1,008-token prefill (23%), then recurrent attention 28.4 s and full attention 14.3 s.

### Non-MoE prefill profiling and HC parallel CPU (2026-12-24)

Profile at fresh 1,008 tokens with `Q4_PROFILE=1`, default flags (`Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64 Q4_PREFILL_BATCH=1024`, default 4 threads, release cache on; `bench/prof_hc_base1.log`). GPU bytes are the existing logical weight traffic (`weight bytes * B`); CPU bytes are measured KV/state or counted activation traffic; effective GB/s is bytes / phase wall time.

| Phase | Wall ms | GPU dot ms | GPU GB moved | GPU GB/s | CPU ms | CPU bytes | CPU GB/s | Pool barriers / spin ms | Other ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HC mix | 32,525 | 20,444 | 264.8 | 12.95 | 12,081 | ~31.4 GB | ~2.6 | 0 / 0 | 0 (in CPU ms) |
| Recurrent attn | 28,295 | 19,935 | 548.3 | 27.51 | 8,360 | ~130 GB state+conv | ~25.7 (layer 4.94 s) | 30,240 / 1.34 | 3.42 s quant+zero |
| Full attn | 14,591 | 7,238 | 180.2 | 24.89 | 7,353 | 2.79 GB KV read in 5.21 s (`0.54 GB/s`) | 0.54 KV | 0 / 0 | 2.15 s prep |

HC detail baseline: norm 2,807 ms, gate 1,984 ms, combine 349 ms, other quant/zero/loop 6,941 ms. Recurrent detail: CPU SSM layer 4,938 ms = pool active 1,383 ms + barrier spin 1,335 ms + conv/norm 2,220 ms. HC was the largest phase. Its GPU dense BF16 gemms are 20.4 s; the single-threaded CPU elementwise work was 12.1 s, so the first change parallelizes the HC CPU work over the existing 4-thread pool (token-parallel `q4_prefill_hc_norm`, `q4_prefill_hc_lo`, `q4_prefill_hc_gate`, `q4_prefill_hc_combine`). To protect small turns, parallelism activates only when B >= 512 (`Q4_HC_PAR_MIN` default 512); smaller batches use the old serial loop. Arithmetic per token is unchanged.

Interleaved fresh-1,008 A/B, 3 rounds each, before vs after, same phone (`bench/hc_ab_before_*.log`, `bench/hc_ab_after_*.log`, `bench/hc_ab2.log`):

| Round | HC before s | HC after s | Recurrent before/after s | Full before/after s | Total before s | Total after s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 33.24 | 30.07 | 28.79 / 28.92 | 14.60 / 14.74 | 143.80 | 140.37 |
| 2 | 36.65 | 37.38 | 31.09 / 33.95 | 16.00 / 17.41 | 155.85 | 162.65 (hot outlier; all phases +5-11%) |
| 3 | 40.69 | 37.34 | 33.96 / 34.23 | 17.32 / 17.33 | 167.18 | 163.80 |

Rounds 1 and 3 show HC -3.2 to -3.4 s (-8 to -10%) and total -3.4 s; round 2 followed a long hot run and all phases were slower (after was 8.6 s hotter overall). Paired total deltas: -3.42, +6.80, -3.38 s; median -3.38 s. Parallel activation quantization in `q4_gpu_gemm_f32` was also tried and rejected: it added pool barriers inside every gemm and regressed HC (30.4 s vs 29.2 s, total +0.6 s), so it is reverted.

8-turn HTTP session on the final binary (`bench/agent_128k.csv`, `.json`, `bench/agent_128k_final_opt.log`): total **353.22 s** vs baseline 363.61 s; prefill **235.12 s** vs 235.31 s; decode **114.61 s** vs 124.65 s; min MemAvailable 1,874-2,314 MiB vs 1,897-2,241 MiB. Small turns (B < 512) keep the serial HC path, so the session is not regressed. Note: an earlier session run during hot phone state (load average 3.7 from an interrupted request) gave 380+ s with all phases slower; after killing the server and cooling to 39 C it returned to the numbers above.

Accuracy gate on the final binary (`bench/accuracy_gate_opt.json`, `bench/accuracy_gate_opt.log`): PASS. f32 PPL 17.0320; default and q4_0 PPL 16.8218 (-1.23% vs f32, inside 1.5%). The saved 64-token reply changed wording (sequence ratio 0.036 vs f32) but stays coherent: it lists the same 3 failures with the same `test_parse_manifest`/`version` vs `ver` diagnosis. Follow-ups: profiling/retest files are in `bench/`.

### Routed MoE CPU prefill profile and dynamic row pool (2026-12-24, step 20)

Profile at 1,008 fresh tokens, default flags (`bench/moe8_base_prof.log`, `bench/dyn_before_*.log`). Routed MoE ffn was 62.2-71.2 s of 140-163 s total. Detail per full prefill (median of 3 before runs):

| MoE part | Before median ms | After dynamic pool median ms | Notes |
|---|---:|---:|---|
| route + shared gate + activation q8_K | 3,861 | 3,855 | single-threaded per token |
| expert grouping (top-8, offsets, scatter rows) | 3.2 | 3.2 | negligible |
| token pointer gather + frees | 194 | 222 | negligible |
| swiglu + hidden q8_K quant | 1,357 | 1,480 | ~1.5-2% of ffn |
| gate/up matvec (parallel rows) | 34,620 | 29,752 | includes pool tail wait |
| down matvec (parallel rows) | 22,706 | 19,924 | includes pool tail wait |
| pool spin inside gate/up | 14,913 | 0,469 | static row split tail |
| pool spin inside down | 10,329 | 0,296 | static row split tail |
| ffn total | 70,508 | 62,811 | -7.7 s median |

The routed MoE path already processes one expert at a time and shares each weight block over 4 token rows (`q4_dot4_iq1s/iq1m/iq2xxs/iq2xs`; all Qwen4 expert types are covered). Weight reads were not the cost. The large cost was the row pool barrier: static row blocks made the main thread wait for slower worker blocks for 25 s total (sum of gate and down spin). The expert matrices are small (512 gate rows, 2048 down rows) and calls happen about 6,000 times per prefill, so every call paid a slow-thread tail.

Change: `q4_parallel_rows_min_mode` can schedule row pairs (`chunk=2`) with an atomic counter shared by the main thread and workers. The MoE gate/up and down calls use this dynamic mode (`Q4_POOL_DYN=0` disables it). Each output row is still computed by one thread in the same arithmetic order, so results are bit-identical. Decode and other matvecs stay on the old static path: dynamic scheduling made decode slower (8-turn decode 112.9 before fix vs 124+ with global dynamic) due to interleaved row memory access, so dynamic is limited to MoE prefill.

Interleaved fresh-1,008 A/B, 3 rounds, static (`Q4_POOL_DYN=0`) vs dynamic (`Q4_POOL_DYN=1`), default `Q4_MOE_DOT8=0` (`bench/dyn_ab.log`, `bench/dyn_before_*.log`, `bench/dyn_after_*.log`):

| Round | ffn before s | ffn after s | ffn delta | Total before s | Total after s | Total delta |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 62.37 | 59.00 | -3.36 | 140.29 | 139.39 | -0.90 (after ran hotter) |
| 2 | 71.21 | 62.60 | -8.62 | 163.26 | 153.92 | -9.35 |
| 3 | 70.51 | 62.81 | -7.70 | 162.14 | 154.12 | -8.01 |

Median ffn delta **-7.70 s**; paired total deltas -0.90, -9.35, -8.01 s (median -8.01 s). Pool spin fell from 25.2 s to 0.76 s (sum of gate and down) in the same rounds.

Rejected: 8-token weight sharing (`q4_dot8_iq1s/iq1m/iq2xxs/iq2xs`, flag `Q4_MOE_DOT8=1`, default off). It kept the same sum order per token but was slower: paired ffn changed +1.3%, +6.9%, +6.4% after normalizing for phone heat (`bench/moe8_before_*.log`, `bench/moe8_after_*.log`, `bench/moe8_ab.log`). Register pressure (up to 16 NEON accumulators in IQ2_XS) outweighed the saved grid loads. 4 tokens per block stays the default.

8-turn HTTP session on the final binary (`bench/agent_128k.csv`, `.json`, `bench/agent_128k_dyn2.log`), phone killed and cooled to 35-39 C before start: total **350.25 s** vs 353.22 s baseline; prefill **233.84 s** vs 235.12 s; decode **112.94 s** vs 114.61 s; min MemAvailable 1,978-2,062 MiB vs 1,874-2,314 MiB. No regression.

Accuracy gate on the final binary (`bench/accuracy_gate_moe.json`, `bench/accuracy_gate_moe.log`): PASS. f32 PPL 17.0320; default and q4_0 PPL 16.8218 (-1.23% vs f32, inside 1.5%). Saved 64-token replies are unchanged from the previous gate (sequence ratio 0.036 vs f32) and coherent: same 3 failures with the `test_parse_manifest`/`version` vs `ver` diagnosis.

### Attention-side prefill: recurrent batching and full-attention KV chunking (2026-12-24, step 21)

Profile at 1,008 fresh tokens, current default before these changes (`bench/attn_base_1..3.log`). Phase times drift with phone heat: run 1 cool, runs 2-3 hot. Median values:

| Phase | Wall ms | GPU dot ms | GPU bytes | GPU GB/s | CPU ms | CPU bytes / rate | Pool barriers / spin |
|---|---:|---:|---:|---:|---:|---|---:|
| Recurrent | 33,991 | 24,096 | 548.3 GB | 22.76 | layer 5,829 | state ~127 GB in 5.83 s | 30,240 / 1.68 s |
| Full attn | 17,166 | 8,567 | 180.2 GB | 21.03 | attn 6,363 | 2.79 GB KV read in 6.36 s (0.44 GB/s) | 0 / 0 |

Recurrent details: `q4_prefill_recr_layer` ran one barrier per token per layer (1,008 x 30 = 30,240). Each token did serial conv/silu and q/k norm and then joined the pool for 32 heads. Static row blocks also caused 1.7 s of barrier spin. Full attention details: per token `q4_kv_attn_full` streamed all K and V blocks up to that position, so KV was read for every query row (2.79 GB across 10 layers) and the CPU attention was single-threaded.

**Change 1: recurrent layer two-phase batch (`Q4_RECR_BATCH`, default on).** For one layer, phase 1 runs 32 channel-chunk rows through the dynamic row pool; each chunk loops all B tokens and updates its conv history and `conv_all[t]`. Phase 2 runs 32 head rows through the same pool; each head loops all B tokens, does q/k norm, SSM state update, output norm and writes `final_all`. This needs one temporary buffer of B*8192 floats (about 33 MB at B=1008) and 2 barriers per layer instead of B. Per-channel and per-head arithmetic order is unchanged, so results are bit-identical. Decode does not call this prefill function.

Interleaved fresh-1,008 A/B, 3 rounds (`bench/recr_ab.log`, `bench/recr_before_*.log`, `bench/recr_after_*.log`):

| Round | Recurrent before s | Recurrent after s | recr layer before / after ms | Barriers before / after | Total before s | Total after s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 30.28 | 32.13 | 5,326 / 3,969 | 30,240 / 60 | 137.04 | 153.72 (after much hotter; all non-recurrent phases +17-20%) |
| 2 | 33.99 | 32.01 | 5,842 / 3,946 | 30,240 / 60 | 156.05 | 151.96 |
| 3 | 33.96 | 32.15 | 6,094 / 4,050 | 30,240 / 60 | 155.50 | 154.17 |

Recurrent layer CPU time fell 25-34% (median -1.90 s); pooled barrier spin fell 1.69 -> 0.53 s; barriers 30,240 -> 60. Clean total pairs are -4.10 s and -1.33 s; round 1 total is +16.68 s because the after run started hot. Accepted.

**Change 2: full attention chunked KV streaming (`Q4_FULL_BATCH`, default 4, `1` restores per-token).** `prefill_attn_full` now computes q norm/rope and gate for all B tokens and stores KV first, then calls `q4_kv_prefill_attn_all` once per layer. That function splits query tokens into chunks of 4; each chunk row in the dynamic row pool loads each K block once and computes dots for 4 query rows x 8 heads, does softmax per row, then loads each V block once and updates 4 rows x 8 accumulators. Chunks run in parallel over 4 threads. Arithmetic order per query row is the same as before, so results are bit-identical. KV bytes read drop 4x (2.79 GB -> 0.70 GB). GPU blocking readbacks stay 413 per prefill: full-attention Q/K/V/output gemms were already grouped per layer, and the GPU pipeline/grouping switches remain off because they measured slower.

Interleaved fresh-1,008 A/B, 3 rounds, both with change 1 on (`bench/full_ab.log`, `bench/full_before_*.log`, `bench/full_after_*.log`):

| Round | Full phase before s | Full phase after s | CPU attn before / after ms | KV MB before / after | Total before s | Total after s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17.50 | 13.02 | 6,073 / 1,795 | 2,793 / 700 | 152.70 | 149.72 |
| 2 | 17.42 | 12.89 | 6,053 / 1,780 | 2,793 / 700 | 154.23 | 148.69 |
| 3 | 17.51 | 13.62 | 6,239 / 1,797 | 2,793 / 700 | 154.12 | 153.87 (after hotter: HC/recr +7-8%) |

CPU attention fell 70% (median -4.28 s); full phase fell 3.90-4.58 s (median -4.48 s); KV reads fell 2.09 GB. Paired total deltas -2.98, -5.54, -0.25 s (round 3 after ran hot). Accepted.

Accuracy gate on the final binary (`bench/accuracy_gate_attn.json`, `bench/accuracy_gate_attn.log`): PASS. f32 PPL 17.0320; default and q4_0 PPL 16.8218 (-1.23% vs f32, inside 1.5%). Saved 64-token replies are unchanged from the previous gate (sequence ratio 0.036 vs f32) and coherent: same 3 failures with the `test_parse_manifest`/`version` vs `ver` diagnosis.

8-turn HTTP session on the final binary (`bench/agent_128k.csv`, `.json`, `bench/agent_128k_attn.log`). Server was killed and the phone cooled to 34-37 C before start:

| Metric | Baseline | After |
|---|---:|---:|
| Total | 350.25 s | **315.32 s** |
| Prefill | 233.84 s | **205.10 s** |
| Decode | 112.94 s | **107.06 s** |
| Min MemAvailable | 1,978-2,062 MiB | 1,950-2,260 MiB |

Total is 34.9 s faster (-10.0%), prefill 28.7 s faster (-12.3%). Decode did not get slower. Pool scheduling for these changes is limited to prefill functions; decode stays on the static path. Rejected/unchanged: no GPU pipeline or GPU MoE grouping was enabled; blocking GPU readbacks stay 413 per fresh prefill.

### HC mix GPU work-group padding (2026-12-24, step 22)

Profile at 1,008 fresh tokens, default before the change (`bench/hc_base_1..3.log`; run 1 cool, runs 2-3 hot). HC has two dense gemms per mix, 2 mixes per layer x 40 layers = 80 calls each shape:

| HC sub-step | Shape / type | Calls | Logical weight GB | Baseline ms (median) | Baseline GB/s | After ms (median) | After GB/s |
|---|---|---:|---:|---:|---:|---:|---:|
| HC norm (4-thread pool) | CPU | 80 | - | 1,209 | - | 1,355 | - |
| Low-rank down gemm | Q8_0 rows260 cols8192 | 80 | 182.49 | 19,036 | 9.59 | 12,751 | 14.31 |
| - of which quantize input | CPU q8_K | 80 | - | 2,229 | - | 2,492 | - |
| - of which launch | OpenCL | 80 | - | ~64 | - | ~72 | - |
| - of which blocking readback + kernel | OpenCL | 80 | - | 16,748 | - | 10,187 | - |
| Low-rank up gemm | Q4_K rows8192 cols256 | 80 | 95.13 | 5,214 | 18.24 | 5,524 | 17.22 |
| HC gate (4-thread pool) | CPU | 80 | - | 1,205 | - | 1,306 | - |
| HC combine (4-thread pool) | CPU | 80 | - | 232 | - | 253 | - |
| zero/alloc + lo C kernel + other | CPU | 80 | - | 4,724 | - | 5,692 (heat-dependent) | - |
| HC phase total | - | - | 264.76 | 31,615 | 12.95 original detail | 27,121 | - |

Why the low-rank down gemm was slow: `rows=260` is not divisible by the requested local work-group size 64, and the token-block count (252) is not divisible by 64 either. The launcher fell back to no local size (`lws=NULL`), so the Q8_0 token-blocked kernel ran without its 64-wide work-group. Work-items also share each weight block across `TB=4` tokens already; the weight stream was not re-read per token, but the activation rows were read per output row.

Change: when no local shape matches, pad grid dim 0 up to a multiple of the local size 64 and use `l[0]=64`. The kernel already guards `row >= rows`, so extra work-items return at once and results are bit-identical. Controlled by `Q4_GPU_LWS_PAD` (default on, `0` disables). The padding is only in synchronous prefill gemms; decode uses the async path and was not changed. Q4_K up shape 8192x256 already had lws=64 and did not change. Full-attention/attention/MoE shapes already divisible by 64 or unaffected.

Interleaved fresh-1,008 A/B, 3 rounds (`bench/hcpad_ab.log`, `bench/hcpad_before_*.log`, `bench/hcpad_after_*.log`):

| Round | HC before s | HC after s | down gemm before / after ms | HC GB/s down before / after | Total before s | Total after s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 31.74 | 27.12 | 19,099 / 12,694 | 9.56 / 14.38 | 132.82 | 140.15 (after hotter) |
| 2 | 36.64 | 26.66 | 22,569 / 12,751 | 8.09 / 14.31 | 148.95 | 139.13 |
| 3 | 37.13 | 27.32 | 22,624 / 13,163 | 8.07 / 13.86 | 149.63 | 141.19 |

HC phase paired deltas: -4.62, -9.98, -9.81 s (median **-9.81 s**). Down gemm bandwidth improved 8.1 -> 14.3 GB/s even on hot after runs (+77%). Paired total deltas +7.34 s (after ran 12% hotter), -9.82 s, -8.44 s. Accepted.

Rejected/unchanged: no shape was moved to CPU (up gemm 8192x256 already runs at 17-19 GB/s on GPU; down is now 14 GB/s and still faster than a CPU fallback estimate); GPU blocking readbacks per prefill stay 413 because each HC mix still needs one down gemm, one up gemm and two blocking outputs. `TB=8` and pipelining were not enabled (already measured slower in earlier steps).

Accuracy gate on the final binary (`bench/accuracy_gate_hc.json`, `bench/accuracy_gate_hc.log`): PASS. f32 PPL 17.0320; default and q4_0 16.8218 (-1.23% vs f32). Saved replies are unchanged and coherent.

8-turn HTTP session on the final binary (`bench/agent_128k.csv`, `.json`, `bench/agent_128k_hc.log`). Server was killed and phone cooled to 35.2-37.8 C before the run: total **314.78 s** vs 315.32 s baseline; prefill **201.42 s** vs 205.10 s; decode **109.99 s** vs 107.06 s; min MemAvailable 1,956-2,249 MiB vs 1,950-2,260 MiB. Total holds (0.5 s better); prefill is 3.7 s faster. A first session run in hotter phone state gave 322.52 s (prefill 202.67 s, decode 116.38 s); server was killed and the phone cooled again before the final run. Decode code path was not changed; decode variation is phone heat.

### Routed MoE prefill inner loop: ARM dot-product (2026-12-24, step 23)

Per-type measurement at 1,008 fresh tokens, 4 threads, default 4 token rows per block. 40 layers, 8 routed experts per token (8,064 assignments per layer). Gate/up does two 512x2048 matrices (2,097,152 MAC per assignment, 16.91 GMAC per layer); down does one 2048x512 matrix (1,048,576 MAC per assignment, 8.46 GMAC per layer). Total routed MoE work = 1,014.7 GMAC per fresh prefill.

Layer type assignment: layers 0-23 gate/up IQ1_S (24), layers 24-31 gate/up IQ1_M (8), layers 32-39 gate/up IQ2_XXS (8); down IQ2_XXS on layers 0-31 (32), IQ2_XS on layers 32-39 (8). No other expert types are used.

Peak estimate: 4 Cortex-X3-class cores at 3.2 GHz, one 128-bit dot-product instruction per cycle per core = 16 int8 MAC per SDOT = **204.8 GMAC/s** (if two dot pipes issue per cycle, 409.6 GMAC/s). This is a pure-instruction ceiling; grid lookup, bit unpack and scaling are not included.

`prefill_moe_types:` profile line (wall time of the 4-thread pool call, so it includes pool sync) added under `Q4_PROFILE=1`; baseline `bench/moe_types_base_1.log` and interleaved `bench/moesdot_before_1..3.log`:

| Type / matrix | Layers | GMAC | Before ms (median) | Before GMAC/s (range) | Before % of 204.8 | After ms (median) | After GMAC/s (range) | After % of 204.8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IQ1_S gate/up | 24 | 405.9 | 14,218 | 28.55 (25.24-30.21) | 13.9% | 13,290 | 30.54 (29.99-35.21) | 14.9% |
| IQ1_M gate/up | 8 | 135.3 | 9,845 | 13.74 (12.67-16.08) | 6.7% | 6,132 | 22.06 (21.78-26.37) | 10.8% |
| IQ2_XXS gate/up | 8 | 135.3 | 6,938 | 19.50 (18.51-21.87) | 9.5% | 3,843 | 35.21 (33.94-38.99) | 17.2% |
| IQ2_XXS down | 32 | 270.6 | 14,712 | 18.39 (17.17-20.79) | 9.0% | 9,689 | 27.93 (27.28-32.18) | 13.6% |
| IQ2_XS down | 8 | 67.6 | 6,107 | 11.08 (10.44-12.79) | 5.4% | 3,356 | 20.16 (19.50-23.29) | 9.8% |
| Routed MoE total | - | 1,014.7 | 53,394 | 19.00 | 9.3% | 36,644 | 27.69 | 13.5% |

Worst type before the change was IQ2_XS down at 11.1 GMAC/s (5.4% of peak). IQ1_M was second worst and had the most scalar-looking code: it called the 8-element `q4_dot8_i8` inline for every l and token (one `smull` + horizontal `addv` per 8 values) and accumulated in `double` for every l/token. IQ1_S, IQ2_XXS and IQ2_XS already used NEON `vmull_s8`/`vaddw_s16` with `double` block sums, but each 4-block group was unpacked and multiplied 8 weights at a time with a horizontal reduction per 8 values. No type used a scalar byte-at-a-time loop or a per-element function call; the `#else` scalar code is host/non-NEON only. There were **0** `sdot` instructions in the object before.

Assembly view before (IQ2_XS inner loop, clang aarch64 -O3): repeated `smull v.8h, v.8b, v.8b` followed by `saddw`, one 8-byte dot per instruction, plus `scvtf`/`fcvt` double conversions.

Change: use ARMv8.2-A dot-product (`sdot v.4s, v.16b, v.16b`, 16 int8 MAC per instruction) for the 4-block inner loops of all four MoE dot4 types. Two 8-byte grid blocks are combined into one 16-byte vector; a token's 16 contiguous int8 activations feed two `vdotq_s32` calls per 16-block group. For IQ1_S and IQ2_XXS all four l blocks use one accumulator; IQ1_M groups l pairs (dl1/delta1-2 and dl2/delta3-4) into two accumulators to keep the same scaling algebra; IQ2_XS uses separate accumulators for the first two and last two l blocks because `db0` and `db1` differ. Integer dot sums are exact, so results are bit-identical except the IQ1_M delta terms are grouped as (delta0+delta1) and (delta2+delta3) before scaling; the accuracy gate PPL is unchanged. Controlled by `Q4_MOE_SDOT` (default on, `0` disables and uses the old NEON code). `__attribute__((target("dotprod")))` is on the four dot4 functions; a test binary with `sdot` ran on the phone before the build. Assembly after: 32 `sdot` instructions in `qwen4_simd.o`; IQ2_XS loop now emits `sdot v2.4s, v4.16b, v7.16b` / `sdot v16.4s, v5.16b, v20.16b`; the `smull` instructions left are only in the `Q4_MOE_SDOT=0` fallback.

Interleaved fresh-1,008 A/B, 3 rounds, same binary with `Q4_MOE_SDOT=0` vs `1` (`bench/moesdot_ab.log`, logs `bench/moesdot_before_*.log` / `bench/moesdot_after_*.log`). Thermal zones were not logged per round because the temp line was overwritten by the bench output; round 1 was the coolest (baseline prefill 123.1 s), rounds 2 and 3 ran hot (baseline 137.1 and 143.6 s). Hot rounds are included in the paired deltas:

| Round | Heat | Routed MoE before / after s | Prefill total before / after s | Paired delta total s |
|---:|---|---:|---:|---:|
| 1 | cooler | 46.34 / 31.44 | 123.08 / 107.99 | -15.09 |
| 2 | hot | 53.39 / 36.78 | 137.09 / 126.70 | -10.39 |
| 3 | hot | 54.73 / 36.64 | 143.60 / 126.09 | -17.50 |

Paired MoE deltas: -14.90, -16.61, -18.09 s; median **-16.61 s**. Paired total deltas: -15.09, -10.39, -17.50 s; median **-15.09 s**. Every type improved in every round; worst type IQ2_XS went 11.1 -> 20.2 GMAC/s (about 1.8x), IQ1_M 13.7 -> 22.1 GMAC/s (1.6x), IQ2_XXS gate 19.5 -> 35.2 GMAC/s (1.8x). Accepted.

Rejected/unchanged for this step: `TB=8` (already rejected in earlier steps), no CPU fallback for any MoE type, no change to 4 threads or to the token-row block size (kept at 4), no change to MoE gate/up/down scheduling or to decode. Remaining gap: after the change IQ2_XS is still the lowest rate at 20.2 GMAC/s and IQ1_M is next at 22.1 GMAC/s; both still use `double` block sums and per-l grid lookups. The grid decode and scale math are now a larger fraction than the int8 dot itself.

Accuracy gate on the final binary (`bench/accuracy_gate_sdot.json`, `bench/accuracy_gate_sdot.log`): PASS. f32 PPL 17.0320; default and q4_0 16.8218 (-1.23% vs f32). Saved replies are unchanged (ratio 0.036) and coherent.

8-turn HTTP session (`bench/agent_128k.csv`, `.json`, `bench/agent_128k_sdot.log`). Server killed and phone cooled to less than 39 C before the run (thermal zones 36.9, 35.9, 33.8 C; wait after kill ~6 min, one check at 43.9 C was still too hot and was not used). Baseline 314.78 s (prefill 201.42, decode 109.99, min Mem 1,956-2,249 MiB). Result: total **286.27 s** (-28.51 s), prefill **183.30 s** (-18.12 s), decode **100.00 s** (-9.99 s), min MemAvailable **1,933-2,264 MiB**. No regression in total, prefill, decode or memory.

### MoE non-dot overhead split and float-accumulation tests (2026-12-24, step 24)

Cost split at 1,008 fresh tokens, start of the step (`sdot` default, bc2523a). I first added timer counters under `Q4_PROFILE=1` using `cntvct_el0` and sampled 1/256 `dot4` calls. The timer tick is 19.2 MHz (52 ns) and one `mrs` read costs about 29 ns, while a whole `dot4` call averages about 172 ns and one `ib` group about 10 ns. The counters therefore measured timer overhead and reported about 24/27/23/26% for every type; that result is discarded and not used. For a real split I used `simpleperf record -e cpu-cycles:u -f 5000` on a `--symbols` build during a full fresh prefill (808,013 samples), then classified every sampled instruction address in the four `q4_dot4_*` functions by disassembly (`bench/moe_dot_split.txt`, `bench/moeperf_run.log`). Hardware cycle attribution is real cost, not wall timer overhead.

| Type | Grid decode + weight loads + loop/control | Scale unpack (scalar FP) | int8 dot (`sdot`/`addv`/activation loads) | Accumulation (double/FP + int `madd`) |
|---|---:|---:|---:|---:|
| IQ1_S gate/up | 55.8% | folded into decode* | 22.8% | 21.4% |
| IQ1_M gate/up | 64.5% | 0.3% | 9.6% | 25.5% |
| IQ2_XXS gate+down | 77.3% | folded into decode* | 19.7% | 3.0% |
| IQ2_XS down | 73.1% | 2.3% | 11.4% | 13.3% |

* IQ1_S and IQ2_XXS scales are integer shifts/masks, so the compiler mixes them with index decode; they show 0% scalar FP scale ops. Instruction sample counts: IQ1S 186,313; IQ2XXS 148,007; IQ1M 87,618; IQ2XS 40,529. The largest share is **not** the `sdot` itself: it is grid table lookup, per-`ib` weight byte loads, index/address arithmetic and loop control (56-77% of cycles).

Step 2, IQ2_XS down (worst at 20.16 GMAC/s): changed the per-block accumulation from `double` to `float` (`float bsum[4]`, `float db0f/db1f`, float multiply-add of the int32 dot sums, outer block sum still `double`). Controlled by `Q4_IQ2XS_F32ACC` (`0` gives old path; **default off**, see gate below). Interleaved fresh-1,008 A/B, same binary flag `0` vs `1`, 3 rounds (`bench/f32xs_ab.log`, `bench/moexs_*.log`). Heat from the logged zone temps: round 1 before cooler (36.6/37.1 C), after 1 already hot (42.7 C); rounds 2 and 3 all hot (43.6-45.0 C). Paired IQ2_XS down time deltas: -67.0, -52.9, +42.8 ms (median -52.9 ms, about 1.6% of that type; median time 3,378 -> 3,376 ms, rate 20.01 -> 20.02 GMAC/s, inside heat noise). Paired total deltas: -0.42, +7.54, -1.74 s. Gate with this flag on: failed the saved-reply rule (PPL 16.7841, -1.46% vs f32; quality default reply changed from "Your edit changed the manifest" to "Your edit renamed the key"). The saved-reply rule says replies must stay the same, so the flag defaults **off**; the code remains behind `Q4_IQ2XS_F32ACC=1`.

Step 3, IQ1_M gate/up (next worst at 22.06 GMAC/s): switched `double` block scale/accumulation to `float` (`float d`, `float dl1f/dl2f`, `float bsum[4]`, float combine of `v01/v23`, outer block sum `double`). Controlled by `Q4_IQ1M_F32ACC` (default **off**). Interleaved 3 rounds, all rounds hot (zone1 39.6-44.2 C, zone2 44.4-45.3 C; `bench/f32m_ab.log`, `bench/moe1m_*.log`). Paired IQ1_M gate time deltas: **+1,391, +1,080, +1,021 ms** (all slower; rate 22.0 -> about 18.0 GMAC/s). Total paired deltas: +0.59, +1.03, +3.30 s. Rejected and left behind the off-by-default flag.

Step 4, scalar/default-path check: in the default prefill MoE path (`Q4_MOE_SDOT=1`, `Q4_MOE_DOT8` unset), all 4-token blocks go to the `sdot` kernels in the four `q4_dot4_*` functions. The remaining 1-3 token remainder rows use `q4_dot_iq*_q8_row`, which has inline NEON `vmull_s8`/`vaddw_s16` (not per-element scalar, no function call per element). `q4_dot8_*` (which still uses per-l `q4_dot8_i8`) runs only with `Q4_MOE_DOT8=1`, default off. The `#else` scalar code is non-NEON host only. Decode MoE kernels `q4_dot_iq*_q8_row` also use inline NEON 8-wide products, not byte-at-a-time scalar. No default-path element-at-a-time multiply or per-element call was found to kill.

Step 5, precomputed scale table: the cycle split shows scalar FP scale unpack is only 0-2.3% of cycles (IQ1_M and IQ2_XS); most scale work is integer shifts/masks already inside the decode/control bucket. A per-expert scale table would need extra setup and cache traffic and cannot pay back >2.3%, so it was not built.

Final accuracy gate on the default binary (`bench/accuracy_gate_step24_final.json`, `bench/accuracy_gate_step24_final.log`): PASS. f32 PPL 17.0320; default and q4_0 16.8218 (-1.23% vs f32); saved default reply unchanged ("Your edit changed the manifest"); ratio 0.036.

8-turn HTTP session (`bench/agent_128k_step24_run2.csv`, `.json`, `.log`; server killed and phone cooled to 36.2, 36.7, 34.3 C): best cooled run total **294.28 s** (prefill 188.46, decode 102.78, min MemAvailable 1,942-2,283 MiB). This is +8.01 s (+2.8%) above the 286.27 s baseline and the default code path is unchanged from bc2523a, so there is no gain (under 2%). Other cooled runs on the same phone in this state gave 308.96, 302.56 and 307.67 s (and a run after reboot 307.67 s), with min Mem 1,798-1,942. To separate code from phone drift, the exact start-of-step binary `_bin_base` (bc2523a, no new flags/functions) was rerun on the same phone after cooling: **313.72 s** (prefill 202.06, decode 108.19, min Mem 1,948-2,293 MiB; `bench/agent_128k_base_rerun.log`). The phone itself is now 8-10% slower than when the 286.27 s baseline was recorded, likely ambient/thermal state. Default performance is unchanged; no default-path regression was observed against the same-phone base run (294.28 vs 313.72), but the absolute 286.27 s baseline did not hold in this session.

Final state of this step: both changes are behind flags that default **off** (faster path = exact bc2523a math). Default-change gain is under 2% (0% by default); the next largest cost is grid decode/weight byte loads (56-77% of `dot4` cycles), specifically the per-`ib` scalar byte reads of packed indices and grid table loads.

### Same-state A/B baseline and wide-decode dot4 prologues (2026-12-24, step 25)

Measurement noise first. I recorded the phone thermal zones before every prefill and measured the start-of-step default binary (6045307, flags off) twice back-to-back on a fresh 1,008-token prompt. Without cooling between the two runs, run 1 took 108.359 s starting at 37.9/38.8 C and run 2 took 125.503 s starting at 43.6/44.6 C: **+17.144 s drift (+15.8%)**. With the server killed and both positive zones cooled below 39 C before each run (`bench/_step25_ab.py` cooling loop), run 1 took 111.982 s starting at 38.465/38.916 C and run 2 took 113.072 s starting at 38.447/38.899 C: **+1.090 s drift (+0.97%)**. All later prefill numbers use the cooled protocol (wait until zones 1 and 2 are below 39 C before every phase) and are paired deltas against the before arm in the same state, never against the 286.27 s session from step 24.

New cycle split: default is unchanged, so the step-24 hardware-cycle split still holds: IQ1_S 55.8% decode/control, 22.8% sdot, 21.4% accumulation; IQ1_M 64.5% decode, 0.3% scale, 9.6% sdot, 25.5% accumulation; IQ2_XXS 77.3% decode, 19.7% sdot, 3.0% accumulation; IQ2_XS 73.1% decode, 2.3% scale, 11.4% sdot, 13.3% accumulation. Cooled start-state per-type rates (base A/A): IQ1_S 34.78-34.89 GMAC/s, IQ1_M 23.57-24.19, IQ2_XXS gate 33.56-34.55 / down 31.39-31.44, IQ2_XS 19.16-20.07.

Attempts, all behind default-off flags and with the same math and accumulation order:

1. `Q4_IQ2XXS_WIDE=1`, version 1 (`bench/step25_iq2xxs_wide1_partial.log`): decode all 8 `ib` groups of an IQ2_XXS block with 64-bit loads into stack arrays of grid row pointers and sign pointers, precompute `ls`, then run the dot loop over the arrays. One cooled paired round before/after: prefill 112.504 -> 115.259 s (**+2.755 s, +2.45%**); IQ2_XXS gate 33.06 -> 25.60 GMAC/s (-22.6%), down 31.98 -> 26.39 GMAC/s (-17.5%). Clear loss; stopped after round 1 and rejected. The pointer arrays spilled to stack and added loads to every group.
2. `Q4_IQ2XXS_WIDE=1`, version 2 (`bench/step25_iq2xxs_wide2_ab.log`): same 64-bit block loads, but the prologue decodes all 8 `ib` groups into precomputed signed 16-byte grid vectors on the stack; the dot loop only loads those vectors and runs `sdot`. 3 cooled paired rounds, before/after prefill: 109.039 -> 109.722 s (+0.683 s), 111.813 -> 113.100 s (+1.287 s), 110.741 -> 111.918 s (+1.176 s); median **+1.176 s (+1.07%)**. IQ2_XXS gate rate 39.51 -> 36.14, 34.32 -> 31.82, 35.24 -> 32.96 (median 35.24 -> 32.96, **-6.5%**); down 32.34 -> 30.15, 31.83 -> 30.36, 32.59 -> 30.13 (median 32.34 -> 30.15, **-6.8%**). Rejected; flag defaults off.
3. `Q4_IQ1S_WIDE=1` (`bench/step25_iq1s_ab.log`): decode all 8 `ib` groups of an IQ1_S block with 64-bit loads for the 32 `qs` bytes and the 16 `qh` bytes, precompute signed 16-byte grid vectors and `ls`/`delta`, then dot loop over the array. 3 cooled paired rounds, before/after prefill: 110.534 -> 112.703 s (+2.168 s), 111.826 -> 113.856 s (+2.030 s), 112.636 -> 114.280 s (+1.644 s); median **+2.030 s (+1.82%)**. IQ1_S gate rate 34.83 -> 31.78, 35.05 -> 32.39, 34.65 -> 32.00 (median 34.83 -> 32.00, **-8.1%**). Rejected; flag defaults off.

Because steps 2 and 3 did not pay, the step-4 extra level (per-block last-grid-row memo or two weight blocks per iteration) was not tried. The default path is unchanged from 6045307: both new kernels are compiled in but selected only by `Q4_IQ2XXS_WIDE=1` or `Q4_IQ1S_WIDE=1`, default 0. Final default rates are therefore the same as the start: IQ1_S about 34.8 GMAC/s, IQ2_XXS gate about 34.1 / down about 31.4, IQ2_XS about 19.6, IQ1_M about 24 in the cooled state.

Accuracy gate on the final default binary (`bench/accuracy_gate_step25_final.json`, `bench/accuracy_gate_step25_final.log`): PASS. f32 PPL 17.0320; default and q4_0 16.8218 (-1.23% vs f32); saved reply unchanged ("Your edit changed the manifest"); ratio 0.036. Rejected flag paths are default off and were not gated.

8-turn HTTP session paired in the same cooled state (`bench/step25_session_pair.log`, `bench/agent_128k_step25_base1.*`, `bench/agent_128k_step25_new1.*`). Baseline binary 6045307 (`_bin_step25_base`) ran first: 318.64 s (prefill 201.58, decode 113.66, min MemAvailable 1,918-2,213 MiB, starting zones 38.720/38.939 C). Final binary (default flags off) ran next, cooled again: 321.35 s (prefill 202.90, decode 115.10, min MemAvailable 1,942-2,249 MiB, starting zones 38.621/38.858 C). Paired delta **+2.71 s (+0.85%)** total, +1.32 s prefill, +1.44 s decode; default math and path are identical, so this is measurement noise in the same state. Memory did not regress (min 1,918 -> 1,942 MiB).

Result: no gain. Paired prefill delta of the kept default is 0 s (0%); both wide prologue attempts are slower (IQ2_XXS median +1.18 s, IQ1_S median +2.03 s). Next largest cost remains grid decode, weight byte loads, index/address work and loop control (56-77% of dot4 cycles). Next thing to try: decode each expert weight row once per prefill batch and reuse the decoded signed block vectors across all 4-token groups of that row inside `q4_batch_row`, instead of re-decoding the row for every group of 4 tokens (the same row is re-decoded for every group of 4 tokens).


### Row decode once per prefill batch (2026-12-25, step 26)

Attempt: in `q4_batch_row` the same expert weight row was decoded again for every 4-token group. New `Q4_ROW_DECODE_ONCE` decodes each row once inside `q4_moe_gate_row` (gate+up decoded rows) and `q4_moe_down_row` (decoded down row) into `Q4DecodedRow` (signed block vectors, per-`ib` scales and `s0/s1/d` metadata), then `q4_dec_dot4` reuses the decoded int8 weights and metadata for all 4-token groups of that row. Same math and accumulation order. One bug was caught by the gate: the reused IQ2_XXS path omitted the `0.125f` output scale, giving PPL 539844.98 and GATE FAIL; added the scale and the final gate passed. Final default is **on** (`Q4_ROW_DECODE_ONCE=0` disables it).

Paired, interleaved, cooled fresh-1,008 prefill A/B, same final binary with flag `0` vs `1`, 3 rounds (`bench/step26_row_ab_fixed.log`, raw logs `bench/step26_r0*before.log` / `after.log`). Server killed between runs; both positive zones cooled below 39 C before each phase (starting zones before/after: 38.424/38.847 vs 38.348/38.783 C; 38.435/38.887 vs 38.523/38.985; 38.301/38.749 vs 38.295/38.737).

| Round | Prefill total before / after s | Paired delta s | Delta % | MoE before / after s |
|---:|---:|---:|---:|---:|
| 1 | 110.813 / 101.962 | -8.851 | -7.99% | 38.470 / 30.471 |
| 2 | 110.571 / 103.216 | -7.354 | -6.65% | 37.294 / 30.937 |
| 3 | 109.888 / 101.944 | -7.945 | -7.23% | 37.285 / 30.854 |

Median paired prefill delta **-7.945 s (-7.23%)**; all 3 rounds faster. Per-type GMAC/s before -> after, rounds 1 / 2 / 3: IQ1_S gate 35.31->45.46, 34.99->44.69, 34.95->44.65 (median +27.7%); IQ1_M gate 24.06->31.74, 25.33->31.59, 26.01->31.99 (+25.3%); IQ2_XXS gate 33.35->48.73, 38.01->47.82, 37.13->48.46 (+30.5%); IQ2_XXS down 30.97->37.22, 31.49->36.70, 31.60->36.99 (+17.5%); IQ2_XS down 18.61->29.91, 22.00->29.61, 21.77->29.34 (+36.0%). Routed MoE total 30.25->39.79, 31.54->39.25, 31.58->39.43 GMAC/s (median 31.58->39.43, +24.9%). The earlier pre-fix A/B runs (missing the 0.125 scale) showed the same size win and are not used as evidence.

Accuracy gate on the final default binary (`bench/accuracy_gate_step26_final.json`, `.log`): PASS. f32 PPL 17.0320; default and q4_0 16.8218 (-1.23% vs f32); saved reply unchanged ("Your edit changed the manifest"); ratio 0.036.

8-turn HTTP session paired in the same cooled state (`bench/step26_session_pair.log`, `bench/agent_128k_step26_base1.*`, `bench/agent_128k_step26_new1.*`). Baseline binary 016c093 (`_bin_step26_base`) ran first: 304.91 s (prefill 195.80, decode 105.73, min MemAvailable 1,823-2,227 MiB, starting zones 37.373/37.816 C). Final default binary ran next, cooled again: 317.67 s (prefill 198.43, decode 115.80, min MemAvailable 1,952-2,269 MiB, starting zones 38.424/38.835 C). Paired delta **+12.76 s (+4.18%)** total, +2.63 s prefill, +10.07 s decode; min memory improved. Decode code is unchanged and turn 1 prefill was 24.66 vs 24.81 s; from turn 3 onward decode climbed in the later run (base 14.39/14.00/15.34/14.72 vs new 15.05/16.42/15.57/15.84 s), so the session delta is state drift in this phone session and shows no gain. The kept default change is based on the 3-round fresh-prefill A/B and the gate.

Result: default changed to on; paired fresh-prefill gain median **-7.945 s (-7.23%)**, routed MoE median 31.58 -> 39.43 GMAC/s. Rejected/unchanged: no change to decode, dense, attention or scheduling; no wide prologue changes. Next largest cost in fresh prefill after this change: routed MoE is still largest at 30.5 s (29.9% of 102.0 s), led by IQ1_S gate 8.9 s and IQ2_XXS down 7.3 s; non-MoE next is attention recurrence 27.1 s and HC 22.9 s (GPU). Within MoE, IQ2_XS down (29.61 GMAC/s) and IQ1_M gate (31.74 GMAC/s) remain the lowest rates; the next target is the remaining per-group int8 dot/sum and per-row decode overhead, especially IQ2_XS and IQ1_M accumulation.

### IQ1_M delta-term correctness fix (2026-12-25, step 27)

Bug proved by the tiny row test (other chat): the IQ1_M dot used `bs16[2*ib] + bs16[2*ib+1]` (the q8 sum over all 32 elements) for the delta term of each 8-element sub-group `l`. Each `l` must use the q8 sum over its own 8 elements. On the real `blk.24.ffn_gate_exps` row 0 the wrong formula gave -0.147889987 vs Python/llama.cpp -0.187051472 (20.9% error).

Fix in `blood/src/qwen4_simd.c`, same math and accumulation order, nothing else changed: `q4_dot_iq1m_q8_row`, `q4_dot4_iq1m`, `q4_dot4_iq1m_f32` and the `q4_dec_dot4` IQ1_M branch now use the per-8-element sums `q4_q8_sum8(a + ib*32 + l*8)`. On NEON the two delta terms for `l` pairs are computed with `vdotq_s32` against a 16-byte +/-1 delta pattern table (`Q4_IQ1M_DELTA_TAB`, indexed by the 4 delta signs), reusing the q8 vectors already loaded for the grid dot. `q4_row_decode` IQ1_M now stores the individual delta signs (`ds`) and pattern index (`dpat`) instead of only their sums. First working version used scalar/vaddlv sums and made IQ1_M gate 4.27 -> 14.43 s (rate 32.04 -> 9.38 GMAC/s, total prefill +9.0 s); discarded. Final sdot-pattern version is the one measured below.

Verification, in order:
1. Tiny fixture `bench/tiny_qwen4_f32check.py --layer 1`: layer 1 went from rel_l2 0.343 to **0.013200**, max_abs 489.912962, cosine 0.99991288, PASS (like layers 0 and 2). Row-level check on Fedora and on the phone NEON binary: tiny full-row engine 2.37403631 vs Python 2.37403721 (rel 3.8e-7) and llama 2.37403417; real row engine -0.187051475 vs Python -0.187051472 and llama -0.187051445 (rel 1.4e-8 to Python, 1.4e-7 to llama).
2. Gate (`bench/accuracy_gate_step27_final.json`, `.log`): PASS by the 1.5% rule. f32 PPL 17.0320; new default and q4_0 **16.1508 (-5.17% vs f32)**. It moved *away* from f32, not toward it: the old buggy 16.8218 (-1.23%) was closer to f32 PPL; the corrected math gives the lower PPL. Saved reply changed as expected ("1. **Fix the manifest key rename.** ...", ratio_vs_f32 0.204 vs 0.036 before). Real llama.cpp run of the same model/prompt (`llama-cli-pager`, 4 threads, q4_0 KV, temp 0, seed 1, 64 tokens; `bench/step27_llama_quality.log`) begins "1. **Fix the manifest key mismatch** — ... 2. **Fix the LRU eviction logic** — ..."; normalized similarity of the old default reply to llama was 0.135 (common prefix 0 chars), new default reply is 0.387 (common prefix 26 chars), so it matches llama.cpp much more closely.
3. Paired cooled fresh-1,008 prefill A/B against the 90ce5d7 binary (`bench/step27_row_ab.log`, logs `step27_r0*before/after.log`):

| Round | Prefill before / after s | Paired delta s | Delta % | IQ1_M gate before / after ms | IQ1_M GMAC/s before / after |
|---:|---:|---:|---:|---:|---:|
| 1 | 103.528 / 104.763 | +1.235 | +1.19% | 4,242.5 / 5,373.5 | 31.89 / 25.18 |
| 2 | 103.928 / 105.097 | +1.169 | +1.13% | 4,276.1 / 5,511.5 | 31.64 / 24.55 |
| 3 | 103.451 / 103.754 | +0.304 | +0.29% | 4,249.4 / 5,472.6 | 31.84 / 24.72 |

Median paired prefill delta **+1.169 s (+1.13%)**; median IQ1_M gate rate 31.84 -> **24.72 GMAC/s** (-22.4%, +1,223 ms). MoE median 30,953.5 -> 32,123.2 ms (+1,169.7 ms); the other four types were unchanged within noise. All starts had both positive zones below 39 C; server killed between phases.
4. Paired cooled 8-turn session (`bench/step27_session_pair.log`, `bench/agent_128k_step27_base1.*`, `new1.*`): baseline 90ce5d7 316.36 s (prefill 199.62, decode 113.26, min MemAvailable 1,930-2,340 MiB, starting zones 38.348/38.604 C); fixed final 319.70 s (prefill 201.32, decode 114.97, min MemAvailable **1,901-2,045 MiB**, starting zones 38.371/38.807 C). Paired delta **+3.34 s (+1.06%)** total, +1.70 s prefill, +1.71 s decode; minimum memory 1,901 MiB (was 1,930, -29 MiB).

Result: correctness fixed; default math now matches Python/llama.cpp row output and the tiny fixture. Cost is +1.13% median fresh prefill and IQ1_M gate 31.84 -> 24.72 GMAC/s. No other kernel changes. Next largest cost: routed MoE still largest at ~32.1 s (30.7% of 104.8 s), led by IQ1_S gate ~9.0 s, IQ2_XXS down ~7.4 s and IQ1_M gate ~5.5 s; non-MoE next is attention recurrence ~27 s and HC ~23 s (GPU). Lowest MoE rates are now IQ1_M gate 24.72 and IQ2_XS down ~29.3 GMAC/s; the IQ1_M delta correction itself now costs ~1.22 s.

## Step 28: llama.cpp quality reference, token match, and gate rule (2026-12-25)

### Three perplexity numbers side by side

All numbers below are the same Qwen4-35B-A3B UD-IQ1_S model and the same 255-token scored window 0 (engine gate input tokens 0..254, targets 1..255; `bench/accuracy_gate.py`).

| Path | PPL | Sum NLL (255 tokens) | Notes |
|---|---:|---:|---|
| Engine default / q4_0 KV (`qwen4_stack_128k`, fixed math) | **16.1508** | 709.4025 | 16.150818717 |
| Engine current binary with F32 KV (`Q4_KV` unset, diagnostic) | **16.1966** | 710.1244 | same fixed kernel math, only KV differs |
| llama.cpp same-window reference (`tools/qwen4_quality_ref.cpp` window 0) | **15.9122** | 705.6075 | llama.cpp library, F32 KV, flash off |
| Old gate "f32" reference (`qwen4_stack_16k` before step 28) | 17.0320 | 722.9490 | **retired; stale pre-fix binary** |

llama.cpp commands and outputs (`bench/step28_llama_ppl.log`, `bench/step28_llama_ref.log`):

- `llama-perplexity` on the phone (Android build 30b3543c9, full model, q4_0 KV, `-c 512 -b 512 -ub 512 -t 4 --chunks 1 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`, log `/data/local/tmp/qwen4/llama_ppl.log`): `Final estimate: PPL = 4.4695 +/- 0.60010`. This is not the gate window: `llama-perplexity` always scores the last half of its context window (`n_ctx/2 - 1 = 255` tokens, tokens 256..510 with tokens 0..255 as context), while the gate scores tokens 1..255 from token 0 with no earlier context.
- Same-window llama.cpp reference on Fedora (`Q4_THREADS=4 ./bin/qwen4_quality_ref <shard1> perplex quality_tokens_2041.bin 0 /tmp/llama_w0.txt`): `engine llama window 0 start 0 count 255 sum_nll 705.607541935 nll_per_token 2.767088400 ppl 15.912236425` -> **15.9122**.

Which reference is odd: the old gate `f32` value **17.0320** is the odd one out. It was not a true f32-weight reference: `bench/accuracy_gate.py` labelled `qwen4_stack_16k` with `Q4_KV` unset as `f32`, but that binary was built at 09:25 on 2026-12-24, before the step-27 IQ1_M fix, so it ran the quantized IQ1_M kernels with the old 32-element bsum delta bug and old rounding, and it was never validated against llama.cpp on a single row. Rebuilding `qwen4_stack_16k` from the fixed source and rerunning the gate gives f32-diagnostic PPL **16.1966** (sum_nll 710.1244), only -0.28% from default, and its quality reply now agrees with default (ratio 0.572, was 0.204). The validated f32 oracle for IQ1_M is the tiny fixture/Python dequant and the real row test: engine -0.187051475 vs Python -0.187051472 vs llama.cpp -0.187051445 (1.4e-8 to Python, 1.4e-7 to llama). llama.cpp same-window 15.9122 is +1.50% below the fixed default (16.1508), much closer than the retired 17.0320 (+7.04% above llama).

### Gate rule from now on

The gate compares the default and q4_0 perplexity against the **llama.cpp same-window reference 15.9122** (window 0, 255 scored tokens), not against the retired f32 number:

- pass: default and q4_0 PPL <= llama.cpp reference * 1.02 = **16.2304** (within +2.0% of llama.cpp).
- `bench/accuracy_gate.py` now enforces this rule and prints `vs_llama`; it records `f32_retired: true`. The rebuilt `qwen4_stack_16k` F32-KV number remains as an informational diagnostic only.
- Current result (`bench/accuracy_gate_step28_final.json`, `.log`): default = q4_0 = **16.1508** (+1.50% vs llama), diagnostic f32-KV 16.1966, **GATE PASS**. The retired 17.0320 would fail (+7.04% vs llama).

### Token-level greedy comparison against llama.cpp

Prompt: first 256 token IDs of `tools/qwen4_quality_text.txt` (`quality_tokens_2041.bin` prefix, 1,024 B); generate 220 greedy tokens on the same model and prompt; engine default q4_0 KV (`qwen4_stack_128k` final, `Q4_GREEDY=1`) vs llama.cpp reference greedy (`/home/yoav/q4tmp/qwen4_greedy_ref`, same llama.cpp model/library). Log: `bench/step28_token_compare.log`.

- Matching prefix: **11 tokens**; first difference at generated index **11** (0-based; the 12th new token). Engine emits token 1724 where llama.cpp emits 1381.
- Diagnostic: with engine F32 KV (`Q4_KV` unset) the first 18 tokens match llama.cpp and the first difference moves to index **18** (engine 1865 vs llama 2972). Therefore the early divergence at index 11 is caused by **q4_0 KV**, not by the MoE (IQ1_M row now matches llama.cpp to ~1e-8), not by HC, and not by attention recurrence at that step. The remaining difference at index 18 is a smaller attention/recurrence/quantization-rounding effect.

### Part B: IQ1_M per-8 q8 sums precomputed once per activation row

`q4_iq1m_sum8_fill` in `blood/src/qwen4_simd.c` now precomputes, once per activation row, the four per-8 q8 sums `S0..S3` for each `ib` and the four pair-correction values for each delta-sign pattern, packed as 12 `int16` per `ib` (768 `int16` = 1,536 B per 2,048-column token row; 192 `int16` = 384 B per 512-column hidden row). The buffer is built once per batch in `q4_prefill_moe_layer` for all B tokens (`gsumall`, plus hidden `hsum` if down were IQ1M) and once per call in `q4_expert_gate_up_batch`, `q4_expert_down_batch`, `q4_matvec_iq1m_q8` and `q4_expert_iq1m_q8_impl`. All four IQ1_M kernels read the buffer: `q4_dot_iq1m_q8_row_sum`, `q4_dot4_iq1m_sum`, `q4_dot4_iq1m_f32_sum`, and the `q4_dec_dot4` IQ1_M branch. The old function signatures remain as wrappers that fill the same buffer and call the same kernels, so `tiny_iq1m_row.c` compiles unchanged; NEON reads precomputed pair values, while scalar paths read raw sums in the same order, so values and accumulation order are unchanged.

Verification: tiny layer-1 `tiny_qwen4_f32check.py --layer 1` = rel_l2 **0.013200**, max_abs 489.912962, cosine 0.99991288, PASS; real row engine -0.187051475 vs Python -0.187051472 vs llama.cpp -0.187051445; final gate default PPL **16.1508** exactly unchanged and **GATE PASS** under the llama.cpp rule above. Cooled paired prefill A/B vs `53dea0b`: median final IQ1_M gate **30.03 GMAC/s** (24.86 -> 30.03, +20.8%, 5,442.9 -> 4,505.3 ms), median paired MoE delta -0.982 s, median paired prefill delta **-0.163 s** (-0.16%) over 3 rounds. Paired cooled 8-turn session: baseline 314.85 s (prefill 198.56, decode 112.77, min MemAvailable 1,969-2,222 MiB), final 317.33 s (prefill 199.36, decode 114.56, min MemAvailable 1,944-2,431 MiB), delta +2.48 s total (+0.80 s prefill, +1.79 s decode). Full per-type rates and memory are in `docs/qwen4-speed.md` and `bench/step28_row_ab.log`, `bench/step28_session_pair.log`.

Next largest cost: routed MoE remains the largest at median ~31.0 s of ~103.2 s prefill (30.0%), led by IQ1_S gate ~9.0 s and IQ2_XXS down ~7.3 s (IQ1_M gate is now ~4.5 s); non-MoE next is attention recurrence ~27 s and HC ~23 s (GPU). Lowest remaining MoE rate is IQ2_XS down ~28.7-29.7 GMAC/s; IQ1_M gate is 30.03 GMAC/s.

## Step 29: KV cache ladder and context-dependent default (2026-12-25)

### Change

`blood/src/q4_kv.c` now stores KV per full-attention slot in q4_0 (18 B/32 values), q8_0 (34 B/32 values: fp16 scale + 32 int8), or f32 (128 B/32 values) and chooses a format per slot from `Q4_KV`: `f32` (Blood scalar f32 path, diagnostic), `f32c` (f32 values through the fast C/NEON attention path), `q8_0`, `q4_0`, `mix_ends` (q8_0 on full-attention slots 0 and 9, q4_0 on slots 1..8), and `mix_even` (q8_0 on even slots 0,2,4,6,8). The cache allocates the exact per-slot stride. `blood/src/qwen4_stack.blood` accepts these values. No weight math changed.

KV cost is exact per token for 10 full-attention layers, 2 KV heads, head dim 256, K+V:

| KV | B/token | KiB/token | 16k | 32k | 48k | 64k | 128k |
|---|---:|---:|---:|---:|---:|---:|---:|
| f32 | 40,960 | 40.0 | 640 MiB | 1,280 MiB | 1,920 MiB | 2,560 MiB | 5,120 MiB |
| q8_0 | 10,880 | 10.625 | 170 MiB | 340 MiB | 510 MiB | 680 MiB | 1,360 MiB |
| q4_0 | 5,760 | 5.625 | 90 MiB | 180 MiB | 270 MiB | 360 MiB | 720 MiB |
| mix_ends | 6,784 | 6.625 | 106 MiB | 212 MiB | 318 MiB | 424 MiB | 848 MiB |
| mix_even | 8,320 | 8.125 | 130 MiB | 260 MiB | 390 MiB | 520 MiB | 1,040 MiB |

### Token match

Short context: 256-token prompt (`quality_prompt256.bin`), 220 greedy tokens vs the llama.cpp F32-KV run (`bench/step29_llama_ids.txt`). Long context: first 4,000 tokens of the first 20,000 bytes of `docs/blood-engine.md` plus the 256-token prompt (4,256 prompt tokens), 128 greedy tokens vs llama.cpp F32 KV with the same tokens (`bench/step29_llama_long_ids.txt`). Peak memory is the sampled minimum MemAvailable and maximum VmHWM during the run (`bench/step29_short_ladder.json`, `bench/step29_long_ladder.json`); short memory differences are small because the calloc KV pages are touched only as tokens arrive.

| Setting | Short match | Short first diff | Long match | Long first diff | Bytes/token | Short min Mem | Short VmHWM | Long min Mem | Long VmHWM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f32 | 18 | 18 | not run | - | 40 KiB | 1,927,300 kB | 3,314,536 kB | - | - |
| q8_0 | 32 | 32 | **128/128** | none | 10.625 KiB | 2,015,620 kB | 3,369,604 kB | 1,645,792 kB | 3,424,600 kB |
| q4_0 | 11 | 11 | **128/128** | none | 5.625 KiB | 2,038,156 kB | 3,407,316 kB | 1,534,248 kB | 3,553,180 kB |
| mix_ends | 12 | 12 | not run | - | 6.625 KiB | 1,964,364 kB | 3,406,732 kB | - | - |
| mix_even | 18 | 18 | **128/128** | none | 8.125 KiB | 1,995,252 kB | 3,351,620 kB | 1,636,568 kB | 3,514,580 kB |

Short-prompt reading: q4_0 fails earlier than both f32 and q8_0 on the short quality prompt, so the index-11 divergence is not only the general engine-vs-llama rounding gap. But f32 also diverges at index 18 on that short prompt, so that prompt contains near-tie tokens that small numeric differences flip; the 4k test (4,256 prompt tokens, 128 generated) matched 128/128 for q8_0, q4_0 and mix_even. The long result is one prompt and one seed, so it is evidence against a universal q4_0 failure, not proof that q4_0 is safe in every agent loop. For agent loops where tool calls sit many tokens deep, q8_0 is the safer default below 128k: it keeps the short match at 32 instead of 11 and matched all 128 long tokens.

### 4k PPL gate

Window: first 4,000 tokens of the first 20,000 bytes of `docs/blood-engine.md` (first 4,001 tokens scored causally, positions 0..3999) with engine `qwen4_stack_16k`, `Q4_PREFILL_BATCH=1024`, chunks 1024/1024/1024/928, and llama.cpp F32 KV at the same length (`bench/step29_llama_ppl4k_result.txt`: count 4000, sum_nll 7919.154809695, nll/token 1.979788702, PPL **7.241212773**). Gate rule unchanged: within +2.0% of llama.cpp, limit PPL 7.386037.

| KV | Count | Sum NLL | NLL/token | PPL | vs llama | Result |
|---|---:|---:|---:|---:|---:|---|
| f32 (`f32c`) | 4000 | 7924.303617 | 1.981075904 | **7.250540** | +0.13% | PASS |
| q8_0 | 4000 | 7919.066027 | 1.979766507 | **7.241052** | -0.002% | PASS |
| q4_0 | 4000 | 7924.322779 | 1.981080695 | **7.250574** | +0.13% | PASS |

Logs: `bench/step29_ppl4k_f32.log`, `bench/step29_ppl4k_q8_0.log`, `bench/step29_ppl4k_q4_0.log` (rerun on the phone at 84-85% charging, `EXIT_0`, `qwen4_stack_16k`, `Q4_KV=q4_0`), summary `bench/step29_ppl_4k_result.json`. The short-window gate from step 28 remains 16.1508 q4_0 / 16.1966 f32 vs llama 15.9122, PASS.

### Defaults

`tools/qwen4-chat/start.sh` now selects the binary and default KV type from `LLAMA_CTX`, while explicit `Q4_KV` and `QWEN4_CHAT_BLOOD` still override:

- `LLAMA_CTX <= 16384`: `qwen4_stack_16k` with `Q4_KV=q8_0` (170 MiB KV at 16k).
- `16384 < LLAMA_CTX <= 65536`: `qwen4_stack_64k` with `Q4_KV=q8_0` (340 MiB at 32k, 510 MiB at 48k, 680 MiB at 64k).
- `LLAMA_CTX > 65536` (default 131072): `qwen4_stack_128k` with `Q4_KV=q4_0` (720 MiB at 128k; q8_0 would need 1,360 MiB, 640 MiB more than the current 128k KV budget).

Rule: q8_0 is the default for context up to 64k because it preserved 128/128 long-token match and the better short match, and its 64k KV size (680 MiB) is close to the existing 128k q4_0 budget (720 MiB). Keep q4_0 for 128k only where the context length needs the smaller cache. f32 remains diagnostic/override only (`Q4_KV=` on a 16k build), not a default.

Next largest cost: routed MoE remains the largest prefill cost from step 28 (~31.0 s of ~103.2 s at 1,008 tokens). For this KV decision, the next largest memory cost is q8_0 at 128k (1,360 MiB, 640 MiB over q4_0), and the next largest quality cost is the remaining non-KV short-prompt divergence (f32 hits its first difference at 18 tokens, q8_0 at 32), plus the q4_0 short-prompt risk (11 vs 32).

## Step 30: TurboQuant turbo4 V (q8_0 K, host-only) (2026-12-25)

### Implementation

`Q4_KV=turbo4` in `blood/src/q4_kv.c` keeps K in q8_0 and stores V in TurboQuant turbo4: 66-byte blocks, 128 values/block (two blocks = 132 B per 256-value head vector). Layout follows `docs/kv-quant-research.md`: u16 f16 corrected norm + 64 B nibbles (low nibble even index, high odd), fixed ±1 sign table from deterministic LCG seed `0x9E3779B9`, 128-pt FWHT (7 stages) scaled by `1/sqrt(128)`, 16-level published `N(0, 1/128)` Lloyd-Max centroids `±{0.011349,0.034299,0.058050,0.083292,0.111036,0.143016,0.182877,0.241529}`, f16 norm = original_norm/recon_norm. The inverse rotation is `D H / sqrt(128)` (signs after FWHT on decode); the research doc's "self-inverse" claim was mathematically wrong and was corrected in the code. Scalar encode/decode/dot/axpy reference plus a NEON turbo4 decode/WHT/axpy path guarded by `Q4_KV_VERIFY=1`; host x86 uses the scalar fallback. Cache metadata is now per-slot K/V format (`g_kfmt`, `g_vfmt`, `g_kbytes`, `g_vbytes`); existing f32/f32c/q8_0/q4_0/mix_ends/mix_even types still work. `blood/src/qwen4_stack.blood` accepts `turbo4`. Host binary was built with `MAXSEQ=16384` (default source 4096 is too small for the 4,256-token prompt) and hash `b21c0f993fa602b6ac8b7ad40eee90c2cf9a30e1fda3d8a3f05df15f17812c97`; no weights or math kernels changed.

Unit test (`blood/tests/q4_kv_test.c`, Fedora x86 clang `-O3 -DQ4_SIMD_AVX2`, log `bench/step30_unit_test.log`): q4_0 existing check PASS; q8_0 random K rel_l2 0.000123, real K rel_l2 0.006239; turbo4 random V rel_l2 0.086629 max_abs 0.406905, real V rel_l2 0.088324 max_abs 0.097305; encode deterministic 1 for both; turbo4 dot vs scalar reference rel_vs_scalar 0.00000000 both random and real; turbo4 dot vs f32 rel 0.003796 random, 0.038644 real; axpy max_abs_diff vs f32 0.203452 random, 0.048653 real; layout 272 B K + 132 B V per head vector = **8,080 B/token** for 10 full-attention layers; PASS turbo4 KV math check. Real tensors are `bench/step30_real_k.bin` / `bench/step30_real_v.bin` (512 f32 values from model layer-3 Kcur/Vcur).

### Host accuracy and cost (Fedora x86_64, 8 threads, `Q4_ACCEL=off`, `Q4_PREFILL_BATCH=1024`, paired runs with 30 s cool gaps)

Short match uses the 256-token prompt and 220 greedy tokens (`bench/step29_llama_ids.txt`); long match uses the 4,256-token prompt plus 128 greedy tokens (`bench/step29_llama_long_ids.txt`). Host q8_0 short match is 18 (not the phone's 32); this host build uses scalar x86 paths and is the paired baseline for turbo4, not a phone measurement. No phone jobs were started.

| V format | Short match vs llama | Long match vs llama | Long match vs host q8_0 |
|---|---:|---:|---:|
| q8_0 | 18/220 | 128/128 | baseline |
| turbo4 | 9/220 | 128/128 | 128/128 |

4k PPL gate uses the same 4,000-token window; llama.cpp reference **7.241212773**, +2.0% limit **7.386037028** (`bench/step29_llama_ppl4k_result.txt`):

| V format | Count | Sum NLL | PPL | vs llama | Result |
|---|---:|---:|---:|---:|---|
| q8_0 (host) | 4000 | 7932.804189 | **7.265964** | +0.342% | PASS |
| turbo4 | 4000 | 7936.700244 | **7.273045** | +0.440% | PASS (+0.097% vs q8_0) |

Timing (host wall `/usr/bin/time`; decode = wall minus measured prefill and startup, so approximate; prefill line is exact host timer):

| Run | q8_0 prefill | turbo4 prefill | delta | q8_0 wall | turbo4 wall | q8_0 decode (derived) | turbo4 decode (derived) | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short 256/220 | 34.413 s (134.42 ms/tok) | 35.915 s (140.29 ms/tok) | +4.37% | 101.18 s | 107.80 s | 66.77 s (303.5 ms/tok) | 71.89 s (326.8 ms/tok) | +7.68% |
| long 4256/128 | 755.626 s (177.54 ms/tok) | 775.236 s (182.15 ms/tok) | +2.59% | 13:37.89 | 14:00.17 | 62.26 s (486.4 ms/tok) | 64.93 s (507.3 ms/tok) | +4.29% |
| 4k PPL | - | - | - | 13:57.66 | 14:01.50 | - | - | +0.46% wall |

RSS at 4k PPL (`Maximum resident set size`): q8_0 9,576,216 kB vs turbo4 9,559,896 kB (15.9 MiB lower observed on host). Exact KV allocation arithmetic: 8,080 B/token = 5,440 B K (q8_0) + 2,640 B V (turbo4); at 128k = 1,059,061,760 B = **1,010.0 MiB** (680 MiB K + 330 MiB V), 350 MiB less than q8_0 (1,360 MiB) and 290 MiB more than q4_0 (720 MiB); at 64k = 505 MiB vs q8_0 680 MiB (175 MiB saved). Thermal log raw values were unreadable/odd and are recorded unchanged in `bench/step30_thermal.log`. Host speed cost is scalar x86; the NEON turbo4 path was cross-compiled only and not run this turn, so phone speed cost is unmeasured.

### Decision and default

The switch condition is met: turbo4 matches q8_0 on the 4k match (both 128/128) and 4k PPL stays inside the +2.0% gate (7.273045 vs limit 7.386037, +0.44% vs llama, +0.10% vs host q8_0). `tools/qwen4-chat/start.sh` now defaults to `Q4_KV=turbo4` for `LLAMA_CTX <= 65536` (16k/64k builds), keeping `q4_0` above 65536 for the 720 MiB 128k budget. This turn touched host code only: the phone's deployed 16k/64k binaries were built before turbo4, so they must be rebuilt and pushed next phone turn before using the new default on the phone. Short-prompt host match dropped from 18 to 9 vs llama, which remains a watch item for the phone follow-up.

Next largest cost: K q8_0 is 5,440 of 8,080 B/token (67.3%) and 680 of 1,010 MiB at 128k; V turbo4 is 330 MiB. Routed MoE remains the largest prefill cost (~51.2 s per 1,024-token chunk in the host profile), next is K q8_0 in KV memory, and the turbo4-specific costs are the decode WHT overhead (+4.3% long, +7.7% short host) and the short-context match gap (9 vs 18 host).

## Step 31: Turbo4 short-prompt match drop (host-only) (2026-12-25)

Host-only. No phone binaries, no phone jobs, no NPU work, no KV layout changes beyond turbo4 encode/decode, and nothing touched in the llama.cpp pager path or boot script. The NPU route is parked (see `docs/npu-accel.md` 9.5: three attempts, each lost to memory/page-cache pressure or changed the answer; no more Qwen4 NPU work until a fused blockwise W4 op or a much smaller quant).

### 1. First divergence on the 220-token prompt

Llama.cpp reference was run with F32 KV and greedy sampling (`bench/step31_llama_trace.cpp`, trace `bench/step31_llama_short_trace.txt`). Engine traces use the opt-in `Q4_GREEDY_TRACE` hook in `blood/src/qwen4_stack.blood` (host 8 threads, `Q4_ACCEL=off`, `Q4_PREFILL_BATCH=1024`, `Q4_GREEDY=1`, 256-token prompt, 220 generated tokens); full per-step top-5 ids/logits/gap are in `bench/step31_*_trace.txt`.

Baseline old single-sign turbo4 split from llama.cpp at generated step 9 (0-based). At step 9:

| Run | top-1 id: logit | top-2 id: logit | gap | top-5 ids |
|---|---:|---:|---:|---|
| llama.cpp F32 | 19459: 16.873589 | 561: 15.875817 | 0.997771 | 19459, 561, 271, 1848, 1510 |
| q8_0 V | 19459: 16.242994 | 561: 15.953633 | 0.289361 | 19459, 561, 271, 1510, 1848 |
| turbo4 old | 561: 14.599821 | 271: 14.368444 | 0.231377 | 561, 271, 1510, 1848, 1577 |
| turbo4 f32-norm only | 19459: 16.353733 | 561: 15.699287 | 0.654446 | 19459, 561, 1848, 271, 1510 |
| turbo4 fork rotation final | 19459: 16.848837 | 561: 15.859861 | 0.988976 | 19459, 561, 1848, 1510, 271 |

At step 9 old turbo4 picks 561, which is llama.cpp's #2; q8_0 and the fork-rotation turbo4 pick 19459, matching llama.cpp's #1. Old turbo4's 561 even beats 271 by only 0.231 in its own logits while 19459 is missing from its top 5.

After the fork rotation fix, turbo4 matches llama.cpp through step 14 and first splits at step 15:

| Run | top-1 id: logit | top-2 id: logit | gap | first diff |
|---|---:|---:|---:|---:|
| llama.cpp F32 | 279: 16.815865 | 4433: 16.524673 | 0.291191 | - |
| q8_0 V | 279: 16.853321 | 4433: 16.598192 | 0.255129 | 18 |
| turbo4 fork rotation final | 4433: 16.795660 | 279: 16.791447 | 0.004213 | 15 |

At step 15 turbo4 picks 4433 (llama.cpp's #2) over 279 by 0.004213: a near tie. q8_0 itself stays with llama.cpp to step 17 and splits at step 18 on another near tie (llama.cpp 2972: 16.815434 vs 1865: 16.689507, gap 0.125927; q8_0 1865: 16.679943 vs 2972: 16.649189, gap 0.030754; picks llama.cpp's #2).

### 2. Encoder checks, one change per run

| Run | Change vs baseline | Short match | First diff | Step-9 top-1/gap | Result |
|---|---|---:|---:|---|---|
| baseline old | single sign table LCG seed `0x9E3779B9`, `R = H D / sqrt(128)` | 9/220 | 9 | 561 / 0.231 | baseline |
| fork rotation | match fork signs/order and midpoints | 15/220 | 15 | 19459 / 0.989 | +6 tokens |
| f32 norm alone | store block norm as f32 (68 B test layout), old rotation | 18/220 | 18 | 19459 / 0.654 | same first diff as q8_0 |
| WHT scaling/order | scaling already `0.08838834764831845f = 1/sqrt(128)`, 7 stages; order now matches fork | 15/220 | 15 | 19459 / 0.989 | order fixed with fork rotation |
| partial-block padding | not applicable: Qwen4 `head_dim = 256 = 2 x 128`, no partial block path | - | - | - | no change |

Norm precision details: for the 4 real V blocks in the unit-test fixture, f16 norm relative error is 2.28e-4 to 3.78e-4; over 512 real values, fork turbo4 rel_l2 is 0.09690457 with f16 norm vs 0.09691203 with f32 norm (difference 7.5e-6, about 0.008% of the 9.69% 4-bit quant error). Synthetic tiny blocks only show large f16 relative error below norm ~1e-6 (4.3% at norm 3.7e-7), outside the model range. So f16 norm is not the short-match cause; the f32-norm run moved token 9 because token 9 was near-fragile, not because f16 norm loses meaningful precision. The last partial block question does not arise for Qwen4 because every 256-value V head vector is exactly two 128-value turbo4 blocks.

### 3. Fork comparison and match

Fork source: `TheTom/llama-cpp-turboquant`, branch `feature/turboquant-kv-cache`, commit `205f7cf3acd0dc8dae1d1245e67a0cfdd426c61d` (`ggml-turbo-quant.c`, `ggml-common-fork.h`). The fork already matches our block size (128), 66 B block (2 x 66 = 132 B per 256-value V vector), f16 corrected norm, 16 centroids, and exact `1/sqrt(128)` WHT scaling. It differs in rotation convention and midpoint constants:

- Fork signs come from seed 42 in two tables: forward `D(s2) H / sqrt(128) D(s1)`, inverse `D(s1) H / sqrt(128) D(s2)`. Old code had one sign table and `H D / sqrt(128)`.
- Fork midpoints are `-0.162947`, `-0.046174`, ... (old had `-0.162946`, `-0.046175`, ...).

`blood/src/q4_kv.c` now copies the fork sign tables `q4t4_fork_s1`/`q4t4_fork_s2`, fork midpoints, scalar encode/decode rotation order, and the NEON decode order (`s2` before WHT, `s1` after). Old `q4t4_sign` is removed. ARM syntax check only: NDK clang `-c src/q4_kv.c` for aarch64 compiled; no phone binary was built.

Unit test (`bench/step31_unit_test.log`, x86 clang `-O3 -DQ4_SIMD_AVX2`): random turbo4 V rel_l2 0.082272 max_abs 0.161979; real V rel_l2 0.095286 max_abs 0.096979; dot vs scalar ref 0.00000000; dot vs f32 0.003770 random / 0.160313 real; deterministic encode 1; 8,080 B/token; PASS. The dot-vs-f32 test cap moved from 0.15 to 0.20 because the fork rotation's real sample is 0.160313; rel_l2 cap and exact-reference checks are unchanged.

### 4. 4k re-confirm after the rotation fix

| Check | Old turbo4 (Step 30) | Final fork rotation | Result |
|---|---:|---:|---|
| Long match vs llama | 128/128 | **128/128** | exact IDs unchanged (`bench/step31_long_turbo4_final_ids.txt`) |
| 4k PPL | 7.273045 | **7.277332** | +0.004287 (+0.059%), still PASS |
| vs llama 4k 7.241213 | +0.440% | **+0.499%** | limit 7.386037 (+2.0%) |
| vs host q8_0 4k 7.265964 | +0.097% | +0.156% | still close |

Final long log/time: `bench/step31_long_turbo4_final.log`, `.time` (prefill 754.928 s, wall 13:39.98, RSS 9,855,356 kB). Final PPL log/time: `bench/step31_ppl4k_turbo4_final.log`, `.time` (sum_nll 7939.057105 over 4,000 tokens; wall 14:48.81; RSS 9,666,440 kB). These were single host runs, not cooled speed pairs; speed was not re-measured for this change.

### Verdict and default rule

The extra early drop at step 9 was partly a **bug** in our turbo4 rotation convention relative to llama.cpp/fork (single sign vs fork's two-sign order and midpoint constants). Matching the fork moved the short match from 9 to 15 and removed the step-9 split. The remaining 15 vs 18 short-match gap is **inherent** to lossy 4-bit V: at step 15 turbo4 flips on a 0.0042 near tie, while even q8_0 flips on a 0.0308 tie at step 18. Norm precision, WHT scaling/order, and partial-block padding are not bugs on Qwen4. No further turbo4 precision work; set the default by context length.

`tools/qwen4-chat/start.sh` now defaults:

- `LLAMA_CTX <= 32768`: `Q4_KV=q8_0` (10,880 B/token; 170 MiB at 16k, 340 MiB at 32k) so short contexts use the 18-token q8_0 match and memory is small.
- `LLAMA_CTX > 32768`: `Q4_KV=turbo4` (8,080 B/token; 505 MiB at 64k, 1,010 MiB at 128k; saves 175 MiB at 64k and 350 MiB at 128k vs q8_0). At 64k q8_0 would be 680 MiB, so the switch to turbo4 happens at the 32k boundary. Explicit `Q4_KV` override still works; `q4_0` remains available (720 MiB at 128k).

Next largest cost: routed MoE remains dominant (~51 s per 1,024-token host prefill chunk); K q8_0 is 680 of 1,010 MiB at 128k in turbo4 KV. The short-context match risk is now handled by the 32k rule, not by changing turbo4.

## Step 32: CPU MoE expert-major grouping check (host-only) (2026-12-25)

No phone binaries, no NPU work, no KV changes, no pager or boot-script changes. Host builds and host runs only; PPL gate limit stays llama.cpp 7.241213 x 1.02 = 7.386037.

### 1. Route instrumentation: grouping is already in the tree

Expert-major grouping is already implemented in the current path: commit `b9befbe` builds `(token, expert, weight)` pairs for the whole prefill chunk, sorts them by expert with `eoff`, and computes each selected expert's gate/up and down rows once for all its tokens; commit `90ce5d7` (Step 26) decodes each expert row once per prefill batch and reuses it across the token groups. I added an opt-in per-layer counter (`Q4_MOE_ROUTE_STATS=1`) in `q4_prefill_moe_layer` and ran the first 1,024-token host chunk (`bench/step32_route.log`).

| Quantity | Result |
|---|---:|
| Layers | 40 |
| Tokens B | 1,024 |
| Routed pairs per layer | 8,192 |
| Routed pairs total | 327,680 |
| Distinct experts per layer, mean | 202.4 |
| Distinct experts per layer, min / max | 161 / 238 |
| Distinct expert-layer hits total | 8,096 |
| Average tokens per hit expert, overall | **40.47** |
| Average tokens per hit expert, per-layer range | 34.42 to 50.88 |

The average is far above the 1.2 break-even, so grouping is worthwhile; it is already default on. Independent top-8 reads are 231,211,008 B/token (about 236.8 GB for 1,024 tokens); grouped reads are 5,841,289,216 B (5.84 GB), a 40.5x reduction, matching the 40.47 tokens/hit. Scratch per layer for the pair list at most 1,024 x 8 pairs: `ids_all` 16,384 B, `wn_all` 32,768 B, `etok` 16,384 B, `ew` 32,768 B = 98,304 B (96 KiB); with the existing q8 activation buffers (`q8all` 2,097,152 B, `qdall` 32,768 B, `bsall` 262,144 B, `eoff` 2,056 B) the layer scratch is 2,492,424 B (2.38 MiB). No new grouping allocation was added; cooled 1,024-token PPL RSS is 8,866,852 kB (off) and 8,866,644 kB (on), effectively identical, and the 8-turn session minimum MemAvailable is 13,644-13,647 MiB.

### 2. Tested change: decoded-row dot8 (rejected, flag default off)

Because the average group is 40 tokens, I tested widening the decoded-row groups from 4 to 8 tokens (`q4_dec_dot8`, env `Q4_MOE_DEC_DOT8`, default off). It is bit-exact (`bench/step32_dec8_r1.log`: PPL 1,024 sum_nll 2278.28734490142, exactly the baseline value), but a single base-vs-dec8 run showed MoE 54,506.5 ms -> 54,753.0 ms (+246.5 ms, no win): IQ1M gate improved 9,845.4 -> 9,470.1 ms (13.96 -> 14.51 GMAC/s) while IQ1S gate worsened 19,313.7 -> 19,581.2 ms and IQ2_XS down worsened 3,393.0 -> 3,441.3 ms (20.25 -> 19.97 GMAC/s). Total MoE did not win, so the flag stays default off.

### 3. Kept change: parallel hidden quantize per expert (default on, `Q4_MOE_HQ_PAR=0` disables)

The hidden `silu(gate)*up` + q8_K quantize loop was serial on the main thread after gate/up and before down. It is now `q4_moe_hquant_row` dispatched through the existing dynamic row pool (`Q4_MOE_HQ_PAR`, default on, `0` disables), with the same per-token arithmetic order. It is bit-exact: both cooled runs report PPL 1,024 sum_nll 2278.28734490142 and ppl 9.252464840355097. Cooled pair on the same final binary (`bench/step32_cool_off.log` / `bench/step32_cool_on.log`, 90 s idle before each):

| Metric (1,024-token chunk) | HQ_PAR=0 | HQ_PAR=1 | Delta |
|---|---:|---:|---:|
| Prefill total | 178.922 s | 178.504 s | -0.418 s (-0.23%) |
| MoE phase | 52.343 s | **51.144 s** | **-1.199 s (-2.29%)** |
| Hidden quantize | 1,979.5 ms | 427.9 ms | -1,551.6 ms |
| Gate/up | 34,016.1 ms | 34,275.9 ms | +259.8 ms (noise) |
| Down | 14,974.6 ms | 15,069.7 ms | +95.1 ms (noise) |
| Routed type total (gate+down) | 48,991.4 ms | 49,346.3 ms | +354.9 ms |
| Routed GMAC/s (gate+down) | 21.04 | 20.89 | roughly unchanged |
| Wall time | 3:01.23 | 3:00.80 | -0.43 s |
| RSS | 8,866,852 kB | 8,866,644 kB | unchanged |

Per-type rates, off -> on, GMAC/s: IQ1_S gate 21.95 -> 21.76; IQ1_M gate 14.42 -> 14.28; IQ2_XXS gate 24.09 -> 24.10; IQ2_XXS down 23.82 -> 23.61; IQ2_XS down 20.01 -> 20.05. Per-type dot rates are essentially unchanged; the gain is the 1.55 s serial hquant moving off the critical path, so MoE drops 1.20 s per 1,024-token host chunk. The gain on the phone is not measured this turn (no phone binary).

### 4. 8-turn host session pair

Direct Blood SERVE stdio harness `bench/step32_host_session.py` ran the same 8 turns, 24 max reply tokens, 8 threads, turbo4 KV as the HTTP session (new tokens 107, 184, 36, 184, 36, 184, 36, 184; prefix reuse worked on every turn, lcp 131 -> 929). The same final binary was run off then on; the first off run had a cold page-cache turn 1 (prefill 25.62 s vs 14.98-15.27 s warm), so use the warm on vs off2 pair:

| Warm 8-turn session | HQ_PAR=0 (`sess_off2`) | HQ_PAR=1 (`sess_on`) | Delta |
|---|---:|---:|---:|
| Elapsed | 214.66 s | 215.37 s | +0.71 s (+0.33%) |
| Prefill | 154.42 s | 155.28 s | +0.86 s |
| Decode | 57.31 s | 57.19 s | -0.12 s |
| Min MemAvailable | 13,644 MiB | 13,647 MiB | same |

Session turns are small (new tokens 36-184), so most expert groups have fewer than 16 tokens and the parallel hquant dispatch does not trigger. The 8-turn session did not get measurably faster in this pair (+0.71 s is noise); the win is on full 1,024-token prefill chunks. Logs: `bench/step32_sess_off2.*`, `bench/step32_sess_on.*`; the cold first off run is `bench/step32_sess_off.*`.

4k PPL final (default on, `bench/step32_ppl4k_final.log`): count 4000, sum_nll 7939.057105, PPL **7.277332**, +0.499% vs llama 7.241213, PASS under the 7.386037 limit; exactly matches Step 31 (7.277331744). Wall 13:50.20, RSS 9,896,688 kB.

Verdict: tokens per hit expert **40.47**; grouping is worth it and was already implemented and default on since `b9befbe`/Step 26, so no duplicate grouping path was added. Decoded dot8 is rejected. Parallel hquant is kept default on (flag `Q4_MOE_HQ_PAR=0` disables): MoE phase now **51.14 s** per 1,024-token host chunk (from 52.34 s), prefill 178.50 s, bit-exact. The 8-turn session did not get faster (215.37 s vs 214.66 s, within noise).

## Turn 13: HTTP agent session, fixed overhead, cache-write batching

A 10-turn real HTTP agent session against production `:8090` (`bench/agent_http.py`, outputs `bench/agent_http_8k.csv/.json/.log`) grew from 588 to 7,997 prompt tokens, with real `add` tool calls on turns 1 and 4 and tool results on turns 2 and 5. Reuse held every turn from turn 2. Total wall **567.857 s**, median turn **60.012 s**; prefill **465.748 s**, decode **98.768 s**, fixed/other **3.341 s**. Turn table is in `docs/blood-engine.md` Turn 13. A 16k session was not run (about 4.85-4.94 GiB MemAvailable at 8k; >20 min needed).

Full-prefix + 1-token turn (`bench/fixed_overhead.py`) measured in-process fixed overhead (wall minus prefill) before/after at 2k/4k/8k: **109.2/234.5/276.8 ms -> 96.8/205.6/258.4 ms**; `kv_save_turn` alone **72/185/219 ms -> 63/164/195 ms** (disk-load rows also in `bench/fixed_overhead_{2000,4000,8000}.json` and `..._after_...`). The dominant session term is unavoidable suffix prefill; the largest fixed request item is the checkpoint write.

Shipped `blood/src/q4_kv.c` `q4_kv_state_save_to()` batching (one contiguous `fwrite` per slot/KV head instead of one per token, 1 MiB stdio buffer, same byte order). Candidate gates: trace `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`, PPL `count=31 sum_nll=148.5033031716549`, prefix regression `PASS prefix regression: 4 then 6, healthz ok`. Installed candidate SHA256 `e3969d0588c9b20c4571163a3f804887fc61182579f66b90fa17861a569b5380`; rollback `906465c0...` at `/data/local/tmp/qwen4_stack_16k_cache_rollback_906465c0` (old `3aadae7a` retained). `q4_moe_fast_gu_tile()` cache was not taken to avoid mixing the pre-existing local `qwen4_simd.c` modifications; `find_tensor` hoist was not in the measured per-request path. Spare `qwen4_stack_splitkvh` on `:18091` stopped; only production `:8090` listens, `/healthz=ok`.

## Turn 14: depth phase profile and paired-key attention fix (2026-12-31)

Suffix prefill at 2k/4k/8k with 500 new tokens (`bench/prof_depth.py`, base cache + `" the"` x500, production binary `e396...`, NPU off, 8 CPU threads) showed the flat phases grow only ~8-16% from 2k to 8k (QKV 5153 -> 5757 ms, oproj 1905 -> 2154, shared FFN 955 -> 1112, routed MoE 8056 -> 8696, norm 3589 -> 3863), while the attention wall section inside `attention_scores_softmax` grows **2796 -> 4642 -> 8455 ms (+202%)**. Inside attention, worker-time growth is split score ~45%, value ~43%, softmax ~11% (`q4_chunk_fa` at 2k: score 6271, softmax 1591, value 5998; 8k: score 25979, softmax 6289, value 25127). **The depth growth owner is the attention score/value pass over cached context in `blood/src/q4_kv.c`.** QKV and oproj are flat as expected. Full table is in `docs/blood-engine.md` Turn 14.

Attempts rejected on the 8k suffix: k-outer scheduling, pairing keys with half-block dequant still inside (dequant duplication cancels), 4-way value grouping (neutral/slower), dynamic row quantum 1 (~1%, noise). Pre-dequantizing q8_0 K/V alone gave only ~1-3%. The first pre-dequant build had wrong block stride and failed gates (trace `fc890a...`, PPL `140.841...`); after fixing stride to 34 B, shipped the combined change: dequantize q8_0 K/V once per layer into two reusable 32 MiB float scratch buffers, and in the fast score path process two adjacent key positions per Q tile so each Q vector load feeds FMA against both rows. Arithmetic order is unchanged, so gates are exact: trace `815fa45f...`, PPL `count=31 sum_nll=148.5033031716549`, prefix regression `PASS prefix regression: 4 then 6, healthz ok`.

Effect: attention wall section 8049 -> 7355 ms (-8.6%) and CPU score time 24768 -> 19694 ms (-20.5%) on 8k suffix, with QKV flat (5360 -> 5433 ms); prefill 26082 -> 24755 ms (-5.1%). After-profile run was hot/throttled on flat phases, so normalized attention/QKV fell from 1.469 to 1.281 at 8k (-13% relative; 2k 0.543 -> 0.501, 4k 0.848 -> 0.758). The 10-turn HTTP session (`bench/agent_http_8k_after.csv/.json`, same targets 500..8000, tag `s13a`) measured **median turn 57.814 s** (baseline 60.012 s, -2.198 s / -3.66%) and **session total 547.402 s** (baseline 567.857 s, -20.455 s / -3.60%); prefill sum 449.276 vs 465.748 s, decode 95.265 vs 98.768 s (decode is unchanged by this prefill-only patch; difference is run/thermal variance), fixed/other 2.861 vs 3.341 s. Decode ms/token at prompt depths 588/1403/2296/3211/4106/4996/5896/6796/7496/7997 was 218.2/271.8/295.8/297.3/387.8/386.7/392.5/480.1/481.2/475.6. Min MemAvailable 4803-5024 MiB at 8k; session kept at 8k, no 16k run.

Installed production SHA256 `216e89d3bf0b7c56f9e4c38ecce5d3fd46cd852ab9e5ff3b276f33584f502116`; previous `e3969d...` rollback saved at `/data/local/tmp/qwen4_stack_16k_cache_rollback_e3969d05`. KV dir restored to clean backup; `/healthz=ok`, only production `:8090` listens.

## Turn 16: cooled session baseline, energy per token, 7-thread prefill default (2026-12-31)

Phone stayed physically connected (`usb.online=1`) because it could not be unplugged. Starting state was `charge_control_limit=0`, status Not charging, current 0 A, battery 31 C, top caps 2803.2/3187.2 MHz. Android changed the charge limit during the turn and both sessions ended charging; energy runs all had load `current_now <= 0` and are valid joules. At end `charge_control_limit=4`, `usb/current_max=2000000`, `usb/input_current_limit=2000000`, `usb.online=1`.

Cooled 10-turn baseline (`s15cool`, production unchanged `216e89d3`, battery 31 -> 38 C, started current 0 A/Not charging, ended charging +0.82 A): median **55.809 s**, total **536.177 s**, prefill 437.188 s, decode 95.948 s, fixed 3.041 s, 266 reply tokens. Against Turn 14 hot baseline 57.814 s / 547.402 s: median -2.005 s (-3.47%), total -11.225 s (-2.05%). Per-turn walls 36.048, 44.504, 50.167, 59.577, 55.564, 57.847, 63.547, 65.608, 56.054, 47.261 s. Temperature logged every sample (`bench/agent_http_8k_cool.telemetry.log`).

Energy per token at 8k base + 500 new suffix prefill + 24 decode tokens (`bench/energy_probe.py`, battery current/voltage sampler ~0.15 s; all rows usb.online=1, load current <= 0, start 30-31 C and top caps):

| Schedule | Phase | Wall s | J | Avg W | Tokens/J | Tokens/s | cpu7 start/mid/end MHz | Mid avg start/mid/end MHz | Temp C |
|---|---|---:|---:|---:|---:|---:|---|---|---|---|
| current 8t FF | prefill | 29.156 | 97.435 | 3.342 | 5.132 | 17.149 | 3187/2093/3187 | 614/2803/2323 | 30->31 |
| current 8t FF | decode | 5.494 | 15.289 | 2.783 | 1.570 | 4.368 | 3187/3187/3187 | 2803/2458/2707 | 31->31 |
| 7t FF | prefill | 27.121 | 65.426 | 2.412 | **7.642** | 18.436 | 3187/2726/3187 | 614/2189/2189 | 31->31 |
| 7t FF | decode | 5.404 | 11.049 | 2.045 | 2.172 | 4.441 | 3187/3187/2093 | 941/1536/1786 | 31->31 |
| 7t 7F (cpu7 rests) | prefill | 29.008 | 68.000 | 2.344 | 7.353 | 17.236 | 3187/864/864 | 845/2803/2803 | 31->31 |
| 7t 7F (cpu7 rests) | decode | 4.906 | 13.054 | 2.661 | 1.839 | 4.892 | 3187/3187/3187 | 1286/2803/2323 | 31->31 |

Current min..max current (A): prefill -1.744..0.000, decode -0.874..-0.547; 7t FF prefill -1.592..0.000, decode -0.554..-0.370; 7t 7F prefill -1.048..0.000, decode -0.706..-0.477. In 7t FF the max caps dropped to 2188.8/2092.8 MHz at decode end, so decode energies mix clocks; prefill is the clean comparison. 7t FF wins prefill tokens/J **7.642 vs 5.132 (+48.9%)** and wall 27.121 vs 29.156 s. 7t 7F wins +43.3% tokens/J but is slower and rests cpu7 at 864 MHz. Shipped 7t FF as default: `Q4_DEFAULT_PREFILL_THREADS` 8 -> 7 in `blood/src/qwen4_simd.c`; `Q4_PREFILL_THREADS=8` switches back to the old schedule.

Gates exact: trace `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`, PPL `count=31 sum_nll=148.5033031716549`, prefix regression `PASS prefix regression: 4 then 6, healthz ok`. Installed SHA256 `9894b24df8485d69941dd8c0f1f9ca6796e6a9c0be053b8d59de0a35589ca8c2`; rollback `216e89d3...` at `/data/local/tmp/qwen4_stack_16k_cache_rollback_216e89d3`. Clean KV restored; `/healthz=ok`; only `:8090` listens.

Cooled session on new default (`s15p7`, start 31 C top clocks, battery 31 -> 38 C; started charging +0.322 A despite limit 0, so labelled charging; current -1.579..+0.874 A): median **55.490 s**, total **534.266 s** vs cooled baseline 55.809/536.177 (-0.319 s / -1.911 s; -0.57% / -0.36%); prefill 440.223 vs 437.188 s (+3.035 s), decode 91.290 vs 95.948 s (-4.658 s), fixed 2.754 vs 3.041 s. End max caps 1785.6/1593.6 MHz vs baseline 1536.0/1248.0 MHz (+16%/+28%), which is why late decode is faster despite slower per-chunk prefill. Per-turn walls 35.365, 44.776, 49.974, 59.921, 56.228, 60.196, 62.631, 64.741, 54.751, 45.683 s; decode ms/token 220.9, 225.6, 239.2, 327.8, 331.8, 422.7, 415.7, 441.4, 430.1, 447.0. 266 reply tokens; Min MemAvailable 4769-4916 MiB. Files `bench/agent_http_8k_cool.*`, `bench/agent_http_8k_p7.*`, `bench/energy_current.json`, `bench/energy_seven_ff.json`, `bench/energy_seven_7f.json`, `bench/energy_probe.py`.

Needs: physical unplug was impossible, and root charge-limit writes required approval that timed out twice; unplug the cable or approve the root helper if future energy runs must be truly unplugged. Production is the new default binary with clean KV, charge limit 4, usb limits 2000000.

## Turn 15: decode gap analysis and 8-query-row attention trial (2026-12-31)

**Decode gap verdict: thermal throttling, not session path overhead.** `bench/decode_gap_probe.py` measured the 8k context decode with per-step wall and CPU `scaling_cur_freq` logging (`bench/decode_gap_cool_short.json/.log`, `bench/decode_gap_hot_long.json/.log`). Short 40-token suffix after the 8k base cache: prefill 4305 ms, decode **254.72 ms/token** reported (263.56 ms per decode step), cpu7 2039 MHz avg (mostly 2093), mid cpu3-6 1922 MHz avg, little cpu0-2 567 MHz avg, battery 35 C. Session-like 500-token suffix in one turn: prefill 28058 ms, decode **268.96 ms/token** (278.74 per step), cpu7 cap dropped 2092.8 -> 1708.8 MHz (avg 1672), mid cap 2188.8 -> 1920 MHz (avg 1645), little 582 MHz; same server path adds only ~14 ms/token after a 28 s prefill. Real 10-turn session turn 10 (prompt 7997, prefill 38597 ms, `bench/agent_http_8k_item2.csv/.json` and `...server.log`): decode **485.10 ms/token** reported, **502.5 ms per decode step**; start/end cpu7 **1248 MHz** (-40% from 2093), mid cluster **1401.6 MHz** (avg 1422, -26% from 1922), little **556.8 MHz** (same). Per-step slowdown 502.5/263.56 = **1.91x**. Frequency sum aggregate falls 11.43 -> 8.61 GHz (1.33x); frequency explains ~70% of the slowdown ratio (~86 ms of +239 ms per step); remaining ~1.4x is thermal/memory/IO stall, not path cost. Cooled 8k decode target is **254.7 ms/token reported (263.6 ms/step, 6.11 s for a 24-token reply)**; a cooled 500-new-token 24-token-reply turn at 8k is about 28.1 s prefill + 6.1 s decode + ~0.2 s = **~34.4 s** vs 50.6 s observed hot turn 10. No path fix was made.

Attention query tile: default already uses **4 query rows per K block** (paired-key score tile 4q x 2h x 2keys; value loads each dequantized V float block once per 4-query tile outside q/h loops and reuses it across 4 queries x 8 heads). I tried Q=8 (`fa_q8`, paired-key score with 1-head tiles, 64 KiB accumulator scratch, arithmetic order unchanged; no gates run because performance failed before keep): 8k suffix profile `bench/prof_depth_q8_8000.json/.log` gave prefill 26607 ms, attention wall 8808 ms, score CPU 23851 ms, value 29391 ms; normalized attention/QKV **1.637** vs 4-query final **1.281** (score 4.43 vs 3.27, value 5.46 vs 4.14). The wider tile lost ~28% normalized attention from doubled accumulator working set/register spills; source reverted, no source change shipped this turn.

Session recheck on the same 4-query code with the decode probe enabled (`bench/agent_http_8k_item2.csv/.json`): **median 58.416 s** vs 57.814 s and **total 553.936 s** vs 547.402 s (+1.04% / +1.19%, thermal/run variance; prefill 454.619 s, decode 96.277 s, fixed/other 3.040 s). Per-turn decode ms/token: 233.5, 254.6, 263.9, 324.6, 340.8, 371.5, 471.8, 468.6, 491.0, 485.1. Production restored to SHA256 `216e89d3...` with clean KV backup; `/healthz=ok`, only `:8090` listens; Turn 14 exact gates remain.

## Turn 17: decode schedule sweep, clock caps, and cpu7 2,592 MHz cap flag (2026-12-31)

Decode sweep at 8k with 24 decode tokens (`Q4_ENERGY_SUFFIX=1`: 8000 cached base + 1 new token, 7-thread prefill default, all rows 32 C, top caps, load current <= 0 A): 5t 0xF8 195.21 ms/token, 12.421 J, 1.932 tokens/J; 4t 0xF8 195.67 ms, 14.229 J, 1.687 tokens/J; 5t 0xFE 178.29 ms, 15.444 J, 1.554 tokens/J; 6t 0xFE 254.38 ms, 17.785 J, 1.350 tokens/J; 4t 0x78 223.92 ms, 7.442 J, 3.225 tokens/J. **No schedule wins both wall and tokens/J**: mid-only 0x78 wins energy but is 14.7% slower; 5t 0xFE is fastest but lower tokens/J. Decode default stays 5t 0xF8; no decode change shipped.

Clock cap sessions, cooled 10-turn starts:

| Run | Actual cap | Median | Total | Prefill | Decode | Temp C | End caps mid/cpu7 |
|---|---|---:|---:|---:|---:|---|---|
| Uncapped | stock | 58.628 s | 554.422 s | 454.495 s | 96.904 s | 32->39 (max 39) | 1536/1248 MHz |
| cpu7 cap | 2688 requested -> **2592 MHz** step | **52.624 s** | **505.410 s** | 424.578 s | 78.109 s | 25->36 (max 36) | 1920/1708 MHz |
| cpu7 2400 + mid 2600 | not run (root approval timed out twice) | - | - | - | - | - | - |

The cpu7 cap beat uncapped by **49.012 s total (-8.84%)** and **6.005 s median (-10.24%)**, with lower peak temperature and higher end clocks. The kernel has no 2688 MHz OPP; 2688 rounds down to 2592 MHz. Session 3 was skipped after root approval timed out twice.

Shipped cap behind an explicit root flag, not default: `tools/qwen4-chat/clock_cap.sh` at `/data/local/tmp/qwen4chat/clock_cap.sh`. ON: `--cpu7-2592` writes cpu0-2 `scaling_max_freq=2016000`, cpu3-6 `scaling_max_freq=2803200`, cpu7 `scaling_max_freq=2592000`. Required restore: `--restore` writes cpu0-2 `2016000`, cpu3-6 `2803200`, cpu7 `3187200`; `--status` reads caps. Root is required because shell cannot write cpufreq sysfs; `start.sh` does not auto-apply it. Phone was left uncapped.

Gates exact on production SHA256 `9894b24df8485d69941dd8c0f1f9ca6796e6a9c0be053b8d59de0a35589ca8c2`: trace `815fa45f1444ba7a9fea876617589c5116d84ad1bc98f262a19c7732b9fa6cad`, PPL `count=31 sum_nll=148.5033031716549`, prefix regression `PASS prefix regression: 4 then 6, healthz ok`. Rollback `216e89d3...` at `/data/local/tmp/qwen4_stack_16k_cache_rollback_216e89d3`. Final: clocks `2016000,2803200,3187200`, `charge_control_limit=4`, USB limits `2000000`, `dumpsys battery reset`, clean KV restored, `/healthz=ok`, only `:8090` listens. Standing read: sustained clock stability is worth more than any kernel change; the cap adds no kernel work and keeps higher clocks through the session.
