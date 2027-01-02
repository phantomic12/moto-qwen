# Qwen4 A agent session at 32k / 64k / 128k (2027-01-02)

Goal: one realistic multi-turn coding-agent session per context size, with
fresh q8_0 KV and a separate maxseq A binary on a spare port. Production A on
`:8090` (`kv_a`) was left running untouched.

Outcome: **32k completed (10 turns, 28,157 prompt tokens, recall correct).**
**64k and 128k were not run.** The 32k session took 70.1 min wall; after 20k
tokens prefill ran at about 5.5-5.9 new tok/s. A 64k session needs roughly
3-4 h and 128k much longer, so the test stopped after 32k as instructed.

## Table 1. Session summary, side by side

| Item | 32k | 64k | 128k |
|---|---|---:|---:|
| Status | **completed, 10 turns** | not run | not run |
| Binary | `qwen4_stack_r4_32k` (sha256 `f19fd0843dabf9a87ca2b91e3da9d5e7fd4f4c8bea36c2fa8923112e38fa67f7`) | `qwen4_stack_r4_64k` built, not run | `qwen4_stack_r4_128k` built, not run |
| maxseq | 32768 | 65536 | 131072 |
| KV | fresh `kv_agent32`, q8_0 | not allocated for a session | not allocated for a session |
| Start battery temperature | **31.0 °C** | - | - |
| Peak battery temperature | **40.0 °C** | - | - |
| Final prompt tokens | **28,157** (86% of maxseq; toward 32k) | - | - |
| Session wall time | **4,207.9 s (70.1 min)** | - | - |
| Peak RSS / VmHWM | **4,603 / 4,620 MiB** | - | - |
| Minimum MemAvailable | **3,646 MiB** | - | - |
| Prefix reuse | yes, turns 2-10 (`lcp == cached`) | - | - |
| Recall turn (turn 10) | **correct** | - | - |
| Thermal service status | 0 on all turns | - | - |
| Clock limiting observed | yes (see Table 3) | - | - |

Session setup: `Q4_ACCEL=off`, all NPU flags 0, `Q4_PREFILL_BATCH=1024`,
`Q4_THREADS=4`, `Q4_GPU_LWS=64`, `Q4_GPU_TB=4`, `Q4_KV=q8_0`, spare port
`127.0.0.1:18081`. The session was a 10-turn coding-agent loop on
`src/pricing/apply_promo_v7.py`: original file and task, pytest output, rules
and legacy modules, checkout log, review comments, config/docs, wider test
matrix, coverage log and final integration notes, ending with a question that
required the original function name, first new discount code and floor value
from turn 1. The final answer was: `The original function name was
apply_promo_v7, the first new discount code was SAVE10, and the floor value was
0.`

## Table 2. Per-turn numbers (32k session; 64k/128k not run)

Prefill tok/s is new tokens / prefill time. TTFT is server first-token time
(encode + prefill + first token). Decode tok/s excludes TTFT. Wall is HTTP wall.

| Turn | Kind | Prompt tokens | New tokens | Reuse | TTFT s | Prefill new tok/s | Decode tok/s | Wall s | Reply tokens | Peak RSS MiB | Min Mem MiB | Peak temp °C | Recall |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | first task | 245 | 245 | no | 22.859 | 10.74 | 3.055 | 64.82 | 128 | 4,533 | 4,557 | 32.0 | - |
| 2 | pytest tool | 21,016 | 20,771 | yes | 2,678.668 | 7.75 | 0.736 | 2,683.08 | 4 | 4,603 | 3,758 | 40.0 | - |
| 3 | code tool | 21,161 | 145 | yes | 32.996 | 4.40 | 1.224 | 61.05 | 35 | 4,381 | 4,028 | 40.0 | - |
| 4 | log tool | 21,425 | 264 | yes | 50.807 | 5.20 | 1.159 | 65.82 | 18 | 4,322 | 4,044 | 40.0 | - |
| 5 | review user | 21,566 | 141 | yes | 32.723 | 4.32 | 1.250 | 61.04 | 36 | 4,401 | 4,079 | 40.0 | - |
| 6 | code tool | 21,739 | 173 | yes | 37.510 | 4.62 | 1.241 | 57.19 | 25 | 4,358 | 4,028 | 40.0 | - |
| 7 | pytest tool | 23,165 | 1,426 | yes | 241.003 | 5.92 | 1.053 | 254.67 | 15 | 4,522 | 3,753 | 40.0 | - |
| 8 | log tool | 26,646 | 3,481 | yes | 607.397 | 5.73 | 1.094 | 628.84 | 24 | 4,445 | 3,689 | 40.0 | - |
| 9 | review user | 28,080 | 1,434 | yes | 262.772 | 5.46 | 1.038 | 280.52 | 19 | 4,344 | 3,646 | 40.0 | - |
| 10 | recall user | 28,157 | 77 | yes | 23.638 | 3.26 | 1.081 | 50.82 | 30 | 4,371 | 3,968 | 40.0 | **yes** |

Notes: turn 1 generated a 128-token truncated function edit starting with the
old code, not the finished change; later turns were short status/test answers
and one turn 9 answer said SAVE10/VIP20 still need a regression test. The
large turn 2 prefill (20,771 new tokens) came from the first context block
tokenizing at about 5.6 tokens per generated word; later turns were smaller.
Prefix reuse was true on turns 2-10 and the long-range recall answer was exact.
Logs/transcripts: `bench/128k_agent/agent_32k_turns.csv`,
`transcript_32k.txt`, `transcript_32k.jsonl`, `server_32k.log`,
`summary_32k.json`, `run_32k.out`.

## Table 3. Memory, temperature, throttling and limits, side by side

| Item | 32k | 64k | 128k |
|---|---:|---:|---:|
| q8_0 KV footprint (10,880 B/token) | ~306 MiB at 28,157 tok (~340 MiB at 32k) | ~680 MiB | ~1.36 GiB |
| Measured peak RSS / VmHWM | 4,603 / 4,620 MiB | - | - |
| Measured minimum MemAvailable | 3,646 MiB | - | - |
| Estimated headroom with q8_0 KV if model RSS is unchanged | ~3.6 GiB | ~3.2 GiB | ~2.6 GiB (not measured) |
| Peak battery / back / front temperature | 40.0 / 40.3 / 40.8 °C | - | - |
| Thermal service status | 0 (no reported thermal status change) | - | - |
| CPU clock limiting | **yes**: scaling_max_freq cpu0/cpu4/cpu7 = 1.670/1.536/1.248 GHz vs cpuinfo_max 2.016/2.803/3.187 GHz | - | - |
| Recall result | correct (`apply_promo_v7`, `SAVE10`, floor `0`) | - | - |
| Usability | works, but slow (70 min session; 45 min turn 2) | not tested; estimated 3-4 h at measured speed | not tested; estimated much longer |

q4_0 KV was **not used and not tested**; q8_0 did not run out of headroom at
32k, so the fallback gate/PPL was not needed. turbo4 was not used.

## Plain statement: what an agent loop can and cannot do on this phone today

- **Can:** keep a real 10-turn coding-agent loop in one context with correct
  prefix reuse, keep the 32k session in memory alongside production A, and
  answer a recall question about turn 1 from 28k tokens of history.
- **Cannot:** run long-context prefill at interactive speed. At 21k-28k
  prompt tokens, new prefill runs at about 5.5-5.9 tok/s; one 20.8k-token turn
  took 44.6 min, one 3.5k-token turn took 10.1 min. A 64k or 128k session is a
  multi-hour job, and the CPU clock limit is active by 32k.
- **Memory is not the first wall at 32k:** 3.6 GiB stayed available and peak
  RSS was 4.6 GiB. Estimated q8_0 headroom at 128k is still ~2.6 GiB, but that
  is an estimate; 64k and 128k were not run, so no OOM or quality break was
  observed at those sizes.
- **Throttling:** battery reached 40 °C; Android thermal status stayed 0, but
  scaling_max_freq was capped well below cpuinfo_max, so the phone was clock
  limited. No clock cap was set by this test.
