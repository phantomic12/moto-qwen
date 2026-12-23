# Motorola Edge+ 2023 phone KV-paged results

Date: 2026-12-23. Phone: Motorola Edge+ 2023 (`ZY22JH55BV` USB, `192.168.1.147:5555`
Wi-Fi), ~7.1 GiB usable RAM, 431 GB free. Model: Qwen4-35B-A3B-UD-IQ1_S (2 files),
`-ngl 0`, 4 compute threads, `-lv 4`, `--fit off --no-mmproj --no-warmup --reasoning
off --temp 0 --seed 1`, expert pager 2500 MiB (LRU unless LFU tested), 8 workers.
Before each run: force-stop, wait for `load1 < 1.0` and CPU <= 47 C, drop caches,
clear logcat, set `oom_score_adj=-1000`. Every run saw `kills` from `lmkd` logcat,
swap from `/proc/<pid>/status` sampling. Raw logs and CSVs are in this directory.

Paged env used for all paged runs:
`LLAMA_KV_PAGED=1 LLAMA_KV_PAGED_DIR=/data/local/tmp/qwen4/kvspill
LLAMA_KV_PAGED_HOT_MB=32 LLAMA_KV_PAGED_INDEXER_HOT_MB=16 LLAMA_KV_PAGED_SINK=4
LLAMA_KV_PAGED_TOPK=<K> LLAMA_KV_PAGED_INDEXER_COMPACT=1`

## Batch 2: depth, 32k dense vs paged, 65k and 128k fit

All `q4_0` KV. `base32_*` and `fit*` used the short agent-replay prompt
(`short_session.txt`); `d*` used the full agent prompt at that depth.

| Run | ctx | KV | Wall s | Prompt t/s | Gen t/s | Peak RSS MiB | Low avail MiB | Max swap MiB | Kills | Exit |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base32_dense_q4_0 | 32768 | dense | 355.8 | 11.8 | 4.1 | 4577.1 | 509.6 | 586.6 | 0 | 0 |
| base32_paged_k64_q4_0 | 32768 | paged K64 | 381.1 | 11.0 | 4.2 | 4590.4 | 573.1 | 399.9 | 0 | 0 |
| fit65_paged_k64_q4_0 | 65536 | paged K64 | 377.9 | 11.1 | 4.2 | 4440.0 | 503.8 | 2378.8 | 8 | 0 |
| fit128_paged_k64_q4_0 | 131072 | paged K64 | 362.4 | 11.6 | 4.0 | 4630.4 | 568.0 | 425.4 | 0 | 0 |
| d4k_q4_0_k64 | 16384 | paged K64 | 316.7 | 12.8 | 4.9 | 4693.0 | 492.9 | 71.4 | 0 | 0 |
| d16k_q4_0_k64 | 16384 | paged K64 | 1466.1 | 11.0 | 4.1 | 4595.1 | 512.4 | 532.3 | 0 | 0 |
| d32k_q4_0_k64 | 32768 | paged K64 | 3170.0 | 10.1 | 3.9 | 4628.6 | 409.6 | 3112.2 | 3 | 0 |

- 32k dense vs paged K64: dense KV allocation is 225.0 MiB (180 MiB attention +
  45 MiB indexer CPU buffers); paged uses 47.97 MiB hot + 6.33 MiB compact CPU =
  54.30 MiB logical, saving 170.7 MiB. On this short prompt measured peak RSS did
  not drop (4590.4 vs 4577.1 MiB, noise), but low available RAM was 63.5 MiB
  higher and max swap 187 MiB lower (399.9 vs 586.6 MiB). Both had 0 kills and
  produced the same answer text.
- 65k fit ran with short prompt; it had 8 LMK kills and 2378.8 MiB swap.
- 128k fit exited 0 with 0 kills and 425.4 MiB swap, but it only prefilled the
  short (~4k-token) context, not a 128k prompt. It is an allocation-fit result,
  not proof that a full 128k prompt is safe.

## Step 3: K sweep at ctx 32768 (`q4_0` KV, short prompt)

Paged hot budgets are `HOT_MB=32 + INDEXER_HOT_MB=16`; top-K sets a floor on
hot capacity. At `K=64/128/256`, hot stays 31.99+15.98 = 47.97 MiB. At `K=2048`
(all 2048 blocks), hot max becomes 240+80 = 320.00 MiB. Dense `q4_0` KV at 32k
is 225.00 MiB. Compact CPU buffer is 6.33 MiB for all.

| K | Blocks | Hot attn+idx MiB | Compact MiB | Paged logical/spill MiB | Freed KV vs dense MiB | Extra expert slots/layer | Prompt t/s | Gen t/s | Peak RSS MiB | Low avail MiB | Max swap MiB | Kills | Exit |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 2048 | 31.99+15.98 | 6.33 | 240/80 | 170.7 | +6.2 (~248 total) | 11.0 | 4.2 | 4590.4 | 573.1 | 399.9 | 0 | 0 |
| 128 | 2048 | 31.99+15.98 | 6.33 | 240/80 | 170.7 | +6.2 (~248 total) | 11.2 | 4.0 | 4629.9 | 510.6 | 0.0 | 0 | 0 |
| 256 | 2048 | 31.99+15.98 | 6.33 | 240/80 | 170.7 | +6.2 (~248 total) | 11.2 | 3.9 | 4706.1 | 537.6 | 0.0 | 0 | 0 |
| 2048 | 2048 | 240.00+80.00 | 6.33 | 240/80 | -101.3 | 0 (costs ~3.7/layer) | 11.3 | 4.0 | 4526.9 | 574.0 | 461.8 | 0 | 0 |

Largest K that still fits at 32k is **2048** (0 kills, exit 0), but 2048 is all
2048 blocks and gives no RAM saving: hot 320 + compact 6.33 = 326.33 MiB is
101.3 MiB more than dense 225 MiB. K above 2048 caps at the block count. The
memory-saving K choices are 64, 128, 256 (same hot floor): all fit with 0 kills.
The slot count uses the measured LFU whole-expert capacity from
`pager-lfu` log: 90 slots/layer in pool_mib 2480.6 => 27.56 MiB per extra slot
across all 40 layers (170.7 / 27.56 = 6.2 slots/layer, ~248 total). With the LRU
tensor-slice stride 303104 B, 170.7 MiB is ~577 extra slices = ~4.8 slices/layer
(~193 total); LRU still pools slices across 120 tensors with 8648 slots.
Measured peak RSS varies between runs (4527-4706 MiB) and does not show a clean
per-K trend; logical KV allocation is the reliable difference. K=2048 on a full
32k prompt would touch all hot blocks and is not expected to help memory.
K=64 is chosen for the full settings because it had the lowest swap in this
sweep and the same hot footprint.

## Step 5: LFU vs LRU (ctx 16384, 64 generated tokens, `q4_0`, K64 compact)

Same prompt `short.txt` (`Write a Python function is_palindrome.`), 3 repeats
each. LFU run via `LLAMA_PAGER_LFU=1`. Values are per-repeat and median.

| Policy | Prompt t/s (r1/r2/r3, med) | Gen t/s (r1/r2/r3, med) | Peak RSS med MiB | Low avail med MiB | Max swap MiB | Kills | Wall med s | Hit rate | Read bytes | Cache |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| LRU | 8.9/9.4/9.3, **9.3** | 5.8/3.6/3.6, **3.6** | 3982.1 | 1024 | 0 | 0 | 26.0 | 0.789 | 4,185,030,656 | 8648 slices |
| LFU | 5.4/6.0/7.0, **6.0** | 2.6/2.0/2.1, **2.1** | 4374.7 | 603 | 0 | 0 | 39.5 | 0.755 | 4,417,642,496 | 3600 (90/layer), pool 2480.6 MiB |

LFU was slower (median gen 2.1 vs 3.6 t/s; prompt 6.0 vs 9.3 t/s), used ~393 MiB
more peak RSS, had lower hit rate (0.755 vs 0.789), and read 232 MiB more in 3
runs. LRU wins. (LRU r1 gen 5.8 is an outlier; r2/r3 were 3.6.)

## Step 6: two-turn agent-style prompt (`agent2_best_lru`)

Best setting: paged compact K64, `q4_0` KV, ctx 16384, LRU 2500 MiB, 4 threads,
64 tokens.

- Prompt 9.9 t/s, generation 5.5 t/s, wall 34.5 s, peak RSS 4323.1 MiB, low
  avail 654.3 MiB, max swap 0, kills 0, exit 0.
- Output begins with one valid tool call:
  `<tool_call> <function=edit_file> <parameter=path> app/parser.py ...
  <parameter=old_string> def parse_amount(text): ... return -int(text[1:-1`
  and stops at the 64-token cap.
- Check: clean. No repeated text loop, no invented test output, no extra or
  malformed tool calls. The answer is cut mid edit-string by the token limit, so
  full edit correctness is not judged.

## Short f16 KV K64 runs (batch 1, ctx 512)

Medians of 3 repeats (r1-r3) at K64, f16 KV, LRU 2500 MiB:

| Prompt tokens | Prompt t/s med | Gen t/s med | Kills | Answer |
|---:|---:|---:|---:|---|
| 16 | 11.2 | 5.9 | 0 | coherent `is_palindrome` |
| 64 | 11.3 | 5.9 | 0 | coherent `is_palindrome` (one prompt outlier 1.0 t/s on r2) |
| 128 | 11.1 | 6.2 | 0 | coherent `is_palindrome` |

## Safety verdict on 7.1 GiB RAM

- **Safe:** contexts up to 16k with paged compact K64, `q4_0` KV, 4 threads,
  LRU 2500 MiB pager. 4k full prompt: 0 kills, 71 MiB swap, 493 MiB low avail.
  16k full prompt: 0 kills, 532 MiB swap, 512 MiB low avail. 4k is comfortable;
  16k is usable but already swaps ~0.5 GiB and has only ~0.5 GiB available, so
  close other apps.
- **Not safe:** 32k full prompt uses 3.1 GiB swap and got 3 LMK kills; 65k fit
  got 8 LMK kills with 2.4 GiB swap. 128k fit only ran a ~4k-token prompt
  (0 kills, 425 MiB swap) and is not a full 128k proof; a full 128k prompt is
  expected to be worse than 32k. Under memory pressure from another app on
  7.1 GiB, 32k/65k/128k will be killed first. The dense 32k short-prompt baseline
  had no kills here only because it did not fill the 32k context.

## Recommended default settings

- Context: `-c 16384` max safe (use 4096 for headroom). Do not default to 32768
  or higher on this phone.
- KV: `-ctk q4_0 -ctv q4_0` (f16 only for tiny test contexts).
- Paged KV: `LLAMA_KV_PAGED=1`, `LLAMA_KV_PAGED_INDEXER_COMPACT=1`, `TOPK=64`,
  `SINK=4`, `HOT_MB=32`, `INDEXER_HOT_MB=16`, spill dir on fast local storage
  (not shared storage).
- Expert pager: 2500 MiB, LRU (`LLAMA_PAGER_LFU=0`), 8 workers, 4 compute threads.
- `-ngl 0 --fit off --no-mmproj --no-warmup`, reasoning off for plain tests.

## Endpoints

- Best full setting: paged compact K64 LRU 2500 MiB, `q4_0` KV, `-c 16384`,
  `-t 4` (safe full prompt).
- Decode at 32k full prompt: 3.9 t/s (3 LMK kills, 3112 MiB swap). Decode at
  largest context that held full prompt (16k): 4.1 t/s (0 kills, 532 MiB swap).
  4k full prompt: 4.9 t/s (0 kills, 71 MiB swap).
- 128k fit short prompt: 4.0 t/s, 0 kills, 425 MiB swap, but only ~4k tokens
  prefilled.
- LFU vs LRU: LRU wins (median gen 3.6 vs 2.1 t/s; 3982 vs 4375 MiB peak).
- Agent two-turn output: clean.
