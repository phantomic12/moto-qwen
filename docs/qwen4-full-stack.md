# Qwen4 full-stack scalar forward pass

Date: 2026-12-23. Scope: run the full Qwen4-35B-A3B UD-IQ1_S model in Blood at
f32 with a scalar path, from the phone node's chat template through logits and
greedy generation, and compare with llama.cpp on the same two GGUF shards.

## What runs

- Both shards are mapped read-only (`mmap_ro_os`). The 11.5 GB PLE n-gram table
  in shard 2 is read by row only (16 IQ4_NL rows, 72 bytes each, per token).
- Main stack: 40 blocks (`blk.0`..`blk.39`) plus the final hyper-connection
  output mixer (`output_hc_*`) and `output.weight` Q4_K head. The GGUF has 41
  block slots; `blk.40` and its `nextn.*` tensors are the MTP draft block.
  llama.cpp's main graph has `hparams.n_layer() = 41 - 1 = 40`, so the main
  logits reference does not run block 40. Blood matches that graph.
- Recurrent layers (30): gated delta net, SSM conv histories and delta states
  are kept per layer in f32; PLE runs at layer 1.
- Full-attention layers (10): 3, 7, 11, 15, 19, 23, 27, 31, 35, 39. Q/K/V use
  the packed Q+gate layout (`attn_q` outputs 512 per head: 256 query + 256
  gate), RMSNorm per 256-dim head, IM-RoPE (for text tokens with one position
  this is NeoX RoPE on the first 64 dims with theta 1e7), 16 query heads / 2 KV
  heads, causal attention, per-head sigmoid gate, then `attn_output`.
- For prompts of at most 2048 tokens every QSA pool block is selected by the
  top-k indexer (`indexer_top_k / compress_ratio = 2048 / 4 = 512` pools), so
  the QSA selection equals full causal attention. The indexer was therefore
  not needed for these 31-token and 88-token prompts.
- Added scalar IQ1_M and IQ2_XS x q8_K dot kernels and the IQ2_XS grid for the
  expert layers whose quant types change from layer 24 and layer 32.
- Added `tools/qwen4_ref.cpp`: llama.cpp reference for the same rendered phone
  prompt template, saving prompt/gen logits and greedy ids.
- Blood also implements the same prompt tokenizer; both prompts matched
  llama.cpp token ids exactly (31/31 and 88/88).

## Phone chat template prompts

Both prompts use the embedded phone template with `reasoning_effort=off`,
`preserve_thinking=false`, `add_generation_prompt=true`:

Short: `What is 2+2?` (31 prompt tokens)
- Blood prompt top-5: `17:17.954544  332:17.326206  19:17.172096  760:16.902845  2:14.045914`
- llama.cpp prompt top-5: `17:17.9724  760:17.03743  19:16.892078  332:16.316364  2:15.330969`
- Argmax: Blood `17`, llama.cpp `17` (match). Max abs logit difference over all
  248,320 logits: `2.706359`.
- 8 greedy ids: Blood `17 10 17 283 220 19 13 271`, llama.cpp
  `17 478 220 17 283 220 19 248046`. Matches: `1/8`.
- First difference: generated index 1 (second token), Blood `10` vs llama.cpp
  `478`. At that step llama.cpp margin `478 - 10 = 0.60915565`; Blood margin
  `10 - 478 = 0.25201988`; max abs logit difference at that step `3.3946543`.
  Later ids are generated from different input tokens after this first tie-like
  flip, so only the first difference is a direct logit comparison.

Long: `Please explain, in clear and simple words, why the sky appears blue...`
(88 prompt tokens, about 100-token prompt)
- Blood prompt top-5: `29108:19.476042  760:17.806374  332:16.799753  24875:16.534496  44414:15.91164`
- llama.cpp prompt top-5: `29108:18.231268  760:17.057512  24875:16.519032  44414:15.769743  332:15.220921`
- Argmax: Blood `29108`, llama.cpp `29108` (match). Max abs logit difference:
  `2.7359986`.
- 8 greedy ids: Blood `29108 4009 5435 1599 7736 13 46373 3594`, llama.cpp
  `29108 4009 5435 660 7736 13 1577 424`. Matches: `5/8`.
- First difference: generated index 3, Blood `1599` vs llama.cpp `660`. At
  that step llama.cpp margin `660 - 1599 = 0.60464096`; Blood margin
  `1599 - 660 = 0.047836304`; max abs logit difference `2.7046795`.

The first differences in both prompts have very small margins (about 0.6 in
llama.cpp, 0.05-0.25 in Blood), consistent with the half-integer quantisation
ties seen from layer 1 growing over the 40-layer stack. Prompt argmax matched
in both prompts.

## Timing and memory (host, single-threaded scalar, release build)

- Short prompt-only (31 prompt tokens): `162.75 s` wall, `162.20 s` user,
  peak RSS `4,619,368 kB` (`4.41 GiB`). Prompt processing:
  `162.75 / 31 = 5.25 s/token` (`5250 ms/prompt token`).
- Short prompt + 7 decode forwards (8 ids): `202.39 s` wall, peak RSS
  `4,898,968 kB` (`4.67 GiB`). Decode estimate:
  `(202.39 - 162.75) / 7 = 5.663 s/token` (`5663 ms/generated token`).
- Long prompt + 7 decode forwards (88 prompt + 7 decode forwards = 95):
  `503.71 s` wall (`501.36 s` user), average `5.30 s/forward`, peak RSS
  `6,328,576 kB` (`6.04 GiB`).
- Memory note: RSS is dominated by resident read-only mmap pages of touched
  expert weights retained in the process; the 11.5 GB PLE table is touched
  only on the rows read and is not paged in whole.

## What is still needed before this can serve the phone

- Speed: ~5.5 s/token scalar is far too slow; needs SIMD/parallel kernels and
  the existing pager/expert cache path.
- Dynamic chat template rendering (these runs use the exact phone template
  strings; the tokenizer is already matched) and streaming/sampling controls.
- QSA indexer path for prompts beyond the top-k budget (over 2048 tokens at
  ratio 4) and KV/indexer cache management for the phone's 12k context with
  q4_0 KV.
- MTP/nextn draft block (`blk.40`) if speculative decoding is wanted.
- PLE/expert page eviction and memory accounting on the phone; host RSS rises
  as touched expert pages stay resident.
- Phone serving integration (server/pager, state persistence, multi-turn
  prompt handling, batching).

## Phone chat end to end (Blood, no external tokenizer)

Blood now serves a plain-text chat request on the phone. `qwen4_chat` runs a
`SERVE` mode as a persistent child of a small static arm64 Go server
(`qwen4-chat-server`); the Blood child reads the user turn from stdin, renders
the model's own chat template, tokenizes it with the in-BM Blood tokenizer,
runs prefill and greedy decode, and returns detokenized text plus timings over
a length-prefixed stdout frame.

- Template: read from GGUF metadata `tokenizer.chat_template` (11,373 bytes on
the phone); the renderer extracts the system/user/assistant markers, reasoning
off text, think tags, and end-of-turn stop text from that template. If the
template is absent or not the expected Qwen form, Blood logs
`chat_template: model template unreadable or not the expected Qwen form;
falling back to Qwen text form` and uses the Qwen text form. The loaded log on
the phone was `chat_template: loaded 11373 bytes from model`.
- Tokenizer: the same phone path returns `prompt_tokens` 31 for `What is
  2+2?` and 88 for the `tools/qwen4_prompt_long.txt` user turn, matching the
  existing 31/31 and 88/88 tokenizer evidence (exact token-id checks are in
  `docs/qwen4-in-blood.md` and `docs/qwen4-full-stack.md`). No external
  tokenizer step is used.
- Context: Blood `MAXSEQ` expanded from 256 to 4096; K is stored
  position-major so the attention dot product over `d` is contiguous. Long
  prompts use the same full-attention path; no QSA indexer path is present.
- Server: `tools/qwen4-chat/` (`main.go`, `go.mod`, `start.sh`, `stop.sh`),
  built with `GOOS=linux GOARCH=arm64 CGO_ENABLED=0`. One `POST /chat` with
  `{"prompt": "...", "max_tokens": N}` returns JSON with `reply`, `tokens`,
  `ms`, `first_token_ms`, `prompt_tokens`, `prefill_ms`, `encode_ms`,
  `tokens_per_s`, and `prefill_tokens_per_s`; `GET /healthz` returns `ok`.
- Phone install: binaries and scripts under `/data/local/tmp/qwen4chat/`;
  start/stop with `/data/local/tmp/qwen4chat/start.sh` and `stop.sh` using
  `/data/local/tmp/qwen4chat/qwen4-chat.pid` and port **8090** (verified free;
  the existing llama-server-pager on 8080 and boot-ai-proxy on 8000 were left
  running, PID 6777/6799). The server binds `0.0.0.0:8090`.

Three real curl requests after the build was pushed and started (greedy,
max_tokens as noted):

| # | From | Prompt (tokens) | Reply | Tokens | ms | First token ms | Prefill ms | Curl wall s |
|---|---|---|---|---:|---:|---:|---:|---:|
| 1 | Phone `127.0.0.1:8090` | `What is 2+2?` (31) | `2+2 = 4` | 6 | 23910.871 | 19974.337 | 19899.308 | 23.978 |
| 2 | Phone `127.0.0.1:8090` | `Say hello in one short sentence.` (31) | `Hello!` | 2 | 20210.777 | 19306.201 | 19276.107 | 20.250 |
| 3 | PC `192.168.1.147:8090` (phone wlan0 LAN; hotspot path not reachable from PC) | 88-token sky prompt from `tools/qwen4_prompt_long.txt` (88) | `Sunlight is made of many colors. Air molecules scatter short blue wavelengths more than long red ones. That is why the` | 24 | 71562.633 | 57688.929 | 57615.571 | 71.681 |

First-token latency includes template render, tokenize, buffer clear, and
prompt prefill. Request 3's `encode_ms` was 73.357 and prefill throughput was
1.527 prompt tokens/s; requests 1 and 2 had `encode_ms` 75.029 and 30.094 and
prefill throughput 1.558 and 1.608 prompt tokens/s. `tokens_per_s` in the JSON
is generated tokens over total Blood time (0.251, 0.099, 0.335). At the time
of these runs the phone's current 8-token `qwen4_stack_batch2` BENCH (4T,
expert cache off) measured 457.6 ms/token (earlier in the day the same binary
measured 241.6 ms/token), so the chat runs track the phone's slower current
state rather than the earlier 242 ms/token number; the existing pager was not
stopped or changed.

## Long prompt prefill on Blood phone chat (~2000 tokens)

One long prompt request was run through the same phone chat server (phone
`127.0.0.1:8090`, `max_tokens=4`). The user turn was 20 repeats of a
photosynthesis paragraph (10,619 user bytes). The rendered chat prompt had
**1,984 prompt tokens** (matching the tokenizer's 1,984-token count for the
same rendered text on `tok_ref`). The server was run in the background and
polled until the response landed:

| Field | Value |
|---|---:|
| Prompt tokens | 1,984 |
| Reply tokens | 4 |
| Reply text | `Photosynthesis is the` |
| Prefill time (`prefill_ms`) | 1,939,756.612 ms = 1,939.757 s (~32.33 min) |
| Prefill throughput | **1.023 prompt tokens/s** (about 977.6 ms/prompt token) |
| Encode time (`encode_ms`) | 892.276 ms |
| First-token latency | 1,940,648.889 ms = 1,940.649 s |
| Total request time (`ms`) | 1,944,268.159 ms = 1,944.268 s |
| Curl wall time | 1,944.342509 s |
| Decode after first token | 3,619.271 ms for the remaining 3 tokens (~1.21 s/token at ~1984-token context) |

The full-attention path costs grow with position (roughly O(n^2) attention over
the prompt), so prefill averaged ~978 ms/token versus ~600-650 ms/token for
short prompts on the same phone state. `llama-server-pager` (PID 6777) and
`boot-ai-proxy` (PID 6799) stayed running; the qwen4 chat server remains up on
port 8090.
