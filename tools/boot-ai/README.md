# boot-ai: boot the rtwo phone straight into the local model

Date: 2026-12-23. This folder is the v1 build for the option chosen in
`docs/phone-boot-ai.md`: **Option a** (current cleaned Android 16 + Magisk) with
the **phone as the Wi-Fi hotspot**. It was installed and tested for real on the
phone (`ZY22JH55BV`) over USB adb on 2026-12-23. See section 2 for the phone
run results; section 5-7 are the repeatable install and recovery steps.

The model side is unchanged: `/data/local/tmp/qwen4/bin/llama-server-pager`
with Qwen4-35B-A3B UD-IQ1_S and the expert pager (`docs/qwen4-35b-phone.md`).

## What is here

| Path | What it is |
|---|---|
| `proxy/main.go` | Chat proxy, Go standard library only (no framework, no dependencies). |
| `proxy/web/index.html` | One 13 KB page (13,059 bytes), CSS and JS inline, no external links, no internet. |
| `proxy/go.mod` | Go module (`go 1.22`; built with Go 1.26.1). |
| `build.sh` | Builds the host binary and the static `linux/arm64` phone binary. |
| `boot/boot-ai.sh` | Magisk `service.d` boot script. Waits for boot, starts model, proxy, hotspot, adb-tcp, agent door. |
| `boot/config.example.sh` | Config template for `/data/local/tmp/boot-ai/config.sh`. |
| `tests/test_boot.sh` | PC test for the boot script with command stubs (51 checks). |
| `tests/browser_chat.mjs` | Headless Chrome test: 390x844 viewport, real prompt, screenshot. |
| `proof/transcript.txt` | Real command output from the test run. |
| `proof/chat-390.png` | Screenshot of the page at 390x844 after a real streamed reply. |
| `proof/browser-result.json` | Viewport, requests, stream snapshots, reply text. |
| `proof/phone-run.txt` | Real phone run: manual test, hotspot test, reboot timings, replies. |
| `proof/reboots.txt` | Three repeat cold reboots: timings, hotspot IP, reply, MemAvailable, LMK. |
| `proof/chat-390-reboot1.png` ... `-3.png` | Phone screenshot at 390x844 after each repeat reboot. |
| `proof/browser-result-reboot1.json` ... `-3.json` | Browser results for the three repeat reboots. |
| `proof/memtest-current.json`, `-trim.json` (+`.png`) | 4k/8k page chat memory test, old vs trimmed cache. |
| `proof/memory-watchdog-failsafe.txt` | Memory table, watchdog test, broken-model fail-safe test and rollback. |
| `proof/restored-chat.png`, `restored-chat.json` | Reply after restoring the config and rebooting (final config). |
| `tests/browser_long_chat.mjs` | Two-turn headless Chrome chat test with memory sampling and run-state capture. |
| `proof/final-reboots.txt` | Final config (12288/2000/hot 16/idx 8) two cold reboots + long page prompt. |
| `proof/hotspot-watchdog.txt` | Earlier hotspot idle auto-off check and 60 s watchdog test (before the real fix). |
| `proof/hotspot-fix.txt` | Real cause from logcat, stored SoftApConfiguration fix, and 22-minute no-client hotspot test. |
| `proof/agent-door.txt` | Agent SSH door real test: ON with AGENT_SSH=1 (login + one command), OFF with AGENT_SSH=0. |
| `proof/final-reboot1.png`, `-2.png` (+`.json`) | Final config reboot screenshots, reply text and page run states. |
| `proof/long-prompt.json`, `.png` | 4.5k-token prompt through the new page (reading progress, first token, reply). |
| `proof/chat-390-phone.png` | Phone screenshot at 390x844 over USB forward (ctx 4096 test). |
| `proof/browser-result-phone.json` | Phone run browser result (ctx 4096 test). |
| `proof/chat-390-hotspot.png` | Phone screenshot at 390x844 over the hotspot after a real reboot (ctx 16384). |
| `proof/browser-result-hotspot.json` | Hotspot run browser result after the real reboot. |

## 1. The chat proxy

- **Language:** Go 1.26.1, standard library only. One static binary.
- **Size:** `boot-ai-proxy-arm64` is **6,226,046 bytes (6.0 MB)**, statically
  linked, stripped (`-s -w`). Host Windows build is 6.8 MB. No C compiler or
  runtime is needed on the phone.
- **Page:** `GET /` serves the single HTML file with inline CSS/JS. The page is
  responsive, works at 390 px wide, has a text box, a Send/Stop button, a status
  line, and a streaming reply bubble. It has no external links, fonts, images,
  or scripts. A strict CSP allows only inline style/script and same-origin
  fetch. `GET /api/status` says `ready` or `loading` from llama-server `/health`.
  While a request runs it shows a live state line with a spinner and elapsed
  time: `Reading prompt… 13 / 38 tokens (34%) · 0:01 · 9.7 tok/s` (from
  llama-server `return_progress` stream data), then `Writing reply… 0:04
  (first token at 0:04) · 15 chars`, and after it ends a note `Reply done in
  0:06 · first token at 0:04`. Without progress data it still shows `Reading
  prompt… 0:42 · waiting for the first token`, so the page never looks dead.
- **Forwarding:** `POST /api/chat` takes `{"messages":[...]}` (up to 1 MiB),
  adds text-only validation, sets `stream: true`, `return_progress: true`,
  `temperature: 0`, `seed: 1`, a token limit (default 512, same as the hard
  max), reads the model id from `/v1/models`, and
  forwards to `llama-server`'s `/v1/chat/completions` (default
  `http://127.0.0.1:8080`). The response is copied chunk by chunk and flushed,
  so SSE tokens show up as they arrive. Errors show in the page.
- **Upstream key:** `-upstream-key` (or env `LLAMA_API_KEY`) adds
  `Authorization: Bearer <key>` to llama-server. The browser never sees this
  key. Use it when the phone's llama-server runs with `--api-key`.
- **Optional client token:** `-token` (or env `BOOT_AI_TOKEN`), **empty by
  default = off**. When set, the page and API need the token: open
  `/?token=<token>` once (sets an HttpOnly cookie, then redirects to `/`), or
  send `Authorization: Bearer <token>` / `X-Boot-AI-Token` (for curl). Wrong or
  missing token gets 401.

Flags:

```
-listen        listen address (default 0.0.0.0:8000)
-upstream      llama-server base URL (default http://127.0.0.1:8080)
-upstream-key  Authorization key for llama-server (default empty)
-token         client token for the proxy (default empty = off)
-max-tokens    default and maximum reply tokens (default 512, max 4096)
-model         force a model id (default: read /v1/models)
```

Build:

```sh
sh tools/boot-ai/build.sh            # -> tools/boot-ai/bin/boot-ai-proxy (host)
                                      #    tools/boot-ai/bin/boot-ai-proxy-arm64 (phone)
```

## 2. What was tested (proof)

`proof/transcript.txt` has the real output. Summary:

- **Real llama-server:** Fedora x86_64, llama.cpp `1.2.0-dev` build 13584
  (commit `30b3543c9`), model **Qwen3-1.7B-Q4_0.gguf** (small model), started
  with `--api-key localtestkey` on `127.0.0.1:18080`. An SSH tunnel mapped it to
  PC `127.0.0.1:8080`. The proxy ran on the PC with `-upstream-key localtestkey`.
- **Streaming curl:** SSE from the proxy had 8 `data:` lines; content pieces
  `Hello from the phone .`; `finish_reason: stop`; ~25.8 predicted tok/s.
- **Token test:** with `-token secret123`: page without token 401, chat without
  token 401, `/?token=secret123` 303 redirect, Bearer token chat 200, bad token
  401. Default (no `-token`) worked with no token.
- **Headless Chrome:** viewport 390x844 (dpr 1), page loaded, real prompt sent,
  reply streamed through 4 snapshots (15 -> 39 -> 60 -> 61 chars over 800 ms),
  reply: `Hello! I'm your local AI assistant. How can I help you today?`
  Screenshot `proof/chat-390.png` is 390x844, 17,950 bytes. Only 3 requests:
  `/`, `/api/status`, `/api/chat` - all on localhost, no internet.
- **Boot script:** `sh tools/boot-ai/tests/test_boot.sh` -> **28 passes, 0
  fails**: normal order model -> proxy -> hotspot, missing model binary and
  missing model file both still start the hotspot, `AGENT_SSH=0` keeps sshd off,
  `AGENT_SSH=1` with no flag keeps sshd off, and both switches on starts
  key-only sshd on port 2222.

### 2.1 Real phone run (2026-12-23, USB adb from the Fedora box)

Full details in `proof/phone-run.txt`.

- **Manual start (hotspot fields empty, `START_DELAY=0`, `ENABLE_ADB_TCP=0`):**
  `boot-ai.sh` started `llama-server-pager` and `boot-ai-proxy` by hand over
  USB adb. `/healthz` -> `ok`, `/api/status` -> `ready`, `/` -> 9188 bytes.
  This run used `-c 4096` for headroom. Process env and cmdline matched the KV
  pager defaults (`LLAMA_KV_PAGED*`, `LLAMA_PAGER_LFU=0`, `-ctk q4_0 -ctv q4_0`,
  `-t 4 -ngl 0 --fit off --no-mmproj --no-warmup --reasoning off`), with
  `oom_score_adj=-1000` and RSS 4,026,084 KiB. Curl SSE reply:
  `Hello from the phone too!` in 4.277 s (prompt 11.07 t/s, gen 5.07 t/s).
- **Phone width page (390x844, over USB forward):** streamed reply
  `Hey there! Your phone's got a brain now — hope it's a good one.`
  (`proof/chat-390-phone.png`).
- **Hotspot command on Android 16:** `cmd wifi start-softap rtwo-ai wpa2
  rtwo-qwen4-ai` works (`rc=0`, `SAP is enabled successfully`), interface
  `wlan2`, phone also stayed on its Wi-Fi client (`wlan0`). The Windows laptop
  joined `rtwo-ai`, found the phone as default gateway `10.187.184.8`, and
  reached `/healthz`, `/api/status` and `/`. `cmd wifi stop-softap` also works
  (`rc=0`).
- **Real reboot with `/data/adb/service.d/91-boot-ai.sh` (`99-tuning.sh` kept):**
  with the config at that time (`LLAMA_CTX=16384`; the default is now 12288
  after the memory test, and cache 2000/hot 16/idx_hot 8; hotspot `rtwo-ai` /
  `rtwo-qwen4-ai`, `PROXY_TOKEN=` empty, `AGENT_SSH=0`, `ENABLE_ADB_TCP=1`):
  - reboot 02:48:52 -> Magisk started the script 02:49:19 ->
    `sys.boot_completed=1` 02:49:28 (35 s after reboot) -> 12 s wait ->
    model started 02:49:40, model loaded at 02:49:44.6 (`n_ctx_slot=16384`) ->
    proxy started 02:49:41 -> hotspot `rc=0` 02:49:43, `wlan2` up 02:49:45 ->
    adb TCP port 5555 set 02:49:45.
  - **Boot to serving: about 53 s from reboot** (about 17 s after
    `sys.boot_completed=1`). `started.log`: `model_alive=1 proxy_alive=1
    agent_alive=0`. `/healthz` -> `ok`, `/api/status` -> `ready` over USB.
  - Hotspot IP changed between boots: `10.187.184.8` in the manual test,
    `10.132.123.31` after the reboot. Read the laptop's default gateway; do not
    hard-code it. `adb connect 10.132.123.31:5555` from the laptop worked.
  - Page over the hotspot at 390x844: same prompt, reply
    `Hey there! Your phone's got a brain now — hope it's a good one.`
    (`proof/chat-390-hotspot.png`). Server: prompt+gen total 6.57 s, gen 19
    tokens at 6.05 t/s; browser roundtrip 7.9 s. MemAvailable after reply
    1,009,856 KiB; no LMK kill in logcat.

### 2.2 Three repeat cold reboots (2026-12-23)

`--no-reasoning-preserve` was added to the model args; the old "may use more
reasoning tokens" warning is gone (the server logs one info line: "consider
enabling it via --reasoning-preserve"). Each reboot used `adb reboot` over USB
adb, with the final config (`LLAMA_CTX=16384`, hotspot `rtwo-ai`, `AGENT_SSH=0`,
`ENABLE_ADB_TCP=1`). Each row: reboot to `/api/status=ready` over USB, hotspot
check, laptop join (gateway read from the laptop), headless Chrome reply at
390x844 over the hotspot, then MemAvailable and LMK kills after the reply.
Full facts: `proof/reboots.txt`.

| Reboot | boot_completed | Serving ready | Hotspot | Hotspot IP = laptop gateway | Reply | MemAvailable after | LMK kills | Gen |
|---|---:|---:|---|---|---|---:|---:|---:|
| 1 | 36 s | 54 s | up (rc=0) | 10.224.172.13 | real, 63 chars | 944,764 KiB | 0 | 6.84 t/s |
| 2 | 36 s | 55 s | up (rc=0) | 10.168.246.219 | real, 63 chars | 938,288 KiB | 0 | 6.15 t/s |
| 3 | 36 s | 55 s | up (rc=0) | 10.95.63.115 | real, 63 chars | 833,820 KiB | 0 | 5.90 t/s |

Prompt each time: "In two short sentences, greet someone using a local AI on a
phone." Reply each time: `Hey there! Your phone's got a brain now — hope it's a
good one.` Screenshots: `proof/chat-390-reboot{1,2,3}.png`. Browser round trip
7-8 s. `started.log` each time: `model_alive=1 proxy_alive=1 agent_alive=0`,
`oom_score_adj=-1000`, cmdline has `--reasoning off --no-reasoning-preserve`,
server `n_ctx_slot=16384`. /healthz `ok`, /api/status `ready`, / 9188 bytes.

**Laptop note:** Windows keeps the old gateway for a few seconds after
`netsh wlan connect`. Wait until `netsh wlan show interfaces` shows
State connected and SSID rtwo-ai, then sleep 5-6 s (or run
`ipconfig /renew "Wi-Fi"`) before reading the default gateway. If the gateway
is an old IP from a past boot, do the join again. This was seen on reboot 3 and
once in the fail-safe test; it is a Windows association issue, not a phone
failure.

### 2.3 Memory test: how far a chat goes (2026-12-23)

Two real turns through the chat page (headless Chrome at 390x844; page keeps
the last 8 messages). Each turn has a 270-sentence prompt (21,477 chars, ~4.56k
tokens). After turn 1 the context is ~4.6k tokens; after turn 2 the page sends
turn 1 + reply + turn 2, about **9.1k tokens of context** (the server log shows
turn 2 evaluated 4,548 new tokens; the earlier prefix came from the slot cache).
`MemAvailable`, swap used, RSS and LMK kills were read from the phone after each
reply. Full facts: `proof/memory-watchdog-failsafe.txt`.

| Config | Step | Prompt tokens (new) | MemAvailable | Swap used | RSS | LMK kills | Prefill |
|---|---|---:|---:|---:|---:|---:|---:|
| old: pager 2500 MiB, hot 32, idx_hot 16 | after 4k | 4,546 | 648,188 KiB | 1,064,516 KiB | 4,466,220 KiB | 0 | 13.54 t/s |
| old: pager 2500 MiB, hot 32, idx_hot 16 | after 8k | 4,548 | 425,408 KiB | 1,274,948 KiB | 4,671,924 KiB | 0 | 11.82 t/s |
| **new: pager 2000 MiB, hot 16, idx_hot 8** | after 4k | 4,559 | 851,748 KiB | 783,156 KiB | 4,094,548 KiB | 0 | 12.40 t/s |
| **new: pager 2000 MiB, hot 16, idx_hot 8** | after 8k | 4,548 | 681,092 KiB | 950,580 KiB | 4,351,700 KiB | 0 | 10.87 t/s |

Reply each turn: `OK` (2 tokens; the prompt asked for one word). Turn time was
336/385 s for the old config and 368/419 s for the new one (prompt prefill
dominates).

Result: **the trimmed config is the new default** (`LLAMA_EXPERT_PAGER_MB=2000`,
`LLAMA_KV_PAGED_HOT_MB=16`, `LLAMA_KV_PAGED_INDEXER_HOT_MB=8`). It holds the
9.1k-token conversation with 0 LMK kills, gives ~204 MiB more free RAM at 4k and
~256 MiB more at 8k, and uses ~300-320 MiB less swap. Generation/prefill is
slightly slower, as expected with a smaller cache.

**16k is out as a safe default.** The tested safe chat length is about 9.1k
tokens, with ~665 MiB `MemAvailable` left at 8k under the trimmed config. A
full 16k context leaves much less headroom, and the earlier 16k KV run ended at
about 0.5 GiB available. `LLAMA_CTX` is now **12288**: it fits the tested 9.1k
conversation with about 3k headroom. A cancelled partial turn 3 (~11k tokens
prefilled) held ~690 MiB available with 0 LMK kills and the server survived the
client cancel, but it was not a completed reply, so 16k is not claimed as safe.

### 2.4 Watchdog (in the boot script)

The boot script starts a watchdog loop (`watchdog.pid`). It checks the model
pid every **30 s** (`WATCHDOG_INTERVAL`). If the pid is gone, it restarts
`llama-server-pager` with the same config and writes the restart time to
`watchdog.restarts`. It allows at most **3 restarts in 3600 s**
(`WATCHDOG_MAX`, `WATCHDOG_WINDOW`); after that it logs one line and stops
restarting until the window clears. A fresh boot clears `watchdog.restarts`.
Every start and restart is logged in `boot.log`; `started.log` is refreshed
after a restart. `WATCHDOG=0` turns it off.

The same loop also runs the **hotspot watchdog**: every 60 s
(`HOTSPOT_CHECK_INTERVAL`) it checks `ip -4 addr show wlan2` for an `inet`
address. If the hotspot is gone, it logs `watchdog: hotspot wlan2 is down;
restarting softap` and runs `cmd wifi start-softap` again (the usual
`hotspot: cmd wifi start-softap ... rc=0` line follows). There is no restart
limit; it retries every 60 s. Section 2.8 has the real idle-timeout test.

Real test on the phone (`proof/memory-watchdog-failsafe.txt`):

- `kill -9` model pid 6674 -> 03:43:16 `watchdog: model pid 6674 is gone;
  restart 1/3 in 3600s` -> new pid 8300, `/api/status` ready.
- kill 8300 -> restart 2/3 -> pid 8660, ready. kill 8660 -> restart 3/3 ->
  pid 9016, ready.
- kill 9016 -> 03:45:50 `watchdog: model pid 9016 is gone but restart limit
  reached (3/3 in 3600s); not restarting`; no new pid after 40 s.

### 2.5 Real fail-safe test (broken model path, USB connected)

Rollback plan before the test: the good config was saved on the Fedora box
(`/tmp/rtwo-final2-config.sh`). Over USB adb: push it, copy it over
`/data/local/tmp/boot-ai/config.sh`, then `adb reboot`. If USB adb failed to
come back: stop; use hotspot adb (gateway from the laptop) or the bootloader +
stock `init_boot` rescue. Nothing was flashed for this test.

- Set `LLAMA_MODEL=/nonexistent/Qwen4-missing.gguf` in `config.sh`, then
  `adb reboot` at 03:46:52.
- boot_completed after 37 s, script done after 55 s.
- `boot.log`: `model: SKIP, model file missing:
  /nonexistent/Qwen4-missing.gguf`, then proxy started, `hotspot: cmd wifi
  start-softap ... rc=0`, `adb-tcp: port 5555 rc=0`, `agent-ssh: off
  (AGENT_SSH=0)`, `watchdog: started`.
- `started.log`: `model_pid= model_alive=0`, `proxy_pid=6723 proxy_alive=1`.
- USB adb worked. `/healthz` -> `ok` (200), `/api/status` -> `loading` (200),
  `/` -> 9188 bytes. Hotspot `wlan2` `10.141.248.48/24`, adb TCP 5555 on.
- Laptop joined `rtwo-ai`, read gateway `10.141.248.48`, got `/healthz` ok,
  `/api/status` loading, and the 9188-byte page. `adb connect
  10.141.248.48:5555` worked.
- Watchdog with the missing model did not spin: restart 1/3 at 03:48:17,
  2/3 at 03:48:47, 3/3 at 03:49:18 (each logged `model: SKIP, model file
  missing`), then 03:49:49 `restart limit reached (3/3 in 3600s); not
  restarting`.
- Restored config + `adb reboot` at 03:51:05: boot_completed 36 s, serving
  ready 55 s. Model loaded with `n_ctx_slot=12288`, hot=16, idx_hot=8,
  pager=2000; `started.log` `model_alive=1 proxy_alive=1`; watchdog pid 6896;
  hotspot `10.79.173.174/24`; adb TCP 5555; `AGENT_SSH=0`; `PROXY_TOKEN`
  empty. Laptop joined, gateway `10.79.173.174`, page replied
  `Hey there! Your phone's got a brain now — hope it's a good one.`
  (`proof/restored-chat.png`).

### 2.6 Final config (12288 / 2000 / hot 16 / idx 8): two cold reboots + page states

Both reboots used `adb reboot` over USB adb, with the new proxy binary (page
13,059 bytes, `return_progress` on). The laptop joined `rtwo-ai` with a clean
join each time and read the gateway; a short page chat at 390x844 followed.
Full facts: `proof/final-reboots.txt`.

| Reboot | boot_completed | Serving ready | Hotspot IP = laptop gateway | Page reply | First token (page) | Server prompt / gen / total | Browser wall | MemAvailable after | SwapFree after | LMK |
|---|---:|---:|---|---|---:|---|---:|---:|---:|---:|
| 1 (03:59:42) | 36 s | 54 s | 10.137.145.68 | 63 chars | 0:04 | 3.64 s / 2.93 s / 6.57 s | 8 s | 1,335,920 KiB | 4,862,188 KiB | 0 |
| 2 (04:01:14) | 36 s | 55 s | 10.140.214.119 | 63 chars | 0:04 | 3.53 s / 3.06 s / 6.59 s | 8 s | 1,271,356 KiB | 4,974,932 KiB | 0 |

Reply: `Hey there! Your phone's got a brain now — hope it's a good one.`
Both boots: model pid alive, proxy alive, watchdog started, `-c 12288 -ctk q4_0
-ctv q4_0`, hot 16, idx_hot 8, pager 2000, `oom_score_adj=-1000`, server
`n_ctx_slot=12288`, `/healthz` ok, `/api/status` ready, hotspot `rc=0`, adb TCP
5555, `AGENT_SSH=0`. `started.log` `model_alive=1 proxy_alive=1 agent_alive=0`.

Page states seen on both reboots (from `run_states` in the JSON):
  `Reading prompt… 0 / 38 tokens (0%) · 0:00` -> `Reading prompt… 13 / 38 tokens
(34%) · 0:01 · 9.7 tok/s` -> `Reading prompt… 34 / 38 tokens (89%) · 0:03 ·
10.4 tok/s` -> `Writing reply… 0:04 (first token at 0:04) · 0 chars` -> ... ->
`Writing reply… 0:06 (first token at 0:04) · 58 chars`.

Long prompt through the new page (4,559 tokens, final config): turn 1 took
345 s (5:45), first token at 5:44, reply "OK"; 350 run states captured; see
`proof/long-prompt.json`, `proof/long-prompt.png`.

### 2.7 What to expect

- **Boot to serving:** 54-55 s from `adb reboot` to `/api/status=ready` on the
  final config. `sys.boot_completed=1` at 36 s; the script waits 12 s for
  `99-tuning.sh`; the model loads in about 4.7 s; proxy and hotspot are up at
  the same time. The page URL is `http://<laptop-gateway>:8000/`.
- **Short prompt (cold, first reply after boot):** about 4 s to first token,
  8 s wall for a 63-char reply (server 6.6 s: 38 prompt tokens at ~10.5 t/s,
  19 reply tokens at ~6 t/s).
- **Long prompt (cold, ~4.5k tokens):** about **5.5-7 minutes to first token**.
  Final page run: 4,559 prompt tokens, first token at **5:44**, reply done at
  5:45 (`proof/long-prompt.json`, 350 run states). The page showed a spinner
  and ticking elapsed time all along, with `Reading prompt… X / Y tokens (Z%)`
  and tok/s from the server stream (the server sends progress about every 2k
  tokens: 13 → 2,061 at 2:21 → 4,043 at 5:01 → 4,555 at 5:44), then switched to
  `Writing reply… 5:45 (first token at 5:44) · 2 chars`. A follow-up short
  message in the same chat took 6 s. After the long chat: 801,348 KiB
  `MemAvailable`, ~907 MiB swap used, 0 LMK kills.
- **Safe context:** about **9.1k tokens** tested with 0 LMK kills (two 4.56k
  turns) and ~665 MiB `MemAvailable` left at the end. Default `LLAMA_CTX=12288`.
  **16k is out** as a safe default; keep chats under ~9k tokens.
- **Speed:** about 6 tok/s generation, about 10-12 tok/s prompt reading.

**Hotspot idle auto-off:** Android 16 turns the softap off after 10 min with
no clients because `SoftApConfiguration.AutoShutdownEnabled` is true and
`config_wifiFrameworkSoftApShutDownTimeoutMilliseconds = 600000`. The old
`Settings.Global` key `soft_ap_timeout_enabled` is not read, and
`cmd wifi start-softap` has no timeout option. The real fix is to set
`AutoShutdownEnabled=false` in the stored SoftApConfiguration (section 2.8);
the 60 s hotspot watchdog in the boot script stays as a backup.

### 2.8 Hotspot idle auto-off: real cause, fix, and 22-minute test (2026-12-23)

**Exact cause (logcat, around one auto-off at 18:30:33):**
`SoftApManager[wlan2]: Timeout message received. Stopping soft AP.` Before it:
`SoftApManager[wlan2]: rescheduleTimeoutMessageIfNeeded wlan2,
timeoutEnabled=true, isPlugged=false, clientNumber=0` and `Timeout message
scheduled, on wlan2, delay = 600000`. So the reason is the SoftApManager idle
timer with zero clients, not battery, thermal, data saver, or a Motorola job.
The timeout is 600000 ms from `config_wifiFrameworkSoftApShutDownTimeoutMilliseconds`
(`dumpsys wifi` resource list) and is active while
`SoftApConfiguration.AutoShutdownEnabled=true`.

**Why the earlier fix failed:** `Settings.Global.soft_ap_timeout_enabled` is
deprecated and is not read by this Android 16 softap path. `cmd wifi
start-softap` in `WifiShellCommand.buildSoftApConfiguration` builds a
`SoftApConfiguration` with `AutoShutdownEnabled=true` (default) and has only
`-b`, `-x`, `-f`, `-w` options. The framework's stored config
(`/data/misc/apexdata/com.android.wifi/WifiConfigStoreSoftAp.xml`, root 600)
held SSID `FBI Surveillance Van`, dual-band WPA3 (Band 3, SecurityType 2),
`AutoShutdownEnabled=true`, `ShutdownTimeoutMillis=600000`. Tethering sent
that stored config as an update, but `ApConfigUtil.checkConfigurationChangeNeedToRestart`
rejected it because the SSID, security type and band differ from the shell
config (`Ignore the config ... update since it requires restart`).

**Fix (done on the phone and must be repeated on a fresh phone):** stop the
softap, edit `/data/misc/apexdata/com.android.wifi/WifiConfigStoreSoftAp.xml`
to `rtwo-ai` / `rtwo-qwen4-ai`, SecurityType `1` (WPA2), Band `1` (2.4 GHz),
`AutoShutdownEnabled` `false`, owner `system:system` mode 600. A graceful
`adb reboot` writes the old in-memory config back over the file, so reload the
store with `su -c 'kill -9 $(pidof system_server)'` instead (the framework
restarts in about 30-45 s; model and proxy keep running). Logcat then shows:

```
SoftApManager[wlan2]: Configuration changed to ssid = "rtwo-ai"
SoftApManager[wlan2]:  AutoShutdownEnabled = false 
SoftApManager[wlan2]: rescheduleTimeoutMessageIfNeeded wlan2, timeoutEnabled=false, isPlugged=false, clientNumber=0
SoftApManager[wlan2]: Timeout message canceled on wlan2
SoftApManager[wlan2]: SoftApInfo update ... mIdleShutdownTimeoutMillis= 0 ...
```

**22-minute no-client test after the fix:** hotspot started 18:39:33 with
`wlan2` `10.91.163.237/24`; monitor `ip -4 addr show wlan2` every 30 s from
18:40:27 to 19:02:27 (`44` samples, no client joined): `wlan2=UP` at every
sample, `0` DOWN samples. No `Timeout message received. Stopping soft AP.`
line after the fix. Full log: `proof/hotspot-fix.txt`. The 60 s hotspot
watchdog stays in the boot script as a backup.

Real test with the new hook (md5 e3f99753..., no client joined at any time):

| Time | Event |
|---|---|
| 04:25:32 | `adb reboot` |
| 04:26:20 | `hotspot: settings global soft_ap_timeout_enabled=0 (not read ...)` |
| 04:26:21 | `hotspot: cmd wifi start-softap ... rc=0`, `wlan2` `10.12.141.102/24` |
| 04:26:24 | `watchdog: loop pid 6898 started (hotspot check every 60s)` |
| 04:26:21-04:36:09 | monitor `ip -4 addr show wlan2` every 15 s: UP every time |
| 04:36:24 | monitor: `wlan2=DOWN` (Android auto-off after ~10 min idle) |
| 04:36:26 | `watchdog: hotspot wlan2 is down; restarting softap` |
| 04:36:27 | `hotspot: cmd wifi start-softap ... rc=0`, wlan2 back up `10.12.141.102/24` |
| 04:36:39 | monitor: `wlan2=UP`; stayed UP (04:37-04:38 samples and later) |

This was the earlier backup test before the stored-config fix. The watchdog
brought the hotspot back about 4 s after the auto-off (log 04:36:26; new wlan2
inet by 04:36:39 sample). Full details: `proof/hotspot-watchdog.txt`. The
real fix above removes the auto-off, so this restart should no longer happen.

### 2.9 Agent SSH door: ON and OFF tests (2026-12-23)

Tested with the same hook and a `DROPBEAR_2026.95` aarch64 Android build
(`dropbear` + `dropbearkey` from `github.com/ribbons/android-dropbear` release
`DROPBEAR_2026.95`), an ed25519 client key, and the host key on the phone.
Exact commands: section 4. Full facts: `proof/agent-door.txt`.

- **ON:** set `AGENT_SSH=1`, create `/data/adb/boot-ai/agent.enable`, reboot at
  04:38:26. Boot finished 04:39:16. `boot.log`: passwd root entry mounted on
  `/system/etc/passwd`, `authorized_keys staged at /debug_ramdisk/rtwo-agent/authorized_keys`,
  `agent-ssh: started pid 6966 port=2222 key-only`; `started.log`
  `agent_pid=6966 agent_alive=1`; listener `0.0.0.0:2222`. SSH over USB adb
  forward (`adb forward tcp:2222 tcp:2222`):
  `ssh -i key -p 2222 root@127.0.0.1 'id; getprop ro.product.model'` ->
  `uid=0(root) gid=0(root) groups=0(root) context=u:r:magisk:s0`,
  `motorola edge plus 2023`, exit 0; `agent.log`: `Pubkey auth succeeded for
  'root' with ssh-ed25519 key ...`.
- **OFF:** set `AGENT_SSH=0` (flag left in place for this check), reboot at
  04:39:47. Boot finished 04:40:37. `boot.log`: `agent-ssh: off
  (AGENT_SSH=0)`; `started.log`: `agent_pid= agent_alive=0`; no dropbear
  process (`pidof dropbear` empty); no listener on 2222; SSH over the forward
  failed (`Connection closed ...`, exit 255). Flag then removed:
  `/data/adb/boot-ai/agent.enable` absent. Final check 04:41:59:
  `AGENT_SSH=0`, flag absent, `/etc/passwd` empty again (the bind mount is gone
  after reboot), `/healthz` ok, `/api/status` ready, hotspot `wlan2` up
  `10.38.191.201/24`, door shut. The phone was left in this state.

**Still open / notes:**

- Hotspot: the idle auto-off is now off in the stored SoftApConfiguration
  (section 2.8); the 60 s watchdog stays as a backup. On a fresh phone, do the
  stored-config fix in section 2.8 first.
- 16k context is not proven safe as a default; the safe tested chat is ~9.1k
  tokens with `LLAMA_CTX=12288`.
- The laptop was joined to `rtwo-ai` only for the tests. The phone keeps
  serving on its Wi-Fi LAN address too (`192.168.1.147:8000` in this run).
- The earlier host test with the small Qwen3 model (`proof/transcript.txt`)
  is still valid for the proxy code path.

Reproduce the proxy test (Fedora + PC):

```sh
# On Fedora: run llama-server on 18080 with --api-key localtestkey
/home/yoav/src/llama.cpp/build-host/bin/llama-server \
  -m /home/yoav/models/Qwen3-1.7B-Q4_0.gguf \
  --host 127.0.0.1 --port 18080 -c 2048 -t 4 --no-webui \
  --api-key localtestkey --reasoning off
# On the PC: tunnel 8080 -> Fedora 18080
ssh -N -L 127.0.0.1:8080:127.0.0.1:18080 yoav@192.168.1.144 &
# On the PC: proxy and tests
sh tools/boot-ai/build.sh
./tools/boot-ai/bin/boot-ai-proxy -listen 127.0.0.1:8000 \
  -upstream http://127.0.0.1:8080 -upstream-key localtestkey
curl -N -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Reply with exactly: Hello from the phone."}]}' \
  http://127.0.0.1:8000/api/chat
node tools/boot-ai/tests/browser_chat.mjs http://127.0.0.1:8000/ \
  tools/boot-ai/proof/chat-390.png tools/boot-ai/proof/browser-result.json
sh tools/boot-ai/tests/test_boot.sh
```

## 3. The boot script

Install path: `/data/adb/service.d/91-boot-ai.sh` (root, 755). Config:
`/data/local/tmp/boot-ai/config.sh` (copy `boot/config.example.sh`).

Order at boot:

1. Wait for `sys.boot_completed=1` (max `WAIT_MAX`, default 180 s), then wait
   `START_DELAY` (default 12 s) so `/data/adb/service.d/99-tuning.sh` sets the
   cpusets first.
2. **Model:** export the measured pager and KV-paged env
   (`LLAMA_MMAP_ADVICE=random`, `LLAMA_KV_PAGED=1`,
   `LLAMA_KV_PAGED_INDEXER_COMPACT=1`, `LLAMA_KV_PAGED_TOPK=64`,
   `LLAMA_KV_PAGED_SINK=4`, `LLAMA_KV_PAGED_HOT_MB=16`,
   `LLAMA_KV_PAGED_INDEXER_HOT_MB=8`, `LLAMA_PAGER_LFU=0`,
   `LLAMA_EXPERT_PAGER_MB=2000`, `LLAMA_EXPERT_PAGER_POLICY=lru`,
   `LLAMA_EXPERT_PAGER_WORKERS=8`, `LLAMA_EXPERT_PAGER_DEBUG=1`), start
   `llama-server-pager` with `--load-mode mmap --lazy-mode on
   -ot per_layer_token_embd=CPU --perf --metrics -c 12288 -ctk q4_0 -ctv q4_0
   -t 4 -ngl 0 --fit off --no-mmproj --no-warmup --reasoning off
   --no-reasoning-preserve --host 127.0.0.1 --port 8080 -np 1 --no-webui --seed 1 --temp 0
   --cache-ram 0 --no-cache-idle-slots`, and set `oom_score_adj=-1000`.
   Use `LLAMA_CTX=4096` for a first manual test if you want headroom. The
   final config uses `12288` (safe for the tested ~9.1k chat; 16k is out as a
   safe default, see section 2.3).
3. **Proxy:** start `boot-ai-proxy` on `0.0.0.0:8000` with the upstream key and
   optional token from config.
4. **Hotspot:** log the stored SoftApConfiguration `AutoShutdownEnabled` state
   (the real idle-off control, section 2.8), then
   `cmd wifi start-softap "$HOTSPOT_SSID" wpa2 "$HOTSPOT_PASS"`
   (works on this phone: `rc=0`, interface `wlan2`), then log `ip -4 addr`
   and `cmd wifi status`.
5. **adb TCP:** set `service.adb.tcp.port=5555` and restart adbd so adb works
   over the hotspot after a blind reboot (adb RSA auth still applies). Turn off
   with `ENABLE_ADB_TCP=0`.
6. **Agent SSH:** only if both switches are on (section 4). Stages
   `authorized_keys` in `/debug_ramdisk/rtwo-agent` (root-only tmpfs) and
   bind-mounts a root passwd entry if `/system/etc/passwd` has none.
7. **Watchdog:** start the 30 s model watchdog loop (`WATCHDOG=1` default,
   max 3 restarts per hour, logged) with the 60 s hotspot check in the same
   loop (section 2.4).

Fail-safe: no `set -e`; every step logs and continues. If the model binary or
model file is missing, or the model exits, the script still starts the proxy and
the hotspot. It always exits 0. Tested for real with a broken model path (section
2.5): hotspot, adb TCP, USB adb and the proxy all came up, `/healthz` answered
`ok`, and `boot.log` gave the reason. Logs (world-readable where possible):

- `/data/local/tmp/boot-ai/boot.log` - every step, rc, pids, addr, errors
- `/data/local/tmp/boot-ai/started.log` - one-screen summary (`model_alive`,
  `proxy_alive`, `agent_alive`)
- `/data/local/tmp/boot-ai/proxy.log`
- `/data/local/tmp/boot-ai/agent.log`
- `/data/local/tmp/qwen4/boot-server.log` - model server log

The script stops old pids from its pid files before starting (matched by
`/proc/<pid>/cmdline`), so running it by hand is safe.

**Hotspot (proven on this phone):** `cmd wifi start-softap "$HOTSPOT_SSID" wpa2
"$HOTSPOT_PASS"` returned `rc=0` and `SAP is enabled successfully` on Android 16
at boot and by hand. It uses `wlan2` and keeps the phone's Wi-Fi client
(`wlan0`) connected. The hotspot subnet changes per start, so read the laptop's
default gateway instead of hard-coding the phone IP. The script logs the full
command output. Android 16's idle auto-off is controlled by
`AutoShutdownEnabled` in the stored `SoftApConfiguration`; it is now `false` on
this phone (section 2.8), and the hotspot watchdog in the boot script remains
as a backup.

## 4. The agent door (off by default)

**Tested 2026-12-23 (section 2.9); the phone is left with `AGENT_SSH=0` and no
flag.** Two independent switches are required; both are off by default:

1. `AGENT_SSH=1` in `config.sh` (template has `0`).
2. The flag file `/data/adb/boot-ai/agent.enable` must exist.

It also needs: an SSH server binary at `SSHD_BIN`
(`/data/local/tmp/boot-ai/bin/dropbear`), a host key at `SSH_HOST_KEY`, and
`$AGENT_HOME/.ssh/authorized_keys` with **only** your public key. The script
stages that file in `/debug_ramdisk/rtwo-agent` and starts
`dropbear -F -E -p 2222 -s -D <AGENT_AUTH_DIR> -r <host_key>` with
`HOME=$AGENT_HOME`. `-s` disables password logins, so key-only.

The script handles two Android quirks by itself when the door opens:

- `/system/etc/passwd` on this phone is empty, so Dropbear cannot find root's
  home or shell. The script writes `root:x:0:0:root:/data/adb/boot-ai:/system/bin/sh`
  to `$AGENT_HOME/passwd` and bind-mounts it on `/system/etc/passwd`.
- Dropbear rejects any `authorized_keys` path owned by non-root or writable by
  group/others. `/data` is `system:system 771`, so it fails there. The script
  copies the keys to `/debug_ramdisk/rtwo-agent` (root 700 tmpfs) and starts
  Dropbear with `-D /debug_ramdisk/rtwo-agent`.

Tested Dropbear build: `dropbear-aarch64-linux-android.zip` from
`github.com/ribbons/android-dropbear` release `DROPBEAR_2026.95` (bionic,
Android 21+, 319,416-byte `dropbear`). It needs only `/system/bin/linker64`,
which every Android phone has.

Setup once the phone is free (USB adb):

```sh
SERIAL=ZY22JH55BV
# 1. Client key on the PC (if you do not have one) and copy its public part:
ssh-keygen -t ed25519 -f ~/.ssh/rtwo-agent
# 2. Get dropbear + dropbearkey (aarch64 Android build) and put them on the phone:
#    unzip dropbear-aarch64-linux-android.zip -> dropbear, dropbearkey, dbclient
adb -s $SERIAL push dropbear /data/local/tmp/dropbear
adb -s $SERIAL push dropbearkey /data/local/tmp/dropbearkey
adb -s $SERIAL push ~/.ssh/rtwo-agent.pub /data/local/tmp/agent.pub
adb -s $SERIAL shell 'su -c "mkdir -p /data/adb/boot-ai/.ssh /data/local/tmp/boot-ai/bin; cp /data/local/tmp/dropbear /data/local/tmp/boot-ai/bin/dropbear; cp /data/local/tmp/dropbearkey /data/local/tmp/boot-ai/bin/dropbearkey; chmod 755 /data/local/tmp/boot-ai/bin/dropbear /data/local/tmp/boot-ai/bin/dropbearkey; rm -f /data/adb/boot-ai/ssh_host_key; /data/local/tmp/boot-ai/bin/dropbearkey -t ed25519 -f /data/adb/boot-ai/ssh_host_key; chmod 600 /data/adb/boot-ai/ssh_host_key; cat /data/local/tmp/agent.pub > /data/adb/boot-ai/.ssh/authorized_keys; chmod 600 /data/adb/boot-ai/.ssh/authorized_keys; rm -f /data/local/tmp/dropbear /data/local/tmp/dropbearkey /data/local/tmp/agent.pub"'
```

Exact ON steps (USB adb from the PC, about 1 minute plus reboot):

```sh
SERIAL=ZY22JH55BV
# 1. Set AGENT_SSH=1 in the phone config (currently AGENT_SSH=0).
adb -s $SERIAL shell 'su -c "sed -i s/^AGENT_SSH=0/AGENT_SSH=1/ /data/local/tmp/boot-ai/config.sh; grep ^AGENT_SSH= /data/local/tmp/boot-ai/config.sh"'
# 2. Create the flag file and reboot.
adb -s $SERIAL shell 'su -c "mkdir -p /data/adb/boot-ai; touch /data/adb/boot-ai/agent.enable"'
adb -s $SERIAL reboot
# 3. After boot: log must say agent-ssh: started; check the pid and then log in
#    over USB adb forward (or over the hotspot at <phone-ip>:2222).
adb -s $SERIAL shell 'cat /data/local/tmp/boot-ai/boot.log | grep agent-ssh'
adb -s $SERIAL forward tcp:2222 tcp:2222
ssh -i ~/.ssh/rtwo-agent -p 2222 -o StrictHostKeyChecking=no root@127.0.0.1 'id; getprop ro.product.model'
```

Exact OFF steps (leave the phone shut):

```sh
SERIAL=ZY22JH55BV
# 1. Set AGENT_SSH=0 (keep the flag for the first check if you want to prove
#    AGENT_SSH=0 alone blocks the door), then reboot.
adb -s $SERIAL shell 'su -c "sed -i s/^AGENT_SSH=1/AGENT_SSH=0/ /data/local/tmp/boot-ai/config.sh; grep ^AGENT_SSH= /data/local/tmp/boot-ai/config.sh"'
adb -s $SERIAL reboot
# 2. After boot: boot.log says agent-ssh: off (AGENT_SSH=0), agent_alive=0,
#    no dropbear process, no listener on 2222, and ssh is refused.
adb -s $SERIAL shell 'grep -E "agent-ssh|agent_alive" /data/local/tmp/boot-ai/boot.log /data/local/tmp/boot-ai/started.log; ps -ef | grep [d]ropbear'
adb -s $SERIAL forward tcp:2222 tcp:2222
ssh -i ~/.ssh/rtwo-agent -p 2222 -o BatchMode=yes -o ConnectTimeout=5 root@127.0.0.1 id
# 3. Remove the flag too (optional after AGENT_SSH=0, required as the second switch).
adb -s $SERIAL shell 'su -c "rm -f /data/adb/boot-ai/agent.enable"'
adb -s $SERIAL forward --remove tcp:2222
```

Keep it shut:

- Default `AGENT_SSH=0` and no flag file -> the script logs `agent-ssh: off` and
  starts nothing.
- Even with `AGENT_SSH=1`, no flag file -> no listener. Even with the flag file,
  `AGENT_SSH=0` -> no listener.
- During testing, open the flag on purpose and remove it after:
  `adb shell su -c 'rm /data/adb/boot-ai/agent.enable; cat /data/local/tmp/boot-ai/agent.pid | xargs kill'`
  then reboot to prove it stays closed.
- Key-only, no root password, no empty password, non-default port 2222. The log
  records the pid and port; `agent.log` has connection messages.
- adb over TCP on port 5555 is also a network shell door (`ENABLE_ADB_TCP=1`
  in config). It still needs the PC's authorized adb key, but turn it off
  (`ENABLE_ADB_TCP=0`) if you want only USB adb.

## 5. Install on the phone

This was run on the phone on 2026-12-23 (over USB adb from the Fedora box; see
`proof/phone-run.txt`). Use USB adb for the setup; do not switch to Wi-Fi adb
for the first test. All changes are under `/data` and are reversible (no flash,
no partition change).

Note: `/data/local/tmp/boot-ai` is created root-owned, so `adb push` as the
shell user can fail with `Permission denied`. Push to `/data/local/tmp/` and
move the files with `su` (as below), or `chmod 755` the directory first.

```sh
SERIAL=PHONE_SERIAL
# 0. Build on the PC.
sh tools/boot-ai/build.sh

# 1. Copy binary, script and config to the phone.
adb -s $SERIAL push tools/boot-ai/bin/boot-ai-proxy-arm64 /data/local/tmp/boot-ai-proxy.arm64
adb -s $SERIAL push tools/boot-ai/boot/boot-ai.sh /data/local/tmp/boot-ai.sh.tmp
adb -s $SERIAL push tools/boot-ai/boot/config.example.sh /data/local/tmp/boot-ai-config.tmp
adb -s $SERIAL shell 'su -c "mkdir -p /data/local/tmp/boot-ai/bin; chmod 755 /data/local/tmp/boot-ai /data/local/tmp/boot-ai/bin; mv /data/local/tmp/boot-ai-proxy.arm64 /data/local/tmp/boot-ai/bin/boot-ai-proxy; mv /data/local/tmp/boot-ai.sh.tmp /data/local/tmp/boot-ai/boot-ai.sh; mv /data/local/tmp/boot-ai-config.tmp /data/local/tmp/boot-ai/config.sh; chmod 755 /data/local/tmp/boot-ai/bin/boot-ai-proxy /data/local/tmp/boot-ai/boot-ai.sh; chmod 644 /data/local/tmp/boot-ai/config.sh"'
adb -s $SERIAL shell 'su -c "ls -l /data/local/tmp/boot-ai /data/local/tmp/boot-ai/bin /data/local/tmp/qwen4/bin/llama-server-pager /data/local/tmp/qwen4/models"'

# 2. Edit the config on the phone (pull, edit, push).
adb -s $SERIAL pull /data/local/tmp/boot-ai/config.sh /tmp/rtwo-boot-ai-config.sh
#    Set HOTSPOT_SSID and HOTSPOT_PASS (>= 8 chars). Leave API_KEY empty or use
#    the same key as the MotoQwen app. Leave PROXY_TOKEN empty and AGENT_SSH=0.
#    Leave HOTSPOT_SSID/PASS EMPTY for the first manual test (step 3).
adb -s $SERIAL push /tmp/rtwo-boot-ai-config.sh /data/local/tmp/rtwo-cfg.tmp
adb -s $SERIAL shell 'su -c "mv /data/local/tmp/rtwo-cfg.tmp /data/local/tmp/boot-ai/config.sh; chmod 644 /data/local/tmp/boot-ai/config.sh"'
```

### 5.1 Test the model + proxy by hand first (hotspot fields empty)

With `HOTSPOT_SSID`/`HOTSPOT_PASS` empty, the script skips the hotspot and does
not cut your USB or Wi-Fi connection.

```sh
adb -s $SERIAL shell 'su -c "BOOT_AI_BASE=/data/local/tmp/boot-ai START_DELAY=0 sh /data/local/tmp/boot-ai/boot-ai.sh"'
adb -s $SERIAL shell 'cat /data/local/tmp/boot-ai/started.log; echo ---; cat /data/local/tmp/boot-ai/boot.log'
adb -s $SERIAL forward tcp:8000 tcp:8000
curl -sS http://127.0.0.1:8000/healthz          # expect: ok
curl -sS http://127.0.0.1:8000/api/status       # expect: ready or loading
curl -sS -N -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello."}]}' \
  http://127.0.0.1:8000/api/chat                # expect: SSE data: lines
adb -s $SERIAL shell 'su -c "P=\$(cat /data/local/tmp/boot-ai/llama.pid); ps -p \$P -o pid,rss,args; cat /proc/\$P/oom_score_adj"'
# Stop the test processes before the next step:
adb -s $SERIAL shell 'su -c "for f in /data/local/tmp/boot-ai/llama.pid /data/local/tmp/boot-ai/proxy.pid; do [ -f \$f ] && kill \$(cat \$f); done"'
```

If the model fails, read `/data/local/tmp/qwen4/boot-server.log` and
`boot.log`. Confirm the model path in config matches both shards
(`...-00001-of-00002.gguf` is the one to open; shard 2 must be next to it).

### 5.2 Test the hotspot command before installing the boot hook

Over USB adb, put the real `HOTSPOT_SSID`/`HOTSPOT_PASS` in config, then test
the exact command the script will run:

```sh
adb -s $SERIAL shell 'su -c "cmd wifi start-softap TESTSSID wpa2 testpass123; echo rc=\$?"'
adb -s $SERIAL shell 'cmd wifi status; ip -4 addr'
# If it works, stop it for now:
adb -s $SERIAL shell 'su -c "cmd wifi stop-softap"'
```

Warning: starting or stopping the hotspot drops Wi-Fi. Use USB adb for this
step. If `cmd wifi start-softap` is rejected, stop here and find the working
way to start the hotspot (saved hotspot toggle, Settings automation) before
installing the boot hook. The boot script alone cannot fix a rejected command.

### 5.3 Install the Magisk boot hook

```sh
adb -s $SERIAL shell 'su -c "cp /data/local/tmp/boot-ai/boot-ai.sh /data/adb/service.d/91-boot-ai.sh; chmod 755 /data/adb/service.d/91-boot-ai.sh; ls -l /data/adb/service.d"'
```

Keep `/data/adb/service.d/99-tuning.sh` intact. Reboot:

```sh
adb -s $SERIAL reboot
```

Unplug USB for the true blind test, or keep the cable nearby for recovery.

## 6. What to check after the first reboot (no screen)

Measured on the phone: reboot to serving was about **53 s** (boot_completed at
35 s, 12 s delay, model loaded 4.6 s later, proxy and hotspot up at about 53 s).
Wait about 60 s, then:

1. **Join the phone hotspot from the laptop** (`HOTSPOT_SSID`). With no
   internet, the phone is still the gateway.
2. **Find the phone IP:** on Linux `ip -4 route show default` -> the gateway is
   the phone; on Windows `ipconfig` -> "Default Gateway" on the hotspot adapter.
   Do not assume `192.168.43.1`; read the gateway.
3. **From the laptop:**
   ```sh
   curl -sS http://<phone-ip>:8000/healthz      # ok
   curl -sS http://<phone-ip>:8000/api/status   # ready or loading
   curl -sS http://<phone-ip>:8000/ | head -5   # HTML page
   # and open http://<phone-ip>:8000/ in a browser
   ```
4. **adb over the hotspot (RSA auth still applies):**
   ```sh
   adb connect <phone-ip>:5555
   adb devices                     # <phone-ip>:5555  device
   ```
   If it shows `unauthorized`, the host key is not the one accepted on the
   phone; plug USB and accept the prompt (the screen is off but adb keys work
   over USB if this PC was already authorized).
5. **Read the logs without a screen:**
   ```sh
   adb shell cat /data/local/tmp/boot-ai/started.log
   adb shell cat /data/local/tmp/boot-ai/boot.log
   adb shell cat /data/local/tmp/boot-ai/proxy.log
   adb shell su -c 'tail -n 80 /data/local/tmp/qwen4/boot-server.log'
   ```
   Expected in `started.log`: `model_alive=1`, `proxy_alive=1`.
6. **Process, memory, thermal, network:**
   ```sh
   adb shell 'ps -A | grep -E "llama-server|boot-ai-proxy"'
   adb shell su -c 'P=$(cat /data/local/tmp/boot-ai/llama.pid); cat /proc/$P/oom_score_adj'   # -1000
   adb shell 'ip -4 addr; cmd wifi status'
   adb shell 'cat /proc/meminfo | head -5'
   adb shell 'dumpsys meminfo | head -20'
   adb shell 'logcat -d | grep -i -E "lowmemorykiller|lmk" | tail -20'
   adb shell 'for z in /sys/class/thermal/thermal_zone*/type; do echo "$z $(cat $z) $(cat ${z%type}temp)"; done'
   ```
7. **One real chat from the laptop page** and watch it stream. The first reply
   after boot can be slow (model page-in and prompt prefill). Check the server
   log and `MemAvailable` during and after.

## 7. Recovery if the phone boots and does not serve

Do these in order. This design never touches `boot`, `init_boot`, `vendor_boot`,
`vbmeta`, or `super`, so recovery is a file change, not a flash.

1. **USB adb works (best path):**
   ```sh
   adb devices
   adb shell cat /data/local/tmp/boot-ai/boot.log
   adb shell su -c 'rm /data/adb/service.d/91-boot-ai.sh'
   adb reboot
   ```
   Android boots as before, without the boot script.
2. **Only Wi-Fi adb works:** get the phone IP from the laptop default gateway
   (section 6), then `adb connect <phone-ip>:5555`. If it says `device`, run the
   remove command above. If it says `unauthorized` and USB is not available, go
   to step 4.
3. **Phone is on the hotspot but the page does not answer:** the hotspot and
   adb are up, so use adb to read `boot.log` and `proxy.log`. For a broken
   model path, the rollback used in the fail-safe test (section 2.5) was:
   ```sh
   adb -s $SERIAL push /tmp/rtwo-final2-config.sh /data/local/tmp/restore-cfg.tmp
   adb -s $SERIAL shell 'su -c "cp /data/local/tmp/restore-cfg.tmp /data/local/tmp/boot-ai/config.sh; chmod 644 /data/local/tmp/boot-ai/config.sh; rm /data/local/tmp/restore-cfg.tmp; sync"'
   adb -s $SERIAL reboot
   ```
   Keep a copy of the good config before any config edit. If USB adb is gone,
   use hotspot adb (`adb connect <laptop-gateway>:5555`) or the bootloader route
   in step 4. Common fixes:
   - `model: SKIP` or `model_alive=0`: wrong path in `config.sh`, or missing
     model shard, or the server log has the error. Fix config and reboot.
   - `proxy: SKIP`: binary not pushed or not `chmod 755`.
   - `hotspot: cmd wifi start-softap rc=...`: the hotspot command failed; use
     USB adb to start it by hand, then fix the boot method before the next
     reboot.
   - Page loads but reply errors: llama-server is not running or the upstream
     key does not match `API_KEY`. Check `proxy.log` and `boot-server.log`.
4. **No USB adb, no network, black screen:** the phone still boots Android.
   Force the bootloader (Volume Down + Power about 3 s from off, per
   `rescue/RESTORE-PLAN.md` Case B), then on Fedora:
   ```sh
   sh rescue/flash.sh -n --from-adb --image /home/user/rtwo-backups/1-5-stock/init_boot-1-5-stock.img   # dry run, must exit 0
   sh rescue/flash.sh --from-adb --image /home/user/rtwo-backups/1-5-stock/init_boot-1-5-stock.img
   ```
   (Use the exact Case B steps in `rescue/RESTORE-PLAN.md`; if adb is not
   alive, `sh rescue/flash.sh -n --image ...` then real, from the bootloader.)
   This restores stock `init_boot_b`, which turns Magisk off and disables all
   `service.d` scripts, so Android boots clean. No data is wiped. Then root
   again with the avbfix image (`--magisk`, Case C step 3), remove
   `/data/adb/service.d/91-boot-ai.sh`, and reboot.
5. **Bad config file:** you can also remove the config or the script over adb;
   with no script in `service.d`, nothing starts at boot.

The model's own guard is `oom_score_adj=-1000` (set by the script). It keeps
lmkd from killing the server; it does not stop Android from killing other
background apps under memory pressure.

## 8. What can lock the phone out

- **Running the script over Wi-Fi adb while it starts the hotspot.** Starting
  the hotspot changes the Wi-Fi interface and can drop Wi-Fi adb. Always run the
  first test and the install over USB adb.
- **A bad hotspot command or bad SSID/password.** `cmd wifi start-softap`
  worked on this Android 16 phone, but a bad SSID/password would still leave no
  hotspot and no network; USB adb is the way back. The hotspot subnet changes
  per start (`10.187.184.8`, then `10.132.123.31`), so always read the laptop
  default gateway.
- **`ENABLE_ADB_TCP=1` restarting adbd.** If `stop adbd` / `start adbd` does not
  come back, USB adb drops until reboot. The hotspot still starts; use the
  hotspot page or reboot.
- **Wrong paths in `config.sh`** (model shard, binary, config not readable):
  model/proxy skip, hotspot still starts. USB adb or the bootloader route gets
  you in.
- **No screen and no USB cable:** the only remaining doors are hotspot + adb TCP
  or hotspot + page. If the hotspot never came up, you must force the bootloader
  and use the Fedora box (section 7.4).
- **Memory pressure:** the model uses most of free RAM. `oom_score_adj=-1000`
  protects it, but heavy background work or a larger pager cache can cause LMK
  kills of other processes or slow boot. Keep the trimmed defaults (2000 MiB
  cache, hot 16, idx_hot 8) and keep chats under about 9k tokens; 16k is out as
  a safe default (section 2.3).
- **Agent door left open:** `AGENT_SSH=1` plus the flag file is a root shell on
  the Wi-Fi. Keep both off, use key-only auth, and remove the flag when done.
  adb TCP 5555 is also open to the hotspot when `ENABLE_ADB_TCP=1`.
- **Do not remove the launcher, SystemUI, Settings or Magisk** while doing this;
  the current build keeps them for recovery and for the existing check scripts.
