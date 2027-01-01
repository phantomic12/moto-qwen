# MotoQwen app

A small native Kotlin Android app for the rooted Motorola Edge+ 2023 (`rtwo`) that
runs Qwen4-35B-A3B as a local AI node. It replaces the PC-over-adb workflow for
daily use: pick a model, start/stop `llama-server`, download recommended models,
check the OpenAI-compatible server, watch live stats, and update the app from
GitHub releases.

It has no analytics, no third-party libraries, one foreground service that only
runs while a model server runs, and stays idle otherwise. UI is plain Android
views (no Compose, no AndroidX, no appcompat).

## Build

Requirements: JDK 17+ (Android Studio JBR 21 works) and Android SDK
platform 36 and build-tools 36.0.0. On Windows Git Bash:

```sh
export JAVA_HOME="/c/Program Files/Android/Android Studio/jbr"
export PATH="$JAVA_HOME/bin:$PATH"
export ANDROID_HOME="C:/path/to/android-sdk"

cd app
gradle --no-daemon assembleRelease testDebugUnitTest
```

The APK lands at:

```
app/app/build/outputs/apk/release/app-release.apk
```

`assembleDebug` puts it at `app/app/build/outputs/apk/debug/app-debug.apk`.
The release build is signed with the debug key so it can be installed headless.
Replace `signingConfig` in `app/app/build.gradle.kts` with a real release keystore
before publishing OTA updates.

The build folder is in `.gitignore`; the APK is not committed. See
`docs/android-toolchain.md` for the headless SDK and Gradle setup used on this
PC (they live outside the repo).

## Install

The phone must have Magisk root with the `Shell` grant allowed (Superuser tab ->
+ -> Show system apps -> Shell), because the app calls `su -c` for all file and
server work. The `llama-server`/`llama-server-pager` binaries and model files must
already exist in `/data/local/tmp/qwen4/`.

```sh
adb push app/app/build/outputs/apk/release/app-release.apk /data/local/tmp/motoqwen.apk
adb shell su -c 'pm install -r /data/local/tmp/motoqwen.apk'
# or from the PC: adb install -r app/app/build/outputs/apk/release/app-release.apk
```

On first run allow notifications (for the server notification) and, if you use
the Updates tab, allow "Install unknown apps" for MotoQwen.

## Permissions and root

- `INTERNET`: Hugging Face search/download, GitHub release check, `127.0.0.1` stats.
- `POST_NOTIFICATIONS`: foreground server notification (Android 13+).
- `REQUEST_INSTALL_PACKAGES`: install a downloaded update APK through the system
  package installer.
- `FOREGROUND_SERVICE` and `FOREGROUND_SERVICE_SPECIAL_USE`: the one service that
  polls stats and keeps the notification alive while a model runs. The service
  stops itself when the server pid is gone.
- Root (`su`): scan `/data/local/tmp` model folders, start/stop the server binary,
  set `oom_score_adj=-1000` on the server, move downloads into the model folder,
  delete models, read thermal zones, read the server log.

## Paths and server facts it uses

- Binary: `/data/local/tmp/qwen4/bin/llama-server-pager`, else
  `/data/local/tmp/qwen4/bin/llama-server` (the docs include both names; the app
  prefers `llama-server-pager` because the pager scripts used that name).
- Models: `/data/local/tmp/qwen4/models` and `/data/local/tmp/models` (plus one
  subfolder level, so split shards work). Downloads go to
  `/data/local/tmp/qwen4/models`.
- Log and pid: `/data/local/tmp/qwen4/app-server.log` and `app-server.pid`.
- Flags: `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` for
  Qwen4 only, then `--perf --metrics -c <ctx> -t <threads> -ngl 0 --fit off
  --no-mmproj --no-warmup --reasoning off --host 0.0.0.0 --port <port> -np 1
  --no-webui --seed 1 --temp 0 --cache-ram 0 --no-cache-idle-slots`, and
  `--api-key <key>` when a key is set.
- Env for Qwen4: `LLAMA_MMAP_ADVICE=random`, `LLAMA_EXPERT_PAGER_MB=<cache>`,
  `LLAMA_EXPERT_PAGER_POLICY=lru`, `LLAMA_EXPERT_PAGER_WORKERS=<workers>`,
  `LLAMA_EXPERT_PAGER_DEBUG=1`.

## Screens

### Model

Scans the model folders (name, size, files, quant). Pick the active model, set
context size, compute threads, pager cache MB, read workers and port, and start or
stop the server. Presets (Measured 6 tok/s, Low RAM, Long context with K8V4 +
paged KV, Small model) fill the fields, and switches set `LLAMA_PAGER_LFU=1`
(Qwen4 only), `LLAMA_KV_K8V4=1` and `LLAMA_KV_PAGED=1` (KV dir
`/data/local/tmp/qwen4/kv-paged`). K8V4 scales the KV estimate by 0.39. A memory budget is shown before apply: dense/model estimate,
cache, KV estimate (Qwen4: 25 KiB/token = 20 KiB attention + 5 KiB indexer; other
models: rough 36 KiB/token), runtime, total against `MemAvailable` from
`/proc/meminfo`. It warns on context above the measured 16384 limit, on less than
700 MB headroom, above the ~3.2 GB practical ceiling, and refuses to start when
the estimate is above `MemAvailable`. These are estimates from the repo docs, not
live measurements.

### Library

Curated list for this phone from `docs/ternary-models.md` and `docs/qwen-fit.md`
(Maple-Preview, Tarkh Qwen4-35B-A3B, Tarkh MiniCPM5-15B v2-S, MiniCPM5-15B Q4_K_M,
Boole-1.7B, Millie, Qwen4 UD-IQ1_S, Qwen3.6 TQ1_0, CAT-Q, Ternary Nemotron,
Qwen2.5 1.5B/Coder 1.5B/3B, Qwen3 1.7B/4B) with file name, size, expected tokens/s
(estimates are marked), license, link, and a Download button. Tarkh `.tarkh`
files download into the model folder, but they need the Tarkh app to run (not
llama-server) and are not shown in the Model tab. Each card shows tags (ternary,
MoE, dense, NPU-ready, Tarkh) and a tag filter row narrows the list.

v0.1.3 adds a Server quick state section at the top of Library: running pid or
stopped, Start last model, Stop server, Refresh, and a Use button on each
installed model that stops the old server and starts the picked model with the
saved settings after the memory budget check.

Search box: type `owner/name` to list that Hugging Face repo's GGUF files, or
words to search repos. Files show size and the HF LFS sha256 when available. A
download streams to app-private storage while hashing, verifies against the HF
sha256 when present, then root moves it into `/data/local/tmp/qwen4/models` and
chmods it. Installed models can be deleted.

### Chat (v0.1.3)

Text chat against the local server via `/v1/chat/completions` (non-streaming,
`temperature 0`, `seed 1`). While a request runs, the screen polls `/metrics`
every second and shows live prompt and generation tokens/s. After the reply it
shows the server timings (prompt t/s, generation t/s, token counts) and wall
time. Copy or share the last reply. The transcript saves automatically to
`filesDir/chat-history.json` and loads again on open; New chat clears it.
Labels under the buttons say "Copy last reply" and "Share last reply".

Blood chat server: when the production `qwen4-chat-server` answers `GET /healthz`
on port 8090 and nothing answers on the saved port (default 8080), Chat and the
benchmark use `POST /chat` with `{"prompt":..., "max_tokens":N}` instead. That
engine has no `/v1` API, no `/metrics` and no streaming, so the reply rates
(`tokens_per_s`, `prefill_tokens_per_s`) show after the reply and live counters
are not shown. Chat history is sent as a plain `User:` / `Assistant:` transcript.

### Server

Shows the LAN URL (`http://<phone-ip>:<port>/v1`), copies the URL and API key,
and runs the `/v1/models` check that shows the HTTP answer or the error (with the
Blood chat server it reports `/healthz ok` and the `/chat` endpoint instead). The
Engine line names the server that answers now. The log viewer shows
`/data/local/tmp/qwen4/app-server.log` when it is not empty, else
`/data/local/tmp/qwen4chat/qwen4-chat.log`. The server binds `0.0.0.0` so it is
reachable on the home network.

API key: the app generates a random 32-hex key on first run and passes it to
llama-server as `--api-key`, so clients must send
`Authorization: Bearer <key>`. The key can be copied, changed, regenerated, or
cleared (empty field = no auth on the home network). Restart the server after a
key change.

### Stats

The Stats tab also has a benchmark button: it sends a fixed prompt (64 max
tokens, temperature 0, seed 1) and records prompt t/s, generation t/s, token
counts and wall time. The last 10 runs are kept in preferences.


While the server runs, the foreground service polls every 2 s and the screen
shows: generation tokens/s now (delta of `/metrics` counter), average since poll
start, prompt tokens/s now, prompt and generation token totals, context
total from `/props` and `/slots` (context used only when the server reports it;
the tested llama-server build does not, so it shows `n/a`), KV cache usage when
reported, pager cache hit rate, read MB/token, hits/misses/read bytes, pager
configuration, memory used and available, swap used, temperature from thermal
zones, and the active experts section. Requests shows `n/a` when the server has
no `requests_total` metric (the tested build has none).

Active experts: the current pager binary does not report live active experts.
It logs an end-of-run summary (`[expert-pager] cache=... hit_rate=... read_bytes=...`),
periodic `[pager-dbg]` totals when `LLAMA_EXPERT_PAGER_DEBUG=1`, and an optional
full routing trace file (`LLAMA_EXPERT_PAGER_TRACE`). The patch
`patches/qwen4-pager-ids.patch` adds env `LLAMA_PAGER_IDS=1` (off by default):
inside `ggml_expert_pager_prepare` in `ggml/src/ggml-cpu/expert-pager.c` it prints
one stderr line per layer for each generated token:
`[pager-ids] layer=%d n=%d ids=%d,%d,...`. The flag is read once and cached, so a
normal run with the flag unset only checks one cached integer per prepare call.
The app shows any `[pager-ids]` line it finds in the server log. With the patch
off or the env unset, it says "Not reported by the current pager binary" and no
numbers are faked.

### What Stats shows when the pager patch is off (end-of-run totals only)

- While the server runs and the patch is off: live tokens/s, prompt vs generation,
  context, memory, swap and temperature come from `/metrics`, `/props`, `/slots`
  and `/proc/meminfo`. Live pager hit rate and read MB/token show
  `n/a until the run ends with the current pager` (or values from
  `[pager-dbg]` lines when the app sets `LLAMA_EXPERT_PAGER_DEBUG=1` for Qwen4).
  Active experts show "Not reported by the current pager binary".
- After the server stops: the Stats screen reads the log and shows the last
  end-of-run summary line as "End-of-run pager totals": cache MB, slots, policy,
  hit rate and total pager read bytes. This is the pager's own atexit line, not
  a live value. If the log has no such line, the screen says so.
- The screen never fills missing live values with estimates.

### Updates

Source is the public repo `phantomic12/moto-qwen` on GitHub:
`https://api.github.com/repos/phantomic12/moto-qwen/releases/latest`. The app
picks the release's `*.apk` asset (preferring a name with `motoqwen` or
`release`), compares the tag with `BuildConfig.VERSION_NAME` (0.1.3), downloads
the APK, verifies its SHA256 against the GitHub asset `digest` field when the
API provides one (and says so plainly if it does not), then installs through
Android's `PackageInstaller` (system confirmation dialog). Release `v0.1.2` has
asset `motoqwen-0.1.2.apk` (previous assets are `motoqwen-0.1.1.apk` and
`motoqwen-0.1.0.apk`). v0.1.3 is the current build and its release asset is
`motoqwen-0.1.3.apk`.
If the repo has no release, the screen says HTTP 404.

## Phone test status (v0.1.1 on rtwo)

Tested on the motorola edge+ 2023 (`rtwo`, Android 16, Magisk 31100) over
network adb, model `Qwen3-1.7B-Q4_0.gguf`:

- Install, launch, Magisk root access, model scan and memory budget work.
- Start and stop from the app work. The server listens on `0.0.0.0:8080`;
  `/v1/models`, `/props` and `/slots` answer from the PC on the LAN, and 401
  is returned without the API key.
- Real measured speed from `/metrics`: 30.50 generation tokens/s and 96.84
  prompt tokens/s. After stop, the process is gone and about 1.8 GB RAM is back.
- The foreground service runs with type `specialUse` and updates the Stats tab.
- Hugging Face repo listing, download with SHA256 match, and delete work.
- The Updates tab reads the GitHub release, shows its digest, and compares the
  version.

Fixed during the phone test (all in v0.1.1): startup crash from a wrong view
cast, model not selected after scan, blank Stats screen, cleartext HTTP blocked
by Android, poller not restarted when the server already runs, poll wakeup
stopping the service loop, duplicate view crash on repo file list, missing
Updates status view, and wrong Requests fallback.

## Phone test status (v0.1.3 on rtwo)

Tested on rtwo (Android 16, Magisk root) with the Blood chat server
(`qwen4-chat-server`, pid 2104) as production on port 8090:

- Install over v0.1.2, launch, no crash with a server running, no crash after
  rotation.
- Chat: prompt "Say hi in three words" returned "Hey there, friend!" with
  prompt 4.63 tok/s (29 tok), generation 0.64 tok/s (5 tok), wall 7.8 s; history
  reloaded after app restart; Share opened the Android chooser; New chat cleared
  the saved transcript.
- Server tab: Engine line showed the Blood chat server on port 8090; the log
  viewer and auto-refresh showed `qwen4-chat.log`.
- Library: Server quick state showed the Blood engine; tag filter "Tarkh"
  showed 2 models; Stop returned "not running" (the app PID file is absent) and
  the production engine stayed up.
- Model: the four presets filled the fields; the Long context preset turned on
  all three switches and lowered the KV estimate; the Measured preset turned
  them off again.
- Stats: benchmark ran on the Blood engine and recorded a run (prompt 6.41 tok/s,
  gen 2.79 tok/s, 36/58 tokens, wall 20.8 s).
- Not tested on the phone: Start, Stop and Use via the app on the pager path,
  because production now uses the Blood engine and starting the pager would
  launch a second engine.

Still not phone-tested: Qwen4 pager start with the full 21 GB model, end-of-run
pager summary parsing, the `[pager-ids]` patch line, and completing the
PackageInstaller install dialog for OTA. Not implemented on purpose: no live
active-expert numbers without the pager patch above; no model download resume;
no llama.cpp binary installation; the app does not build or push the patched
pager binary.

## Unit tests

`app/app/src/test/java/com/phantomic12/motoqwen/CoreTest.kt` covers model list
parsing, quant detection, meminfo, memory budget verdicts, `/metrics` parsing,
pager log lines, temperature picking, version comparison and the curated list.
