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
stop the server. A memory budget is shown before apply: dense/model estimate,
cache, KV estimate (Qwen4: 25 KiB/token = 20 KiB attention + 5 KiB indexer; other
models: rough 36 KiB/token), runtime, total against `MemAvailable` from
`/proc/meminfo`. It warns on context above the measured 16384 limit, on less than
700 MB headroom, above the ~3.2 GB practical ceiling, and refuses to start when
the estimate is above `MemAvailable`. These are estimates from the repo docs, not
live measurements.

### Library

Curated list for this phone from `docs/ternary-models.md` and `docs/qwen-fit.md`
(Maple-Preview, Millie, Qwen4 UD-IQ1_S, Qwen3.6 TQ1_0, CAT-Q, Ternary Nemotron,
Qwen2.5 1.5B/Coder 1.5B/3B, Qwen3 1.7B/4B) with file name, size, expected tokens/s
(estimates are marked), license, link, and a Download button.

Search box: type `owner/name` to list that Hugging Face repo's GGUF files, or
words to search repos. Files show size and the HF LFS sha256 when available. A
download streams to app-private storage while hashing, verifies against the HF
sha256 when present, then root moves it into `/data/local/tmp/qwen4/models` and
chmods it. Installed models can be deleted.

### Server

Shows the LAN URL (`http://<phone-ip>:<port>/v1`), copies the URL and API key,
and runs the `/v1/models` check that shows the HTTP answer or the error. The
server binds `0.0.0.0` so it is reachable on the home network.

API key: the app generates a random 32-hex key on first run and passes it to
llama-server as `--api-key`, so clients must send
`Authorization: Bearer <key>`. The key can be copied, changed, regenerated, or
cleared (empty field = no auth on the home network). Restart the server after a
key change.

### Stats

While the server runs, the foreground service polls every 2 s and the screen
shows: generation tokens/s now (delta of `/metrics` counter), average since poll
start, prompt tokens/s now, prompt and generation token totals and requests,
context used/total from `/slots` and `/props`, KV cache usage, pager cache hit
rate, read MB/token, hits/misses/read bytes, pager configuration, memory used and
available, swap used, temperature from thermal zones, and the active experts
section.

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
`release`), compares the tag with `BuildConfig.VERSION_NAME` (0.1.0), downloads
the APK, verifies its SHA256 against the GitHub asset `digest` field when the
API provides one (and says so plainly if it does not), then installs through
Android's `PackageInstaller` (system confirmation dialog). Release `v0.1.0` has
asset `motoqwen-0.1.0.apk`. If the repo has no release, the screen says HTTP 404.

## What is real and what needs a phone test

Built and unit-tested on the PC only (this turn did not touch the phone):

- Real: app builds, unit tests pass, all screens and flows are implemented
  against the documented paths and flags.
- Needs a phone test: `su` behavior under Magisk, server start/stop and log
  live update, `/metrics` + `/props` + `/slots` parsing on the real
  `llama-server-pager`, pager debug/summary parsing, thermal zones, Hugging Face
  downloads and root move, LAN reachability, foreground service lifecycle on
  Android 16, and the PackageInstaller update flow.
- Stub / not implemented on purpose: no live active-expert numbers without the
  pager patch above; no model download resume; no llama.cpp binary installation;
  the app does not build or push the patched pager binary.

## Unit tests

`app/app/src/test/java/com/phantomic12/motoqwen/CoreTest.kt` covers model list
parsing, quant detection, meminfo, memory budget verdicts, `/metrics` parsing,
pager log lines, temperature picking, version comparison and the curated list.
