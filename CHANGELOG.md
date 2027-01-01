# Changelog

## v0.1.3 (2027-01-01)

New app features for MotoQwen (version code 4):

- **Chat tab.** Talks to the local server through `/v1/chat/completions` (non-streaming, temperature 0, seed 1). Shows the prompt and generation tokens/s from the server timings after each reply, and a live prompt/generation tokens/s readout from `/metrics` while the request runs. Copy or share the last reply. Chat history saves to app storage and loads again on open; "New chat" clears it.
- **Server log on the Server tab.** Shows the tail of `app-server.log` with a "Refresh log now" button and an auto-refresh checkbox (every 2 s while on the tab).
- **Quick server state on the Library tab.** Shows running pid or stopped, with Start last model, Stop server, Refresh, and a "Use" button on each installed model that stops the old server and starts the chosen model with the saved settings (after the memory budget check).
- **Presets and pager options on the Model tab.** Four presets (Measured 6 tok/s, Low RAM, Long context with K8V4 + paged KV, Small model), plus switches for the LFU whole-expert hot pool (`LLAMA_PAGER_LFU=1`, Qwen4 only), K8V4 compact KV (`LLAMA_KV_K8V4=1`), and block-paged KV (`LLAMA_KV_PAGED=1` with a KV dir under `/data/local/tmp/qwen4/kv-paged`). The memory budget uses a 0.39 KV scale when K8V4 is on.
- **Model tags and filter in the Library.** Every curated card shows tags (ternary, MoE, dense, NPU-ready, Tarkh) and the library has a tag filter row.
- **Benchmark on the Stats tab.** One button runs a fixed prompt (64 max tokens, temp 0) and records prompt t/s, generation t/s, token counts and wall time. The last 10 runs are kept.

Blood chat server support (the production engine on rtwo): the app detects `qwen4-chat-server` on port 8090 by `GET /healthz` when no server answers on the saved port. Chat and benchmark then use `POST /chat` (no `/v1` API, no `/metrics`), so reply rates show after each reply and live counters are not shown. The Server tab names the active engine, the log viewer falls back to `/data/local/tmp/qwen4chat/qwen4-chat.log`, and the model and library status lines report the engine instead of the pager binary. Start, Stop and Use still target the old llama-server-pager PID file and log path; the Blood engine is managed by `tools/qwen4-chat/start.sh` and `stop.sh`.

Phone test fixes (rtwo, Android 16): no crash when the app starts while a server is running (background service start is skipped), and no crash when a delayed refresh runs after the activity is destroyed by rotation.

No new permissions. No third-party libraries. Existing v0.1.2 screens and server flags are unchanged unless a new switch is turned on.

## v0.1.2 (2026-12-22)

- Added newer ternary and Tarkh models to the library and docs.
- App `motoqwen-0.1.2.apk`.

## v0.1.1

- Bug fixes from the first phone test (startup crash, model selection, Stats screen, cleartext HTTP, poller restart).

## v0.1.0

- First MotoQwen app release.
