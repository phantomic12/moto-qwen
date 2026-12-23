# moto-qwen

A rooted Motorola Edge+ 2023 (`rtwo`, Snapdragon 8 Gen 2, 8 GB RAM, Android 16)
that runs **Qwen4-35B-A3B** straight from phone flash as a local AI node, with
Qwen3-1.7B on the Hexagon NPU for fast small jobs. No cloud, no server.

## Headline numbers (measured on the phone)

| What | Result | Where |
|---|---:|---|
| Qwen4-35B-A3B (UD-IQ1_S, 21.27 GB), custom expert pager, LRU 2.5 GB, 4 threads, 8 workers, 128 tokens | **6.0 tokens/s** (median, 5 repeats) | `docs/qwen4-35b-phone.md` section 11.6 |
| Same phone, expert reads off (no flash reads, CPU only) | **10.7 tokens/s ceiling** | `docs/qwen4-35b-phone.md` section 11.6 |
| Qwen4-35B-A3B with plain mmap, no pager (first run) | 0.02-0.03 token/s | `docs/qwen4-35b-phone.md` section 9.4 |
| Qwen3-1.7B Q4_0 on the Hexagon NPU (HTP v73), decode | **40.4 tokens/s** (CPU: 5.7) | `docs/npu-build.md` |
| Debloat: system packages removed, free RAM after | 59 removed, `MemAvailable` 3.85 GiB | `rescue/debloat/REPORT.md` |

The 6.0 vs 10.7 gap is exposed flash-read wait: each token still reads about
37 MB of routed experts from UFS. See `docs/qwen4-35b-phone.md` section 11.6.

## Android control app

The `app/` folder holds the MotoQwen control app for the phone (`com.phantomic12.motoqwen`,
Kotlin, no third-party libraries). Latest release is **v0.1.3**; the release APK builds to
`app/app/build/outputs/apk/release/app-release.apk`. See `app/README.md` for build steps,
the screens (Model, Library, Chat, Server, Stats, Updates) and phone test notes, and
`CHANGELOG.md` for what changed in each version.

## Folder map

- `rescue/` - stock `-1-5` images and sums, `flash.sh`, `wait-and-flash.sh`,
  `doctor.sh`, `usbvm.sh`, plus `rescue/debloat/` (debloat and wipe scripts
  with `REPORT.md`) and `rescue/RESTORE-PLAN.md` (the single source for which
  image is which build, and how to get the phone back to stock).
- `docs/` - the research and results:
  - `qwen4-35b-phone.md` - Qwen4 fit, phone runs, expert pager design and results.
  - `qwen-fit.md` - which Qwen models fit in 7.13 GiB of RAM.
  - `npu-path.md` - NPU options for `rtwo` (Hexagon v73).
  - `npu-build.md` - `ggml-hexagon` build and measured 40.4 tokens/s.
  - `npu-gpu-split.md` - plan for splitting layers between NPU and GPU.
- `patches/` - llama.cpp patches for the expert pager, the UFS read test,
  `madv_test.c`, a saved routing trace, and `patches/pager-run/` run scripts.
- `bench/` - scripts that run work on the phone (`ufs_rand`, `gate1`, write audit).
- `tests/` - shell test suites with stub `adb`/`fastboot`; `sh tests/run-all.sh`
  runs all four (about 4 minutes, 267 assertions).
- `AGENTS.md` - hard-won hardware notes (USB, fastbootd, slot, drivers).

## How to repeat the main results

1. **Read the fit and the limits first:** `docs/qwen-fit.md` and
   `docs/qwen4-35b-phone.md`. You need about 2.5 GB of RAM for the pager cache,
   Android 16, Magisk root, and the model on `/data/local/tmp` (not `/sdcard`).
2. **Build llama.cpp for Android arm64** with the pager patches from
   `patches/` and the flags in `docs/qwen4-35b-phone.md` section 8.
3. **Download Unsloth `UD-IQ1_S`** (two shards, 21.27 GB) and check the SHA256
   values in `docs/qwen4-35b-phone.md` section 8.
4. **Run the pager settings that gave 6.0 tokens/s:** LRU 2.5 GB, 4 compute
   threads, 8 read workers, 512 context, `-ngl 0`, `--load-mode mmap
   --lazy-mode on`, `-ot per_layer_token_embd=CPU`. The exact command and the
   quiet measurement method are in section 11.6.
5. **NPU path:** build `ggml-hexagon` as in `docs/npu-build.md` and run
   Qwen3-1.7B Q4_0 with `-ngl 99 --device HTP0` and
   `GGML_HEXAGON_HOSTBUF=0` for 40.4 tokens/s decode.
6. **Phone rescue and restore:** read `rescue/RESTORE-PLAN.md` first, and run
   `sh rescue/flash.sh -n` (dry run) before any real flash.

## What is not in this repo

- The Motorola full firmware for build `W1TRS36H.56-13-1-5` (7.5 GiB) and the
  three stock images over 50 MB (`boot.img`, `vendor_boot.img`, `recovery.img`).
  Get the firmware with Lenovo/Motorola Software Fix or Rescue and Smart
  Assistant, then copy those images into `rescue/`; `rescue/SHA256SUMS` lists
  the expected hashes. The small stock and rooted `init_boot`, `dtbo`, `vbmeta`
  and `vbmeta_system` images are included.
- Model files (`.gguf`), Android build trees, and machine backups.
- Raw wipe logs and the personal data inventory (`rescue/debloat/logs/`,
  `rescue/debloat/PERSONAL-DATA.md`), and `rescue/fastboot-getvar-all.txt`
  (it holds the phone IMEI).

## Placeholders

These files are scrubbed for public use. Replace them with your own values:

- `PHONE_SERIAL` - your phone serial (for example in `flash.sh --serial` or
  `SERIAL=` for the debloat scripts).
- `192.0.2.10`, `192.0.2.20`, `192.0.2.30` - documentation IP addresses
  (RFC 5737) where a real host or phone IP was.
- `user@fedora-host`, `user`, `/home/user`, `~/.ssh/your-key` - your Linux
  build host and SSH key.
- `HOME_WIFI` - the Wi-Fi network name kept on the phone.

Hashes, build numbers and measured numbers are real and unchanged.

## License

MIT. See `LICENSE`.
