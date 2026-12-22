# NPU build record: llama.cpp `ggml-hexagon` for `rtwo` (SM8550, Hexagon v73)

Date: 2026-12-21. Build host: Fedora 45 at `192.0.2.10` (`fedora`,
kernel `7.3.9-300.fc45.x86_64`, x86_64, 8 cores, 15 GiB RAM), user `user`.
No account, EULA, or paid download was needed. No license or account agreement
was accepted. Nothing was pushed to or run on the phone in this turn.

## What was built

llama.cpp Android arm64 tools and libraries with the Hexagon NPU backend
(`GGML_HEXAGON=ON`) and the Adreno OpenCL backend (`GGML_OPENCL=ON`), for
Android API 34 (`arm64-v8a`).

- Source tree on Fedora: `/home/user/src/llama.cpp`
- llama.cpp commit: `30b3543c9438d7a05f3e085a2e232e2b071ad974`
  (2026-12-21 21:58:22 +0100, `ggml: name split host weight copies ... (#34482)`)
- `git describe`: `b13584`
- Install package on Fedora: `/home/user/src/llama.cpp/pkg-android/llama.cpp`
  (401 MiB total)
- Model: `/home/user/models/Qwen3-1.7B-Q4_0.gguf`, 973 MiB (`GGUF` header), sha256
  `c876f159707a4e4f70e045106c69db15bfc935a4981706fd4f65c6e7ea1e81c5`,
  from `unsloth/Qwen3-1.7B-GGUF` (public, `gated: false`, Apache-2.0, no HF
  token used).
- Build log on Fedora: `/home/user/src/npu-build.log` (ends `EXIT=0`)

## Versions

- Podman: `podman version 6.2.1` (rootless). Docker is not installed on Fedora
  and was not installed.
- Build container image (pinned by `ggml/src/ggml-hexagon/toolchain.json`):
  `ghcr.io/snapdragon-toolchain/arm64-android:v0.8@sha256:e39e5e9c0957550a92c0de756b7556d81196c7c7f7328ed80de252bfb4878adf`
  (created 2026-10-19)
- Inside the container: CMake 3.31.6, Ninja, Android NDK r29
  (`/opt/android-ndk-r29`), Hexagon SDK 6.7.0.0
  (`/opt/hexagon/6.7.0.0`), Hexagon Tools 21.0.04, Clang 21.0.0.
- Toolchain manifest: `ggml/src/ggml-hexagon/toolchain.json` in the source tree
  (Hexagon SDK 6.7.0.0, tools 21.0.04, Android image v0.8).

## Exact commands used on Fedora

```sh
# 1. Clone (already fetched blobless clone; do not use --depth 1 if you want the commit)
mkdir -p ~/src && cd ~/src
git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 30b3543c9438d7a05f3e085a2e232e2b071ad974

# 2. Pull the pinned toolchain image
podman pull ghcr.io/snapdragon-toolchain/arm64-android:v0.8@sha256:e39e5e9c0957550a92c0de756b7556d81196c7c7f7328ed80de252bfb4878adf

# 3. Build in the container.
#    build.py hard-codes `docker` and fails here (no Docker; rootless Podman
#    needs SELinux label access on the bind mount), so run the same container
#    command directly with Podman. It equals build.py's command minus `-u`
#    (rootless Podman maps container root to host uid 1000).
cd ~/src/llama.cpp
cp docs/backend/snapdragon/CMakeUserPresets.json ./CMakeUserPresets.json
podman run --rm --security-opt label=disable \
  --volume /home/user/src/llama.cpp:/workspace \
  --workdir /workspace --platform linux/amd64 \
  ghcr.io/snapdragon-toolchain/arm64-android:v0.8@sha256:e39e5e9c0957550a92c0de756b7556d81196c7c7f7328ed80de252bfb4878adf \
  bash -c "cmake --preset arm64-android-snapdragon-release -DGGML_HEXAGON_HTP_DEBUG=OFF -DGGML_HEXAGON_STUB=OFF -B /workspace/build-android && cmake --build /workspace/build-android -j 8 && cmake --install /workspace/build-android --prefix /workspace/pkg-android/llama.cpp"

# 4. Download the model (not gated, no token)
mkdir -p ~/models && cd ~/models
curl -L --fail -C - -o Qwen3-1.7B-Q4_0.gguf \
  https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_0.gguf
```

Build wall time was about 11 minutes. `build.py --target android --jobs 8`
was tried first with a temporary `docker` wrapper to `podman`; it failed with
`CMake Error: Could not read presets from /workspace: File not found:
/workspace/CMakePresets.json` because of the Podman bind mount under SELinux.
The direct Podman command above with `--security-opt label=disable` succeeded.
No files were installed in system directories.

## Verification of the artifacts (on Fedora)

```sh
cd ~/src/llama.cpp/pkg-android/llama.cpp
file bin/llama-cli bin/llama-bench lib/libggml-hexagon.so lib/libggml-htp-v73.so
readelf -h lib/libggml-htp-v73.so
```

Observed:

- `bin/llama-cli`, `bin/llama-bench`: ELF 64-bit LSB pie, **ARM aarch64**,
  interpreter `/system/bin/linker64`, for Android 34, built by NDK r29.
- `lib/libggml-hexagon.so`: ELF 64-bit LSB shared object, ARM aarch64, Android 34.
  It exports `ggml_backend_hexagon_reg` and dspqueue symbols.
- `lib/libggml-htp-v73.so`: ELF **32-bit**, machine `QUALCOMM DSP6 Processor`
  (the Hexagon skeleton for HTP v73).
- `lib/libggml-cpu.so`, `lib/libggml-opencl.so`, `lib/libggml.so`,
  `lib/libllama.so`, `lib/libllama-common.so`, `lib/libllama-*-impl.so`.
- Also built and installed: `libggml-htp-v75.so`, `-v79.so`, `-v81.so`,
  `-v85.so` (only v73 is used on this phone).

Key hashes:

| File | SHA-256 |
|---|---|
| `lib/libggml-hexagon.so` | `a67848986774b4974296ca0fad89890d0a5e0157be7fbe7d6f90051cf8d30f51` |
| `lib/libggml-htp-v73.so` | `be340cb2f2a33eacafea6b32a3457b720d52373083248aac931bd6050cb91112` |
| `lib/libggml-cpu.so` | `fc3d506d1d153d468273155c7b2c3ce302fa493e0e2cc7ae4c6f6154a99af04b` |
| `bin/llama-cli` | `4fa17535724868ed37f7aab0c243472d6206b0799feaf6742438547f6221c0c4` |
| `bin/llama-bench` | `9c2eeafb8e1f548d26288b13f69035c94742195cd53a920ef0d881e3323ca701` |
| `~/models/Qwen3-1.7B-Q4_0.gguf` | `c876f159707a4e4f70e045106c69db15bfc935a4981706fd4f65c6e7ea1e81c5` |

Not yet verified: that these binaries run on this phone and that the NPU path
loads `libggml-htp-v73.so`. That is the next turn, when the phone is free.

## Next commands (do not run until the other chat is done with the phone)

From Fedora, with platform-tools on `PATH` (`/home/user/platform-tools`):

```sh
# Push package and model
adb push /home/user/src/llama.cpp/pkg-android/llama.cpp /data/local/tmp/llama
adb shell mkdir -p /data/local/tmp/models
adb push /home/user/models/Qwen3-1.7B-Q4_0.gguf /data/local/tmp/models/

# Smoke test: CPU (6 threads)
adb shell 'cd /data/local/tmp/llama/bin && export LD_LIBRARY_PATH=/data/local/tmp/llama/lib && ./llama-cli -m /data/local/tmp/models/Qwen3-1.7B-Q4_0.gguf -p "Say hello in 5 words." -n 32 -t 6 -ngl 0 --no-warmup'

# Smoke test: Hexagon NPU (HTP0). HOSTBUF=0 avoids the v73 load abort seen on Galaxy S23.
adb shell 'cd /data/local/tmp/llama/bin && export LD_LIBRARY_PATH=/data/local/tmp/llama/lib ADSP_LIBRARY_PATH=/data/local/tmp/llama/lib GGML_HEXAGON_HOSTBUF=0 && ./llama-cli -m /data/local/tmp/models/Qwen3-1.7B-Q4_0.gguf -p "Say hello in 5 words." -n 32 -t 6 -ngl 99 --device HTP0 --no-warmup'

# Speed: CPU vs NPU, same prompt sizes
adb shell 'cd /data/local/tmp/llama/bin && export LD_LIBRARY_PATH=/data/local/tmp/llama/lib && ./llama-bench -m /data/local/tmp/models/Qwen3-1.7B-Q4_0.gguf -p 512 -n 128 -t 6 -ngl 0 -r 3 -o /data/local/tmp/bench-cpu.csv'
adb shell 'cd /data/local/tmp/llama/bin && export LD_LIBRARY_PATH=/data/local/tmp/llama/lib ADSP_LIBRARY_PATH=/data/local/tmp/llama/lib GGML_HEXAGON_HOSTBUF=0 && ./llama-bench -m /data/local/tmp/models/Qwen3-1.7B-Q4_0.gguf -p 512 -n 128 -t 6 -ngl 99 --device HTP0 -r 3 -o /data/local/tmp/bench-npu.csv'

# Power/thermal sample while a run is active (separate shell):
adb shell 'dumpsys battery; cat /sys/class/power_supply/battery/current_now; cat /sys/class/thermal/thermal_zone*/temp'
```

Notes for the run:
- `--device HTP0` is the option llama.cpp uses; the backend prints
  `Hexagon Arch version v73` and `allocating new session: HTP0` when the NPU
  path starts. Check for `HTP0 model buffer size` > 0 in the load log; if it is
  0, the model did not go to the NPU.
- `--no-warmup` is only for the quick smoke test; for fair numbers use the same
  flags for CPU and NPU and keep the screen on.
- If the NPU load fails with `dspqueue_read` or `failed to open session`, check
  `LD_LIBRARY_PATH` and `ADSP_LIBRARY_PATH` both point at
  `/data/local/tmp/llama/lib` and try `GGML_HEXAGON_HOSTBUF=0`.
- If the 1.7B model hits a wall, the fallback is `ggml-org/Qwen3-0.6B-GGUF`
  `Qwen3-0.6B-Q4_0.gguf` (public, 429 MB).

## Expected speed and power (from docs/qwen-fit.md, not measured on rtwo)

- Qwen3 1.7B Q4_0 on Hexagon NPU: **about 20-40 t/s decode and 150-300 t/s
  prefill (estimate)**. A Galaxy S23 (same SM8550 / v73) test with K-quants was
  slower on HTP than CPU, so the NPU may be slower on this phone too. Measure
  before trusting it.
- Qwen3 1.7B on CPU with `-t 6`: about **14-22 t/s decode (estimate)**.
- Power: expected lower on the NPU, but **no measured power numbers exist** in
  the sources or on this phone. Compare `current_now` and temperature for an
  idle period, a CPU run, and an NPU run.

## On-phone results (2026-12-21, phone `PHONE_SERIAL` over USB and Wi-Fi)

Pushed from Fedora with platform-tools 37.0.3:

```sh
adb push /home/user/src/llama.cpp/pkg-android/llama.cpp /data/local/tmp/llama
adb push /home/user/models/Qwen3-1.7B-Q4_0.gguf /data/local/tmp/models/
```

On-phone model sha256 matched `c876f159707a4e4f70e045106c69db15bfc935a4981706fd4f65c6e7ea1e81c5`.
No flashing, wiping, installs, or system changes were done.

### Smoke tests

- CPU: `./llama-cli -m /data/local/tmp/models/Qwen3-1.7B-Q4_0.gguf -p "Say hello in 5 words." -n 32 -t 6 -ngl 0 --no-warmup` loaded and generated. (Run was concurrent with the first NPU test, so its speed is not used.)
- NPU: same command with
  `LD_LIBRARY_PATH=/data/local/tmp/llama/lib ADSP_LIBRARY_PATH=/data/local/tmp/llama/lib GGML_HEXAGON_HOSTBUF=0`,
  `-ngl 99 --device HTP0`: loaded and generated, `Prompt: 246.2 t/s | Generation: 40.1 t/s`.
- Verbose NPU load log (`/home/user/npu-verbose.log` on Fedora) showed:
  `ggml-hex: Hexagon Arch version v73`, `HTP0 new session ... uri file:////data/local/tmp/llama/lib/libggml-htp-v73.so`,
  `hwinfo: threads 6, hvx 4, hmx 1, vtcm 8 MB`, `HTP0 power mode: burst`,
  `offloaded 29/29 layers to GPU`, all 29 layers assigned to `HTP0`,
  `HTP0 compute buffer size = 92.01 MiB`.
  (`HTP0 model buffer size` prints 0.00 MiB in this build; the memory breakdown shows 1018 MiB model on HTP0.)

### Speed: `llama-bench -p 512 -n 128 -t 6 -r 1`, three separate runs

| Mode | Run 1 pp512 | Run 2 pp512 | Run 3 pp512 | Median pp512 | Run 1 tg128 | Run 2 tg128 | Run 3 tg128 | Median tg128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU (`-ngl 0`) | 115.38 | 115.22 | 113.18 | **115.22 t/s** | 3.66 | 7.97 | 5.70 | **5.70 t/s** |
| NPU (`-ngl 99 --device HTP0`) | 2265.29 | 2574.20 | 2445.93 | **2445.93 t/s** | 40.82 | 40.38 | 40.37 | **40.38 t/s** |

Also one `-r 3` pass each: CPU 100.44 t/s pp512, 3.59 t/s tg128;
NPU 2433.34 t/s pp512, 40.91 t/s tg128. CPU decode varied a lot
(3.66-7.97 t/s; phone load average was about 2.8-3.2).

### Power and load (phone stayed on USB charger; no unplug)

Wi-Fi adb was enabled (`adb tcpip 5555`, connected to `192.0.2.20:5555`).
USB could not be unplugged in this turn, so `current_now` shows net battery
current while the charger was connected (about +450 mA idle, i.e. charging).
Power figures are therefore approximate lower bounds, not true battery power.

| Period | Mean `current_now` | Median | Min | Mean battery voltage | Max cpuss-0 temp | Max nspss-0 temp | Max gpuss-0 temp | Max CPU busy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Idle 15 s | +452.5 mA | +461 mA | +410 mA | 4.383 V | 35.2 °C | 37.2 °C | 34.9 °C | 4% |
| CPU bench (~37 s) | -746.8 mA | -770 mA | -1104 mA | 4.193 V | 70.4 °C | 54.8 °C | 50.2 °C | 76% |
| NPU bench (~5 s) | -588.6 mA | -499 mA | -1404 mA | 4.218 V | 60.4 °C | 83.2 °C | 54.2 °C | 22% |

- Extra draw vs idle (approx., from net current difference x voltage): CPU
  about **5.0 W** held for the whole 37 s run; NPU peak about **7.8 W**
  (at -1404 mA, last ~3 s of the bench), median sample about 4.0 W.
- `nspss-0` (Hexagon/NSP thermal zone) rose from 37 °C to 83.2 °C in the
  NPU run; `cpuss-0` rose to 70.4 °C in the CPU run. This is consistent with
  the NPU executing the model.
- Raw samples on Fedora: `/home/user/power-idle.log`,
  `/home/user/power-cpu.log`, `/home/user/power-npu.log`,
  `/home/user/power-*-bench.log`, `/home/user/bench-all.log`,
  `/home/user/bench3.log`.

### Status at end of turn

- NPU execution: **proven** on this phone (HTP session, v73 skeleton, 40 t/s decode).
- Power: **only approximate while charging**; a true power measurement needs
  the USB cable unplugged with adb over Wi-Fi (already enabled on port 5555
  until the next reboot).
- Package and model remain in `/data/local/tmp/llama` and `/data/local/tmp/models`.
