# NPU + GPU split on the rtwo phone: what is possible (research and plan)

Date: 2026-12-22. Target: Motorola Edge+ 2023 (`rtwo`, SM8550, Adreno 740 GPU,
Hexagon HTP v73 NPU, 7.13 GiB `MemTotal`, Android 16, Magisk root, 6 GB-class
LPDDR5X ~67 GB/s). Sources: `docs/qwen4-35b-phone.md` sections 11.6 and 11.7,
`docs/npu-build.md`, `docs/qwen-fit.md`, and the repo files listed at the end.

Nothing in this turn touched the phone. No flash, wipe, install, or change to
`/data/adb/service.d/99-tuning.sh`, `/data/local/tmp/llama`,
`/data/local/tmp/models`, `/data/local/tmp/qwen4`, USB adb, or Wi-Fi adb.
No license or account terms were accepted.

## 0. State right now (from section 11.6 and 11.7)

- The NPU path is proven for **Qwen3-1.7B Q4_0** through `ggml-hexagon` on
  `HTP0`: **2445.93 t/s prefill (pp512)** and **40.38 t/s decode (tg128)**,
  median of 3. CPU on the same test: 115.22 t/s prefill, 5.70 t/s decode.
- The **custom expert pager** for Qwen4-35B-A3B is in
  `/data/local/tmp/qwen4/bin/llama-cli-pager` (CPU only, static build, patched
  commit `30b3543c9`). Best measured decode **1.6 t/s** (1.0 GB LFU), repeats
  0.8-1.2 t/s; typical 1.0-1.6 t/s with 1.5 GB LRU at ~60 MB/token of O_DIRECT
  reads, 1.0 GB at ~77-122 MB/token. Peak RSS 2.3-3.2 GiB.
- Section 11.6 says the limit is **CPU compute plus per-op read waits, not raw
  UFS bandwidth** (raw random 303,104-byte O_DIRECT reads: 533 MB/s). Per-token
  compute is about 0.5 s (ceiling ~2 t/s) with ~60-160 MB/token of reads. The
  pager cannot prefetch the next layer because the router has not run yet.
- Section 11.7: NPU offload of the Qwen4 dense part is possible in principle,
  not available today. The NPU shares the same LPDDR5X and `MemTotal` as the CPU
  and GPU, so it cannot free RAM. `ggml-hexagon` has no Qwen4 graph, the v73
  skeleton has no Qwen4 kernels, IQ1_S is not an HTP weight format, and
  `libggml-htp-v73.so` reports `dspqueue_read` failures above ~2B models
  (issue #26123). hexqwen uses the NPU on v75, not v73.
- The build package `/data/local/tmp/llama` already contains
  `lib/libggml-opencl.so` (built with `GGML_OPENCL=ON` in `docs/npu-build.md`).
  There is no `libggml-vulkan.so` in that package.

## 1. What the Adreno 740 can run on this phone

| Backend | In `/data/local/tmp/llama` now? | Runs on Adreno 740 on Android 16? | Data path | Weight formats |
|---|---|---|---|---|
| CPU (`libggml-cpu.so`) | Yes | Yes, measured | Weights in anon RAM or mmap; CPU only | Everything (IQ1_S via dequant) |
| Hexagon NPU (`libggml-hexagon.so`, `libggml-htp-v73.so`) | Yes | Yes, proven on Qwen3-1.7B Q4_0 | FastRPC / `dspqueue`, RPCMEM shared DDR buffers, same RAM | Q4_0/Q8_0-class HTP quants; **not IQ1_S**; Qwen4 ops unsupported |
| **OpenCL** (`libggml-opencl.so`) | Yes | **Unproven on this phone.** Adreno 740 has a Qualcomm OpenCL 3.0 driver (`/vendor/lib64/libOpenCL.so`, vendor ICD). Needs the system OpenCL library and a GPU context; if SELinux blocks it from `adb shell`, `su` can help. | OpenCL buffers (`clCreateBuffer`, DMA-BUF/ION) allocated from the **same shared LPDDR5X**; CPU writes or copies into them. There is no separate VRAM. Not FastRPC (FastRPC is Hexagon only). | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K-Q6_K, MXFP4 and similar; MMQ paths for common quants. **IQ1_S is likely unsupported/fallback**; check the load log. |
| **Vulkan** (`libggml-vulkan.so`) | **No** (needs a new build) | **Unproven.** Adreno 740 has a Vulkan 1.3 driver (`libvulkan.so`), but the current package was not built with `GGML_VULKAN=ON`. Would need a new Podman build (same image, add `-DGGML_VULKAN=ON`) and a push of the new `.so`/binaries. | Vulkan device-local and host-visible memory, also from the **same shared LPDDR5X**; staging copies over the same RAM. | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, K-quants, some IQ types; depends on device extensions (coopmat/coopmat2). IQ1_S support not guaranteed. |
| Hexagon NPU + OpenCL in one process | Both libs exist | llama.cpp can list several backends, but **there is no per-phase "NPU prefill, GPU decode" switch**. `-ngl`/`--device` split work per layer/tensor, not per prompt vs generation. A real split needs code changes. | - | - |

Key points:

- The GPU uses the **same 7.13 GiB RAM** as the CPU, NPU, and page cache. Putting
  the 1.7 GB dense part on the GPU does **not** create memory. It moves bytes
  from the CPU-side anon/mmap pool into OpenCL/Vulkan buffers, so total usage
  goes up by the copy and `MemAvailable` goes down. On Qwen4 that competes with
  the expert cache and the lazy 11.52 GB n-gram table page cache.
- OpenCL is the only GPU backend already on the phone. Test it first; build
  Vulkan only if OpenCL fails or is too slow.
- For an OpenCL run the env is the same library path as CPU
  (`LD_LIBRARY_PATH=/data/local/tmp/llama/lib`). Do **not** set
  `ADSP_LIBRARY_PATH` or `GGML_HEXAGON_HOSTBUF` for a GPU run; those are for
  HTP only.
- Device names: llama.cpp prints them on `--list-devices` (likely
  `OpenCL0` / `GPUOpenCL0`). Use the exact name it prints.

## 2. Speed estimates

All GPU numbers below are **guesses**, not measured. CPU and NPU numbers are
measured (section 11.6 and `docs/npu-build.md`).

### 2a. Qwen3-1.7B Q4_0 (1.06 GB, already on the phone)

Work per token is ~1.06 GB of weight reads. On the shared LPDDR5X both CPU and
GPU are memory-bound for decode; prefill is compute-bound.

| Unit | Prefill pp512 | Decode tg128 | Status |
|---|---:|---:|---|
| CPU `-t 6` | **115.2 t/s** | **5.7 t/s** | measured |
| Hexagon NPU `HTP0` | **2445.9 t/s** | **40.4 t/s** | measured |
| Adreno 740 OpenCL | ~300-800 t/s (guess) | ~15-35 t/s (guess; ~1.06 GB/token at an effective ~30-40 GB/s) | unproven |
| Adreno 740 Vulkan | ~200-600 t/s (guess) | ~10-30 t/s (guess) | unproven, not built |

Reading: on Qwen3-1.7B the **NPU already wins both prefill and decode**. A
"NPU prefill + GPU decode" split would likely make decode **slower** (GPU
~15-35 t/s vs NPU 40.4 t/s), and llama.cpp cannot switch backend between
prefill and decode anyway. The only reason to test OpenCL on Qwen3 is to prove
the backend works and get a real Adreno 740 number before trying Qwen4.

### 2b. Qwen4-35B-A3B UD-IQ1_S (body 9.75 GB, engram 11.52 GB, on the phone)

Dense part: attention + QSA, Gated DeltaNet, hyper-connections, shared expert,
router, output head, embeddings, ~1.7-2.0 GB. Routed experts: 7.6 GB in IQ1_S,
paged; ~192 MB/token of unique bytes with no cache, 60-160 MB/token with the
1.0-1.5 GB cache. Engram: 16 random rows/token from the 11.52 GB IQ4_NL table
(page-cache mmap).

| Unit / mode | Prefill | Decode | Status |
|---|---|---|---|
| CPU + pager (current) | prompt eval ~0.2-5 t/s (section 11.4) | **1.0-1.6 t/s** | measured |
| GPU dense + CPU expert pager | **not useful** (disk-bound; see below) | **~1.2-2.0 t/s (guess)**, small gain | needs new OpenCL build + test |
| NPU prefill | **not possible today** (see 2c) | not applicable | needs new kernels + re-quant |
| NPU dense decode | not available (same reasons as 2c) | - | - |

Why GPU dense + CPU experts gives only a small gain (estimate):

- The 40 layers each do router + 8 routed experts (gate/up/down, width 512,
  hidden 2048) on the CPU. That routed-expert matmul is most of the active
  compute; attention/DeltaNet/shared expert is a smaller share. Moving only the
  dense half to the GPU leaves the routed experts and the CPU pager waiting on
  O_DIRECT reads in the same critical path.
- The pager has no next-layer prefetch (routing unknown until the router runs),
  so GPU compute cannot hide the read wait. Section 11.6 measured ~0.5 s/token
  CPU compute plus read waits of 0.12-0.32 s at 60-160 MB/token and 500 MB/s.
  Best case if dense compute dropped to near zero: maybe 0.3-0.4 s/token saved
  on compute, but read waits and the CPU expert matmul remain. That is about
  1.2-2.0 t/s, not a 5-10x jump.
- Cost: OpenCL buffers for the ~1.7 GB dense part use the same RAM and push
  `MemAvailable` down (1.5 GB cache already leaves 1.86 GiB; a 1.7 GB GPU copy
  would leave little room before lmkd). Also `libggml-opencl.so` must support
  every dense quant type in this model (IQ1_S) or those tensors fall back to
  CPU, which gives no gain.
- **Not proven:** llama.cpp has no host-to-GPU on-demand expert path for a
  patched CPU pager. The OpenCL backend has `--moe-cache-mib` (device expert
  cache) in master, but that would hold experts in GPU buffers inside the same
  RAM, not reduce the total, and needs testing.

### 2c. What Qwen4 prefill on the NPU would need

**Not possible without a new kernel and a re-quantized dense part.** Exactly:

1. **New HTP v73 kernels / context binaries** for Qwen4 ops that
   `ggml-hexagon` does not have:
   - Qwen Sparse Attention (16 Q heads, 2 KV heads, head dim 256) plus the
     lightning indexer.
   - Gated DeltaNet scan (3 of every 4 layers in each block) — a recurrent
     state update, not a plain matmul.
   - Hyper-connections.
   - MoE router and shared expert.
   - Qwen4 graph wiring in `llama.cpp` `ggml-hexagon`; the v73 skeleton only
     handles standard transformer graphs up to ~2B today (`dspqueue_read` fails
     above that, issue #26123). hexqwen's NPU module targets v75.
2. **Re-quantized dense weights in an HTP format (Q4/Q8):** the current dense
   and embedding/head tensors are IQ1_S / IQ4_NL mixes; the HTP accepts
   Q4_0/Q8_0-class types only. That means a new Q4/Q8 GGUF for the dense part
   (larger: roughly 1.5-2x the current ~1.7 GB dense bytes), which then also
   must fit the 7.13 GiB RAM next to the expert cache and engram page cache.
3. **Host integration:** FastRPC/RPCMEM buffers sharing RAM with the CPU
   pager, a split graph (NPU dense layers, CPU routed experts), and per-layer
   synchronization. Nothing published does this for Qwen4 on v73 or an 8 GB
   phone.
4. **Even with perfect NPU prefill compute, prompt prefill is disk-bound:**
   prefill of 512 tokens routes 8 of 256 experts for each token in each layer,
   which touches many unique expert slices. At ~192 MB/token with no reuse,
   512 tokens is on the order of 50-100 GB of UFS reads, i.e. ~100-200 s at
   ~500 MB/s, before any compute. NPU prefill would not remove that. It only
   helps the dense matmuls, which are a minority of the prefill work.
5. The 20B n-gram table (11.52 GB, IQ4_NL, 16 random rows/token) and the
   routed IQ1_S experts cannot run on the NPU at all as they are; they stay on
   CPU/disk.

So: possible to try later only after someone builds a Qwen4 v73 HTP backend and
a Q4/Q8 dense repack. It is not a test we can run now.

## 3. Is the split worth trying, and in what order?

1. **Prove OpenCL on the Adreno 740 with Qwen3-1.7B first** (phone free,
   ~1-2 min). It is the only cheap unknown. Expect it to lose to the NPU
   (40.4 t/s decode, 2446 t/s prefill); that answers whether a GPU path exists
   on this Android 16 phone at all.
2. **If OpenCL works, test Qwen4 dense offload with a new OpenCL-enabled pager
   build** (not the static CPU binary; needs a build with `GGML_OPENCL=ON` and
   the pager patch). Measure decode against the 1.0-1.6 t/s CPU baseline. Do
   not expect a large win; the expert reads and CPU expert compute are the wall.
3. **Do not try the "NPU prefill + GPU decode" split for Qwen3 now.** The NPU
   already does both faster, and llama.cpp has no per-phase device switch:
   changing backend means two runs or a model copy, and on Qwen4 the NPU has no
   Qwen4 kernels.
4. **For Qwen4, the useful next work is the CPU pager** (next-layer prefetch,
   better cache policy, quiet-phone repeats), not GPU/NPU offload, until a
   Qwen4-capable NPU backend exists for v73.

## 4. Test plan once the phone is free

Rules for every step: run from Fedora, **one command at a time**, wait for the
previous process to exit before starting the next. No parallel monitors, no
background downloads, no cache drops, no service/chmod edits, no changes to
`/data/adb/service.d/99-tuning.sh`. Leave the screen, charger, and Wi-Fi adb
state as the other chat left it. Record `date`, exit code, and the full output
to `/home/user/` logs. If a backend returns an error, keep the exact error and
stop; do not try to work around SELinux or install anything.

### Step 1: does OpenCL exist on this phone?

```sh
ADB=/home/user/platform-tools/adb
$ADB -s PHONE_SERIAL shell 'cd /data/local/tmp/llama/bin && export LD_LIBRARY_PATH=/data/local/tmp/llama/lib && ./llama-cli --list-devices -m /data/local/tmp/models/Qwen3-1.7B-Q4_0.gguf --no-warmup 2>&1 | head -40'
```

- Pass: output lists an OpenCL device (e.g. `OpenCL0: Adreno (TM) 740`).
- If it says no OpenCL device or fails to load `libOpenCL`: note the exact
  error. Optional root check (still no changes):
  `$ADB -s PHONE_SERIAL shell 'su -c "ls -l /vendor/lib64/libOpenCL.so /vendor/lib64/libOpenCL*.so; id"'`.
- Do not install or change system files.

### Step 2: Qwen3-1.7B OpenCL `llama-bench` (prefill + decode)

Use the same shape as the CPU/NPU benchmark in `docs/npu-build.md`
(`-p 512 -n 128 -t 6`, one run first, then three runs if it works).

```sh
# Prefill + decode on Adreno OpenCL, all layers
$ADB -s PHONE_SERIAL shell 'cd /data/local/tmp/llama/bin && export LD_LIBRARY_PATH=/data/local/tmp/llama/lib && ./llama-bench -m /data/local/tmp/models/Qwen3-1.7B-Q4_0.gguf -p 512 -n 128 -t 6 -ngl 99 -r 1 2>&1 | tee /data/local/tmp/bench-cl-1.log'
```

- Check the log for `ggml_opencl` device init and that layers were assigned to
  `OpenCL0` (not CPU). Note the exact device name; if there are several, add
  `-dev <name>` from step 1.
- If this works, repeat twice more (`-r 1` each) and compute the median
  pp512/tg128, same as `docs/npu-build.md`.
- Compare with: CPU 115.22 pp512 / 5.70 tg128; NPU 2445.93 pp512 / 40.38 tg128.

### Step 3: Qwen4 dense layers on the GPU (only if step 2 works)

Two options, in order of cost:

**3a. Quick check with the existing OpenCL binary** (`/data/local/tmp/llama/bin/llama-cli`,
commit 30b3543c9 has Qwen4 support; no pager patch, CPU-only expert path). Keep
experts and the engram on CPU, do not create a GPU expert cache, short context,
8 tokens. Run one token-count test, not llama-bench (llama-bench has no lazy
engram setup):

```sh
$ADB -s PHONE_SERIAL shell 'cd /data/local/tmp/llama/bin && export LD_LIBRARY_PATH=/data/local/tmp/llama/lib && ./llama-cli \
  -m /data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf \
  --load-mode mmap --lazy-mode on \
  -ot per_layer_token_embd=CPU -ot "\.ffn_(gate|up|down)_exps\.=CPU" \
  -c 512 -t 6 -ngl 99 --fit off --no-mmproj \
  --reasoning off --temp 0 --seed 1 -st -n 8 \
  -p "Write a Python function is_palindrome." 2>&1 | tee /data/local/tmp/qwen4/run-cl-01.log'
```

- `-ngl 99` puts the dense tensors on OpenCL; the two `-ot` overrides keep the
  engram table and routed experts on CPU. Check the load log for fallback of
  unsupported IQ1_S dense tensors to CPU, and record generation t/s, peak RSS
  (`VmHWM`), and `MemAvailable` low. Stop if memory drops near the low-memory
  killer or the phone starts swapping.
- Do not use `--moe-cache-mib` on this first run.

**3b. If 3a shows a real signal**, build a patched binary with OpenCL **on the
Fedora host** (new build dir, do not touch the static CPU build): add
`-DGGML_OPENCL=ON` to the section 11.3 CMake command, apply
`patches/qwen4-expert-pager-cache.patch`, push only the new binary to
`/data/local/tmp/qwen4/bin/` with a new name, and repeat the 1.0/1.5 GB cache
runs (`LLAMA_MMAP_ADVICE=random LLAMA_EXPERT_PAGER_MB=1500
LLAMA_EXPERT_PAGER_POLICY=lru`, `-n 16`) with `-ngl` dense on OpenCL and
experts on CPU. Compare against the 1.0-1.6 t/s CPU baseline. Nothing in this
step should be done before step 3a shows promise.

### Keeping the phone quiet after this chat

- After each test, confirm the benchmark process exited
  (`$ADB -s PHONE_SERIAL shell 'pidof llama-bench llama-cli; pgrep -l llama'`)
  and take no further action if a process is left; report it instead of killing
  blindly.
- No parallel runs, no extra `dumpsys`/logcat polling during a run, no
  `sync`, no cache drop, no `adb tcpip` changes, no reboot. Leave Wi-Fi adb and
  USB adb connected as they are.
- The other chat's quiet timing gets its own sequence after these tests; this
  chat must not start a second workload until it says the phone is free again.

## 5. What I need from the user

- A free phone window for steps 1-3 (sequential, about 2 min for step 1-2 and
  several minutes to tens of minutes for step 3a because of model load).
- Permission to build an OpenCL-enabled pager binary on Fedora in step 3b only
  if step 3a shows a gain (no phone changes beyond a new file in
  `/data/local/tmp/qwen4/bin`).
- A decision on whether to spend a Podman build on Vulkan if OpenCL is not
  available; default plan is OpenCL first, Vulkan only if OpenCL fails.
- No account, no license, no package install, no flash, no wipe.
