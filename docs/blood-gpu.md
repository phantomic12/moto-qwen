# Adreno 740 GPU dense matvec / batched matmul for Blood (measured)

Date: 2026-12-24. Phone: Motorola Edge+ 2023 (`rtwo`, SM8550, Adreno 740,
Android 16, 7.13 GiB RAM). Scope: new files only in `tools/gpu-gemv/` and this
doc. No existing file was edited. `blood/src/qwen4_simd.c` and
`blood/package.blood` were read for formats and call sites only (the NPU chat
is changing `blood/src/qwen4_accel.c` and `package.blood` right now, so they
were left untouched).

## 0. Phone state during the runs

- `qwen4_chat` (SERVE, pid 13505) was alive but idle: its CPU time stayed at
  `utime=431650` before and after run 06. No `llama-cli`/`llama-cli-pager`
  process was running and no NPU work was seen. Load average was 0.3-1.2.
- Ports 8080 (pager), 8000 (boot proxy) and 8090 (chat) stayed listening before
  and after. No boot/partition/service change, no `su`, no root.
- Temperatures around run 06 (one ~1 minute bench): `gpuss-0` 37.7 -> 44.1 C,
  `cpu-1-0` 38.4 -> 45.2 C, `nspss-0` 40.4 -> 46.4 C, battery 33.0 C steady.
- Free RAM was tight (about 0.2-0.7 GiB free + 2.5 GiB swap free). All
  allocations were short-lived; the tool maps the model read-only and only
  creates small CL buffers (max 25 MB).
- Test binaries (`gpu_gemv`, `gpu_probe`) were removed from
  `/data/local/tmp/q4android/` after the runs.

## 1. What was built and how to reproduce

`tools/gpu-gemv/`:

| File | Purpose |
|---|---|
| `gpu_gemv.c` | Android arm64 benchmark: parses real tensors from shard 1, runs OpenCL kernels and the Blood NEON CPU kernel on the same data, checks numeric parity, times both, measures copy cost, tries dmabuf |
| `kernels.cl` | OpenCL C kernels for Q4_K x q8_K, Q5_K x q8_K, Q8_0 x q8_0, BF16 x BF16 (matvec and batched, same work-item form) |
| `cl_min.h` | minimal OpenCL 1.2/3.0 `dlopen` loader, no CL headers |
| `embed.py`, `build.sh` | embed `kernels.cl` as a C string and build with NDK |
| `probe.c`, `build-probe.sh` | device probe: verifies `dot_4x8packed_*` builtins and results |
| `gguf_tensors.py` | dumps dense tensor names, quant types, dims and offsets |
| `gpu-run-05.log`, `gpu-run-06.log` | full phone output of the final two runs |

Build (same Fedora Podman image and NDK r29 as the earlier GPU PoC; no host
package install):

```sh
# on the Fedora host, folder /home/yoav/gpu-gemv holds tools/gpu-gemv/*,
# plus blood/src/qwen4_simd.c and blood/src/qwen4_grids.inc
podman run --rm --security-opt label=disable \
  -v /home/yoav/gpu-gemv:/scratch -w /scratch d4f828389f8a bash -lc "sh build.sh"
adb push gpu_gemv /data/local/tmp/q4android/gpu_gemv
adb shell 'chmod 755 /data/local/tmp/q4android/gpu_gemv'
adb shell 'cd /data/local/tmp/q4android && ./gpu_gemv \
  /data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf 32'
```

The binary links only libc/libdl/libm/pthread, loads `libOpenCL.so` at runtime,
and calls the unmodified Blood NEON kernel (`qwen4_simd.c`, `Q4_THREADS=4`,
`Q4_EXPERT_CACHE=0`) for the CPU numbers. Data section starts at byte
11,006,560 (confirmed against `docs/gpu-offload.md`); all shapes were read
from the real model file on the phone.

## 2. Real Qwen4 dense shapes used (from the GGUF tensor table)

Dims are `(cols, rows)` as stored in the GGUF (`ne0, ne1`). Tensor types:
Q4_K: output head, `attn_qkv_gate`, `ssm_out`; Q5_K: `attn_q`, `ffn_gate_shexp`,
`ffn_down_shexp`; Q8_0: `hc_attn_down_inject`, `ssm_beta_alpha`; BF16:
`indexer.q_proj`, `indexer.k_proj`.

| Case | Type | cols x rows | Weight bytes |
|---|---|---:|---:|
| output head | Q4_K | 2048 x 248320 | 286,064,640 |
| blk.0 attn_qkv_gate | Q4_K | 2048 x 12288 | 14,155,776 |
| blk.0 ssm_out | Q4_K | 2048 x 4096 | 4,718,592 |
| blk.11 attn_q | Q5_K | 2048 x 8192 | 11,534,336 |
| blk.0 ffn_gate_shexp | Q5_K | 2048 x 512 | 720,896 |
| blk.0 ffn_down_shexp | Q5_K | 512 x 2048 | 720,896 |
| blk.0 hc_attn_down_inject | Q8_0 | 8192 x 260 | 2,263,040 |
| blk.0 ssm_beta_alpha | Q8_0 | 2048 x 64 | 139,264 |
| blk.11 indexer.q_proj | BF16 | 2048 x 512 | 2,097,152 |
| blk.11 indexer.k_proj | BF16 | 2048 x 128 | 524,288 |

The output head alone is 286 MB of the ~1.45 GB dense weights per token.
Routed experts (IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS) are **not** in this benchmark; the
earlier IQ1_S expert PoC (`docs/gpu-offload.md`) still stands.

## 3. Device, data path, packed dot, copy cost

OpenCL works from a normal `adb shell` binary (`libOpenCL.so` via `dlopen`):
`OpenCL 3.0 Adreno(TM) 740`, unified=1, global 3,829,585,920 B, max alloc
957,396,480 B, local 1 MiB. SVM caps query returns -30 (none); the
max-work-group-size query also returns -30 (same as the earlier PoC). Local
work sizes 64 and 128 still work.

**Packed dot.** The extension list has `cl_khr_integer_dot_product` and
`cl_qcom_dot_product8`. `probe.c` found:

- `dot_4x8packed_us_int` and `dot_4x8packed_ss_int` compile and return exact
  integer dot products (mixed 4x8-bit test values checked on the phone).
- The compiler does **not** define `__opencl_c_integer_dot_product_input_4x8bit_packed`,
  so the feature-macro guard selects a scalar fallback; calling the builtins
  directly works. Final kernel reports `HAVE_DOT4=1`.
- `#pragma OPENCL EXTENSION cl_qcom_dot_product8 : enable` is rejected as an
  unsupported extension by this compiler (even though the name appears in the
  device extension string).

**Zero copy / copy cost.**

- `clCreateBuffer(CL_MEM_USE_HOST_PTR)` directly over the mmap'd GGUF slice
  succeeds for every tested tensor (`create_err=0`) and every numeric check
  passes. The kernel reads from that buffer with no explicit upload step. The
  driver is allowed to copy internally; we cannot tell whether it does.
- dmabuf/ION zero copy did **not** work from `adb shell`: `/dev/dmabuf*` and
  `/dev/ion` do not exist; `/dev/dma_heap/system` and `/dev/dma_heap/qcom,system`
  exist but `open(O_RDWR)` fails with `EACCES` (errno 13, shell uid). libion
  and libdmabufheap exist on the phone but cannot be used without the heap.
  Root was not tried.
- Plain copy cost, measured separately with `clEnqueueWriteBuffer` + finish
  (run 06): 0.14 MB 5 us (29 GB/s), 0.72 MB 28 us (25.6 GB/s), 2.1 MB 120 us
  (17.5 GB/s), 2.26 MB 95 us (23.9 GB/s), 4.7 MB 266 us (17.7 GB/s), 11.5 MB
  727 us (15.9 GB/s), 14.2 MB 941 us (15.0 GB/s), 32 MB slice of the head
  2.35 ms (14.3 GB/s). A full copy of the 286 MB head would add about 20 ms.

**Dispatch floor.** This is the main surprise: a no-op kernel with
`enqueue + clFinish` per call takes **773 us** (run 06; 843 us in run 05),
while 100 back-to-back no-op launches with one finish take **118 us per launch**
(113 us in run 05). So the ~1 ms floor in the earlier PoC was mostly the cost
of synchronizing after every launch, not GPU compute. Blood does hundreds of
dense matvec calls per token, so a synchronous `enqueue+finish` per matvec
costs ~0.8 ms each before any work; async batching/fusing is mandatory for
decode.

## 4. Kernel tuning

Work item = one (token, output row): grid dim 0 = token, dim 1 = row. A wave
of consecutive work-items covers up to 64 tokens of the same row, so the same
weight words are broadcast; each work-item keeps only scalar state.
Q4_K/Q5_K use 32-bit aligned loads for `qs`/`qh` and activations and the
packed dot builtins; BF16 uses 4-wide loads. Inputs are the exact q8_K / q8_0 /
BF16 layouts Blood already produces.

| Step | Q4_K output head, B=1 | Notes |
|---|---:|---|
| First working kernel (scalar byte loops, no aligned loads) | 58.6 ms (4.9 GB/s) | first run, also had extra verify-print bug |
| Pending bug: packed-dot macro not active + token-blocked | 45-67 ms | macro undefined -> scalar fallback |
| Final: aligned loads + packed dot + tok1 work-item + lws=128 | **23.2 ms (12.35 GB/s)** | 2.5x faster than first kernel |

Tuning trials: workgroup local size 0/64/128 picked **128** for B=1 and B=128,
0 for B=512 (197 ms vs 202 ms at B=128); token-blocking TOKS=2/4/8 per
work-item was slower than TOKS=1 (register pressure/spills, up to 10x slower at
TOKS=8), so TOKS=1 was kept. Numeric parity vs the Blood 4-thread CPU kernel:
all 10 B=1 cases and all 14 batched cases PASS, rms_rel 1.1e-7 to 4.1e-7
(threshold 1e-4; BF16 threshold 1e-3, observed max rms 4.1e-7).

## 5. Decode (B=1) results

Run 06, GPU time = median of 5 synchronous launches (`enqueue+finish`, includes
the ~0.8 ms dispatch cost); `pipe` = back-to-back launches with one finish;
CPU = Blood NEON kernel, `Q4_THREADS=4`, median of 11 calls on the same
weights and input vector. GB/s is effective weight bytes / time.

| Shape | GPU ms | GPU GB/s | GPU pipe ms | CPU ms | CPU GB/s | Speedup (GPU vs CPU) | Verify |
|---|---:|---:|---:|---:|---:|---:|---|
| Q4_K output head 248320x2048 | 23.17 | 12.35 | 22.44 | 33.12 | 8.64 | **1.43x GPU** | PASS |
| Q4_K attn_qkv_gate 12288x2048 | 2.10 | 6.74 | 1.33 | 2.69 | 5.26 | **1.28x GPU** | PASS |
| Q4_K ssm_out 4096x2048 | 1.09 | 4.32 | 0.57 | 1.66 | 2.85 | **1.52x GPU** | PASS |
| Q5_K attn_q 8192x2048 | 2.63 | 4.39 | 2.31 | 3.80 | 3.04 | **1.44x GPU** | PASS |
| Q5_K ffn_gate_shexp 512x2048 | 0.57 | 1.26 | 0.30 | 0.21 | 3.43 | 0.37x CPU | PASS |
| Q5_K ffn_down_shexp 2048x512 | 0.43 | 1.69 | 0.18 | 0.22 | 3.25 | 0.52x CPU | PASS |
| Q8_0 hc_attn_down_inject 260x8192 | 2.25 | 1.01 | 2.14 | 0.58 | 3.90 | 0.26x CPU | PASS |
| Q8_0 ssm_beta_alpha 64x2048 | 1.21 | 0.11 | 0.48 | 0.36 | 0.39 | 0.30x CPU | PASS |
| BF16 indexer.q_proj 512x2048 | 1.34 | 1.56 | 1.04 | 0.72 | 2.93 | 0.53x CPU | PASS |
| BF16 indexer.k_proj 128x2048 | 1.28 | 0.41 | 0.77 | 0.21 | 2.47 | 0.17x CPU | PASS |

GMAC/s (run 06) for the same rows: head GPU 21.95 / CPU 15.36; qkv 11.98 / 9.35;
ssm_out 7.67 / 5.06; Q5_K attn_q 6.38 / 4.42; Q5_K shexp gate 1.84 / 4.99;
Q5_K shexp down 2.46 / 4.72; Q8_0 hc 0.95 / 3.67; Q8_0 beta 0.11 / 0.36;
BF16 q_proj 0.78 / 1.46; BF16 k_proj 0.20 / 1.24.

CPU numbers are noisy on this phone: the same shape moved up to ~2x between
run 05 and run 06 (for example Q5_K attn_q CPU 1.42 vs 3.80 ms; Q4_K ssm_out
CPU 0.94 vs 1.66 ms). The win/loss pattern was the same in both runs except
where noted; head CPU was 33.0 ms in both runs.

## 6. Prefill (batched matmul) results

GPU computes B tokens in one launch (grid dim 0 = B). CPU has no batch path in
Blood; the CPU column is the measured B=1 Blood time multiplied by B (same
weights and layout), which is what Blood does today per token.

B=128:

| Shape | GPU ms | GPU GMAC/s | GPU eff. GB/s | CPU loop ms | CPU GMAC/s | Speedup | Verify |
|---|---:|---:|---:|---:|---:|---:|---|
| Q4_K attn_qkv_gate 12288x2048 | 197.45 | 16.31 | 0.07 | 344.44 | 9.35 | **1.74x GPU** | PASS |
| Q4_K ssm_out 4096x2048 | 67.93 | 15.81 | 0.07 | 212.01 | 5.06 | **3.12x GPU** | PASS |
| Q5_K attn_q 8192x2048 | 166.23 | 12.92 | 0.07 | 485.83 | 4.42 | **2.92x GPU** | PASS |
| Q5_K ffn_gate_shexp 512x2048 | 12.46 | 10.77 | 0.06 | 26.92 | 4.99 | **2.16x GPU** | PASS |
| Q5_K ffn_down_shexp 512x2048 | 7.45 | 18.02 | 0.10 | 28.42 | 4.72 | **3.82x GPU** | PASS |
| Q8_0 hc_attn_down_inject 260x8192 | 53.18 | 5.13 | 0.04 | 74.28 | 3.67 | **1.40x GPU** | PASS |
| BF16 indexer.q_proj 512x2048 | 20.08 | 6.69 | 0.10 | 91.66 | 1.46 | **4.57x GPU** | PASS |

B=512:

| Shape | GPU ms | GPU GMAC/s | GPU eff. GB/s | CPU loop ms | CPU GMAC/s | Speedup | Verify |
|---|---:|---:|---:|---:|---:|---:|---|
| Q4_K attn_qkv_gate 12288x2048 | 884.34 | 14.57 | 0.02 | 1377.76 | 9.35 | **1.56x GPU** | PASS |
| Q4_K ssm_out 4096x2048 | 297.75 | 14.42 | 0.02 | 848.05 | 5.06 | **2.85x GPU** | PASS |
| Q5_K attn_q 8192x2048 | 774.86 | 11.09 | 0.01 | 1943.31 | 4.42 | **2.51x GPU** | PASS |
| Q5_K ffn_gate_shexp 512x2048 | 52.39 | 10.25 | 0.01 | 107.68 | 4.99 | **2.06x GPU** | PASS |
| Q5_K ffn_down_shexp 512x2048 | 25.16 | 21.34 | 0.03 | 113.68 | 4.72 | **4.52x GPU** | PASS |
| Q8_0 hc_attn_down_inject 260x8192 | 611.92 | 1.78 | 0.00 | 297.12 | 3.67 | 0.49x CPU | PASS |
| BF16 indexer.q_proj 512x2048 | 128.43 | 4.18 | 0.02 | 366.64 | 1.46 | **2.85x GPU** | PASS |

In batch the weight bytes are reused across tokens, so effective weight GB/s
is tiny by design; the useful number is GMAC/s. The Q8_0 loss at B=512 is the
8192-column activation matrix (4 MB) being re-read per output row and no
longer fitting in cache (it fits at B=128, where GPU wins).

## 7. Verdict

- **Prefill: GPU wins.** B=128: 7/7 shapes, 1.40-4.57x faster than Blood CPU
  4 threads. B=512: 6/7 shapes, 1.56-4.52x faster; Q8_0 hc loses (0.49x).
  GPU reaches 10-23 GMAC/s vs CPU 1.5-9.4 GMAC/s. This is measured on the real
  model tensors with parity PASS.
- **Decode: mixed, not a clear GPU win as measured.** GPU is faster on the
  largest Q4_K/Q5_K shapes: output head 23.2 vs 33.1 ms (1.43x, the 286 MB
  tensor), attn_qkv_gate 1.28x, ssm_out 1.52x, Q5_K attn_q 1.44x. GPU is slower
  on the small and medium shapes (Q5_K shared-expert 0.37-0.52x, Q8_0
  0.26-0.30x, BF16 0.17-0.53x) because each synchronous launch costs ~0.8 ms
  and those shapes have only 64-512 rows (1-8 waves). With pipelined launches
  the GPU kernel times drop further (e.g., qkv 1.33 ms vs 2.10 ms sync), but
  Blood would need async/fused dispatch to collect that.
- **Answer to "decode, prefill, both or neither": prefill yes; decode only for
  the largest dense matvecs, not overall.** Decode also still carries the
  routed-expert work and the ~48 ms/token non-matvec Blood work, which this
  GPU path does not touch.

## 8. Design for Blood (if wired in)

Keep this in a new file (for example `blood/src/qwen4_gpu.c`) so it does not
collide with the NPU chat's `blood/src/qwen4_accel.c`; the two should share one
switch.

1. **Build flags / loading.** Add the new C source to `package.blood`
   `c_sources` and `-ldl` to `c_flags` for Android; use the minimal
   `cl_min.h` `dlopen("libOpenCL.so")` loader (no CL headers, no link to
   libOpenCL). If loading or kernel build fails, stay on the CPU path.
2. **Switch and gating.** Env switch `Q4_ACCEL=0|cpu|gpu|npu` (agree the exact
   values with the NPU chat). Route only Q4_K and Q5_K dense matvecs to the GPU
   first (output head, `attn_qkv_gate`, `ssm_out`, `ffn_*_shexp`, `attn_*`);
   keep Q8_0, BF16 and any `rows < 512` case on CPU at decode. For prefill
   (B >= 64) all four types win except Q8_0 at B=512. Add a verify mode that
   compares the first GPU result with the CPU result (rms_rel < 1e-4) and
   disables the GPU path on mismatch.
3. **Buffers.** Do not copy weights into CL buffers per call. Create one
   `CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR` buffer per dense tensor over the
   mmap'd shard slice (works for every tested shape; no explicit upload) and
   cache the `cl_mem` by (offset, rows, cols, type). Inputs are Blood's
   existing q8_K (`q8`, `qd`, `bs`), q8_0 (`q8`, `qd`) or BF16 arrays; copy
   them with `CL_MEM_COPY_HOST_PTR` (small per token: 2-8 KB; for prefill
   B*cols). Output is a float buffer read back with `clEnqueueReadBuffer`.
   Monitor `MemAvailable`: the GPU uses the same 7.13 GiB RAM.
4. **Dispatch.** Keep one command queue alive. Do **not** `clFinish` after each
   matvec: a no-op sync launch costs 0.77 ms, while pipelined launch is
   0.118 ms. Enqueue independent matmuls in one block (for example gate+up of
   the shared expert, the two hyper-connection matvecs, attention Q/K/V parts),
   and finish only when the next Blood step needs the result (or chain kernels
   on the CL buffers where possible). A simple first step is the output head
   (`Q4_K`, 248320x2048): one call per token, 23.2 ms vs 33.1 ms CPU, about
   10 ms/token saved (estimate for the full token, not yet wired).
5. **Fallback.** CPU kernels stay the default and bit-exact reference; GPU
   output matched within 1.1e-7-4.1e-7 rms_rel on every tested shape, not
   bit-exact.

## 9. What is left / not confirmed

- Full Blood integration and end-to-end BENCH/SERVE timing were not done:
  this chat was read-only outside `tools/gpu-gemv/` and this doc.
- Async/fused multi-matvec dispatch is a design only; per-op sync overhead is
  measured, the fused path is not built.
- dmabuf/ION zero copy was not available to `adb shell` (no root tried). It is
  unknown whether the driver actually zero-copies `USE_HOST_PTR`.
- Full-token logits parity was not checked; only per-matvec rms_rel.
- Thermal/power for a long GPU+CPU decode run was not measured (a 1 minute
  bench raised GPU/CPU/NPU zone temperatures by about 6-7 C).
- Q8_0 batched at B=512 is slower than CPU; it needs activation tiling or a
  CPU fallback.
- Routed-expert GPU speed was not improved here (earlier IQ1_S PoC remains).
- The NPU chat already added `blood/src/qwen4_accel.c` and `q4_accel_head`
  symbols in `package.blood`; any GPU wiring must share that switch and avoid
  file conflicts.

## 10. Blood wiring and measured results (2026-12-24, commit dffe757)

Wired in: `blood/src/qwen4_gpu.c` (dlopen `libOpenCL.so`, no link dependency,
`USE_HOST_PTR` weight cache keyed by `(abs_off, rows, cols, type)`, tuned
kernels from `tools/gpu-gemv/kernels.cl` embedded in
`blood/src/qwen4_gpu_kernels.inc`, CPU fallback on init/enqueue failure or
`Q4_ACCEL` not `gpu`), `blood/src/qwen4_accel.c` (shared `Q4_ACCEL=npu|gpu|off`
switch; `gpu` routes the head through `q4_gpu_gemm_f32`), and
`blood/src/qwen4_stack.blood` (new layer-major batched prefill path gated by
`Q4_PREFILL_BATCH`, default 0 keeps the old token path). Q8_0 at batch >= 256
falls back to CPU in C. `Q4_ACCEL_VERIFY=1` checks every GPU call against the
CPU fallback and disables the GPU on mismatch.

Measured on the phone (same build command as before, binary
`/data/local/tmp/q4android/qwen4_stack_gpu`, tokens
`/data/local/tmp/q4android/pref{128,512}.bin` = repeated benchmark ids):

Prefill (`GEN` mode with `decode_steps=0`, `Q4_THREADS=4`):

| Prompt tokens | CPU serial path `Q4_PREFILL_BATCH=0` | CPU batched `Q4_PREFILL_BATCH=128 Q4_ACCEL=off` | GPU batched `Q4_PREFILL_BATCH=128 Q4_ACCEL=gpu` | GPU ms/token | GPU effective weight GB/s | GPU RSS / MemAvailable |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1038.4 ms/token (0.963 tok/s) | **299.0 ms/token (3.345 tok/s)** | 466.3 ms/token (2.145 tok/s) | 176.9 ms | 6.58 | 913,500 kB / 2,068,648 kB |
| 512 | not run | **345.1 ms/token (2.898 tok/s)** | 484.2 ms/token (2.065 tok/s) | 178.0 ms | 6.54 | 909,416 kB / 2,072,900 kB |

The GPU was slower than the batched CPU fallback at both measured prompt
sizes (0.64x at 128, 0.71x at 512). The traffic above is summed
`weight_bytes * tokens` over GPU calls divided by GPU call time; the
current kernel still reads each weight row once per token, and the GPU
reaches only 6.5 GB/s effective against the CPU batched path. `Q4_GPU_CACHE_MB=64`
changed 128-token GPU time only from 466.3 to 459.1 ms/token (RSS 645,328 kB,
MemAvailable 2,336,912 kB), so cache size was not the main cause. The
1,984-token prefill on/off run was started but not completed (estimated
>17 min CPU and >22 min GPU for one pass; estimate, not measured).

Decode (`BENCH`, 8 tokens, `Q4_THREADS=4 Q4_EXPERT_CACHE=0`):

| Path | total_ms | ms/token | RSS / MemAvailable |
|---|---:|---:|---:|
| `Q4_ACCEL=off` (all CPU) | 4243.03 | 530.38 | not reported |
| `Q4_ACCEL=gpu` (GPU output head only) | **3843.30** | **480.41** | 281,268 kB / 2,732,072 kB |

GPU head: 8 calls, 240.6 ms total, 30.08 ms/token, 9.51 GB/s effective.
Decode dense matvecs (Q4_K/Q5_K/Q8_0/BF16 inside the layers) stayed on CPU;
only the Q4_K output head used the GPU. Async multi-matvec decode dispatch
was not implemented.

8-token decode logits parity (`Q4_LOGITS_OUT`, off vs GPU head on): max abs
3.34e-6, RMS rel 1.68e-7, top-5 ids identical (310, 11, 198, 220, 13) and
top-20 overlap 20/20. This is better than the NPU W8 head parity (0.879% RMS).

Batched prefill parity: CPU batched vs serial CPU logits were bitwise equal
(0.0 max abs on 8 tokens). GPU batched vs serial CPU final logits on 8 tokens:
max abs 2.32, RMS rel 0.1698, top-1 same, 4/5 top-5 ids, top-20 overlap
15/20. Per-matvec verify passed every call (3304 calls, rms ~1e-7 to 4e-7),
so the final divergence comes from tiny matvec rounding changing quantized
MoE/top-k decisions over 40 layers; prefill final-logit parity is not at the
NPU W8 level yet.

Temperature sample during the 512-token work: `cpu-1-0` 76.4 C, `gpuss-0`
55.4 C, `nspss-0` 58.4 C, battery 33.0 C. The existing pager (8080), boot
proxy (8000) and chat server were not changed. What stayed on CPU: routed
experts (IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS), full-attention and recurrent SSM state
math, elementwise/PLE work, decode dense matvecs, and Q8_0 at batch >= 256.
Left: 1,984-token measurement, async decode dense dispatch, and a GPU kernel
that reuses weights across batch tokens to beat the CPU batched path.
