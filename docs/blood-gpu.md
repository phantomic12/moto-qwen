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

## 10. Blood wiring and measured results (2026-12-24, commit dffe757, updated after d8a794b)

### 10.1 Token-blocked kernel (commit 5ddf5f1)

`tools/gpu-gemv/kernels_tb.cl` (embedded in
`blood/src/qwen4_gpu_kernels_tb.inc`) adds token-blocked Q4_K/Q5_K/Q8_0/BF16
kernels. One work-item owns one output row and a block of `TB` tokens (grid
dim0=rows, dim1=ceil(B/TB)); each weight group is loaded once and dotted
against all `TB` token activations. Three OpenCL programs are built with
`TB=1`, `TB=4`, `TB=8`; the full-block path (`nt==TB`) has no per-token
branch and hoists the bsums base pointer. Tuning flags:
`Q4_GPU_TB=1|4|8` (default: B<=1 TB=1 else TB=4), `Q4_GPU_LWS` (default
64), `Q4_GPU_LWDIM=0|1` (default auto), `Q4_GPU_CACHE_MB` (default 1024),
`Q4_ACCEL_VERIFY=1`, `Q4_GPU_SKIP_MASK` (debug).

Measured 128-token prefill tuning (`GEN`, `Q4_THREADS=4 Q4_ACCEL=gpu
Q4_PREFILL_BATCH=128`):

| Kernel / launch | ms/token | GPU ms/token | logical GB/s |
|---|---:|---:|---:|
| old per-token kernel (dffe757) | 466.3 | 176.9 | 6.58 |
| TB=4 LWS=64 dim0 (default) before fast path | 371.4 | 69.2 | 16.82 |
| TB=4 LWS=64 dim0 after fast path | 353.9 | 54.3 | 21.44 |
| TB=4 LWS=128 dim0 | 371.6 | 69.5 | 16.74 |
| TB=4 LWS=32 dim1 | 561.3 | 239.5 | 4.86 |
| TB=8 LWS=64 dim0 | 439.0 | 133.9 | 8.69 |

TB=8 is slower (register pressure/spills); LWS must be along dim0 (rows),
never dim1 (token blocks). The final TB=4 fast-path kernel at 128 tokens:
GPU dense 6,949.1 ms total, quant 948.2 ms, Q4_K 3,931.0 ms (21.58 GB/s),
Q5_K 1,629.1 ms (21.52 GB/s), Q8_0 1,076.1 ms (22.03 GB/s), BF16
313.0 ms (17.15 GB/s); RSS 911,528 kB / MemAvailable 2,056,224 kB. The
logical GB/s is the same definition as before (summed `weight_bytes *
tokens` over GPU calls divided by GPU call time); actual weight DRAM traffic
is divided by the TB=4 reuse factor.

### 10.2 Prefill 128 / 512 / 1984 (GPU vs batched CPU)

Exact flags: `Q4_THREADS=4 Q4_EXPERT_CACHE=0`; GPU on:
`Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64 Q4_PREFILL_BATCH=128`; CPU batched:
`Q4_ACCEL=off Q4_PREFILL_BATCH=128`; commands are `GEN
/data/local/tmp/q4android/pref{128,512,1984}.bin /tmp/o 0`.

| Prompt tokens | CPU batched ms/token | GPU batched ms/token | GPU ms/token (dense) | GPU GB/s | GPU RSS / MemAvailable |
|---:|---:|---:|---:|---:|---:|
| 128 (same-run pair 1) | 365.9 | **353.9** | 54.3 | 21.44 | 911,528 kB / 2,056,224 kB |
| 128 (same-run pair 2) | 389.6 | **383.2** | 60.6 | 19.21 | 916,512 kB / 2,009,004 kB |
| 512 (same-run pair) | 364.2 | **311.1** | 52.8 | 22.05 | 907,532 kB / 2,117,192 kB |
| 1984 | 479.7 (total 951,637.4 ms) | **445.6 (total 884,070.9 ms)** | 62.0 | 18.76 | 903,724 kB / 2,048,120 kB |

At 128 tokens the new kernel beats the batched CPU in the same-run pairs by
1.6-3.3%, but it did **not** reach the earlier 299.0 ms/token CPU batched
figure; that earlier baseline was not reproduced under the current phone
load (the chat server worker was using about 59% of one CPU core during
these runs). The batched CPU result from the previous turn (299.0 ms/token
at 128, 345.1 ms/token at 512, 3.5x over the 1038.4 serial path) is kept
as measured earlier. At 512 tokens the GPU now wins clearly: 311.1 vs
364.2 ms/token (14.6% faster; also faster than the earlier 345.1 CPU run).
The 512 GPU run breakdown: GPU dense 27,031.6 ms (Q4_K 15,092.9 ms 22.49
GB/s, Q5_K 6,540.6 ms 21.44, Q8_0 4,158.4 ms 22.81, BF16 1,239.7 ms 17.32),
quant 3,329.8 ms (6.5 ms/token), total 159,275.2 ms = 311.1 ms/token.

### 10.3 Decode and async dispatch (commit d8a794b)

Decode flags: `BENCH`, 8 tokens `qwen4_bench_tokens.bin`,
`Q4_THREADS=4 Q4_EXPERT_CACHE=0`; off `Q4_ACCEL=off`; GPU default
`Q4_ACCEL=gpu` (head only); async opt-in `Q4_ACCEL=gpu Q4_GPU_ASYNC=1
Q4_GPU_ASYNC_TYPES=7`.

| Path | total_ms | ms/token | GPU calls / syncs | GPU ms | RSS / MemAvailable |
|---|---:|---:|---:|---:|---:|
| `Q4_ACCEL=off` (all CPU) | 4561.03 | 570.13 | 0 / 0 | 0 | not reported |
| `Q4_ACCEL=gpu` default (GPU output head only) | **4142.14** | **517.77** | 8 / 0 | 234.8 (29.35 ms/tok, 9.75 GB/s) | 284,556 kB / 2,738,072 kB |
| `Q4_ACCEL=gpu Q4_GPU_ASYNC=1` (head + qkv_gate/ssm_out/attn_q/attn_output) | 8307.93 | 1038.49 | 648 / 640 | 1250.8 | 1,007,780 kB / 2,006,920 kB |

Earlier paired run: off 530.38 ms/token, GPU head-only 480.41 ms/token (240.6
ms head, 30.08 ms/token, 9.51 GB/s, RSS 281,268 kB / MemAvailable 2,732,072
kB). Default `Q4_ACCEL=gpu` preserves that head-only win.

Async dispatch implementation: `q4_gpu_decode_f32` queues decode matvecs into
8 per-slot device/host buffers (nonblocking writes, one kernel each) and
`q4_gpu_decode_sync` does one `clFinish` plus readbacks per queued group.
Big shapes routed: `attn_qkv_gate` (Q4_K), `ssm_out` (Q4_K), `attn_q` (Q5_K)
and `attn_output` (Q5_K); small shapes stay CPU. `Q4_GPU_ASYNC` defaults off,
so `Q4_ACCEL=gpu` keeps the head-only win; when `Q4_GPU_ASYNC=0` or off the
big decode shapes take the CPU fallback (`cpu_fallback_ms=766.5`, 95.8
ms/token in the default GPU run).

Why async lost: with the default 1024 MB cache the four shapes pin 81 weight
entries (977.8 MB) through `USE_HOST_PTR`; RSS rises from 284 MB to 1,008
MB, MemAvailable falls from 2.74 GB to 2.01 GB, and the MoE expert page
cache gets pushed out. Shrinking the cache made it worse, not better:
`Q4_GPU_CACHE_MB=128` gave 2131.5 ms/token (RSS 2,370,788 kB / MemAvailable
706,132 kB) and `Q4_GPU_CACHE_MB=256` gave 2239.8 ms/token (RSS 2,495,740 kB
/ 596,824 kB) because every layer recreated evicted buffers. A Q5_K-only
subset (`Q4_GPU_ASYNC_TYPES=2`) still measured 660.9 ms/token vs off 480.8 /
head-only 467.1 in the same session. Also, one sync per token was not
reached: because each layer's CPU attention/SSM/elementwise work consumes
the matvec output before the next layer can enqueue, this wiring does 2
syncs per layer (640 syncs for 8 tokens = 80/token). True one-sync-per-token
decode needs the intervening elementwise/state work on the GPU or a fused
graph.

Decode logits parity, off vs default GPU head-only (`Q4_LOGITS_OUT`): max abs
3.3379e-6, RMS rel 1.6839e-7, top-1 310 both, top-5 identical
(310, 11, 198, 220, 13), top-20 overlap 20/20. Async opt-in vs off: max abs
2.302, RMS rel 0.1569, top-1 310 both, top-5 differs, top-20 overlap 18/20
(accumulated per-matvec GPU rounding changes later MoE decisions, same
pattern as prefill).

### 10.4 Prefill parity and real chat prompt

Prefill 128 tokens, CPU batched logits vs GPU batched logits: max abs 1.903,
RMS rel 0.2217, top-1 same 271, top-5 not identical (4/5 same ids), top-20
overlap 18/20. Per-matvec verify earlier passed every call (3304 calls,
rms ~1e-7 to 4e-7); the final-logit divergence accumulates through 40
layers, quantized MoE top-k and attention. 8-token GPU vs serial CPU
logits: max abs 2.32, RMS rel 0.1698, top-1 same, 4/5 top-5, top-20 15/20.

Real chat prompt through `SERVE` mode (one request piped on stdin,
`32 <len>\n` + `Why is the sky blue? Answer in one short sentence.`):
GPU prefill flags `Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64
Q4_PREFILL_BATCH=128` gave 36 prompt tokens, prefill 15,111 ms, total
31,702 ms, reply: "The sky is blue because air molecules scatter
shorter-wavelength (blue) light from the sun more efficiently than
longer-wavelength light, a phenomenon known as Rayleigh". CPU prefill
`Q4_ACCEL=off Q4_PREFILL_BATCH=128`: prefill 11,525 ms, total 25,430 ms,
reply: "The sky is blue because air molecules scatter sunlight's shorter
blue wavelengths more efficiently than longer wavelengths, a phenomenon
known as Rayleigh scattering." The opening tokens and the meaning match;
the GPU reply is worded differently and hit the 32-token cap one token
later. A user would not see a different answer, though wording is not
token-identical. For this short 36-token prompt the GPU prefill is slower
than batched CPU (15.15 s vs 11.52 s), consistent with the batch-size
crossover.

### 10.5 Memory, heat, and what stayed CPU

During the 512-token work a new thermal sample read `cpu-1-0` 51.6 C,
`gpuss-0` 47.8 C, `nspss-0` 49.2 C, battery 33.0 C (earlier sample during
512 work: 76.4 / 55.4 / 58.4 / 33.0 C). RSS/MemAvailable per run are in the
tables above. Prefill GPU stays around 907-916 MB RSS and 2.0-2.1 GB
MemAvailable; head-only decode 284 MB / 2.74 GB; async big-shape decode
1.01 GB / 2.01 GB, and cache-limited async 2.37-2.50 GB RSS / 0.60-0.71 GB
MemAvailable (memory pressure is what kills it).

On CPU still: routed experts (IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS),
full-attention/recurrent SSM state math, PLE and elementwise work, Q8_0 at
batch >= 256, and by default all decode dense matvecs except the output
head. In `Q4_ACCEL=gpu` prefill the dense layer matmuls run on GPU; in
`Q4_ACCEL=gpu Q4_GPU_ASYNC=1` decode the big dense matvecs run on GPU.

Unchanged: CPU is still the default (`Q4_ACCEL` unset/off); pager 8080,
proxy 8000, chat server 8090 and the boot script were not touched, and no
flash/wipe/boot-path changes were made.

The 1984-token prompt completed in the background on both paths: GPU
884,070.9 ms total = 445.6 ms/token (2.244 tok/s; GPU dense 123,086.3 ms =
62.0 ms/token, quant 15,796.6 ms, Q4_K 68,789.8 ms 19.12 GB/s, Q5_K
29,221.5 ms 18.60, Q8_0 19,341.2 ms 19.00, BF16 5,733.8 ms 14.51, RSS
903,724 kB / MemAvailable 2,048,120 kB); batched CPU off 951,637.4 ms total
= 479.7 ms/token (2.085 tok/s). The GPU wins by 7.1% on the 1,984-token
prompt. Per-token time rises from 311.1 at 512 to 445.6 at 1,984 because the
full-attention and KV work grows with context (CPU rises from 364.2 to
479.7). CPU1984 took about 16 min and GPU1984 about 15 min; thermal sample
during CPU1984 read `cpu-1-0` 58.0 C, `gpuss-0` 49.4 C, `nspss-0` 52.0 C,
battery 35.0 C (GPU1984 sample 52.4 / 47.8 / 50.0 / 35.0 C).

Left: (1) beat 299 ms/token at 128 tokens under the current load (GPU is
1.6-3.3% ahead of batched CPU in same-run pairs but still 354-383 ms/token);
(2) decode async needs a way to avoid pinning ~1 GB of dense weights (or
the intervening CPU work must move to GPU) before big shapes can win, and
one sync per token needs fused GPU kernels; (3) TB=8 register spills; (4)
GPU routed experts; (5) bring 128-token prefill below 299 ms/token (the
main remaining gap is the CPU-side MoE/attention work and GPU quant time,
not weight bandwidth: GPU dense is already 54-61 ms/token).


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

### 10.6 Repeatable interleaved decode re-measurement (2026-12-24)

The earlier single-run decode table was not reliable. New script
`bench/decode_interleaved.sh` runs each configuration three times in an
interleaved order (`off, head, gpudense, gpu0, gpu128` per round), with a
2 s pause, `sync`, `taskset ff`, `Q4_THREADS=4 Q4_EXPERT_CACHE=0`, and
records MemAvailable and the hottest thermal zone before and after every
run. `adb` was uid 2000 on the phone (`adbd cannot run as root`), so
`echo 3 > /proc/sys/vm/drop_caches` failed with permission denied and was
not done. That part of "fixed state" is still missing; the runs are paired
and interleaved, not cache-dropped.

Interleaved 8-token BENCH, 3 rounds, mean and spread (max-min) in ms/token:

| Config | mean ms/tok | min | max | spread | syncs/tok | RSS | MemAvailable after (min) | temp before -> after (C) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `off` (CPU all) | **457.46** | 450.06 | 462.98 | 12.92 | 0 | not reported | 2.81-2.85 GiB | 44.8-52.0 -> 50.0-56.8 |
| `head` (`Q4_GPU_EXPERTS=0`) | 534.82 | 486.19 | 599.97 | 113.78 | 0 reported (blocking read not counted) | 283,583 kB | 2.84-2.90 GiB | 45.0-48.0 -> 50.8-56.0 |
| `gpudense` (`Q4_GPU_EXPERTS=0 Q4_GPU_ASYNC=1 Q4_GPU_CACHE_MB=128`) | 2117.96 | 2061.35 | 2162.75 | 101.41 | 80 | 2,370,661 kB | 2.85-2.89 GiB at exit, **692,160 kB at process exit hook (breach)** | 44.8-46.8 -> 54.4-58.8 |
| `gpu0` (`Q4_GPU_EXPERT_CACHE_MB=0`) | 1642.94 | 1616.18 | 1691.48 | 75.30 | 40 | 295,517 kB | 2.82-2.89 GiB | 47.2-54.0 -> 48.0-49.6 |
| `gpu128` (`Q4_GPU_EXPERT_CACHE_MB=128`) | 1556.42 | 1537.62 | 1579.63 | 42.01 | 40 | 297,141 kB | 2.77-2.88 GiB | 45.2-46.8 -> 48.0-53.6 |

An earlier interleaved round (same script, configs `off head gpu0`) gave
off 474.56 mean / 78.76 spread, head 554.06 / 119.19, gpu0 1566.84 / 52.18.
The two rounds disagree by about 17 ms/token on off and 19 ms/token on
head; the head spread is large (up to 114 ms), so the old head-vs-off
single-run "win" is not proven. CPU off is the fastest configuration in
both interleaved rounds. `gpudense` is slower and leaked memory down to
692 MB MemAvailable at the exit hook (RSS 2.37 GB) even with a 128 MB
cache; a guard now blocks `Q4_GPU_ASYNC=1` when MemAvailable is below
2,600,000 kB and falls back to CPU. Do not recommend or repeat that mode.

Routed-expert GPU stats from the same runs: `gpu0` hits 0, misses 7680,
hit_rate 0.00%, evictions 0, read 1764 MB, GPU batch 2756.5 ms / 320 layers
(8.61 ms/layer); `gpu128` cache 127.8 MB / 531 entries, hits 0, misses
7680, hit_rate 0.00%, evictions 7149, read 1764 MB, GPU batch 2731.5 ms
(8.54 ms/layer). The cache is small and honest, but the hit rate is zero
because 960 expert lookups/token exceed the cache and reuse arrives after
eviction. MemAvailable stayed at or above 2.77 GiB in the CPU/head/GPU
expert runs.

Step 2 attempt (whole expert tensor `USE_HOST_PTR` with expert offsets):
mapping one whole layer tensor per buffer and addressing experts by byte
offset was implemented and checked (kernel verify PASS: gate/up/down
maxabs 5.96e-8 to 9.54e-7, rms_rel 5.1e-8 to 1.11e-7). It made things
much worse on this Adreno driver: 1-token runs measured 8284.68 ms/token
(cap 0) and 8202.84 ms/token (cap 128), routed experts 6736 ms/token vs
829 ms/token before, because creating each 50-76 MB `USE_HOST_PTR` tensor
buffer costs about 50 ms; 3 buffers/layer x 40 layers dominates. That
change was reverted, so the bounded per-expert path above is what is in
the tree. Kernel tuning (packed dot / LWS) was not applied because the
transfer cost dominates and the whole GPU expert path still loses to CPU.

Step 4 attempt (GPU dense + PLE fallback): the existing `Q4_GPU_ASYNC=1`
dense dispatch with a 128 MB cache was measured as `gpudense` above:
2117.96 ms/token, 80 syncs/token, and a memory breach; it loses to CPU and
is not recommended. PLE/elementwise work was not moved to GPU. The
fastest measured real configuration is CPU off (all CPU), which is already
the default (`Q4_ACCEL=off`/unset).

Parity (`Q4_LOGITS_OUT`, 8 tokens, vs `off`):

| Config | top-1 | top-5 overlap | top-20 overlap | max abs | RMS rel |
|---|---:|---:|---:|---:|---:|
| `off` | 310 | 5/5 | 20/20 | 0.0 | 0.0 |
| `head` | 310 | 5/5 | 20/20 | 3.3379e-6 | 1.6839e-7 |
| `gpudense` | 310 | 4/5 | 18/20 | 2.3023 | 0.15417 |
| `gpu0` | 198 | 3/5 | 13/20 | 3.1030 | 0.21296 |
| `gpu128` | 198 | 3/5 | 13/20 | 3.1030 | 0.21296 |

GPU expert drift check: the decode path already quantizes the layer input
activation once with `quant_q8_k(xv, ...)` before the expert loop, and the
expert kernels accumulate in f32; per-kernel output parity passed at
maxabs <= 9.54e-7, rms_rel <= 1.11e-7, and the SwiGLU hidden q8_K quant
matched CPU (qdiff 0/4096, bdiff 0) for all three format combinations.
Neither f32 accumulation nor one input activation quant per layer closes
the full-logit drift: top-1 still flips 310 -> 198, top-5 is 3/5 and
top-20 is 13/20 with max abs 3.103 / RMS rel 0.213. The per-expert hidden
quantization remains separate because each expert has a different hidden
vector. Only CPU off (and GPU head-only, which is exact enough but slower)
keeps parity, so default flags stay CPU off.

### 10.7 Final GPU decode attempt: persistent expert buffers (2026-12-24)

The whole-tensor mapping was retried with persistent `USE_HOST_PTR` buffers
created before the timed BENCH loop, one buffer per gate/up/down expert
tensor per layer (40 layers x 3 = 120 buffers), addressed by expert byte
offset. Logged init result from a real run: init stopped at 9-12 buffers
(498-664 MB) after 420-688 ms when MemAvailable fell to the 2.3 GB guard;
`want_bufs=120`, `ready=0`. The created buffers were released and the CPU
expert path ran. The full set would be about 7.4 GB on a phone with only
about 2.9 GB MemAvailable (7.5 GB total RAM), so all 120 buffers cannot be
held; the driver pins about 55 MB per 52 MB tensor on creation.

Final interleaved 8-token BENCH, 3 rounds (script now sets
`Q4_GPU_EXPERTS=1` explicitly; the runs above fell back because init
failed):

| Config | mean ms/tok | spread | syncs/tok | RSS | MemAvailable after (min) | temp before -> after |
|---|---:|---:|---:|---:|---:|---|
| `off` | **481.31** | 66.73 | 0 | not reported | 2885 MiB | 45.1-45.6 -> 54.4-58.8 C |
| `gpu0` (persistent init fails, CPU fallback) | 568.83 | 70.60 | 0 | 283,335 kB | 2926 MiB | 45.2-48.0 -> 52.4-54.0 C |
| `gpu128` (persistent init fails, CPU fallback) | 520.53 | 28.84 | 0 | 284,831 kB | 2891 MiB | 44.8-48.4 -> 52.8-55.2 C |

An earlier round before failed-init buffers were released gave off 498.10
(spread 101.28), gpu0 815.65 (spread 274.98, RSS ~1.0 GB), gpu128 808.42
(spread 104.10, RSS ~0.9 GB); those two rounds disagree, and the earlier
off round (457.46 mean / 12.92 spread) also differs from this one. The
phone stays noisy; the GPU decode configurations lose in every round.

Kernel sweep on the partial path (only the first 3-4 layers had buffers;
`Q4_GPU_EXPERT_PARTIAL=1` is only a measurement flag): LWS 32 = 7.72 ms/layer
(3 layers), LWS 64 = 7.73 ms/layer (3 layers), LWS 128 = 7.02 ms/layer
(4 layers, best), LWS 256 = 7.23 ms/layer (4 layers). At 5.44 MB/layer
(A/B gate+up+down), 7.02 ms/layer is about 0.77 GB/s, against about 7.9 GB/s
on CPU for the same experts (about 10x slower). Kernel verify PASS: gate/up
maxabs 1.19e-7, down maxabs 5.96e-8, rms_rel 5.1e-8 to 7.2e-8. The sweep
timing includes the enqueue/finish/readback per batch; a full 40-layer GPU
run never ran.

Parity for the full persistent GPU expert configuration cannot be measured
because init cannot create all 120 buffers (0 expert layers run on the
default path). The opt-in `gpu128` fallback run has top-1 310 (same),
top-5 4/5, top-20 19/20, max abs 1.9649, RMS rel 0.1103; it is not small
enough to keep as a recommended opt-in, and earlier full per-expert GPU
runs flipped top-1 from 310 to 198 (max abs 3.103, RMS rel 0.213). Kernels
match the CPU to about 1e-7 per call; the drift comes from accumulated
rounding across layers.

Verdict: the GPU decode bar of 457 ms/token was not met, and the persistent
buffer approach cannot fit in RAM on this phone. Stop GPU decode work.
Default stays `Q4_ACCEL=off` (CPU, exact parity). `Q4_ACCEL=gpu` now means
GPU output head only; GPU routed experts require the explicit
`Q4_GPU_EXPERTS=1` flag and release buffers/fall back to CPU when init is
incomplete. The GPU prefill flags and its win are unchanged. A decode win
would need a way to map or stream expert tensors without pinning 7.4 GB
(or a larger-memory device), a kernel near the CPU's 7.9 GB/s (currently
0.77 GB/s), and a decode graph that removes the per-layer sync/CPU work;
per-layer parity would also need to stay exact through quantized MoE
decisions.
