# Adreno 740 Vulkan dense GEMM probe (Step 54)

Date: 2026-12-29. Standalone probe under `tools/gpu/`; no engine path was
changed for the GPU test.

## What was built

`tools/gpu/vk_gemm.c` uses Vulkan compute on the phone's Adreno 740. It loads
two embedded SPIR-V kernels (`gemm_i8.comp`, `gemm_f16.comp`):

- int8: weights and activations are packed 4 x int8 per `uint`; each workgroup
  has 64 lanes, handles one output row and 8 tokens; each weight word is read
  once and multiplied against 8 activation words. 32-bit integer accumulation,
  shared-memory reduction across the 64 lanes.
- fp16: weights and activations are packed 2 x fp16 per `uint`; each workgroup
  handles one row and 4 tokens; float32 accumulation in registers with the same
  64-lane reduction.

The probes use real bytes from the Qwen4 model shard
(`/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf`,
offset 64 MiB). For int8 the bytes are used directly; for fp16 each byte is
mapped to a finite half value (`int8 / 128`). Weights stay resident in a
HOST_VISIBLE | HOST_COHERENT device buffer. Shapes: rows 4096, 8192, 14336;
cols 4096; tokens 8, 32, 1024. Times are the median of 5 launches (3 launches
for 1024 tokens) after a warmup. GMAC/s is `rows * cols * tokens / time`.

Build host: Fedora `yoav@192.168.1.144`, inside existing NDK r29 container
`d4f828389f8a`. Build command: `sh tools/gpu/build.sh` (glslc from NDK
`shader-tools`, `embed_spv.py`, NDK `aarch64-linux-android28-clang -O2 -lvulkan`).
The binary was pushed to `/data/local/tmp/vk_gemm` and run once on serial
`ZY22JH55BV`. Full log: `bench/s54_vk_run3.log`.

## Device reported by Vulkan

| Field | Value |
|---|---|
| Device | `Adreno (TM) 740` |
| API / driver | 1.3.128, driver `0x802a404d`, discrete GPU type bit |
| maxComputeWorkGroupInvocations | 1024 |
| maxComputeSharedMemorySize | 32768 |
| maxComputeWorkGroupCount | 65535 x 65535 x 65535 |
| maxStorageBufferRange | 134217728 (128 MiB) |

The driver exposes host-visible coherent memory for the buffers
(`memtype 6 flags=0xf`, heap 0). `GL_EXT_integer_dot_product`
(`dotPacked4x8EXT`) is not supported by the NDK r29 glslc, so the int8 kernel
uses byte extraction and integer multiply-add. Packed int8 dot was not tested.

## Results (run 3)

| Format | Rows | Tokens | Time ms | GMAC/s | Effective weight GB/s |
|---|---:|---:|---:|---:|---:|
| int8 | 4096 | 8 | 2.091 | 64.18 | 64.18 |
| int8 | 4096 | 32 | 4.872 | 110.20 | 110.20 |
| int8 | 4096 | 1024 | 131.001 | 131.14 | 131.14 |
| int8 | 8192 | 8 | 2.917 | 92.02 | 92.02 |
| int8 | 8192 | 32 | 9.052 | 118.61 | 118.61 |
| int8 | 8192 | 1024 | 261.302 | 131.49 | 131.49 |
| int8 | 14336 | 8 | 4.485 | 104.73 | 104.73 |
| int8 | 14336 | 32 | 15.595 | 120.49 | 120.49 |
| int8 | 14336 | 1024 | 453.986 | 132.45 | 132.45 |
| fp16 | 4096 | 8 | 2.296 | 58.45 | 116.91 |
| fp16 | 4096 | 32 | 6.361 | 84.41 | 168.81 |
| fp16 | 4096 | 1024 | 167.260 | 102.71 | 205.43 |
| fp16 | 8192 | 8 | 3.582 | 74.94 | 149.87 |
| fp16 | 8192 | 32 | 11.492 | 93.43 | 186.87 |
| fp16 | 8192 | 1024 | 333.492 | 103.03 | 206.06 |
| fp16 | 14336 | 8 | 5.571 | 84.33 | 168.65 |
| fp16 | 14336 | 32 | 19.253 | 97.60 | 195.19 |
| fp16 | 14336 | 1024 | 583.970 | 102.97 | 205.93 |

The `Effective weight GB/s` column is `GMAC/s * bytes_per_weight` (1 for int8,
2 for fp16), not DRAM traffic. At 1024 tokens the kernel rereads the weight
tile once per token block (128 blocks for int8, 256 for fp16), so the real
weight traffic is much higher: about 58.7 MB x 128 = 7.5 GB in 454 ms for int8
(16.5 GB/s), and 117.4 MB x 256 = 30 GB in 584 ms for fp16 (51.6 GB/s).

Small batches are launch- and tail-limited: at 8 tokens rows 4096-14336 give
64-105 GMAC/s int8 and 58-84 GMAC/s fp16. At 1024 tokens the two formats settle
at **132 GMAC/s int8** and **103 GMAC/s fp16** over all rows.

## UFS streaming bandwidth

The probe reads 117,440,512 bytes (14336 x 4096 x 2) sequentially from the model
shard at offset 64 MiB in 4 MiB chunks, after `posix_fadvise(POSIX_FADV_DONTNEED)`
on the range, 3 trials:

| Trial | Bytes | Time ms | GB/s |
|---:|---:|---:|---:|
| 0 | 117,440,512 | 102.088 | 1.150 |
| 1 | 117,440,512 | 53.818 | 2.182 |
| 2 | 117,440,512 | 46.476 | 2.527 |
| Median | 117,440,512 | 53.818 | **2.182** |

Steady trials reach 2.18-2.53 GB/s, inside the 2.5-2.8 GB/s standalone range
from earlier UFS tests. UFS load of one weight matrix once per call costs about
27 ms for 58.7 MB int8 and 54 ms for 117.4 MB fp16 at 2.18 GB/s; that is 6-9%
of the 1024-token kernel time, so 1024-token compute is not UFS-bound, while
8/32-token calls would be.

## Verdict

The simple Vulkan dense kernel gets about **132 GMAC/s int8** and
**103 GMAC/s fp16** at 1024 tokens (2x and 1.5x the current CPU Q4_K/Q5_K
section rate of about 65 GMAC/s). It is **under 300 GMAC/s**; it does not give
5x CPU on these shapes. The exact dense MACs that would move off the CPU are
QKV 970.394 + attention output 343.597 + shared FFN 128.849 = 1,442.84 GMAC.
At 132 GMAC/s int8 that is 10.9 s (fp16 at 103 GMAC/s: 14.0 s), replacing
about 23.2 s of CPU dense time in the 57.0 s chunk. A serial GPU dense path
would give about **44.8 s int8 / 47.8 s fp16** per chunk, not 2 s. If GPU and
CPU overlap perfectly, the CPU remainder is about **33.8 s** (routed MoE
20.1 s, norm 8.0 s, attention scores/softmax 4.4 s, router 1.1 s, lm_head
0.1 s), still 17x above the 2 s chunk needed for 500 tok/s. Reach 500 tok/s
needs about 25x less total floor work (more compute or fewer MACs), not a GPU
swap of the dense section.
