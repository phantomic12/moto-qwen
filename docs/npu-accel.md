# Hexagon NPU acceleration for Blood dense layers

Date: 2026-12-24. Phone: Motorola Edge+ 2023 (`rtwo`, SM8550, Hexagon v73,
7.13 GiB RAM), Android 16. Build host: Fedora `192.168.1.144`.

This is the measured record of the QNN HTP path. The CPU kernels remain the
default; the NPU path is enabled only with `Q4_ACCEL=npu`.

## 1. QAIRT / QNN SDK

QAIRT Community SDK **2.53.0.261127** was installed under the user's home, not
in apt:

```
/home/yoav/qairt-sdk/qairt/2.53.0.261127
```

QNN version string: `v2.53.0.261127142438`. It was a direct download with no
account, licence click or API key. The build host environment is in
`/home/yoav/npu-work/env.sh`; it uses the Python 3.12 venv
`/home/yoav/qnn-venv` because the converter needs `libPyIrGraph312.so`.

## 2. Context binaries

All four context binaries were produced from the `output.weight` tensor
(Q4_K, rows 248320, cols 2048, shard 1 absolute offset 9179947104), dequantised
to float32 ONNX by `tools/npu/make_onnx.py`. A small `[1,2048] x [2048,512]`
test graph was generated the same way.

Conversion command (W4A16 shown; W8A16 used `--weights_bitwidth 8`):

```
source /home/yoav/npu-work/env.sh
qnn-onnx-converter -i head_w4a16.onnx \
  --input_list head_calib.txt \
  --weights_bitwidth 4 --act_bitwidth 16 \
  --restrict_quantization_steps "-0x8000 0x7F7F" \
  --use_per_row_quantization --float_bitwidth 16 \
  -o head_w4a16.cpp
```

`--pack_4_bit_weights` failed at model-lib graph creation
(`SFIXED_POINT_4` unsupported). Without it, the weights are in an 8-bit
container with bitwidth 4 and the HTP context binary is still about
247 MB (W4) / 490 MB (W8).

The model library was built with `tools/npu/build_modellib.sh` (podman
container `d4f828389f8a`, clang++/tar/objcopy; `qnn-model-lib-generator`
could not run on the host because clang++/make were absent). The HTP
extension config uses `vtcm_mb: 8`, `O: 3`, `dsp_arch: v73`, `soc_id: 43`,
`pd_session: unsigned`, and the graph name inside the wrapper config. The
context command is:

```
qnn-context-binary-generator \
  --model libs/libhead_w8a16.so \
  --backend $QNN_SDK_ROOT/lib/x86_64-linux-clang/libQnnHtp.so \
  --binary_file head_w8a16r.htp \
  --output_dir /home/yoav/npu-work \
  --config_file htp_wrapper_head_w8r.json --log_level info
```

Outputs created:

| File | Shape | Size (bytes) |
|---|---|---:|
| `test512_w4a16_np.htp.bin.bin` | `[1,2048] x [2048,512]` | 581,632 |
| `test512_w8a16.htp.bin` | `[1,2048] x [2048,512]` | 1,105,920 |
| `head_w4a16.htp.bin` | `[1,2048] x [2048,248320]` | 258,592,768 |
| `head_w8a16.htp.bin` | `[1,2048] x [2048,248320]` | 512,872,448 |

### Calibration correction

The first head contexts were calibrated with `head_calib.raw`, a synthetic
input in range `[-2.846, 4.083]` (std 1.003). Real Blood activations just
before the output head are much wider: across 8 BENCH tokens `calib_x.0..7`
had min `-21.045`, max `26.322`, std `1.40..2.34`; CPU prompt logits ranged
`[-10.661, 14.894]`. The original contexts therefore clamped logits at
`3.7466` and failed parity.

New contexts `head_w8a16r` and `head_w4a16r` were converted using those 8
real Blood activation vectors (`head_calib_real.txt`). New quantisation
parameters:

- `head_w8a16r`: input scale `0.000722775352`, offset `-29117`; output scale
  `0.000389268214`, offset `-27260`.
- `head_w4a16r`: input scale `0.000722775352`, offset `-29117`; output scale
  `0.000382456667`, offset `-27423`.

## 3. Minimal C PoC (`tools/npu/qnn_poc.c`)

Phone files are under `/data/local/tmp/qnn-poc/{lib,dsp,ctx}`. On the phone:

```
LD_LIBRARY_PATH=/data/local/tmp/qnn-poc/lib \
ADSP_LIBRARY_PATH=/data/local/tmp/qnn-poc/dsp \
./qnn_poc ctx/<context>.bin 10 inhead.raw refhead.f32
```

`libQnnHtpV73Skel.so` is loaded by `libQnnHtpV73Stub.so` through
`ADSP_LIBRARY_PATH`; it is a Hexagon ELF and is not dlopened on the CPU.
The PoC dlopens `libQnnHtp.so` and `libQnnSystem.so`.

Original-calibration PoC measurements (phone, 10 iterations after one cold
call):

| Context | First (ms) | Mean (ms) | Median (ms) | Max abs | RMS rel | Cos | Argmax match | VmRSS |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| test512 W4A16 | 2.864 | 0.928 | 0.871 | 0.9404 | 23.38% | 0.97529 | no | 13.4 MB |
| test512 W8A16 | 3.722 | 1.080 | 0.923 | 0.07664 | 1.47% | 0.99989 | yes | 14.2 MB |
| head W4A16 | 16.913 | 19.543 | 11.912 | 1.1466 | 17.75% | 0.98460 | yes | 266.7 MB |
| head W8A16 | 20.541 | 19.257 | 19.049 | 0.07659 | 1.18% | 0.99993 | yes | 515 MB |

`MemAvailable` fell 2.826 GB -> 2.260 GB during the W4 head run and
2.49 GB -> 1.679 GB during the W8 head run. These are the original,
narrow-calibration numbers; the real-calibration numbers are below.

## 4. Blood integration (`Q4_ACCEL=npu`)

`blood/src/qwen4_accel.c` is a small dlopen runner for the QNN HTP context.
It does not include the SDK headers: it uses fixed ABI offsets from QAIRT
2.53.0.261127 (verified with `tools/npu/qnn_offsets`-style probe; offsets are
listed at the top of the C file). This keeps the Blood package buildable
without an external include path. `blood/package.blood` adds the C source and
exports `q4_accel_head` and `q4_accel_warmup`.

`run_token` in `blood/src/qwen4_stack.blood` calls `q4_accel_head` for the
`output.weight` Q4_K head. The C function checks `Q4_ACCEL=npu`; otherwise it
calls the existing CPU `q4_matvec_q4k_q8` kernel, so the CPU path stays the
default. On context init or graph failure it falls back to the same CPU
kernel. `Q4_ACCEL_VERIFY=1` runs the CPU q8_K matvec too and prints max abs,
RMS relative error, cosine, argmax, and top-5 for CPU and NPU. The context
binary copy is freed after `graphRetrieve`; this drops process RSS from
~531 MB to ~30 MB, but the HTP context still uses NPU memory.

Relevant environment variables:

- `Q4_ACCEL=npu` enables the NPU head; unset/other keeps CPU.
- `Q4_ACCEL_NPU_DIR` defaults to `/data/local/tmp/qnn-poc`.
- `Q4_ACCEL_BIN` defaults to `$Q4_ACCEL_NPU_DIR/ctx/head_w8a16r.bin`.
- `Q4_ACCEL_VERIFY=1` runs the CPU parity check.
- `Q4_ACCEL_DUMP_X=<prefix>` writes each head input activation vector to
  `<prefix>.<n>` as f32 (used to build the calibration files).
- `Q4_LOGITS_OUT=<path>` in BENCH mode writes the final token's 248320
  logits as f32.

### Real-calibration parity

One-token BENCH with `Q4_THREADS=4 Q4_EXPERT_CACHE=0`, `Q4_ACCEL=npu`,
`Q4_ACCEL_VERIFY=1`, `Q4_ACCEL_BIN=.../head_w8a16r.bin`:

- CPU head matvec: **96.917 ms** (4 threads).
- NPU W8 head execute: **19.055 ms**.
- NPU vs CPU q8_K: max abs `0.106557`, RMS rel `0.008791` (0.879%),
  cosine `0.99996233`, argmax match `25 == 25`, top-5 ids match:
  CPU `25:9.7732 198:7.7077 271:6.9491 4960:6.5348 3296:6.2715`;
  NPU `25:9.7590 198:7.6807 271:6.9196 4960:6.5393 3296:6.2676`.

W4 real-calibration head on one token: NPU execute **10.754 ms**, but
RMS rel `0.090960` (9.10%), cosine `0.99588`; on the 8-token final logits it
flipped argmax `310 -> 11`. W4 is not acceptable for top-k quality.

## 5. 8-token BENCH, accel off vs on

Command pattern:

```
Q4_THREADS=4 Q4_EXPERT_CACHE=0 taskset ff \
  ./qwen4_stack_npu "$S1" "$S2" BENCH "$B" /tmp/unused 8
```

Each run is 8 tokens, fresh state. NPU runs also set `Q4_ACCEL=npu` and
`Q4_ACCEL_BIN`. Times in ms/token (all measured on the phone):

| Run | Accel | Context | ms/token | matvec_ms (8 tok) |
|---|---|---:|---:|---:|
| off 1 | CPU | - | 519.2 | 3532.8 |
| off 2 | CPU | - | 475.0 | 3232.3 |
| on 1 | NPU W8 | head_w8a16r | 623.9 | 4167.6 |
| on 2 | NPU W8 | head_w8a16r | 528.5 | 3450.9 |
| off 1 | CPU | - | 465.0 | 3134.8 |
| off 2 | CPU | - | 509.6 | 3438.0 |
| on 1 | NPU W4 | head_w4a16r | 498.4 | 3314.5 |
| on 2 | NPU W4 | head_w4a16r | 501.0 | 3299.9 |

NPU head executes were 18.8-26.5 ms (W8) and 9.9-10.0 ms (W4). Even though
the NPU removes the ~97 ms CPU head call, the 8-token total did not drop:
the remaining CPU matvec time increased by roughly the same amount. The NPU
context's memory use competes with the model page cache on the 7.13 GiB
phone; with `Q4_EXPERT_CACHE=0` the active model working set is large, so
reclaiming hundreds of MB for the NPU context turns cached matvec reads into
UFS reads. Head-only acceleration therefore did **not** win in this test.

Top-k comparison of the final token logits (off vs on):

- W8 (`logits_off.f32` vs `logits_on2.f32`): max abs `0.15791`, RMS rel
  `1.059%`; argmax both `310`; top-5 set same (`310, 11, 198, 220, 13`) with
  13 and 220 swapped; top-20 overlap `19/20`.
- W4 (`logits_off_w42.f32` vs `logits_on_w42.f32`): max abs `2.3596`, RMS
  rel `11.788%`; argmax `310 -> 11`; top-5 changed. Rejected for quality.

Temperature during the runs: `nspss-0` was about 64.8 C before the first NPU
run and 67.6-68.0 C after; CPU zones were about 61-69 C. No thermal shutdown
or crash occurred.

## 6. What stayed on CPU / what is left

- **Stayed CPU:** all dense projections except the output head, all expert
  layers, attention, norms, sampling, tokenizer, and the Go server. `mv_q8k`
  and the rest of Blood are unchanged for non-head tensors.
- **Step 6 not started:** the plan says to extend to all dense projections
  only if the head wins. The measured head-only path did not win because of
  the page-cache/memory cost; moving ~1.45 GB of dense weights to QNN
  contexts would consume even more of the 7.13 GiB RAM and needs a different
  memory/paging design before it is worth building.
- **Step 7 not measured:** prefill is still the CPU Blood path (1,984-token
  prompt took 1,940 s, ~1.02 prompt tokens/s, from the earlier session).
  NPU batched matmul prefill was not integrated or measured; it needs a
  batched-context graph and a batched Blood prefill path.
- The llama.cpp pager on 8080, proxy on 8000, and existing phone processes
  were left running. Test files are only under `/data/local/tmp`.

## Next steps needed

1. Reduce NPU memory pressure or avoid competing with the expert page cache
   (for example, a smaller/streamed dense context, or an expert cache that
   fits beside the NPU buffers) before extending to more dense layers.
2. For prefill, compile a batched dense graph and add a batched Blood
   matmul/forward path; measure 512- and 1,984-token prompts on that path.
3. For W4 quality, use group/blockwise quantisation or another calibration
   set if W4 speed is needed; per-row W4 was too lossy here (RMS rel ~9-18%).
