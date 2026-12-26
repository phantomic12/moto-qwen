# Expert MLP on HTP with weight sharing: memory and speed test

Date: 2026-12-26. Phone: Motorola Edge+ 2023 (`rtwo`, SM8550, Hexagon v73,
Android 16). Host: Fedora `192.168.1.144`, QAIRT Community SDK
2.53.0.261127. Files pushed only to `/data/local/tmp/qnn-expert/`.

## Question

Can HTP read expert weights from a mapped file in place, or share one weight
buffer across graphs, so that an NPU graph does not cost the weights in RAM?

## What QAIRT 2.53 offers (docs and headers)

- **No weight mem-handle at graph execution.** `QnnGraph_execute` takes only
  input/output tensors. There is no option to pass weight tensors at execute
  time. Weights are bound to the context at creation/finalization.
- **`QNN_HTP_CONTEXT_CONFIG_OPTION_WEIGHT_SHARING_ENABLED`** (`QnnHtpContext.h`,
  offline-prepare config key `"context": {"weight_sharing_enabled": true}`).
  It deduplicates weight blobs across graphs inside one context offline, on
  x86 Linux, Hexagon v73+, max 64 graphs per context. It is for several graphs
  that use the *same* weights (for example prefill and decode graphs). It does
  not put weights in a file mapping and does not help two different experts.
- **External weights buffer** (`QNN_HTP_MEM_WEIGHTS_BUFFER`, `QnnHtpMem.h`,
  shared-buffer tutorial). Create the context with `DEFER_GRAPH_INIT`, read
  `QNN_HTP_CONTEXT_GET_PROP_WEIGHTS_BUFFER_SIZE` and buffer alignment, allocate
  a DMA buffer with `rpcmem_alloc` (fd), register it with `memRegister`, then
  call `contextFinalize`. QNN **copies all graph weights into that buffer** at
  finalize. The buffer must be a DMA buffer (not a file mapping), the client
  must not modify it, and each context needs its own buffer. This is a copy of
  the weights in RAM, not an in-place mapping.
- The only real "in place" option is `QNN_CONTEXT_CONFIG_PERSISTENT_BINARY`,
  which keeps the context binary in the client's buffer. The context binary is
  still loaded into NPU-accessible memory during execution, not executed from
  the mapped file.

Conclusion from the API: HTP weights always live in NPU-accessible memory once
the context is loaded. Weight sharing only removes duplicate copies of
identical weights.

## Test graph and quantization

One Qwen4 routed expert MLP, same math as `blood/src/qwen4_stack.blood`:

- input `x [B, 2048]`
- `gate = x @ Wg^T`, `up = x @ Wu^T` (`Wg,Wu` are 512x2048)
- `h = silu(gate) * up` (`h [B, 512]`)
- `y = h @ Wd^T` (`Wd` 2048x512)
- 3 matmuls = 3 * 2048 * 512 = 3,145,728 MACs per token.

Weights are deterministic ternary `{-s, 0, +s}` with per-row scale `s` in
[0.03, 0.09] (35.6% nonzero, 17.8% positive / 17.8% negative). With symmetric
per-row quantization, `+s / 0 / -s` maps exactly to `+7 / 0 / -7` (INT4) or
`+127 / 0 / -127` (INT8), so weight quantization error is zero. That fixes the
earlier non-ternary W4 error (9-13% RMS). **Note:** the prompt's "512x2048 in,
2048 hidden" was read as the model spec (2048 in, 512 hidden, 2048 out), since
each expert matrix is 512x2048.

Quantization scheme (converter flags identical to `docs/npu-accel.md`):

```
qnn-onnx-converter -i expert_b<B>.onnx --input_list expert_b<B>_calib.txt \
  --weights_bitwidth 4|8 --act_bitwidth 16 \
  --restrict_quantization_steps "-0x8000 0x7F7F" \
  --use_per_row_quantization --float_bitwidth 16 -o expert_b<B>_w<4|8>.cpp
```

Weights: per-row symmetric INT4 or INT8. Activations: INT16 (UFIXED16,
scale/offset) for input, intermediate and output. Calibration: one batch of
N(0,1) input per size. Input scale `0.000122072175`, offset -32768; output
scale `0.000783428433`, offset -33373; same for all variants.

Graphs built for B=256 and B=512, each with and without weight sharing
(`weight_sharing_enabled: true`, tile 128 for W4 and 64 for W8).

## Phone measurements (fresh process per run, 20 iterations after 1 cold call)

Device: phone idle except system services; MemAvailable ~3.3 GB at start.
`VmRSS` is the client process; QNN/HTP allocations live outside it.

| B | Precision | Variant | Median ms/batch | GMAC/s | Context bytes | VmHWM | MemAvailable drop | max abs | RMS rel | cos |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | W4A16 | embedded | 1.903 | 423.3 | 1,687,552 | 19.3 MB | 62.8 MB | 0.16615 | 0.001694 | 0.999998574 |
| 256 | W4A16 | weight_sharing | 2.013 | 400.0 | 1,687,552 | 19.4 MB | 60.6 MB | 0.16615 | 0.001694 | 0.999998574 |
| 256 | W4A16 | external weights buffer | 3.814 | 211.1 | 1,687,552; buffer 2,097,152 | 19.4 MB | 60.9 MB | 0.16615 | 0.001694 | 0.999998574 |
| 256 | W8A16 | embedded | 1.982 | 406.3 | 3,260,416 | 19.2 MB | 69.8 MB | 0.15961 | 0.001490 | 0.999998894 |
| 256 | W8A16 | weight_sharing | 2.135 | 377.1 | 3,264,512 | 19.1 MB | 65.4 MB | 0.15961 | 0.001490 | 0.999998894 |
| 256 | W8A16 | external weights buffer | 4.053 | 198.7 | 3,260,416; buffer 4,194,304 | 19.5 MB | 66.3 MB | 0.15961 | 0.001490 | 0.999998894 |
| 512 | W4A16 | embedded | 3.091 | 521.1 | 1,691,648 | 25.3 MB | 66.1 MB | 1.95012 | 0.001162 | 0.999999328 |
| 512 | W4A16 | weight_sharing | 3.379 | 476.6 | 1,687,552 | 25.3 MB | 66.4 MB | 1.95012 | 0.001162 | 0.999999328 |
| 512 | W4A16 | external weights buffer | 6.181 | 260.6 | 1,691,648; buffer 2,097,152 | 25.3 MB | 63.2 MB | 1.95012 | 0.001162 | 0.999999328 |
| 512 | W8A16 | embedded | 2.871 | 561.0 | 3,264,512 | 25.3 MB | 66.1 MB | 1.95012 | 0.000831 | 0.999999656 |
| 512 | W8A16 | weight_sharing | 3.531 | 456.1 | 3,268,608 | 25.4 MB | 75.1 MB | 1.95012 | 0.000831 | 0.999999656 |
| 512 | W8A16 | external weights buffer | 5.259 | 306.3 | 3,264,512; buffer 4,194,304 | 25.4 MB | 54.4 MB | 1.95012 | 0.000831 | 0.999999656 |

- Accuracy is identical for all three variants at each precision (same output
  bytes). W8 is slightly better than W4 but both are ~0.1-0.2% RMS relative,
  cosine >0.999998. Max abs grows with batch only because more elements.
- All 12 runs gave the same numbers for embedded / weight-sharing / external
  weights at a given B and precision; weight sharing changed nothing for one
  graph (it logged `Weight Sharing, Value: true` and marked weights, binary
  size unchanged).
- External weights buffer is slower (1.8-3.2x) at the same accuracy. The buffer
  QNN asks for is 2 MiB (W4) or 4 MiB (W8): the raw weight bytes rounded up to
  MiB (1.57 MiB / 3.15 MiB).
- MemAvailable drop is about 60-70 MB for every variant. Most of that is the
  fixed QNN/HTP runtime + skeleton loaded on first execute (~60 MB), not the
  weights. The W4/W8 difference is close to the 1.6 MiB weight difference.

## CPU NEON reference (same phone, same weights/inputs)

Float32 NEON, 4 threads, same `Wg/Wu/Wd` dequantized from the ternary weights,
same input dequantized from the graph's INT16 input:

| B | Median ms/batch | GMAC/s |
|---:|---:|---:|
| 256 | 39.178 | 20.6 |
| 512 | 76.163 | 21.1 |

## Ratios (embedded NPU / CPU NEON)

| B | W4 | W8 |
|---:|---:|---:|
| 256 | 20.6x (1.90 vs 39.18 ms) | 19.8x (1.98 vs 39.18 ms) |
| 512 | 24.6x (3.09 vs 76.16 ms) | 26.5x (2.87 vs 76.16 ms) |

This is the graph compute only; no CPU-side setup, routing, packing or
dequantization is counted in the NPU time.

## What weight sharing cost in RAM, and does it beat the rule?

- Cost: one copy of the weights in NPU memory, same as embedding: 1.6 MiB
  (W4) or 3.1 MiB (W8) per expert graph, 2 / 4 MiB in the external DMA buffer.
  Weight sharing cost **zero savings** for one graph with unique weights; it
  only deduplicates identical weights across up to 64 graphs in one context.
- The 250 MB rule is **not beaten**. HTP has no mapped-file in-place weight
  read; all weights must be copied into NPU-accessible memory. A single expert
  graph is cheap (~60 MB total including the fixed QNN/HTP runtime), but a
  whole layer of 256 routed experts at W4 would need ~400 MiB of resident
  weights (plus runtime), and all 40 layers ~16 GB, far above the 250 MB rule.
  External weights buffer is the closest thing to a "memory handle" and it is
  still a full copy (and slower).
- If the question is only "can one expert graph run cheaply on HTP": yes,
  ~60 MB and 20-26x faster than float32 NEON at this small scale, with W4
  ternary weights giving 0.17% RMS error. But per-expert loading costs a
  context load; with 256 experts per layer per batch that does not fit the
  memory budget for prefill.

## Verdict

Weight sharing does not make NPU expert graphs cheap in RAM. The memory rule
stands. The NPU is fast on this graph, but the model has too many different
expert weights to keep resident, and HTP cannot read them from the mapped model
file. Prefill should not be built on this route unless a way appears to stream
or page weights into HTP without holding all 256 experts per layer in RAM.

## Files

- `make_expert_onnx.py` - ternary expert ONNX + weights + inputs
- `make_contexts.sh` - convert, modellib, context binaries (plain + ws)
- `qnn_expert_main.c` - phone evaluator (embedded, ws, external weights buffer)
- `expert_ref_neon.c` - NEON float32 CPU reference
- `compare_expert.py` - error table vs reference
- `build_phone.sh` - cross-compile tools
- `results/run_*.txt`, `results/ref_*.txt` - raw phone logs
