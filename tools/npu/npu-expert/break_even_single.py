#!/usr/bin/env python3
"""Single-shape streamed expert break-even with measured UFS bandwidth.

Inputs:
  measured cold sequential read (readbench, 8 MiB buffer, fadvise DONTNEED):
    256 MiB 1.50-1.58 GB/s, 862 MiB 1.76-2.13 GB/s, 16 GiB 1.50-1.57 GB/s
    -> use 1.55 GB/s (1.50-1.70 range)
  single-shape prepared blob: 2 MiB (2,097,152 B) per expert
  multi-shape ext exec: B16 0.89 ms, B64 1.10 ms; copy 2 MiB at 9.25 GB/s = 0.227 ms
  real layer-11 256-token routing: 152 distinct, 13.47 tok/expert, B16 passes=233
    (1.533 passes/expert, 40 overflow experts)
  real layer-11 1024-token routing: 192 distinct, 42.67 tok/expert, B64 passes=260
    (1.354 passes/expert, 43 overflow experts)
  per-layer averages from routing logs: 256 -> 143.66 distinct, 1024 -> 202.40
  CPU NEON: 313 ms/layer (256), 1221 ms/layer (1024); chunks 12.52 s, 48.8 s
  full layer-file read (256 experts, 512 MiB) at 1.5 GB/s = 0.358 s/layer
"""
BW = 1.55e9  # bytes/s
BLOB = 2 * 1024 * 1024
COPY = 0.227  # ms per expert
FULL_LAYER_BYTES = 256 * BLOB  # 512 MiB


def chunk(name, distinct, passes_per_expert, shape_exec, cpu_layer, cpu_chunk, engine_chunk):
    calls = distinct * passes_per_expert
    layer_bytes = distinct * BLOB
    chunk_bytes = layer_bytes * 40
    read_s = chunk_bytes / BW
    read_s_full = 40 * FULL_LAYER_BYTES / BW
    exec_s = calls * shape_exec / 1000.0 * 40
    copy_s = distinct * COPY / 1000.0 * 40
    other_s = 0.10 * (exec_s + copy_s)  # prep + accumulate seen in prototype
    total_s = read_s + exec_s + copy_s + other_s
    total_full_s = read_s_full + exec_s + copy_s + other_s
    overlap_s = max(read_s_full, exec_s + copy_s + other_s)
    print(f"\n{name}: distinct/layer={distinct:.2f} passes/expert={passes_per_expert:.3f} "
          f"calls/layer={calls:.1f} shape_exec={shape_exec} ms")
    print(f"  blob bytes: per layer={layer_bytes/1048576:.1f} MiB, chunk={chunk_bytes/1e9:.2f} GB "
          f"({chunk_bytes/1073741824:.2f} GiB)")
    print(f"  read at {BW/1e9:.2f} GB/s: {read_s:.2f} s (touched) / {read_s_full:.2f} s (full 512 MiB per-layer files)")
    print(f"  exec: {exec_s:.2f} s, copy: {copy_s:.2f} s, other {other_s:.2f} s")
    def verdict(t):
        r = cpu_chunk / t
        return f"{r:.2f}x faster than CPU" if r >= 1 else f"{1/r:.2f}x slower than CPU"
    print(f"  total (touched read + compute): {total_s:.2f} s vs CPU {cpu_chunk:.2f} s (engine {engine_chunk:.2f} s) "
          f"-> {verdict(total_s)}")
    print(f"  total (full layer files, no overlap): {total_full_s:.2f} s -> {verdict(total_full_s)}")
    print(f"  double-buffered overlap (full layer files): {overlap_s:.2f} s -> {verdict(overlap_s)}")


chunk("256-token chunk", 143.66, 233.0 / 152.0, 0.89, 313.0, 12.52, 13.9)
chunk("512-token chunk", 172.99, 1.45, 0.94, 610.0, 24.40, 27.2)
chunk("1024-token chunk", 202.40, 260.0 / 192.0, 1.10, 1221.0, 48.8, 54.5)

print("\nRAM: 2-layer double buffer, full layer files = %.0f MiB (2 x 512 MiB); "
      "touched-per-layer working set 256/512/1024 = %.0f/%.0f/%.0f MiB"
      % (2 * FULL_LAYER_BYTES / 1048576, 143.66 * 2, 172.99 * 2, 202.4 * 2))
