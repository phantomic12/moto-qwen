#!/usr/bin/env python3
"""Corrected break-even for small-batch expert graphs (multi-shape context).

Measured inputs (phone, medians):
  exec embedded (multi_ws, ms): B8 0.785 B16 0.800 B32 0.830 B64 0.890
  exec ext buffer (multi_ws, ms): B8 0.920 B16 0.890 B32 0.940 B64 1.100
  prepared blob 6 MiB copy: 0.68 ms (1.57 MB in 0.17 ms -> 9.25 GB/s)
  multi_ws external-finalize steady: 54.4 ms; first: 39-76 ms
  CPU NEON per layer: B256 313 ms (256 tok), B512 610 ms (512 tok),
  B1024 1221 ms; whole chunks: 12.52 s, 24.4 s, 48.8 s (engine 54.5 s).
"""
EXEC_EMB = {8: 0.785, 16: 0.800, 32: 0.830, 64: 0.890}
EXEC_EXT = {8: 0.920, 16: 0.890, 32: 0.940, 64: 1.100}
COPY6 = 0.68
FIN_MULTI = 54.4
BLOB6_MIB = 6.0

CASES = [
    # name, tokens, distinct experts/layer, avg tokens/expert, shape, cpu layer ms
    ("B=256 chunk", 256, 143.66, 14.26, 16, 313.0),
    ("B=512 chunk", 512, 172.99, 23.68, 32, 610.0),
    ("B=1024 chunk", 1024, 202.40, 40.47, 64, 1221.0),
]

print("shape exec ms: emb=%s ext=%s copy6=%.2f fin_multi=%.1f" % (EXEC_EMB, EXEC_EXT, COPY6, FIN_MULTI))
for name, toks, experts, avg, shape, cpu in CASES:
    ex = EXEC_EMB[shape]
    exe = EXEC_EXT[shape]
    layer_exec = experts * ex
    layer_blob = experts * (exe + COPY6)
    layer_fin = experts * (exe + FIN_MULTI)
    print("\n%s: experts=%.2f avg_tok=%.2f shape=B%d" % (name, experts, avg, shape))
    print("  per layer ms: cpu=%.1f exec_only=%.1f (%.2fx faster) blob_copy=%.1f (%.2fx) finalize=%.1f (%.2fx slower)"
          % (cpu, layer_exec, cpu / layer_exec, layer_blob, cpu / layer_blob,
             layer_fin, layer_fin / cpu))
    print("  chunk 40 layers s: cpu=%.2f engine=%.2f exec_only=%.2f blob_copy=%.2f finalize=%.1f"
          % (cpu * 40 / 1000, {"B=256 chunk": 13.9, "B=512 chunk": 27.2, "B=1024 chunk": 54.5}[name],
             layer_exec * 40 / 1000, layer_blob * 40 / 1000, layer_fin * 40 / 1000))
    # storage read for blobs touched per chunk
    gin = experts * 40 * BLOB6_MIB / 1024.0
    print("  blob bytes touched per chunk: %.1f GiB (at 0.5 GB/s = %.1f s, at 1.0 GB/s = %.1f s)"
          % (gin, gin * 1.073741824 / 0.5, gin * 1.073741824 / 1.0))
    print("  blob read+copy path per layer at 0.5/1.0 GB/s: %.1f / %.1f ms"
          % (layer_blob + gin * 1.073741824 / 40 / 0.5 * 1000,
             layer_blob + gin * 1.073741824 / 40 / 1.0 * 1000))

print("\nBlob sizes:")
for label, mib in [("single-shape context (1 shape)", 2.0), ("multi-shape ws (4 shapes)", 6.0),
                   ("multi-shape noshare (4 shapes)", 8.0), ("4 separate single contexts", 8.0)]:
    layer_256 = 143.66 * mib
    layer_512 = 172.99 * mib
    model = 256 * 40 * mib
    print("  %-34s %4.1f MiB/expert  layer(256)=%.0f MiB  layer(512)=%.0f MiB  all 40 layers=%.1f GiB"
          % (label, mib, layer_256, layer_512, model / 1024.0))
