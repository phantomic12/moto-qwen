#!/usr/bin/env python3
"""Build the decode hot-expert list from tools/npu/npu-expert/dump40.

Ranking matches docs/qwen4-decode-cache.md: routing hits descending, tie-break
by slot id ascending, so top-1024 and top-4390 byte totals reproduce the
documented 54.76% and 94.56% read-share prefixes.

Output binary (little-endian):
  header 32 B: "Q4HOTL1\0" (8), version u32=1, count u32, total_hits u64,
               reserved u64
  count records (rank order): slot u32 (layer*256+expert), rank u32,
               bytes u64 (gate+up+down packed bytes of the slot)

Usage: python tools/gen_expert_hotlist.py [OUT] [DUMP40]
"""
import collections
import os
import struct
import sys


def slot_bytes(layer):
    if layer < 24:
        return 2 * 204800 + 270336
    if layer < 32:
        return 2 * 229376 + 270336
    return 2 * 270336 + 303104


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "blood/src/qwen4_expert_hot.bin"
    dump = sys.argv[2] if len(sys.argv) > 2 else "tools/npu/npu-expert/dump40"
    hits = collections.Counter()
    for layer in range(40):
        path = os.path.join(dump, "blk%02d.ids" % layer)
        data = open(path, "rb").read()
        if len(data) != 1024 * 8 * 2:
            raise SystemExit("bad size: %s (%d)" % (path, len(data)))
        for expert in struct.unpack("<8192H", data):
            if expert >= 256:
                raise SystemExit("bad expert id %d in %s" % (expert, path))
            hits[(layer, expert)] += 1
    total_hits = sum(hits.values())
    total_bytes = sum(h * slot_bytes(layer) for (layer, _), h in hits.items())
    entries = []
    for layer in range(40):
        for expert in range(256):
            h = hits.get((layer, expert), 0)
            sb = slot_bytes(layer)
            entries.append((h, layer * 256 + expert, sb))
    entries.sort(key=lambda x: (-x[0], x[1]))  # hits desc, slot id asc (matches prior doc)
    with open(out, "wb") as f:
        f.write(b"Q4HOTL1\0")
        f.write(struct.pack("<IIQQ", 1, len(entries), total_hits, 0))
        for rank, (h, slot, sb) in enumerate(entries):
            f.write(struct.pack("<IIQ", slot, rank, sb))
    print("wrote %s: %d slots, %d hits, %d bytes" % (out, len(entries), total_hits, os.path.getsize(out)))
    print("distinct hit slots %d, 40-layer x 1024-token dump, total read bytes %d" %
          (sum(1 for h, _, _ in entries if h > 0), total_bytes))
    for label, n in [("5%", 512), ("10%", 1024), ("20%", 2048),
                     ("30%", 3072), ("42.87%", 4390), ("50%", 5120)]:
        sel = entries[:n]
        bts = sum(sb for _, _, sb in sel)
        rd = sum(h * sb for h, _, sb in sel)
        hh = sum(h for h, _, _ in sel)
        print("top %-6s slots=%4d bytes=%d (%.3f GiB) read_share=%.2f%% hit_share=%.2f%% min_hits=%d" %
              (label, n, bts, bts / 1024.0 ** 3, 100.0 * rd / total_bytes,
               100.0 * hh / total_hits, min(h for h, _, _ in sel)))


if __name__ == "__main__":
    main()
