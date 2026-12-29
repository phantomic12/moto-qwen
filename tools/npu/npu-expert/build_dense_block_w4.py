#!/usr/bin/env python3
"""Assemble a DENSE1 block file from trimmed W4 expert blobs.

usage: build_dense_block_w4.py <block> <blobdir> <out> <payload_bytes> [ids_file]
Offsets use the routed-expert id list in dump40/blk<block>.ids by default.
"""
import os
import struct
import sys
import numpy as np

WORK = "/home/yoav/npu-work/npu-expert"


def main():
    b = int(sys.argv[1])
    blobdir, out = sys.argv[2], sys.argv[3]
    P = int(sys.argv[4])
    ids_path = sys.argv[5] if len(sys.argv) > 5 else f"{WORK}/dump40/blk{b:02d}.ids"
    ids = np.fromfile(ids_path, dtype="<u2")
    ex = sorted(set(int(v) for v in ids.ravel()))
    offs = [0xFFFFFFFFFFFFFFFF] * 256
    pos = 0
    with open(out, "wb") as f:
        f.write(b"\0" * 4096)
        for e in ex:
            p = os.path.join(blobdir, f"e{e}.bin")
            with open(p, "rb") as g:
                raw = g.read(P)
            assert len(raw) == P, (p, len(raw), P)
            offs[e] = pos
            f.write(raw)
            pos += P
        hdr = bytearray(4096)
        hdr[:6] = b"DENSE1"
        struct.pack_into("<Q", hdr, 8, P)
        for e in range(256):
            struct.pack_into("<Q", hdr, 16 + 8 * e, offs[e])
        f.seek(0)
        f.write(hdr)
    print("dense blk", b, "experts", len(ex), "P", P, "size", os.path.getsize(out))


if __name__ == "__main__":
    main()
