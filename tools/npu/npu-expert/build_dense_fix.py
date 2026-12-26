#!/usr/bin/env python3
"""Build DENSE1 layer file from 192 B64 W8 blobs (fixed set)."""
import os, struct, sys
import numpy as np
WORK = "/home/yoav/npu-work/npu-expert"
blobdir = sys.argv[1]
out = sys.argv[2]
ids = np.fromfile(f"{WORK}/moe_l11_1024.ids", dtype="<u2")
ex = sorted(set(int(v) for v in ids.ravel()))
PAY = 3203840
offs = [0xFFFFFFFFFFFFFFFF] * 256
payload_pos = 0
with open(out, "wb") as f:
    f.write(b"\0" * 4096)
    for e in ex:
        p = os.path.join(blobdir, f"e{e}.bin")
        with open(p, "rb") as g:
            b = g.read(PAY)
        assert len(b) == PAY, (p, len(b))
        offs[e] = payload_pos
        f.write(b)
        payload_pos += PAY
    hdr = bytearray(4096)
    hdr[:6] = b"DENSE1"
    struct.pack_into("<Q", hdr, 8, PAY)
    for e in range(256):
        struct.pack_into("<Q", hdr, 16 + 8 * e, offs[e])
    f.seek(0)
    f.write(hdr)
print("dense", out, "experts", len(ex), "size", os.path.getsize(out))
