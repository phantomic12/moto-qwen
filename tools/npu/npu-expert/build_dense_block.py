import os, struct, sys
import numpy as np
WORK = "/home/yoav/npu-work/npu-expert"
b = int(sys.argv[1]); blobdir = sys.argv[2]; out = sys.argv[3]
ids = np.fromfile(f"{WORK}/dump40/blk{b:02d}.ids", dtype="<u2")
ex = sorted(set(int(v) for v in ids.ravel()))
PAY = 3203840
offs = [0xFFFFFFFFFFFFFFFF] * 256; pos = 0
with open(out, "wb") as f:
    f.write(b"\0" * 4096)
    for e in ex:
        with open(os.path.join(blobdir, f"e{e}.bin"), "rb") as g:
            raw = g.read(PAY)
        assert len(raw) == PAY
        offs[e] = pos; f.write(raw); pos += PAY
    hdr = bytearray(4096); hdr[:6] = b"DENSE1"; struct.pack_into("<Q", hdr, 8, PAY)
    for e in range(256): struct.pack_into("<Q", hdr, 16 + 8 * e, offs[e])
    f.seek(0); f.write(hdr)
print("dense blk", b, "experts", len(ex), "size", os.path.getsize(out))
