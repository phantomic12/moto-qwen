#!/usr/bin/env python3
"""Measure shared activation ranges across all 152 real layer-11 experts and all 256 rows."""
import json
import sys
from multiprocessing import Pool
import numpy as np

WORK = "/home/yoav/npu-work/npu-expert"
sys.path.insert(0, WORK)
import make_one_real as M

NAMES = ["gate", "up", "sig", "silu", "h", "y"]


def worker(e):
    g1 = M.load_iq1s_grid("/home/yoav/blood/proj/src/qwen4_grids.inc")
    g2, s2 = M.load_iq2_tables("/home/yoav/blood/proj/src/qwen4_grids.inc")
    for s in ("00001-of-00002", "00002-of-00002"):
        tabs = M.tensor_table(M.SH % s)
        if "blk.11.ffn_gate_exps.weight" in tabs:
            shard = M.SH % s
            break
    gd, gt, goff = tabs["blk.11.ffn_gate_exps.weight"]
    ud, ut, uoff = tabs["blk.11.ffn_up_exps.weight"]
    dd, dt, doff = tabs["blk.11.ffn_down_exps.weight"]
    gsz = 512 * 8 * 50
    dsz = 2048 * 2 * 66
    with open(shard, "rb") as f:
        f.seek(goff + e * gsz); Wg = M.dequant_iq1s_rows(f.read(gsz), 512, 2048, g1)
        f.seek(uoff + e * gsz); Wu = M.dequant_iq1s_rows(f.read(gsz), 512, 2048, g1)
        f.seek(doff + e * dsz); Wd = M.dequant_iq2xxs(f.read(dsz), 2048, 512, g2, s2)
    x = np.fromfile(f"{WORK}/moe_l11_256.x", dtype="<f4").reshape(256, 2048)
    g = x @ Wg.T
    u = x @ Wu.T
    sg = 1 / (1 + np.exp(-g))
    sl = g * sg
    h = sl * u
    y = h @ Wd.T
    return {n: (float(a.min()), float(a.max())) for n, a in zip(NAMES, (g, u, sg, sl, h, y))}


def main():
    ids = np.fromfile(f"{WORK}/moe_l11_256.ids", dtype="<u2")
    ex = sorted(set(int(v) for v in ids))
    env = {n: [1e9, -1e9] for n in NAMES}
    with Pool(8) as p:
        for r in p.imap_unordered(worker, ex):
            for n in NAMES:
                env[n][0] = min(env[n][0], r[n][0])
                env[n][1] = max(env[n][1], r[n][1])
    x = np.fromfile(f"{WORK}/moe_l11_256.x", dtype="<f4")
    ov = {"x": [float(x.min()), float(x.max())]}
    ov.update({n: env[n] for n in NAMES})
    out = {"activation_encodings": {k: [{"bitwidth": 16, "min": v[0], "max": v[1]}] for k, v in ov.items()},
           "param_encodings": {}}
    json.dump(out, open(f"{WORK}/enc_l11_w8.json", "w"), indent=1)
    print("ranges", {k: (round(v[0], 4), round(v[1], 4)) for k, v in ov.items()})


if __name__ == "__main__":
    main()
