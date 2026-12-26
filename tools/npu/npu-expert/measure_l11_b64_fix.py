#!/usr/bin/env python3
"""Measure shared activation ranges across all 192 real layer-11 experts and all 1024 rows, fixed dequant."""
import json, sys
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
            shard = M.SH % s; break
    gd, gt, goff = tabs["blk.11.ffn_gate_exps.weight"]
    ud, ut, uoff = tabs["blk.11.ffn_up_exps.weight"]
    dd, dt, doff = tabs["blk.11.ffn_down_exps.weight"]
    gsz = 512 * 8 * 50; dsz = 2048 * 2 * 66
    with open(shard, "rb") as f:
        f.seek(goff + e * gsz); Wg = M.dequant_iq1s_rows(f.read(gsz), 512, 2048, g1)
        f.seek(uoff + e * gsz); Wu = M.dequant_iq1s_rows(f.read(gsz), 512, 2048, g1)
        f.seek(doff + e * dsz); Wd = M.dequant_iq2xxs(f.read(dsz), 2048, 512, g2, s2)
    ids = np.fromfile(f"{WORK}/moe_l11_1024.ids", dtype="<u2").reshape(1024, 8)
    rows = np.where((ids == e).any(axis=1))[0]
    x = np.fromfile(f"{WORK}/moe_l11_1024.x", dtype="<f4").reshape(1024, 2048)[rows]
    g = x @ Wg.T; u = x @ Wu.T; s = 1 / (1 + np.exp(-g)); sl = g * s; h = sl * u; y = h @ Wd.T
    return {n: (float(a.min()), float(a.max())) for n, a in zip(NAMES, (g, u, s, sl, h, y))}

def main():
    ids = np.fromfile(f"{WORK}/moe_l11_1024.ids", dtype="<u2")
    ex = sorted(set(int(v) for v in ids.ravel()))
    env = {n: [1e9, -1e9] for n in NAMES}
    prog = open(f"{WORK}/measure_l11_b64_fix_progress.txt", "a")
    with Pool(8) as p:
        for e, r in zip(ex, p.imap(worker, ex)):
            for n in NAMES:
                env[n][0] = min(env[n][0], r[n][0]); env[n][1] = max(env[n][1], r[n][1])
            prog.write("expert %d %s\n" % (e, json.dumps({n: [round(env[n][0],5), round(env[n][1],5)] for n in NAMES}))); prog.flush()
    prog.close()
    x = np.fromfile(f"{WORK}/moe_l11_1024.x", dtype="<f4")
    ov = {"x": [float(x.min()), float(x.max())]}; ov.update({n: env[n] for n in NAMES})
    out = {"activation_encodings": {k: [{"bitwidth": 16, "min": v[0], "max": v[1]}] for k, v in ov.items()},
           "param_encodings": {}}
    json.dump(out, open(f"{WORK}/enc_l11_b64_fix.json", "w"), indent=1)
    print("fixed ranges", {k: (round(v[0],5), round(v[1],5)) for k, v in ov.items()})

if __name__ == "__main__":
    main()
