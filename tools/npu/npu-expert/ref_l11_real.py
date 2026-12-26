#!/usr/bin/env python3
"""CPU float32 reference for layer-11 real W8 expert weights, 256-token batch."""
import sys
from multiprocessing import Pool
import numpy as np

WORK = "/home/yoav/npu-work/npu-expert"
sys.path.insert(0, WORK)
import make_one_real as M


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
    ids = np.fromfile(f"{WORK}/moe_l11_256.ids", dtype="<u2").reshape(256, 8)
    x = np.fromfile(f"{WORK}/moe_l11_256.x", dtype="<f4").reshape(256, 2048)
    rows = np.where((ids == e).any(axis=1))[0]
    if len(rows) == 0:
        return e, [], np.zeros((0, 2048), np.float32), (0.0, 0.0)
    xx = x[rows]
    g = xx @ Wg.T
    h = (g / (1 + np.exp(-g))) * (xx @ Wu.T)
    y = h @ Wd.T
    return e, rows.tolist(), y.astype(np.float32), (float(y.min()), float(y.max()))


def main():
    ids = np.fromfile(f"{WORK}/moe_l11_256.ids", dtype="<u2").reshape(256, 8)
    w = np.fromfile(f"{WORK}/moe_l11_256.w", dtype="<f4").reshape(256, 8)
    ex = sorted(set(int(v) for v in ids.ravel()))
    out = np.zeros((256, 2048), dtype=np.float32)
    ymin, ymax = 1e9, -1e9
    with Pool(8) as p:
        for e, rows, y, (lo, hi) in p.imap_unordered(worker, ex):
            ymin = min(ymin, lo); ymax = max(ymax, hi)
            for r, yr in zip(rows, y):
                pos = np.where(ids[r] == e)[0]
                wt = float(w[r, pos[0]]) if len(pos) else 1.0
                out[r] += wt * yr
    out.astype("<f4").tofile(f"{WORK}/ref_l11_real.f32")
    print("ref written", out.shape, "y range all experts", round(ymin, 5), round(ymax, 5))


if __name__ == "__main__":
    main()
