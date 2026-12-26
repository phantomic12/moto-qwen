import sys, os, time, json
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, "/home/yoav/npu-work/npu-expert")
import iq_dequant as Q
import make_one_real as M
from make_moe_onnx import load_iq1s_grid

WORK = "/home/yoav/npu-work/npu-expert"
INC = "/home/yoav/blood/proj/src/qwen4_grids.inc"
_G = None
_T = None

def init():
    global _G, _T
    _G = {"g1": load_iq1s_grid(INC)}
    _G["gxx"], _G["sxx"] = M.load_iq2_tables(INC)
    _G["gxs"], _G["sxs"] = Q.load_iq2xs_tables(INC)
    _T = Q.block_types()

def find(part):
    for k, v in _T.items():
        if k == part:
            return v
    raise KeyError(part)

def dequant(typ, raw, rows, cols):
    if typ == 19:
        return M.dequant_iq1s_rows(raw, rows, cols, _G["g1"])
    if typ == 16:
        return M.dequant_iq2xxs(raw, rows, cols, _G["gxx"], _G["sxx"])
    if typ == 17 or typ == 18:
        # 17=IQ1_M? check printed types; use function by actual type number
        pass
    return None

def decode(typ, raw, rows, cols):
    if typ == 19:
        return M.dequant_iq1s_rows(raw, rows, cols, _G["g1"])
    if typ == 16:
        return M.dequant_iq2xxs(raw, rows, cols, _G["gxx"], _G["sxx"])
    if typ == 29:
        return Q.dequant_iq1m(raw, rows, cols, _G["g1"])
    if typ == 17:
        return Q.dequant_iq2xs(raw, rows, cols, _G["gxs"], _G["sxs"])
    raise ValueError(typ)

def do_block(b):
    x = np.fromfile(f"{WORK}/dump40/blk{b:02d}.x", dtype="<f4").reshape(1024, 2048)
    ids = np.fromfile(f"{WORK}/dump40/blk{b:02d}.ids", dtype="<u2").reshape(1024, 8)
    gt, ut, dt = None, None, None
    parts = {}
    for nm in ("gate", "up", "down"):
        v, shard = find(f"blk.{b}.ffn_{nm}_exps.weight")
        dims, typ, off = v
        parts[nm] = (dims, typ, off, shard)
    mn = {k: np.inf for k in ("x", "gate", "up", "sig", "silu", "h", "y")}
    mx = {k: -np.inf for k in ("x", "gate", "up", "sig", "silu", "h", "y")}
    # x envelope over all rows routed in this block (all rows)
    mn["x"] = min(mn["x"], float(x.min())); mx["x"] = max(mx["x"], float(x.max()))
    experts = np.unique(ids)
    gd, gtyp, goff, gs = parts["gate"]
    ud, utyp, uoff, us = parts["up"]
    dd, dtyp, doff, ds = parts["down"]
    def gbytes(t):
        return 512 * {29: 8*56, 19: 8*50, 16: 8*66}[t]
    gstride = gbytes(gtyp); ustride = gbytes(utyp)
    if dtyp == 16:
        dstride = 2048 * 2 * 66
    elif dtyp == 17:
        dstride = 2048 * 2 * 74
    else:
        raise ValueError(("dtyp", dtyp))
    fg = open(gs, "rb"); fu = open(us, "rb"); fd = open(ds, "rb")
    for e in experts:
        e = int(e)
        toks = np.unique(np.argwhere(ids == e)[:, 0])
        xe = x[toks]
        fg.seek(goff + e * gstride); rawg = fg.read(gstride)
        fu.seek(uoff + e * ustride); rawu = fu.read(ustride)
        fd.seek(doff + e * dstride); rawd = fd.read(dstride)
        Wg = decode(gtyp, rawg, 512, 2048)
        Wu = decode(utyp, rawu, 512, 2048)
        Wd = decode(dtyp, rawd, 2048, 512)
        gate = xe @ Wg.T
        up = xe @ Wu.T
        sig = 1.0 / (1.0 + np.exp(-gate))
        silu = gate * sig
        h = silu * up
        y = h @ Wd.T
        for k, a in (("gate", gate), ("up", up), ("sig", sig), ("silu", silu), ("h", h), ("y", y)):
            mn[k] = min(mn[k], float(a.min())); mx[k] = max(mx[k], float(a.max()))
    fg.close(); fu.close(); fd.close()
    return b, mn, mx

if __name__ == "__main__":
    t0 = time.time()
    res = []
    prog = open(f"{WORK}/envelope40_progress.txt", "a")
    with Pool(8, initializer=init) as p:
        for b, mn, mx in p.imap_unordered(do_block, list(range(40))):
            res.append((b, mn, mx))
            prog.write("block %d %s %s\n" % (b, json.dumps(mn), json.dumps(mx)))
            prog.flush()
            print("done block", b, flush=True)
    prog.close()
    res.sort()
    global_mn = {k: min(r[1][k] for r in res) for k in res[0][1]}
    global_mx = {k: max(r[2][k] for r in res) for k in res[0][2]}
    print("time", time.time() - t0)
    for k in ("x", "gate", "up", "sig", "silu", "h", "y"):
        print(f"{k} [{global_mn[k]:.5f}, {global_mx[k]:.5f}]")
    import json
    json.dump({"block": {str(r[0]): {"min": r[1], "max": r[2]} for r in res}, "global": {"min": global_mn, "max": global_mx}}, open(f"{WORK}/envelope40.json", "w"), indent=1)
