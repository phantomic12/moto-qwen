#!/usr/bin/env python3
"""Check block-32 W4 payload accuracy against the float32 reference.

Reads the shipped payload file bytes (not in-memory floats), dequantizes,
and compares gate+up and full expert output for expert 45 on real routed
block-11 rows (or all 1024 rows with --all-rows).
"""
import argparse
import json
import os
import sys
import numpy as np

import block32_w4 as B
from block32_w4 import WORK


def rel_l2(a, b):
    a64 = a.astype(np.float64); b64 = b.astype(np.float64)
    return float(np.sqrt(((a64 - b64) ** 2).sum()) / np.sqrt((b64 ** 2).sum()))


def max_abs(a, b):
    return float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("payload")
    ap.add_argument("--expert", type=int, default=45)
    ap.add_argument("--all-rows", action="store_true")
    ap.add_argument("--sym", action="store_true",
                    help="also evaluate symmetric block-32 fallback from float weights")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    pay = B.read_payload(args.payload)
    Wg_q, Wu_q, Wd_q = pay["gate"]["W"], pay["up"]["W"], pay["down"]["W"]
    Wg, Wu, Wd = B.load_expert_weights(args.expert)
    x_all = np.fromfile(f"{WORK}/moe_l11_1024.x", dtype="<f4").reshape(1024, 2048)
    ids = np.fromfile(f"{WORK}/moe_l11_1024.ids", dtype="<u2").reshape(1024, 8)
    if args.all_rows:
        rows = np.arange(1024)
    else:
        rows = np.where((ids == args.expert).any(axis=1))[0]
    x = x_all[rows].astype(np.float32)

    # float32 reference
    g = x @ Wg.T
    u = x @ Wu.T
    s = 1.0 / (1.0 + np.exp(-g))
    h = (g * s) * u
    y = h @ Wd.T

    def run(Wg_, Wu_, Wd_):
        gq = x @ Wg_.T
        uq = x @ Wu_.T
        sq = 1.0 / (1.0 + np.exp(-gq))
        hq = (gq * sq) * uq
        yq = hq @ Wd_.T
        gu_ref = np.concatenate([g, u], axis=1)
        gu_q = np.concatenate([gq, uq], axis=1)
        return {
            "rows": int(len(rows)),
            "gate_up_rel_L2": rel_l2(gu_q, gu_ref),
            "gate_up_max_abs": max_abs(gu_q, gu_ref),
            "gate_rel_L2": rel_l2(gq, g),
            "up_rel_L2": rel_l2(uq, u),
            "full_rel_L2": rel_l2(yq, y),
            "full_max_abs": max_abs(yq, y),
        }

    res = {"expert": args.expert, "payload_bytes": os.path.getsize(args.payload),
           "payload": run(Wg_q, Wu_q, Wd_q)}
    for name, Wref in (("gate", Wg), ("up", Wu), ("down", Wd)):
        res["payload"][f"{name}_weight_rel_L2"] = rel_l2(pay[name]["W"], Wref)
    if args.sym:
        qg, sg = B.quantize_sym(Wg); qu, su = B.quantize_sym(Wu); qd, sd = B.quantize_sym(Wd)
        res["sym_block32"] = run(B.dequant_sym(qg, sg), B.dequant_sym(qu, su), B.dequant_sym(qd, sd))
    print(json.dumps(res, indent=1))
    if args.json_out:
        json.dump(res, open(args.json_out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
