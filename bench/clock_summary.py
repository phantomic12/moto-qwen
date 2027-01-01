#!/usr/bin/env python3
"""Summarize clock session JSON files with per-turn temperatures and throttle loss."""
import glob
import json
import os
import statistics
import sys


def summarize(path):
    d = json.load(open(path))
    rows = d["turns"]
    if not rows:
        return None
    walls = [float(r["turn_wall_s"]) for r in rows]
    pre_ms = sum(float(r["prefill_ms"]) for r in rows)
    dec_ms = sum(float(r["decode_ms_per_token"]) * int(r["reply_tokens"]) for r in rows)
    total = sum(walls)
    # Throttle loss for turns 9-10 vs early-turn rates from turns 1-2.
    early = rows[:2]
    last = rows[-2:]
    e_new = sum(int(r["new_tokens"]) for r in early)
    e_pre = sum(float(r["prefill_ms"]) for r in early)
    e_tok = sum(int(r["reply_tokens"]) for r in early)
    e_dec = sum(float(r["decode_ms_per_token"]) * int(r["reply_tokens"]) for r in early)
    l_new = sum(int(r["new_tokens"]) for r in last)
    l_pre = sum(float(r["prefill_ms"]) for r in last)
    l_tok = sum(int(r["reply_tokens"]) for r in last)
    l_dec = sum(float(r["decode_ms_per_token"]) * int(r["reply_tokens"]) for r in last)
    loss_pre = l_pre - l_new * (e_pre / e_new)
    loss_dec = l_dec - l_tok * (e_dec / e_tok)
    return {
        "file": os.path.basename(path),
        "tag": d.get("tag"),
        "setting": d.get("setting"),
        "requested_caps": d.get("caps"),
        "charge": d.get("charge"),
        "start_caps": [rows[0].get("cpu7_max_start_khz")],
        "actual_max_start_khz": {
            "little": rows[0].get("mid_max_start_khz") and None,
            "mid": rows[0].get("mid_max_start_khz"),
            "cpu7": rows[0].get("cpu7_max_start_khz"),
        },
        "actual_max_end_khz": {
            "mid": rows[-1].get("mid_max_end_khz"),
            "cpu7": rows[-1].get("cpu7_max_end_khz"),
        },
        "total_s": round(total, 3),
        "median_turn_s": round(statistics.median(walls), 3),
        "prefill_sum_s": round(pre_ms / 1000.0, 3),
        "decode_sum_s": round(dec_ms / 1000.0, 3),
        "fixed_other_s": round(total - (pre_ms + dec_ms) / 1000.0, 3),
        "reply_tokens": sum(int(r["reply_tokens"]) for r in rows),
        "batt_start_c": rows[0].get("batt_temp_start_c"),
        "batt_end_c": rows[-1].get("batt_temp_end_c"),
        "batt_capacity_start_pct": rows[0].get("batt_capacity_start_pct"),
        "batt_capacity_end_pct": rows[-1].get("batt_capacity_end_pct"),
        "turn_wall_s": [round(w, 3) for w in walls],
        "turn_prefill_ms": [round(float(r["prefill_ms"]), 3) for r in rows],
        "turn_decode_ms_per_token": [r["decode_ms_per_token"] for r in rows],
        "turn_new_tokens": [int(r["new_tokens"]) for r in rows],
        "turn_reply_tokens": [int(r["reply_tokens"]) for r in rows],
        "turn_batt_temp": [[r.get("batt_temp_start_c"), r.get("batt_temp_end_c")] for r in rows],
        "last2_throttle_loss_ms": {
            "prefill": round(loss_pre, 1),
            "decode": round(loss_dec, 1),
            "total": round(loss_pre + loss_dec, 1),
        },
        "early_rates": {
            "prefill_ms_per_new_token": round(e_pre / e_new, 3),
            "decode_ms_per_token": round(e_dec / e_tok, 3),
        },
    }


def main():
    paths = sys.argv[1:] or sorted(glob.glob("bench/q4clock/session_*.json"))
    out = [summarize(p) for p in paths]
    out = [x for x in out if x]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
