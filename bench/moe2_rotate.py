#!/usr/bin/env python3
"""Rotated interleaved 3-run chunk measurement for Q4_PREFILL_MOE_ROUTE_PAR."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pref_kernel_bench as pb

BIN = "/data/local/tmp/qwen4_stack_moe2"
ORDER = [("r1", "off"), ("r2", "on"), ("r3", "on"),
         ("r4", "off"), ("r5", "on"), ("r6", "off")]


def main():
    results = []
    for tag, arm in ORDER:
        flags = {"Q4_PROFILE": "1"}
        if arm == "on":
            flags["Q4_PREFILL_MOE_ROUTE_PAR"] = "1"
        else:
            flags["Q4_PREFILL_MOE_ROUTE_PAR"] = "0"
        pb.wait_cool(48.0, 600)
        res = pb.run_one("moe2_%s_%s" % (tag, arm), BIN, flags, cool=False)
        res["arm"] = arm
        res["order"] = tag
        results.append(res)
        with open("bench/moe2_rotate.json", "w") as f:
            json.dump(results, f, indent=2)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
