#!/usr/bin/env python3
"""Rotated interleaved chunk measurement for Q4_PREFILL_DYN."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pref_kernel_bench as pb

BIN = os.environ.get("Q4_DYN_BIN", "/data/local/tmp/qwen4_stack_16k_cache")
ORDER = [("r1", "off"), ("r2", "on"), ("r3", "on"),
         ("r4", "off"), ("r5", "on"), ("r6", "off")]


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        tag = sys.argv[2] if len(sys.argv) > 2 else "one_on"
        arm = sys.argv[3] if len(sys.argv) > 3 else "on"
        flags = {"Q4_PROFILE": "1"}
        if arm == "on":
            flags["Q4_PREFILL_DYN"] = "1"
        pb.wait_cool(48.0, 600)
        pb.run_one(tag, BIN, flags, cool=False)
        return
    results = []
    for tag, arm in ORDER:
        flags = {"Q4_PROFILE": "1"}
        if arm == "on":
            flags["Q4_PREFILL_DYN"] = "1"
        pb.wait_cool(48.0, 600)
        res = pb.run_one("dyn_%s_%s" % (tag, arm), BIN, flags, cool=False)
        res["arm"] = arm
        res["order"] = tag
        results.append(res)
        with open("bench/dyn_rotate.json", "w") as f:
            json.dump(results, f, indent=2)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
