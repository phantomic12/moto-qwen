#!/usr/bin/env python3
"""Rotated interleaved 3-run chunk measurement for Q4_PREFILL_FFN_FAST."""
import csv, json, os, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pref_kernel_bench as pb

BIN = "/data/local/tmp/qwen4_stack_ffntest"
ORDER = [("r1", "off"), ("r2", "on"), ("r3", "on"),
         ("r4", "off"), ("r5", "on"), ("r6", "off")]


def main():
    results = []
    for tag, arm in ORDER:
        flags = {"Q4_PREFILL_FFN_FAST": "1"} if arm == "on" else {}
        pb.wait_cool(48.0, 120)
        res = pb.run_one("ffn_%s_%s" % (tag, arm), BIN, flags, cool=False)
        res["arm"] = arm
        res["order"] = tag
        results.append(res)
        with open("bench/pref_ffn_rotate.json", "w") as f:
            json.dump(results, f, indent=2)
    with open("bench/pref_ffn_rotate.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "arm", "chunk_total_ms", "ffn_section_ms",
                    "ffn_gateup_ms", "ffn_down_ms", "ffn_gateup_gflops",
                    "ffn_down_gflops", "start_temp_c", "peak_temp_c",
                    "avg_big_mhz"])
        for r in results:
            sec = r.get("sections_ms", {})
            ks = r.get("kernels", [])
            gu = [k for k in ks if k.get("kind") == "dense_ffn" and k.get("rows") == "512"]
            dn = [k for k in ks if k.get("kind") == "dense_ffn" and k.get("rows") == "2048"]
            w.writerow([
                r["tag"], r.get("arm"), r.get("total_ms"),
                sec.get("dense_shared_ffn"),
                gu[0].get("total_ms") if gu else "",
                dn[0].get("total_ms") if dn else "",
                gu[0].get("compute_gflops") if gu else "",
                dn[0].get("compute_gflops") if dn else "",
                r.get("start_temp_c"), r.get("peak_temp_c"),
                r.get("avg_big_mhz"),
            ])
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
