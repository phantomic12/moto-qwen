#!/usr/bin/env python3
"""Evaluate the 15-set NPU dense gate from the saved corpus logs.

Reference target: original HF BF16 dense weights (QKV, attention output, shared
FFN, HC, norms, indexer, PLE small, lm_head) patched into the BF16 GGUF; the
IQ1_S experts, router gates, embedding table and MTP stay as in the BF16 GGUF.
"""
import glob
import os
import re

ROOT = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(ROOT)

# Existing three step29 token sets: CPU default values and NPU dense values stay
# fixed; their reference comes from ref_hf_dense_score3.txt.
EXISTING = [
    ("step29_B31", "existing", 31, "count=31", 148.5033031716549, 147.52441750603117),
    ("step29_B255", "existing", 255, "count=255", 708.2320104637785, 706.7898883763431),
    ("step29_B1024", "existing", 1024, "count=1024", 2276.7647116676585, 2275.083760264832),
]
KINDS = {
    "passage01": "prose", "passage02": "prose", "passage03": "prose", "passage04": "prose",
    "passage05": "code", "passage06": "code", "passage07": "code", "passage08": "code",
    "passage09": "technical", "passage10": "technical", "passage11": "technical", "passage12": "technical",
}


def main():
    refs = {}
    for name in ("ref_hf_dense_group1.txt", "ref_hf_dense_group2.txt", "ref_hf_dense_group3.txt"):
        with open(os.path.join(ROOT, name)) as f:
            for line in f:
                m = re.search(r"set=passage(\d+)\.tok B=(\d+) sum_nll=([0-9.eE+-]+)", line)
                if m:
                    refs["passage" + m.group(1)] = float(m.group(3))
    exrefs = {}
    with open(os.path.join(BENCH, "ref_hf_dense_score3.txt")) as f:
        for line in f:
            m = re.search(r"count=(\d+) sum_nll=([0-9.eE+-]+)", line)
            if m:
                exrefs["count=" + m.group(1)] = float(m.group(2))
    phone = {}
    for path in glob.glob(os.path.join(ROOT, "phone_out", "*.log")):
        base = os.path.basename(path)
        name = base.replace("_cpu.log", "").replace("_npu.log", "")
        kind = "cpu" if "_cpu.log" in base else "npu"
        with open(path) as f:
            m = re.search(r"ppl_result: count=(\d+) sum_nll=([0-9.eE+-]+)", f.read())
        if m:
            phone[(name, kind)] = (int(m.group(1)), float(m.group(2)))
    rows = []
    for name in sorted(refs):
        B, cpu = phone[(name, "cpu")]
        _, npu = phone[(name, "npu")]
        ref = refs[name]
        dc = abs(cpu - ref)
        dn = abs(npu - ref)
        winner = "NPU" if dn < dc else ("CPU" if dc < dn else "tie")
        pct = 100.0 * (npu - cpu) / abs(cpu)
        rows.append((name, KINDS[name], B, ref, cpu, npu, dc, dn, winner, pct))
    for name, kind, B, key, cpu, npu in EXISTING:
        ref = exrefs[key]
        dc = abs(cpu - ref)
        dn = abs(npu - ref)
        winner = "NPU" if dn < dc else ("CPU" if dc < dn else "tie")
        pct = 100.0 * (npu - cpu) / abs(cpu)
        rows.append((name, kind, B, ref, cpu, npu, dc, dn, winner, pct))

    n = len(rows)
    nw = sum(1 for r in rows if r[8] == "NPU")
    nt = sum(1 for r in rows if r[8] == "tie")
    nc = sum(1 for r in rows if r[8] == "CPU")
    mean_c = sum(r[6] for r in rows) / n
    mean_n = sum(r[7] for r in rows) / n
    max_pct = max(rows, key=lambda r: r[9])
    need = (2 * n + 2) // 3
    wins_pass = (nw + nt) >= need
    mean_pass = mean_n <= mean_c
    nll_pass = all(r[9] <= 2.0 for r in rows)
    ok = wins_pass and mean_pass and nll_pass

    with open(os.path.join(ROOT, "results.tsv"), "w") as f:
        f.write("set\tkind\tB\tref_sum_nll\tcpu_sum_nll\tnpu_sum_nll\tcpu_dist\tnpu_dist\twinner\tnpu_vs_cpu_pct\n")
        for r in rows:
            f.write("%s\t%s\t%d\t%.17g\t%.17g\t%.17g\t%.10f\t%.10f\t%s\t%+.4f\n" % r)

    lines = [
        "# NPU dense reference-bar gate results (2026-12-29)",
        "",
        "Corpus: 12 independent passages of 400-527 tokens (4 prose, 4 code, 4 technical)",
        "plus the three existing step29 token sets (B=31, 255, 1024). Reference is the BF16",
        "llama.cpp forward using the original HF BF16 dense weights (QKV, attention output,",
        "shared FFN, HC, norms, indexer, PLE small, lm_head) and the unchanged IQ1_S experts;",
        "CPU is the default qkv25 path; NPU is the qkv19 dense path",
        "(`Q4_QKV_NPU=1 Q4_ATTN_NPU=1 Q4_FFN_NPU=1`, `Q4_MOE_NPU` off).",
        "",
        "| Set | Kind | B | BF16 ref | CPU | NPU dense | CPU dist | NPU dist | Winner | NPU vs CPU NLL |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in rows:
        lines.append("| %s | %s | %d | %.6f | %.6f | %.6f | %.6f | %.6f | %s | %+.3f%% |" % r)
    lines += [
        "",
        "Summary:",
        "",
        "- NPU wins: **%d**; ties: **%d**; CPU wins: **%d** of %d." % (nw, nt, nc, n),
        "- Win-count bar (at least 2/3 = %d of %d): **%s**." % (need, n, "PASS" if wins_pass else "FAIL"),
        "- Mean per-set distance: CPU **%.6f**, NPU **%.6f**; NPU mean no worse: **%s**." % (mean_c, mean_n, "PASS" if mean_pass else "FAIL"),
        "- Max NPU NLL worse than CPU: **%s %+.3f%%**; no set >2%% worse (NLL basis): **%s**." % (max_pct[0], max_pct[9], "PASS" if nll_pass else "FAIL"),
        "- Sets where CPU is closer to the reference: %s." % ", ".join(r[0] for r in rows if r[8] == "CPU"),
        "- Overall deploy bar: **%s**." % ("PASS" if ok else "FAIL; no deploy"),
        "",
        "Distance is absolute difference in `sum_nll` against the HF-dense BF16 reference.",
    ]
    with open(os.path.join(ROOT, "results.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
