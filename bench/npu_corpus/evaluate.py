#!/usr/bin/env python3
"""Evaluate the 24-passage NPU dense gate from the saved corpus logs.

Primary bar: pooled NLL distance of each path to the HF-dense BF16 reference,
plus the per-set safety clause (no passage NLL worse than CPU by >2%).

Reference target: original HF BF16 dense weights (QKV, attention output, shared
FFN, HC, norms, indexer, PLE small, lm_head) patched into the BF16 GGUF; the
IQ1_S experts, router gates, embedding table and MTP stay as in the BF16 GGUF.
"""
import glob
import os
import re

ROOT = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(ROOT)

KINDS = {
    "passage01": "prose", "passage02": "prose", "passage03": "prose", "passage04": "prose",
    "passage05": "code", "passage06": "code", "passage07": "code", "passage08": "code",
    "passage09": "technical", "passage10": "technical", "passage11": "technical", "passage12": "technical",
    "passage13": "prose", "passage14": "prose", "passage15": "prose", "passage16": "prose",
    "passage17": "code", "passage18": "code", "passage19": "code", "passage20": "code",
    "passage21": "technical", "passage22": "technical", "passage23": "technical", "passage24": "technical",
}

# Legacy step29 token sets: kept for continuity, not part of the 24-passage
# (400-600 token) corpus or its pooled primary bar.
EXISTING = [
    ("step29_B31", "existing", 31, "count=31", 148.5033031716549, 147.52441750603117),
    ("step29_B255", "existing", 255, "count=255", 708.2320104637785, 706.7898883763431),
    ("step29_B1024", "existing", 1024, "count=1024", 2276.7647116676585, 2275.083760264832),
]


def winner(dc, dn):
    return "NPU" if dn < dc else ("CPU" if dc < dn else "tie")


def main():
    refs = {}
    ref_paths = sorted(glob.glob(os.path.join(ROOT, "ref_hf_dense_group*.txt"))) + \
        sorted(glob.glob(os.path.join(ROOT, "ref_hf_dense_new_group*.txt")))
    for path in ref_paths:
        with open(path) as f:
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
    for path in glob.glob(os.path.join(ROOT, "phone_out", "passage*.log")):
        base = os.path.basename(path)
        kind = "cpu" if base.endswith("_cpu.log") else ("npu" if base.endswith("_npu.log") else None)
        if kind is None:
            continue
        name = base[:-len("_cpu.log")] if kind == "cpu" else base[:-len("_npu.log")]
        with open(path) as f:
            m = re.search(r"ppl_result: count=(\d+) sum_nll=([0-9.eE+-]+)", f.read())
        if m:
            phone[(name, kind)] = (int(m.group(1)), float(m.group(2)))

    # Deployed NPU config: block-64 QKV contexts for layers 0-1, block-32 for
    # layers 2-29. CPU logs are the same default qkv25 path.
    orig_npu = {name: float(sum_nll) for (name, kind), (B, sum_nll) in phone.items() if kind == "npu"}
    for path in glob.glob(os.path.join(ROOT, "phone_out_b64", "passage*_npu.log")):
        base = os.path.basename(path)
        name = base[:-len("_npu.log")]
        with open(path) as f:
            m = re.search(r"ppl_result: count=(\d+) sum_nll=([0-9.eE+-]+)", f.read())
        if m:
            phone[(name, "npu")] = (int(m.group(1)), float(m.group(2)))

    rows = []
    for i in range(1, 25):
        name = "passage%02d" % i
        B, cpu = phone[(name, "cpu")]
        Bn, npu = phone[(name, "npu")]
        assert B == Bn, (name, B, Bn)
        ref = refs[name]
        dc = abs(cpu - ref)
        dn = abs(npu - ref)
        pct = 100.0 * (npu - cpu) / abs(cpu)
        rows.append((name, KINDS[name], B, ref, cpu, npu, dc, dn, winner(dc, dn), pct))

    n = len(rows)
    tokens = sum(r[2] for r in rows)
    ref_sum = sum(r[3] for r in rows)
    cpu_sum = sum(r[4] for r in rows)
    npu_sum = sum(r[5] for r in rows)
    cpu_pool = abs(cpu_sum - ref_sum)
    npu_pool = abs(npu_sum - ref_sum)
    gap = npu_pool - cpu_pool  # positive: CPU closer; negative: NPU closer
    orig_npu_sum = sum(orig_npu[r[0]] for r in rows)
    orig_npu_pool = abs(orig_npu_sum - ref_sum)
    nw = sum(1 for r in rows if r[8] == "NPU")
    nt = sum(1 for r in rows if r[8] == "tie")
    nc = sum(1 for r in rows if r[8] == "CPU")
    max_pct = max(rows, key=lambda r: r[9])
    nll_pass = all(r[9] <= 2.0 for r in rows)
    pool_pass = npu_pool <= cpu_pool
    ok = pool_pass and nll_pass

    legacy = []
    for name, kind, B, key, cpu, npu in EXISTING:
        ref = exrefs[key]
        dc = abs(cpu - ref)
        dn = abs(npu - ref)
        pct = 100.0 * (npu - cpu) / abs(cpu)
        legacy.append((name, kind, B, ref, cpu, npu, dc, dn, winner(dc, dn), pct))

    with open(os.path.join(ROOT, "results.tsv"), "w") as f:
        f.write("set\tkind\tB\tref_sum_nll\tcpu_sum_nll\tnpu_sum_nll\tcpu_dist\tnpu_dist\twinner\tnpu_vs_cpu_pct\n")
        for r in rows:
            f.write("%s\t%s\t%d\t%.17g\t%.17g\t%.17g\t%.10f\t%.10f\t%s\t%+.4f\n" % r)

    lines = [
        "# NPU dense pooled-NLL gate results (2026-12-29)",
        "",
        "Corpus: 24 independent passages of 400-585 tokens (8 prose, 8 code, 8 technical).",
        "Reference is the BF16 llama.cpp forward using the original HF BF16 dense weights",
        "(QKV, attention output, shared FFN, HC, norms, indexer, PLE small, lm_head) and the",
        "unchanged IQ1_S experts; CPU is the default qkv25 path; NPU is the qkv19 dense path",
        "(`Q4_QKV_NPU=1 Q4_ATTN_NPU=1 Q4_FFN_NPU=1`, `Q4_MOE_NPU` off) with the rebuilt",
        "block-64 QKV contexts for layers 0-1 (layers 2-29 stay block-32).",
        "",
        "| Set | Kind | B | BF16 ref | CPU | NPU dense | CPU dist | NPU dist | Winner (info) | NPU vs CPU NLL |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in rows:
        lines.append("| %s | %s | %d | %.6f | %.6f | %.6f | %.6f | %.6f | %s | %+.3f%% |" % r)
    dist_label = "CPU closer" if gap > 0 else ("NPU closer" if gap < 0 else "tie")
    lines += [
        "",
        "## Pooled primary result (24 passages, %d scored tokens)" % tokens,
        "",
        "| Path | Pooled sum_nll | Pooled distance to reference |",
        "|---|---:|---:|",
        "| HF-dense BF16 reference | %.6f | - |" % ref_sum,
        "| CPU default (qkv25) | %.6f | %.6f |" % (cpu_sum, cpu_pool),
        "| NPU dense (qkv19) | %.6f | %.6f |" % (npu_sum, npu_pool),
        "",
        "- Pooled gap (NPU distance minus CPU distance): **%+.6f** (%s)." % (gap, dist_label),
        "- Original block-32 QKV layer 0-1 contexts pooled: NPU sum %.6f, distance %.6f, gap %+.6f." % (
            orig_npu_sum, orig_npu_pool, orig_npu_pool - cpu_pool),
        "- Win count (information only): NPU **%d**, CPU **%d**, ties **%d** of %d." % (nw, nc, nt, n),
        "- Max NPU NLL worse than CPU: **%s %+.3f%%**; no set >2%% worse: **%s**." % (
            max_pct[0], max_pct[9], "PASS" if nll_pass else "FAIL"),
        "- Pooled clause (NPU pooled distance <= CPU pooled distance): **%s**." % ("PASS" if pool_pass else "FAIL"),
        "- Sets where CPU is closer to the reference: %s." % ", ".join(r[0] for r in rows if r[8] == "CPU"),
        "- Overall deploy bar: **%s**." % ("PASS" if ok else "FAIL; no deploy"),
        "",
        "## Legacy step29 sets (block-32 NPU scores; not part of the 24-passage pooled bar)",
        "",
        "| Set | Kind | B | BF16 ref | CPU | NPU dense | CPU dist | NPU dist | Winner (info) | NPU vs CPU NLL |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in legacy:
        lines.append("| %s | %s | %d | %.6f | %.6f | %.6f | %.6f | %.6f | %s | %+.3f%% |" % r)
    lines += [
        "",
        "Legacy step29 sets stay on their earlier block-32 scores and are not mixed into the 24-passage pooled number.",
        "Distance is absolute difference in `sum_nll` against the HF-dense BF16 reference.",
    ]
    with open(os.path.join(ROOT, "results.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
