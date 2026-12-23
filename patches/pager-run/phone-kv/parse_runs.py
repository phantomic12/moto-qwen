#!/usr/bin/env python3
"""Parse raw phone-kv run artifacts into a concise summary table."""
import glob
import os
import re
import sys


def parse_state(path):
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, errors="replace"):
        if not line.startswith("run="):
            continue
        d = {}
        for m in re.finditer(r"(\w+)=(.*?)(?= \w+=|$)", line.strip()):
            d[m.group(1)] = m.group(2)
        if "run" in d:
            out[d["run"]] = d
    return out


def parse_log(path):
    d = {}
    if not os.path.exists(path):
        return d
    s = open(path, errors="replace").read()
    m = re.findall(r"\[ Prompt: ([\d.]+) t/s \| Generation: ([\d.]+) t/s \]", s)
    if m:
        d["prompt_tps"], d["gen_tps"] = m[-1]
    m = re.search(r"\[expert-pager\] cache=(\d+)MiB slots=(\d+).*?policy=(\w+) hits=(\d+) misses=(\d+) hit_rate=([\d.]+) evictions=(\d+) read_bytes=(\d+)", s)
    if m:
        d.update(cache=m.group(1), slots=m.group(2), policy=m.group(3), hits=m.group(4),
                 misses=m.group(5), hit_rate=m.group(6), evictions=m.group(7), read_bytes=m.group(8))
    m = re.search(r"\[expert-pager\] enabled cache=(\d+)MiB slots=(\d+) stride=(\d+).*?policy=(\w+) workers=(\d+) direct=(\d+)", s)
    if m:
        d.update(init_slots=m.group(2), stride=m.group(3), init_policy=m.group(4),
                 workers=m.group(5), direct=m.group(6))
    m = re.search(r"\[pager-lfu\] enabled cache=(\d+)MiB slots_per_layer=(\d+) layers=(\d+).*?whole_stride_max=(\d+).*?scratch_slots=(\d+) workers=(\d+) direct=(\d+) fadv=(\d+).*?pool_mib=([\d.]+)", s)
    if m:
        d.update(lfu_slots_per_layer=m.group(2), lfu_layers=m.group(3), lfu_stride_max=m.group(4),
                 lfu_pool_mib=m.group(9))
    m = re.search(r"\[pager-lfu\] hits=(\d+) misses=(\d+) promotions=(\d+) dropped=(\d+) hit_rate=([\d.]+) slots_per_layer=(\d+) layers=(\d+) pool_mib=([\d.]+)", s)
    if m:
        d.update(hits=m.group(1), misses=m.group(2), promotions=m.group(3), dropped=m.group(4),
                 hit_rate=m.group(5))
    m = re.search(r"KV paged spill file: logical=([\d.]+) MiB, allocated=([\d.]+) MiB", s)
    if m:
        d.update(spill_logical=m.group(1), spill_alloc=m.group(2))
    m = re.findall(r"mmap KV buffer size =\s+([\d.]+) MiB \(10 layers, file-backed", s)
    if m:
        d["paged_logical_mib"] = m[0]
    m = re.search(r"CPU KV buffer size =\s+([\d.]+) MiB", s)
    if m:
        d["compact_cpu_mib"] = m.group(1)
    m = re.findall(r"paged_init: LLAMA_KV_PAGED enabled: block=(\d+) tokens, (\d+) blocks, layers=(\d+), exact=(\d+), sink=(\d+) blocks, topk=(\d+) blocks, hot_budget=([\d.]+) MiB, hot max=([\d.]+) MiB", s)
    if m:
        d["blocks"] = m[0][1]
        d["topk_blocks"] = m[0][5]
        d["hot_attn_mib"] = m[0][7]
        if len(m) > 1:
            d["hot_idx_mib"] = m[1][7]
            d["hot_total_mib"] = "%.2f" % (float(m[0][7]) + float(m[1][7]))
    # Generated text: drop log lines (timestamp + level), even when glued to output.
    s = re.sub(r"\d+\.\d+\.\d+\.\d+ [IWEDT] [^\n]*\n?", "", s)
    clean = []
    for line in s.splitlines():
        if re.match(r"^\d+\.\d+\.\d+\.\d+ [IWEDT] ", line):
            continue
        if line.startswith("[expert-pager]") or line.startswith("[pager-"):
            continue
        clean.append(line)
    text = "\n".join(clean)
    m = re.search(r"^> Write a Python function is_palindrome\.\s*\n(.*?)\n\s*\[ Prompt:", text, re.S | re.M)
    if m:
        d["output"] = " ".join(m.group(1).split())[:500]
    else:
        m = re.search(r"^> <\|im_start\|>system.*?\(truncated\)\s*\n(.*?)\n\s*\[ Prompt:", text, re.S | re.M)
        if m:
            d["output"] = " ".join(m.group(1).split())[:500]
        else:
            m = re.search(r"^> (.*?)\n\s*\[ Prompt:", text, re.S | re.M)
            if m:
                d["output"] = " ".join(m.group(1).split())[-500:]
    return d


def parse_csv(path):
    d = {}
    if not os.path.exists(path):
        return d
    rows = []
    for line in open(path, errors="replace"):
        if line.startswith("#") or line.startswith("t_ms") or not line.strip():
            continue
        p = line.split()
        if len(p) >= 11:
            rows.append(p)
    if rows:
        last = rows[-1]
        d["peak_rss_mib"] = "%.1f" % (max(int(r[8]) for r in rows) / 1024.0)
        d["low_avail_mib"] = "%.1f" % (min(int(r[9]) for r in rows) / 1024.0)
        d["read_gb"] = "%.2f" % (int(last[1]) / 1024.0**3)
        d["csv_wall_s"] = "%.1f" % (int(last[0]) / 1000.0)
    return d


def parse_swap(path):
    d = {}
    if not os.path.exists(path):
        return d
    vals = []
    for line in open(path, errors="replace"):
        line = line.strip()
        if line.isdigit():
            vals.append(int(line))
    if vals:
        d["max_swap_mib"] = "%.1f" % (max(vals) / 1024.0)
    return d


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else "."
    state = parse_state(os.path.join(res, "quiet_state.log"))
    names = sorted(set(state) | {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(res, "*.log")) if os.path.basename(p) != "quiet_state.log"})
    for name in names:
        d = {}
        st = state.get(name, {})
        d.update({k: v for k, v in st.items() if k not in ("extra",)})
        d.update(parse_log(os.path.join(res, name + ".log")))
        e = os.path.join(res, name + ".exit")
        if os.path.exists(e):
            d["exit"] = open(e).read().strip()
        d.update(parse_csv(os.path.join(res, name + ".csv")))
        d.update(parse_swap(os.path.join(res, name + ".swap")))
        keys = ["run", "ctx", "tokens", "kv", "policy", "wall", "prompt_tps", "gen_tps",
                "peak_rss_mib", "low_avail_mib", "max_swap_mib", "kills", "exit",
                "topk_blocks", "blocks", "hot_attn_mib", "hot_idx_mib", "hot_total_mib",
                "compact_cpu_mib", "paged_logical_mib", "spill_logical", "slots",
                "lfu_slots_per_layer", "hits", "misses", "hit_rate", "read_bytes"]
        print(" ".join(f"{k}={d[k]}" for k in keys if k in d))
        if "output" in d:
            print("  output: " + d["output"])


if __name__ == "__main__":
    main()
