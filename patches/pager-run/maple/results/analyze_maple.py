#!/usr/bin/env python3
"""Summarize Maple llama-cli run logs, monitor CSV and swap traces.

Usage: analyze_maple.py DIR [NAME ...]
DIR must contain NAME.log, NAME.csv, NAME.swap, NAME.exit (pulled from phone).
"""
import os, re, sys


def parse_log(path):
    text = open(path, encoding="utf-8", errors="replace").read().replace("\r", "")
    m = re.search(r"\[ Prompt: ([0-9.]+) t/s \| Generation: ([0-9.]+) t/s \]", text)
    prompt_tps = float(m.group(1)) if m else None
    gen_tps = float(m.group(2)) if m else None
    gen_text = ""
    if "> " in text:
        # last assistant block before the perf line
        body = text.split("[ Prompt:")[0]
        gen_text = body.strip()
    tokens = None
    for pat in [r"prompt eval.*?([0-9]+) tokens", r"eval time.*?([0-9]+) runs"]:
        mm = re.search(pat, text)
        if mm:
            tokens = int(mm.group(1))
            break
    return prompt_tps, gen_tps, tokens, text


def parse_csv(path):
    peak = hwm = min_av = max_read = 0
    try:
        lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("#") or line.startswith("t_ms"):
            continue
        p = line.split()
        if len(p) < 11:
            continue
        try:
            vals = [int(x) for x in p[:11]]
        except ValueError:
            continue
        read, rss_kb, hwm_kb, avail_kb, peak_kb, min_avail_kb = vals[1], vals[5], vals[6], vals[7], vals[8], vals[9]
        peak = max(peak, rss_kb, peak_kb)
        hwm = max(hwm, hwm_kb)
        if min_av == 0 or avail_kb < min_av:
            min_av = avail_kb
        max_read = max(max_read, read)
    return {"peak_mib": peak / 1024.0, "hwm_mib": hwm / 1024.0, "min_avail_mib": min_av / 1024.0,
            "read_gb": max_read / 1e9}


def max_swap(path):
    try:
        vals = [int(x) for x in open(path).read().split() if x.strip().isdigit()]
        return max(vals) / 1024.0 if vals else 0.0
    except OSError:
        return None


def main():
    d = sys.argv[1]
    names = sys.argv[2:]
    if not names:
        names = sorted({f[:-4] for f in os.listdir(d) if f.endswith(".log")})
    print(f"{'run':24} {'prompt':>7} {'gen':>6} {'wall_s':>7} {'peakMiB':>8} {'lowMA':>7} {'swapMB':>7} {'readGB':>6} {'exit':>4}")
    for n in names:
        lp = os.path.join(d, n + ".log")
        prompt_tps = gen_tps = None
        if os.path.exists(lp):
            prompt_tps, gen_tps, _, _ = parse_log(lp)
        c = parse_csv(os.path.join(d, n + ".csv"))
        sw = max_swap(os.path.join(d, n + ".swap"))
        ex = "?"
        ep = os.path.join(d, n + ".exit")
        if os.path.exists(ep):
            ex = open(ep).read().strip()
        print(f"{n:24} {(prompt_tps if prompt_tps is not None else -1):7.1f} "
              f"{(gen_tps if gen_tps is not None else -1):6.1f} {'':>7} "
              f"{(c['peak_mib'] if c else -1):8.1f} {(c['min_avail_mib'] if c else -1):7.1f} "
              f"{(sw if sw is not None else -1):7.1f} {(c['read_gb'] if c else -1):6.2f} {ex:>4}")


if __name__ == "__main__":
    main()
