#!/usr/bin/env python3
"""Per-16-token block speed and reads for long quiet runs."""
import re, sys, glob, os, statistics

def parse_run(logpath, csvpath):
    txt = open(logpath, errors='replace').read()
    ctext = open(csvpath, errors='replace').read()
    t0 = int(re.search(r't0_mono_ms=(\d+)', ctext).group(1))
    rows = []
    for line in ctext.splitlines():
        if line.startswith('#') or line.startswith('t_ms'):
            continue
        v = line.split()
        if len(v) >= 11:
            rows.append([int(x) for x in v[:11]])
    tend = t0 + rows[-1][0]
    phases = [(int(a), int(b)) for a, b in re.findall(r'\[pager-dbg\] t=(\d+) n_tokens=(-?\d+)', txt)]
    gen_start = phases[-1][0]
    gens = []
    for m in re.finditer(r'\[pager-dbg\] t=(\d+) gen_token ops=(\d+) read_bytes_delta=(\d+) misses_delta=(\d+)', txt):
        gens.append(tuple(int(x) for x in m.groups()))
    gmap = {ops: t for t, ops, rb, miss in gens}
    gen_line = re.search(r'Prompt:\s*([0-9.]+)\s*t/s\s*\|\s*Generation:\s*([0-9.]+)\s*t/s', txt)
    if gen_line:
        gen_tps = float(gen_line.group(2))
        prompt_tps = float(gen_line.group(1))
    else:
        m = re.search(r'Generation:\s*([0-9.]+)\s*t/s', txt)
        gen_tps = float(m.group(1)) if m else None
        prompt_tps = None
    hit = re.search(r'hit_rate=([0-9.]+)', txt)
    pread = re.search(r'pread count=(\d+) avg_ms=([0-9.0]+)', txt)
    # tokens N from -n? infer from gen_token ops max: last boundary ops = 120*(N-1)
    max_ops = max(gmap.keys()) if gmap else 0
    N = max_ops // 120 + 1
    blocks = []
    nb = (N + 15) // 16
    reads = {}
    for t, ops, rb, miss in gens:
        reads[ops] = (rb, miss)
    for b in range(nb):
        start = gen_start if b == 0 else gmap.get(120 * 16 * b)
        if b == nb - 1:
            end = tend
        else:
            end = gmap.get(120 * 16 * (b + 1))
        if start is None or end is None or end <= start:
            blocks.append(None)
            continue
        dur = (end - start) / 1000.0
        ntok = 16 if b < nb - 1 else (N - 16 * b)
        tps = ntok / dur if dur > 0 else 0
        # reads in this block: gen_token deltas whose ops fall in block token range
        lo = 120 * (16 * b + 1)
        hi = 120 * (16 * (b + 1))
        rb_sum = sum(rb for o, (rb, miss) in reads.items() if lo <= o <= hi)
        n_lines = sum(1 for o in reads if lo <= o <= hi)
        rpt = (rb_sum / n_lines / 1e6) if n_lines else None
        blocks.append((ntok, round(dur, 2), round(tps, 2), round(rpt, 1) if rpt is not None else None))
    return {
        'N': N, 'gen_tps': gen_tps, 'prompt_tps': prompt_tps,
        'hit': float(hit.group(1)) if hit else None,
        'pread_avg_ms': float(pread.group(2)) if pread else None,
        'peak_rss_mb': max(r[6] for r in rows) / 1024.0,
        'min_memavail_mb': min(r[7] for r in rows) / 1024.0,
        'blocks': blocks,
    }

def main():
    d = sys.argv[1]
    for prefix in ('long64_pin', 'long128_pin', 'long64_lru', 'long128_lru'):
        runs = []
        for log in sorted(glob.glob(os.path.join(d, prefix + '_r*.log'))):
            csv = log[:-4] + '.csv'
            r = parse_run(log, csv)
            runs.append(r)
            print(os.path.basename(log), f"N={r['N']} gen={r['gen_tps']} hit={r['hit']} rss={r['peak_rss_mb']:.0f} minMA={r['min_memavail_mb']:.0f}")
            print("  blocks:", r['blocks'])
        if runs:
            gens = [x['gen_tps'] for x in runs]
            print(f"{prefix}: median={statistics.median(gens):.2f} spread={min(gens):.2f}-{max(gens):.2f} hit_med={statistics.median([x['hit'] for x in runs]):.3f} rss_med={statistics.median([x['peak_rss_mb'] for x in runs]):.0f} minMA_med={statistics.median([x['min_memavail_mb'] for x in runs]):.0f}")
            nb = len(runs[0]['blocks'])
            for b in range(nb):
                vals = [x['blocks'][b][2] for x in runs if x['blocks'][b]]
                rpts = [x['blocks'][b][3] for x in runs if x['blocks'][b] and x['blocks'][b][3] is not None]
                print(f"  block{b+1}: median {statistics.median(vals):.2f} t/s spread {min(vals):.2f}-{max(vals):.2f}, reads/tok {statistics.median(rpts):.1f} MB")

if __name__ == '__main__':
    main()
