#!/usr/bin/env python3
"""Parse quiet pager runs (pulled .log/.csv and batch state lines)."""
import re, sys, os, glob, statistics

def parse_log(path):
    txt = open(path, errors='replace').read()
    m = re.search(r'Prompt:\s*([0-9.]+)\s*t/s\s*\|\s*Generation:\s*([0-9.]+)\s*t/s', txt)
    if not m:
        m2 = re.search(r'Generation:\s*([0-9.]+)\s*t/s', txt)
        gen = float(m2.group(1)) if m2 else None
        prompt = None
    else:
        prompt, gen = float(m.group(1)), float(m.group(2))
    hit = re.search(r'hit_rate=([0-9.]+)', txt)
    read = re.search(r'read_bytes=(\d+)', txt)
    pread = re.search(r'pread count=(\d+) avg_ms=([0-9.]+)', txt)
    gens = [(int(a), int(b), int(c)) for a, b, c in re.findall(
        r'gen_token ops=(\d+) read_bytes_delta=(\d+) misses_delta=(\d+)', txt)]
    # full generation token intervals: ops=120..1800; average read/miss per token
    gfull = [g for g in gens if 120 <= g[0] <= 1800]
    rpt = sum(g[1] for g in gfull) / len(gfull) if gfull else None
    mpt = sum(g[2] for g in gfull) / len(gfull) if gfull else None
    policy = re.search(r'policy=(\w+)', txt)
    cache = re.search(r'cache=(\d+)MiB', txt)
    return {
        'prompt_tps': prompt, 'gen_tps': gen,
        'hit': float(hit.group(1)) if hit else None,
        'read_bytes': int(read.group(1)) if read else None,
        'reads_per_tok': rpt, 'misses_per_tok': mpt,
        'pread_avg_ms': float(pread.group(2)) if pread else None,
        'n_gens': len(gfull),
        'policy': policy.group(1) if policy else None,
        'cache_mb': int(cache.group(1)) if cache else None,
    }

def parse_csv(path):
    hdr = None; rows = []
    for line in open(path, errors='replace'):
        if line.startswith('#'):
            continue
        if line.startswith('t_ms'):
            hdr = line.split(); continue
        v = line.split()
        if len(v) >= 11:
            rows.append([int(x) for x in v[:11]])
    if not rows:
        return {}
    peak_rss = max(r[6] for r in rows) / 1024.0
    min_ma = min(r[7] for r in rows) / 1024.0
    return {
        'peak_rss_mb': peak_rss, 'min_memavail_mb': min_ma,
        'dur_s': rows[-1][0] / 1000.0,
        'total_read_gb': rows[-1][1] / 1e9,
        'majflt': rows[-1][3], 'minflt': rows[-1][4],
    }

def parse_state(path):
    states = {}
    for line in open(path, errors='replace'):
        m = re.search(r'run=(\S+)\s+.*pre_load1=([0-9.]+)\s+pre_temp=([0-9.]+)\s+waited=(\d+)s\s+post_load1=([0-9.]+)\s+post_temp=([0-9.]+)\s+kills=(\d+)\s+exit=(\S+)', line)
        if m:
            states[m.group(1)] = {
                'pre_load1': float(m.group(2)), 'pre_temp': float(m.group(3)),
                'waited': int(m.group(4)), 'post_load1': float(m.group(5)),
                'post_temp': float(m.group(6)), 'kills': int(m.group(7)),
                'exit': m.group(8),
            }
        else:
            m = re.match(r'\s*run=(\S+).*', line)
            if m:
                print("UNPARSED STATE", line.strip(), file=sys.stderr)
    return states

def main():
    d = sys.argv[1]
    state_file = sys.argv[2] if len(sys.argv) > 2 else None
    states = parse_state(state_file) if state_file else {}
    rows = []
    for log in sorted(glob.glob(os.path.join(d, '*.log'))):
        name = os.path.basename(log)[:-4]
        if not any(name.startswith(p) for p in ('b1500_', 'c2000_', 'c2500_', 'pin1500_')):
            continue
        csv = log[:-4] + '.csv'
        r = {'run': name}
        r.update(parse_log(log))
        if os.path.exists(csv):
            r.update(parse_csv(csv))
        if name in states:
            r.update(states[name])
        rows.append(r)
    for prefix in ('b1500_t6', 'b1500_t4', 'b1500_t8', 'c2000_t4', 'c2500_t4', 'pin1500_t4'):
        rs = [r for r in rows if r['run'].startswith(prefix + '_r')]
        if not rs:
            continue
        gens = [r['gen_tps'] for r in rs if r.get('gen_tps') is not None]
        rpt = [r['reads_per_tok'] for r in rs if r.get('reads_per_tok') is not None]
        hit = [r['hit'] for r in rs if r.get('hit') is not None]
        rss = [r['peak_rss_mb'] for r in rs if r.get('peak_rss_mb') is not None]
        kills = sum(r.get('kills', 0) for r in rs)
        print(f"== {prefix} n={len(rs)} med={statistics.median(gens):.2f} spread={min(gens):.2f}-{max(gens):.2f} "
              f"rpt={statistics.median(rpt)/1e6:.1f}MB hit={statistics.median(hit):.3f} "
              f"rss={statistics.median(rss):.0f}MiB kills={kills} "
              f"preload={statistics.median([r.get('pre_load1',0) for r in rs]):.2f} "
              f"pretemp={statistics.median([r.get('pre_temp',0) for r in rs]):.1f} "
              f"posttemp={statistics.median([r.get('post_temp',0) for r in rs]):.1f}")
        print("   runs:", " ".join(f"{r['run']}={r.get('gen_tps')}" for r in rs))

if __name__ == '__main__':
    main()
