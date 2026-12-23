#!/usr/bin/env python3
"""Compare Blood block 1/2 stage dumps against llama.cpp block stage dumps.

Usage: qwen4_stage_compare.py LLAMA_BLOCKS12_DIR BLOOD_STAGE_DIR
Blood stage files are under BLOOD_STAGE_DIR/t0 and t1.
"""
import os, re, struct, sys, math

LINE = re.compile(r'^(t\d+) (\d+) (.*?) type=(\w+) ne=\[([^\]]*)\] nbytes=(\d+) file=(.*)$')


def load_f32(path):
    with open(path, 'rb') as f:
        data = f.read()
    n = len(data) // 4
    return struct.unpack('<%df' % n, data[:n * 4])


def load_i32(path):
    with open(path, 'rb') as f:
        data = f.read()
    n = len(data) // 4
    return struct.unpack('<%di' % n, data[:n * 4])


def parse_manifest(path):
    refs = {0: {1: [], 2: []}, 1: {1: [], 2: []}}
    for line in open(path):
        m = LINE.match(line.rstrip('\n'))
        if not m:
            continue
        tag, seq, name, typ, ne, nb, fpath = m.groups()
        tok = int(tag[1:])
        ne_l = [int(x) for x in ne.split(',')]
        il = None
        for layer in (1, 2):
            if name.endswith('-%d' % layer) or ('-%d ' % layer) in name or ('-%d(' % layer) in name:
                il = layer
        if il is None:
            continue
        refs[tok][il].append({'name': name, 'ne': ne_l, 'nb': int(nb), 'path': fpath})
    return refs


def pick(refs, tok, il, base, nb=None, ne0=None, occ=0, prefix=False):
    cand = []
    for e in refs[tok][il]:
        n = e['name']
        ok = n == base if not prefix else (n == base or n.startswith(base + ' '))
        if not ok:
            continue
        if nb is not None and e['nb'] != nb:
            continue
        if ne0 is not None and e['ne'][0] != ne0:
            continue
        cand.append(e)
    if len(cand) <= occ:
        raise KeyError((tok, il, base, nb, ne0, occ, [e['name'] for e in refs[tok][il]]))
    return cand[occ]['path']


def stats(a, b):
    assert len(a) == len(b), (len(a), len(b))
    md = 0.0
    ma = 0.0
    for x, y in zip(a, b):
        d = abs(x - y)
        if d > md:
            md = d
        if abs(y) > ma:
            ma = abs(y)
    return md, ma


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    ldir, bdir = sys.argv[1], sys.argv[2]
    refs = parse_manifest(os.path.join(ldir, 'manifest.txt'))
    # run.log has Blood layer hidden errors for token0/token1; use token0/token1 layer0 as block1 input
    layer_err = {}
    logp = os.path.join(bdir, 'run.log')
    if os.path.exists(logp):
        for line in open(logp):
            m = re.match(r'layer (\d+): (\S+) (\S+) (\S+)', line)
            if m:
                layer_err[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    # Stage list: (label, blood filename suffix, selector lambda refs,tok,il -> path)
    def R(base, **kw):
        return lambda r, t, il: pick(r, t, il, base, **kw)
    stages = [
        ('ple_gate', 'ple_gate', lambda r, t, il: pick(r, t, il, 'ple_gate-%d' % il, nb=16)),
        ('ple_gated_value', 'ple_gated', lambda r, t, il: pick(r, t, il, 'ple_gated_value-%d' % il, nb=32768)),
        ('ple_conv_out', 'ple_conv_out', lambda r, t, il: pick(r, t, il, 'ple_conv_out-%d' % il, nb=32768)),
        ('nople_if_l2', None, None),
        ('attn_hc_in_norm', 'attn_norm', lambda r, t, il: pick(r, t, il, 'norm-%d' % il, nb=32768, occ=0)),
        ('attn_hc_norm', 'attn_hc_norm', lambda r, t, il: pick(r, t, il, 'hc_norm-%d' % il, nb=32768, ne0=8192)),
        ('attn_hc_gate', 'attn_hc_gate', lambda r, t, il: pick(r, t, il, 'hc_gate-%d' % il, nb=32768, ne0=8192)),
        ('attn_hc_inject', 'attn_hc_inject', lambda r, t, il: pick(r, t, il, 'hc_inject-%d' % il, nb=16, occ=0)),
        ('attn_hc_mixed', 'attn_hc_mixed', lambda r, t, il: pick(r, t, il, 'hc_mixed-%d' % il, nb=8192, occ=0)),
        ('qkvz', 'qkvz', lambda r, t, il: pick(r, t, il, 'linear_attn_qkvz-%d' % il, nb=49152)),
        ('beta_alpha', 'beta_alpha', lambda r, t, il: pick(r, t, il, 'beta_alpha-%d' % il, nb=256)),
        ('beta_raw', 'beta', lambda r, t, il: pick(r, t, il, 'beta-%d' % il, nb=128)),
        ('alpha_raw', 'alpha', lambda r, t, il: pick(r, t, il, 'alpha-%d' % il, nb=128)),
        ('beta_sigmoid', 'beta_sigmoid', lambda r, t, il: pick(r, t, il, 'beta_sigmoid-%d' % il, nb=128)),
        ('a_softplus', 'a_softplus', lambda r, t, il: pick(r, t, il, 'a_softplus-%d' % il, nb=128)),
        ('gate', 'gate', lambda r, t, il: pick(r, t, il, 'gate-%d' % il, nb=128, ne0=32)),
        ('conv_raw', 'conv_raw', lambda r, t, il: pick(r, t, il, 'conv_output_raw-%d' % il, nb=32768)),
        ('conv_silu', 'conv_silu', lambda r, t, il: pick(r, t, il, 'conv_output_silu-%d' % il, nb=32768)),
        ('q_conv', 'q_conv', lambda r, t, il: pick(r, t, il, 'q_conv-%d' % il, nb=8192)),
        ('k_conv', 'k_conv', lambda r, t, il: pick(r, t, il, 'k_conv-%d' % il, nb=8192)),
        ('v_conv', 'v_conv', lambda r, t, il: pick(r, t, il, 'v_conv_predelta-%d' % il, nb=16384)),
        ('q_conv_predelta', 'q_conv_predelta', lambda r, t, il: pick(r, t, il, 'q_conv_predelta-%d' % il, nb=8192)),
        ('k_conv_predelta', 'k_conv_predelta', lambda r, t, il: pick(r, t, il, 'k_conv_predelta-%d' % il, nb=8192)),
        ('state_pre', 'state_pre', lambda r, t, il: pick(r, t, il, 'state_predelta-%d' % il, nb=2097152)),
        ('new_state', 'new_state', lambda r, t, il: pick(r, t, il, 'new_state-%d' % il, nb=2097152)),
        ('attn_output', 'attn_output', lambda r, t, il: pick(r, t, il, 'attn_output-%d' % il, nb=16384)),
        ('gated_norm_plain', 'gated_norm_plain', lambda r, t, il: pick(r, t, il, 'norm-%d' % il, nb=16384)),
        ('z', 'z', lambda r, t, il: pick(r, t, il, 'z-%d' % il, nb=16384, ne0=4096)),
        ('final_output', 'final_output', lambda r, t, il: pick(r, t, il, 'final_output-%d' % il, nb=16384)),
        ('linear_attn_out', 'linear_attn_out', lambda r, t, il: pick(r, t, il, 'linear_attn_out-%d' % il, nb=8192)),
        ('hc_combine_attn', 'hc_combine_attn', lambda r, t, il: pick(r, t, il, 'hc_combine-%d' % il, nb=32768)),
        ('ffn_hc_in_norm', 'ffn_norm', lambda r, t, il: pick(r, t, il, 'norm-%d' % il, nb=32768, occ=1)),
        ('ffn_hc_norm', 'ffn_hc_norm', lambda r, t, il: pick(r, t, il, 'hc_norm-%d' % il, nb=32768, ne0=8192, occ=1)),
        ('ffn_hc_gate', 'ffn_hc_gate', lambda r, t, il: pick(r, t, il, 'hc_gate-%d' % il, nb=32768, ne0=8192, occ=1)),
        ('ffn_hc_inject', 'ffn_hc_inject', lambda r, t, il: pick(r, t, il, 'hc_inject-%d' % il, nb=16, occ=1)),
        ('ffn_hc_mixed', 'ffn_hc_mixed', lambda r, t, il: pick(r, t, il, 'hc_mixed-%d' % il, nb=8192, occ=1)),
        ('moe_logits', 'moe_logits', lambda r, t, il: pick(r, t, il, 'ffn_moe_logits-%d' % il, nb=1024)),
        ('moe_probs', 'moe_probs', lambda r, t, il: pick(r, t, il, 'ffn_moe_probs-%d' % il, nb=1024, ne0=256)),
        ('moe_weights', 'moe_weights', lambda r, t, il: pick(r, t, il, 'ffn_moe_weights-%d' % il, nb=32)),
        ('moe_weights_sum', 'moe_weights_sum', lambda r, t, il: pick(r, t, il, 'ffn_moe_weights_sum-%d' % il, nb=4)),
        ('moe_weights_sum_clamped', 'moe_weights_sum_clamped', lambda r, t, il: pick(r, t, il, 'ffn_moe_weights_sum_clamped-%d' % il, nb=4)),
        ('moe_weights_norm', 'moe_weights_norm', lambda r, t, il: pick(r, t, il, 'ffn_moe_weights_norm-%d' % il, nb=32)),
        ('moe_gate', 'moe_gate', lambda r, t, il: pick(r, t, il, 'ffn_moe_gate-%d' % il, nb=16384)),
        ('moe_up', 'moe_up', lambda r, t, il: pick(r, t, il, 'ffn_moe_up-%d' % il, nb=16384)),
        ('moe_hid', 'moe_hid', lambda r, t, il: pick(r, t, il, 'ffn_moe_swiglu-%d' % il, nb=16384)),
        ('moe_down', 'moe_down', lambda r, t, il: pick(r, t, il, 'ffn_moe_down-%d' % il)),
        ('moe_weighted', 'moe_weighted', lambda r, t, il: pick(r, t, il, 'ffn_moe_weighted-%d' % il, nb=65536)),
        ('moe_out', 'moe_out', lambda r, t, il: pick(r, t, il, 'ffn_moe_out-%d' % il, nb=8192)),
        ('shared_ffn_gate', 'ffn_gate', lambda r, t, il: pick(r, t, il, 'ffn_gate-%d' % il, nb=2048)),
        ('shared_ffn_up', 'ffn_up', lambda r, t, il: pick(r, t, il, 'ffn_up-%d' % il, nb=2048)),
        ('shared_ffn_swiglu', 'ffn_swiglu', lambda r, t, il: pick(r, t, il, 'ffn_swiglu-%d' % il, nb=2048)),
        ('ffn_shexp', 'ffn_shexp', lambda r, t, il: pick(r, t, il, 'ffn_shexp-%d' % il, nb=8192)),
        ('shared_expert_gate', 'shared_expert_gate', lambda r, t, il: pick(r, t, il, 'shared_expert_gate-%d' % il, nb=4)),
        ('shared_expert_gate_sigmoid', 'shared_expert_gate_sigmoid', lambda r, t, il: pick(r, t, il, 'shared_expert_gate_sigmoid-%d' % il, nb=4)),
        ('ffn_shexp_gated', 'ffn_shexp_gated', lambda r, t, il: pick(r, t, il, 'ffn_shexp_gated-%d' % il, nb=8192)),
        ('ffn_out', 'ffn_out', lambda r, t, il: pick(r, t, il, 'ffn_out-%d' % il, nb=8192)),
        ('l_last', 'l_last', lambda r, t, il: pick(r, t, il, 'l_last-%d' % il, nb=32768)),
    ]
    for il in (1, 2):
        # block input error = previous layer final hidden error
        if il == 1:
            in0, in1 = layer_err.get(0, (0.0, 0.0))
        else:
            # direct l_last-1 error from Blood vs ref
            e = []
            for t in (0, 1):
                bp = os.path.join(bdir, 't%d' % t, 'l1_l_last.bin')
                rp = pick(refs, t, 1, 'l_last-1', nb=32768)
                md, ma = stats(load_f32(bp), load_f32(rp))
                e.append(md)
            in0, in1 = e
        print('\n=== BLOCK %d  input_err token0=%.9g token1=%.9g ===' % (il, in0, in1))
        print('stage                       err_t0       err_t1       max_err      ref_maxabs   rel_err     ratio_t0    ratio_t1')
        rows = []
        for label, bsuf, sel in stages:
            if bsuf is None:
                print('-- (no PLE in block 2) --')
                continue
            if il == 2 and label.startswith('ple_'):
                continue
            e = []
            ma = 0.0
            for t in (0, 1):
                bp = os.path.join(bdir, 't%d' % t, ('l%d_%s.bin' % (il, bsuf)))
                rp = sel(refs, t, il)
                md, m = stats(load_f32(bp), load_f32(rp))
                e.append(md)
                if m > ma:
                    ma = m
            em = max(e)
            rel = em / ma if ma > 0 else 0.0
            r0 = e[0] / in0 if in0 > 0 else (0.0 if e[0] == 0 else 1e99)
            r1 = e[1] / in1 if in1 > 0 else (0.0 if e[1] == 0 else 1e99)
            print('%-26s %12.6g %12.6g %12.6g %12.6g %11.4g %11.4g %11.4g' %
                  (label, e[0], e[1], em, ma, rel, r0, r1))
            rows.append((label, e, em, ma, rel, r0, r1))
        # top-8 routing compare
        rt = []
        for t in (0, 1):
            bp = os.path.join(bdir, 't%d' % t, ('l%d_moe_topk.bin' % il))
            rp = pick(refs, t, il, 'ffn_moe_topk-%d' % il)
            rb = load_i32(rp)
            bb = struct.unpack('<8I', open(bp, 'rb').read(32))
            rt.append((list(bb), list(rb)))
        print('top8 token0 Blood=%s Ref=%s match=%s' % (rt[0][0], rt[0][1], rt[0][0] == rt[0][1]))
        print('top8 token1 Blood=%s Ref=%s match=%s' % (rt[1][0], rt[1][1], rt[1][0] == rt[1][1]))
        # first stage past 10x across either token
        first = None
        for label, e, em, ma, rel, r0, r1 in rows:
            if r0 > 10.0 or r1 > 10.0:
                first = (label, r0, r1)
                break
        print('first_past_10x:', first)
    return 0


if __name__ == '__main__':
    sys.exit(main())
