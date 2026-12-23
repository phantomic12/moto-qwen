#!/usr/bin/env python3
"""Compare the block 1 ffn_hc_gate activation before and after q8_K quantisation.

Usage: qwen4_gate_quant_compare.py BLOOD_STAGE_DIR LLAMA_Q8_DIR [LLAMA_BLOCKS_DIR] [TOKEN]
BLOOD_STAGE_DIR has t0/t1 subdirs from Q4_STAGE_DIR.
LLAMA_Q8_DIR has llama_l1_ffn_hc_gate_t{0,1}_{f32,q8}.bin dumps.
"""
import glob
import os
import struct
import sys


def load_f32(path):
    data = open(path, 'rb').read()
    return list(struct.unpack('<%df' % (len(data) // 4), data))


def load_q8(path):
    data = open(path, 'rb').read()
    assert len(data) == 292, len(data)
    d = struct.unpack_from('<f', data, 0)[0]
    qs = list(struct.unpack_from('<256b', data, 4))
    bsums = list(struct.unpack_from('<16h', data, 260))
    return data, d, qs, bsums


def f32_stats(a, b):
    assert len(a) == len(b)
    diffs = [abs(x - y) for x, y in zip(a, b)]
    max_abs = max(diffs)
    max_ref = max(abs(y) for y in b)
    max_blood = max(abs(x) for x in a)
    rel_over_max = max_abs / max_ref if max_ref else 0.0
    nz = [(x, y) for x, y in zip(a, b) if abs(y) > 1e-12]
    max_elem_rel = max((abs(x - y) / abs(y) for x, y in nz), default=0.0)
    idx = max(range(len(diffs)), key=diffs.__getitem__)
    return {
        'max_abs': max_abs,
        'rel_over_max': rel_over_max,
        'max_elem_rel': max_elem_rel,
        'max_ref': max_ref,
        'max_blood': max_blood,
        'idx': idx,
        'blood_at_idx': a[idx],
        'llama_at_idx': b[idx],
    }


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    bdir, ldir = sys.argv[1], sys.argv[2]
    xdir = sys.argv[3] if len(sys.argv) > 3 else None
    tok = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    bf = os.path.join(bdir, 't%d' % tok, 'l1_ffn_hc_gate_in.bin')
    bq = os.path.join(bdir, 't%d' % tok, 'l1_ffn_hc_gate_q8k.bin')
    lf = os.path.join(ldir, 'llama_l1_ffn_hc_gate_t%d_f32.bin' % tok)
    lq = os.path.join(ldir, 'llama_l1_ffn_hc_gate_t%d_q8.bin' % tok)

    bv = load_f32(bf)
    lv = load_f32(lf)
    st = f32_stats(bv, lv)
    print('token %d block 1 ffn_hc_gate f32 input' % tok)
    print('  blood len=%d llama len=%d' % (len(bv), len(lv)))
    print('  max_abs_err=%.9g rel_err_maxabs=%.9g max_elem_rel=%.9g' %
          (st['max_abs'], st['rel_over_max'], st['max_elem_rel']))
    print('  max_refabs=%.9g max_bloodabs=%.9g worst_idx=%d blood=%.9g llama=%.9g' %
          (st['max_ref'], st['max_blood'], st['idx'], st['blood_at_idx'], st['llama_at_idx']))

    if xdir:
        for p in sorted(glob.glob(os.path.join(xdir, 't%d_*_hc_lo-1.bin' % tok))):
            mv = load_f32(p)
            sm = f32_stats(mv, lv)
            print('  manifest %s vs llama q8 input: max_abs=%.9g' %
                  (os.path.basename(p), sm['max_abs']))

    bb, bd, bqs, bbs = load_q8(bq)
    lb, ld, lqs, lbs = load_q8(lq)
    print('q8_K block (block size 256)')
    print('  blood_d=%.9g llama_d=%.9g diff=%.9g' % (bd, ld, abs(bd - ld)))
    print('  d bytes equal=%s blood=%s llama=%s' % (bb[:4] == lb[:4], bb[:4].hex(), lb[:4].hex()))
    qdiff = [i for i, (x, y) in enumerate(zip(bqs, lqs)) if x != y]
    bsdiff = [i for i, (x, y) in enumerate(zip(bbs, lbs)) if x != y]
    byte_diff = [i for i, (x, y) in enumerate(zip(bb, lb)) if x != y]
    print('  total differing bytes=%d / %d' % (len(byte_diff), len(bb)))
    print('  qs differing values=%d / 256, bsums differing=%d / 16' % (len(qdiff), len(bsdiff)))
    if qdiff:
        md = max(abs(bqs[i] - lqs[i]) for i in qdiff)
        print('  qs max value diff=%d' % md)
        print('  qs differing indices (blood vs llama):')
        print('   ' + ' '.join('%d:%d/%d' % (i, bqs[i], lqs[i]) for i in qdiff))
    if bsdiff:
        print('  bsums differing (index:blood/llama): ' +
              ' '.join('%d:%d/%d' % (i, bbs[i], lbs[i]) for i in bsdiff))
    if byte_diff:
        print('  differing byte offsets:', ' '.join('%d:%02x/%02x' % (i, bb[i], lb[i]) for i in byte_diff))
    return 0


if __name__ == '__main__':
    sys.exit(main())
