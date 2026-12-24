#!/usr/bin/env python3
"""Dump non-expert (dense) tensor names, quant type, dims and offset from a GGUF."""
import struct, sys

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
         8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
         13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS",
         18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
         23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
         29: "IQ1_M", 30: "BF16"}


def rd(f, fmt):
    n = struct.calcsize(fmt)
    return struct.unpack(fmt, f.read(n))


def rstr(f):
    (n,) = rd(f, '<Q')
    return f.read(n).decode('utf-8', 'replace')


def skip_val(f, ty):
    if ty == 8:
        rstr(f)
    elif ty == 9:
        (ety,) = rd(f, '<I')
        (n,) = rd(f, '<Q')
        for _ in range(n):
            skip_val(f, ety)
    elif ty in (0, 1, 7):
        f.read(1)
    elif ty in (2, 3):
        f.read(2)
    elif ty in (4, 5, 6):
        f.read(4)
    elif ty in (10, 11, 12):
        f.read(8)
    else:
        raise ValueError(ty)


def main(path):
    with open(path, 'rb') as f:
        assert f.read(4) == b'GGUF'
        ver, nt, nk = rd(f, '<IQQ')
        data_off = None
        for _ in range(nk):
            k = rstr(f)
            (ty,) = rd(f, '<I')
            if k == 'general.alignment':
                (data_off,) = rd(f, '<I')
                data_off = ('alignment', data_off)
            elif k == 'tokenizer.ggml.tokens' or k == 'tokenizer.ggml.merges':
                skip_val(f, ty)
            else:
                skip_val(f, ty)
        print('file', path, 'ver', ver, 'tensors', nt, 'kv', nk)
        rows = []
        for _ in range(nt):
            name = rstr(f)
            (nd,) = rd(f, '<I')
            dims = rd(f, '<' + 'Q' * nd)
            (et,) = rd(f, '<I')
            (off,) = rd(f, '<Q')
            rows.append((name, et, dims, off))
        for name, et, dims, off in rows:
            if '_exps' in name or 'engram' in name or 'ple_' in name:
                continue
            print('%-44s %-8s dims=%-28s off=%d' % (name, TYPES.get(et, et), dims, off))


if __name__ == '__main__':
    main(sys.argv[1])
