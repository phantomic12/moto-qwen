#!/usr/bin/env python3
"""Build a llama-quantize --tensor-type-file for the C1 mixed repack.
All tensors keep their current type; the 120 routed expert tensors of
blocks 0-39 are set to IQ4_XS. MTP (blk.40) and non-experts are untouched.
"""
import re, struct, sys

TYPES = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",9:"Q8_1",
 10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",15:"Q8_K",16:"IQ2_XXS",17:"IQ2_XS",
 18:"IQ3_XXS",19:"IQ1_S",20:"IQ4_NL",21:"IQ3_S",22:"IQ2_S",23:"IQ4_XS",24:"I8",25:"I16",
 26:"I32",27:"I64",28:"F64",29:"IQ1_M",30:"BF16"}

def rd(f, fmt):
    n = struct.calcsize(fmt); b = f.read(n)
    if len(b) != n: raise EOFError
    return struct.unpack(fmt, b)

def rstr(f):
    (n,) = rd(f, '<Q'); return f.read(n).decode('utf-8','replace')

def skip_val(f, ty):
    if ty == 8:
        rstr(f)
    elif ty == 9:
        ety, n = rd(f, '<IQ')
        if ety == 8:
            for _ in range(n): rstr(f)
        elif ety in (0,1,7): f.read(n)
        elif ety in (2,3): f.read(2*n)
        elif ety in (4,5,6): f.read(4*n)
        elif ety in (10,11,12): f.read(8*n)
        else: raise ValueError(ety)
    elif ty in (0,1,7): f.read(1)
    elif ty in (2,3): f.read(2)
    elif ty in (4,5,6): f.read(4)
    elif ty in (10,11,12): f.read(8)
    else: raise ValueError(ty)

def main(src, out):
    names = []
    with open(src, 'rb') as f:
        assert f.read(4) == b'GGUF'
        ver, nt, nk = rd(f, '<IQQ')
        for _ in range(nk):
            rstr(f); (ty,) = rd(f, '<I'); skip_val(f, ty)
        for _ in range(nt):
            name = rstr(f); (nd,) = rd(f, '<I')
            rd(f, '<' + 'Q'*nd)
            (et,) = rd(f, '<I'); rd(f, '<Q')
            names.append((name, et))
    kept = 0; target = 0
    with open(out, 'w', encoding='utf-8', newline='\n') as w:
        for name, et in names:
            m = re.match(r'^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$', name)
            if m and 0 <= int(m.group(1)) <= 39:
                w.write(f'^{re.escape(name)}$=IQ4_XS\n')
                target += 1
            else:
                tn = TYPES.get(et)
                if tn is None: raise ValueError((name, et))
                w.write(f'^{re.escape(name)}$={tn}\n')
                kept += 1
    print('wrote', out, 'tensors', len(names), 'target IQ4_XS', target, 'kept', kept)

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
