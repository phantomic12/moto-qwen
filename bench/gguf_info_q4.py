#!/usr/bin/env python3
"""Print GGUF metadata keys and tensor summary for a model file."""
import struct, sys, collections

TYPES = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",9:"Q8_1",
 10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",15:"Q8_K",16:"IQ2_XXS",17:"IQ2_XS",
 18:"IQ3_XXS",19:"IQ1_S",20:"IQ4_NL",21:"IQ3_S",22:"IQ2_S",23:"IQ4_XS",24:"I8",25:"I16",
 26:"I32",27:"I64",28:"F64",29:"IQ1_M",30:"BF16"}

def rd(f, fmt):
    n = struct.calcsize(fmt)
    b = f.read(n)
    if len(b) != n: raise EOFError
    return struct.unpack(fmt, b)

def rstr(f):
    (n,) = rd(f, '<Q')
    return f.read(n).decode('utf-8','replace')

def read_val(f, ty, skip_strings=False):
    if ty == 8:
        s = rstr(f)
        return s if not skip_strings else f"<str {len(s)}>"
    if ty == 9:
        ety, n = rd(f, '<IQ')
        if skip_strings and ety == 8:
            for _ in range(n): rstr(f)
            return f"<str array {n}>"
        vals = []
        for _ in range(n):
            vals.append(read_val(f, ety, skip_strings))
        return vals[:8] if len(vals) > 8 else vals
    fmts = {0:'<?',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',7:'<?',10:'<Q',11:'<q',12:'<d'}
    if ty in fmts: return rd(f, fmts[ty])[0]
    raise ValueError(f"bad kv type {ty}")

def main(path):
    with open(path, 'rb') as f:
        magic = f.read(4)
        assert magic == b'GGUF', magic
        ver, nt, nk = rd(f, '<IQQ')
        print('file', path, 'ver', ver, 'tensors', nt, 'kv', nk)
        meta = {}
        for _ in range(nk):
            k = rstr(f); (ty,) = rd(f, '<I')
            v = read_val(f, ty, skip_strings=True)
            meta[k] = v
            if any(x in k for x in ('qwen4exp','block_count','expert','embedding_length','context_length','alignment','file_type','quantization_version','architecture','name')):
                print('META', k, '=', v)
        rows = []
        counts = collections.Counter(); bytes_by = collections.Counter()
        BPS = {0:4,1:2,2:18,3:20,6:22,7:24,8:34,9:36,10:84,11:110,12:144,13:176,14:210,16:66,17:74,18:98,19:50,20:18,21:110,22:82,23:136,24:1,25:2,26:4,27:8,28:8,29:56,30:2}
        # block element counts for types
        BES = {2:32,3:32,6:32,7:32,8:32,9:32,10:256,11:256,12:256,13:256,14:256,16:256,17:256,18:256,19:256,20:32,21:256,22:256,23:256,29:256}
        names = []
        for _ in range(nt):
            name = rstr(f)
            (nd,) = rd(f, '<I')
            dims = rd(f, '<' + 'Q'*nd)
            (et,) = rd(f, '<I')
            (off,) = rd(f, '<Q')
            ne = 1
            for d in dims: ne *= d
            if et in BPS:
                es = BES.get(et, 1)
                nbytes = (ne + es - 1)//es * BPS[et] if et in BES else ne * BPS[et]
            else:
                nbytes = 0
            counts[TYPES.get(et, et)] += 1
            bytes_by[TYPES.get(et, et)] += nbytes
            names.append((name, et, dims, off, nbytes))
        print('TYPE COUNTS', dict(counts))
        print('TYPE BYTES', {k: round(v/1e9,3) for k,v in bytes_by.items()})
        exps = [r for r in names if any(s in r[0] for s in ('_exps','exps.','engram','ple_','mtp','nextn'))]
        print('special tensors', len(exps), 'bytes', round(sum(r[4] for r in exps)/1e9,3))
        shown = collections.Counter()
        for r in names:
            nm = r[0]
            key = ('exps' if 'exps' in nm else ('engram' if 'engram' in nm else ('ple' if 'ple' in nm else ('mtp' if ('mtp' in nm or 'blk.40' in nm) else 'dense'))))
            shown[key] += 1
            if shown[key] <= 6:
                print('T', key, r[0], TYPES.get(r[1], r[1]), r[2], 'bytes', r[4])
        # print all expert tensor names (first 10) and all non-expert names
        exnames = [r[0] for r in names if 'exps' in r[0]]
        print('EXPERT TENSOR COUNT', len(exnames))
        for nm in exnames[:15]: print('  EX', nm)
        non = [r for r in names if 'exps' not in r[0]]
        print('NON-EXPERT TENSOR COUNT', len(non))
        print('last 10 tensors:', [r[0] for r in names[-10:]])
        print('has blk.40:', any('blk.40' in r[0] for r in names))

if __name__ == '__main__':
    main(sys.argv[1])
