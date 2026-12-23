#!/usr/bin/env python3
"""Print GGUF version, metadata keys and tensor quantization types."""
import struct, sys
from collections import Counter

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q5_0", 5: "Q5_1",
         6: "Q8_0", 7: "Q8_1", 8: "Q2_K", 9: "Q3_K", 10: "Q4_K", 11: "Q5_K",
         12: "Q6_K", 13: "Q8_K", 14: "IQ2_XXS", 15: "IQ2_XS", 16: "IQ3_XXS",
         17: "IQ1_S", 18: "IQ4_NL", 19: "IQ3_S", 20: "IQ2_S", 21: "IQ4_XS",
         22: "I8", 23: "I16", 24: "I32", 25: "I64", 26: "F64", 27: "IQ1_M",
         28: "BF16", 29: "TQ1_0", 30: "TQ2_0", 31: "IQ4_NL_4_4", 32: "MXFP4"}
SIZES = {0: 1, 1: 2, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 1, 9: 1, 10: 1,
         11: 1, 12: 1, 13: 1, 14: 1, 15: 1, 16: 1, 17: 1, 18: 1, 19: 1, 20: 1,
         21: 1, 22: 1, 23: 2, 24: 4, 25: 8, 26: 8, 27: 1, 28: 2, 29: 1, 30: 1,
         31: 1, 32: 1}


def rd(f, fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def rstr(f):
    n = rd(f, "<Q")
    return f.read(n).decode("utf-8", "replace")


def skip_value(f, t):
    if t == 8:
        return rstr(f)
    if t == 9:
        et = rd(f, "<I")
        n = rd(f, "<Q")
        for _ in range(n):
            skip_value(f, et)
        return
    simple = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
              6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}
    if t in simple:
        return struct.unpack(simple[t], f.read(struct.calcsize(simple[t])))[0]
    raise ValueError(f"bad type {t}")


def main():
    path = sys.argv[1]
    with open(path, "rb") as f:
        magic = f.read(4)
        ver = rd(f, "<I")
        nt = rd(f, "<Q")
        nkv = rd(f, "<Q")
        print(f"magic={magic} version={ver} tensors={nt} kv={nkv}")
        kv = {}
        for _ in range(nkv):
            k = rstr(f)
            t = rd(f, "<I")
            v = skip_value(f, t)
            if isinstance(v, list):
                v = f"list[{len(v)}]"
            kv[k] = v
        for k in sorted(kv):
            if any(s in k for s in ("quant", "expert", "block", "context",
                                    "general.architecture", "general.name",
                                    "bitnet", "file_type", "rope")):
                print(f"  KV {k} = {kv[k]}")
        types = Counter()
        names = {}
        for _ in range(nt):
            name = rstr(f)
            nd = rd(f, "<I")
            dims = [rd(f, "<Q") for _ in range(nd)]
            tt = rd(f, "<I")
            rd(f, "<Q")  # offset
            types[tt] += 1
            names.setdefault(tt, name)
        print("tensor types:")
        for tt, c in types.most_common():
            print(f"  type={tt} ({TYPES.get(tt, 'UNKNOWN')}) count={c} example={names[tt]}")


if __name__ == "__main__":
    main()
