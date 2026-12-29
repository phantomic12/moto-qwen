#!/usr/bin/env python3
"""Turn SPIR-V files into C uint32_t arrays."""
import sys

def emit(name, path, out):
    data = open(path, "rb").read()
    if len(data) % 4:
        raise SystemExit("SPIR-V size is not a multiple of 4: " + path)
    words = [int.from_bytes(data[i:i+4], "little") for i in range(0, len(data), 4)]
    out.write("static const uint32_t %s[] = {\n" % name)
    for i in range(0, len(words), 8):
        out.write("    " + ", ".join("0x%08xu" % w for w in words[i:i+8]) + ",\n")
    out.write("};\n")

if __name__ == "__main__":
    with open(sys.argv[1], "w") as f:
        f.write("#include <stdint.h>\n")
        emit("gemm_i8_spv", sys.argv[2], f)
        emit("gemm_f16_spv", sys.argv[3], f)
