#!/usr/bin/env python3
"""Row-level IQ1_M dot check: Python exact dequant vs engine IQ1_M dot.

Builds the engine test from blood/tests/tiny_iq1m_row.c separately; this script
owns the row extraction, q8_K activation, masked group/half/full dots and the
llama.cpp dequant/vec_dot comparison.

Usage (on Fedora, model in /home/yoav/tiny_out):
  python3 bench/tiny_iq1m_rowcheck.py --model /home/yoav/tiny_out/tiny_qwen4_fedora.gguf \
      --layer 1 --row-index 0 --test-bin /tmp/tiny_iq1m_row
Real row:
  python3 bench/tiny_iq1m_rowcheck.py --row-file /tmp/real_iq1m_row.bin \
      --cols 2048 --label real --test-bin /tmp/tiny_iq1m_row
"""
import argparse
import ctypes
import math
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tiny_qwen4_f32check as fc  # noqa: E402

LLAMA_CPU = "/home/yoav/blood/llama-build/bin/libggml-cpu.so"
LLAMA_BASE = "/home/yoav/blood/llama-build/bin/libggml-base.so"


def nearest_int(fval):
    # Same magic-add rule as llama.cpp ggml-quants.c nearest_int().
    v = struct.unpack("<f", struct.pack("<f", fval + 12582912.0))[0]
    bits = struct.unpack("<I", struct.pack("<f", v))[0]
    return (bits & 0x007FFFFF) - 0x00400000


def activation(cols):
    return [math.sin(i * 0.071) + 0.4 * math.cos(i * 0.113) for i in range(cols)]


def quantize_q8_k(x):
    cols = len(x)
    nb = cols // 256
    qd = []
    q8 = bytearray(nb * 256)
    bs = []
    for b in range(nb):
        blk = x[b * 256:(b + 1) * 256]
        amax = 0.0
        maxv = 0.0
        for v in blk:
            ax = abs(v)
            if ax > amax:
                amax = ax
                maxv = v
        if amax == 0.0:
            qd.append(0.0)
            bs.extend([0] * 16)
            continue
        iscale = -127.0 / maxv
        d = 1.0 / iscale
        # C does the product in float32.
        isc = struct.unpack("<f", struct.pack("<f", iscale))[0]
        qvals = []
        for v in blk:
            vf = struct.unpack("<f", struct.pack("<f", v))[0]
            prod = struct.unpack("<f", struct.pack("<f", isc * vf))[0]
            qv = nearest_int(prod)
            if qv > 127:
                qv = 127
            qvals.append(qv)
        qd.append(d)
        q8[b * 256:(b + 1) * 256] = bytes((qv & 0xFF) for qv in qvals)
        for g in range(16):
            bs.append(sum(qvals[g * 16:(g + 1) * 16]))
    return qd, q8, bs


def mask_activation(qd, q8, bs, nb, keep):
    q8m = bytearray(len(q8))
    bsm = []
    for b in range(nb):
        vals = [0] * 256
        for i in keep:
            vals[i] = struct.unpack_from("<b", q8, b * 256 + i)[0]
        q8m[b * 256:(b + 1) * 256] = bytes((v & 0xFF) for v in vals)
        for g in range(16):
            bsm.append(sum(vals[g * 16:(g + 1) * 16]))
    return q8m, bsm


def python_dot(ty, row, q8, qd, cols):
    nb = cols // 256
    bpb = fc.BLOCK_BYTES[ty][1]
    total = 0.0
    for b in range(nb):
        w = fc.dequant_row(ty, row, b * bpb, 256)
        s = 0
        for j in range(256):
            qv = struct.unpack_from("<b", q8, b * 256 + j)[0]
            s += w[j] * qv
        total += s * qd[b]
    return total


def engine_formula_dot(ty, row, q8, qd, bs, cols):
    """Reproduce the present engine IQ1_M formula (total 32-element bsum)."""
    nb = cols // 256
    total = 0.0
    for b in range(nb):
        blk = b * 56
        sc = struct.unpack_from("<4H", row, blk + 48)
        sbits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000)
        d = fc.f16(struct.pack("<H", sbits), 0)
        bsum = 0.0
        for ib in range(8):
            s16 = sc[ib // 2]
            sh = 6 * (ib % 2)
            dl1 = d * (2 * ((s16 >> sh) & 7) + 1)
            dl2 = d * (2 * ((s16 >> (sh + 3)) & 7) + 1)
            qh0 = row[blk + 32 + 2 * ib]
            qh1 = row[blk + 33 + 2 * ib]
            idx = [row[blk + 4 * ib] | ((qh0 << 8) & 0x700),
                   row[blk + 4 * ib + 1] | ((qh0 << 4) & 0x700),
                   row[blk + 4 * ib + 2] | ((qh1 << 8) & 0x700),
                   row[blk + 4 * ib + 3] | ((qh1 << 4) & 0x700)]
            delta = [1 if not (qh0 & 0x08) else -1,
                     1 if not (qh0 & 0x80) else -1,
                     1 if not (qh1 & 0x08) else -1,
                     1 if not (qh1 & 0x80) else -1]
            off = b * 256 + ib * 32
            bsv = bs[b * 16 + 2 * ib] + bs[b * 16 + 2 * ib + 1]
            for l in range(4):
                dl = dl1 if l < 2 else dl2
                g = fc.GRID1S[idx[l]]
                lsum = 0
                for j in range(8):
                    qv = struct.unpack_from("<b", q8, off + l * 8 + j)[0]
                    lsum += qv * g[j]
                bsum += dl * (lsum + delta[l] * 0.125 * bsv)
        total += bsum * qd[b]
    return total


def run_engine(test_bin, cols, row, qd, q8, bs):
    nb = len(qd)
    buf = bytearray()
    buf += struct.pack("<3Q", cols, len(row), nb)
    buf += row
    buf += struct.pack("<%df" % nb, *qd)
    buf += q8
    buf += struct.pack("<%dh" % len(bs), *bs)
    fd, path = tempfile.mkstemp(prefix="iq1m_row_", suffix=".bin")
    with os.fdopen(fd, "wb") as f:
        f.write(buf)
    try:
        p = subprocess.run([test_bin, path], capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError("engine test failed: %s" % p.stderr)
        out = {}
        for line in p.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                out[k] = float(v)
        return out["engine_row"], out["engine_dot4"]
    finally:
        os.unlink(path)


_llama = None


def llama_vec_dot(row, cols, row_bytes, qd, q8, bs):
    global _llama
    if _llama is None:
        try:
            lb = ctypes.CDLL(LLAMA_BASE, mode=ctypes.RTLD_GLOBAL)
            lc = ctypes.CDLL(LLAMA_CPU, mode=ctypes.RTLD_GLOBAL)
            try:
                lc.ggml_cpu_init()
            except AttributeError:
                pass
            fn = getattr(lc, "ggml_vec_dot_iq1_m_q8_K_generic", None)
            if fn is None:
                fn = lc.ggml_vec_dot_iq1_m_q8_K
            fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_float),
                           ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                           ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            _llama = fn
        except Exception as e:
            print("llama vec_dot unavailable: %s" % e)
            _llama = False
    if not _llama:
        return None
    nb = cols // 256
    yblk = bytearray()
    for b in range(nb):
        yblk += struct.pack("<f", qd[b])
        yblk += bytes(q8[b * 256:(b + 1) * 256])
        yblk += struct.pack("<16h", *bs[b * 16:(b + 1) * 16])
    rx = ctypes.create_string_buffer(row, row_bytes)
    ry = ctypes.create_string_buffer(bytes(yblk), len(yblk))
    out = ctypes.c_float(0.0)
    _llama(cols, ctypes.byref(out), 0, rx, 0, ry, 0, 1)
    return out.value


def llama_dequant_row(row, cols):
    try:
        lb = ctypes.CDLL(LLAMA_BASE, mode=ctypes.RTLD_GLOBAL)
        lc = ctypes.CDLL(LLAMA_CPU, mode=ctypes.RTLD_GLOBAL)
        fn = lc.dequantize_row_iq1_m
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
        out = (ctypes.c_float * cols)()
        buf = ctypes.create_string_buffer(row, len(row))
        fn(buf, out, cols)
        return list(out)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--row-index", type=int, default=0)
    ap.add_argument("--row-file", default="")
    ap.add_argument("--cols", type=int, default=2048)
    ap.add_argument("--test-bin", required=True)
    ap.add_argument("--label", default="tiny")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    grids_candidates = [
        os.path.join(here, "..", "blood", "src", "qwen4_grids.inc"),
        os.path.join(here, "..", "src", "qwen4_grids.inc"),
    ]
    grids_path = next((p for p in grids_candidates if os.path.exists(p)), grids_candidates[0])
    fc.GRID1S, fc.GRID2XXS, fc.GRID2XS, fc.SIGNS = fc.load_grids(grids_path)
    if a.row_file:
        row = open(a.row_file, "rb").read()
        cols = a.cols
        ty = fc.T_IQ1_M
        layer = -1
    else:
        g = fc.GGUF(a.model)
        layer = a.layer
        name = "blk.%d.ffn_gate_exps.weight" % layer
        t = g.tensors[name]
        cols = t["dims"][0]
        rows = t["dims"][1]
        ty = t["type"]
        if ty != fc.T_IQ1_M:
            sys.exit("layer %d gate type %d is not IQ1_M" % (layer, ty))
        bpb = fc.BLOCK_BYTES[ty][1]
        rb = (cols // 256) * bpb
        data = g.read_tensor(name)
        row = data[a.row_index * rb:(a.row_index + 1) * rb]
    nb = cols // 256
    exp_rb = nb * fc.BLOCK_BYTES[ty][1]
    if len(row) != exp_rb:
        sys.exit("row bytes %d != expected %d" % (len(row), exp_rb))

    # Check 2 evidence: Python dequant vs llama.cpp dequant for this row.
    pyr = fc.dequant_row(ty, row, 0, cols)
    llr = llama_dequant_row(row, cols)
    if llr is not None:
        num = sum((x - y) ** 2 for x, y in zip(pyr, llr))
        den = sum(y * y for y in llr)
        ma = max(abs(x - y) for x, y in zip(pyr, llr))
        print("%s dequant: python_vs_llama max_abs=%.9g rel_l2=%.9g (cols=%d layer=%d row=%d)" %
              (a.label, ma, math.sqrt(num / den) if den else float("inf"), cols, layer, a.row_index))

    x = activation(cols)
    qd, q8, bs = quantize_q8_k(x)
    cases = [
        ("half16", range(0, 16)),
        ("group32", range(0, 32)),
        ("full", range(0, 256)),
    ]
    print("%s cols=%d blocks=%d test_bin=%s" % (a.label, cols, nb, a.test_bin))
    print("%-8s %16s %16s %12s %16s %12s %16s" %
          ("case", "python", "engine_row", "rel_err", "engine_dot4", "rel_dot4", "llama_vec_dot"))
    for name, keep in cases:
        q8m, bsm = mask_activation(qd, q8, bs, nb, keep)
        py = python_dot(ty, row, q8m, qd, cols)
        eng, eng4 = run_engine(a.test_bin, cols, row, qd, q8m, bsm)
        wf = engine_formula_dot(ty, row, q8m, qd, bsm, cols)
        ll = llama_vec_dot(row, cols, len(row), qd, q8m, bsm)
        rel = abs(eng - py) / max(abs(py), 1e-30)
        rel4 = abs(eng4 - py) / max(abs(py), 1e-30)
        wrel = abs(eng - wf) / max(abs(eng), 1e-30)
        if ll is None:
            lls = "n/a"
            llrel = "n/a"
        else:
            lls = "%.9g" % ll
            llrel = "%.3e" % (abs(ll - py) / max(abs(py), 1e-30))
        print("%-8s %16.9g %16.9g %12.3e %16.9g %12.3e %s (llama rel %s) model_rel %.2e" %
              (name, py, eng, rel, eng4, rel4, lls, llrel, wrel))


if __name__ == "__main__":
    main()
