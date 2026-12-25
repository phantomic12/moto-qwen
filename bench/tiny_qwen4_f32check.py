#!/usr/bin/env python3
"""f32 reference check for one tiny Qwen4 MoE block.

The tiny runner writes the activation, routing ids/weights and quantized output
for one block (B=1) via:
    tiny_qwen4 MODEL --check-block LAYER OUT.bin
This script dequantizes the tiny block's expert weights independently to f32
(using the llama.cpp IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS block layouts and the
grid tables in blood/src/qwen4_grids.inc), computes the f32 matmuls and compares
the resulting output vector with the quantized-kernel output.

Usage:
  python3 bench/tiny_qwen4_f32check.py --model bench/out/tiny_qwen4.gguf \
      --runner ../blood/bin/tiny_qwen4 --layer 0
  python3 bench/tiny_qwen4_f32check.py --model ... --dump /tmp/block0.bin
"""
import argparse
import math
import os
import re
import struct
import subprocess
import sys
import tempfile

T_F32 = 0
T_IQ2_XXS = 16
T_IQ2_XS = 17
T_IQ1_S = 19
T_IQ1_M = 29

BLOCK_BYTES = {
    T_F32: (1, 4),
    T_IQ1_S: (256, 50),
    T_IQ1_M: (256, 56),
    T_IQ2_XXS: (256, 66),
    T_IQ2_XS: (256, 74),
}
OTHER_BLOCKS = {1: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176),
                20: (32, 18), 30: (1, 2)}


def load_grids(inc_path):
    text = open(inc_path, "r", encoding="utf-8", errors="replace").read()

    def parse_u64(name):
        m = re.search(r"static const uint64_t %s\[\d+\]\s*=\s*\{(.*?)\};" % name, text, re.S)
        if not m:
            raise RuntimeError("grid %s not found in %s" % (name, inc_path))
        vals = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m.group(1))]
        return [struct.unpack("<8b", struct.pack("<Q", v)) for v in vals]

    grid1s = parse_u64("Q4_IQ1S_GRID")
    grid2xxs = parse_u64("Q4_IQ2XXS_GRID")
    grid2xs = parse_u64("Q4_IQ2XS_GRID")
    m = re.search(r"static const int8_t Q4_SIGN8\[128\]\[8\]\s*=\s*\{(.*?)\};", text, re.S)
    if not m:
        raise RuntimeError("Q4_SIGN8 not found in %s" % inc_path)
    signs = []
    for row in re.findall(r"\{([^{}]*)\}", m.group(1)):
        vals = [int(x) for x in re.findall(r"-?\d+", row)]
        signs.append(tuple(vals))
    if len(signs) != 128 or any(len(s) != 8 for s in signs):
        raise RuntimeError("bad Q4_SIGN8 parse: %d rows" % len(signs))
    return grid1s, grid2xxs, grid2xs, signs


class GGUF:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        self.alignment = 32
        self.meta = {}
        self.tensors = {}
        self._parse()

    def _rstr(self):
        n, = struct.unpack("<Q", self.f.read(8))
        return self.f.read(n)

    def _skip(self, ty):
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if ty == 8:
            self._rstr()
        elif ty in sz:
            self.f.seek(sz[ty], 1)
        elif ty == 9:
            et, n = struct.unpack("<IQ", self.f.read(12))
            if et == 8:
                for _ in range(n):
                    self._rstr()
            else:
                self.f.seek(sz[et] * n, 1)
        else:
            raise RuntimeError("bad GGUF type %d" % ty)

    def _parse(self):
        magic = self.f.read(4)
        if magic != b"GGUF":
            raise RuntimeError("not GGUF")
        ver, nt, nkv = struct.unpack("<IQQ", self.f.read(20))
        if ver not in (2, 3):
            raise RuntimeError("bad GGUF version")
        for _ in range(nkv):
            k = self._rstr().decode("utf-8", "replace")
            ty, = struct.unpack("<I", self.f.read(4))
            if ty == 8:
                v = self._rstr().decode("utf-8", "replace")
            elif ty == 4:
                v, = struct.unpack("<I", self.f.read(4))
            elif ty == 6:
                v, = struct.unpack("<f", self.f.read(4))
            else:
                self._skip(ty)
                v = None
            if k == "general.alignment" and isinstance(v, int):
                self.alignment = v
            if k in ("qwen4exp.block_count", "qwen4exp.expert_count",
                     "qwen4exp.expert_used_count", "qwen4exp.embedding_length"):
                self.meta[k] = v
        for _ in range(nt):
            name = self._rstr().decode("utf-8")
            nd, = struct.unpack("<I", self.f.read(4))
            dims = struct.unpack("<%dQ" % nd, self.f.read(8 * nd))
            ty, rel = struct.unpack("<IQ", self.f.read(12))
            if ty in BLOCK_BYTES:
                epb, bpb = BLOCK_BYTES[ty]
            else:
                epb, bpb = OTHER_BLOCKS[ty]
            elems = 1
            for d in dims:
                elems *= d
            self.tensors[name] = dict(type=ty, dims=dims, rel=rel, bytes=(elems // epb) * bpb)
        pos = self.f.tell()
        data_off = (pos + self.alignment - 1) // self.alignment * self.alignment
        for t in self.tensors.values():
            t["off"] = data_off + t["rel"]
        self.file_size = os.path.getsize(self.path)

    def read(self, name, off, size):
        t = self.tensors[name]
        self.f.seek(t["off"] + off)
        b = self.f.read(size)
        if len(b) != size:
            raise RuntimeError("short read %s" % name)
        return b

    def read_tensor(self, name):
        t = self.tensors[name]
        return self.read(name, 0, t["bytes"])


def f16(data, off):
    return struct.unpack_from("<e", data, off)[0]


def dequant_row(ty, data, off, cols):
    """Return f32 list for one row (cols elements) starting at data[off]."""
    out = [0.0] * cols
    if ty == T_IQ1_S:
        blocks = cols // 256
        qs_off = off + 2
        qh_off = off + 34
        oi = 0
        for bi in range(blocks):
            d = f16(data, off + bi * 50)
            for ib in range(8):
                qh = struct.unpack_from("<H", data, qh_off + bi * 50 + 2 * ib)[0]
                dl = d * (2 * ((qh >> 12) & 7) + 1)
                delta = 0.125 if (qh & 0x8000) == 0 else -0.125
                for l in range(4):
                    idx = data[qs_off + bi * 50 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8)
                    g = GRID1S[idx]
                    for j in range(8):
                        out[oi] = dl * (g[j] + delta)
                        oi += 1
        return out
    if ty == T_IQ1_M:
        blocks = cols // 256
        oi = 0
        for bi in range(blocks):
            b = off + bi * 56
            sc = struct.unpack_from("<4H", data, b + 48)
            sbits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000)
            d = f16(struct.pack("<H", sbits), 0)
            for ib in range(8):
                s16 = sc[ib // 2]
                sh = 6 * (ib % 2)
                dl1 = d * (2 * ((s16 >> sh) & 7) + 1)
                dl2 = d * (2 * ((s16 >> (sh + 3)) & 7) + 1)
                qh0 = data[b + 32 + 2 * ib]
                qh1 = data[b + 33 + 2 * ib]
                idx0 = data[b + 4 * ib] | ((qh0 << 8) & 0x700)
                idx1 = data[b + 4 * ib + 1] | ((qh0 << 4) & 0x700)
                idx2 = data[b + 4 * ib + 2] | ((qh1 << 8) & 0x700)
                idx3 = data[b + 4 * ib + 3] | ((qh1 << 4) & 0x700)
                delta0 = 0.125 if not (qh0 & 0x08) else -0.125
                delta1 = 0.125 if not (qh0 & 0x80) else -0.125
                delta2 = 0.125 if not (qh1 & 0x08) else -0.125
                delta3 = 0.125 if not (qh1 & 0x80) else -0.125
                for l, (idx, delta) in enumerate(((idx0, delta0), (idx1, delta1),
                                                  (idx2, delta2), (idx3, delta3))):
                    dl = dl1 if l < 2 else dl2
                    g = GRID1S[idx]
                    for j in range(8):
                        out[oi] = dl * (g[j] + delta)
                        oi += 1
        return out
    if ty == T_IQ2_XXS:
        blocks = cols // 256
        oi = 0
        for bi in range(blocks):
            b = off + bi * 66
            d = f16(data, b)
            for ib in range(8):
                qo = b + 2 + 8 * ib
                a0, a1 = struct.unpack_from("<II", data, qo)
                db = d * (0.5 + (a1 >> 28)) * 0.25
                for l in range(4):
                    idx = (a0 >> (8 * l)) & 0xFF
                    sg = SIGNS[(a1 >> (7 * l)) & 127]
                    g = GRID2XXS[idx]
                    for j in range(8):
                        out[oi] = db * g[j] * sg[j]
                        oi += 1
        return out
    if ty == T_IQ2_XS:
        blocks = cols // 256
        oi = 0
        for bi in range(blocks):
            b = off + bi * 74
            d = f16(data, b)
            for ib in range(8):
                sc = data[b + 66 + ib]
                db = [d * (0.5 + (sc & 0x0F)) * 0.25, d * (0.5 + (sc >> 4)) * 0.25]
                for l in range(4):
                    qv, = struct.unpack_from("<H", data, b + 2 + 2 * (4 * ib + l))
                    g = GRID2XS[qv & 511]
                    sg = SIGNS[qv >> 9]
                    dbl = db[l // 2]
                    for j in range(8):
                        out[oi] = dbl * g[j] * sg[j]
                        oi += 1
        return out
    raise RuntimeError("unsupported dequant type %d" % ty)


def matvec(gguf, name, x):
    t = gguf.tensors[name]
    ty = t["type"]
    cols = t["dims"][0]
    rows = t["dims"][1]
    if ty == T_F32:
        data = gguf.read_tensor(name)
        vals = struct.unpack("<%df" % (cols * rows), data)
        y = []
        for r in range(rows):
            base = r * cols
            s = 0.0
            for i in range(cols):
                s += vals[base + i] * x[i]
            y.append(s)
        return y
    if ty not in BLOCK_BYTES:
        raise RuntimeError("matvec type %d unsupported for %s" % (ty, name))
    epb, bpb = BLOCK_BYTES[ty]
    if epb != 256:
        raise RuntimeError("matvec expects 256-block quant type, got %d" % ty)
    rb = (cols // 256) * bpb
    data = gguf.read_tensor(name)
    y = []
    for r in range(rows):
        row = dequant_row(ty, data, r * rb, cols)
        s = 0.0
        for i in range(cols):
            s += row[i] * x[i]
        y.append(s)
    return y


def load_dump(path):
    with open(path, "rb") as f:
        hdr = f.read(24)
        if len(hdr) != 24:
            raise RuntimeError("short check dump")
        B, K, hidden = struct.unpack("<3Q", hdr)
        x = list(struct.unpack("<%df" % (B * hidden), f.read(4 * B * hidden)))
        ids = list(struct.unpack("<%dI" % (B * K), f.read(4 * B * K)))
        wn = list(struct.unpack("<%df" % (B * K), f.read(4 * B * K)))
        out = list(struct.unpack("<%df" % (B * hidden), f.read(4 * B * hidden)))
    return B, K, hidden, x, ids, wn, out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--runner", default="")
    ap.add_argument("--dump", default="")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--max-rel-l2", type=float, default=0.02)
    a = ap.parse_args()
    if not a.dump:
        if not a.runner:
            sys.exit("need --runner or --dump")
        fd, a.dump = tempfile.mkstemp(prefix="tiny_q4_block%d_" % a.layer, suffix=".bin")
        os.close(fd)
        cmd = [a.runner, a.model, "--check-block", str(a.layer), a.dump]
        print("run:", " ".join(cmd))
        p = subprocess.run(cmd, capture_output=True, text=True)
        sys.stderr.write(p.stderr)
        if p.returncode != 0:
            sys.exit(p.returncode)
    gguf = GGUF(a.model)
    grids_candidates = [
        os.path.join(here, "..", "blood", "src", "qwen4_grids.inc"),
        os.path.join(here, "..", "src", "qwen4_grids.inc"),
    ]
    grids_path = next((p for p in grids_candidates if os.path.exists(p)), grids_candidates[0])
    global GRID1S, GRID2XXS, GRID2XS, SIGNS
    GRID1S, GRID2XXS, GRID2XS, SIGNS = load_grids(grids_path)
    B, K, hidden, x, ids, wn, out = load_dump(a.dump)
    if B != 1 or hidden != 2048:
        sys.exit("check dump must be B=1 hidden=2048")
    x = x[:2048]
    # Independent f32 routing on the dumped activation.
    router_name = "blk.%d.ffn_gate_inp.weight" % a.layer
    logits = matvec(gguf, router_name, x)
    probs = [math.exp(v - max(logits)) for v in logits]
    psum = sum(probs)
    probs = [v / psum for v in probs]
    ref_ids = sorted(range(len(probs)), key=lambda e: -probs[e])[:K]
    ref_ids = [ref_ids[0], ref_ids[1]] if K == 2 else ref_ids
    # The runner selects best-first, so compare as sets/order-insensitively.
    if set(ref_ids) != set(ids[:K]):
        print("routing mismatch: ref=%s runner=%s" % (ref_ids, ids[:K]))
        sys.exit(1)
    wsum = sum(probs[e] for e in ref_ids)
    wclamp = max(wsum, 6.103515625e-5)
    ref_w = [probs[e] / wclamp for e in ids[:K]]
    print("layer %d routing: ids=%s ref_ids=%s weights_runner=%s weights_ref=%s" %
          (a.layer, ids[:K], ref_ids, ["%.5f" % v for v in wn[:K]], ["%.5f" % v for v in ref_w]))
    pair = [(T_IQ1_S, T_IQ2_XXS), (T_IQ1_M, T_IQ2_XXS),
            (T_IQ2_XXS, T_IQ2_XS), (T_IQ1_S, T_IQ2_XXS)][a.layer % 4]
    gate_name = "blk.%d.ffn_gate_exps.weight" % a.layer
    up_name = "blk.%d.ffn_up_exps.weight" % a.layer
    down_name = "blk.%d.ffn_down_exps.weight" % a.layer
    gate_ty = gguf.tensors[gate_name]["type"]
    down_ty = gguf.tensors[down_name]["type"]
    exp_elems = 512 * 2048
    gate_epb, gate_bpb = BLOCK_BYTES[gate_ty]
    down_epb, down_bpb = BLOCK_BYTES[down_ty]
    gate_expert_bytes = (exp_elems // gate_epb) * gate_bpb
    down_expert_bytes = (exp_elems // down_epb) * down_bpb
    gate_data = gguf.read_tensor(gate_name)
    up_data = gguf.read_tensor(up_name)
    down_data = gguf.read_tensor(down_name)

    def expert_matvec(data, ty, e, xin, cols, rows, expert_bytes):
        bpb = BLOCK_BYTES[ty][1]
        rb = (cols // 256) * bpb
        base = e * expert_bytes
        y = [0.0] * rows
        for r in range(rows):
            row = dequant_row(ty, data, base + r * rb, cols)
            s = 0.0
            for i in range(cols):
                s += row[i] * xin[i]
            y[r] = s
        return y

    ref_out = [0.0] * 2048
    for k in range(K):
        e = ids[k]
        g = expert_matvec(gate_data, gate_ty, e, x, 2048, 512, gate_expert_bytes)
        u = expert_matvec(up_data, gate_ty, e, x, 2048, 512, gate_expert_bytes)
        hid = [(gv / (1.0 + math.exp(-gv))) * uv for gv, uv in zip(g, u)]
        d = expert_matvec(down_data, down_ty, e, hid, 512, 2048, down_expert_bytes)
        wk = wn[k]
        for i in range(2048):
            ref_out[i] += wk * d[i]

    num = 0.0
    den = 0.0
    ma = 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for a_, b_ in zip(out, ref_out):
        diff = a_ - b_
        num += diff * diff
        den += b_ * b_
        ma = max(ma, abs(diff))
        dot += a_ * b_
        na += a_ * a_
        nb += b_ * b_
    rel_l2 = math.sqrt(num / den) if den > 0 else float("inf")
    cos = dot / math.sqrt(na * nb) if na > 0 and nb > 0 else 0.0
    print("layer %d types gate/up=%d down=%d: rel_l2=%.6f max_abs=%.6f cosine=%.8f ref_norm=%.6f out_norm=%.6f" %
          (a.layer, gate_ty, down_ty, rel_l2, ma, cos, math.sqrt(nb), math.sqrt(na)))
    if rel_l2 > a.max_rel_l2:
        print("FAIL: rel_l2 %.6f > %.6f" % (rel_l2, a.max_rel_l2))
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
