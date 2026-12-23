#!/usr/bin/env python3
"""Tiny MoE dress-rehearsal: two layers, four experts, top-2 routing.

Expert gate/up/down weights are real IQ1_S 50-byte blocks (one block per row,
using the first 32 columns; the rest is unused block padding) and real Q4_0
18-byte blocks made from the same dequantized float weights. Router, RMS norm
and output head stay f32 in both models, so routing is identical. Each routed
expert slice is read from a per-layer binary file with seek/read. A 128-token
prompt is run and 8 greedy tokens are compared.

Usage: python3 tiny_moe_iq1s.py [SEED]
"""
import math
import os
import random
import re
import struct
import sys
import tempfile

H = 32
E = 4
TOP = 2
LAYERS = 2
VOCAB = 32
PROMPT_LEN = 128
N_GEN = 8
IQ1S_DELTA = 0.125


def load_grid():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = open(os.path.join(root, "src", "iq1s_grid.blood"), "r", encoding="utf-8").read()
    vals = [int(x, 16) for x in re.findall(r"0x([0-9a-fA-F]{16})u64", text)]
    assert len(vals) == 2048, len(vals)
    grid = []
    for g in vals:
        row = []
        for j in range(8):
            b = (g >> (8 * j)) & 0xFF
            row.append(b - 256 if b & 0x80 else b)
        grid.append(row)
    return grid


GRID = load_grid()


def f16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def make_iq1s_block(rng):
    """Random valid IQ1_S block: returns (bytes50, f32[256])."""
    d = f16(rng.uniform(0.10, 0.25))
    raw = bytearray(50)
    struct.pack_into("<e", raw, 0, d)
    qs = [rng.randrange(256) for _ in range(32)]
    raw[2:34] = bytes(qs)
    qh = []
    for ib in range(8):
        h = (rng.randrange(8) << 12) | (rng.randrange(2) << 15) | rng.randrange(4096)
        qh.append(h)
        raw[34 + 2 * ib] = h & 0xFF
        raw[35 + 2 * ib] = (h >> 8) & 0xFF
    out = dequant_iq1s_block(bytes(raw))
    return bytes(raw), out


def dequant_iq1s_block(b):
    d = struct.unpack_from("<e", b, 0)[0]
    out = []
    for ib in range(8):
        h = b[34 + 2 * ib] | (b[35 + 2 * ib] << 8)
        dl = d * (2 * ((h >> 12) & 7) + 1)
        delta = -IQ1S_DELTA if (h & 0x8000) else IQ1S_DELTA
        for l in range(4):
            idx = b[2 + ib * 4 + l] | (((h >> (3 * l)) & 7) << 8)
            g = GRID[idx]
            for j in range(8):
                out.append(dl * (g[j] + delta))
    return out


def quant_q4_0_block(x32):
    """llama.cpp Q4_0 block from 32 floats. Returns bytes18."""
    amax = 0.0
    mx = 0.0
    for v in x32:
        if abs(v) > amax:
            amax = abs(v)
            mx = v
    d = mx / -8.0 if mx != 0.0 else 0.0
    d16 = f16(d)
    raw = bytearray(18)
    struct.pack_into("<e", raw, 0, d16)
    idv = 1.0 / d16 if d16 != 0.0 else 0.0
    for j in range(16):
        xi0 = int(x32[j] * idv + 8.5)
        xi1 = int(x32[j + 16] * idv + 8.5)
        xi0 = 0 if xi0 < 0 else (15 if xi0 > 15 else xi0)
        xi1 = 0 if xi1 < 0 else (15 if xi1 > 15 else xi1)
        raw[2 + j] = xi0 | (xi1 << 4)
    return bytes(raw)


def dequant_q4_0_block(b):
    d = struct.unpack_from("<e", b, 0)[0]
    out = [0.0] * 32
    for j in range(16):
        q = b[2 + j]
        out[j] = d * ((q & 15) - 8)
        out[j + 16] = d * ((q >> 4) - 8)
    return out


def quant_matrix_iq1s(rows, cols, rng):
    """cols must be <= 32; each row is one IQ1_S block using first cols values."""
    assert cols == 32
    raw = bytearray()
    vals = []
    for _ in range(rows):
        b, v = make_iq1s_block(rng)
        raw += b
        vals.append(v[:cols])
    return bytes(raw), vals


def quant_matrix_q4_0(vals):
    raw = bytearray()
    out = []
    for row in vals:
        b = quant_q4_0_block(row)
        raw += b
        out.append(dequant_q4_0_block(b))
    return bytes(raw), out


def matvec(w, rows, cols, x):
    return [sum(w[r][c] * x[c] for c in range(cols)) for r in range(rows)]


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 12345
    rng = random.Random(seed)
    router = [[[rng.uniform(-0.8, 0.8) for _ in range(H)] for _ in range(E)] for _ in range(LAYERS)]
    norms = [[1.0 + rng.uniform(-0.1, 0.1) for _ in range(H)] for _ in range(LAYERS)]
    head = [[rng.uniform(-0.5, 0.5) for _ in range(H)] for _ in range(VOCAB)]

    # Important: both modes must use the SAME underlying float weights.
    # Rebuild deterministically: first make float expert weights, then encode both.
    rng = random.Random(seed)
    router = [[[rng.uniform(-0.8, 0.8) for _ in range(H)] for _ in range(E)] for _ in range(LAYERS)]
    norms = [[1.0 + rng.uniform(-0.1, 0.1) for _ in range(H)] for _ in range(LAYERS)]
    head = [[rng.uniform(-0.5, 0.5) for _ in range(H)] for _ in range(VOCAB)]
    iq1s_files = []
    q40_files = []
    for il in range(LAYERS):
        biq = bytearray()
        bq4 = bytearray()
        for _e in range(E):
            for _mat in range(3):
                rows = []
                for _r in range(H):
                    raw, vals = make_iq1s_block(rng)
                    rows.append((raw, vals[:H]))
                for raw, _ in rows:
                    biq += raw
                # Q4_0 from the IQ1_S dequantized float rows
                for _raw, vals in rows:
                    bq4 += quant_q4_0_block(vals)
        iq1s_files.append(bytes(biq))
        q40_files.append(bytes(bq4))
    models = {"iq1s": iq1s_files, "q4_0": q40_files}
    sizes = {"iq1s": sum(len(x) for x in iq1s_files), "q4_0": sum(len(x) for x in q40_files)}

    expert_bytes = {"iq1s": H * 3 * 50, "q4_0": H * 3 * 18}
    td = tempfile.TemporaryDirectory()
    fhs = {}
    for mode in ("iq1s", "q4_0"):
        for il in range(LAYERS):
            path = os.path.join(td.name, f"{mode}_l{il}.bin")
            with open(path, "wb") as f:
                f.write(models[mode][il])
            fhs[(mode, il)] = open(path, "rb")

    def load_expert(mode, il, e):
        off = e * expert_bytes[mode]
        fh = fhs[(mode, il)]
        fh.seek(off)
        raw = fh.read(expert_bytes[mode])
        if mode == "iq1s":
            blocks = [raw[r * 50:(r + 1) * 50] for r in range(H * 3)]
            mats = []
            for m in range(3):
                mat = [dequant_iq1s_block(blocks[m * H + r])[:H] for r in range(H)]
                mats.append(mat)
            return mats
        blocks = [raw[r * 18:(r + 1) * 18] for r in range(H * 3)]
        mats = []
        for m in range(3):
            mats.append([dequant_q4_0_block(blocks[m * H + r]) for r in range(H)])
        return mats

    def run(mode):
        tokens = [(i * 7 + 3) % VOCAB for i in range(PROMPT_LEN)]
        gen = []
        for step in range(N_GEN):
            seq = tokens if step == 0 else [tokens[-1]]
            x = [0.0] * H
            for t in seq:
                x = [float((t + 1) % 7) / 7.0 - 0.3 + 0.05 * math.sin(t * 0.7 + i) for i in range(H)]
                for il in range(LAYERS):
                    rms = math.sqrt(sum(v * v for v in x) / H + 1e-5)
                    xn = [x[i] / rms * norms[il][i] for i in range(H)]
                    scores = matvec(router[il], E, H, xn)
                    order = sorted(range(E), key=lambda e: scores[e], reverse=True)[:TOP]
                    mx = scores[order[0]]
                    evs = [math.exp(scores[e] - mx) for e in order]
                    ss = sum(evs)
                    ws = [v / ss for v in evs]
                    for e, w in zip(order, ws):
                        g, u, d = load_expert(mode, il, e)
                        gh = matvec(g, H, H, xn)
                        uh = matvec(u, H, H, xn)
                        h = [max(gh[i], 0.0) * uh[i] for i in range(H)]
                        dh = matvec(d, H, H, h)
                        for i in range(H):
                            x[i] += w * dh[i] * 0.05
            logits = matvec(head, VOCAB, H, x)
            nxt = max(range(VOCAB), key=lambda i: logits[i])
            gen.append(nxt)
            tokens.append(nxt)
        return gen

    g1 = run("iq1s")
    g2 = run("q4_0")
    print(f"tiny MoE: layers={LAYERS} experts={E} top_k={TOP} hidden={H} vocab={VOCAB} prompt={PROMPT_LEN} seed={seed}")
    print(f"expert bytes per layer: IQ1_S={len(iq1s_files[0])} Q4_0={len(q40_files[0])}")
    print("IQ1_S first tokens:", ",".join(map(str, g1)))
    print("Q4_0  first tokens:", ",".join(map(str, g2)))
    print("same:", g1 == g2)
    for fh in fhs.values():
        fh.close()
    td.cleanup()


def make_iq1s_block_from_values(row, rng):
    raise RuntimeError("unused")


if __name__ == "__main__":
    main()
