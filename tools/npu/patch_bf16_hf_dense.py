#!/usr/bin/env python3
"""Patch original HF BF16 dense weights into the BF16 reference GGUF.

Experts, router gates, embedding table and MTP stay as in the BF16 file.
Usage: patch_bf16_hf_dense.py HF_DIR GGUF TSV [--validate] [--blocks 0,1,3]
"""
import argparse
import array
import json
import math
import os
import struct
import sys

NUM_K_HEADS = 16
NUM_V_PER_K = 2
HEAD_K_DIM = 128
HEAD_V_DIM = 128
ORDER = [k * NUM_V_PER_K + j for j in range(NUM_V_PER_K) for k in range(NUM_K_HEADS)]


def hf_file(hf_dir, name):
    return os.path.join(hf_dir, name.replace(".", "_") + ".bin")


def read_hf(hf_dir, name):
    return open(hf_file(hf_dir, name), "rb").read()


def reorder_blocks(buf, head_dim, elem_size):
    """Apply _reorder_v_heads row/column block order to a flat byte buffer."""
    bs = head_dim * elem_size
    out = bytearray()
    for b in ORDER:
        out += buf[b * bs:(b + 1) * bs]
    return bytes(out)


def reorder_rows(data, n_rows, row_bytes, head_dim, elem_size):
    """Reorder blocks of head_dim rows in a row-major matrix."""
    block_bytes = head_dim * row_bytes
    out = bytearray()
    for b in ORDER:
        out += data[b * block_bytes:(b + 1) * block_bytes]
    assert len(out) == n_rows * row_bytes, (len(out), n_rows, row_bytes)
    return bytes(out)


def reorder_cols(data, n_rows, row_bytes, head_dim, elem_size):
    """Reorder blocks of head_dim columns inside each row."""
    block_bytes = head_dim * elem_size
    out = bytearray()
    for r in range(n_rows):
        row = data[r * row_bytes:(r + 1) * row_bytes]
        for b in ORDER:
            out += row[b * block_bytes:(b + 1) * block_bytes]
    assert len(out) == n_rows * row_bytes
    return bytes(out)


def bf16_to_f32_array(data, add=0.0, transform=None):
    arr = array.array("H")
    arr.frombytes(data)
    out = bytearray(len(arr) * 4)
    off = 0
    pack = struct.pack_into
    unpack = struct.unpack_from
    for u in arr:
        v = unpack("<f", struct.pack("<I", u << 16))[0] + add
        if transform is not None:
            v = transform(v)
        pack("<f", out, off, v)
        off += 4
    return bytes(out)


def f32_sample(data, start=0, stride=1):
    arr = array.array("f")
    arr.frombytes(data[:len(data) - len(data) % 4])
    return arr[::stride].tolist()


def bf16_sample(data, start=0, stride=1):
    arr = array.array("H")
    arr.frombytes(data[:len(data) - len(data) % 2])
    out = []
    for u in arr[::stride]:
        out.append(struct.unpack("<f", struct.pack("<I", u << 16))[0])
    return out


def rel_l2(a, b):
    num = sum((x - y) ** 2 for x, y in zip(a, b))
    den = sum(x * x for x in a) or 1e-30
    return math.sqrt(num / den)


def build_entries(hf_dir, tsv, blocks_filter=None):
    gguf = {}
    for line in open(tsv):
        name, typ, dims, rel, abs_off = line.rstrip("\n").split("\t")
        gguf[name] = (int(typ), json.loads(dims), int(abs_off))
    entries = []

    def add(gguf_name, kind, hf_names, **kw):
        if gguf_name not in gguf:
            raise KeyError("missing GGUF tensor " + gguf_name)
        for hn in hf_names:
            p = hf_file(hf_dir, hn)
            if not os.path.exists(p):
                raise FileNotFoundError(p)
        typ, dims, offset = gguf[gguf_name]
        entries.append(dict(gguf=gguf_name, type=typ, dims=dims, offset=offset,
                            kind=kind, hf=hf_names, **kw))

    P = "model.language_model.layers.%d."
    H = "model.language_model.hyper_connection_mixer."
    for b in range(40):
        if blocks_filter is not None and b not in blocks_filter:
            continue
        p = P % b
        linear = ("blk.%d.attn_qkv_gate.weight" % b) in gguf
        # HC (always)
        add("blk.%d.hc_attn_down_inject.weight" % b, "concat_bf16",
            [p + "attn_hyper_connection.input_mix_weight_down.weight",
             p + "attn_hyper_connection.block_inject_weight.weight"])
        add("blk.%d.hc_attn_up.weight" % b, "direct_bf16",
            [p + "attn_hyper_connection.input_mix_weight_up.weight"])
        add("blk.%d.hc_attn_norm.weight" % b, "norm_f32",
            [p + "attn_hyper_connection.hc_norm.weight"], add1=True)
        add("blk.%d.hc_ffn_down_inject.weight" % b, "concat_bf16",
            [p + "mlp_hyper_connection.input_mix_weight_down.weight",
             p + "mlp_hyper_connection.block_inject_weight.weight"])
        add("blk.%d.hc_ffn_up.weight" % b, "direct_bf16",
            [p + "mlp_hyper_connection.input_mix_weight_up.weight"])
        add("blk.%d.hc_ffn_norm.weight" % b, "norm_f32",
            [p + "mlp_hyper_connection.hc_norm.weight"], add1=True)
        # shared FFN
        add("blk.%d.ffn_gate_shexp.weight" % b, "direct_bf16",
            [p + "mlp.shared_expert.gate_proj.weight"])
        add("blk.%d.ffn_up_shexp.weight" % b, "direct_bf16",
            [p + "mlp.shared_expert.up_proj.weight"])
        add("blk.%d.ffn_down_shexp.weight" % b, "direct_bf16",
            [p + "mlp.shared_expert.down_proj.weight"])
        add("blk.%d.ffn_gate_inp_shexp.weight" % b, "norm_f32",
            [p + "mlp.shared_expert_gate.weight"], add1=False)
        if linear:
            add("blk.%d.attn_qkv_gate.weight" % b, "qkv_gate",
                [p + "linear_attn.in_proj_qkv.weight",
                 p + "linear_attn.in_proj_z.weight"])
            add("blk.%d.ssm_out.weight" % b, "ssm_out",
                [p + "linear_attn.out_proj.weight"])
            add("blk.%d.ssm_beta_alpha.weight" % b, "beta_alpha",
                [p + "linear_attn.in_proj_b.weight",
                 p + "linear_attn.in_proj_a.weight"])
            add("blk.%d.ssm_a" % b, "ssm_a",
                [p + "linear_attn.A_log"])
            add("blk.%d.ssm_dt.bias" % b, "ssm_dt",
                [p + "linear_attn.dt_bias"])
            add("blk.%d.ssm_conv1d.weight" % b, "ssm_conv",
                [p + "linear_attn.conv1d.weight"])
            add("blk.%d.ssm_norm.weight" % b, "norm_f32",
                [p + "linear_attn.norm.weight"], add1=False)
        else:
            add("blk.%d.attn_q.weight" % b, "direct_bf16",
                [p + "self_attn.q_proj.weight"])
            add("blk.%d.attn_k.weight" % b, "direct_bf16",
                [p + "self_attn.k_proj.weight"])
            add("blk.%d.attn_v.weight" % b, "direct_bf16",
                [p + "self_attn.v_proj.weight"])
            add("blk.%d.attn_output.weight" % b, "direct_bf16",
                [p + "self_attn.o_proj.weight"])
            add("blk.%d.attn_q_norm.weight" % b, "norm_f32",
                [p + "self_attn.q_norm.weight"], add1=True)
            add("blk.%d.attn_k_norm.weight" % b, "norm_f32",
                [p + "self_attn.k_norm.weight"], add1=True)
            add("blk.%d.indexer.q_proj.weight" % b, "indexer_split",
                [p + "self_attn.indexer.index_qk_proj.weight"], part="q")
            add("blk.%d.indexer.k_proj.weight" % b, "indexer_split",
                [p + "self_attn.indexer.index_qk_proj.weight"], part="k")
            add("blk.%d.indexer.q_norm.weight" % b, "norm_f32",
                [p + "self_attn.indexer.q_layernorm.weight"], add1=True)
            add("blk.%d.indexer.k_norm.weight" % b, "norm_f32",
                [p + "self_attn.indexer.k_layernorm.weight"], add1=True)
        if b == 1:
            add("blk.1.ple_key.weight", "direct_bf16", [p + "ple.key_proj.weight"])
            add("blk.1.ple_value.weight", "direct_bf16", [p + "ple.value_proj.weight"])
            add("blk.1.ple_norm_key.weight", "norm_f32", [p + "ple.norm_key.weight"], add1=True)
            add("blk.1.ple_norm_query.weight", "norm_f32", [p + "ple.norm_query.weight"], add1=True)
            add("blk.1.ple_norm_conv.weight", "norm_f32", [p + "ple.norm_conv.weight"], add1=True)
            add("blk.1.ple_conv1d.weight", "direct_bf16", [p + "ple.conv1d.weight"])
    add("output_hc_down.weight", "direct_bf16", [H + "input_mix_weight_down.weight"])
    add("output_hc_up.weight", "direct_bf16", [H + "input_mix_weight_up.weight"])
    add("output_hc_norm.weight", "norm_f32", [H + "hc_norm.weight"], add1=True)
    add("output.weight", "direct_bf16", ["lm_head.weight"])
    return entries, gguf


def transform_entry(hf_dir, e, full=True, sample_limit=None):
    kind = e["kind"]
    if kind == "direct_bf16":
        if not full and sample_limit:
            data = read_hf(hf_dir, e["hf"][0])[:sample_limit]
        else:
            data = read_hf(hf_dir, e["hf"][0])
        return data
    if kind == "concat_bf16":
        parts = []
        for n in e["hf"]:
            d = read_hf(hf_dir, n)
            if not full and sample_limit:
                d = d[:sample_limit]
            parts.append(d)
        return b"".join(parts)
    if kind == "norm_f32":
        data = read_hf(hf_dir, e["hf"][0])
        return bf16_to_f32_array(data, add=1.0 if e.get("add1") else 0.0)
    if kind == "indexer_split":
        data = read_hf(hf_dir, e["hf"][0])
        row = 2048 * 2
        n_q = 512
        if e["part"] == "q":
            return data[:n_q * row]
        return data[n_q * row:]
    if kind == "qkv_gate":
        qkv = read_hf(hf_dir, e["hf"][0])
        z = read_hf(hf_dir, e["hf"][1])
        row = 2048 * 2
        q = qkv[:2048 * row]
        k = qkv[2048 * row:4096 * row]
        v = qkv[4096 * row:]
        v = reorder_rows(v, 4096, row, HEAD_V_DIM, 2)
        z = reorder_rows(z, 4096, row, HEAD_V_DIM, 2)
        return q + k + v + z
    if kind == "ssm_out":
        data = read_hf(hf_dir, e["hf"][0])
        return reorder_cols(data, 2048, 4096 * 2, HEAD_V_DIM, 2)
    if kind == "beta_alpha":
        b = read_hf(hf_dir, e["hf"][0])
        a = read_hf(hf_dir, e["hf"][1])
        row = 2048 * 2
        b = reorder_rows(b, 32, row, 1, 2)
        a = reorder_rows(a, 32, row, 1, 2)
        return b + a
    if kind == "ssm_a":
        data = read_hf(hf_dir, e["hf"][0])
        # reorder the 32 elements, then apply -exp
        arr = array.array("H")
        arr.frombytes(data)
        vals = [struct.unpack("<f", struct.pack("<I", arr[i] << 16))[0] for i in
                [k * NUM_V_PER_K + j for j in range(NUM_V_PER_K) for k in range(NUM_K_HEADS)]]
        return b"".join(struct.pack("<f", -math.exp(v)) for v in vals)
    if kind == "ssm_dt":
        data = read_hf(hf_dir, e["hf"][0])
        arr = array.array("H")
        arr.frombytes(data)
        vals = [struct.unpack("<f", struct.pack("<I", arr[i] << 16))[0] for i in
                [k * NUM_V_PER_K + j for j in range(NUM_V_PER_K) for k in range(NUM_K_HEADS)]]
        return b"".join(struct.pack("<f", v) for v in vals)
    if kind == "ssm_conv":
        data = read_hf(hf_dir, e["hf"][0])
        # HF [8192,1,4] -> channels 8192, kernel 4, same raw layout
        rows = 8192
        kern = 4
        row_bytes = kern * 2
        # convert all to f32 first (row-major channel x kernel)
        f32 = bf16_to_f32_array(data)
        row_f32 = kern * 4
        qk = 4096 * row_f32
        qk_part = f32[:qk]
        v_part = f32[qk:]
        v_part = reorder_rows(v_part, 4096, row_f32, HEAD_V_DIM, 4)
        return qk_part + v_part
    raise ValueError(kind)


def validate(hf_dir, tsv, gguf_path, blocks_filter):
    entries, gguf = build_entries(hf_dir, tsv, blocks_filter)
    f = open(gguf_path, "rb")
    print("validating %d entries" % len(entries), flush=True)
    for e in entries:
        typ = e["type"]
        if e["kind"] == "direct_bf16" and e["gguf"] in ("output.weight",):
            # sample first 2 MB of the 1 GB matrix
            new = transform_entry(hf_dir, e, full=False, sample_limit=2 * 1024 * 1024)
            f.seek(e["offset"])
            old = f.read(len(new))
        else:
            new = transform_entry(hf_dir, e)
            expected = 1
            for d in e["dims"]:
                expected *= d
            expected *= 2 if typ == 30 else 4
            if len(new) != expected:
                print("LEN MISMATCH", e["gguf"], len(new), expected)
                continue
            f.seek(e["offset"])
            old = f.read(len(new))
        if len(old) != len(new):
            print("LEN MISMATCH", e["gguf"], len(old), len(new))
            continue
        if typ == 30:
            stride = max(1, len(new) // 2 // 4096)
            a = bf16_sample(new, stride=stride)
            b = bf16_sample(old, stride=stride)
        else:
            stride = max(1, len(new) // 4 // 4096)
            a = f32_sample(new, stride=stride)
            b = f32_sample(old, stride=stride)
        r = rel_l2(a, b)
        if e["gguf"] in ("output.weight",) or r > 0.2 or e["gguf"].startswith(("blk.0.", "blk.1.", "blk.3.")):
            print("%-38s type=%2d rel_l2=%.5f n=%d" % (e["gguf"], typ, r, len(a)), flush=True)
    f.close()


def patch(hf_dir, tsv, gguf_path, blocks_filter):
    entries, gguf = build_entries(hf_dir, tsv, blocks_filter)
    print("patching %d tensors" % len(entries), flush=True)
    f = open(gguf_path, "r+b")
    done = 0
    total = 0
    for e in entries:
        if e["kind"] == "direct_bf16" and e["gguf"] in ("output.weight",):
            # stream 1 GB copy
            src = open(hf_file(hf_dir, e["hf"][0]), "rb")
            f.seek(e["offset"])
            while True:
                chunk = src.read(16 * 1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
            src.close()
            total += os.path.getsize(hf_file(hf_dir, e["hf"][0]))
        else:
            data = transform_entry(hf_dir, e)
            expected = 1
            for d in e["dims"]:
                expected *= d
            expected *= 2 if e["type"] == 30 else 4
            if len(data) != expected:
                raise RuntimeError("size mismatch %s: %d != %d" % (e["gguf"], len(data), expected))
            f.seek(e["offset"])
            f.write(data)
            done += len(data)
            total += len(data)
        if done // (500 * 1024 * 1024) != (done - len(data)) // (500 * 1024 * 1024):
            print("wrote %.2f/%.2f GB" % (done / 1e9, total / 1e9), flush=True)
    f.flush()
    os.fsync(f.fileno())
    f.close()
    print("PATCH OK", flush=True)


def check_router(hf_dir, tsv, gguf_path):
    # router gates are F32 in the reference; show whether HF matches them already
    f = open(gguf_path, "rb")
    for b in (0, 3, 39):
        name = "blk.%d.ffn_gate_inp.weight" % b
        off = None
        for line in open(tsv):
            n, typ, dims, rel, abs_off = line.rstrip("\n").split("\t")
            if n == name:
                off = int(abs_off)
                break
        old = f.read(0)  # noop
        f.seek(off)
        old = f.read(2048 * 256 * 4)
        hf = read_hf(hf_dir, "model.language_model.layers.%d.mlp.gate.weight" % b)
        new = bf16_to_f32_array(hf)
        a = f32_sample(new, stride=31)
        c = f32_sample(old, stride=31)
        print(name, "rel_l2", rel_l2(a, c))
    f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("gguf")
    ap.add_argument("tsv")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--patch", action="store_true")
    ap.add_argument("--router", action="store_true")
    ap.add_argument("--blocks", default="")
    args = ap.parse_args()
    blocks = set(int(x) for x in args.blocks.split(",") if x) if args.blocks else None
    if args.validate:
        validate(args.hf_dir, args.tsv, args.gguf, blocks)
    if args.router:
        check_router(args.hf_dir, args.tsv, args.gguf)
    if args.patch:
        patch(args.hf_dir, args.tsv, args.gguf, blocks)


if __name__ == "__main__":
    main()
