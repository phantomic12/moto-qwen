#!/usr/bin/env python3
"""Write a tiny synthetic Qwen4 GGUF for kernel-math experiments.

The layout mirrors Qwen4-35B-A3B-UD-IQ1_S:
  * hidden 2048, expert FFN 512, shared expert FFN 512
  * 4 blocks: layers 0-2 recurrent, layer 3 full attention (interval 4)
  * 8 experts, top-2 (real: 256 experts, top-8)
  * expert type pairs cover every pair in the real model:
      layer 0: IQ1_S gate/up + IQ2_XXS down  (same as real layer 3)
      layer 1: IQ1_M gate/up + IQ2_XXS down  (real layers 24-31)
      layer 2: IQ2_XXS gate/up + IQ2_XS down (real layers 32-39)
      layer 3: IQ1_S gate/up + IQ2_XXS down  (full-attention block)
  * same dense tensor names, types, shapes and block layouts as the real model
  * no PLE tensors/metadata, no MTP block
  * small vocab (default 1024), token_embd IQ4_NL and output Q4_K

All weights are deterministic pseudo-random bytes. Quant block scale fields are
forced to finite small half-precision values; the remaining bytes (grid indices,
signs, quants) are random. This is NOT a coherent model.

Usage:
  python3 bench/mk_tiny_qwen4.py [OUT.gguf] [--vocab 1024] [--seed 1363426868]
"""
import argparse
import os
import random
import struct
import sys

# GGML tensor type ids (same ids as blood/src/model.blood and GGUF).
T_F32 = 0
T_F16 = 1
T_Q8_0 = 8
T_Q4_K = 12
T_Q5_K = 13
T_IQ2_XXS = 16
T_IQ2_XS = 17
T_IQ1_S = 19
T_IQ4_NL = 20
T_IQ1_M = 29
T_BF16 = 30

TYPE_INFO = {
    T_F32: (1, 4),
    T_F16: (1, 2),
    T_Q8_0: (32, 34),
    T_Q4_K: (256, 144),
    T_Q5_K: (256, 176),
    T_IQ2_XXS: (256, 66),
    T_IQ2_XS: (256, 74),
    T_IQ1_S: (256, 50),
    T_IQ4_NL: (32, 18),
    T_IQ1_M: (256, 56),
    T_BF16: (1, 2),
}

# GGUF metadata value types.
GGUF_U8, GGUF_I8, GGUF_U16, GGUF_I16 = 0, 1, 2, 3
GGUF_U32, GGUF_I32, GGUF_F32, GGUF_BOOL = 4, 5, 6, 7
GGUF_STR, GGUF_ARR, GGUF_U64, GGUF_I64, GGUF_F64 = 8, 9, 10, 11, 12

HIDDEN = 2048
EXPERT_FF = 512
SHARED_FF = 512
N_LAYERS = 4
N_EXPERTS = 8
N_EXPERT_USED = 2
FULL_ATTN_INTERVAL = 4
N_HEADS = 16
N_HEAD_KV = 2
KEY_LEN = 256
VAL_LEN = 256
ROPE_DIM = 64


def align(n, a=32):
    return (n + a - 1) // a * a


def pack_str(s):
    b = s.encode("utf-8") if isinstance(s, str) else s
    return struct.pack("<Q", len(b)) + b


def meta_scalar(key, ty, value):
    out = pack_str(key) + struct.pack("<I", ty)
    if ty == GGUF_U8:
        out += struct.pack("<B", value)
    elif ty == GGUF_I8:
        out += struct.pack("<b", value)
    elif ty == GGUF_U16:
        out += struct.pack("<H", value)
    elif ty == GGUF_I16:
        out += struct.pack("<h", value)
    elif ty == GGUF_U32:
        out += struct.pack("<I", value)
    elif ty == GGUF_I32:
        out += struct.pack("<i", value)
    elif ty == GGUF_F32:
        out += struct.pack("<f", value)
    elif ty == GGUF_BOOL:
        out += struct.pack("<?", bool(value))
    elif ty == GGUF_U64:
        out += struct.pack("<Q", value)
    elif ty == GGUF_I64:
        out += struct.pack("<q", value)
    elif ty == GGUF_F64:
        out += struct.pack("<d", value)
    else:
        raise ValueError("bad scalar type")
    return out


def meta_str(key, value):
    return pack_str(key) + struct.pack("<I", GGUF_STR) + pack_str(value)


def meta_arr(key, elem_ty, values):
    out = pack_str(key) + struct.pack("<I", GGUF_ARR) + struct.pack("<IQ", elem_ty, len(values))
    for v in values:
        if elem_ty == GGUF_BOOL:
            out += struct.pack("<?", bool(v))
        elif elem_ty == GGUF_I32:
            out += struct.pack("<i", v)
        elif elem_ty == GGUF_U32:
            out += struct.pack("<I", v)
        elif elem_ty == GGUF_STR:
            out += pack_str(v)
        else:
            raise ValueError("bad array type")
    return out


# --- deterministic random quant blocks --------------------------------------
def finite_half_bits(rng, min_exp=9, max_exp=12):
    """Finite small positive f16: exponent in [min_exp, max_exp], random mantissa."""
    exp = rng.randrange(min_exp, max_exp + 1)
    return (exp << 10) | rng.randrange(1024)


def gen_f32(rng, n):
    vals = [rng.uniform(-0.02, 0.02) for _ in range(n)]
    return struct.pack("<%df" % n, *vals)


def gen_f16(rng, n):
    bits = [finite_half_bits(rng) for _ in range(n)]
    return struct.pack("<%dH" % n, *bits)


def gen_bf16(rng, n):
    # bf16: high 16 bits of f32. Keep sign 0 and exponent in 0x3b..0x3d.
    bits = [((0x3b + rng.randrange(3)) << 7) | rng.randrange(128) for _ in range(n)]
    return struct.pack("<%dH" % n, *bits)


def gen_blocks(rng, block_ty, n_blocks):
    epb, bpb = TYPE_INFO[block_ty]
    data = bytearray(rng.randbytes(n_blocks * bpb))
    if block_ty in (T_Q8_0, T_IQ4_NL):
        for off in range(0, len(data), bpb):
            data[off:off + 2] = struct.pack("<H", finite_half_bits(rng))
    elif block_ty == T_Q4_K:
        for off in range(0, len(data), bpb):
            data[off:off + 2] = struct.pack("<H", finite_half_bits(rng))
            data[off + 2:off + 4] = struct.pack("<H", finite_half_bits(rng))
    elif block_ty == T_Q5_K:
        for off in range(0, len(data), bpb):
            data[off:off + 2] = struct.pack("<H", finite_half_bits(rng))
            data[off + 2:off + 4] = struct.pack("<H", finite_half_bits(rng))
    elif block_ty in (T_IQ1_S, T_IQ2_XXS, T_IQ2_XS):
        for off in range(0, len(data), bpb):
            data[off:off + 2] = struct.pack("<H", finite_half_bits(rng))
    elif block_ty == T_IQ1_M:
        # 32 qs + 16 qh + 8 scale bytes = 56. The packed f16 scale uses the high
        # nibble of each of the four little-endian u16 scale words.
        for off in range(0, len(data), bpb):
            sb = finite_half_bits(rng)
            sbytes = data[off + 48:off + 56]
            s = list(struct.unpack("<4H", sbytes))
            s[0] = (s[0] & 0x0FFF) | ((sb & 0x000F) << 12)
            s[1] = (s[1] & 0x0FFF) | (((sb >> 4) & 0x000F) << 12)
            s[2] = (s[2] & 0x0FFF) | (((sb >> 8) & 0x000F) << 12)
            s[3] = (s[3] & 0x0FFF) | (sb & 0xF000)
            data[off + 48:off + 56] = struct.pack("<4H", *s)
    return bytes(data)


def gen_tensor(rng, ty, dims):
    elems = 1
    for d in dims:
        elems *= d
    if ty == T_F32:
        return gen_f32(rng, elems)
    if ty == T_F16:
        return gen_f16(rng, elems)
    if ty == T_BF16:
        return gen_bf16(rng, elems)
    if ty not in TYPE_INFO:
        raise ValueError("unsupported type %d" % ty)
    epb, _bpb = TYPE_INFO[ty]
    if elems % epb != 0:
        raise ValueError("elements %d not divisible by block %d for type %d" % (elems, epb, ty))
    return gen_blocks(rng, ty, elems // epb)


def tensor_bytes(ty, dims):
    elems = 1
    for d in dims:
        elems *= d
    epb, bpb = TYPE_INFO[ty]
    if elems % epb != 0:
        raise ValueError("bad dims %r for type %d" % (dims, ty))
    return (elems // epb) * bpb


# --- model description -------------------------------------------------------
def build_tensors(vocab):
    """Return (name, type, dims) list. dims are GGUF ne[0..]: cols, rows, experts."""
    ts = []
    ts.append(("token_embd.weight", T_IQ4_NL, [HIDDEN, vocab]))
    ts.append(("output.weight", T_Q4_K, [HIDDEN, vocab]))
    ts.append(("output_hc_down.weight", T_Q8_0, [8192, 256]))
    ts.append(("output_hc_norm.weight", T_F32, [8192]))
    ts.append(("output_hc_up.weight", T_Q8_0, [256, 8192]))

    # Expert pair per layer, matching the real model's layer classes.
    pairs = [
        (T_IQ1_S, T_IQ2_XXS),   # layer 0, recurrent
        (T_IQ1_M, T_IQ2_XXS),   # layer 1, recurrent
        (T_IQ2_XXS, T_IQ2_XS),  # layer 2, recurrent
        (T_IQ1_S, T_IQ2_XXS),   # layer 3, full attention
    ]
    for il in range(N_LAYERS):
        pg, pd = pairs[il]
        p = "blk.%d." % il
        ts += [
            (p + "ffn_gate_inp.weight", T_F32, [HIDDEN, N_EXPERTS]),
            (p + "ffn_gate_inp_shexp.weight", T_F32, [HIDDEN]),
            (p + "ffn_gate_shexp.weight", T_Q5_K, [HIDDEN, SHARED_FF]),
            (p + "ffn_up_shexp.weight", T_Q5_K, [HIDDEN, SHARED_FF]),
            (p + "ffn_down_shexp.weight", T_Q5_K, [SHARED_FF, HIDDEN]),
            (p + "ffn_gate_exps.weight", pg, [HIDDEN, EXPERT_FF, N_EXPERTS]),
            (p + "ffn_up_exps.weight", pg, [HIDDEN, EXPERT_FF, N_EXPERTS]),
            (p + "ffn_down_exps.weight", pd, [EXPERT_FF, HIDDEN, N_EXPERTS]),
            (p + "hc_attn_down_inject.weight", T_Q8_0, [8192, 260]),
            (p + "hc_attn_norm.weight", T_F32, [8192]),
            (p + "hc_ffn_down_inject.weight", T_Q8_0, [8192, 260]),
            (p + "hc_ffn_norm.weight", T_F32, [8192]),
            (p + "hc_attn_up.weight", T_Q4_K, [256, 8192]),
            (p + "hc_ffn_up.weight", T_Q4_K, [256, 8192]),
        ]
        if il != N_LAYERS - 1:
            ts += [
                (p + "attn_qkv_gate.weight", T_Q4_K, [HIDDEN, 12288]),
                (p + "ssm_a", T_F32, [32]),
                (p + "ssm_beta_alpha.weight", T_Q8_0, [HIDDEN, 64]),
                (p + "ssm_conv1d.weight", T_F32, [4, 8192]),
                (p + "ssm_dt.bias", T_F32, [32]),
                (p + "ssm_norm.weight", T_F32, [128]),
                (p + "ssm_out.weight", T_Q4_K, [4096, HIDDEN]),
            ]
        else:
            ts += [
                (p + "attn_q.weight", T_Q5_K, [HIDDEN, 8192]),
                (p + "attn_k.weight", T_Q5_K, [HIDDEN, 512]),
                (p + "attn_v.weight", T_Q5_K, [HIDDEN, 512]),
                (p + "attn_output.weight", T_Q5_K, [4096, HIDDEN]),
                (p + "attn_q_norm.weight", T_F32, [256]),
                (p + "attn_k_norm.weight", T_F32, [256]),
                (p + "indexer.q_proj.weight", T_BF16, [HIDDEN, 512]),
                (p + "indexer.k_proj.weight", T_BF16, [HIDDEN, 128]),
                (p + "indexer.q_norm.weight", T_F32, [128]),
                (p + "indexer.k_norm.weight", T_F32, [128]),
            ]
    return ts


def build_metadata(vocab):
    out = bytearray()
    count = 0
    out += meta_str("general.architecture", "qwen4exp")
    out += meta_str("general.type", "model")
    out += meta_str("general.name", "Tiny-Qwen4-Synthetic")
    out += meta_scalar("general.quantization_version", GGUF_U32, 2)
    out += meta_scalar("general.alignment", GGUF_U32, 32)
    out += meta_scalar("qwen4exp.block_count", GGUF_U32, N_LAYERS)
    out += meta_scalar("qwen4exp.context_length", GGUF_U32, 4096)
    out += meta_scalar("qwen4exp.embedding_length", GGUF_U32, HIDDEN)
    out += meta_scalar("qwen4exp.attention.head_count", GGUF_U32, N_HEADS)
    out += meta_scalar("qwen4exp.attention.head_count_kv", GGUF_U32, N_HEAD_KV)
    out += meta_arr("qwen4exp.rope.dimension_sections", GGUF_I32, [11, 11, 10, 0])
    out += meta_scalar("qwen4exp.rope.freq_base", GGUF_F32, 10000000.0)
    out += meta_scalar("qwen4exp.attention.layer_norm_rms_epsilon", GGUF_F32, 1e-6)
    out += meta_scalar("qwen4exp.expert_count", GGUF_U32, N_EXPERTS)
    out += meta_scalar("qwen4exp.expert_used_count", GGUF_U32, N_EXPERT_USED)
    out += meta_scalar("qwen4exp.attention.key_length", GGUF_U32, KEY_LEN)
    out += meta_scalar("qwen4exp.attention.value_length", GGUF_U32, VAL_LEN)
    out += meta_scalar("qwen4exp.expert_feed_forward_length", GGUF_U32, EXPERT_FF)
    out += meta_scalar("qwen4exp.expert_shared_feed_forward_length", GGUF_U32, SHARED_FF)
    out += meta_scalar("qwen4exp.nextn_predict_layers", GGUF_U32, 0)
    out += meta_scalar("qwen4exp.ssm.conv_kernel", GGUF_U32, 4)
    out += meta_scalar("qwen4exp.ssm.state_size", GGUF_U32, 128)
    out += meta_scalar("qwen4exp.ssm.group_count", GGUF_U32, 16)
    out += meta_scalar("qwen4exp.ssm.time_step_rank", GGUF_U32, 32)
    out += meta_scalar("qwen4exp.ssm.inner_size", GGUF_U32, 4096)
    out += meta_arr("qwen4exp.attention.recurrent_layers", GGUF_BOOL,
                    [il != N_LAYERS - 1 for il in range(N_LAYERS)])
    out += meta_scalar("qwen4exp.full_attention_interval", GGUF_U32, FULL_ATTN_INTERVAL)
    out += meta_scalar("qwen4exp.rope.dimension_count", GGUF_U32, ROPE_DIM)
    out += meta_scalar("qwen4exp.hyper_connection.count", GGUF_U32, 4)
    out += meta_scalar("qwen4exp.hyper_connection.low_rank", GGUF_U32, 256)
    out += meta_scalar("qwen4exp.attention.indexer.head_count", GGUF_U32, 4)
    out += meta_scalar("qwen4exp.attention.indexer.key_length", GGUF_U32, 128)
    out += meta_scalar("qwen4exp.attention.indexer.top_k", GGUF_U32, 2048)
    out += meta_arr("qwen4exp.attention.compress_ratios", GGUF_I32,
                    [0 if il != N_LAYERS - 1 else FULL_ATTN_INTERVAL for il in range(N_LAYERS)])
    # No PLE metadata keys: PLE is skipped entirely.
    out += meta_str("tokenizer.ggml.model", "gpt2")
    out += meta_str("tokenizer.ggml.pre", "qwen4")
    toks = ["<unk>", "<s>", "</s>"] + ["t%d" % i for i in range(3, vocab)]
    out += meta_arr("tokenizer.ggml.tokens", GGUF_STR, toks)
    out += meta_arr("tokenizer.ggml.token_type", GGUF_U32, [1] * vocab)
    out += meta_arr("tokenizer.ggml.merges", GGUF_STR, [])
    out += meta_scalar("tokenizer.ggml.eos_token_id", GGUF_U32, 2)
    out += meta_scalar("tokenizer.ggml.padding_token_id", GGUF_U32, 0)
    out += meta_scalar("tokenizer.ggml.add_bos_token", GGUF_BOOL, False)
    out += meta_scalar("tokenizer.ggml.add_eos_token", GGUF_BOOL, False)
    out += meta_scalar("tokenizer.ggml.clean_spaces", GGUF_BOOL, False)
    return bytes(out), count_kv(bytes(out))


def count_kv(meta):
    """Count metadata entries in a serialized metadata blob."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def rstr(p):
        n, = struct.unpack_from("<Q", meta, p)
        return n, p + 8 + n

    def skip_val(ty, p):
        if ty == 8:
            _, p = rstr(p)
            return p
        if ty in sizes:
            return p + sizes[ty]
        if ty == 9:
            et, n = struct.unpack_from("<IQ", meta, p)
            p += 12
            if et == 8:
                for _ in range(n):
                    _, p = rstr(p)
                return p
            return p + sizes[et] * n
        raise ValueError("bad metadata type %d" % ty)

    pos = 0
    count = 0
    while pos < len(meta):
        _, pos = rstr(pos)  # key
        pos += 4  # value type
        ty, = struct.unpack_from("<I", meta, pos - 4)
        pos = skip_val(ty, pos)
        count += 1
    return count


def write_model(path, vocab, seed):
    rng = random.Random(seed)
    tensors = build_tensors(vocab)
    # Size check and offsets.
    infos = []
    cur = 0
    total_data = 0
    for name, ty, dims in tensors:
        size = tensor_bytes(ty, dims)
        cur = align(cur)
        infos.append((name, ty, dims, cur, size))
        cur += size
    total_data = cur

    meta, kv_count = build_metadata(vocab)
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), kv_count))
    header += meta
    for name, ty, dims, off, size in infos:
        header += pack_str(name)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", ty, off)
    data_off = align(len(header))
    file_size = data_off + total_data

    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(header)
        f.write(b"\0" * (data_off - len(header)))
        pos = data_off
        for name, ty, dims, off, size in infos:
            pad = (data_off + off) - pos
            if pad < 0:
                raise RuntimeError("overlap in tensor offsets")
            if pad:
                f.write(b"\0" * pad)
                pos += pad
            b = gen_tensor(rng, ty, dims)
            if len(b) != size:
                raise RuntimeError("tensor %s size mismatch" % name)
            f.write(b)
            pos += size
        if pos != file_size:
            raise RuntimeError("file size mismatch")
    os.replace(tmp, path)
    return file_size, len(tensors), infos


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="bench/out/tiny_qwen4.gguf")
    ap.add_argument("--vocab", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1363426868)
    a = ap.parse_args()
    if a.vocab < 4:
        sys.exit("vocab must be >= 4")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    # Simpler and exact KV count: build metadata once and count entries directly.
    size, nt, infos = write_model(a.out, a.vocab, a.seed)
    print("wrote %s" % a.out)
    print("size_bytes %d (%.2f MiB)" % (size, size / (1024.0 * 1024.0)))
    print("tensors %d vocab %d layers %d experts %d topk %d" % (nt, a.vocab, N_LAYERS, N_EXPERTS, N_EXPERT_USED))
    by_type = {}
    for name, ty, dims, off, sz in infos:
        by_type[ty] = by_type.get(ty, 0) + sz
    for ty in sorted(by_type):
        print("type_bytes type=%d bytes=%d" % (ty, by_type[ty]))
