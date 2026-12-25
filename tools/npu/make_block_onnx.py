#!/usr/bin/env python3
"""Build a blockwise-W4 ONNX graph for the Qwen4 output head.

Each row of output.weight is split into K-blocks of block_size values. Each
block is a separate [1, block_size] x [block_size, rows] MatMul weight tensor;
the QNN converter's per-row quantization then gives one scale per block. The
block products are added and returned as f32 logits.
"""
import argparse
import numpy as np

from make_onnx import dequant_q4k_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--abs-offset", type=int, required=True)
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--cols", type=int, default=2048)
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cols % args.block_size:
        raise SystemExit("block size must divide cols")
    rb = (args.cols // 256) * 144
    with open(args.shard, "rb") as f:
        f.seek(args.abs_offset)
        raw = f.read(args.rows * rb)
    if len(raw) != args.rows * rb:
        raise SystemExit("short read")
    w = dequant_q4k_rows(raw, args.rows, args.cols)
    nb = args.cols // args.block_size

    import onnx
    from onnx import TensorProto, helper, numpy_helper
    ty = TensorProto.FLOAT
    inp = helper.make_tensor_value_info("x", ty, [1, args.cols])
    outp = helper.make_tensor_value_info("y", ty, [1, args.rows])
    inits = []
    nodes = []
    split_sizes = numpy_helper.from_array(np.array([args.block_size] * nb, dtype=np.int64), "split_sizes")
    inits.append(split_sizes)
    xnames = [f"xb{i}" for i in range(nb)]
    nodes.append(helper.make_node("Split", ["x", "split_sizes"], xnames, axis=1, name="split_k"))
    pnames = []
    for i in range(nb):
        k0 = i * args.block_size
        wt = np.ascontiguousarray(w[:, k0:k0 + args.block_size].T)  # [block, rows]
        wten = helper.make_tensor(f"W{i}", ty, [args.block_size, args.rows], wt.tobytes(), raw=True)
        inits.append(wten)
        pn = f"p{i}"
        nodes.append(helper.make_node("MatMul", [xnames[i], f"W{i}"], [pn], name=f"matmul{i}"))
        pnames.append(pn)
    acc = pnames[0]
    for i in range(1, nb):
        out = "y" if i == nb - 1 else f"s{i}"
        nodes.append(helper.make_node("Add", [acc, pnames[i]], [out], name=f"add{i}"))
        acc = out
    graph = helper.make_graph(nodes, "qnn_block", [inp], [outp], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)],
                              producer_name="blood-npu")
    onnx.save(model, args.out)
    print(f"wrote {args.out} rows={args.rows} cols={args.cols} block={args.block_size} blocks={nb}")


if __name__ == "__main__":
    main()
