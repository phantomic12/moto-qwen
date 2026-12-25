#!/usr/bin/env python3
"""Build a block-256 blockwise-W4 ONNX graph with an external weight file.

Q4_K superblocks are 256 values, so each K-block of 256 values is one superblock
per row. Weights are streamed one block at a time to an external raw file, which
keeps host memory low.
"""
import argparse
import os
import numpy as np


def dequant_superblock(raw_block: np.ndarray, rows: int) -> np.ndarray:
    b = raw_block.reshape(rows, 144)
    d = b[:, 0:2].copy().view('<f2').astype(np.float32)[:, 0]
    dmin = b[:, 2:4].copy().view('<f2').astype(np.float32)[:, 0]
    scales = b[:, 4:16].astype(np.int32)
    qs = b[:, 16:144]
    sc = np.empty((rows, 8), dtype=np.float32)
    mn = np.empty((rows, 8), dtype=np.float32)
    for j in range(8):
        if j < 4:
            sc[:, j] = scales[:, j] & 63
            mn[:, j] = scales[:, j + 4] & 63
        else:
            sc[:, j] = (scales[:, j + 4] & 0x0F) | ((scales[:, j - 4] >> 6) << 4)
            mn[:, j] = (scales[:, j + 4] >> 4) | ((scales[:, j] >> 6) << 4)
    vals = np.empty((rows, 8, 32), dtype=np.float32)
    for j in range(8):
        q = qs[:, 32 * (j // 2): 32 * (j // 2) + 32]
        vals[:, j, :] = ((q & 0x0F) if j % 2 == 0 else (q >> 4)).astype(np.float32)
    return (d[:, None, None] * sc[:, :, None] * vals - dmin[:, None, None] * mn[:, :, None]).reshape(rows, 256)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--abs-offset", type=int, required=True)
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--cols", type=int, default=2048)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cols % 256:
        raise SystemExit("cols must be a multiple of 256")
    nb = args.cols // 256
    rb = nb * 144
    with open(args.shard, "rb") as f:
        f.seek(args.abs_offset)
        raw = np.frombuffer(f.read(args.rows * rb), dtype=np.uint8).reshape(args.rows, nb, 144)

    weights_path = os.path.splitext(args.out)[0] + ".weights.bin"
    entries = []
    with open(weights_path, "wb") as wf:
        for i in range(nb):
            blk = raw[:, i, :]
            out = dequant_superblock(blk, args.rows)  # [rows, 256]
            wt = np.ascontiguousarray(out.T)  # [256, rows]
            offset = wf.tell()
            wf.write(wt.tobytes())
            entries.append((offset, wt.nbytes))
            del blk, out, wt
    del raw

    import onnx
    from onnx import TensorProto, helper, numpy_helper
    ty = TensorProto.FLOAT
    inp = helper.make_tensor_value_info("x", ty, [1, args.cols])
    outp = helper.make_tensor_value_info("y", ty, [1, args.rows])
    inits = [numpy_helper.from_array(np.array([256] * nb, dtype=np.int64), "split_sizes")]
    nodes = [helper.make_node("Split", ["x", "split_sizes"], [f"xb{i}" for i in range(nb)], axis=1, name="split_k")]
    pnames = []
    for i, (offset, length) in enumerate(entries):
        t = TensorProto()
        t.name = f"W{i}"
        t.data_type = ty
        t.dims.extend([256, args.rows])
        t.data_location = TensorProto.EXTERNAL
        e = t.external_data.add()
        e.key = "location"
        e.value = os.path.basename(weights_path)
        e = t.external_data.add()
        e.key = "offset"
        e.value = str(offset)
        e = t.external_data.add()
        e.key = "length"
        e.value = str(length)
        inits.append(t)
        pn = f"p{i}"
        nodes.append(helper.make_node("MatMul", [f"xb{i}", f"W{i}"], [pn], name=f"matmul{i}"))
        pnames.append(pn)
    acc = pnames[0]
    for i in range(1, nb):
        outn = "y" if i == nb - 1 else f"s{i}"
        nodes.append(helper.make_node("Add", [acc, pnames[i]], [outn], name=f"add{i}"))
        acc = outn
    graph = helper.make_graph(nodes, "qnn_block", [inp], [outp], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="blood-npu")
    onnx.save(model, args.out)
    print(f"wrote {args.out} + {weights_path} rows={args.rows} cols={args.cols} block=256 blocks={nb}")


if __name__ == "__main__":
    main()
