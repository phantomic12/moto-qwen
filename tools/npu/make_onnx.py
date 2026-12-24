#!/usr/bin/env python3
"""Build a float32 ONNX MatMul graph from Q4_K rows of output.weight.

Used for the QNN W4A16/W8A16 context-binary experiment. Weight rows are
dequantized from the GGUF Q4_K block format and transposed into the ONNX
MatMul B matrix shape [2048, rows].
"""
import argparse
import struct
import numpy as np


def fp16_from_u16(u: np.ndarray) -> np.ndarray:
    return u.view(np.float16).astype(np.float32)


def dequant_q4k_rows(raw: bytes, rows: int, cols: int) -> np.ndarray:
    blocks = cols // 256
    nb = rows * blocks
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 144)
    d = b[:, 0:2].copy().view('<f2').astype(np.float32)[:, 0]
    dmin = b[:, 2:4].copy().view('<f2').astype(np.float32)[:, 0]
    scales = b[:, 4:16].astype(np.int32)
    qs = b[:, 16:144]
    sc = np.empty((nb, 8), dtype=np.float32)
    mn = np.empty((nb, 8), dtype=np.float32)
    for j in range(8):
        if j < 4:
            sc[:, j] = scales[:, j] & 63
            mn[:, j] = scales[:, j + 4] & 63
        else:
            sc[:, j] = (scales[:, j + 4] & 0x0F) | ((scales[:, j - 4] >> 6) << 4)
            mn[:, j] = (scales[:, j + 4] >> 4) | ((scales[:, j] >> 6) << 4)
    vals = np.empty((nb, 8, 32), dtype=np.float32)
    for j in range(8):
        q = qs[:, 32 * (j // 2): 32 * (j // 2) + 32]
        vals[:, j, :] = ((q & 0x0F) if j % 2 == 0 else (q >> 4)).astype(np.float32)
    out = (d[:, None, None] * sc[:, :, None] * vals
           - dmin[:, None, None] * mn[:, :, None])
    return out.reshape(rows, blocks * 256)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--abs-offset", type=int, required=True)
    ap.add_argument("--row-start", type=int, default=0)
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--cols", type=int, default=2048)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--calib-seed", type=int, default=1234)
    args = ap.parse_args()

    rb = (args.cols // 256) * 144
    off = args.abs_offset + args.row_start * rb
    with open(args.shard, "rb") as f:
        f.seek(off)
        raw = f.read(args.rows * rb)
    if len(raw) != args.rows * rb:
        raise SystemExit(f"short read: {len(raw)} != {args.rows * rb}")
    w = dequant_q4k_rows(raw, args.rows, args.cols)
    wt = np.ascontiguousarray(w.T)  # [2048, rows]

    rng = np.random.default_rng(args.calib_seed)
    x = rng.standard_normal((1, args.cols)).astype(np.float32)
    x.tofile(args.calib)

    import onnx
    from onnx import TensorProto, helper
    ty = TensorProto.FLOAT
    inp = helper.make_tensor_value_info("x", ty, [1, args.cols])
    outp = helper.make_tensor_value_info("y", ty, [1, args.rows])
    wten = helper.make_tensor("W", ty, [args.cols, args.rows], wt.tobytes(), raw=True)
    node = helper.make_node("MatMul", ["x", "W"], ["y"], name="matmul_head")
    graph = helper.make_graph([node], "qnn_model", [inp], [outp], [wten])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)],
                              producer_name="blood-npu")
    onnx.save(model, args.out)
    print(f"wrote {args.out} rows={args.rows} cols={args.cols} bytes={wt.nbytes}")


if __name__ == "__main__":
    main()
