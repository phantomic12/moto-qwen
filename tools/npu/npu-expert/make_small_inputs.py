#!/usr/bin/env python3
"""Make real-activation inputs for small expert graphs (B=8,16,32,64).

Source: /home/yoav/npu-work/moe_l11_x.bin, a [128,2048] float32 dump of real
layer-11 activations from a 128-token prompt (used in docs/npu-accel.md).
For each B: expert_b<B>_x.f32 = first B rows; expert_b<B>_calib.raw = first B
rows; writes expert_b<B>_calib.txt. Run after make_expert_onnx.py so its
ONNX exists; this overwrites the synthetic inputs with real rows.
"""
import os
import sys

SRC = "/home/yoav/npu-work/moe_l11_x.bin"
WORK = "/home/yoav/npu-work/npu-expert"


def main():
    raw = open(SRC, "rb").read()
    row = 2048 * 4
    assert len(raw) == 128 * row, len(raw)
    for B in (8, 16, 32, 64):
        data = raw[:B * row]
        x = os.path.join(WORK, f"expert_b{B}_x.f32")
        c = os.path.join(WORK, f"expert_b{B}_calib.raw")
        open(x, "wb").write(data)
        open(c, "wb").write(data)
        open(os.path.join(WORK, f"expert_b{B}_calib.txt"), "w").write(c + "\n")
        print(f"wrote b{B} rows from real layer-11 activations ({len(data)} bytes)")


if __name__ == "__main__":
    main()
