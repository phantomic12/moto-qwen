import os, sys
import numpy as np
WORK = "/home/yoav/npu-work/npu-expert"
sys.path.insert(0, WORK)
import make_one_real as M
import iq_dequant as Q
b = int(sys.argv[1]); e = int(sys.argv[2])
INC = "/home/yoav/blood/proj/src/qwen4_grids.inc"
g1 = M.load_iq1s_grid(INC)
gxx, sxx = M.load_iq2_tables(INC)
gxs, sxs = Q.load_iq2xs_tables(INC)
T = Q.block_types()

def find(part):
    for k, v in T.items():
        if k == part:
            return v
    raise KeyError(part)

def get(part, rows, rb):
    (dims, typ, off), shard = find(part)
    with open(shard, "rb") as f:
        f.seek(off + e * rows * rb); return f.read(rows * rb), typ

def dec(typ, raw, rows, cols):
    if typ == 19: return M.dequant_iq1s_rows(raw, rows, cols, g1)
    if typ == 16: return M.dequant_iq2xxs(raw, rows, cols, gxx, sxx)
    if typ == 29: return Q.dequant_iq1m(raw, rows, cols, g1)
    if typ == 17: return Q.dequant_iq2xs(raw, rows, cols, gxs, sxs)
    raise ValueError(typ)

def grb(typ): return 512 * ({19: 8*50, 29: 8*56, 16: 8*66}[typ])
def drb(typ): return 2048 * ({16: 2*66, 17: 2*74}[typ])
gtyp = find(f"blk.{b}.ffn_gate_exps.weight")[0][1]
utyp = find(f"blk.{b}.ffn_up_exps.weight")[0][1]
dtyp = find(f"blk.{b}.ffn_down_exps.weight")[0][1]
rg, _ = get(f"blk.{b}.ffn_gate_exps.weight", 512, grb(gtyp))
ru, _ = get(f"blk.{b}.ffn_up_exps.weight", 512, grb(utyp))
rd, _ = get(f"blk.{b}.ffn_down_exps.weight", 2048, drb(dtyp))
Wg = dec(gtyp, rg, 512, 2048); Wu = dec(utyp, ru, 512, 2048); Wd = dec(dtyp, rd, 2048, 512)
from onnx import TensorProto, helper
import onnx
inits = [helper.make_tensor("Wg", TensorProto.FLOAT, list(Wg.T.shape), Wg.T.astype("<f4").tobytes(), raw=True),
         helper.make_tensor("Wu", TensorProto.FLOAT, list(Wu.T.shape), Wu.T.astype("<f4").tobytes(), raw=True),
         helper.make_tensor("Wd", TensorProto.FLOAT, list(Wd.T.shape), Wd.T.astype("<f4").tobytes(), raw=True)]
nodes = [helper.make_node("MatMul", ["x", "Wg"], ["gate"], name="mm_gate"),
         helper.make_node("MatMul", ["x", "Wu"], ["up"], name="mm_up"),
         helper.make_node("Sigmoid", ["gate"], ["sig"], name="sig"),
         helper.make_node("Mul", ["gate", "sig"], ["silu"], name="silu"),
         helper.make_node("Mul", ["silu", "up"], ["h"], name="swiglu"),
         helper.make_node("MatMul", ["h", "Wd"], ["y"], name="mm_down")]
inp = helper.make_tensor_value_info("x", TensorProto.FLOAT, [64, 2048])
outp = helper.make_tensor_value_info("y", TensorProto.FLOAT, [64, 2048])
model = helper.make_model(helper.make_graph(nodes, "expert_mlp", [inp], [outp], inits),
                          opset_imports=[helper.make_opsetid("", 13)], producer_name="blood")
od = f"{WORK}/blk_build_work/blk{b}"
os.makedirs(od, exist_ok=True)
onnx.save(model, f"{od}/real_blk{e}_b64.onnx")
