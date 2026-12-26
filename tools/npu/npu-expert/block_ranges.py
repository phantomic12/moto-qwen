import json, sys
import numpy as np
WORK = "/home/yoav/npu-work/npu-expert"
b = int(sys.argv[1])
d = json.load(open(f"{WORK}/envelope40.json"))["block"][str(b)]
x = np.fromfile(f"{WORK}/dump40/blk{b:02d}.x", dtype="<f4")
vals = {"x": [float(x.min()), float(x.max())]}
for k in ("gate", "up", "sig", "silu", "h", "y"):
    vals[k] = [float(d["min"][k]), float(d["max"][k])]
out = {"activation_encodings": {k: [{"bitwidth": 16, "min": v[0], "max": v[1]}] for k, v in vals.items()},
       "param_encodings": {}}
json.dump(out, open(f"{WORK}/enc_blk{b}.json", "w"), indent=1)
print("enc", b, {k: (round(v[0], 4), round(v[1], 4)) for k, v in vals.items()})
