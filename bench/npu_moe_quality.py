#!/usr/bin/env python3
"""PPL quality harness for the NPU MoE expert stream with per-block selection.

Runs on the Fedora host and drives the phone through adb. For a chosen set of
blocks it creates private data/ctx symlink directories on the phone, so blocks
not in the set fail the stream lookup and run the exact CPU fallback path.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time

ADB = ["/home/yoav/platform-tools/adb", "-s", os.environ.get("Q4_ADB_SERIAL", "192.168.1.147:5555")]
PHONE = "/data/local/tmp"
QQ = PHONE + "/qwen4chat"
M1 = PHONE + "/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
M2 = PHONE + "/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
TEXT = QQ + "/step29_ppl_text_4k.txt"
DATA_SRC = PHONE + "/qnn-expert/data"
CTX_SRC = PHONE + "/qnn-expert/ctx/moe40"
TEST_ROOT = PHONE + "/qnn-moetest"


def adb_shell(cmd, timeout=120):
    return subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True, timeout=timeout)


def setup_dirs(tag, blocks, data_src=DATA_SRC, ctx_src=CTX_SRC):
    data = f"{TEST_ROOT}/{tag}_data"
    ctx = f"{TEST_ROOT}/{tag}_ctx"
    lines = [f"rm -rf {shlex.quote(data)} {shlex.quote(ctx)}",
             f"mkdir -p {shlex.quote(data)} {shlex.quote(ctx)}"]
    for b in blocks:
        lines.append(f"ln -s {data_src}/l11_blk{b}_dense.bin {data}/l11_blk{b}_dense.bin")
        lines.append(f"ln -s {ctx_src}/blk{b}.htp.bin {ctx}/blk{b}.htp.bin")
    p = adb_shell(" && ".join(lines))
    if p.returncode != 0:
        raise RuntimeError(f"setup_dirs failed: {p.stdout}{p.stderr}")
    return data, ctx


def run_gate(tag, blocks, n, binary, outdir, timeout=1200, data_src=DATA_SRC, ctx_src=CTX_SRC):
    data, ctx = setup_dirs(tag, blocks, data_src, ctx_src)
    envs = [
        "Q4_THREADS=4", "Q4_ACCEL=off", "Q4_QKV_NPU=0", "Q4_ATTN_NPU=0",
        "Q4_FFN_NPU=0", "Q4_FULL_ATTN_NPU=0", "Q4_PREFILL_BATCH=1024",
        "Q4_PROFILE=0", "Q4_PPL=1", "Q4_KV=q8_0", "Q4_MOE_NPU=1",
        f"Q4_MOE_NPU_DATA_DIR={data}", f"Q4_MOE_NPU_CTX_DIR={ctx}",
    ]
    cmd = ("cd /data/local/tmp && env " + " ".join(envs) + " " +
           " ".join(shlex.quote(x) for x in [binary, M1, M2, "PPL", TEXT, f"/tmp/npumoe_{tag}_{n}", str(n)]))
    t0 = time.time()
    try:
        p = subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True, timeout=timeout)
        out = p.stdout + p.stderr
        rc = p.returncode
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") + (e.stderr or "") + "\nTIMEOUT\n"
        rc = -1
    wall = time.time() - t0
    os.makedirs(outdir, exist_ok=True)
    log = os.path.join(outdir, f"{tag}_{n}.log")
    with open(log, "w", encoding="utf-8", newline="\n") as f:
        f.write(out)
    ms = re.findall(r"ppl_result: count=(\d+) sum_nll=([0-9.eE+-]+)", out)
    streams = re.findall(r"moe_npu_stream: blk=(\d+) B=\d+ experts=(\d+)", out)
    fb = len(re.findall(r"CPU fallback|moe_stream: .*fail|stream_block", out))
    if ms:
        count, sum_nll = int(ms[-1][0]), float(ms[-1][1])
    else:
        count, sum_nll = 0, None
    return {
        "tag": tag, "blocks": blocks, "n": n, "count": count,
        "sum_nll": sum_nll, "wall_s": round(wall, 2), "rc": rc,
        "npu_blocks_seen": len(streams), "fallbacks": fb, "log": log,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=PHONE + "/qwen4_stack_npu4fix")
    ap.add_argument("--blocks", default="off",
                    help="off | all | comma-separated block ids")
    ap.add_argument("--gates", default="31", help="comma-separated token counts")
    ap.add_argument("--outdir", default="bench/npu_revival")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--perblock", action="store_true",
                    help="run CPU off plus one block on per block for each gate")
    ap.add_argument("--data-src", default=DATA_SRC)
    ap.add_argument("--ctx-src", default=CTX_SRC)
    args = ap.parse_args()
    gates = [int(x) for x in args.gates.split(",") if x]
    results = []
    if args.perblock:
        for n in gates:
            r = run_gate("off", [], n, args.bin, args.outdir)
            results.append(r)
            print(json.dumps(r), flush=True)
            for b in range(40):
                tag = f"b{b:02d}"
                r = run_gate(tag, [b], n, args.bin, args.outdir)
                results.append(r)
                print(json.dumps(r), flush=True)
    else:
        if args.blocks == "all":
            blocks = list(range(40))
        elif args.blocks == "off":
            blocks = []
        else:
            blocks = [int(x) for x in args.blocks.split(",") if x]
        for n in gates:
            tag = args.tag or ("all" if len(blocks) == 40 else ("off" if not blocks else "sel"))
            r = run_gate(tag, blocks, n, args.bin, args.outdir, data_src=args.data_src, ctx_src=args.ctx_src)
            results.append(r)
            print(json.dumps(r), flush=True)
    with open(os.path.join(args.outdir, "results.jsonl"), "a", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
