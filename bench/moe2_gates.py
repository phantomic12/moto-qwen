#!/usr/bin/env python3
"""PPL gates for Q4_PREFILL_MOE_ROUTE_PAR off vs on (test binary qwen4_stack_moe2)."""
import os, re, subprocess, sys, time

SERIAL = os.environ.get("Q4_ADB_SERIAL", "ZY22JH55BV")
ADB = ["adb", "-s", SERIAL]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")
QQ = "/data/local/tmp/qwen4chat"
BIN = os.environ.get("Q4_MOE_GATE_BIN", "/data/local/tmp/qwen4_stack_moe2")
M1 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
M2 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
TEXT = QQ + "/step29_ppl_text_4k.txt"
CFG = {"off": {"Q4_PREFILL_MOE_ROUTE_PAR": "0"}, "on": {"Q4_PREFILL_MOE_ROUTE_PAR": "1"}}


def run(tag, flags, n, timeout=900, retries=4):
    envs = " ".join("%s=%s" % (k, v) for k, v in flags.items())
    cmd = ("cd /data/local/tmp && env Q4_THREADS=4 Q4_ACCEL=off Q4_PREFILL_BATCH=1024 "
           "Q4_PROFILE=0 Q4_PPL=1 Q4_KV=q8_0 %s %s %s %s PPL %s /tmp/moe2_gate_out %d"
           % (envs, BIN, M1, M2, TEXT, n))
    for attempt in range(retries):
        t0 = time.time()
        try:
            p = subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True,
                               timeout=timeout, env=ENV)
            out = p.stdout + p.stderr
            rc = p.returncode
        except subprocess.TimeoutExpired:
            out = "TIMEOUT\n"
            rc = -1
        with open("bench/moe2_gate_%s.log" % tag, "w", encoding="utf-8", newline="\n") as f:
            f.write(out)
        ms = re.findall(r"ppl_result: count=(\d+) sum_nll=([0-9.eE+-]+)", out)
        print("%s attempt=%d rc=%d wall=%.1fs chunks=%s" % (tag, attempt, rc, time.time() - t0, ms), flush=True)
        if ms:
            return ms
        time.sleep(60)
    return []


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else "small"
    if phase == "small":
        for n in (31, 255):
            for name in ("off", "on"):
                run("moe2_%s_%d" % (name, n), CFG[name], n)
    elif phase == "full":
        for name in ("off", "on"):
            run("moe2_%s_1024" % name, CFG[name], 1024)
    else:
        raise SystemExit("bad phase")


if __name__ == "__main__":
    main()
