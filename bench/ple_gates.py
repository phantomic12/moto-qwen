#!/usr/bin/env python3
"""Run B=31/255/full-1024 PPL gates for Q4_PREFILL_PLE_FAST off vs on."""
import os, re, subprocess, sys, time

SERIAL = os.environ.get("Q4_ADB_SERIAL", "192.168.1.147:5555")
ADB = ["adb", "-s", SERIAL]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")
QQ = "/data/local/tmp/qwen4chat"
BIN = os.environ.get("Q4_PLE_GATE_BIN", "/data/local/tmp/qwen4_stack_plefast")
M1 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
M2 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
TEXT = QQ + "/step29_ppl_text_4k.txt"
CFG = {"off": {"Q4_PREFILL_PLE_FAST": "0"}, "on": {"Q4_PREFILL_PLE_FAST": "1"}}


def run(tag, flags, n, timeout=900):
    envs = " ".join("%s=%s" % (k, v) for k, v in flags.items())
    cmd = ("cd /data/local/tmp && env Q4_THREADS=4 Q4_ACCEL=off Q4_PREFILL_BATCH=1024 "
           "Q4_PROFILE=0 Q4_PPL=1 Q4_KV=q8_0 %s %s %s %s PPL %s /tmp/ple_gate_out %d"
           % (envs, BIN, M1, M2, TEXT, n))
    t0 = time.time()
    p = subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True,
                       timeout=timeout, env=ENV)
    out = p.stdout + p.stderr
    with open("bench/ple_gate_%s.log" % tag, "w", encoding="utf-8", newline="\n") as f:
        f.write(out)
    ms = re.findall(r"ppl_result: count=(\d+) sum_nll=([0-9.eE+-]+)", out)
    print("%s rc=%d wall=%.1fs chunks=%s" % (tag, p.returncode, time.time() - t0, ms), flush=True)


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else "small"
    if phase == "small":
        for n in (31, 255):
            for name in ("off", "on"):
                run("ple_%s_%d" % (name, n), CFG[name], n)
    elif phase == "full":
        for name in ("off", "on"):
            run("ple_%s_1024" % name, CFG[name], 1024, timeout=900)
    elif phase == "quick":
        run("ple_on_31", CFG["on"], 31)
    else:
        raise SystemExit("bad phase")


if __name__ == "__main__":
    main()
