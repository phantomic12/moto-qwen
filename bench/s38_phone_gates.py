#!/usr/bin/env python3
"""Step 38 phone gates and 4k PPL (q8_0 old/new, f32c/q8_0/turbo4 new)."""
import math, os, re, subprocess, sys, time

SER = "ZY22JH55BV"
QQ = "/data/local/tmp/qwen4chat"
BIN = QQ + "/bin/"
M1 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
M2 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
TEXT = QQ + "/step29_ppl_text_4k.txt"
OUT = "bench/s38_phone"
OLD = BIN + "qwen4_stack_16k"
NEW = BIN + "qwen4_stack_16k.s38"

def adb(cmd, timeout=7200, log=None):
    p = subprocess.run(["adb", "-s", SER, "shell", cmd], capture_output=True,
                       text=True, timeout=timeout)
    out = p.stdout + p.stderr
    if log:
        with open(log, "w", encoding="utf-8", newline="\n") as f:
            f.write(out)
    return p.returncode, out

def run_ppl(tag, binary, kv, n):
    cmd = ("cd /data/local/tmp && Q4_THREADS=4 Q4_ACCEL=off Q4_PREFILL_BATCH=1024 "
           "Q4_PROFILE=0 Q4_PPL=1 Q4_KV=%s %s %s %s PPL %s /tmp/s38g_out %d"
           % (kv, binary, M1, M2, TEXT, n))
    t0 = time.time()
    rc, out = adb(cmd, log="%s/%s.log" % (OUT, tag))
    ms = re.findall(r"ppl_result: count=(\d+) sum_nll=([0-9.eE+-]+) nll_per_token=([0-9.eE+-]+) ppl=([0-9.eE+-]+)", out)
    cnt = sum(int(m[0]) for m in ms)
    nll = sum(float(m[1]) for m in ms)
    ppl = math.exp(nll / cnt) if cnt else float("nan")
    print("%s rc=%d wall=%.1fs chunks=%d count=%d sum_nll=%.15g ppl=%.15g"
          % (tag, rc, time.time() - t0, len(ms), cnt, nll, ppl), flush=True)
    return cnt, nll, ppl

def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else "gates"
    os.makedirs(OUT, exist_ok=True)
    if phase == "gates":
        adb("sh %s/stop.sh" % QQ)
        for n in (256, 1024):
            run_ppl("old_q8_0_%d" % n, OLD, "q8_0", n)
            run_ppl("new_q8_0_%d" % n, NEW, "q8_0", n)
            run_ppl("new_f32c_%d" % n, NEW, "f32c", n)
            run_ppl("new_turbo4_%d" % n, NEW, "turbo4", n)
    elif phase == "ppl4k":
        for name, binary in (("old", OLD), ("new", NEW)):
            run_ppl("%s_q8_0_4000" % name, binary, "q8_0", 4000)
    else:
        raise SystemExit("bad phase")

if __name__ == "__main__":
    main()
