#!/usr/bin/env python3
"""Accuracy gate: engine perplexity compared to llama.cpp on the same window.

Runs the fixed text (first 256 tokens, score tokens 1..255 = window 0) through
PPL batch mode with:
  default:       qwen4_stack_128k with the server default environment (Q4_KV=q4_0)
  q4_0:          qwen4_stack_128k with Q4_KV=q4_0 explicit
  f32 diagnostic: qwen4_stack_16k, F32 KV (Q4_KV empty); informational only

Gate rule: default and q4_0 PPL must be within +2.0% of the llama.cpp
reference for the same window (llama_ref_ppl = 15.9122, tools/qwen4_quality_ref.cpp).
The old f32 reference number 17.0320 was a stale pre-fix engine binary and is
retired as a gate reference (see docs/blood-agent.md).
"""
import argparse, difflib, json, os, re, subprocess, sys, threading

SER = "192.168.1.147:5555"
ADB = ["adb", "-s", SER]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")
LLAMA_REF_PPL = 15.9122
LLAMA_MAX_ABOVE_PCT = 2.0
QQ_DIR = "/data/local/tmp/qwen4chat"
M1 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
M2 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
TEXT_PHONE = QQ_DIR + "/ppl_text.txt"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEXT_LOCAL = os.path.join(ROOT, "tools", "qwen4_quality_text.txt")
PROMPT_LOCAL = os.path.join(ROOT, "tools", "qwen4_agent_quality_prompt.txt")

def sh(cmd, timeout=900):
    p = subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True,
                       timeout=timeout, env=ENV)
    return p.returncode, p.stdout + p.stderr

def stop_server():
    sh("kill $(cat %s/qwen4-chat.pid) 2>/dev/null; kill $(pidof qwen4_stack_128k) 2>/dev/null; sleep 1; rm -f %s/qwen4-chat.pid; true" % (QQ_DIR, QQ_DIR))

def start_server():
    sh("unset Q4_THREADS; export Q4_PROFILE=1; sh %s/start.sh" % QQ_DIR, timeout=60)

def run_ppl(label, binary, q4kv, nscore, gen_env):
    base = ("Q4_THREADS=4 Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64 "
            "Q4_PREFILL_BATCH=1024 Q4_PROFILE=0 Q4_PPL=1 ")
    if q4kv:
        base += "Q4_KV=q4_0 "
    cmd = ("cd /data/local/tmp && " + base + binary + " " + M1 + " " + M2 +
           " PPL " + TEXT_PHONE + " /tmp/gate_o " + str(nscore))
    rc, out = sh(cmd)
    m = re.search(r"ppl_result: count=(\d+) sum_nll=([0-9.eE+-]+) nll_per_token=([0-9.eE+-]+) ppl=([0-9.eE+-]+)", out)
    if not m:
        return {"label": label, "error": "no ppl_result rc=%d" % rc, "output": out[-2000:]}
    res = {"label": label, "count": int(m.group(1)), "sum_nll": float(m.group(2)),
           "nll_per_token": float(m.group(3)), "ppl": float(m.group(4))}
    mg = re.search(r"q4_gpu: calls=(\d+) syncs=(\d+)", out)
    if mg:
        res["gpu_calls"] = int(mg.group(1)); res["gpu_syncs"] = int(mg.group(2))
    return res

def run_quality(label, binary, q4kv, max_tokens):
    prompt = open(PROMPT_LOCAL, encoding="utf-8").read().strip()
    env = ("Q4_THREADS=4 Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64 "
           "Q4_PREFILL_BATCH=1024 Q4_EXPERT_CACHE=0 ")
    if q4kv:
        env += "Q4_KV=q4_0 "
    serve = ("cd /data/local/tmp && " + env + " taskset ff " + binary + " " + M1 + " " + M2 + " SERVE /tmp/unused /tmp/o 1")
    p = subprocess.Popen(ADB + ["shell", serve], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, env=ENV)
    ready = threading.Event()
    err = []
    def er():
        for raw in iter(p.stderr.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            err.append(line)
            if "SERVE ready maxseq=" in line:
                ready.set()
    threading.Thread(target=er, daemon=True).start()
    res = {"label": label}
    try:
        if not ready.wait(300):
            raise RuntimeError("server not ready")
        payload = b"u %d\n" % len(prompt.encode()) + prompt.encode()
        p.stdin.write(b"%d 0 0 1\n" % max_tokens + payload)
        p.stdin.flush()
        hdr = b""
        while not hdr.endswith(b"\n"):
            c = p.stdout.read(1)
            if not c:
                raise RuntimeError("server closed")
            hdr += c
        parts = hdr.decode("utf-8", "replace").strip().split()
        if len(parts) != 8 or not parts[0].startswith("OK"):
            raise RuntimeError("bad response " + hdr.decode("utf-8", "replace"))
        np, rtok, enc_us, pre_us, first_us, tot_us, rlen = map(int, parts[1:8])
        body = b""
        while len(body) < rlen:
            c = p.stdout.read(rlen - len(body))
            if not c:
                break
            body += c
        res.update({"prompt_tokens": np, "reply_tokens": rtok,
                    "prefill_ms": pre_us / 1000.0, "total_ms": tot_us / 1000.0,
                    "reply": body.decode("utf-8", "replace")})
    except Exception as e:
        res["error"] = str(e)
        res["stderr_tail"] = "\n".join(err[-20:])
    finally:
        try:
            p.stdin.close()
        except Exception:
            pass
        try:
            p.wait(timeout=5)
        except Exception:
            p.kill()
        sh("kill $(pidof %s) 2>/dev/null; true" % os.path.basename(binary))
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=255, help="tokens scored (fixed text prefix)")
    ap.add_argument("--max-tokens", type=int, default=64, help="quality reply length")
    ap.add_argument("--skip-quality", action="store_true")
    ap.add_argument("--no-restart", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "accuracy_gate.json"))
    a = ap.parse_args()
    with open(TEXT_LOCAL, "rb") as f:
        r = subprocess.run(ADB + ["push", os.path.join(ROOT, "tools", "qwen4_quality_text.txt"), TEXT_PHONE],
                           capture_output=True, text=True, env=ENV)
        if r.returncode != 0:
            print("push text failed:", r.stderr); return 2
    stop_server()
    ref_bin = QQ_DIR + "/bin/qwen4_stack_16k"
    main_bin = QQ_DIR + "/bin/qwen4_stack_128k"
    result = {"tokens": a.tokens, "max_reply_tokens": a.max_tokens,
              "llama_ref": {"window": 0, "count": 255, "ppl": LLAMA_REF_PPL,
                            "source": "tools/qwen4_quality_ref.cpp (llama.cpp, same 255-token window 0)",
                            "max_above_pct": LLAMA_MAX_ABOVE_PCT},
              "f32_retired": True, "runs": {}}
    result["runs"]["f32"] = run_ppl("f32", ref_bin, "", a.tokens, {})
    result["runs"]["default"] = run_ppl("default", main_bin, "q4_0", a.tokens, {})
    result["runs"]["q4_0"] = run_ppl("q4_0", main_bin, "q4_0", a.tokens, {})
    ref = result["runs"]["f32"].get("ppl")
    ok = True
    for k in ("default", "q4_0"):
        rk = result["runs"][k]
        if "ppl" not in rk:
            ok = False; rk["above_llama_pct"] = None
            continue
        pct = (rk["ppl"] / LLAMA_REF_PPL - 1.0) * 100.0
        rk["above_llama_pct"] = pct
        rk["pass"] = pct <= LLAMA_MAX_ABOVE_PCT
        if ref is not None:
            rk["above_f32_pct"] = (rk["ppl"] / ref - 1.0) * 100.0
        if not rk["pass"]:
            ok = False
    if not a.skip_quality:
        result["replies"] = {}
        result["replies"]["f32"] = run_quality("f32", ref_bin, "", a.max_tokens)
        result["replies"]["default"] = run_quality("default", main_bin, "q4_0", a.max_tokens)
        result["replies"]["q4_0"] = run_quality("q4_0", main_bin, "q4_0", a.max_tokens)
        for k in ("default", "q4_0"):
            rk = result["replies"][k]
            rf = result["replies"]["f32"]
            if "reply" in rk and "reply" in rf:
                rk["ratio_vs_f32"] = difflib.SequenceMatcher(None, rf["reply"], rk["reply"]).ratio()
                rk["same_as_f32"] = rf["reply"] == rk["reply"]
            with open(os.path.join(HERE, "quality_gate_%s.json" % k), "w", encoding="utf-8") as f:
                json.dump(rk, f, ensure_ascii=False, indent=2)
        with open(os.path.join(HERE, "quality_gate_f32.json"), "w", encoding="utf-8") as f:
            json.dump(result["replies"]["f32"], f, ensure_ascii=False, indent=2)
    result["pass"] = ok
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    for k in ("f32", "default", "q4_0"):
        rk = result["runs"][k]
        if "ppl" in rk:
            print("gate %-7s ppl=%.4f nll/tok=%.5f sum_nll=%.4f count=%d%s%s" %
                  (k, rk["ppl"], rk["nll_per_token"], rk["sum_nll"], rk["count"],
                   (" vs_llama=%+.2f%%" % rk["above_llama_pct"]) if "above_llama_pct" in rk else "",
                   (" vs_f32_diag=%+.2f%%" % rk["above_f32_pct"]) if "above_f32_pct" in rk else ""))
        else:
            print("gate %-7s ERROR %s" % (k, rk.get("error", "?")))
    if not a.skip_quality:
        for k in ("f32", "default", "q4_0"):
            rk = result["replies"].get(k, {})
            print("quality %-7s tokens=%s ratio=%s reply=%r" %
                  (k, rk.get("reply_tokens"), ("%.3f" % rk["ratio_vs_f32"]) if "ratio_vs_f32" in rk else "-",
                   (rk.get("reply") or rk.get("error", ""))[:100].replace("\n", " ")))
    print("GATE", "PASS" if ok else "FAIL")
    if not a.no_restart:
        start_server()
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
