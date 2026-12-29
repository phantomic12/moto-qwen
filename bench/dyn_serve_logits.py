#!/usr/bin/env python3
"""Serve prefill logits sha256 for Q4_PREFILL_DYN off vs on."""
import json, os, subprocess, sys, time, urllib.request

SERIAL = os.environ.get("Q4_ADB_SERIAL", "ZY22JH55BV")
ADB = ["adb", "-s", SERIAL]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")
QQ = "/data/local/tmp/qwen4chat"
BIN = os.environ.get("Q4_SERVE_BIN", "/data/local/tmp/qwen4_stack_dyntest")
LOG = QQ + "/qwen4-chat.log"


def adb(cmd, timeout=120):
    p = subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True,
                       timeout=timeout, env=ENV)
    return p.returncode, p.stdout + p.stderr


for tag, flags in [("off", ""), ("on", "Q4_PREFILL_DYN=1")]:
    adb("sh %s/stop.sh" % QQ)
    adb("rm -rf %s/kv_dyn_logits_%s" % (QQ, tag))
    dump = "/data/local/tmp/dyn_logits_%s.bin" % tag
    adb("rm -f %s" % dump)
    cmd = (f"cd {QQ} && env LLAMA_CTX=16384 Q4_KV=q8_0 Q4_ACCEL=off Q4_THREADS=4 "
           f"Q4_PREFILL_BATCH=1024 Q4_KV_DIR={QQ}/kv_dyn_logits_{tag} "
           f"QWEN4_CHAT_BLOOD={BIN} Q4_DUMP_LOGITS={dump} {flags} sh start.sh")
    rc, out = adb(cmd)
    print("start", tag, rc, out.strip(), flush=True)
    for _ in range(60):
        rc, out = adb("curl -s http://127.0.0.1:8090/healthz")
        if "ok" in out:
            break
        time.sleep(0.5)
    subprocess.run(ADB + ["forward", "tcp:18090", "tcp:8090"], capture_output=True, env=ENV)
    data = json.dumps({"prompt": "What is 2+2?", "max_tokens": 1}).encode()
    req = urllib.request.Request("http://127.0.0.1:18090/chat", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        body = r.read().decode()
    print("reply", tag, body[:160].replace("\n", " "), flush=True)
    rc, out = adb("ls -l %s; sha256sum %s" % (dump, dump))
    print(out.strip(), flush=True)
    adb("sh %s/stop.sh" % QQ)
