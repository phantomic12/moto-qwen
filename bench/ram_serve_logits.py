#!/usr/bin/env python3
"""Serve prefill logits sha256 and decode BENCH logits sha256, RAM cache off/on."""
import os, subprocess, time, json, urllib.request

SERIAL = "192.168.1.147:5555"
ADB = ["adb", "-s", SERIAL]
ENV = dict(os.environ, MSYS_NO_PATHCONV="1")
QQ = "/data/local/tmp/qwen4chat"
BIN = "/data/local/tmp/qwen4_stack_ram_test"
M1 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
M2 = "/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
LOG = QQ + "/qwen4-chat.log"


def adb(cmd, timeout=180):
    p = subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True, timeout=timeout, env=ENV)
    return p.returncode, p.stdout + p.stderr


def hashes():
    print("=== decode BENCH 8 tokens ===", flush=True)
    for tag, mb in [("off", 0), ("512", 512), ("1536", 1536), ("2929", 2929)]:
        flags = "Q4_EXPERT_RAM_MB=%d" % mb if mb else ""
        out = "/data/local/tmp/ram_dec_%s.f32" % tag
        cmd = ("cd /data/local/tmp && env Q4_THREADS=4 Q4_ACCEL=off Q4_KV=q8_0 "
               "Q4_LOGITS_OUT=%s %s %s %s %s BENCH %s /tmp/ram_dec_out 8"
               % (out, flags, BIN, M1, M2, QQ + "/step29_long_gen_tokens"))
        rc, log = adb(cmd, timeout=300)
        with open("bench/ram_decode_%s.log" % tag, "w", encoding="utf-8", newline="\n") as f:
            f.write(log)
        rc, h = adb("sha256sum %s; ls -l %s" % (out, out))
        print(tag, h.strip(), flush=True)
    print("=== serve prefill logits What is 2+2? ===", flush=True)
    for tag, mb in [("off", 0), ("512", 512), ("1536", 1536), ("2929", 2929)]:
        adb("sh %s/stop.sh" % QQ)
        adb("rm -rf %s/kv_ram_logits_%s" % (QQ, tag))
        dump = "/data/local/tmp/ram_logits_%s.bin" % tag
        adb("rm -f %s" % dump)
        flags = "Q4_EXPERT_RAM_MB=%d" % mb if mb else ""
        cmd = ("cd %s && env LLAMA_CTX=16384 Q4_KV=q8_0 Q4_ACCEL=off Q4_THREADS=4 "
               "Q4_PREFILL_BATCH=1024 Q4_KV_DIR=%s/kv_ram_logits_%s QWEN4_CHAT_BLOOD=%s "
               "Q4_DUMP_LOGITS=%s %s sh start.sh" % (QQ, QQ, tag, BIN, dump, flags))
        rc, out = adb(cmd)
        print("start", tag, rc, out.strip(), flush=True)
        for _ in range(40):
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
        print("reply", tag, body[:200].replace("\n", " "), flush=True)
        rc, out = adb("ls -l %s; sha256sum %s" % (dump, dump))
        print(out.strip(), flush=True)
        adb("sh %s/stop.sh" % QQ)


if __name__ == "__main__":
    hashes()
