#!/usr/bin/env python3
"""Short-context decode A/B: same prompt, 24 reply tokens, one server URL."""
import json, os, subprocess, sys, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_session import msg, GEN
from agent_http import SYS

ARGS = [x for x in sys.argv[1:] if not x.startswith("--")]
NO_GATE = "--no-gate" in sys.argv[1:]
GATE_SKIP_QUALITY = "--gate-skip-quality" in sys.argv[1:]
URL = ARGS[0] if len(ARGS) > 0 else "http://127.0.0.1:18090/chat"
LABEL = ARGS[1] if len(ARGS) > 1 else "run"

def post(prompt, max_tokens):
    data = json.dumps({"prompt": prompt, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())

# warm one different short prompt to load pages, then the measured prompt
warm = SYS + msg("user", "Warm up the decoder with a short answer.") + GEN
post(warm, 4)
prompt = SYS + msg("user", "Agent turn 1: Use the add tool with a=17 and b=25. Reply with only the tool call.") + GEN
r = post(prompt, 24)
ms = float(r["ms"]); first = float(r["first_token_ms"]); pre = float(r["prefill_ms"])
tok = int(r["tokens"])
dec = max(0.0, (ms - first) / 1000.0)
res = {"label": LABEL, "prompt_tokens": r["prompt_tokens"], "reply_tokens": tok,
       "prefill_s": round(pre / 1000.0, 2), "decode_s": round(dec, 2),
       "decode_s_per_token": round(dec / max(1, tok), 3),
       "total_s": round(ms / 1000.0, 2),
       "reply_head": " ".join(r.get("reply", "").split())[:80]}
print(json.dumps(res))
open(f"bench/decode_ab_{LABEL}.json", "w").write(json.dumps(res, indent=2))
if not NO_GATE:
    here = os.path.dirname(os.path.abspath(__file__))
    cmd = [sys.executable, os.path.join(here, "accuracy_gate.py"), "--no-restart",
           "--out", os.path.join(here, f"accuracy_gate_decode_{LABEL}.json")]
    if GATE_SKIP_QUALITY:
        cmd.append("--skip-quality")
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        print("accuracy gate FAILED")
        sys.exit(rc)
