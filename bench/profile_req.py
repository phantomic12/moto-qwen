#!/usr/bin/env python3
"""One HTTP /chat request for Q4_PROFILE: same short prompt, max_tokens arg."""
import json, os, sys, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_session import msg, GEN
from agent_http import SYS
url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18090/chat"
mt = int(sys.argv[2]) if len(sys.argv) > 2 else 2
warm = len(sys.argv) > 3 and sys.argv[3] == "warm"

def post(prompt, n):
    data = json.dumps({"prompt": prompt, "max_tokens": n}).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())

if warm:
    post(SYS + msg("user", "Warm up the decoder with a short answer.") + GEN, 4)
prompt = SYS + msg("user", "Agent turn 1: Use the add tool with a=17 and b=25. Reply with only the tool call.") + GEN
j = post(prompt, mt)
print(json.dumps({k: j.get(k) for k in ("prompt_tokens", "tokens", "ms", "first_token_ms", "prefill_ms")}))
