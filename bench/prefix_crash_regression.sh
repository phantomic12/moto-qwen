#!/bin/sh
# Regression for the KV prefix crash: the first turn saves a prefix; the
# second turn shares only a short prefix (reuse=false, lcp>0). The old
# worker pool ran a stale decode task and segfaulted. The server must answer
# both turns and stay healthy.
#
# Usage: CHAT_URL=http://127.0.0.1:8090 sh bench/prefix_crash_regression.sh
set -eu
URL=${CHAT_URL:-http://127.0.0.1:8090}

req() {
  curl -fsS --max-time 120 -X POST "$URL/chat" \
    -H 'Content-Type: application/json' --data-binary "$1"
}

r1=$(req '{"prompt":"What is 2 + 2? Reply with just the number.","max_tokens":16,"temperature":0}')
case "$r1" in
  *'"reply":"4"'*) ;;
  *) echo "FAIL first reply: $r1"; exit 1 ;;
esac

r2=$(req '{"prompt":"What is 3 + 3? Reply with just the number.","max_tokens":16,"temperature":0}')
case "$r2" in
  *'"reply":"6"'*) ;;
  *) echo "FAIL second reply: $r2"; exit 1 ;;
esac

h=$(curl -fsS --max-time 10 "$URL/healthz")
case "$h" in
  *ok*) ;;
  *) echo "FAIL healthz: $h"; exit 1 ;;
esac

echo "PASS prefix regression: 4 then 6, healthz ok"
