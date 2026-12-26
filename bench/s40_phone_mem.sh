#!/bin/sh
# Measure real MemAvailable/RSS for one MAXSEQ binary + KV on the phone.
# Usage: sh bench/s40_phone_mem.sh MAXSEQ kv binary
set -eu
ADB="adb -s ${PHONE_SERIAL:-ZY22JH55BV}"
QQ=/data/local/tmp/qwen4chat
SEQ="${1:?seq}"; KV="${2:?kv}"; BIN="${3:?binary}"
OUT="bench/s40_phone/mem_${SEQ}_${KV}.log"
mkdir -p bench/s40_phone
# Build a small fixed prompt JSON (no quotes in the text).
WORDS="tool result ok path src module value checked line status pass"
FILL=""
i=0
while [ $i -lt 200 ]; do for w in $WORDS; do [ $i -lt 200 ] && FILL="$FILL $w" && i=$((i + 1)); done; done
printf '{"prompt":"Short memory probe.%s","max_tokens":16}\n' "$FILL" > bench/s40_phone/prompt.json
MSYS2_ARG_CONV_EXCL='*' $ADB shell 'sh /data/local/tmp/qwen4chat/stop.sh 2>/dev/null || true; killall qwen4-chat-server q4_32k_s40 q4_64k_s40 q4_80k_s40 q4_96k_s40 q4_128k_s40 qwen4_stack_64k 2>/dev/null || true'
sleep 1
MSYS2_ARG_CONV_EXCL='*' $ADB push bench/s40_phone/prompt.json /data/local/tmp/s40_prompt.json >/dev/null
MSYS2_ARG_CONV_EXCL='*' $ADB shell "cd $QQ && LLAMA_CTX=$SEQ Q4_KV=$KV QWEN4_CHAT_BLOOD=$BIN sh $QQ/start.sh" > /tmp/s40_start.txt 2>&1
cat /tmp/s40_start.txt
READY=0
for n in $(seq 1 120); do
  if MSYS2_ARG_CONV_EXCL='*' $ADB shell "grep -q 'SERVE ready maxseq=$SEQ' $QQ/qwen4-chat.log 2>/dev/null"; then READY=1; break; fi
  sleep 1
done
echo "ready=$READY"
if [ "$READY" -ne 1 ]; then
  MSYS2_ARG_CONV_EXCL='*' $ADB shell "tail -30 $QQ/qwen4-chat.log"
  exit 1
fi
sleep 2
sample() {
  MSYS2_ARG_CONV_EXCL='*' $ADB shell 'cat /proc/meminfo; ps -A -o RSS,NAME 2>/dev/null' | awk '
    /^MemAvailable:/{avail=int($2/1024)}
    /q4_32k_s40|q4_64k_s40|q4_80k_s40|q4_96k_s40|q4_128k_s40|qwen4_stack_64k/{rss=int($1/1024); if(rss>peak)peak=rss; if(!got){peak=rss;got=1}}
    END{print avail, peak}'
}
BEFORE=$(sample); echo "before $BEFORE"
MSYS2_ARG_CONV_EXCL='*' $ADB shell "curl -s -X POST http://127.0.0.1:8090/chat -H 'Content-Type: application/json' --data-binary @/data/local/tmp/s40_prompt.json" > /tmp/s40_chat_resp.json 2>/tmp/s40_chat_err &
CPID=$!
MINAVAIL=""; PEAKRSS=0; NS=0
while kill -0 $CPID 2>/dev/null; do
  S=$(sample)
  A=$(echo $S | awk '{print $1}'); R=$(echo $S | awk '{print $2}')
  if [ -n "$A" ]; then [ -z "$MINAVAIL" ] || [ "$A" -lt "$MINAVAIL" ] && MINAVAIL=$A; fi
  if [ -n "$R" ] && [ "$R" -gt "$PEAKRSS" ]; then PEAKRSS=$R; fi
  NS=$((NS + 1))
  sleep 1
done
wait $CPID || true
sleep 3
AFTER=$(sample)
RESP=$(cat /tmp/s40_chat_resp.json)
echo "result seq=$SEQ kv=$KV ready=$READY samples=$NS before=\"$BEFORE\" during_min_avail_mib=$MINAVAIL during_peak_rss_mib=$PEAKRSS after=\"$AFTER\" resp=$RESP"
MSYS2_ARG_CONV_EXCL='*' $ADB shell 'sh /data/local/tmp/qwen4chat/stop.sh 2>/dev/null || true'
