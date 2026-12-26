#!/bin/sh
# Run one real docs chat turn on the 128k build with sampling.
set -eu
ADB="adb -s ${PHONE_SERIAL:-ZY22JH55BV}"
QQ=/data/local/tmp/qwen4chat
BIN="${1:-/data/local/tmp/q4_128k_s40}"
KV="${2:-turbo4}"
CTX="${3:-131072}"
PROMPT="${4:-bench/s40_phone/prompt_4k.json}"
OUT="${5:-bench/s40_phone/long_128k_turbo4.log}"
MSYS2_ARG_CONV_EXCL='*' $ADB shell 'sh /data/local/tmp/qwen4chat/stop.sh 2>/dev/null || true; killall qwen4-chat-server q4_32k_s40 q4_64k_s40 q4_80k_s40 q4_96k_s40 q4_128k_s40 2>/dev/null || true'
sleep 1
MSYS2_ARG_CONV_EXCL='*' $ADB push "$PROMPT" /data/local/tmp/s40_long_prompt.json >/dev/null
MSYS2_ARG_CONV_EXCL='*' $ADB shell "cd $QQ && LLAMA_CTX=$CTX Q4_KV=$KV QWEN4_CHAT_BLOOD=$BIN sh $QQ/start.sh" > /tmp/s40_long_start.txt 2>&1
cat /tmp/s40_long_start.txt
READY=0
for n in $(seq 1 120); do
  if MSYS2_ARG_CONV_EXCL='*' $ADB shell "grep -q 'SERVE ready maxseq=$CTX' $QQ/qwen4-chat.log 2>/dev/null"; then READY=1; break; fi
  sleep 1
done
echo "ready=$READY"
sample() {
  MSYS2_ARG_CONV_EXCL='*' $ADB shell 'cat /proc/meminfo; ps -A -o RSS,NAME 2>/dev/null' | awk '
    /^MemAvailable:/{avail=int($2/1024)}
    /q4_32k_s40|q4_64k_s40|q4_80k_s40|q4_96k_s40|q4_128k_s40/{rss=int($1/1024); if(rss>peak)peak=rss; if(!got){peak=rss;got=1}}
    END{print avail, peak}'
}
BEFORE=$(sample); echo "before $BEFORE"
MSYS2_ARG_CONV_EXCL='*' $ADB shell "curl -s -X POST http://127.0.0.1:8090/chat -H 'Content-Type: application/json' --data-binary @/data/local/tmp/s40_long_prompt.json" > /tmp/s40_long_resp.json 2>/tmp/s40_long_err &
CPID=$!
MINAVAIL=""; PEAKRSS=0; NS=0
while kill -0 $CPID 2>/dev/null; do
  S=$(sample)
  A=$(echo $S | awk '{print $1}'); R=$(echo $S | awk '{print $2}')
  if [ -n "$A" ]; then [ -z "$MINAVAIL" ] || [ "$A" -lt "$MINAVAIL" ] && MINAVAIL=$A; fi
  if [ -n "$R" ] && [ "$R" -gt "$PEAKRSS" ]; then PEAKRSS=$R; fi
  NS=$((NS + 1))
  sleep 2
done
wait $CPID || true
sleep 3
AFTER=$(sample)
RESP=$(cat /tmp/s40_long_resp.json)
echo "result ctx=$CTX kv=$KV ready=$READY samples=$NS before=\"$BEFORE\" during_min_avail_mib=$MINAVAIL during_peak_rss_mib=$PEAKRSS after=\"$AFTER\" resp=$RESP"
MSYS2_ARG_CONV_EXCL='*' $ADB shell 'sh /data/local/tmp/qwen4chat/stop.sh 2>/dev/null || true'
