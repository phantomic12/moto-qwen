#!/bin/sh
# Step 42: restore the 32k turbo4 KV cache in a fresh process, verify exact
# next-token logits, and run a practical follow-up turn from the restored cache.
set -eu
ADB="adb -s ${PHONE_SERIAL:-ZY22JH55BV}"
QQ=/data/local/tmp/qwen4chat
BIN=/data/local/tmp/q4_64k_s40cache
OUT=bench/s42
wsl -d Ubuntu -e python3 - <<'PY'
import json
base='/mnt/c/Users/Yoav/Documents/github/moto-qwen/bench/s42'
p=json.load(open(base+'/prompt_32k.json'))
r=json.load(open(base+'/build_32k.json'))
reply=r['reply']
follow=("\n<|im_end|>\n<|im_start|>user\nName one concrete benchmark number from the documentation above, and say what it measures.<|im_end|>\n<|im_start|>assistant\n")
practical=dict(p)
practical['prompt']=p['prompt']+reply+follow
practical['max_tokens']=32
json.dump(practical, open(base+'/practical_32k.json','w'))
print('reply', repr(reply), 'practical_bytes', len(practical['prompt'].encode()))
PY
MSYS2_ARG_CONV_EXCL='*' $ADB push "$OUT/prompt_32k.json" /data/local/tmp/s42_prompt_32k.json >/dev/null
MSYS2_ARG_CONV_EXCL='*' $ADB push "$OUT/practical_32k.json" /data/local/tmp/s42_practical_32k.json >/dev/null
MSYS2_ARG_CONV_EXCL='*' $ADB shell "sh $QQ/stop.sh 2>/dev/null || true; killall qwen4-chat-server q4_64k_s40cache 2>/dev/null || true; rm -f /data/local/tmp/s42_l1.bin"
T0=$(date +%s)
MSYS2_ARG_CONV_EXCL='*' $ADB shell "cd $QQ && LLAMA_CTX=65536 Q4_KV=turbo4 QWEN4_CHAT_BLOOD=$BIN Q4_KV_LOAD=$QQ/kv/docs32.kv Q4_DUMP_LOGITS=/data/local/tmp/s42_l1.bin Q4_THREADS=8 Q4_FULL_BATCH=8 sh $QQ/start.sh"
for i in $(seq 1 120); do
  if MSYS2_ARG_CONV_EXCL='*' $ADB shell "grep -q 'kv_restore:' $QQ/qwen4-chat.log 2>/dev/null || grep -q 'REFUSED' $QQ/qwen4-chat.log 2>/dev/null"; then break; fi
  sleep 1
done
T1=$(date +%s)
echo "restore_start_to_log_s=$((T1-T0))"
MSYS2_ARG_CONV_EXCL='*' $ADB shell "head -12 $QQ/qwen4-chat.log" | tee "$OUT/restore_32k.log"
# exact same prompt/turn: original run was no-cache prefill, this run is restored cache
MSYS2_ARG_CONV_EXCL='*' $ADB shell "curl -s -X POST http://127.0.0.1:8090/chat -H 'Content-Type: application/json' --data-binary @/data/local/tmp/s42_prompt_32k.json" > "$OUT/restore_exact.json"
echo "EXACT $(cat "$OUT/restore_exact.json")"
MSYS2_ARG_CONV_EXCL='*' $ADB shell "tail -25 $QQ/qwen4-chat.log" >> "$OUT/restore_32k.log"
MSYS2_ARG_CONV_EXCL='*' $ADB shell "sha256sum /data/local/tmp/s42_l0.bin /data/local/tmp/s42_l1.bin; cmp /data/local/tmp/s42_l0.bin /data/local/tmp/s42_l1.bin && echo LOGITS_EXACT" | tee -a "$OUT/restore_32k.log"
# practical follow-up turn from restored 32k prefix
MSYS2_ARG_CONV_EXCL='*' $ADB shell "curl -s -X POST http://127.0.0.1:8090/chat -H 'Content-Type: application/json' --data-binary @/data/local/tmp/s42_practical_32k.json" > "$OUT/restore_practical.json"
echo "PRACTICAL $(cat "$OUT/restore_practical.json")"
MSYS2_ARG_CONV_EXCL='*' $ADB shell "tail -25 $QQ/qwen4-chat.log" >> "$OUT/restore_32k.log"
MSYS2_ARG_CONV_EXCL='*' $ADB shell "sh $QQ/stop.sh 2>/dev/null || true; killall qwen4-chat-server q4_64k_s40cache 2>/dev/null || true"
