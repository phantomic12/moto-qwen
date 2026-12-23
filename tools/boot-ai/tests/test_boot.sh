#!/bin/sh
# PC test for boot/boot-ai.sh using command stubs. No phone is touched.
# Usage: sh tools/boot-ai/tests/test_boot.sh
set -u

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
script="$root/boot/boot-ai.sh"
tmp=$(mktemp -d)
trap 'cleanup' EXIT INT TERM

fails=0
passes=0

ok() { passes=$((passes + 1)); echo "ok - $1"; }
bad() { fails=$((fails + 1)); echo "FAIL - $1"; }
check() { # check <desc> <file> <pattern>
  if grep -q -e "$3" "$2" 2>/dev/null; then ok "$1"; else bad "$1 (missing '$3' in $2)"; fi
}

cleanup() {
  for pf in "$tmp"/run*/boot-ai/*.pid; do
    [ -f "$pf" ] || continue
    p=$(cat "$pf" 2>/dev/null)
    [ -n "$p" ] && kill "$p" 2>/dev/null
    [ -n "$p" ] && kill -9 "$p" 2>/dev/null
  done
  rm -rf "$tmp"
}

# --- stubs shared by all cases ---
stub="$tmp/stub"
mkdir -p "$stub"
cat > "$stub/getprop" <<'EOF'
#!/bin/sh
echo 1
EOF
cat > "$stub/cmd" <<'EOF'
#!/bin/sh
echo "cmd $*" >> "$CALLS"
case "$*" in
  *start-softap*) : > "$HOTSPOT_STATE" ;;
esac
echo "SoftAP started"
exit 0
EOF
cat > "$stub/ip" <<'EOF'
#!/bin/sh
echo "ip $*" >> "$CALLS"
case "$*" in
  *wlan2*)
    if [ -f "$HOTSPOT_STATE" ]; then
      echo "4: wlan2    inet 10.0.0.1/24 scope global wlan2"
    fi
    ;;
  *)
    echo "3: wlan0    inet 192.168.43.1/24 scope global wlan0"
    ;;
esac
exit 0
EOF
cat > "$stub/settings" <<'EOF'
#!/bin/sh
echo "settings $*" >> "$CALLS"
case "$*" in
  "get global soft_ap_timeout_enabled") echo 0 ;;
esac
exit 0
EOF
cat > "$stub/mount" <<'EOF'
#!/bin/sh
echo "mount $*" >> "$CALLS"
exit 0
EOF
cat > "$stub/setprop" <<'EOF'
#!/bin/sh
echo "setprop $*" >> "$CALLS"
EOF
cat > "$stub/stop" <<'EOF'
#!/bin/sh
echo "stop $*" >> "$CALLS"
EOF
cat > "$stub/start" <<'EOF'
#!/bin/sh
echo "start $*" >> "$CALLS"
EOF
chmod +x "$stub"/*

make_fake_bin() { # make_fake_bin <path> <tag>
  cat > "$1" <<EOF
#!/bin/sh
echo "$2 args: \$*" >> "\$CALLS"
env | grep -E '^(LLAMA_|HOME=)' | sort >> "\$CALLS"
sleep 30
EOF
  chmod +x "$1"
}

run_case() { # run_case <name> <config extra lines...>
  name=$1
  shift
  dir="$tmp/run-$name"
  mkdir -p "$dir/boot-ai/bin" "$dir/boot-ai/.ssh" "$dir/qwen4/bin" "$dir/qwen4/models"
  CALLS="$dir/calls.log"
  HOTSPOT_STATE="$dir/hotspot.up"
  : > "$CALLS"
  rm -f "$HOTSPOT_STATE"
  export CALLS HOTSPOT_STATE
  touch "$dir/qwen4/models/model.gguf"
  make_fake_bin "$dir/qwen4/bin/llama-server-pager" "llama"
  make_fake_bin "$dir/boot-ai/bin/boot-ai-proxy" "proxy"
  make_fake_bin "$dir/boot-ai/bin/dropbear" "dropbear"
  touch "$dir/boot-ai/ssh_host_key"
  echo "ssh-rsa AAAA test" > "$dir/boot-ai/.ssh/authorized_keys"
  cat > "$dir/config.sh" <<EOF
QWEN_DIR=$dir/qwen4
LLAMA_BIN=$dir/qwen4/bin/llama-server-pager
LLAMA_MODEL=$dir/qwen4/models/model.gguf
PROXY_BIN=$dir/boot-ai/bin/boot-ai-proxy
HOTSPOT_SSID=PhoneAI
HOTSPOT_PASS=testpass123
SSHD_BIN=$dir/boot-ai/bin/dropbear
SSH_HOST_KEY=$dir/boot-ai/ssh_host_key
AGENT_HOME=$dir/boot-ai
AGENT_FLAG=$dir/boot-ai/agent.enable
AGENT_AUTH_DIR=$dir/agent-auth
START_DELAY=0
WAIT_MAX=2
$*
EOF
  PATH="$stub:$PATH" BOOT_AI_BASE="$dir/boot-ai" BOOT_AI_CONFIG="$dir/config.sh" \
    sh "$script" > "$dir/stdout.log" 2>&1
  rc=$?
  if [ "$rc" = 0 ]; then ok "$name: exit 0"; else bad "$name: exit $rc"; fi
}

# Case 1: normal boot.
run_case normal
d="$tmp/run-normal"
check "normal: model started" "$d/calls.log" "llama args: .*--port 8080"
check "normal: pager env set" "$d/calls.log" "LLAMA_EXPERT_PAGER_MB=2500"
check "normal: pager policy set" "$d/calls.log" "LLAMA_EXPERT_PAGER_POLICY=lru"
check "normal: kv paged env set" "$d/calls.log" "LLAMA_KV_PAGED=1"
check "normal: kv topk set" "$d/calls.log" "LLAMA_KV_PAGED_TOPK=64"
check "normal: lfu off" "$d/calls.log" "LLAMA_PAGER_LFU=0"
check "normal: kv q4_0 flags" "$d/calls.log" "-ctk q4_0 -ctv q4_0"
check "normal: ctx 16384" "$d/calls.log" "-c 16384"
check "normal: reasoning off fully" "$d/calls.log" "--reasoning off --no-reasoning-preserve"
check "normal: proxy started" "$d/calls.log" "proxy args: .*-listen 0.0.0.0:8000"
check "normal: hotspot after proxy" "$d/calls.log" "cmd wifi start-softap PhoneAI wpa2 testpass123"
check "normal: soft_ap_timeout_enabled set" "$d/calls.log" "settings put global soft_ap_timeout_enabled 0"
check "normal: hotspot setting logged" "$d/boot-ai/boot.log" "soft_ap_timeout_enabled=0"
check "normal: adb tcp on" "$d/calls.log" "setprop service.adb.tcp.port 5555"
check "normal: agent off by default" "$d/boot-ai/boot.log" "agent-ssh: off (AGENT_SSH=0)"
check "normal: summary written" "$d/boot-ai/started.log" "model_alive=1"
if awk '/llama args/{l=NR} /proxy args/{p=NR} /cmd wifi start-softap/{h=NR} END{exit !(l&&p&&h&&l<p&&p<h)}' "$d/calls.log"; then
  ok "normal: order is model -> proxy -> hotspot"
else
  bad "normal: order is model -> proxy -> hotspot"
fi

# Case 2: missing model binary; hotspot must still start.
run_case failmodel 'LLAMA_BIN=/nonexistent/llama-server-pager'
d="$tmp/run-failmodel"
check "failmodel: model skipped in log" "$d/boot-ai/boot.log" "model: SKIP, binary missing"
check "failmodel: proxy still started" "$d/calls.log" "proxy args:"
check "failmodel: hotspot still starts" "$d/calls.log" "cmd wifi start-softap PhoneAI"
check "failmodel: summary has model_alive=0" "$d/boot-ai/started.log" "model_alive=0"

# Case 3: model path config missing (config uses default phone path) - skip checked via missing model file too.
run_case failmodel2 'LLAMA_MODEL=/nonexistent/model.gguf'
d="$tmp/run-failmodel2"
check "failmodel2: missing model file skipped" "$d/boot-ai/boot.log" "model: SKIP, model file missing"
check "failmodel2: hotspot still starts" "$d/calls.log" "cmd wifi start-softap PhoneAI"

# Case 4: agent door stays shut when AGENT_SSH=1 but flag is absent.
run_case agentnoflag 'AGENT_SSH=1'
d="$tmp/run-agentnoflag"
check "agentnoflag: flag absent blocks sshd" "$d/boot-ai/boot.log" "agent-ssh: off (flag file absent"
if grep -q "dropbear args" "$d/calls.log"; then bad "agentnoflag: dropbear ran"; else ok "agentnoflag: no dropbear process"; fi

# Case 5: agent door stays shut when flag exists but AGENT_SSH=0 (default).
run_case agentdisabled 'AGENT_SSH=0'
d="$tmp/run-agentdisabled"
touch "$d/boot-ai/agent.enable"
# Re-run with the flag present in the same dir (previous pids are stopped by the script).
CALLS="$d/calls.log"; export CALLS
PATH="$stub:$PATH" BOOT_AI_BASE="$d/boot-ai" BOOT_AI_CONFIG="$d/config.sh" sh "$script" > "$d/stdout2.log" 2>&1
check "agentdisabled: AGENT_SSH=0 blocks sshd even with flag" "$d/boot-ai/boot.log" "agent-ssh: off (AGENT_SSH=0)"
if grep -q "dropbear args" "$d/calls.log"; then bad "agentdisabled: dropbear ran"; else ok "agentdisabled: no dropbear process"; fi

# Case 6: agent door opens only with both switches, key-only, on its port.
run_case agenton 'AGENT_SSH=1'
d="$tmp/run-agenton"
touch "$d/boot-ai/agent.enable"
CALLS="$d/calls.log"; export CALLS
PATH="$stub:$PATH" BOOT_AI_BASE="$d/boot-ai" BOOT_AI_CONFIG="$d/config.sh" sh "$script" > "$d/stdout2.log" 2>&1
check "agenton: sshd started" "$d/calls.log" "dropbear args: .*-F -E -p 2222 -s -D .* -r"
check "agenton: HOME is agent dir" "$d/calls.log" "HOME=$d/boot-ai"
check "agenton: log says started" "$d/boot-ai/boot.log" "agent-ssh: started"
check "agenton: authorized_keys staged" "$d/agent-auth/authorized_keys" "ssh-rsa AAAA test"
check "agenton: staging logged" "$d/boot-ai/boot.log" "authorized_keys staged at $d/agent-auth/authorized_keys"

# Case 7: watchdog restarts a dead model and logs it.
run_case watchdog 'WATCHDOG=1 WATCHDOG_INTERVAL=1 WATCHDOG_MAX=3 WATCHDOG_WINDOW=60'
d="$tmp/run-watchdog"
check "watchdog: started" "$d/boot-ai/boot.log" "watchdog: started"
old_pid=$(cat "$d/boot-ai/llama.pid" 2>/dev/null)
kill "$old_pid" 2>/dev/null
new_pid=""
for i in 1 2 3 4 5 6 7 8; do
  sleep 1
  p=$(cat "$d/boot-ai/llama.pid" 2>/dev/null)
  if [ -n "$p" ] && [ "$p" != "$old_pid" ] && kill -0 "$p" 2>/dev/null; then new_pid=$p; break; fi
done
if [ -n "$new_pid" ]; then ok "watchdog: model restarted with new pid"; else bad "watchdog: model restarted with new pid"; fi
check "watchdog: restart logged" "$d/boot-ai/boot.log" "watchdog: model pid $old_pid is gone; restart 1/3"
check "watchdog: start logged again" "$d/boot-ai/boot.log" "model: started pid $new_pid"
check "watchdog: restart timestamp saved" "$d/boot-ai/watchdog.restarts" "^[0-9]"

# Case 8: watchdog stays off when WATCHDOG=0.
run_case nowatchdog 'WATCHDOG=0'
d="$tmp/run-nowatchdog"
check "nowatchdog: logged off" "$d/boot-ai/boot.log" "watchdog: off (WATCHDOG=0)"
if [ -f "$d/boot-ai/watchdog.pid" ]; then bad "nowatchdog: no watchdog pidfile"; else ok "nowatchdog: no watchdog pidfile"; fi

# Case 9: hotspot watchdog restarts softap when wlan2 disappears.
run_case hotwatch 'WATCHDOG=1 WATCHDOG_INTERVAL=1 WATCHDOG_MAX=3 WATCHDOG_WINDOW=60 HOTSPOT_CHECK_INTERVAL=1'
d="$tmp/run-hotwatch"
check "hotwatch: initial hotwatch log" "$d/boot-ai/boot.log" "hotspot check every 1s"
rm -f "$d/hotspot.up"
restarted=0
for i in 1 2 3 4 5 6 7 8 9 10; do
  sleep 1
  if [ -f "$d/hotspot.up" ] && grep -q "watchdog: hotspot wlan2 is down; restarting softap" "$d/boot-ai/boot.log" 2>/dev/null; then restarted=1; break; fi
done
if [ "$restarted" = 1 ]; then ok "hotwatch: hotspot restarted after wlan2 gone"; else bad "hotwatch: hotspot restarted after wlan2 gone"; fi
check "hotwatch: restart logged" "$d/boot-ai/boot.log" "watchdog: hotspot wlan2 is down; restarting softap"
cnt=$(grep -c "cmd wifi start-softap PhoneAI wpa2 testpass123" "$d/calls.log" 2>/dev/null)
if [ "$cnt" -ge 2 ]; then ok "hotwatch: start-softap ran again (count=$cnt)"; else bad "hotwatch: start-softap ran again (count=$cnt)"; fi

echo "passes=$passes fails=$fails"
[ "$fails" = 0 ]
