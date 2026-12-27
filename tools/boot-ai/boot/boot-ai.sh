#!/system/bin/sh
# boot-ai.sh - start the rtwo local AI node at boot (Magisk service.d).
#
# Install as /data/adb/service.d/91-boot-ai.sh (root, mode 755).
# It waits for Android boot, starts llama-server-pager, starts the chat proxy,
# then starts the phone hotspot. It NEVER exits on a model/proxy error: the
# hotspot and adb-over-Wi-Fi still come up so the phone stays reachable.
#
# Every step is logged to $BOOT_AI_BASE/boot.log (default
# /data/local/tmp/boot-ai/boot.log). Read it from the PC with:
#   adb shell su -c 'cat /data/local/tmp/boot-ai/boot.log'
#   adb shell cat /data/local/tmp/boot-ai/boot.log       # world-readable
#
# Paths and commands can be overridden by a config file:
#   /data/local/tmp/boot-ai/config.sh  (copy of boot/config.example.sh)
# For PC tests, set BOOT_AI_BASE and BOOT_AI_CONFIG.
set +e
umask 022

BOOT_AI_BASE="${BOOT_AI_BASE:-/data/local/tmp/boot-ai}"
CONFIG_FILE="${BOOT_AI_CONFIG:-$BOOT_AI_BASE/config.sh}"
LOG="${BOOT_AI_LOG:-$BOOT_AI_BASE/boot.log}"
mkdir -p "$BOOT_AI_BASE" 2>/dev/null

log() {
  printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S' 2>/dev/null)" "$*" >> "$LOG" 2>/dev/null
  printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S' 2>/dev/null)" "$*"
}

log "=== boot-ai start (base=$BOOT_AI_BASE) ==="
# Env START_DELAY/WAIT_MAX override the config (for manual tests).
ENV_START_DELAY=${START_DELAY:-}
ENV_WAIT_MAX=${WAIT_MAX:-}
if [ -f "$CONFIG_FILE" ]; then
  . "$CONFIG_FILE"
  log "config: loaded $CONFIG_FILE"
else
  log "config: $CONFIG_FILE not found, using defaults"
fi
[ -n "$ENV_START_DELAY" ] && START_DELAY=$ENV_START_DELAY
[ -n "$ENV_WAIT_MAX" ] && WAIT_MAX=$ENV_WAIT_MAX

# --- defaults (config.sh overrides any of these) ---
QWEN_DIR=${QWEN_DIR:-/data/local/tmp/qwen4}
LLAMA_BIN=${LLAMA_BIN:-$QWEN_DIR/bin/llama-server-pager}
LLAMA_MODEL=${LLAMA_MODEL:-$QWEN_DIR/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf}
LLAMA_HOST=${LLAMA_HOST:-127.0.0.1}
LLAMA_PORT=${LLAMA_PORT:-8080}
LLAMA_CTX=${LLAMA_CTX:-16384}
LLAMA_CTK=${LLAMA_CTK:-q4_0}
LLAMA_CTV=${LLAMA_CTV:-q4_0}
LLAMA_THREADS=${LLAMA_THREADS:-4}
LLAMA_KV_PAGED=${LLAMA_KV_PAGED:-1}
LLAMA_KV_PAGED_INDEXER_COMPACT=${LLAMA_KV_PAGED_INDEXER_COMPACT:-1}
LLAMA_KV_PAGED_TOPK=${LLAMA_KV_PAGED_TOPK:-64}
LLAMA_KV_PAGED_SINK=${LLAMA_KV_PAGED_SINK:-4}
LLAMA_KV_PAGED_HOT_MB=${LLAMA_KV_PAGED_HOT_MB:-32}
LLAMA_KV_PAGED_INDEXER_HOT_MB=${LLAMA_KV_PAGED_INDEXER_HOT_MB:-16}
LLAMA_PAGER_LFU=${LLAMA_PAGER_LFU:-0}
LLAMA_EXPERT_PAGER_MB=${LLAMA_EXPERT_PAGER_MB:-2500}
LLAMA_EXPERT_PAGER_POLICY=${LLAMA_EXPERT_PAGER_POLICY:-lru}
LLAMA_EXPERT_PAGER_WORKERS=${LLAMA_EXPERT_PAGER_WORKERS:-8}
LLAMA_EXPERT_PAGER_DEBUG=${LLAMA_EXPERT_PAGER_DEBUG:-1}
API_KEY=${API_KEY:-}

PROXY_BIN=${PROXY_BIN:-$BOOT_AI_BASE/bin/boot-ai-proxy}
PROXY_LISTEN=${PROXY_LISTEN:-0.0.0.0:8000}
PROXY_TOKEN=${PROXY_TOKEN:-}
MAX_TOKENS=${MAX_TOKENS:-512}

HOTSPOT_SSID=${HOTSPOT_SSID:-}
HOTSPOT_PASS=${HOTSPOT_PASS:-}
HOTSPOT_SECURITY=${HOTSPOT_SECURITY:-wpa2}

ENABLE_ADB_TCP=${ENABLE_ADB_TCP:-1}

# Agent SSH door: off by default. Needs BOTH AGENT_SSH=1 and the flag file.
AGENT_SSH=${AGENT_SSH:-0}
AGENT_FLAG=${AGENT_FLAG:-/data/adb/boot-ai/agent.enable}
AGENT_PORT=${AGENT_PORT:-2222}
AGENT_HOME=${AGENT_HOME:-/data/adb/boot-ai}
SSHD_BIN=${SSHD_BIN:-$BOOT_AI_BASE/bin/dropbear}
SSH_HOST_KEY=${SSH_HOST_KEY:-/data/adb/boot-ai/ssh_host_key}
# Dropbear checks that every path part of authorized_keys is root-owned and not
# group/other writable. /data is system:system 771, so the keys are staged in a
# root-only directory on tmpfs and passed with -D.
AGENT_AUTH_DIR=${AGENT_AUTH_DIR:-/debug_ramdisk/rtwo-agent}

WAIT_MAX=${WAIT_MAX:-180}
START_DELAY=${START_DELAY:-12}

# Model watchdog: check every WATCHDOG_INTERVAL seconds, restart a dead server,
# at most WATCHDOG_MAX restarts in WATCHDOG_WINDOW seconds.
WATCHDOG=${WATCHDOG:-1}
WATCHDOG_INTERVAL=${WATCHDOG_INTERVAL:-30}
WATCHDOG_MAX=${WATCHDOG_MAX:-3}
WATCHDOG_WINDOW=${WATCHDOG_WINDOW:-3600}
# Hotspot watchdog: every HOTSPOT_CHECK_INTERVAL seconds, if wlan2 has no IPv4
# address, start the softap again and log it.
HOTSPOT_CHECK_INTERVAL=${HOTSPOT_CHECK_INTERVAL:-60}

LLAMA_PIDFILE="$BOOT_AI_BASE/llama.pid"
WATCHDOG_PIDFILE="$BOOT_AI_BASE/watchdog.pid"
WATCHDOG_STATE="$BOOT_AI_BASE/watchdog.restarts"
PROXY_PIDFILE="$BOOT_AI_BASE/proxy.pid"
AGENT_PIDFILE="$BOOT_AI_BASE/agent.pid"
LLAMA_LOG="${LLAMA_LOG:-$QWEN_DIR/boot-server.log}"
PROXY_LOG="${PROXY_LOG:-$BOOT_AI_BASE/proxy.log}"
AGENT_LOG="${AGENT_LOG:-$BOOT_AI_BASE/agent.log}"
START_LOG="${START_LOG:-$BOOT_AI_BASE/started.log}"

# --- helpers ---
stop_old() {
  pf=$1
  pat=$2
  [ -f "$pf" ] || return 0
  old=$(cat "$pf" 2>/dev/null)
  if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
    if [ -z "$pat" ] || grep -q "$pat" "/proc/$old/cmdline" 2>/dev/null; then
      kill "$old" 2>/dev/null
      sleep 1
      kill -9 "$old" 2>/dev/null
      log "old process pid $old stopped (match: $pat)"
    fi
  fi
  rm -f "$pf" 2>/dev/null
}

run_detached() {
  # run_detached <module> <logfile> <cmd...>
  _name=$1
  _logfile=$2
  shift 2
  if command -v setsid >/dev/null 2>&1; then
    setsid "$@" >> "$_logfile" 2>&1 < /dev/null &
  else
    "$@" >> "$_logfile" 2>&1 < /dev/null &
  fi
  echo $!
}

wait_boot() {
  i=0
  while [ "$(getprop sys.boot_completed 2>/dev/null | tr -d '\r')" != "1" ] && [ "$i" -lt "$WAIT_MAX" ]; do
    sleep 1
    i=$((i + 1))
  done
  if [ "$i" -ge "$WAIT_MAX" ]; then
    log "boot: WARNING sys.boot_completed != 1 after ${WAIT_MAX}s; continuing anyway"
  else
    log "boot: sys.boot_completed=1 after ${i}s"
  fi
  if [ "$START_DELAY" -gt 0 ] 2>/dev/null; then
    log "boot: waiting ${START_DELAY}s for late boot tuning (99-tuning.sh)"
    sleep "$START_DELAY"
  fi
}

start_model() {
  if [ ! -x "$LLAMA_BIN" ]; then
    log "model: SKIP, binary missing or not executable: $LLAMA_BIN"
    return 0
  fi
  if [ ! -f "$LLAMA_MODEL" ]; then
    log "model: SKIP, model file missing: $LLAMA_MODEL"
    return 0
  fi
  export LLAMA_MMAP_ADVICE=random
  export LLAMA_KV_PAGED
  export LLAMA_KV_PAGED_INDEXER_COMPACT
  export LLAMA_KV_PAGED_TOPK
  export LLAMA_KV_PAGED_SINK
  export LLAMA_KV_PAGED_HOT_MB
  export LLAMA_KV_PAGED_INDEXER_HOT_MB
  export LLAMA_PAGER_LFU
  export LLAMA_EXPERT_PAGER_MB
  export LLAMA_EXPERT_PAGER_POLICY
  export LLAMA_EXPERT_PAGER_WORKERS
  export LLAMA_EXPERT_PAGER_DEBUG
  set -- -m "$LLAMA_MODEL" \
    --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
    --perf --metrics \
    -c "$LLAMA_CTX" -ctk "$LLAMA_CTK" -ctv "$LLAMA_CTV" -t "$LLAMA_THREADS" -ngl 0 --fit off \
    --no-mmproj --no-warmup --reasoning off --no-reasoning-preserve \
    --host "$LLAMA_HOST" --port "$LLAMA_PORT" -np 1 --no-webui \
    --seed 1 --temp 0 --cache-ram 0 --no-cache-idle-slots
  if [ -n "$API_KEY" ]; then
    set -- "$@" --api-key "$API_KEY"
  fi
  (
    cd "$QWEN_DIR" 2>/dev/null || cd "$BOOT_AI_BASE"
    if command -v setsid >/dev/null 2>&1; then
      exec setsid "$LLAMA_BIN" "$@" >> "$LLAMA_LOG" 2>&1 < /dev/null
    else
      exec "$LLAMA_BIN" "$@" >> "$LLAMA_LOG" 2>&1 < /dev/null
    fi
  ) &
  pid=$!
  echo "$pid" > "$LLAMA_PIDFILE"
  echo -1000 > "/proc/$pid/oom_score_adj" 2>/dev/null
  log "model: started pid $pid bin=$LLAMA_BIN host=$LLAMA_HOST port=$LLAMA_PORT ctx=$LLAMA_CTX kv=$LLAMA_CTK/$LLAMA_CTV kv_paged=$LLAMA_KV_PAGED topk=$LLAMA_KV_PAGED_TOPK sink=$LLAMA_KV_PAGED_SINK hot=${LLAMA_KV_PAGED_HOT_MB}MB idx_hot=${LLAMA_KV_PAGED_INDEXER_HOT_MB}MB lfu=$LLAMA_PAGER_LFU threads=$LLAMA_THREADS cache=${LLAMA_EXPERT_PAGER_MB}MB policy=$LLAMA_EXPERT_PAGER_POLICY workers=$LLAMA_EXPERT_PAGER_WORKERS api_key=$([ -n "$API_KEY" ] && echo on || echo off)"
  log "model: log file $LLAMA_LOG"
  sleep 1
  if ! kill -0 "$pid" 2>/dev/null; then
    log "model: WARNING process is not running 1s after start (see $LLAMA_LOG)"
  fi
}

start_proxy() {
  if [ ! -x "$PROXY_BIN" ]; then
    log "proxy: SKIP, binary missing or not executable: $PROXY_BIN"
    return 0
  fi
  set -- -listen "$PROXY_LISTEN" -upstream "http://127.0.0.1:$LLAMA_PORT" -max-tokens "$MAX_TOKENS"
  if [ -n "$PROXY_TOKEN" ]; then
    set -- "$@" -token "$PROXY_TOKEN"
  fi
  if [ -n "$API_KEY" ]; then
    set -- "$@" -upstream-key "$API_KEY"
  fi
  pid=$(run_detached proxy "$PROXY_LOG" "$PROXY_BIN" "$@")
  echo "$pid" > "$PROXY_PIDFILE"
  log "proxy: started pid $pid listen=$PROXY_LISTEN upstream=http://127.0.0.1:$LLAMA_PORT token=$([ -n "$PROXY_TOKEN" ] && echo on || echo off) max_tokens=$MAX_TOKENS"
  log "proxy: log file $PROXY_LOG"
  sleep 1
  if ! kill -0 "$pid" 2>/dev/null; then
    log "proxy: WARNING process is not running 1s after start (see $PROXY_LOG)"
  fi
}

start_hotspot() {
  if [ -z "$HOTSPOT_SSID" ] || [ -z "$HOTSPOT_PASS" ]; then
    log "hotspot: SKIP, HOTSPOT_SSID/HOTSPOT_PASS not set in config"
    return 0
  fi
  # Android 16 decides the idle softap shutdown from the stored
  # SoftApConfiguration (AutoShutdownEnabled in
  # /data/misc/apexdata/com.android.wifi/WifiConfigStoreSoftAp.xml), not from
  # Settings.Global soft_ap_timeout_enabled. cmd wifi start-softap has no flag
  # for it. README section 2.8 has the real fix: set AutoShutdownEnabled=false
  # in the stored config and reboot. The 60 s hotspot watchdog is the backup.
  store=/data/misc/apexdata/com.android.wifi/WifiConfigStoreSoftAp.xml
  auto=$(sed -n 's/.*name="AutoShutdownEnabled" value="\([a-z]*\)".*/\1/p' "$store" 2>/dev/null)
  log "hotspot: stored softap AutoShutdownEnabled=${auto:-unknown} (timer from SoftApConfiguration; see README 2.8)"
  out=$(cmd wifi start-softap "$HOTSPOT_SSID" "$HOTSPOT_SECURITY" "$HOTSPOT_PASS" 2>&1)
  rc=$?
  log "hotspot: cmd wifi start-softap ssid=$HOTSPOT_SSID security=$HOTSPOT_SECURITY rc=$rc out=$(printf '%s' "$out" | tr '\n' ' ')"
  sleep 2
  ip -4 addr 2>&1 | while IFS= read -r line; do log "addr: $line"; done
  cmd wifi status 2>&1 | while IFS= read -r line; do log "wifi: $line"; done
  return 0
}

enable_adb_tcp() {
  if [ "$ENABLE_ADB_TCP" != "1" ]; then
    log "adb-tcp: off (ENABLE_ADB_TCP=$ENABLE_ADB_TCP)"
    return 0
  fi
  setprop service.adb.tcp.port 5555 2>>"$LOG"
  rc=$?
  stop adbd >> "$LOG" 2>&1
  start adbd >> "$LOG" 2>&1
  log "adb-tcp: port 5555 rc=$rc (adb RSA auth is still required; turn off with ENABLE_ADB_TCP=0)"
  return 0
}

trim_services() {
  # Headless node trim (2026-12-27): stop camera HAL and cellular daemons.
  # Wi-Fi, hotspot, adb-tcp and the :8090 server are not touched.
  for svc in vendor.camera-provider vendor.camera-provider-2-4-ext cameraserver \
             motorola.hardware.camera.desktop@2.0-service \
             vendor.mot.camera.desktop-hal-2-0 \
             vendor.qcrild vendor.qcrild2 vendor.qcrild3 vendor.imsdaemon \
             vendor.ims-dataservice-daemon vendor.ims_rtp_daemon vendor.modemManager; do
    setprop ctl.stop "$svc" 2>/dev/null
  done
  for pat in llama-server-pager boot-ai-proxy; do
    pkill -9 -f "$pat" 2>/dev/null
    pkill -9 -x "$pat" 2>/dev/null
  done
  rm -f "$LLAMA_PIDFILE" "$PROXY_PIDFILE" 2>/dev/null
  log "trim: stopped camera/cellular daemons; old llama/proxy kept off"
  return 0
}

start_qwen_server() {
  if [ -x /data/local/tmp/qwen4chat/start.sh ]; then
    SU_BIN=/debug_ramdisk/su
    [ -x "$SU_BIN" ] || SU_BIN=su
    out=$($SU_BIN 2000 -c 'LLAMA_CTX=16384 Q4_KV=q8_0 /data/local/tmp/qwen4chat/start.sh' 2>&1)
    log "qwen4: start.sh rc=$? out=$(printf '%s' "$out" | tr '\n' ' ')"
  else
    log "qwen4: SKIP, start.sh missing"
  fi
  return 0
}

start_agent() {
  if [ "$AGENT_SSH" != "1" ]; then
    log "agent-ssh: off (AGENT_SSH=$AGENT_SSH)"
    return 0
  fi
  if [ ! -f "$AGENT_FLAG" ]; then
    log "agent-ssh: off (flag file absent: $AGENT_FLAG)"
    return 0
  fi
  if [ ! -x "$SSHD_BIN" ]; then
    log "agent-ssh: SKIP, sshd not executable: $SSHD_BIN"
    return 0
  fi
  if [ ! -f "$SSH_HOST_KEY" ]; then
    log "agent-ssh: SKIP, host key missing: $SSH_HOST_KEY"
    return 0
  fi
  if [ ! -f "$AGENT_HOME/.ssh/authorized_keys" ]; then
    log "agent-ssh: SKIP, no authorized_keys at $AGENT_HOME/.ssh/authorized_keys"
    return 0
  fi
  # This Android image has an empty /system/etc/passwd, so Dropbear cannot
  # look up root's home or shell. Bind-mount a small passwd entry if root is
  # missing.
  if ! grep -q '^root:' /system/etc/passwd /etc/passwd 2>/dev/null; then
    printf 'root:x:0:0:root:%s:/system/bin/sh\n' "$AGENT_HOME" > "$AGENT_HOME/passwd" 2>/dev/null
    chmod 644 "$AGENT_HOME/passwd" 2>/dev/null
    if mount --bind "$AGENT_HOME/passwd" /system/etc/passwd 2>"$AGENT_LOG"; then
      log "agent-ssh: passwd root entry mounted on /system/etc/passwd (home=$AGENT_HOME)"
    else
      log "agent-ssh: WARNING passwd bind mount failed (see $AGENT_LOG)"
    fi
  fi
  # Dropbear rejects authorized_keys under /data (owned system:system 771).
  mkdir -p "$AGENT_AUTH_DIR" 2>/dev/null
  chmod 700 "$AGENT_AUTH_DIR" 2>/dev/null
  cat "$AGENT_HOME/.ssh/authorized_keys" > "$AGENT_AUTH_DIR/authorized_keys" 2>/dev/null
  chmod 600 "$AGENT_AUTH_DIR/authorized_keys" 2>/dev/null
  chmod 600 "$SSH_HOST_KEY" "$AGENT_HOME/.ssh/authorized_keys" 2>/dev/null
  log "agent-ssh: authorized_keys staged at $AGENT_AUTH_DIR/authorized_keys"
  pid=$(run_detached agent "$AGENT_LOG" env HOME="$AGENT_HOME" "$SSHD_BIN" -F -E -p "$AGENT_PORT" -s -D "$AGENT_AUTH_DIR" -r "$SSH_HOST_KEY")
  echo "$pid" > "$AGENT_PIDFILE"
  log "agent-ssh: started pid $pid port=$AGENT_PORT key-only flag=$AGENT_FLAG keys=$AGENT_HOME/.ssh/authorized_keys"
  log "agent-ssh: log file $AGENT_LOG"
  sleep 1
  if ! kill -0 "$pid" 2>/dev/null; then
    log "agent-ssh: WARNING process is not running 1s after start (see $AGENT_LOG)"
  fi
}

write_summary() {
  {
    printf 'time=%s\n' "$(date '+%Y-%m-%d %H:%M:%S' 2>/dev/null)"
    printf 'model_pid=%s model_alive=%s\n' "$(cat "$LLAMA_PIDFILE" 2>/dev/null)" "$(p=$(cat "$LLAMA_PIDFILE" 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null && echo 1 || echo 0)"
    printf 'proxy_pid=%s proxy_alive=%s\n' "$(cat "$PROXY_PIDFILE" 2>/dev/null)" "$(p=$(cat "$PROXY_PIDFILE" 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null && echo 1 || echo 0)"
    printf 'agent_pid=%s agent_alive=%s\n' "$(cat "$AGENT_PIDFILE" 2>/dev/null)" "$(p=$(cat "$AGENT_PIDFILE" 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null && echo 1 || echo 0)"
    printf 'proxy_url=http://<phone-ip>:8000/\n'
  } > "$START_LOG" 2>/dev/null
  chmod 644 "$LOG" "$START_LOG" "$PROXY_LOG" "$AGENT_LOG" 2>/dev/null
}

start_watchdog() {
  if [ "$WATCHDOG" != "1" ]; then
    log "watchdog: off (WATCHDOG=$WATCHDOG)"
    return 0
  fi
  if command -v setsid >/dev/null 2>&1; then
    setsid sh "$0" --watchdog >> /dev/null 2>>"$LOG" < /dev/null &
  else
    sh "$0" --watchdog >> /dev/null 2>>"$LOG" < /dev/null &
  fi
  echo $! > "$WATCHDOG_PIDFILE"
  log "watchdog: started pid $! model interval=${WATCHDOG_INTERVAL}s max=${WATCHDOG_MAX} in ${WATCHDOG_WINDOW}s; hotspot interval=${HOTSPOT_CHECK_INTERVAL}s"
  return 0
}

watchdog_loop() {
  if [ -f "$WATCHDOG_PIDFILE" ]; then
    cur=$(cat "$WATCHDOG_PIDFILE" 2>/dev/null)
    if [ -n "$cur" ] && [ "$cur" != "$$" ]; then
      log "watchdog: pid file says $cur, not $$; exiting"
      exit 0
    fi
  fi
  log "watchdog: loop pid $$ started (hotspot check every ${HOTSPOT_CHECK_INTERVAL}s)"
  limited_logged=0
  last_hotspot=$(date +%s 2>/dev/null)
  [ -n "$last_hotspot" ] || last_hotspot=0
  while :; do
    sleep "$WATCHDOG_INTERVAL"
    cur=$(cat "$WATCHDOG_PIDFILE" 2>/dev/null)
    if [ -n "$cur" ] && [ "$cur" != "$$" ]; then
      log "watchdog: pid file replaced by $cur; exiting"
      exit 0
    fi
    now=$(date +%s 2>/dev/null)
    if [ -n "$now" ] && [ -n "$HOTSPOT_SSID" ] && [ -n "$HOTSPOT_PASS" ] && [ $((now - last_hotspot)) -ge "$HOTSPOT_CHECK_INTERVAL" ]; then
      last_hotspot=$now
      if ! ip -4 addr show wlan2 2>/dev/null | grep -q 'inet '; then
        log "watchdog: hotspot wlan2 is down; restarting softap"
        start_hotspot
      fi
    fi
    # Model watchdog disabled (2026-12-27 memory trim): the old :8080
    # llama-server-pager and boot-ai-proxy must never start again.
    # Hotspot watchdog above stays active.
  done
}

# Watchdog mode: run the check loop only.
if [ "$1" = "--watchdog" ]; then
  watchdog_loop
  exit 0
fi

# --- main: hotspot, adb-tcp, qwen4 :8090 and hotspot watchdog; fail-safe ---
# The old :8080 llama-server-pager and :8000 boot-ai-proxy are intentionally
# never started again (2026-12-27 memory trim).
WAIT_START=$(date +%s 2>/dev/null)
wait_boot
stop_old "$WATCHDOG_PIDFILE" ""
stop_old "$LLAMA_PIDFILE" "llama-server"
stop_old "$PROXY_PIDFILE" "boot-ai-proxy"
stop_old "$AGENT_PIDFILE" "dropbear"
start_hotspot || log "hotspot: start returned error (continuing)"
enable_adb_tcp || log "adb-tcp: start returned error (continuing)"
start_agent || log "agent-ssh: start returned error (continuing)"
start_qwen_server || log "qwen4: start returned error (continuing)"
trim_services || log "trim: returned error (continuing)"
rm -f "$WATCHDOG_STATE" 2>/dev/null
start_watchdog || log "watchdog: start returned error (continuing)"

# Summary line for quick checks after a blind reboot.
write_summary
log "=== boot-ai done (summary: $START_LOG) ==="
exit 0
