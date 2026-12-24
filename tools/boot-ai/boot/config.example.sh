# Copy to /data/local/tmp/boot-ai/config.sh on the phone (root-owned, 644).
# boot-ai.sh sources this file as root. Keep it simple: KEY=value lines.

# --- model server (Qwen4-35B-A3B, measured 6.0 tok/s settings) ---
QWEN_DIR=/data/local/tmp/qwen4
LLAMA_BIN=/data/local/tmp/qwen4/bin/llama-server-pager
LLAMA_MODEL=/data/local/tmp/qwen4/models/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
LLAMA_HOST=127.0.0.1
LLAMA_PORT=8080
# 12288 holds the tested 9.1k-token chat with headroom. 16k is out as a safe
# default after the 8k chat memory test (trimmed cache still leaves little RAM).
LLAMA_CTX=12288
LLAMA_CTK=q4_0
LLAMA_CTV=q4_0
LLAMA_THREADS=4
# Paged q4_0 KV (phone KV results: 16k is the safe full-context limit).
LLAMA_KV_PAGED=1
LLAMA_KV_PAGED_INDEXER_COMPACT=1
LLAMA_KV_PAGED_TOPK=64
LLAMA_KV_PAGED_SINK=4
LLAMA_KV_PAGED_HOT_MB=16
LLAMA_KV_PAGED_INDEXER_HOT_MB=8
LLAMA_PAGER_LFU=0
# Trimmed from 2500 after the 8k chat memory test (2000 holds 9.1k with 0 LMK).
LLAMA_EXPERT_PAGER_MB=2000
LLAMA_EXPERT_PAGER_POLICY=lru
LLAMA_EXPERT_PAGER_WORKERS=8
LLAMA_EXPERT_PAGER_DEBUG=1
# Optional key between the proxy and llama-server (passed as --api-key).
API_KEY=

# --- chat proxy ---
PROXY_BIN=/data/local/tmp/boot-ai/bin/boot-ai-proxy
PROXY_LISTEN=0.0.0.0:8000
# Optional token clients must present at the proxy. Empty = off (default).
PROXY_TOKEN=
MAX_TOKENS=512

# --- phone hotspot (required for the pocket setup) ---
# Use at least 8 characters for the password. Empty = hotspot step skipped.
HOTSPOT_SSID=
HOTSPOT_PASS=
HOTSPOT_SECURITY=wpa2
# Hotspot watchdog: every HOTSPOT_CHECK_INTERVAL seconds, start the softap
# again if wlan2 has no IPv4 address. The idle auto-off timer comes from
# AutoShutdownEnabled in the stored SoftApConfiguration (see README 2.8:
# set it false in WifiConfigStoreSoftAp.xml and reboot). The watchdog is the
# backup if the hotspot is gone.
HOTSPOT_CHECK_INTERVAL=60

# Keep adb reachable over the hotspot after a blind reboot (adb RSA auth).
ENABLE_ADB_TCP=1

# --- agent SSH door: OFF by default ---
# The door opens only when AGENT_SSH=1 AND the flag file exists.
AGENT_SSH=0
AGENT_FLAG=/data/adb/boot-ai/agent.enable
AGENT_PORT=2222
AGENT_HOME=/data/adb/boot-ai
SSHD_BIN=/data/local/tmp/boot-ai/bin/dropbear
SSH_HOST_KEY=/data/adb/boot-ai/ssh_host_key
# Dropbear needs authorized_keys on a root-owned, not group/other-writable path
# (/data is system:system 771), so the script stages a copy here and uses -D.
AGENT_AUTH_DIR=/debug_ramdisk/rtwo-agent

# Model watchdog: check the server every WATCHDOG_INTERVAL seconds and restart
# it if it is gone, at most WATCHDOG_MAX restarts in WATCHDOG_WINDOW seconds.
WATCHDOG=1
WATCHDOG_INTERVAL=30
WATCHDOG_MAX=3
WATCHDOG_WINDOW=3600

# Wait after sys.boot_completed before starting (lets 99-tuning.sh apply).
START_DELAY=12
