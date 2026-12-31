#!/system/bin/sh
# Optional cpu7 clock cap for sustained sessions. Default is OFF (stock clocks).
# Must run as root (for example: su -c 'sh /data/local/tmp/qwen4chat/clock_cap.sh --cpu7-2592').
#
# Exact sysfs writes:
#   cap ON  (--cpu7-2592 | on):
#     cpu0-2 scaling_max_freq = 2016000 (stock max, little cluster)
#     cpu3-6 scaling_max_freq = 2803200 (stock max, mid cluster, unharmed)
#     cpu7   scaling_max_freq = 2592000 (2,592 MHz step; 2,688 MHz is not an
#                                      available OPP and the kernel rounds down)
#   cap OFF (--restore | off):
#     cpu0-2 scaling_max_freq = 2016000
#     cpu3-6 scaling_max_freq = 2803200
#     cpu7   scaling_max_freq = 3187200 (stock hardware max)
#
# The cap is intentionally not applied by start.sh: sysfs clock writes need
# root, and production must stay uncapped unless this flag is run explicitly.
set -eu
set_max() {
  c="$1"; f="$2"
  echo "$f" > "/sys/devices/system/cpu/cpu$c/cpufreq/scaling_max_freq"
}
caps() {
  printf 'caps=%s,%s,%s\n' \
    "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq)" \
    "$(cat /sys/devices/system/cpu/cpu3/cpufreq/scaling_max_freq)" \
    "$(cat /sys/devices/system/cpu/cpu7/cpufreq/scaling_max_freq)"
}
case "${1:-status}" in
  --cpu7-2592|on)
    for c in 0 1 2; do set_max "$c" 2016000; done
    for c in 3 4 5 6; do set_max "$c" 2803200; done
    set_max 7 2592000
    caps
    ;;
  --restore|off)
    for c in 0 1 2; do set_max "$c" 2016000; done
    for c in 3 4 5 6; do set_max "$c" 2803200; done
    set_max 7 3187200
    caps
    ;;
  --status|status)
    caps
    ;;
  *)
    echo "usage: $0 [--cpu7-2592|--restore|--status]" >&2
    exit 2
    ;;
esac
