#!/system/bin/sh
# Root helper for clock/charge control during bench sessions.
# Reads one line from /data/local/tmp/q4clock/req:
#   set <little_khz> <mid_khz> <cpu7_khz> <charge_limit>
#   quit
# Writes result to /data/local/tmp/q4clock/ack.
DIR=/data/local/tmp/q4clock
while true; do
  if [ -f "$DIR/req" ]; then
    cmd=$(cat "$DIR/req")
    rm -f "$DIR/req"
    case "$cmd" in
      quit)
        echo "ok quit" > "$DIR/ack.tmp"
        chmod 666 "$DIR/ack.tmp"
        mv "$DIR/ack.tmp" "$DIR/ack"
        exit 0
        ;;
      set\ *)
        set -- $cmd
        L=$2; M=$3; P=$4; C=$5
        for c in 0 1 2; do echo "$L" > "/sys/devices/system/cpu/cpu$c/cpufreq/scaling_max_freq"; done
        for c in 3 4 5 6; do echo "$M" > "/sys/devices/system/cpu/cpu$c/cpufreq/scaling_max_freq"; done
        echo "$P" > /sys/devices/system/cpu/cpu7/cpufreq/scaling_max_freq
        echo "$C" > /sys/class/power_supply/battery/charge_control_limit
        caps=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq),$(cat /sys/devices/system/cpu/cpu3/cpufreq/scaling_max_freq),$(cat /sys/devices/system/cpu/cpu7/cpufreq/scaling_max_freq)
        ch=$(cat /sys/class/power_supply/battery/charge_control_limit)
        echo "ok $cmd caps=$caps charge=$ch" > "$DIR/ack.tmp"
        chmod 666 "$DIR/ack.tmp"
        mv "$DIR/ack.tmp" "$DIR/ack"
        ;;
      *)
        echo "err unknown $cmd" > "$DIR/ack.tmp"
        chmod 666 "$DIR/ack.tmp"
        mv "$DIR/ack.tmp" "$DIR/ack"
        ;;
    esac
  fi
  sleep 0.3
done
