#!/system/bin/sh
# minimal CPU frequency sampler: uptime + cluster frequencies + free RAM
LOG=/data/local/tmp/qwen4/freq.log
: > $LOG
i=0
while [ $i -lt 90 ]; do
  echo "$(cut -d' ' -f1 /proc/uptime) $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq) $(cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_cur_freq) $(cat /sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq)" >> $LOG
  i=$((i+1))
  sleep 1
done
