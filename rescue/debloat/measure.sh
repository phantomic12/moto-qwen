#!/bin/sh
# Measure the phone the same way on every run.
# Run this on the host that owns the phone's USB (for example Fedora):
#   sh rescue/debloat/measure.sh [--no-reboot] [--raw DIR] [--after-apps]
# It reboots the phone (unless --no-reboot), waits for the home screen,
# waits 2 minutes idle, measures, runs cold and warm app launches, and
# prints key=value lines. With --raw DIR it saves raw dumps there.
# With --after-apps it also measures RAM and warm launches after opening
# a few apps and leaving them in the background.
set -u

SER="${SERIAL:-PHONE_SERIAL}"
ADB="${ADB:-adb}"
DO_REBOOT=1
RAW=""
AFTER_APPS=0
while [ $# -gt 0 ]; do
  case "$1" in
    --no-reboot) DO_REBOOT=0 ;;
    --raw) shift; RAW="${1:-}" ;;
    --after-apps) AFTER_APPS=1 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
  shift
done

A="$ADB -s $SER"
now() { date +%s; }
focus_is_launcher() {
  _f=$($A shell "dumpsys window | grep -m1 mCurrentFocus" 2>/dev/null | tr -d '\r')
  case "$_f" in *[Ll]auncher*) return 0 ;; esac
  return 1
}

# Warm launch: app process is already running. One start to make sure it
# is warm, then 10 rounds of HOME and am start -W. Prints the median TotalTime.
warm_median() {   # warm_median <label> <pkg> <component>
  _label="$1"; _pkg="$2"; _comp="$3"
  $A shell "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard" >/dev/null 2>&1
  $A shell "am start -W -n $_comp" >/dev/null 2>&1
  $A shell "input keyevent KEYCODE_HOME" >/dev/null 2>&1
  sleep 1
  _vals=""
  for _r in 1 2 3 4 5 6 7 8 9 10; do
    _out=$($A shell "am start -W -n $_comp" 2>&1 | tr -d '\r')
    _total=$(printf '%s\n' "$_out" | awk '/^TotalTime:/ {print $2; exit}')
    echo "warm_${_label}_round_${_r}_ms=${_total:-na}"
    [ -n "$_total" ] && _vals="$_vals $_total"
    $A shell "input keyevent KEYCODE_HOME" >/dev/null 2>&1
    sleep 1
  done
  _med=$(for _v in $_vals; do echo "$_v"; done | sort -n | awk '{a[NR]=$1} END {if (NR==0) print "na"; else if (NR%2==1) print a[(NR+1)/2]; else printf "%.1f", (a[NR/2]+a[NR/2+1])/2}')
  echo "warm_${_label}_median_ms=$_med"
}

if [ -n "$RAW" ]; then mkdir -p "$RAW"; fi

if [ "$DO_REBOOT" = 1 ]; then
  t0=$(now)
  $A reboot
  i=0
  while [ "$i" -lt 180 ]; do
    [ "$($A get-state 2>/dev/null | tr -d '\r')" = device ] && break
    sleep 1; i=$((i + 1))
  done
  t_dev=$(now)
  t_boot=""
  i=0
  while [ "$i" -lt 240 ]; do
    [ "$($A shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = 1 ] && { t_boot=$(now); break; }
    sleep 1; i=$((i + 1))
  done
  t_home=""
  i=0
  while [ "$i" -lt 240 ]; do
    $A shell "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard" >/dev/null 2>&1
    if focus_is_launcher; then
      sleep 2
      if focus_is_launcher; then t_home=$(now); break; fi
    fi
    sleep 1; i=$((i + 1))
  done
  echo "boot_reboot_to_device_s=$((t_dev - t0))"
  if [ -n "$t_boot" ]; then echo "boot_reboot_to_boot_completed_s=$((t_boot - t0))"; else echo "boot_reboot_to_boot_completed_s=timeout"; fi
  if [ -n "$t_home" ]; then echo "boot_reboot_to_home_s=$((t_home - t0))"; else echo "boot_reboot_to_home_s=timeout"; fi
  if [ -n "$RAW" ]; then
    $A logcat -d -b events > "$RAW/boot-events.txt" 2>/dev/null
    $A logcat -d -v time 2>/dev/null | grep -E "SystemServerTiming|ActivityManagerTiming|boot_progress|SystemServer" > "$RAW/boot-main-timing.txt"
  fi
else
  echo "boot_reboot_to_device_s=skipped"
  echo "boot_reboot_to_boot_completed_s=skipped"
  echo "boot_reboot_to_home_s=skipped"
fi

# Let the phone idle for 2 minutes (screen may sleep).
sleep 120

# Idle state. Do not wake the screen before these reads.
echo "state_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "state_uptime_s=$($A shell "cut -d. -f1 /proc/uptime" 2>/dev/null | tr -d '\r')"
load=$($A shell "cat /proc/loadavg" | tr -d '\r')
echo "idle_loadavg=$load"
stat=$($A shell "sh -c 'head -1 /proc/stat; sleep 10; head -1 /proc/stat'" | tr -d '\r')
cpu=$(printf '%s\n' "$stat" | awk 'NR==1 {for(i=2;i<=11;i++) a[i]=$i; next} {tot=0; idle=0; for(i=2;i<=11;i++){d=$i-a[i]; tot+=d; if(i==5||i==6) idle+=d} if(tot>0) printf "%.1f", (tot-idle)*100/tot; else print "0"}')
echo "idle_cpu_busy_pct_10s=${cpu:-na}"
mem=$($A shell "cat /proc/meminfo" | tr -d '\r')
echo "mem_total_kb=$(printf '%s\n' "$mem" | awk '/^MemTotal:/ {print $2}')"
echo "mem_free_kb=$(printf '%s\n' "$mem" | awk '/^MemFree:/ {print $2}')"
echo "mem_available_kb=$(printf '%s\n' "$mem" | awk '/^MemAvailable:/ {print $2}')"
echo "swap_total_kb=$(printf '%s\n' "$mem" | awk '/^SwapTotal:/ {print $2}')"
echo "swap_free_kb=$(printf '%s\n' "$mem" | awk '/^SwapFree:/ {print $2}')"
mi=$($A shell "dumpsys meminfo" | tr -d '\r')
echo "meminfo_total_ram_mb=$(( $(printf '%s\n' "$mi" | awk '/^Total RAM:/ {gsub(/[^0-9]/,"",$3); print $3; exit}') / 1024 ))"
echo "meminfo_free_ram_mb=$(( $(printf '%s\n' "$mi" | awk '/^ Free RAM:/ {gsub(/[^0-9]/,"",$3); print $3; exit}') / 1024 ))"
echo "meminfo_used_ram_mb=$(( $(printf '%s\n' "$mi" | awk '/^ Used RAM:/ {gsub(/[^0-9]/,"",$3); print $3; exit}') / 1024 ))"
echo "meminfo_lost_ram_mb=$(( $(printf '%s\n' "$mi" | awk '/^ Lost RAM:/ {gsub(/[^0-9]/,"",$3); print $3; exit}') / 1024 ))"
ps=$($A shell "ps -A -o USER,NAME" | tr -d '\r')
echo "running_app_processes=$(printf '%s\n' "$ps" | awk '$1 ~ /^u0_a/ {n++} END {print n + 0}')"
echo "running_packages=$(printf '%s\n' "$ps" | awk '$1 ~ /^u0_a/ {split($2,a,":"); print a[1]}' | sort -u | wc -l | tr -d ' ')"
df=$($A shell "df -h /data" | tr -d '\r')
echo "storage_size=$(printf '%s\n' "$df" | awk 'NR==2 {print $2}')"
echo "storage_used=$(printf '%s\n' "$df" | awk 'NR==2 {print $3}')"
echo "storage_avail=$(printf '%s\n' "$df" | awk 'NR==2 {print $4}')"
echo "storage_use_pct=$(printf '%s\n' "$df" | awk 'NR==2 {print $5}')"
echo "cpu_governor=$($A shell "cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor" | tr -d '\r')"
echo "cpu_governor_cpu4=$($A shell "cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_governor" | tr -d '\r')"
echo "cpu_governor_cpu7=$($A shell "cat /sys/devices/system/cpu/cpu7/cpufreq/scaling_governor" | tr -d '\r')"
echo "anim_window=$($A shell "settings get global window_animation_scale" | tr -d '\r')"
echo "anim_transition=$($A shell "settings get global transition_animation_scale" | tr -d '\r')"
echo "anim_animator=$($A shell "settings get global animator_duration_scale" | tr -d '\r')"
echo "vm_swappiness=$($A shell "su -c 'cat /proc/sys/vm/swappiness'" 2>/dev/null | tr -d '\r')"
echo "vm_vfs_cache_pressure=$($A shell "su -c 'cat /proc/sys/vm/vfs_cache_pressure'" 2>/dev/null | tr -d '\r')"
echo "zram_disksize_bytes=$($A shell "su -c 'cat /sys/block/zram0/disksize'" 2>/dev/null | tr -d '\r')"
echo "cpuset_background_cpus=$($A shell "su -c 'cat /dev/cpuset/background/cpus'" 2>/dev/null | tr -d '\r')"
echo "cpuset_system_background_cpus=$($A shell "su -c 'cat /dev/cpuset/system-background/cpus'" 2>/dev/null | tr -d '\r')"
echo "cpuset_foreground_cpus=$($A shell "su -c 'cat /dev/cpuset/foreground/cpus'" 2>/dev/null | tr -d '\r')"
echo "cpuset_top_app_cpus=$($A shell "su -c 'cat /dev/cpuset/top-app/cpus'" 2>/dev/null | tr -d '\r')"
echo "io_sda_scheduler=$($A shell "su -c 'cat /sys/block/sda/queue/scheduler'" 2>/dev/null | tr -d '\r')"
echo "io_sda_read_ahead_kb=$($A shell "su -c 'cat /sys/block/sda/queue/read_ahead_kb'" 2>/dev/null | tr -d '\r')"
echo "io_dm61_read_ahead_kb=$($A shell "su -c 'cat /sys/block/dm-61/queue/read_ahead_kb'" 2>/dev/null | tr -d '\r')"
echo "battery_level_pct=$($A shell "dumpsys battery | awk '/level:/ {print \$2; exit}'" | tr -d '\r')"
echo "battery_charge_counter=$($A shell "cat /sys/class/power_supply/battery/charge_counter 2>/dev/null" | tr -d '\r')"

# Cold app launch times (wake the screen first).
$A shell "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard" >/dev/null 2>&1
sleep 2
for entry in \
  "settings:com.android.settings:com.android.settings/.Settings" \
  "dialer:com.google.android.dialer:com.google.android.dialer/.extensions.GoogleDialtactsActivity" \
  "contacts:com.google.android.contacts:com.google.android.contacts/com.android.contacts.activities.PeopleActivity" \
  "messages:com.google.android.apps.messaging:com.google.android.apps.messaging/.ui.ConversationListActivity" \
  "camera:com.motorola.camera3:com.motorola.camera3/com.motorola.camera.Camera"; do
  label=${entry%%:*}; rest=${entry#*:}; pkg=${rest%%:*}; comp=${rest#*:}
  $A shell "am force-stop $pkg" >/dev/null 2>&1
  $A shell "input keyevent KEYCODE_HOME" >/dev/null 2>&1
  sleep 1
  out=$($A shell "am start -W -n $comp" 2>&1 | tr -d '\r')
  total=$(printf '%s\n' "$out" | awk '/^TotalTime:/ {print $2; exit}')
  wait=$(printf '%s\n' "$out" | awk '/^WaitTime:/ {print $2; exit}')
  echo "launch_${label}_total_ms=${total:-na}"
  echo "launch_${label}_wait_ms=${wait:-na}"
  $A shell "input keyevent KEYCODE_HOME" >/dev/null 2>&1
  sleep 1
done

# Warm-cache launch medians: 10 rounds each for Settings and Chrome.
warm_median settings com.android.settings com.android.settings/.Settings
warm_median chrome com.android.chrome com.android.chrome/com.google.android.apps.chrome.Main

if [ "$AFTER_APPS" = 1 ]; then
  # Open a few apps and leave them in the background, then measure again.
  $A shell "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard" >/dev/null 2>&1
  for entry in \
    "messages:com.google.android.apps.messaging:com.google.android.apps.messaging/.ui.ConversationListActivity" \
    "camera:com.motorola.camera3:com.motorola.camera3/com.motorola.camera.Camera" \
    "contacts:com.google.android.contacts:com.google.android.contacts/com.android.contacts.activities.PeopleActivity" \
    "dialer:com.google.android.dialer:com.google.android.dialer/.extensions.GoogleDialtactsActivity"; do
    label=${entry%%:*}; rest=${entry#*:}; pkg=${rest%%:*}; comp=${rest#*:}
    $A shell "am start -W -n $comp" >/dev/null 2>&1
    $A shell "input keyevent KEYCODE_HOME" >/dev/null 2>&1
    sleep 2
  done
  $A shell "am start -W -n com.android.settings/.Settings" >/dev/null 2>&1
  $A shell "am start -W -n com.android.chrome/com.google.android.apps.chrome.Main" >/dev/null 2>&1
  $A shell "input keyevent KEYCODE_HOME" >/dev/null 2>&1
  sleep 3
  mem=$($A shell "cat /proc/meminfo" | tr -d '\r')
  echo "after_apps_mem_available_kb=$(printf '%s\n' "$mem" | awk '/^MemAvailable:/ {print $2}')"
  mi=$($A shell "dumpsys meminfo" | tr -d '\r')
  echo "after_apps_meminfo_free_ram_mb=$(( $(printf '%s\n' "$mi" | awk '/^ Free RAM:/ {gsub(/[^0-9]/,"",$3); print $3; exit}') / 1024 ))"
  echo "after_apps_meminfo_used_ram_mb=$(( $(printf '%s\n' "$mi" | awk '/^ Used RAM:/ {gsub(/[^0-9]/,"",$3); print $3; exit}') / 1024 ))"
  ps=$($A shell "ps -A -o USER,NAME" | tr -d '\r')
  echo "after_apps_running_app_processes=$(printf '%s\n' "$ps" | awk '$1 ~ /^u0_a/ {n++} END {print n + 0}')"
  echo "after_apps_running_packages=$(printf '%s\n' "$ps" | awk '$1 ~ /^u0_a/ {split($2,a,":"); print a[1]}' | sort -u | wc -l | tr -d ' ')"
  warm_median settings_after_apps com.android.settings com.android.settings/.Settings
  warm_median chrome_after_apps com.android.chrome com.android.chrome/com.google.android.apps.chrome.Main
fi

if [ -n "$RAW" ]; then
  $A shell "dumpsys meminfo" > "$RAW/dumpsys-meminfo.txt"
  $A shell "dumpsys cpuinfo" > "$RAW/dumpsys-cpuinfo.txt"
  $A shell "ps -A -o PID,USER,RSS,NAME" > "$RAW/processes.txt"
  $A shell "df -h /data" > "$RAW/storage-df.txt"
  $A shell "dumpsys diskstats" > "$RAW/diskstats.txt"
  $A shell "settings list global" > "$RAW/settings-global.txt"
  $A shell "pm list packages -s" > "$RAW/packages-system.txt"
  $A shell "pm list packages -3" > "$RAW/packages-thirdparty.txt"
  $A shell "pm list packages -u" > "$RAW/packages-all-including-uninstalled.txt"
fi
