#!/bin/sh
# Check phone health after a debloat batch. Run on the host that owns USB.
# Usage: sh rescue/debloat/check.sh [--reboot]
# With --reboot it reboots first and waits up to 120 s for the home screen.
set -u
SER="${SERIAL:-PHONE_SERIAL}"
ADB="${ADB:-adb}"
A="$ADB -s $SER"
REBOOT=0
[ "${1:-}" = "--reboot" ] && REBOOT=1

focus_is_launcher() {
  _f=$($A shell "dumpsys window | grep -m1 mCurrentFocus" 2>/dev/null | tr -d '\r')
  case "$_f" in *[Ll]auncher*) return 0 ;; esac
  return 1
}

if [ "$REBOOT" = 1 ]; then
  t0=$(date +%s)
  $A reboot
  i=0
  while [ "$i" -lt 180 ]; do
    [ "$($A get-state 2>/dev/null | tr -d '\r')" = device ] && break
    sleep 1; i=$((i + 1))
  done
  t_dev=$(date +%s)
  ok=0
  i=0
  while [ "$i" -lt 180 ]; do
    if [ "$($A shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = 1 ]; then
      $A shell "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard" >/dev/null 2>&1
      if focus_is_launcher; then
        sleep 2
        if focus_is_launcher; then ok=1; break; fi
      fi
    fi
    sleep 1; i=$((i + 1))
  done
  t_home=$(date +%s)
  echo "reboot_to_device_s=$((t_dev - t0))"
  echo "reboot_to_home_ok=$ok"
  echo "reboot_to_home_s=$((t_home - t0))"
  if [ "$ok" != 1 ]; then echo "FAILED: home screen did not show in 120 s"; exit 1; fi
  sleep 5
fi

$A shell "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard" >/dev/null 2>&1
echo "adb_state=$($A get-state 2>&1 | tr -d '\r')"
echo "boot_completed=$($A shell getprop sys.boot_completed | tr -d '\r')"
echo "home_focus=$($A shell "dumpsys window | grep -m1 mCurrentFocus" 2>/dev/null | tr -d '\r')"
echo "root=$($A shell "su -c id" 2>&1 | tr -d '\r')"
echo "wifi_enabled=$($A shell "cmd wifi status" 2>&1 | tr -d '\r' | grep -m1 "Wifi is enabled")"
echo "wifi_connected=$($A shell "cmd wifi status" 2>&1 | tr -d '\r' | grep -m1 "Wifi is connected")"
i=0
mobile=""
while [ "$i" -lt 180 ]; do
  mobile=$($A shell "dumpsys telephony.registry | grep -m1 mServiceState" 2>&1 | tr -d '\r')
  case "$mobile" in *"mVoiceRegState=0(IN_SERVICE)"*"mDataRegState=0(IN_SERVICE)"*) break ;; esac
  sleep 2; i=$((i + 2))
done
echo "mobile=$(printf '%s\n' "$mobile" | grep -o -m1 -E "mVoiceRegState=[^,]*|mDataRegState=[^,]*" | tr '\n' ' ')"
echo "mobile_wait_s=$i"
echo "operator=$($A shell "getprop gsm.operator.alpha" | tr -d '\r')"
for p in com.motorola.launcher3 com.android.systemui com.android.settings com.android.phone com.google.android.dialer com.google.android.apps.messaging; do
  echo "enabled_$p=$($A shell "pm list packages -e $p" | tr -d '\r' | grep -c "^package:$p\$")"
done
echo "magisk=$($A shell "su -c magisk -V" 2>&1 | tr -d '\r')"
