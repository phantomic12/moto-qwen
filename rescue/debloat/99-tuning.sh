#!/system/bin/sh
# 99-tuning.sh - kept tuning for rtwo (Motorola Edge+ 2023), Magisk 31100.
# Keeps little cores 0-2 for background work and puts foreground/top-app
# on big cores 3-7. Android resets the cpusets during boot, so wait for
# sys.boot_completed, then apply.
# To remove: adb -s PHONE_SERIAL shell "su -c 'rm /data/adb/service.d/99-tuning.sh'"
# then: adb -s PHONE_SERIAL reboot
PATH=/system/bin:/system/xbin:$PATH
i=0
while [ "$(getprop sys.boot_completed)" != "1" ] && [ $i -lt 90 ]; do
  sleep 1
  i=$((i + 1))
done
sleep 10
echo 3-7 > /dev/cpuset/foreground/cpus
echo 3-7 > /dev/cpuset/top-app/cpus
exit 0
