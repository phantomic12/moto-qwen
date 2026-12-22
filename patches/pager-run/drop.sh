#!/system/bin/sh
# Drop Linux page caches as root on the phone (read-only effect on app data).
su -c 'echo 3 > /proc/sys/vm/drop_caches' || exit 1
exit 0
