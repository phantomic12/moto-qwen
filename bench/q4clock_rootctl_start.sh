#!/system/bin/sh
cd /data/local/tmp/q4clock || exit 1
nohup sh rootctl.sh >/dev/null 2>&1 &
echo $! > rootctl.pid
chmod 666 rootctl.pid
