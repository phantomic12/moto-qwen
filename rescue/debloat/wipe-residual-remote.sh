#!/bin/sh
export PATH="$HOME/platform-tools:$PATH"
A="adb -s PHONE_SERIAL"
R() { $A shell "su -c '$1'" </dev/null 2>&1 | tr -d '\r'; }
S() { $A shell "$@" </dev/null 2>&1 | tr -d '\r'; }

echo "== whatsapp check =="
S "pm list users"
S "pm path com.whatsapp"
S "dumpsys package com.whatsapp | grep -E 'userId|enabled=|pkgFlags' | head -5"
R "ls -la /data/user/0/com.whatsapp 2>/dev/null | head -5"
S "pm uninstall --user 0 com.whatsapp"
R "pm uninstall --user 0 com.whatsapp"
S "pm list packages -3"

echo "== termux home wipe =="
R "rm -rf /data/data/com.termux/files/home/* /data/data/com.termux/files/home/.[!.]* 2>/dev/null"
R "ls -la /data/data/com.termux/files/home"
R "du -x -d 1 /data/data/com.termux 2>/dev/null | sort -n | tail -5"

echo "== download provider + gboard + media picker caches =="
R "pm clear --user 0 com.android.providers.downloads"
R "pm clear --user 0 com.google.android.inputmethod.latin"
R "rm -rf /data/media/0/.transforms/* 2>/dev/null"
R "am force-stop com.google.android.providers.media.module 2>/dev/null"

echo "== backup staging =="
R "rm -rf /data/backup/pending/* /data/backup/com.google.android.gms.backup.BackupTransportService/* /data/backup/d2dMigrateTransport/* /data/backup/com.android.localtransport.LocalTransport/* /data/backup/crossPlatformTransferTransport/* 2>/dev/null"
R "du -x -d 1 /data/backup 2>/dev/null"

echo "== wifi forget all but TI =="
for id in $($A shell "cmd wifi list-networks" </dev/null | tr -d '\r' | awk 'NR>1 {print $1}' | sort -un); do
  if [ "$id" != "17" ]; then
    echo "forget $id: $($A shell "cmd wifi forget-network $id" </dev/null 2>&1 | tr -d '\r')"
  fi
done
S "cmd wifi list-networks"
S "cmd wifi status | grep -m1 'Wifi is connected'"

echo "== notification history / usage caches =="
R "rm -rf /data/system_ce/0/recent_tasks/* /data/system_ce/0/recent_images/* 2>/dev/null"
R "ls /data/system_ce/0 2>/dev/null | grep -iE 'notif|usage|recent'"

echo "== end =="
