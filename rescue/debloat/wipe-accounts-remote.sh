#!/bin/sh
export PATH="$HOME/platform-tools:$PATH"
A="adb -s PHONE_SERIAL"
R() { $A shell "su -c '$1'" </dev/null 2>&1 | tr -d '\r'; }
S() { $A shell "$@" </dev/null 2>&1 | tr -d '\r'; }
echo "== before =="
S "dumpsys account | grep -A6 'Accounts:'"
echo "== clear Play services data =="
R "am force-stop com.google.android.gms; am force-stop com.google.android.gsf; am force-stop com.android.vending 2>/dev/null"
R "pm clear --user 0 com.google.android.gms"
R "pm clear --user 0 com.google.android.gsf"
echo "== turn off auto sync =="
R "settings put global auto_sync 0; settings get global auto_sync"
R "content call --uri content://sync/settings --method setMasterSyncAutomatically --arg 0 2>&1 | head -2"
echo "== remove accounts databases =="
R "rm -f /data/system_ce/0/accounts_ce.db /data/system_ce/0/accounts_ce.db-journal /data/system_ce/0/accounts_ce.db-wal /data/system_ce/0/accounts_ce.db-shm /data/system_de/0/accounts_de.db /data/system_de/0/accounts_de.db-journal /data/system_de/0/accounts_de.db-wal /data/system_de/0/accounts_de.db-shm"
R "ls -la /data/system_ce/0/accounts* /data/system_de/0/accounts* 2>&1"
R "sync; reboot"
echo "== reboot sent =="
