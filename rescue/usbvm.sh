#!/bin/sh
# rescue/usbvm.sh - drive the phone from a small Linux VM ("rtwo-usb", WSL2)
# instead of Windows. USB is handed to the VM by usbipd-win, so Windows never
# binds a driver to the phone and nothing about its USB stack changes.
#
#   sh rescue/usbvm.sh status      what the VM and the USB bus show right now
#   sh rescue/usbvm.sh attach      hand the rtwo's USB device to the VM, and keep
#                                  re-attaching it after every USB reset
#   sh rescue/usbvm.sh detach      stop that and give the USB device back to Windows
#   sh rescue/usbvm.sh shell       open a shell inside the VM
#   sh rescue/usbvm.sh run [ARGS]  attach the rtwo if needed, then run
#                                  rescue/flash.sh ARGS inside the VM
#
# attach starts `usbipd attach --wsl rtwo-usb --busid <id> --auto-attach` in the
# background. usbipd's auto-attach loop attaches the device again each time it
# comes back on the bus - for example when the phone resets USB to go from the
# bootloader into fastbootd - so `run` gets through that reset on its own.
# detach stops the loop first; left running, it would attach the device again.
#
# The VM is a dedicated WSL2 distro named rtwo-usb. It holds Ubuntu 24.04 base,
# Google platform-tools (adb + fastboot), usbutils and the vhci-hcd module.
# Its disk is C:\Users\<you>\AppData\Local\rtwo-wsl\rtwo-usb. To rebuild it,
# import an Ubuntu base rootfs tarball with `wsl --import rtwo-usb DIR TAR`.
#
# Exit: 0 ok, 1 setup/usage, 3 no rtwo USB device, 4 usbipd attach failed,
#       5 run as administrator needed (usbipd bind).

set -u
VM=rtwo-usb
SERIAL=PHONE_SERIAL
# The rtwo shows 22B8:2E80 in fastboot, 22B8:2E81 in adb mode, and 22B8:2E76
# in Android (Motorola ADB Interface, seen 2026-12-20). Other Motorola devices
# (e.g. 2EB7 mass storage) must never be touched. The serial check below is the
# real guard: a PID only narrows the busid lookup.
PIDS="2e76 2e80 2e81"

say() { printf '%s\n' "$*"; }
die() { _rc=$1; shift; printf '\n!! %s\n' "$*" >&2; exit "$_rc"; }

HERE=$(cd "$(dirname "$0")" && pwd)
# C:/Users/... -> /mnt/c/Users/... for the VM (drive letters are case-insensitive)
WIN=$(cygpath -m "$HERE" 2>/dev/null) || die 1 "cygpath not found - run this in Git Bash"
DRV=$(printf '%s' "${WIN%%:*}" | tr 'A-Z' 'a-z')
REST=${WIN#?:}
WSL_HERE="/mnt/$DRV$REST"

# Output of the background `usbipd attach --auto-attach` watcher (Windows temp).
WIN_TMP=$(cygpath -m /tmp 2>/dev/null || echo .)
AA_OUT="$WIN_TMP/rtwo-usbipd-autoattach.out"
AA_ERR="$WIN_TMP/rtwo-usbipd-autoattach.err"

vm_sh() {   # run a shell command as root in the VM
  wsl.exe -d "$VM" -u root -- sh -c "$1" 2>&1 | tr -d '\r'
}

need_vm() {
  wsl.exe -l -q 2>/dev/null | tr -d '\0\r' | grep -qx "$VM" \
    || die 1 "WSL distro '$VM' is not installed - see the note at the top of $0"
}

prep_vm() {   # load the virtual host controller; harmless if already loaded
  vm_sh 'modprobe vhci-hcd 2>/dev/null; true' >/dev/null
}

# print "BUSID VID:PID" lines for this phone only
phone_busids() {
  usbipd list 2>/dev/null | tr -d '\r' | awk -v pids="$PIDS" '
    BEGIN { n = split(pids, p, " ") }
    $1 ~ /^[0-9]+-[0-9]+$/ {
      split($2, a, ":"); ok = 0
      for (i = 1; i <= n; i++) if (tolower(a[2]) == p[i]) ok = 1
      if (ok) print $1, $2
    }'
}

cmd_status() {
  say "== VM $VM"
  wsl.exe -l -v 2>&1 | tr -d '\0\r' | grep -E "NAME|$VM" || true
  say "== inside the VM"
  prep_vm
  vm_sh 'printf "vhci_hcd: "; if lsmod | grep -q "^vhci_hcd"; then echo loaded; else echo missing; fi; printf "adb: "; command -v adb || echo missing; printf "fastboot: "; command -v fastboot || echo missing'
  vm_sh 'echo "adb devices:"; adb devices | sed "/^List/d;/^$/d"; echo "fastboot devices:"; fastboot devices'
  say "== auto-attach"
  P=$(aa_pids)
  if [ -n "$P" ]; then
    say "running (usbipd pid $(printf '%s' "$P" | tr '\n' ' ' | sed 's/ $//'))"
  else
    say "not running"
  fi
  say "== USB bus (usbipd)"
  usbipd list 2>&1 | tr -d '\r'
}

# print the InstanceId of the rtwo only, matched by its serial number.
# Another Motorola phone on this PC also uses 22B8:2E81 in adb mode.
rtwo_instance() {
  powershell.exe -NoProfile -Command 'Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -like "USB\VID_22B8*" } | ForEach-Object { $_.InstanceId }' 2>/dev/null \
    | tr -d '\r' | grep -i "$SERIAL\$" | head -n 1
}

vm_devices() {   # adb and fastboot device lines the VM sees right now
  vm_sh 'adb devices | sed "/^List/d;/^$/d"; fastboot devices'
}

# PIDs of this VM's usbipd auto-attach watchers; empty when none is running.
# usbipd names the device only by busid, so the VM name in the command line is
# what marks a watcher as ours.
aa_pids() {
  RTWO_VM="$VM" powershell.exe -NoProfile -Command 'Get-CimInstance Win32_Process | Where-Object { $_.Name -eq "usbipd.exe" -and $_.CommandLine -match "--auto-attach" -and $_.CommandLine -match ("--wsl\s+" + [regex]::Escape($env:RTWO_VM) + "(\s|$)") } | ForEach-Object { $_.ProcessId }' 2>/dev/null \
    | tr -d '\r' | grep -E '^[0-9]+$' || true
}

# Stop the watcher. The Linux-side loop is killed first: it is the part that
# re-attaches the device, and a dead Windows process alone can leave it running.
stop_autoattach() {
  wsl.exe -d "$VM" -u root -- sh -c 'pkill -f usbip-auto-attach 2>/dev/null; true' >/dev/null 2>&1 || true
  RTWO_VM="$VM" powershell.exe -NoProfile -Command 'Get-CimInstance Win32_Process | Where-Object { $_.Name -eq "usbipd.exe" -and $_.CommandLine -match "--auto-attach" -and $_.CommandLine -match ("--wsl\s+" + [regex]::Escape($env:RTWO_VM) + "(\s|$)") } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }' >/dev/null 2>&1 || true
  sleep 1
}

# usbipd's auto-attach loop runs in the foreground, so start it hidden and keep
# its output in the temp folder. It attaches the device now, and again after
# every reset or replug that puts the device back on this busid.
start_autoattach() {   # start_autoattach <busid>
  _bid=$1
  _exe=$(command -v usbipd) || die 1 "usbipd is not on PATH"
  _exe=$(cygpath -w "$_exe" 2>/dev/null || printf '%s' "$_exe")
  rm -f "$AA_OUT" "$AA_ERR"
  powershell.exe -NoProfile -Command "Start-Process -FilePath '$_exe' -ArgumentList 'attach','--wsl','$VM','--busid','$_bid','--auto-attach' -WindowStyle Hidden -RedirectStandardOutput '$AA_OUT' -RedirectStandardError '$AA_ERR'" >/dev/null 2>&1 \
    || die 4 "could not start 'usbipd attach --auto-attach' for $VM"
}

show_aa_log() {
  [ -s "$AA_OUT" ] && sed 's/^/   /' "$AA_OUT"
  [ -s "$AA_ERR" ] && sed 's/^/   /' "$AA_ERR"
  return 0
}

cmd_attach() {
  need_vm
  B=$(phone_busids)
  N=$(printf '%s\n' "$B" | grep -c .)
  if [ "$N" -eq 0 ]; then
    say "usbipd sees no rtwo USB device (22B8:2E80 or 22B8:2E81)."
    say "Replug the phone into a direct USB port, or boot it so adb/fastboot is on."
    say "Refusing to attach any other USB device."
    exit 3
  fi
  MINE=$(rtwo_instance)
  if [ -z "$MINE" ]; then
    say "The 22B8 device on the bus is not the rtwo (no USB device with serial $SERIAL)."
    say "Refusing to attach any other phone."
    exit 3
  fi
  MYPID=$(printf '%s' "$MINE" | sed -n 's/.*PID_\([0-9A-Fa-f]*\).*/\1/p' | tr 'A-F' 'a-f')
  B=$(printf '%s\n' "$B" | awk -v p="$MYPID" '{ split($2, a, ":"); if (tolower(a[2]) == tolower(p)) print }')
  N=$(printf '%s\n' "$B" | grep -c .)
  [ "$N" -eq 1 ] || die 3 "cannot find one busid for the rtwo (serial $SERIAL, PID $MYPID):
$B"
  [ "$N" -eq 1 ] || die 3 "more than one rtwo USB interface on the bus:
$B"
  BUSID=$(printf '%s\n' "$B" | awk '{print $1}')
  prep_vm
  # Already shared (bound)? usbipd remembers bound devices across replugs.
  LINE=$(usbipd list 2>/dev/null | tr -d '\r' | grep "^$BUSID " || true)
  case "$LINE" in
    *"Not shared"*|'') 
      say "usbipd has not shared $BUSID yet; binding needs Administrator rights once."
      OUT=$(usbipd bind --busid "$BUSID" 2>&1); RC=$?
      printf '%s\n' "$OUT" | tr -d '\r'
      [ "$RC" -eq 0 ] || die 5 "usbipd bind was refused (run this once from an Administrator terminal: usbipd bind --busid $BUSID)"
      ;;
  esac
  # One watcher at a time. A plain attachment made earlier is dropped so the
  # auto-attach loop does the attach itself.
  stop_autoattach
  LINE=$(usbipd list 2>/dev/null | tr -d '\r' | grep "^$BUSID " || true)
  case "$LINE" in
    *Attached*) usbipd detach --busid "$BUSID" >/dev/null 2>&1 || true; sleep 1 ;;
  esac
  start_autoattach "$BUSID"
  say "== waiting for the rtwo inside the VM (usbipd auto-attach)"
  i=0
  while [ $i -lt 20 ]; do
    [ -n "$(vm_devices)" ] && break
    sleep 1; i=$((i + 1))
  done
  if [ -z "$(vm_devices)" ]; then
    show_aa_log
    die 4 "the rtwo did not appear in $VM within 20 s (usbipd auto-attach output above)"
  fi
  say "== phone inside the VM now (auto-attach keeps it attached across resets)"
  vm_devices
}

cmd_detach() {
  # Stop the auto-attach loop first; left running it attaches the device again
  # right after the detach.
  stop_autoattach
  B=$(phone_busids)
  if [ -n "$B" ]; then
    for id in $(printf '%s\n' "$B" | awk '{print $1}'); do
      usbipd detach --busid "$id" 2>&1 | tr -d '\r' || true
    done
  else
    say "no rtwo USB device on the bus; detaching any device held by $VM"
    for id in $(usbipd list 2>/dev/null | tr -d '\r' | awk '$0 ~ /Attached/ {print $1}'); do
      usbipd detach --busid "$id" 2>&1 | tr -d '\r' || true
    done
  fi
}

cmd_shell() {
  need_vm
  prep_vm
  exec wsl.exe -d "$VM" -u root -- sh -c "cd '$WSL_HERE/..' 2>/dev/null || cd /; exec sh"
}

cmd_run() {
  need_vm
  [ -f "$HERE/flash.sh" ] || die 1 "flash.sh not found in $HERE"
  # One command: attach the rtwo with auto-attach unless that is already done
  # and the VM can see the phone.
  if [ -z "$(aa_pids)" ] || [ -z "$(vm_devices)" ]; then
    cmd_attach
  fi
  prep_vm
  # Same script, same exit code - it just runs with the VM's adb and fastboot.
  # MSYS2_ARG_CONV_EXCL stops Git Bash turning /mnt/c/... into C:/...
  MSYS2_ARG_CONV_EXCL='*' wsl.exe -d "$VM" -u root -- timeout 600 sh "$WSL_HERE/flash.sh" "$@"
  exit $?
}

[ $# -ge 1 ] || { sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
CMD=$1; shift
case "$CMD" in
  status) cmd_status "$@" ;;
  attach) cmd_attach "$@" ;;
  detach) cmd_detach "$@" ;;
  shell)  cmd_shell "$@" ;;
  run)    cmd_run "$@" ;;
  *) die 1 "unknown command '$CMD' (status|attach|detach|shell|run)" ;;
esac
