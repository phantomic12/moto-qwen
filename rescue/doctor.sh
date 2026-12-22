#!/bin/sh
# rescue/doctor.sh - GO/NO-GO pre-flight that needs no phone attached.
#
#   sh rescue/doctor.sh            check this PC, then print one verdict
#   sh rescue/doctor.sh --verbose  same, plus the raw evidence behind each line
#   sh rescue/doctor.sh --fix      same, and remove a failed node left latched on
#                                  the phone's port (needs Administrator)
#
# Five checks, one line each, then a single verdict:
#
#   bundle    every file matches SHA256SUMS
#   tools     sha256sum, fastboot and adb are on PATH
#   power     whether Windows may power the port down while a write runs
#   driver    Windows has a driver Windows can give the phone in fastboot mode
#   usbcheck  what usbcheck.ps1 sees on the bus right now
#
# "driver" is the check this script exists for. A phone in fastboot mode is a
# bare USB device with no interface Windows knows by default: if no installed
# package claims its VID/PID, it lands as an unknown device, `fastboot devices`
# stays empty, and the symptom is identical to "the phone still is not
# enumerating". That is how an arrival window gets spent on the wrong suspect.
#
# The driver line is deliberately two-tiered, because they are different facts:
#   (a) has Windows already bound WinUSB to a Motorola (VID 22B8) device?
#   (b) does any installed package declare a Motorola *fastboot* product ID?
#       Binding a Motorola ADB or mass-storage PID proves nothing about the
#       fastboot PID, which the phone only ever shows in that mode.
#
# (b) is answered by hardware ID, read out of the installed driver files
# (C:\Windows\INF\oem*.inf), and never by a device name. The phone reports
# 22B8:2E80 in fastboot mode and 22B8:2E81 in adb mode. Motorola's motoandroid2.inf
# declares both - and calls 2E80 "Motorola ADB Interface", because in adb mode the
# same interface is an adb interface. So a check that looked for the word
# "bootloader" could never pass, and it did not pass on this PC until 2026-12-06.
# Device names prove nothing here; only the hardware ID in a package does.
#
# The Google USB Driver (android_winusb.inf, revision 13) declares no VID_22B8 at
# all: its bootloader interface is Google's own 18D1, and its one 22B8 entry is
# 22B8:41DB from 2009. Installing it therefore leaves (b) unproven, and this check
# says so instead of passing. Only a package that names 22B8:2E80 can prove it -
# Motorola's, from Motorola_Mobile_Drivers_64bit.msi.
#
# PASS  the check holds.
# WARN  not blocking, but something is unproven - read the notes under it.
# FAIL  this will block or mislead you; fix it before plugging in.
#
# Exit: 0 GO, 2 GO with warnings, 1 NO-GO, 4 usage.
#
# GO does not mean the phone, the cable or the port work. It means nothing on
# this PC is sitting there to block them.

set -u

HERE=$(cd "$(dirname "$0")" && pwd)
VERBOSE=0
FIX=0
NP=0; NW=0; NF=0

usage() {
  awk 'NR > 1 { if ($0 == "") exit; sub(/^# ?/, ""); print }' "$0"
  exit 0
}

while [ $# -gt 0 ]; do
  case "$1" in
    -v|--verbose) VERBOSE=1; shift ;;
    --fix)        FIX=1; shift ;;
    -h|--help)    usage ;;
    *)            echo "unknown argument '$1' (try --help)" >&2; exit 4 ;;
  esac
done

if command -v timeout >/dev/null 2>&1; then
  TO_PS="timeout 60"
  TO_UC="timeout 60"
  TO_PC="timeout 20"
else
  TO_PS=""
  TO_UC=""
  TO_PC=""
fi

report() {   # label state detail
  printf '  %-9s %-4s %s\n' "$1" "$2" "$3"
  case "$2" in
    PASS) NP=$((NP + 1)) ;;
    WARN) NW=$((NW + 1)) ;;
    FAIL) NF=$((NF + 1)) ;;
  esac
}
note() { printf '  %-9s      %s\n' "" "$1"; }
say()  { printf '%s\n' "$*"; }

say "== doctor: is this PC ready for the rtwo to appear?"
say "   no phone needed; nothing here writes to any device"
say ""

# ------------------------------------------------------------ 1 bundle
if ! command -v sha256sum >/dev/null 2>&1; then
  report bundle FAIL "sha256sum not found - this needs Git Bash, not cmd.exe"
elif [ ! -f "$HERE/SHA256SUMS" ]; then
  report bundle FAIL "no SHA256SUMS in $HERE"
else
  SUMOUT=$(cd "$HERE" && sha256sum -c SHA256SUMS 2>&1)
  SRC=$?
  NOK=$(printf '%s\n' "$SUMOUT" | grep -c ': OK$')
  NBAD=$(printf '%s\n' "$SUMOUT" | grep -c ': FAILED$')
  if [ "$SRC" -eq 0 ] && [ "$NBAD" -eq 0 ] && [ "$NOK" -gt 0 ]; then
    report bundle PASS "$NOK file(s) match SHA256SUMS"
  else
    report bundle FAIL "$NBAD of $((NOK + NBAD)) file(s) do not match SHA256SUMS"
    printf '%s\n' "$SUMOUT" | grep 'FAILED$' | sed 's/^/             /'
    note "the bundle is damaged or was edited: re-extract from fw.zip"
  fi
fi

# ------------------------------------------------------------ 2 tools
MISSING=""
FBV=""; ADBV=""
command -v fastboot >/dev/null 2>&1 || MISSING="$MISSING fastboot"
command -v adb      >/dev/null 2>&1 || MISSING="$MISSING adb"
command -v sha256sum >/dev/null 2>&1 || MISSING="$MISSING sha256sum"
if [ -z "$MISSING" ]; then
  FBV=$(fastboot --version 2>&1 | head -1 | tr -d '\r')
  ADBV=$(adb version 2>&1 | tr -d '\r' | grep -i '^Version' | head -1)
  report tools PASS "sha256sum, ${FBV:-fastboot (no version)}, ${ADBV:-adb (no version)}"
else
  report tools FAIL "not on PATH:$MISSING"
  note "install platform-tools and put it on PATH; flash.sh stops at exit 1 without them"
fi

# ------------------------------------------------------------ 3 power
# USB selective suspend lets Windows power a port down when it looks idle. A
# flash is long and quiet by USB standards, so what this produces is a device
# that enumerates and then vanishes mid-operation - the same symptom as a bad
# cable or driver, which is why it is worth reading rather than assuming. It is
# a machine-wide setting in the active power plan, and it is ON by default in
# the Balanced plan.
#
# This check reads and never writes: changing a power plan is a system-wide
# change, so the fix is printed and left to you.
onoff() {   # onoff <index> -> on|off|?
  case "$1" in
    0x00000000) echo off ;;
    0x0000000*) echo on ;;
    *)          echo '?' ;;
  esac
}

if ! command -v powercfg >/dev/null 2>&1; then
  report power WARN "powercfg not found - USB selective suspend cannot be read"
  note "that is %SystemRoot%\\System32\\powercfg.exe; run this in Git Bash on Windows"
else
  PWR=$($TO_PC powercfg -q SCHEME_CURRENT 2a737441-1930-4402-8d77-b2bebba308a3 \
          48e6b7a6-50f5-4782-a5d4-53bb8f07e226 2>/dev/null | tr -d '\r')
  PWR_AC=$(printf '%s\n' "$PWR" | awk -F': ' '/Current AC Power Setting Index/ { print $2; exit }')
  PWR_DC=$(printf '%s\n' "$PWR" | awk -F': ' '/Current DC Power Setting Index/ { print $2; exit }')
  PWR_A=$(onoff "${PWR_AC:-}")
  PWR_D=$(onoff "${PWR_DC:-}")
  if [ "$PWR_A" = off ] && [ "$PWR_D" = off ]; then
    report power PASS "USB selective suspend is off (AC and DC)"
    note "so Windows will not power the port down while a write is running"
  elif [ "$PWR_A" = '?' ] || [ "$PWR_D" = '?' ]; then
    report power WARN "powercfg gave no readable index (AC='${PWR_AC:-}' DC='${PWR_DC:-}')"
    note "read it by hand: powercfg -q SCHEME_CURRENT 2a737441-1930-4402-8d77-b2bebba308a3"
  else
    report power WARN "USB selective suspend is ON (AC=$PWR_A, DC=$PWR_D) in the active plan"
    note "this is the classic \"enumerates, then vanishes mid-flash\" cause, and it is"
    note "machine-wide, so it follows the phone to every port. To clear it, run:"
    note "  powercfg -setacvalueindex SCHEME_CURRENT 2a737441-1930-4402-8d77-b2bebba308a3 48e6b7a6-50f5-4782-a5d4-53bb8f07e226 0"
    note "  powercfg -setdcvalueindex SCHEME_CURRENT 2a737441-1930-4402-8d77-b2bebba308a3 48e6b7a6-50f5-4782-a5d4-53bb8f07e226 0"
    note "  powercfg -setactive SCHEME_CURRENT"
  fi
  [ "$VERBOSE" -eq 1 ] && note "evidence: AC='${PWR_AC:-none}' DC='${PWR_DC:-none}' (0x1 = enabled)"
fi

# ------------------------------------------------------------ 4 driver
# The PowerShell below only collects facts; every judgement is made here.
PS="${TMPDIR:-/tmp}/doctor-driver.$$.ps1"
cleanup() { rm -f "$PS"; }
trap cleanup EXIT INT TERM

cat > "$PS" <<'PSEOF'
$ErrorActionPreference = 'SilentlyContinue'

$moto = @()
foreach ($k in (Get-ChildItem 'HKLM:\SYSTEM\CurrentControlSet\Enum\USB')) {
  if ($k.PSChildName -like 'VID_22B8&PID_*') {
    $pid4 = ($k.PSChildName -split '&PID_')[1]
    foreach ($inst in (Get-ChildItem $k.PSPath)) {
      $p = Get-ItemProperty $inst.PSPath
      $moto += [pscustomobject]@{
        Pid     = [string]$pid4
        Service = [string]$p.Service
        Desc    = [string]$p.DeviceDesc
      }
    }
  }
}
$win = @($moto | Where-Object { $_.Service -eq 'WinUSB' })
'VID22B8_INSTANCES=' + @($moto).Count
'VID22B8_WINUSB=' + $win.Count
'VID22B8_OTHER=' + @($moto | Where-Object { $_.Service -ne '' -and $_.Service -ne 'WinUSB' }).Count
'VID22B8_PIDS=' + ((@($moto | ForEach-Object { $_.Pid }) | Sort-Object -Unique) -join ',')
'VID22B8_SERVICES=' + ((@($moto | ForEach-Object { $_.Service }) | Where-Object { $_ -ne '' } | Sort-Object -Unique) -join ',')
'VID22B8_WINUSB_DESCS=' + ((@($win | ForEach-Object { $_.Desc }) | Where-Object { $_ -ne '' } | Sort-Object -Unique) -join ' | ')
'VID22B8_FASTBOOT_WINUSB=' + @($win | Where-Object { $_.Pid -eq '2E80' }).Count

# A hardware ID in an installed package is the only proof: 2E80 is the phone in
# fastboot mode, 2E81 is the phone in adb mode. Read only - this opens the INF
# files and the registry, and writes nothing.
$motoInfs = @(); $fbInfs = @(); $adbInfs = @(); $googInfs = @()
foreach ($f in (Get-ChildItem 'C:\Windows\INF\oem*.inf')) {
  $txt = Get-Content -LiteralPath $f.FullName -Raw
  if ($txt -match 'VID_22B8') {
    $motoInfs += $f.Name
    if ($txt -match 'VID_22B8&PID_2E80') { $fbInfs  += $f.Name }
    if ($txt -match 'VID_22B8&PID_2E81') { $adbInfs += $f.Name }
  } elseif ($txt -match 'SingleAdbInterface' -and $txt -match 'VID_18D1') {
    # Google's android_winusb.inf: Google's own VID only, no VID_22B8 anywhere.
    $googInfs += $f.Name
  }
}
'MOTO_INF_COUNT=' + @($motoInfs).Count
'MOTO_INF_LIST=' + ((@($motoInfs) | Select-Object -First 6) -join ',')
'MOTO_FASTBOOT_DECL=' + @($fbInfs).Count
'MOTO_FASTBOOT_LIST=' + ((@($fbInfs) | Select-Object -First 4) -join ',')
'MOTO_ADB_DECL=' + @($adbInfs).Count
'MOTO_ADB_LIST=' + ((@($adbInfs) | Select-Object -First 4) -join ',')
'GOOGLE_PKG_COUNT=' + @($googInfs).Count
'GOOGLE_PKG_LIST=' + ((@($googInfs) | Select-Object -First 4) -join ',')
PSEOF

kv() {
  printf '%s\n' "$RAW" | awk -v k="$1" 'index($0, k "=") == 1 { print substr($0, length(k) + 2); exit }'
}

if ! command -v powershell.exe >/dev/null 2>&1; then
  report driver WARN "powershell.exe not found - cannot check for a fastboot driver"
  note "without a WinUSB-bound interface fastboot sees nothing when the phone arrives"
else
  RAW=$($TO_PS powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$PS" 2>/dev/null | tr -d '\r')
  MOTO_INST=$(kv VID22B8_INSTANCES)
  MOTO_WIN=$(kv VID22B8_WINUSB)
  MOTO_OTHER=$(kv VID22B8_OTHER)
  MOTO_PIDS=$(kv VID22B8_PIDS)
  MOTO_SVC=$(kv VID22B8_SERVICES)
  MOTO_DESC=$(kv VID22B8_WINUSB_DESCS)
  MOTO_FBW=$(kv VID22B8_FASTBOOT_WINUSB)
  INF_N=$(kv MOTO_INF_COUNT)
  INF_LIST=$(kv MOTO_INF_LIST)
  FB_N=$(kv MOTO_FASTBOOT_DECL)
  FB_LIST=$(kv MOTO_FASTBOOT_LIST)
  ADB_N=$(kv MOTO_ADB_DECL)
  GOOG_N=$(kv GOOGLE_PKG_COUNT)
  GOOG_LIST=$(kv GOOGLE_PKG_LIST)

  # The unmade case always prints the same three facts: what is missing, that the
  # Google driver cannot supply it, and which package can.
  no_fastboot_decl() {
    note "no installed package declares 22B8:2E80, the hardware ID the phone shows"
    note "in fastboot mode, so fastboot-mode binding is unproven."
    if [ "${GOOG_N:-0}" -ge 1 ]; then
      note "the Google USB Driver is installed (${GOOG_LIST}) and declares no VID_22B8"
      note "at all, so having it installed cannot change this line - that is expected."
    fi
    note "the package that does name it is Motorola's motoandroid2.inf, shipped in"
    note "Motorola_Mobile_Drivers_64bit.msi (motorola.com/usb-drivers)."
  }

  if [ -z "$MOTO_INST" ]; then
    report driver WARN "PowerShell gave no answer (run this in Git Bash on Windows)"
  elif [ "${FB_N:-0}" -ge 1 ]; then
    report driver PASS "${FB_LIST} declares 22B8:2E80, the fastboot hardware ID"
    [ "${MOTO_FBW:-0}" -ge 1 ] && note "${MOTO_FBW} 22B8:2E80 device(s) are bound to WinUSB now, so a real binding backs the declaration"
    [ "${ADB_N:-0}" -ge 1 ] && note "adb mode 22B8:2E81 is declared too, so both modes have a package to bind to"
  elif [ "${MOTO_WIN:-0}" -ge 1 ]; then
    report driver WARN "no installed package declares 22B8:2E80; ${MOTO_WIN} Motorola device(s) are bound to WinUSB"
    note "bound as: ${MOTO_DESC:-unknown}. That proves adb-mode binding only."
    no_fastboot_decl
  elif [ "${MOTO_OTHER:-0}" -ge 1 ]; then
    report driver FAIL "${MOTO_OTHER} Motorola device(s) bound to '${MOTO_SVC}', not WinUSB"
    note "fastboot cannot open an interface that is not WinUSB. Try another port and"
    note "cable first, then reinstall Motorola's driver package and re-run this:"
    note "  motoandroid2.inf, in Motorola_Mobile_Drivers_64bit.msi (motorola.com/usb-drivers)"
  elif [ "${INF_N:-0}" -ge 1 ]; then
    report driver WARN "${INF_N} package(s) claim VID_22B8, none declares 22B8:2E80, and none has bound yet"
    note "the first arrival is the test: it binds only if a package names its hardware ID."
    no_fastboot_decl
  else
    report driver FAIL "no WinUSB binding and no installed package claims Motorola VID_22B8"
    note "when the phone enumerates it will appear as an unknown device and"
    note "'fastboot devices' will stay empty."
    if [ "${GOOG_N:-0}" -ge 1 ]; then
      note "the Google USB Driver (${GOOG_LIST}) is installed but declares no VID_22B8"
      note "at all, so it does not fix this."
    fi
    note "the package that would is Motorola's motoandroid2.inf, shipped in"
    note "Motorola_Mobile_Drivers_64bit.msi (motorola.com/usb-drivers)."
  fi

  if [ "$VERBOSE" -eq 1 ]; then
    note "evidence: instances=${MOTO_INST:-?} winusb=${MOTO_WIN:-?} winusb_2E80=${MOTO_FBW:-?} other=${MOTO_OTHER:-?}"
    note "evidence: pids seen='${MOTO_PIDS:-none}' services='${MOTO_SVC:-none}'"
    note "evidence: packages claiming VID_22B8: ${INF_LIST:-none}"
    note "evidence: declaring 22B8:2E80: ${FB_LIST:-none} (-1 if unreadable)"
    note "evidence: declaring 22B8:2E81: $(kv MOTO_ADB_LIST)"
    note "evidence: google-style packages (18D1, no 22B8): ${GOOG_LIST:-none}"
  fi
fi

# ------------------------------------------------------------ 5 usbcheck
UC=""
for c in "${USBCHECK:-}" "$HERE/usbcheck.ps1" "$HERE/../usbcheck.ps1" /tmp/usbcheck.ps1; do
  if [ -n "$c" ] && [ -f "$c" ]; then UC=$c; break; fi
done

# The probe's text is the evidence for both the verdict and the port history.
# These read it once per run, and once more after --fix, so a removal is judged
# by what the bus reports next and not by pnputil's own word for it.
probe() {
  UCOUT=$($TO_UC powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$UC" 2>/dev/null \
    | tr -d '\r')
  VER=$(printf '%s\n' "$UCOUT" | awk '/^VERDICT:/ { sub(/^VERDICT: /, ""); print; exit }')
  PHONE_PORTS=$(printf '%s\n' "$UCOUT" | grep 'VID_22B8' \
    | grep -o 'Port_#[0-9][0-9]*\.Hub_#[0-9][0-9]*' | sort -u)
  BAD_PORTS=$(printf '%s\n' "$UCOUT" | grep 'VID_0000' \
    | grep -o 'Port_#[0-9][0-9]*\.Hub_#[0-9][0-9]*' | sort -u)
  SUSPECT=""
  for bp in $BAD_PORTS; do
    for pp in $PHONE_PORTS; do
      [ "$bp" = "$pp" ] && { SUSPECT=$bp; break 2; }
    done
  done
  BAD_ON_PORT=""
  [ -n "$SUSPECT" ] && BAD_ON_PORT=$(printf '%s\n' "$UCOUT" | grep 'VID_0000' \
    | grep -F "$SUSPECT" | awk '{ print $1 }')
}

# --fix removes only VID_0000 failure nodes that sit on the phone's own port. It
# never touches a VID_22B8 node: a real phone node is the phone. MSYS2_ARG_CONV_EXCL
# is set because Git Bash otherwise rewrites /remove-device into a path and
# pnputil answers with its usage text instead of doing the work.
remove_latched() {
  FIXED=0; FIXERR=""
  for id in $BAD_ON_PORT; do
    if RMOUT=$(MSYS2_ARG_CONV_EXCL='*' pnputil /remove-device "$id" 2>&1); then
      FIXED=$((FIXED + 1))
    else
      # pnputil puts the cause last ("Access is denied."); its first line is
      # just "Failed to remove device: <id>", which the WARN already says.
      FIXERR=$(printf '%s\n' "$RMOUT" | tr -d '\r' | grep -v '^[[:space:]]*$' | tail -1)
    fi
  done
}

if [ -z "$UC" ]; then
  report usbcheck WARN "usbcheck.ps1 not found - bus state unknown"
  note "put it beside this script, or set USBCHECK=/path/to/usbcheck.ps1"
else
  probe

  if [ -z "$VER" ]; then
    report usbcheck WARN "usbcheck.ps1 produced no verdict"
  elif [ "$VER" = "nothing attached" ] && [ -n "$SUSPECT" ] && [ "$FIX" -eq 1 ]; then
    TARGET=$SUSPECT
    remove_latched
    probe
    if [ -z "$SUSPECT" ]; then
      report usbcheck PASS "removed the latched node on $TARGET - the port the phone last used is clean"
      note "so the next arrival starts from a port that has not already failed"
    elif [ "$FIXED" -gt 0 ]; then
      report usbcheck WARN "removed $FIXED node(s), but $TARGET still shows a failure - reboot to finish clearing it"
    else
      report usbcheck WARN "could not remove the latched node on $TARGET - pnputil needs Administrator"
      [ -n "$FIXERR" ] && note "$FIXERR"
      note "open an Administrator prompt, or just reboot: either clears the node"
    fi
  elif [ "$VER" = "nothing attached" ] && [ -n "$SUSPECT" ]; then
    report usbcheck WARN "nothing attached, but a failed node is latched on $SUSPECT - the hub port the phone last used"
    note "that is what \"enumerates, then vanishes\" leaves behind: the port failed a"
    note "reset and Windows kept the broken node, so the next arrival repeats it."
    note "clear it with a reboot, or from an Administrator prompt:"
    note "  pnputil /remove-device \"USB\\VID_0000&PID_0001\\<instance id from usbcheck.ps1>\""
    note "(or run this script with --fix from that Administrator prompt)"
  elif [ "$VER" = "nothing attached" ]; then
    report usbcheck PASS "nothing attached on any port (expected while unplugged)"
  else
    report usbcheck WARN "$VER"
    note "something is on the bus in an unexpected state; read usbcheck.ps1 -v"
  fi
  [ "$VERBOSE" -eq 1 ] && note "evidence: $UC"
  [ "$VERBOSE" -eq 1 ] && note "evidence: phone ports='${PHONE_PORTS:-none}' failed ports='${BAD_PORTS:-none}'"
fi

# ------------------------------------------------------------ verdict
say ""
say "--------------------------------------------------------------------"
if [ "$NF" -gt 0 ]; then
  say "NO-GO  $NF failed, $NW warning(s) - fix the FAIL lines above first"
  say "       then run this again; only then is the arrival window worth spending"
  RC=1
elif [ "$NW" -gt 0 ]; then
  say "GO WITH WARNINGS  $NP passed, $NW unproven"
  say "       nothing blocks the flash, but the warnings are the untested parts"
  RC=2
else
  say "GO  $NP checks passed - this PC is not what is stopping you"
  say "       next: plug the phone in, then sh rescue/wait-and-flash.sh --check-only --timeout 10m"
  say "       (--check-only waits for the phone, so it needs that cap to ever return)"
  RC=0
fi
exit "$RC"
