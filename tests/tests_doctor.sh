#!/bin/sh
# tests/tests_doctor.sh - exercise rescue/doctor.sh branches a healthy PC cannot
# reach: no driver at all, packages that never bound, a package that declares the
# fastboot hardware ID and one that does not, a Google-style package that
# declares no VID_22B8 at all, a Motorola PID bound to the wrong service, USB
# selective suspend left on, a bundle that no longer matches its hashes, a
# usbcheck.ps1 copy planted where auto-discovery must not prefer it, and --fix
# against pnputil denied, elevated, and accepted-but-still-enumerated (the
# pending-reboot case).
#
# Replaying powershell.exe and powercfg feed canned evidence to the driver and
# power checks, so these assertions do not depend on what is installed on - or
# configured in - the machine running them.
set -u
. "$(dirname "$0")/lib.sh"

DOCBIN="$MQ_T/docbin"
mkdir -p "$DOCBIN"
cat > "$DOCBIN/powershell.exe" <<'EOF'
#!/bin/sh
[ -n "${DOCTOR_CASE:-}" ] && cat "$DOCTOR_CASE"
EOF
chmod +x "$DOCBIN/powershell.exe"

# Replays a power plan: DOCTOR_POWER=on (the Windows default) or off, and
# silent for "powercfg said nothing".
cat > "$DOCBIN/powercfg" <<'EOF'
#!/bin/sh
case "${DOCTOR_POWER:-on}" in
  silent) exit 0 ;;
  off)    ac=0x00000000; dc=0x00000000 ;;
  *)      ac=0x00000001; dc=0x00000001 ;;
esac
printf '    Power Setting GUID: 48e6b7a6-50f5-4782-a5d4-53bb8f07e226  (USB selective suspend setting)\n'
printf '      Current AC Power Setting Index: %s\n' "$ac"
printf '      Current DC Power Setting Index: %s\n' "$dc"
EOF
chmod +x "$DOCBIN/powercfg"

# Replays pnputil for --fix, so no suite can reach the real one and touch this
# machine's devices. denied is a non-elevated shell. ok simulates a completed
# removal by dropping the failed node from the replayed probe output, which is
# exactly what a removal does to the next enumeration. latched is the same success
# answer with the node left in place: what a removal accepted but not yet applied
# looks like until the next boot, and the only way to reach the doctor's re-probe.
cat > "$DOCBIN/pnputil" <<'EOF'
#!/bin/sh
printf '%s\n' "$*" >> "${PNPUTIL_LOG:-/dev/null}"
case "${DOCTOR_FIX:-denied}" in
  ok)
    [ -n "${DOCTOR_CASE:-}" ] && sed -i '/VID_0000/d' "$DOCTOR_CASE"
    printf 'Microsoft PnP Utility\n\nDevice removed successfully.\n'
    exit 0 ;;
  latched)
    printf 'Microsoft PnP Utility\n\nDevice removed successfully.\n'
    exit 0 ;;
esac
printf 'Microsoft PnP Utility\n\nFailed to remove device:  %s\nAccess is denied.\n' "$2"
exit 1
EOF
chmod +x "$DOCBIN/pnputil"

PATH="$DOCBIN:$PATH"
export PATH

: > "$MQ_T/uc.ps1"   # stand-in usbcheck.ps1 so the usbcheck line runs

# The exact key set the doctor reads, in the format the real PowerShell writes.
#   case_evidence <inst> <winusb> <other> <inf_n> <inf_list> <fb_decl> <fb_list>
#                 <adb_decl> <verdict> [pids] [services] [descs] [fb_winusb]
#                 [google_n] [google_list]
case_evidence() {
  cat <<EOF
VID22B8_INSTANCES=$1
VID22B8_WINUSB=$2
VID22B8_OTHER=$3
VID22B8_PIDS=${10:-}
VID22B8_SERVICES=${11:-}
VID22B8_WINUSB_DESCS=${12:-}
VID22B8_FASTBOOT_WINUSB=${13:-0}
MOTO_INF_COUNT=${4:-0}
MOTO_INF_LIST=${5:-}
MOTO_FASTBOOT_DECL=${6:-0}
MOTO_FASTBOOT_LIST=${7:-}
MOTO_ADB_DECL=${8:-0}
MOTO_ADB_LIST=
GOOGLE_PKG_COUNT=${14:-0}
GOOGLE_PKG_LIST=${15:-}
VERDICT: ${9:-nothing attached}
EOF
}

# $3 says what the power stub replays; the driver cases do not care, so they run
# with selective suspend off and keep asserting only what they are about.
run() { OUT=$(USBCHECK=$MQ_T/uc.ps1 DOCTOR_POWER=${3:-off} DOCTOR_CASE=$1 sh "$PROJ/rescue/doctor.sh" ${2:-} 2>&1); RC=$?; }

# 1: nothing installed at all -> FAIL, exit 1
case_evidence 0 0 0 0 '' 0 '' 0 > "$MQ_T/c1"; run "$MQ_T/c1"
chk "1 no-package exit" 1 "$RC"
chk "1 blames the missing package" 1 "$(has "$OUT" 'no installed package claims Motorola VID_22B8')"
chk "1 verdict line" 1 "$(has "$OUT" 'NO-GO')"

# 2: packages claim the VID, none declares the fastboot ID, nothing bound -> WARN
case_evidence 0 0 0 11 oem3.inf 0 '' 0 > "$MQ_T/c2"; run "$MQ_T/c2"
chk "2 unproven exit" 2 "$RC"
chk "2 counts the packages" 1 "$(has "$OUT" '11 package(s) claim VID_22B8')"
chk "2 says fastboot is unproven" 1 "$(has "$OUT" 'fastboot-mode binding is unproven')"
chk "2 verdict line" 1 "$(has "$OUT" 'GO WITH WARNINGS')"

# 3: a Motorola device exists but bound to something else -> FAIL
case_evidence 2 0 2 11 oem3.inf 0 '' 0 '' '2E76' 'usbstor' '' 0 > "$MQ_T/c3"; run "$MQ_T/c3"
chk "3 wrong-binding exit" 1 "$RC"
chk "3 names the service" 1 "$(has "$OUT" "bound to 'usbstor', not WinUSB")"

# 4: a package declares the fastboot hardware ID (this PC's case) -> PASS, exit 0
case_evidence 4 3 1 11 oem59.inf 1 oem59.inf 1 '' '2E76,2E80' 'WinUSB,usbstor' 'Motorola ADB Interface' 1 > "$MQ_T/c4"
run "$MQ_T/c4"
chk "4 strong-pass exit" 0 "$RC"
chk "4 names the package" 1 "$(has "$OUT" 'oem59.inf declares 22B8:2E80')"
chk "4 credits the live binding" 1 "$(has "$OUT" '1 22B8:2E80 device(s) are bound to WinUSB')"
chk "4 mentions adb mode" 1 "$(has "$OUT" '22B8:2E81 is declared too')"
chk "4 verdict line" 1 "$(has "$OUT" 'GO  ')"

# 5: WinUSB bound, Google-style driver installed, but NO package declares 2E80.
# That is the whole point of the rule: a bound Motorola adb interface plus
# Google's driver must not pass the fastboot tier.
case_evidence 3 3 0 11 oem3.inf 0 '' 1 '' '2E81' 'WinUSB' 'Motorola ADB Interface' 0 1 oem97.inf > "$MQ_T/c5"
run "$MQ_T/c5" --verbose
chk "5 undeclared exit" 2 "$RC"
chk "5 driver line warns" 1 "$(has "$OUT" 'driver    WARN')"
chk "5 names the missing ID" 1 "$(has "$OUT" 'no installed package declares 22B8:2E80')"
chk "5 says binding is unproven" 1 "$(has "$OUT" 'fastboot-mode binding is unproven')"
chk "5 blames Google for nothing" 1 "$(has "$OUT" 'declares no VID_22B8')"
chk "5 names the Motorola package" 1 "$(has "$OUT" 'motoandroid2.inf')"
chk "5 names the MSI" 1 "$(has "$OUT" 'Motorola_Mobile_Drivers_64bit.msi')"
chk "5 verbose pids" 1 "$(has "$OUT" "pids seen='2E81'")"
chk "5 not a pass" 0 "$(has "$OUT" 'driver    PASS')"

# 19: adb hardware ID declared, fastboot one not -> WARN, and it says which half
# it has. A package for adb mode alone never proves fastboot mode.
case_evidence 2 2 0 11 oem59.inf 0 '' 1 '' '2E81' 'WinUSB' 'Motorola ADB Interface' 0 > "$MQ_T/c19"
run "$MQ_T/c19"
chk "19 adb-only exit" 2 "$RC"
chk "19 still unproven" 1 "$(has "$OUT" 'no installed package declares 22B8:2E80')"
chk "19 does not credit adb" 0 "$(has "$OUT" '22B8:2E81 is declared too')"

# 20: nothing claims the VID and the Google driver is installed -> still FAIL.
# Installing Google's package is not a fix, and the line must not imply it is.
case_evidence 0 0 0 0 '' 0 '' 0 '' '' '' '' 0 1 oem97.inf > "$MQ_T/c20"
run "$MQ_T/c20"
chk "20 google-only exit" 1 "$RC"
chk "20 says it does not fix it" 1 "$(has "$OUT" 'so it does not fix this')"
chk "20 names the right package" 1 "$(has "$OUT" 'motoandroid2.inf')"
chk "20 not a pass" 0 "$(has "$OUT" 'driver    PASS')"

# 9: selective suspend left on -> WARN plus the exact command, exit 2
case_evidence 4 3 1 11 oem59.inf 1 oem59.inf 1 '' '2E76,2E80' 'WinUSB' 'Motorola ADB Interface' 1 > "$MQ_T/c9"
run "$MQ_T/c9" '' on
chk "9 suspend-on exit" 2 "$RC"
chk "9 names the setting" 1 "$(has "$OUT" 'USB selective suspend is ON')"
chk "9 says it is machine-wide" 1 "$(has "$OUT" 'follows the phone to every port')"
chk "9 gives the fix" 1 "$(has "$OUT" 'setacvalueindex')"
chk "9 still says the driver is fine" 1 "$(has "$OUT" 'declares 22B8:2E80')"

# 10: selective suspend off -> PASS on that line, and no fix printed
case_evidence 4 3 1 11 oem59.inf 1 oem59.inf 1 '' '2E76,2E80' 'WinUSB' 'Motorola ADB Interface' 1 > "$MQ_T/c10"
run "$MQ_T/c10" '' off
chk "10 suspend-off exit" 0 "$RC"
chk "10 says it is off" 1 "$(has "$OUT" 'USB selective suspend is off')"
chk "10 offers no command" 0 "$(has "$OUT" 'setacvalueindex')"

# 11: powercfg silent -> WARN, not a crash and not a guess
run "$MQ_T/c10" '' silent
chk "11 unreadable-power exit" 2 "$RC"
chk "11 admits it cannot read it" 1 "$(has "$OUT" 'powercfg gave no readable index')"

# 6: powershell silent -> WARN, not a crash
: > "$MQ_T/c6"; run "$MQ_T/c6"
chk "6 silent-ps exit" 2 "$RC"
chk "6 admits it cannot tell" 1 "$(has "$OUT" 'PowerShell gave no answer')"

# 7: a bus in a bad state is surfaced, not swallowed
case_evidence 0 0 0 11 oem3.inf 0 '' 0 'nothing attached; 1 stale node latched' > "$MQ_T/c7"
run "$MQ_T/c7"
chk "7 warns on bus state" 1 "$(has "$OUT" 'stale node latched')"

# 8: broken bundle -> FAIL, independent of the driver
mkdir -p "$MQ_T/bad"
cp "$PROJ/rescue/doctor.sh" "$MQ_T/bad/doctor.sh"
printf 'wrong content\n' > "$MQ_T/bad/init_boot.img"
printf 'deadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef  init_boot.img\n' > "$MQ_T/bad/SHA256SUMS"
OUT=$(USBCHECK=$MQ_T/uc.ps1 DOCTOR_CASE=$MQ_T/c4 sh "$MQ_T/bad/doctor.sh" 2>&1); RC=$?
chk "8 bad-bundle exit" 1 "$RC"
chk "8 names the file" 1 "$(has "$OUT" 'init_boot.img: FAILED')"

# 12: the probe beside the script wins over a copy one level up (and /tmp comes
# later still), so the bus line cannot quietly come from a stale copy somewhere
# else. Only the path matters here: the replayed powershell supplies the verdict.
mkdir -p "$MQ_T/ship"
cp "$PROJ/rescue/doctor.sh" "$MQ_T/ship/doctor.sh"
printf 'Write-Output "VERDICT: nothing attached"\n' > "$MQ_T/ship/usbcheck.ps1"
printf 'Write-Output "VERDICT: decoy must not win"\n' > "$MQ_T/usbcheck.ps1"
OUT=$(env -u USBCHECK DOCTOR_POWER=off DOCTOR_CASE=$MQ_T/c10 sh "$MQ_T/ship/doctor.sh" --verbose 2>&1); RC=$?
chk "12 beside-script probe wins" 1 "$(has "$OUT" "evidence: $MQ_T/ship/usbcheck.ps1")"
chk "12 copy one level up ignored" 0 "$(has "$OUT" "evidence: $MQ_T/usbcheck.ps1")"
rm -f "$MQ_T/usbcheck.ps1"

# 13: a failed node still latched on the hub port the phone used -> WARN, exit 2,
# even though the verdict is "nothing attached". Same layout as the real probe:
# verdict first, then the stale-node history it expects the doctor to ignore.
case_evidence 4 3 1 11 oem59.inf 1 oem59.inf 1 '' '2E76,2E80' 'WinUSB' 'Motorola ADB Interface' 1 > "$MQ_T/c13"
cat >> "$MQ_T/c13" <<'EOF'
ignored 2 stale node(s) - these are history, not the cable in the port now:
  USB\VID_22B8&PID_2E80\PHONE_SERIAL  Port_#0019.Hub_#0002  parent=ROOT_HUB30\4  [Unknown, arrived 30h22m ago, removed 30h22m ago]
  USB\VID_0000&PID_0001\5&323A54A6&0&19  Port_#0019.Hub_#0002  parent=ROOT_HUB30\4  [Error, arrived 30h7m ago, never removed]
EOF
run "$MQ_T/c13" '' off
chk "13 latched-node exit" 2 "$RC"
chk "13 names the port" 1 "$(has "$OUT" 'latched on Port_#0019.Hub_#0002')"
chk "13 gives the remedy" 1 "$(has "$OUT" 'pnputil /remove-device')"

# 14: the same failure on a different hub port is somebody else's history -> PASS
sed 's/Port_#0019\.Hub_#0002  parent=ROOT_HUB30\\4  \[Error/Port_#0022.Hub_#0002  parent=ROOT_HUB30\\4  [Error/' \
  "$MQ_T/c13" > "$MQ_T/c14"
run "$MQ_T/c14" '' off
chk "14 other port exit" 0 "$RC"
chk "14 no false alarm" 0 "$(has "$OUT" 'failed node is latched')"
chk "14 still nothing attached" 1 "$(has "$OUT" 'nothing attached on any port')"

# 15: --fix without Administrator -> says so, passes on the reason, changes
# nothing, and does not pretend the port was cleaned.
cp "$MQ_T/c13" "$MQ_T/c15"
: > "$MQ_T/pnputil.calls"
OUT=$(PNPUTIL_LOG=$MQ_T/pnputil.calls DOCTOR_FIX=denied USBCHECK=$MQ_T/uc.ps1 \
  DOCTOR_POWER=off DOCTOR_CASE=$MQ_T/c15 sh "$PROJ/rescue/doctor.sh" --fix 2>&1); RC=$?
chk "15 needs-admin exit" 2 "$RC"
chk "15 says it needs Administrator" 1 "$(has "$OUT" 'pnputil needs Administrator')"
chk "15 passes on the reason" 1 "$(has "$OUT" 'Access is denied')"
chk "15 claims no removal" 0 "$(has "$OUT" 'is clean')"
chk "15 did try the node" 1 "$(grep -c 'remove-device.*VID_0000' "$MQ_T/pnputil.calls" | tr -d ' ')"

# 16: --fix from an elevated shell removes it and re-probes, so the "clean" line
# is the next enumeration's verdict and not pnputil's own claim.
cp "$MQ_T/c13" "$MQ_T/c16"
OUT=$(DOCTOR_FIX=ok USBCHECK=$MQ_T/uc.ps1 DOCTOR_POWER=off DOCTOR_CASE=$MQ_T/c16 \
  sh "$PROJ/rescue/doctor.sh" --fix 2>&1); RC=$?
chk "16 fixed exit" 0 "$RC"
chk "16 reports the removal" 1 "$(has "$OUT" 'removed the latched node on Port_#0019.Hub_#0002')"
chk "16 the port is clean" 1 "$(has "$OUT" 'usbcheck  PASS')"
chk "16 not still warning" 0 "$(has "$OUT" 'failed node is latched')"

# 17: --fix never touches a failure that is not on the phone's own port
: > "$MQ_T/pnputil.calls"
OUT=$(PNPUTIL_LOG=$MQ_T/pnputil.calls DOCTOR_FIX=ok USBCHECK=$MQ_T/uc.ps1 \
  DOCTOR_POWER=off DOCTOR_CASE=$MQ_T/c14 sh "$PROJ/rescue/doctor.sh" --fix 2>&1); RC=$?
chk "17 other-port exit" 0 "$RC"
chk "17 made no pnputil call" 0 "$([ -s "$MQ_T/pnputil.calls" ] && echo 1 || echo 0)"

# 18: pnputil accepts the removal but the node is still enumerated -> the port is
# not called clean. That is the pending-reboot state, and it is why --fix judges
# itself by the re-probe: a removal that pnputil reported as successful is not
# evidence the bus changed.
cp "$MQ_T/c13" "$MQ_T/c18"
OUT=$(DOCTOR_FIX=latched USBCHECK=$MQ_T/uc.ps1 DOCTOR_POWER=off DOCTOR_CASE=$MQ_T/c18 \
  sh "$PROJ/rescue/doctor.sh" --fix 2>&1); RC=$?
chk "18 still-latched exit" 2 "$RC"
chk "18 reports the removal" 1 "$(has "$OUT" 'removed 1 node(s)')"
chk "18 names the port" 1 "$(has "$OUT" 'Port_#0019.Hub_#0002 still shows a failure')"
chk "18 asks for a reboot" 1 "$(has "$OUT" 'reboot to finish clearing it')"
chk "18 claims no clean port" 0 "$(has "$OUT" 'is clean')"

summary "doctor"
