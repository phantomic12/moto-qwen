#!/bin/sh
# tests/tests_wait.sh - exercise rescue/wait-and-flash.sh.
# Needs the stand-in bundle tests_flash.sh builds, so it runs second.
set -u
. "$(dirname "$0")/lib.sh"

UC_STUB="$TESTS/stubs/usbcheck.ps1"

# wait-and-flash.sh runs usbcheck.ps1 through powershell.exe. On a host without
# PowerShell, replay the simple Write-Output lines of the stub script so the
# probe and its verdict parsing still run. On Windows the real PowerShell stays
# in use.
if ! command -v powershell.exe >/dev/null 2>&1; then
  WBIN="$MQ_T/waitbin"
  mkdir -p "$WBIN"
  cat > "$WBIN/powershell.exe" <<'EOF'
#!/bin/sh
f=""
while [ $# -gt 0 ]; do
  if [ "$1" = "-File" ]; then shift; f=${1:-}; fi
  shift
done
[ -n "$f" ] && [ -f "$f" ] || exit 0
sed -n "s/^[[:space:]]*Write-Output[[:space:]]*'\(.*\)'[[:space:]]*$/\1/p" "$f"
EOF
  chmod +x "$WBIN/powershell.exe"
  PATH="$WBIN:$PATH"
  export PATH
fi

[ -f "$B/SHA256SUMS" ] || { echo "!! run tests_flash.sh first to build the stand-in bundle"; exit 1; }
cp "$PROJ/rescue/wait-and-flash.sh" "$B/wait-and-flash.sh"
cp "$UC_STUB" "$B/usbcheck.ps1"   # so auto-discovery finds one inside the bundle

# ------------------------- A: auto-discovered usbcheck, device appears mid-wait
reset_stubs
( sleep 3; : > "$MQ_T/fb.booting" ) &
BG=$!
OUT=$(FB_SERIAL= timeout 90 sh "$B/wait-and-flash.sh" --interval 1 --check-only 2>&1); RC=$?
wait $BG 2>/dev/null
chk "A waits then reports ready" 0 "$RC"
chk "A auto-found the bundled usbcheck" 1 "$(has "$OUT" "usbcheck   $B/usbcheck.ps1")"
chk "A printed its verdict" 1 "$(has "$OUT" 'usb: nothing attached')"
chk "A reports the device it found" 1 "$(has "$OUT" 'serial PHONE_SERIAL, product rtwo')"
chk "A shows its plan" 1 "$(has "$OUT" 'fastboot flash init_boot_b')"
chk "A stopped at the dry run" 1 "$(has "$OUT" '--check-only')"
chk "A wrote nothing" 0 "$(count_in 'flash init_boot')"
chk "A never ran the real flash" 0 "$(has "$OUT" 'flashing now')"
chk "A says it fires unprompted" 1 "$(has "$OUT" 'with no prompt')"

# ------------------------------------------------------ B: it fires by itself
reset_stubs
( sleep 2; : > "$MQ_T/fb.booting" ) &
BG=$!
OUT=$(USBCHECK=$UC_STUB FB_SERIAL= timeout 60 sh "$B/wait-and-flash.sh" --interval 1 2>&1); RC=$?
wait $BG 2>/dev/null
chk "B flash ran on its own" 0 "$RC"
chk "B says it is flashing" 1 "$(has "$OUT" 'flashing now')"
chk "B issued the flash" 1 "$(count_in 'flash init_boot_b')"
chk "B exited clean" 1 "$(has "$OUT" 'flash exited 0')"

# ------------------------------------- C: wrong device is fatal, not a loop
reset_stubs
OUT=$(USBCHECK=$UC_STUB FB_SERIAL=OTHER1234 timeout 40 sh "$B/wait-and-flash.sh" --interval 1 2>&1); RC=$?
chk "C wrong-device exit" 3 "$RC"
chk "C says why" 1 "$(has "$OUT" 'OTHER1234')"
chk "C stops after one attempt" 0 "$(has "$OUT" '#2')"
chk "C never flashes" 0 "$(count_in 'flash init_boot')"

# ------------------------------------------------- D: timeout ends the wait
reset_stubs
OUT=$(USBCHECK=$UC_STUB FB_SERIAL= timeout 60 sh "$B/wait-and-flash.sh" --interval 1 --check-only --timeout 5s 2>&1); RC=$?
chk "D timeout exit" 5 "$RC"
chk "D explains itself" 1 "$(has "$OUT" 'gave up after 5s')"
chk "D polled repeatedly" 1 "$(has "$OUT" '#2')"

# ------------------------------------------------- E: broken bundle aborts
reset_stubs
printf 'x\n' >> "$B/dtbo.img"
OUT=$(USBCHECK=$UC_STUB FB_SERIAL=PHONE_SERIAL timeout 40 sh "$B/wait-and-flash.sh" --interval 1 2>&1); RC=$?
chk "E checksum failure exit" 2 "$RC"
chk "E does not loop" 0 "$(has "$OUT" '#2')"
printf 'dummy payload for dtbo.img\n' > "$B/dtbo.img"
( cd "$B" && sha256sum init_boot.img init_boot-magisk-31100-1-5-avbfix.img boot.img vendor_boot.img dtbo.img vbmeta.img vbmeta_system.img recovery.img > SHA256SUMS )

# ------------------------- F: the usbcheck probe is throttled, not repeated
reset_stubs
OUT=$(USBCHECK=$UC_STUB FB_SERIAL= timeout 40 sh "$B/wait-and-flash.sh" --interval 1 --check-only --timeout 4s --usbcheck-every 3600 2>&1); RC=$?
chk "F throttled probe keeps waiting" 5 "$RC"
chk "F polled more than once" 1 "$(has "$OUT" '#2')"
chk "F probed on one tick only" 1 "$(count_out '| usb:')"
chk "F repeats no stale answer" 0 "$(has "$OUT" 's ago)')"

# --------------------------------- G: --usbcheck-every 0 turns the probe off
reset_stubs
OUT=$(USBCHECK=$UC_STUB FB_SERIAL= timeout 40 sh "$B/wait-and-flash.sh" --interval 1 --check-only --timeout 3s --usbcheck-every 0 2>&1); RC=$?
chk "G probe-off still waits" 5 "$RC"
chk "G never probes" 0 "$(count_out '| usb: nothing')"
chk "G says it is off" 1 "$(has "$OUT" '(disabled)')"

# ---------------------- H: a dry run that hits its watchdog is not a verdict
# timeout(1) exiting 124 means the link stopped answering, which is "not ready
# yet" - the wait must keep polling instead of stopping or claiming a bad phone.
RT=$(command -v timeout)                 # the real one, for the guard below
TOBIN=$(mk_fake_timeout)
reset_stubs
OUT=$("$RT" 60 env PATH="$TOBIN:$PATH" FB_TO_KILL=-n USBCHECK=$UC_STUB FB_SERIAL= \
  sh "$B/wait-and-flash.sh" --interval 1 --check-only --timeout 3s 2>&1); RC=$?
chk "H watchdog exit" 5 "$RC"
chk "H names the 240 s watchdog" 1 "$(has "$OUT" 'hit its 240 s watchdog')"
chk "H keeps waiting" 1 "$(has "$OUT" 'the wait continues')"
chk "H polled again after it" 1 "$(has "$OUT" '#2')"
chk "H never flashes" 0 "$(count_in 'flash init_boot')"

summary "waiter"
