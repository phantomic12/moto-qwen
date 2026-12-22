#!/bin/sh
# tests/tests_flash.sh - exercise rescue/flash.sh and bench/run_on_device.sh
# against stub fastboot/adb. Builds the stand-in bundle the waiter suite reuses,
# so this one must run first (tests/run-all.sh enforces that).
set -u
. "$(dirname "$0")/lib.sh"

FILES="init_boot.img init_boot-magisk-31100-1-5-avbfix.img boot.img vendor_boot.img dtbo.img vbmeta.img vbmeta_system.img recovery.img"
mibundle() {
  mkdir -p "$B"
  for f in $FILES; do printf 'dummy payload for %s\n' "$f" > "$B/$f"; done
  ( cd "$B" && sha256sum $FILES > SHA256SUMS )
}
mibundle
cp "$PROJ/rescue/flash.sh" "$B/flash.sh"
echo "stand-in bundle: $(wc -l < "$B/SHA256SUMS") hashes in $B"

# ---------------------------------------------------------------- A dry run
reset_stubs
OUT=$(FB_SERIAL=PHONE_SERIAL sh "$B/flash.sh" -n 2>&1); RC=$?
chk "A dry-run exit" 0 "$RC"
chk "A verifies 8 files" 1 "$(has "$OUT" '8 file(s) match')"
chk "A plans the right partition" 1 "$(has "$OUT" 'fastboot flash init_boot_b init_boot.img')"
chk "A routes bootloader->fastbootd" 1 "$(has "$OUT" 'would run')"
chk "A admits the build is unreadable here" 1 "$(has "$OUT" 'not checked: fastboot cannot read it')"
chk "A writes nothing in dry run" 0 "$(count_in 'flash init_boot')"

# ---------------------------------------------- A2 a fastbootd device is found
# In fastbootd the state column reads "fastbootd", not "fastboot". The gate
# must find the device there, or a run started after the reboot sees nothing.
reset_stubs
: > "$MQ_T/fb.state"
OUT=$(FB_SERIAL=PHONE_SERIAL FB_DEV_MODE=fastbootd sh "$B/flash.sh" -n 2>&1); RC=$?
chk "A2 fastbootd device exit" 0 "$RC"
chk "A2 fastbootd device found" 1 "$(has "$OUT" 'serial PHONE_SERIAL, product rtwo')"
chk "A2 fastbootd mode recognised" 1 "$(has "$OUT" 'fastbootd is there')"
chk "A2 fastbootd writes nothing in dry run" 0 "$(count_in 'flash init_boot')"

# -------------------------------------------------------------- B wrong serial
reset_stubs
OUT=$(FB_SERIAL=OTHER1234 sh "$B/flash.sh" -n 2>&1); RC=$?
chk "B wrong-serial exit" 3 "$RC"
chk "B names the attached serial" 1 "$(has "$OUT" 'OTHER1234')"
chk "B never flashes" 0 "$(count_in 'flash init_boot')"

# ---------------------------------------------------------- C corrupt bundle
reset_stubs
printf 'corrupt\n' >> "$B/boot.img"
OUT=$(FB_SERIAL=PHONE_SERIAL sh "$B/flash.sh" -n 2>&1); RC=$?
chk "C bad-checksum exit" 2 "$RC"
chk "C touches no device at all" 0 "$(count_in 'fastboot')"
mibundle

# ------------------------------------------------------------------ D --magisk
OUT=$(FB_SERIAL=PHONE_SERIAL sh "$B/flash.sh" -n --magisk 2>&1); RC=$?
chk "D magisk exit" 0 "$RC"
chk "D flashes the patched image" 1 "$(has "$OUT" 'init_boot-magisk-31100-1-5-avbfix.img')"

# --------------------------------------------------------------- E --from-adb
reset_stubs
rm -rf "$B/captures"
OUT=$(FB_SERIAL= sh "$B/flash.sh" -n --from-adb 2>&1); RC=$?
chk "E from-adb exit" 0 "$RC"
chk "E checks the build first" 1 "$(has "$OUT" 'matches the bundle')"
chk "E dry run issues no adb reboot" 0 "$([ -e "$MQ_T/fb.booting" ] && echo 1 || echo 0)"
chk "E dry run sends no fastboot flash" 0 "$(count_in 'flash init_boot')"
chk "E dry run says the reboot is skipped" 1 "$(has "$OUT" 'dry run: would reboot PHONE_SERIAL to the bootloader')"
chk "E dry run says it stopped before fastboot" 1 "$(has "$OUT" 'stopped before fastboot, the phone was not rebooted, nothing was written')"
chk "E dry run says capture skipped" 1 "$(has "$OUT" 'screen   before: skipped in dry run')"
chk "E dry run saves no screen capture" 0 "$([ -e "$B/captures" ] && echo 1 || echo 0)"

# ------------------------------------------------------------ F real flash run
reset_stubs
rm -rf "$B/captures"
OUT=$(FB_SERIAL=PHONE_SERIAL sh "$B/flash.sh" 2>&1); RC=$?
chk "F flash exit" 0 "$RC"
chk "F switches to fastbootd first" 1 "$(count_in 'reboot fastboot')"
chk "F issues the flash" 1 "$(count_in 'flash init_boot_b')"
chk "F flashes the stock image" 1 "$(has "$(grep 'flash init_boot_b' "$MQ_T/fb.calls")" '/init_boot.img')"
chk "F reboots after flashing" 1 "$(has "$(tail -1 "$MQ_T/fb.calls")" 'reboot')"
chk "F reads the partition before writing it" 1 "$(awk 'index($0,"partition-size:init_boot_b"){p=NR} index($0,"flash init_boot_b"){f=NR} END{print (p && f && p < f) ? 1 : 0}' "$MQ_T/fb.calls")"
chk "F saves the after screen capture" 1 "$(ls "$B/captures"/after-*.png 2>/dev/null | wc -l | tr -d ' ')"
chk "F says where the capture is" 1 "$(has "$OUT" 'screen   after ->')"
chk "F no before capture when starting in fastboot" 0 "$(ls "$B/captures"/before-*.png 2>/dev/null | wc -l | tr -d ' ')"

# ------------------------------------------- F3 --from-adb captures before and after
reset_stubs
rm -rf "$B/captures"
OUT=$(FB_SERIAL= sh "$B/flash.sh" --from-adb 2>&1); RC=$?
chk "F3 from-adb real flash exit" 0 "$RC"
chk "F3 saves the before capture" 1 "$(ls "$B/captures"/before-*.png 2>/dev/null | wc -l | tr -d ' ')"
chk "F3 saves the after capture" 1 "$(ls "$B/captures"/after-*.png 2>/dev/null | wc -l | tr -d ' ')"
chk "F3 says where the before capture is" 1 "$(has "$OUT" 'screen   before ->')"
chk "F3 says where the after capture is" 1 "$(has "$OUT" 'screen   after ->')"
chk "F3 captures before the reboot" 1 "$(printf '%s\n' "$OUT" | awk '/screen   before ->/{b=NR} /rebooting /{r=NR} END{print (b && r && b < r) ? 1 : 0}')"
chk "F3 captures after the flash" 1 "$(printf '%s\n' "$OUT" | awk '/-- flashed/{f=NR} /screen   after ->/{a=NR} END{print (f && a && f < a) ? 1 : 0}')"

# ------------------------------- F5 after capture waits for the home screen
# sys.boot_completed turns 1 while the display still says "Phone is starting".
# The after capture must wait until the launcher window has focus, and then
# check again after a short settle so an old starting frame is not saved.
reset_stubs
rm -rf "$B/captures"
OUT=$(FB_SERIAL= FAKE_STARTING_POLLS=2 sh "$B/flash.sh" --from-adb 2>&1); RC=$?
chk "F5 flash exit with a late home screen" 0 "$RC"
chk "F5 polled through the starting screen and rechecked" 4 "$(cat "$MQ_T/focus.calls" 2>/dev/null || echo 0)"
chk "F5 saves the before capture" 1 "$(ls "$B/captures"/before-*.png 2>/dev/null | wc -l | tr -d ' ')"
chk "F5 saves the after capture" 1 "$(ls "$B/captures"/after-*.png 2>/dev/null | wc -l | tr -d ' ')"
chk "F5 says where the after capture is" 1 "$(has "$OUT" 'screen   after ->')"
chk "F5 waits before the after capture" 1 "$(printf '%s\n' "$OUT" | awk '/waiting up to 120 s for Android/{w=NR} /screen   after ->/{a=NR} END{print (w && a && w < a) ? 1 : 0}')"

# ------------------------------------------- F4 a failed capture never fails a flash
reset_stubs
rm -rf "$B/captures"
OUT=$(FB_SERIAL=PHONE_SERIAL FAKE_SCREENCAP_FAIL=1 sh "$B/flash.sh" 2>&1); RC=$?
chk "F4 failed capture keeps flash exit 0" 0 "$RC"
chk "F4 failed capture is reported" 1 "$(has "$OUT" 'screen   after: not captured')"
chk "F4 failed capture leaves no file" 0 "$(ls "$B/captures" 2>/dev/null | wc -l | tr -d ' ')"

# ------------------------------------------------------------- F2 reboot drops USB
# The phone resets its USB link to enter fastbootd, so `fastboot reboot fastboot`
# can return nonzero even though the reboot was accepted. The script must trust
# fastbootd answering is-userspace=yes, not that exit code.
reset_stubs
OUT=$(FB_SERIAL=PHONE_SERIAL FB_REBOOT_RC=1 sh "$B/flash.sh" 2>&1); RC=$?
chk "F2 nonzero reboot exit does not stop the flash" 0 "$RC"
chk "F2 reached fastbootd anyway" 1 "$(has "$OUT" 'fastbootd is up')"
chk "F2 issued the flash" 1 "$(count_in 'flash init_boot_b')"

# ------------------------------------------------------------- G bench, good
H=$(sha256sum "$PROJ/bench/bin/ufs_rand-aarch64" | cut -c1-64)
rm -f "$PROJ"/bench/out/*.log
OUT=$(FAKE_REMOTE_HASH=$H FAKE_RUN_RC=4 sh "$PROJ/bench/run_on_device.sh" --secs 1 2>&1); RC=$?
chk "G bench propagates exit 4" 4 "$RC"
chk "G push hash verified" 1 "$(has "$OUT" 'matches on the device')"
chk "G auto-detects the model" 1 "$(has "$OUT" '/data/models/qwen4-35b-a3b-2bit.gguf')"
chk "G reports not-from-flash" 1 "$(has "$OUT" 'not from flash')"

# -------------------------------------------------------- H bench, bad push
OUT=$(FAKE_REMOTE_HASH=deadbeef FAKE_RUN_RC=0 sh "$PROJ/bench/run_on_device.sh" --secs 1 2>&1); RC=$?
chk "H bad-hash exit" 1 "$RC"
chk "H refuses before running" 0 "$(has "$OUT" '== 4/5')"

# ------------------------------------- I real bundle, real files, no device
OUT=$(sh "$PROJ/rescue/flash.sh" -n 2>&1); RC=$?
chk "I real bundle checksums pass" 1 "$(has "$OUT" '8 file(s) match')"
chk "I stops at the device gate" 3 "$RC"

# ------------------------------------ J firmware build guard (--from-adb only)
# The compared value is ro.build.display.id - the same kind of string the bundle
# records. ro.build.version.incremental is printed as detail and must never
# change the verdict, so both directions of that are tested here.

# same display id -> passes, and the incremental shows up as detail
reset_stubs
OUT=$(FB_SERIAL= FAKE_DISPLAY=W1TRS36H.56-13-1-5 FAKE_BUILD=5397f0-6e6e1 sh "$B/flash.sh" -n --from-adb 2>&1); RC=$?
chk "J same display id passes" 0 "$RC"
chk "J says it matches" 1 "$(has "$OUT" 'matches the bundle')"
chk "J prints the incremental as detail" 1 "$(has "$OUT" '5397f0-6e6e1')"

# different display id -> stops, even when the incremental looks like the bundle
reset_stubs
OUT=$(FB_SERIAL= FAKE_DISPLAY=W1TRS36H.99-0-0 FAKE_BUILD=W1TRS36H.56-13-1-5 sh "$B/flash.sh" -n --from-adb 2>&1); RC=$?
chk "J mismatch exit" 5 "$RC"
chk "J names the phone's build" 1 "$(has "$OUT" 'W1TRS36H.99-0-0')"
chk "J names the bundle's build" 1 "$(has "$OUT" "this bundle is 'W1TRS36H.56-13-1-5'")"
chk "J promises nothing written" 1 "$(has "$OUT" 'Nothing was written')"
chk "J does not reboot the phone" 0 "$(has "$OUT" 'rebooting')"
chk "J never flashes" 0 "$(count_in 'flash init_boot')"

# a right-looking incremental alone must not save a wrong build
reset_stubs
OUT=$(FB_SERIAL= FAKE_DISPLAY=W1TRS36H.99-0-0 FAKE_BUILD=W1TRS36H.56-13-1-5 sh "$B/flash.sh" -n --from-adb --allow-build-mismatch 2>&1); RC=$?
chk "J override continues" 0 "$RC"
chk "J override says so" 1 "$(has "$OUT" 'continuing as told')"
chk "J override still writes nothing" 0 "$(count_in 'flash init_boot')"

# the older -1-3 build must still stop the -1-5 bundle
reset_stubs
OUT=$(FB_SERIAL= FAKE_DISPLAY=W1TRS36H.56-13-1-3 FAKE_BUILD=5397f0-6e6e1 sh "$B/flash.sh" -n --from-adb 2>&1); RC=$?
chk "J the older -1-3 build stops the -1-5 bundle" 5 "$RC"
chk "J reports the older display id" 1 "$(has "$OUT" "the phone runs 'W1TRS36H.56-13-1-3'")"

# a wrong incremental alone must not stop it
reset_stubs
OUT=$(FB_SERIAL= FAKE_DISPLAY=W1TRS36H.56-13-1-5 FAKE_BUILD=deadbeef99 sh "$B/flash.sh" -n --from-adb 2>&1); RC=$?
chk "J incremental alone never decides" 0 "$RC"

reset_stubs
OUT=$(FB_SERIAL= FAKE_DISPLAY= sh "$B/flash.sh" -n --from-adb 2>&1); RC=$?
chk "J unreadable build continues" 0 "$RC"
chk "J unreadable build warns" 1 "$(has "$OUT" 'build    unreadable')"

reset_stubs
OUT=$(FB_SERIAL= FAKE_DISPLAY=W1TRS36H.99-0-0 sh "$B/flash.sh" -n --from-adb --build W1TRS36H.99-0-0 2>&1); RC=$?
chk "J --build moves the expectation" 0 "$RC"
chk "J --build reports a match" 1 "$(has "$OUT" 'matches the bundle')"

# ------------------------------------- K pre-write checks (read-only getvars)
reset_stubs
OUT=$(FB_SERIAL=PHONE_SERIAL sh "$B/flash.sh" -n 2>&1); RC=$?
chk "K passing checks exit" 0 "$RC"
chk "K reports the partition size" 1 "$(has "$OUT" 'partition init_boot_b  8388608 bytes')"
chk "K reports slot-count" 1 "$(has "$OUT" "2, and current-slot 'b' is one of them")"
chk "K reports max-download-size" 1 "$(has "$OUT" 'max-download-size 805306368 per download')"
chk "K says the image fits" 1 "$(has "$OUT" 'fits')"
chk "K checks wrote nothing" 0 "$(count_in 'flash init_boot')"

reset_stubs
OUT=$(FB_SERIAL=PHONE_SERIAL FB_PART_SIZE=0x10 sh "$B/flash.sh" -n 2>&1); RC=$?
chk "K small partition exit" 3 "$RC"
chk "K small partition explains" 1 "$(has "$OUT" 'would not fit')"
chk "K small partition wrote nothing" 0 "$(count_in 'flash init_boot')"

reset_stubs
OUT=$(FB_SERIAL=PHONE_SERIAL FB_PART_SIZE=0 sh "$B/flash.sh" -n 2>&1); RC=$?
chk "K empty partition exit" 3 "$RC"
chk "K empty partition explains" 1 "$(has "$OUT" 'with size 0')"

reset_stubs
OUT=$(FB_SERIAL=PHONE_SERIAL FB_SLOT_COUNT=1 sh "$B/flash.sh" -n 2>&1); RC=$?
chk "K single-slot exit" 3 "$RC"
chk "K single-slot explains" 1 "$(has "$OUT" 'A-only device')"
chk "K single-slot wrote nothing" 0 "$(count_in 'flash init_boot')"

# max-download-size is a chunk size, not an image ceiling: the host splits a
# bigger image into several downloads, so a tiny value must never refuse a write.
reset_stubs
OUT=$(FB_SERIAL=PHONE_SERIAL FB_MAXDL=4 sh "$B/flash.sh" -n 2>&1); RC=$?
chk "K tiny max-download-size does not block" 0 "$RC"
chk "K tiny max-download-size says chunk size" 1 "$(has "$OUT" 'max-download-size 4 per download')"
chk "K tiny max-download-size promises a split" 1 "$(has "$OUT" 'bigger is split, not refused')"
chk "K tiny max-download-size wrote nothing" 0 "$(count_in 'flash init_boot')"

reset_stubs
OUT=$(FB_SERIAL=PHONE_SERIAL FB_MAXDL=4 sh "$B/flash.sh" 2>&1); RC=$?
chk "K tiny max-download-size flashes anyway" 0 "$RC"
chk "K tiny max-download-size issues the flash" 1 "$(count_in 'flash init_boot_b')"

# garbage and 0 both mean "not a usable chunk size": still not a gate, and not
# printed as though it were one.
reset_stubs
OUT=$(FB_SERIAL=PHONE_SERIAL FB_MAXDL=garbage sh "$B/flash.sh" -n 2>&1); RC=$?
chk "K unparseable max-download-size does not block" 0 "$RC"
chk "K unparseable max-download-size is admitted" 1 "$(has "$OUT" 'max-download-size not readable')"

reset_stubs
OUT=$(FB_SERIAL=PHONE_SERIAL FB_MAXDL=0 sh "$B/flash.sh" -n 2>&1); RC=$?
chk "K zero max-download-size does not block" 0 "$RC"
chk "K zero max-download-size is admitted" 1 "$(has "$OUT" 'max-download-size not readable')"
chk "K zero max-download-size not called a chunk" 0 "$(has "$OUT" 'max-download-size 0 per download')"

reset_stubs
OUT=$(FB_SERIAL=PHONE_SERIAL FB_PART_SIZE=garbage sh "$B/flash.sh" -n 2>&1); RC=$?
chk "K unparseable size does not block" 0 "$RC"
chk "K unparseable size is admitted" 1 "$(has "$OUT" 'size not reported')"

# ------------------------- L a dropped read is retried, not believed
# A phone that is re-enumerating answers one getvar with nothing; that must not
# turn into "product not reported" and it must not abort the run.
reset_stubs
OUT=$(FB_SERIAL=PHONE_SERIAL FB_TRANSIENT=1 sh "$B/flash.sh" -n 2>&1); RC=$?
chk "L transient-read exit" 0 "$RC"
chk "L recovered the dropped read" 1 "$(has "$OUT" 'product rtwo')"
chk "L asked product twice" 2 "$(count_in 'getvar product')"
chk "L still wrote nothing" 0 "$(count_in 'flash init_boot')"

# ------------------- M a write that times out is reported, never retried
# exit 124 means the watchdog fired, not that the device refused the image: the
# phone may still be writing. That has to stop the run with exit 4, say the
# state is unknown, and not send the write a second time.
RT=$(command -v timeout)                 # the real one, for the guard below
TOBIN=$(mk_fake_timeout)
reset_stubs
OUT=$("$RT" 60 env PATH="$TOBIN:$PATH" FB_TO_KILL=flash FB_SERIAL=PHONE_SERIAL \
  sh "$B/flash.sh" 2>&1); RC=$?
chk "M write-timeout exit" 4 "$RC"
chk "M says the link stopped answering" 1 "$(has "$OUT" 'stopped answering mid-write')"
chk "M calls the device state unknown" 1 "$(has "$OUT" 'state is unknown')"
chk "M does not claim success" 0 "$(has "$OUT" '-- flashed')"
chk "M does not reboot a half-written phone" 0 \
  "$(awk '$NF == "reboot" { n++ } END { print n + 0 }' "$MQ_T/fb.calls" 2>/dev/null)"

rm -f "$PROJ"/bench/out/*.log
rmdir "$PROJ/bench/out" 2>/dev/null

summary "flash + bench"
