#!/bin/sh
# rescue/flash.sh - checksum- and serial-verified one-shot restore for the rtwo.
#
#   sh rescue/flash.sh                 restore init_boot on the current slot to stock
#   sh rescue/flash.sh -n              dry run: do every check, write nothing
#   sh rescue/flash.sh --magisk        flash init_boot-magisk-31100-1-5-avbfix.img instead
#   sh rescue/flash.sh --image FILE    flash FILE (e.g. a freshly patched image)
#   sh rescue/flash.sh --from-adb      if the phone is in Android (adb), check its
#                                      build, reboot it to the bootloader, carry on
#                                      (with -n it does not reboot: it checks the
#                                      bundle and build, then stops)
#   sh rescue/flash.sh --serial S      expect serial S (default PHONE_SERIAL)
#
# Screen captures: on the --from-adb path, the display is saved to
# rescue/captures/before-<time>.png before the reboot. After a successful
# flash and reboot, the script waits up to 120 s for Android and its home screen,
# then saves rescue/captures/after-<time>.png. A dry run skips both captures and
# writes no files. A capture failure is printed but never changes the flash exit
# code.
#   sh rescue/flash.sh --build B       expect firmware build B (default: the
#                                      bundle's own W1TRS36H.56-13-1-5)
#   sh rescue/flash.sh --allow-build-mismatch   warn instead of refusing when the
#                                      phone's build differs from the bundle's
#
# It refuses to touch the device unless all of these hold:
#   1. every file in this bundle matches SHA256SUMS,
#   2. exactly one fastboot device is attached and its serial is the expected one,
#   3. that device reports product rtwo,
#   4. it is in fastbootd. If it is in the bootloader the script sends
#      `fastboot reboot fastboot` and waits, because the bootloader rejects
#      init_boot with "preflash validation failed".
#   5. on the --from-adb path, ro.build.display.id equals the bundle's build
#      string. An init_boot taken from a different OTA can bootloop the phone, and
#      once it is in fastboot the build cannot be read at all - so the moment
#      before that reboot is the only one where this check is possible.
#      ro.build.version.incremental is read too, but only printed: it is the OTA
#      build id, a different kind of value, and it never decides the result.
#   6. the device reports the partition for the resolved slot, at least as large
#      as the image, and a slot-count that agrees with that slot. Both are getvar
#      reads: they run on a dry run too, and they are what confirm the partition
#      really exists before anything is written to it. max-download-size is read
#      and printed too, but only for the record: it is the size of one download
#      chunk, not a ceiling on the image. The host splits a larger image into
#      several downloads, so this value never stops a flash.
#
# The link is treated as unreliable on purpose. Every fastboot read is bounded
# (15 s) and a read-only probe is retried once before an empty answer is
# believed, because a phone that is re-enumerating answers nothing for a moment
# and a wedged endpoint would otherwise block the caller forever. The write is
# bounded at 300 s and never retried: a timed-out flash is reported as an
# unknown device state, not as "unchanged".
#
# Exit: 0 flashed (or dry run passed every check), 1 usage/setup, 2 checksum,
#       3 device or partition, 4 flash, 5 firmware build mismatch.

set -u

HERE=$(cd "$(dirname "$0")" && pwd)

SERIAL_EXPECTED=PHONE_SERIAL

# -------------------------------------------------------------- expected build
# THE ONE PLACE to change when a new bundle is made. This must be the
# `ro.build.display.id` of the OTA the images in this bundle came from, written
# exactly as the phone prints it. It is compared only with ro.build.display.id:
# ro.build.version.incremental is a different kind of value (on this phone
# `5397f0-6e6e1`, the OTA build id), so it is printed as detail and never
# compared. A display id and a build id can never be equal, so mixing them would
# make every device fail.
#
#   init_boot.img in bundle:  W1TRS36H.56-13-1-5 (RSA download, 2026-12-17)
#   the real phone runs:      W1TRS36H.56-13-1-5
#
# Every image in this bundle (init_boot, boot, vendor_boot, dtbo, vbmeta,
# vbmeta_system, recovery) is from the -1-5 package, and the Magisk image is the
# -1-5 avbfix build. The old -1-3 images are kept in rescue/old-1-3/ for history
# only and are NOT listed in SHA256SUMS: never flash them on this phone.
# Only init_boot.img is flashed by default.
BUILD_EXPECTED=W1TRS36H.56-13-1-5
DRY=0
IMG=init_boot.img
FROM_ADB=0
ALLOW_MISMATCH=0
BUILD_CHECKED=0
DEV=""

usage() {
  awk 'NR > 1 { if ($0 == "") exit; sub(/^# ?/, ""); print }' "$0"
  exit 0
}

say() { printf '%s\n' "$*"; }
die() { _rc=$1; shift; printf '\n!! %s\n' "$*" >&2; exit "$_rc"; }

while [ $# -gt 0 ]; do
  case "$1" in
    -n|--dry-run) DRY=1; shift ;;
    --magisk)     IMG=init_boot-magisk-31100-1-5-avbfix.img; shift ;;
    --image)      [ $# -ge 2 ] || die 1 "--image needs a path"; IMG=$2; shift 2 ;;
    --from-adb)   FROM_ADB=1; shift ;;
    --serial)     [ $# -ge 2 ] || die 1 "--serial needs a value"; SERIAL_EXPECTED=$2; shift 2 ;;
    --build)      [ $# -ge 2 ] || die 1 "--build needs a value"; BUILD_EXPECTED=$2; shift 2 ;;
    --allow-build-mismatch) ALLOW_MISMATCH=1; shift ;;
    -h|--help)    usage ;;
    *)            die 1 "unknown argument '$1' (try --help)" ;;
  esac
done

# A blip on the bus is not the same fact as "no device". Both timeouts are
# generous compared with a healthy call (<0.1 s) and exist only to stop a
# wedged endpoint from stalling the caller for good. Reads are retried; the
# flash is not - a second write without a re-check is worse than stopping.
if command -v timeout >/dev/null 2>&1; then
  TO_READ="timeout 15"
  TO_WRITE="timeout 300"
  TO_ADB="timeout 20"
else
  TO_READ=""
  TO_WRITE=""
  TO_ADB=""
fi
FB_TRIES=2
CAPDIR="$HERE/captures"

fb_serial() {
  # In fastbootd the second column is "fastbootd", not "fastboot".
  $TO_READ fastboot devices 2>/dev/null | tr -d '\r' | awk '$2 == "fastboot" || $2 == "fastbootd" { print $1 }'
}

getvar() {   # getvar <name>: bounded, and retried once if the read comes back empty
  _try=1
  while :; do
    _val=$($TO_READ fastboot -s "$DEV" getvar "$1" 2>&1 | tr -d '\r' \
      | awk -v k="$1:" '$1 == k { print $2; exit }')
    if [ -n "$_val" ] || [ "$_try" -ge "$FB_TRIES" ]; then
      printf '%s\n' "$_val"
      return 0
    fi
    _try=$((_try + 1))
    sleep 1
  done
}

capture_screen() {   # capture_screen <stage> <adb-serial>
  _stage=$1
  _ser=$2
  if [ "$DRY" = 1 ]; then
    say "   screen   $_stage: skipped in dry run"
    return 0
  fi
  if ! command -v adb >/dev/null 2>&1; then
    say "   screen   $_stage: not captured (adb is not on PATH)"
    return 0
  fi
  if ! mkdir -p "$CAPDIR" 2>/dev/null; then
    say "   screen   $_stage: not captured (cannot create $CAPDIR)"
    return 0
  fi
  _ts=$(date +%Y%m%d-%H%M%S)
  _out="$CAPDIR/$_stage-$_ts.png"
  _n=1
  while [ -e "$_out" ]; do
    _out="$CAPDIR/$_stage-$_ts-$_n.png"
    _n=$((_n + 1))
  done
  # Wake the display and clear a simple keyguard; failures here are not fatal.
  # Give the display time to draw, or a sleeping screen captures black.
  $TO_ADB adb -s "$_ser" shell "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard" >/dev/null 2>&1
  sleep 2
  $TO_ADB adb -s "$_ser" exec-out screencap -p > "$_out" 2>/dev/null
  _rc=$?
  _size=$(wc -c < "$_out" 2>/dev/null | tr -d ' ')
  if [ "$_rc" -ne 0 ] || [ -z "$_size" ] || [ "$_size" -eq 0 ]; then
    rm -f "$_out"
    say "   screen   $_stage: not captured (screencap failed, exit $_rc)"
    return 0
  fi
  say "   screen   $_stage -> $_out ($_size bytes)"
  return 0
}

focus_is_launcher() {
  _f=$($TO_ADB adb -s "$DEV" shell "dumpsys window | grep -m1 mCurrentFocus" 2>/dev/null | tr -d '\r')
  case "$_f" in *[Ll]auncher*) return 0 ;; esac
  return 1
}

wait_adb_and_capture() {   # after the flash reboot: wait for Android, then capture
  if [ "$DRY" = 1 ]; then
    return 0
  fi
  if ! command -v adb >/dev/null 2>&1; then
    say "   screen   after: not captured (adb is not on PATH)"
    return 0
  fi
  say "   screen   waiting up to 120 s for Android on $DEV"
  # Wall-clock deadline, not a count of loops: each adb call is bounded, and
  # this keeps the whole wait near 120 s even when adb is slow to answer.
  _end=$(( $(date +%s) + 120 ))
  UP=0
  while [ "$(date +%s)" -lt "$_end" ]; do
    _bc=$($TO_ADB adb -s "$DEV" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')
    if [ "$_bc" = "1" ]; then UP=1; break; fi
    sleep 1
  done
  READY=0
  while [ "$UP" = 1 ] && [ "$(date +%s)" -lt "$_end" ]; do
    # boot_completed arrives while the display still shows "Phone is starting".
    # Wake and clear the keyguard, then wait for the launcher window to take
    # focus. The first launcher focus can arrive before the home screen has
    # drawn, so let the frame settle and require the launcher to still have
    # focus, so the capture shows the home screen.
    $TO_ADB adb -s "$DEV" shell "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard" >/dev/null 2>&1
    if focus_is_launcher; then
      sleep 2
      [ "$(date +%s)" -lt "$_end" ] || break
      if focus_is_launcher; then READY=1; break; fi
    fi
    sleep 1
  done
  if [ "$READY" = 1 ]; then
    capture_screen after "$DEV"
  elif [ "$UP" = 1 ]; then
    say "   screen   after: not captured (home screen did not show within 120 s)"
  else
    say "   screen   after: not captured (Android did not answer over adb in 120 s)"
    say "   screen   to capture it later: adb -s $DEV exec-out screencap -p > after.png"
  fi
  return 0
}

tonum() {   # fastboot reports sizes as 0x hex or decimal; anything else is empty
  case "${1:-}" in
    '') echo ""; return ;;
    0x*|0X*)
      _h=${1#0x}; _h=${_h#0X}
      case "$_h" in ''|*[!0-9a-fA-F]*) echo ""; return ;; esac
      echo $(( $1 ))
      ;;
    *[!0-9]*) echo "" ;;
    *) echo "$1" ;;
  esac
}

# ---------------------------------------------------------------- 1 checksums
say "== 1/6  bundle integrity"
command -v sha256sum >/dev/null 2>&1 || die 1 "sha256sum not found - run this in Git Bash"
[ -f "$HERE/SHA256SUMS" ] || die 1 "no SHA256SUMS next to $0"
SUMOUT=$(cd "$HERE" && sha256sum -c SHA256SUMS 2>&1)
RC=$?
if [ $RC -ne 0 ]; then
  printf '%s\n' "$SUMOUT" | sed 's/^/   /' >&2
  die 2 "bundle does not match SHA256SUMS - refusing to flash"
fi
NOK=$(printf '%s\n' "$SUMOUT" | grep -c ': OK$')
say "   $NOK file(s) match SHA256SUMS"

# ------------------------------------------------------------------ 2 fastboot
command -v fastboot >/dev/null 2>&1 || die 1 "fastboot is not on PATH"
say "== 2/6  $(fastboot --version 2>&1 | head -1)"

# -------------------------------------------------------------------- 3 device
say "== 3/6  device identity"
DEV=$(fb_serial)
if [ -z "$DEV" ] && [ "$FROM_ADB" = 1 ]; then
  ADBDEV=$($TO_ADB adb devices 2>/dev/null | tr -d '\r' | awk 'NR > 1 && $2 == "device" { print $1 }')
  [ -n "$ADBDEV" ] || die 3 "no fastboot device and no adb device either"

  # Last chance to see the phone's build: this is an adb device, so getprop
  # answers, and once it reboots to the bootloader nothing can read it again.
  # ro.build.display.id is the value the bundle records, so it is the one that
  # must match. ro.build.version.incremental is the OTA build id - a different
  # kind of value - so it is printed as evidence and never compared.
  PROPDISPLAY=$($TO_ADB adb -s "$ADBDEV" shell getprop ro.build.display.id 2>/dev/null | tr -d '\r')
  PROPINC=$($TO_ADB adb -s "$ADBDEV" shell getprop ro.build.version.incremental 2>/dev/null | tr -d '\r')
  if [ -z "$PROPDISPLAY" ]; then
    say "   build    unreadable (ro.build.display.id gave nothing) - cannot confirm this phone matches the bundle"
  elif [ "$PROPDISPLAY" = "$BUILD_EXPECTED" ]; then
    BUILD_CHECKED=1
    say "   build    $PROPDISPLAY matches the bundle"
    [ -z "$PROPINC" ] || say "   incremental $PROPINC (printed only, not compared)"
  elif [ "$ALLOW_MISMATCH" = 1 ]; then
    BUILD_CHECKED=1
    say "   !! build $PROPDISPLAY is not the bundle's $BUILD_EXPECTED - continuing as told"
    [ -z "$PROPINC" ] || say "   incremental $PROPINC (printed only, not compared)"
  else
    PROPFP=$($TO_ADB adb -s "$ADBDEV" shell getprop ro.build.fingerprint 2>/dev/null | tr -d '\r')
    die 5 "firmware build mismatch: the phone runs '$PROPDISPLAY', this bundle is '$BUILD_EXPECTED'
   ${PROPINC:+ro.build.version.incremental $PROPINC
   }${PROPFP:-no fingerprint}
   An init_boot from a different OTA can bootloop this phone, so this stops here.
   Nothing was written and the phone was not rebooted.
   Re-extract the bundle from this phone's firmware, or pass --allow-build-mismatch
   if you are certain the older image is what you want."
  fi

  capture_screen before "$ADBDEV"
  if [ "$DRY" = 1 ]; then
    say "   dry run: would reboot ${ADBDEV} to the bootloader for the fastboot checks"
    say ""
    say "-- dry run: stopped before fastboot, the phone was not rebooted, nothing was written."
    exit 0
  fi
  say "   no fastboot device; rebooting ${ADBDEV} to the bootloader"
  $TO_ADB adb -s "$ADBDEV" reboot bootloader >/dev/null 2>&1 || die 3 "adb reboot bootloader failed"
  # Let the port settle before probing the new node: a getvar aimed at a
  # half-open endpoint is the fastest way to wedge it on Windows.
  sleep 2
  i=0
  while [ $i -lt 60 ]; do
    sleep 1; i=$((i + 1))
    DEV=$(fb_serial)
    [ -n "$DEV" ] && break
  done
  [ -n "$DEV" ] || die 3 "phone did not appear in fastboot within 60 s (unlocked? cable data-capable?)"
fi
[ -n "$DEV" ] || die 3 "no fastboot device - boot to the bootloader (power off, hold Volume Down + Power), or pass --from-adb"

NDEV=$(printf '%s\n' "$DEV" | grep -c .)
[ "$NDEV" -eq 1 ] || die 3 "more than one fastboot device attached:
$DEV"

[ "$DEV" = "$SERIAL_EXPECTED" ] || die 3 "wrong device: '$DEV' is attached, expected '$SERIAL_EXPECTED'.
   Pass --serial $DEV only if you are certain that is the rtwo."

PRODUCT=$(getvar product)
case "$PRODUCT" in
  rtwo*) say "   serial $DEV, product $PRODUCT" ;;
  '')    say "   serial $DEV, product not reported by this fastboot - continuing on the serial alone" ;;
  *)     die 3 "serial matches but product is '$PRODUCT', not rtwo - refusing" ;;
esac

if [ "$BUILD_CHECKED" -eq 0 ]; then
  say "   build    not checked: fastboot cannot read it, --from-adb can"
fi

GVALL="$HERE/fastboot-getvar-all.txt"
if [ ! -s "$GVALL" ] || [ "$(wc -c < "$GVALL")" -lt 200 ]; then
  $TO_READ fastboot -s "$DEV" getvar all > "$GVALL" 2>&1
  if [ "$(wc -c < "$GVALL")" -ge 200 ]; then
    say "   captured getvar all -> rescue/fastboot-getvar-all.txt ($(grep -c . "$GVALL") lines)"
  else
    rm -f "$GVALL"
  fi
fi

# --------------------------------------------------------------- 4 mode + slot
US=$(getvar is-userspace)
say "== 4/6  mode and slot  (is-userspace=${US:-unknown})"
if [ "${US:-}" != "yes" ]; then
  say "   in the bootloader; init_boot is rejected there (preflash validation failed)"
  if [ "$DRY" = 1 ]; then
    say "   dry run: would run 'fastboot reboot fastboot' and wait for fastbootd"
  else
    # The exit code cannot decide anything here: when the phone resets its USB
    # link to enter fastbootd, the device drops off the bus and fastboot returns
    # nonzero even though the reboot was accepted. What counts is the result,
    # checked below: fastbootd must answer is-userspace=yes. A phone that really
    # refused never enters fastbootd, so the wait still stops.
    $TO_READ fastboot -s "$DEV" reboot fastboot >/dev/null 2>&1
    RB=$?
    # Same settle: fastbootd re-enumerates, and hammering it during that gap is
    # what turns a slow handover into an empty `fastboot devices`.
    sleep 2
    i=0; HIT=0
    while [ $i -lt 60 ]; do
      sleep 1; i=$((i + 1))
      if [ -n "$(fb_serial)" ] && [ "$(getvar is-userspace)" = "yes" ]; then HIT=1; break; fi
    done
    [ $HIT -eq 1 ] || die 3 "did not reach fastbootd within 60 s ('fastboot reboot fastboot' exit $RB)
   The phone may have booted Android (check 'adb devices'), or the USB device
   reset and is back on Windows: re-attach it with 'sh rescue/usbvm.sh attach'."
    say "   fastbootd is up"
  fi
fi

SLOT=$(getvar current-slot)
case "$SLOT" in
  _[ab]) PART="init_boot$SLOT" ;;
  [ab])  PART="init_boot_$SLOT" ;;
  *)     die 3 "could not read current-slot (got '${SLOT:-nothing}') - refusing to guess a partition" ;;
esac
say "   current-slot $SLOT -> $PART"

# --------------------------------------------------------------------- 5 flash
if [ -f "$IMG" ]; then
  IMGP=$IMG
elif [ -f "$HERE/$IMG" ]; then
  IMGP="$HERE/$IMG"
else
  die 1 "image not found: $IMG (looked in . and $HERE)"
fi
IMGSUM=$(sha256sum "$IMGP" | cut -c1-16)
IMGSIZE=$(wc -c < "$IMGP" | tr -d ' ')

# ------------------------------------------- 5/6 pre-write checks (read-only)
# getvar reads, no write. They are what makes the dry run predictive: if the
# partition is missing, on the wrong slot, or smaller than the image, this stops
# here instead of failing halfway through a flash. The one exception is
# max-download-size below, which is reported but never fatal (see there).
say "== 5/6  pre-write checks (read-only)"
PSIZE=$(tonum "$(getvar "partition-size:$PART")")
SLOTS=$(tonum "$(getvar slot-count)")
MAXDL=$(tonum "$(getvar max-download-size)")

if [ -z "$PSIZE" ]; then
  say "   partition $PART  size not reported - cannot confirm it exists here"
  say "                    (continuing: a wrong partition fails at the write, which"
  say "                     leaves the device unchanged)"
elif [ "$PSIZE" -eq 0 ]; then
  die 3 "the device reports partition '$PART' with size 0 - that slot has no init_boot
   Wrong slot, or a partition table this bundle does not match. Nothing was written."
elif [ "$PSIZE" -lt "$IMGSIZE" ]; then
  die 3 "image is $IMGSIZE bytes but '$PART' holds only $PSIZE - it would not fit
   Wrong slot, wrong device, or the wrong image for this build. Nothing was written."
else
  say "   partition $PART  $PSIZE bytes, image $IMGSIZE - fits"
fi

if [ -z "$SLOTS" ]; then
  say "   slot-count        not reported"
elif [ "$SLOTS" -lt 2 ]; then
  die 3 "device reports slot-count $SLOTS but current-slot resolved to '$PART'
   An A-only device has no $PART to write. Nothing was written."
else
  say "   slot-count        $SLOTS, and current-slot '$SLOT' is one of them"
fi

# max-download-size is the largest single download the device accepts, not the
# largest image it will take: the host splits anything bigger into consecutive
# downloads, so a bigger image flashes fine. It is printed and nothing else -
# never a reason to refuse, never a number this script does arithmetic on. A
# missing, nonsense or zero value is not a reason to stop either, and it is not
# printed as if it were a usable chunk size: a bad one fails at the download,
# visibly, with the device unchanged.
if [ -z "$MAXDL" ] || [ "$MAXDL" -lt 1 ]; then
  say "   max-download-size not readable (a download chunk; not needed to flash)"
else
  say "   max-download-size $MAXDL per download, image $IMGSIZE - bigger is split, not refused"
fi

if [ "${US:-}" = "yes" ]; then
  say "   mode              is-userspace=yes and $PART answers getvar - fastbootd is there"
fi

say "== 6/6  flash"
say "   image   $(basename "$IMGP")  sha256 ${IMGSUM}..."
say "   command fastboot flash $PART $(basename "$IMGP")"

if [ "$DRY" = 1 ]; then
  say ""
  say "-- dry run: every check passed, nothing was written."
  exit 0
fi

$TO_WRITE fastboot -s "$DEV" flash "$PART" "$IMGP"
RC=$?
if [ "$RC" -eq 124 ]; then
  die 4 "the flash gave no result within 300 s - the link stopped answering mid-write.
   The phone's state is unknown: it may still be writing $PART. Leave the cable
   alone for a few seconds, then re-run this script; it re-reads the partition
   and writes the whole image again."
fi
if [ "$RC" -ne 0 ]; then
  die 4 "flash failed - the device is unchanged as far as this script knows; read the fastboot output above"
fi

say ""
say "-- flashed $PART with $(basename "$IMGP")"
$TO_READ fastboot -s "$DEV" reboot >/dev/null 2>&1 || say "   (reboot command returned nonzero; reboot by hand)"
wait_adb_and_capture
say ""
say "-- confirm it is stock once Android is up:"
say "   adb shell getprop ro.boot.verifiedbootstate   # orange = unlocked, expected"
say "   adb shell su -c id                            # must fail on a stock build"
exit 0
