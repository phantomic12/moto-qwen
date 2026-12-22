#!/bin/sh
# bench/run_on_device.sh - one command: push, chmod, run the UFS random-read bench.
#
#   sh bench/run_on_device.sh                      auto-detect a *.gguf under
#                                                  /data/models then /sdcard/models
#   sh bench/run_on_device.sh --target FILE        read FILE (writes nothing)
#   sh bench/run_on_device.sh --scratch 8192        no model: 8 GB scratch file
#   sh bench/run_on_device.sh -s 192.0.2.30:5555  pick a device (wireless adb ok)
#   sh bench/run_on_device.sh --secs 5              shorter sweep
#
# It pushes bench/bin/ufs_rand-aarch64 and bench/ufs_rand.sh to
# /data/local/tmp/motoqwen, chmods them, verifies the push by sha256, checks the
# script parses on the device, runs the sweep and saves the transcript to
# bench/out/ufs_rand-<timestamp>.log.
#
# Exit: the bench's own code - 0 measured with O_DIRECT (real flash numbers),
#       1 could not run, 4 ran but the numbers are not from flash.

set -u

HERE=$(cd "$(dirname "$0")" && pwd)
RDIR=/data/local/tmp/motoqwen
S=""
TARGET=""
SCRATCH=""
SECS=15

usage() {
  awk 'NR > 1 { if ($0 == "") exit; sub(/^# ?/, ""); print }' "$0"
  exit 0
}

say() { printf '%s\n' "$*"; }
die() { _rc=$1; shift; printf '\n!! %s\n' "$*" >&2; exit "$_rc"; }

while [ $# -gt 0 ]; do
  case "$1" in
    -s|--serial) [ $# -ge 2 ] || die 1 "$1 needs a value"; S=$2; shift 2 ;;
    --target)    [ $# -ge 2 ] || die 1 "--target needs a path"; TARGET=$2; shift 2 ;;
    --scratch)   [ $# -ge 2 ] || die 1 "--scratch needs MB"; SCRATCH=$2; shift 2 ;;
    --secs)      [ $# -ge 2 ] || die 1 "--secs needs a value"; SECS=$2; shift 2 ;;
    -h|--help)   usage ;;
    *)           die 1 "unknown argument '$1' (try --help)" ;;
  esac
done

case "$SECS" in ''|*[!0-9]*) die 1 "--secs wants a whole number of seconds" ;; esac
[ -z "$SCRATCH" ] || case "$SCRATCH" in ''|*[!0-9]*) die 1 "--scratch wants an integer MB count" ;; esac
case "$TARGET" in *' '*) die 1 "paths with spaces are not supported: '$TARGET'" ;; esac

command -v adb >/dev/null 2>&1 || die 1 "adb is not on PATH"
[ -f "$HERE/bin/ufs_rand-aarch64" ] || die 1 "missing $HERE/bin/ufs_rand-aarch64 - build it with bench/build_ufs_rand.sh"
[ -f "$HERE/ufs_rand.sh" ] || die 1 "missing $HERE/ufs_rand.sh"

# ------------------------------------------------------------------- 1 device
say "== 1/5  device"
if [ -z "$S" ]; then
  ALL=$(adb devices 2>/dev/null | tr -d '\r' | awk 'NR > 1 && NF >= 2 { print $1 "  " $2 }')
  READY=$(adb devices 2>/dev/null | tr -d '\r' | awk 'NR > 1 && $2 == "device" { print $1 }')
  N=$(printf '%s\n' "$READY" | grep -c .)
  if [ "$N" -eq 0 ]; then
    die 1 "no adb device in 'device' state. Attached:
$(printf '%s\n' "${ALL:-(none)}" | sed 's/^/   /')"
  fi
  [ "$N" -eq 1 ] || die 1 "more than one adb device - pick one with -s:
$(printf '%s\n' "$READY" | sed 's/^/   /')"
  S=$READY
fi

ST=$(adb -s "$S" get-state 2>/dev/null | tr -d '\r')
[ "$ST" = "device" ] || die 1 "adb -s $S is in state '${ST:-absent}', not 'device'"
say "   $S"

adbs() { adb -s "$S" shell "$1" 2>/dev/null | tr -d '\r'; }

DEVNAME=$(adbs 'getprop ro.product.device')
ABI=$(adbs 'getprop ro.product.cpu.abi')
say "   device ${DEVNAME:-?}, abi ${ABI:-?}"
[ "$ABI" = "arm64-v8a" ] || die 1 "the binary is aarch64 and this device reports '${ABI:-nothing}' - wrong device?"
case "$DEVNAME" in
  rtwo) ;;
  '')   say "   (no ro.product.device; continuing)" ;;
  *)    say "   !! this is a '$DEVNAME', not rtwo - the numbers will be for that device" ;;
esac

# --------------------------------------------------------------- 2 push + chmod
say "== 2/5  push to $RDIR"
adbs "mkdir -p $RDIR" >/dev/null
TMPLOCAL="${TMPDIR:-/tmp}/motoqwen-ufs-$$.sh"
trap 'rm -f "$TMPLOCAL"' EXIT
tr -d '\r' < "$HERE/ufs_rand.sh" > "$TMPLOCAL"   # CRLF would break sh on the device

adb -s "$S" push "$HERE/bin/ufs_rand-aarch64" "$RDIR/ufs_rand-aarch64" >/dev/null 2>&1 \
  || die 1 "push of ufs_rand-aarch64 failed"
adb -s "$S" push "$TMPLOCAL" "$RDIR/ufs_rand.sh" >/dev/null 2>&1 \
  || die 1 "push of ufs_rand.sh failed"
adbs "chmod 755 $RDIR/ufs_rand-aarch64 $RDIR/ufs_rand.sh" >/dev/null

LOCALH=$(sha256sum "$HERE/bin/ufs_rand-aarch64" | cut -c1-64)
REMOTEH=$(adbs "sha256sum $RDIR/ufs_rand-aarch64 2>/dev/null | awk '{print \$1}'")
if [ -z "$REMOTEH" ]; then
  say "   !! device has no sha256sum; push not verified (binary is static, so a bad copy fails loudly)"
elif [ "$LOCALH" != "$REMOTEH" ]; then
  die 1 "pushed binary does not match: local $LOCALH remote $REMOTEH"
else
  say "   sha256 ${LOCALH%%??????????}... matches on the device"
fi

adbs "sh -n $RDIR/ufs_rand.sh" >/dev/null 2>&1 || die 1 "ufs_rand.sh does not parse on the device"

# ---------------------------------------------------------------- 3 the target
say "== 3/5  target"
if [ -z "$TARGET" ] && [ -z "$SCRATCH" ]; then
  for d in /data/models /sdcard/models /sdcard/Download; do
    TARGET=$(adbs "ls $d/*.gguf 2>/dev/null | head -1")
    [ -n "$TARGET" ] && break
  done
  if [ -n "$TARGET" ]; then
    say "   auto-detected $TARGET"
  else
    die 1 "no *.gguf under /data/models, /sdcard/models or /sdcard/Download.
   Pass --target FILE to read an existing file (writes nothing), or
   --scratch MB to create a scratch target (costs MB of flash writes)."
  fi
fi
[ -z "$TARGET" ] || say "   reading $TARGET (no writes to it)"
[ -z "$SCRATCH" ] || say "   scratch mode: ${SCRATCH} MB written once under $RDIR"

ARGS=""
[ -n "$TARGET" ] && ARGS="$TARGET"
[ -n "$SCRATCH" ] && ARGS="$ARGS --scratch $SCRATCH"

# -------------------------------------------------------------------- 4 run it
say "== 4/5  run (${SECS}s per sweep point)"
mkdir -p "$HERE/out"
LOG="$HERE/out/ufs_rand-$(date +%Y%m%d-%H%M%S).log"
adb -s "$S" shell "cd $RDIR && UFS_RAND_BIN=$RDIR/ufs_rand-aarch64 UFS_RAND_SECS=$SECS sh ufs_rand.sh $ARGS; echo __RC=\$?" \
  > "$LOG" 2>&1

RC=$(sed -n 's/^__RC=//p' "$LOG" | tail -1)
sed 's/\r$//' "$LOG" | grep -v '^__RC='
say ""
say "== 5/5  transcript: bench/out/$(basename "$LOG")"

case "$RC" in
  ''|*[!0-9]*) die 1 "no exit marker in the output - the adb session died mid-run (see the log above)" ;;
esac

case "$RC" in
  0) say "== exit 0: O_DIRECT respected, these are flash numbers. Compare QD=1 vs QD=32 against design doc section 22." ;;
  1) say "== exit 1: the bench could not mount the run - read the !! lines above" ;;
  4) say "== exit 4: it ran, but the numbers are not from flash (O_DIRECT refused or sparse target)" ;;
  *) say "== exit $RC: read the !! lines above" ;;
esac
exit "$RC"
