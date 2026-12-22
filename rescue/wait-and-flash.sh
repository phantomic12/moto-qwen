#!/bin/sh
# rescue/wait-and-flash.sh - wait for the phone, then flash without you in the loop.
#
#   sh rescue/wait-and-flash.sh                wait, then restore init_boot to stock
#   sh rescue/wait-and-flash.sh --check-only   wait, then stop (dry run only, writes nothing)
#   sh rescue/wait-and-flash.sh --magisk       wait, then flash the Magisk image
#   sh rescue/wait-and-flash.sh --interval 30  poll every 30 s (default 10)
#   sh rescue/wait-and-flash.sh --timeout 45   give up after 45 min (default: never;
#                                              also 90s or 30m)
#   sh rescue/wait-and-flash.sh --usbcheck-every 0   never run usbcheck.ps1
#
# Each tick it prints what `fastboot devices` sees, then runs `rescue/flash.sh -n`
# - the whole checksum + serial + product + fastbootd + slot pipeline. The moment
# that dry run exits 0 the device is provably the right one and reachable on this
# tick, so this script immediately runs the real flash and exits with its status.
#
# It does not ask before flashing. The dry run has already proved the hashes, the
# serial, the product, fastbootd and the slot; and a prompt cannot be answered by
# an unattended loop - a `read` under timeout/nohup gets EOF and turns into a
# silent coin flip. Use --check-only when you want to see the gate pass first.
#
# Any other flash.sh argument is passed through, e.g. --serial, --image, --magisk.
#
# It only keeps waiting for one thing: "no fastboot device". A checksum failure
# (2), a wrong or ambiguous device (3) or missing fastboot (1) stops it at once
# with the reason, instead of looping on a lie.
#
# Cost per tick: `fastboot devices` ~0.05 s and the dry run ~0.8 s (it re-reads
# all 220 MiB to verify SHA256SUMS). usbcheck.ps1 costs ~19 s because PowerShell
# enumerates every PnP device, so it runs at most once every --usbcheck-every
# seconds (default 60), and only on ticks where fastboot saw nothing. Its verdict
# is printed on the ticks that ran it and not repeated in between, so an old
# answer is never shown as if it were current.
#
# Every probe is wrapped in `timeout` where available, including the dry run
# itself (240 s), so a wedged port cannot stall the wait. A dry run that hits
# that watchdog is treated as "not ready yet" and the wait continues; only a
# definite answer - wrong device, bad checksums, no fastboot - stops it. When
# `fastboot devices` times out the status line says so, instead of printing
# "none" as if the phone had been looked for and found absent.

set -u

HERE=$(cd "$(dirname "$0")" && pwd)
INTERVAL=10
TIMEOUT_RAW=""
USB_EVERY=60
CHECK_ONLY=0
PASS=""

usage() {
  awk 'NR > 1 { if ($0 == "") exit; sub(/^# ?/, ""); print }' "$0"
  exit 0
}
say() { printf '%s\n' "$*"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --interval)     [ $# -ge 2 ] || { echo "--interval needs a value" >&2; exit 1; }
                    INTERVAL=$2; shift 2 ;;
    --timeout)      [ $# -ge 2 ] || { echo "--timeout needs a duration" >&2; exit 1; }
                    TIMEOUT_RAW=$2; shift 2 ;;
    --usbcheck-every) [ $# -ge 2 ] || { echo "--usbcheck-every needs seconds" >&2; exit 1; }
                    USB_EVERY=$2; shift 2 ;;
    --check-only)   CHECK_ONLY=1; shift ;;
    -h|--help)      usage ;;
    *)              PASS="$PASS $1"; shift ;;
  esac
done
case "$INTERVAL" in ''|*[!0-9]*) echo "--interval wants whole seconds" >&2; exit 1 ;; esac
case "$USB_EVERY" in ''|*[!0-9]*) echo "--usbcheck-every wants whole seconds (0 = never)" >&2; exit 1 ;; esac

TIMEOUT_SEC=0
if [ -n "$TIMEOUT_RAW" ]; then
  case "$TIMEOUT_RAW" in
    *s) T_N=${TIMEOUT_RAW%s}; T_MULT=1  ;;
    *m) T_N=${TIMEOUT_RAW%m}; T_MULT=60 ;;
    *)  T_N=$TIMEOUT_RAW;     T_MULT=60 ;;
  esac
  case "$T_N" in ''|*[!0-9]*) echo "--timeout wants a number, optionally with s or m" >&2; exit 1 ;; esac
  TIMEOUT_SEC=$((T_N * T_MULT))
fi

[ -f "$HERE/flash.sh" ] || { echo "!! no flash.sh next to $0" >&2; exit 1; }
command -v fastboot >/dev/null 2>&1 || { echo "!! fastboot is not on PATH" >&2; exit 1; }

if command -v timeout >/dev/null 2>&1; then
  TO_FASTBOOT="timeout 10"
  TO_USBCHECK="timeout 45"
  TO_DRY="timeout 240"
else
  TO_FASTBOOT=""
  TO_USBCHECK=""
  TO_DRY=""
fi

UC=""
for c in "${USBCHECK:-}" "$HERE/usbcheck.ps1" "$HERE/../usbcheck.ps1" /tmp/usbcheck.ps1; do
  if [ -n "$c" ] && [ -f "$c" ]; then UC=$c; break; fi
done

LOG="${TMPDIR:-/tmp}/wait-and-flash.$$.log"
trap 'rm -f "$LOG"' EXIT
trap 'echo; echo "== stopped by hand"; exit 130' INT TERM

say "== waiting for a fastboot device"
if [ "$TIMEOUT_SEC" -gt 0 ]; then
  say "   interval   ${INTERVAL}s, timeout ${TIMEOUT_RAW}"
else
  say "   interval   ${INTERVAL}s, no timeout"
fi
if [ -z "$UC" ]; then
  say "   usbcheck   not found - status line shows fastboot only"
elif [ "$USB_EVERY" -eq 0 ]; then
  say "   usbcheck   $UC (disabled)"
else
  say "   usbcheck   $UC every ${USB_EVERY}s, ~19s per run"
fi
say "   flash args ${PASS:-none}"
say "   when the dry run passes it flashes immediately, with no prompt."
say "   Ctrl-C stops it; nothing is written before that dry run passes."
say ""

LAST_UC=""

# Printed directly, not through $(...), so the throttle clock survives ticks.
probe_print() {
  _out=$($TO_FASTBOOT fastboot devices 2>/dev/null | tr -d '\r')
  _rc=$?
  D=$(printf '%s\n' "$_out" | awk '$2 == "fastboot" || $2 == "fastbootd" { print $1 }' | tr '\n' ' ')
  D=${D% }
  if [ -n "$D" ]; then
    printf 'fastboot: %s' "$D"
    return
  fi
  if [ "$_rc" -eq 124 ]; then
    printf 'fastboot: no answer in 10s (link wedged)'
  else
    printf 'fastboot: none'
  fi
  [ -n "$UC" ] || return
  [ "$USB_EVERY" -gt 0 ] || { printf ' | usb: not checked'; return; }

  NOW=$(date +%s)
  if [ -n "$LAST_UC" ] && [ $((NOW - LAST_UC)) -lt "$USB_EVERY" ]; then
    return
  fi

  V=$($TO_USBCHECK powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$UC" 2>/dev/null \
    | tr -d '\r' | awk '/^VERDICT:/ { sub(/^VERDICT: /, ""); print; exit }')
  LAST_UC=$(date +%s)
  printf ' | usb: %s' "${V:-usbcheck gave no verdict}"
}

fatal() {
  printf '\n' >&2
  sed 's/^/   /' "$LOG" >&2
  printf '\n!! %s\n' "$2" >&2
  exit "$1"
}

START=$(date +%s)
N=0
while :; do
  # Counted after the deadline check, so "$N attempts" is a count of ticks that
  # actually ran, not one more than the number printed above it.
  if [ "$TIMEOUT_SEC" -gt 0 ]; then
    if [ $(( $(date +%s) - START )) -ge "$TIMEOUT_SEC" ]; then
      say ""
      if [ "$N" -eq 1 ]; then A=attempt; else A=attempts; fi
      say "!! gave up after ${TIMEOUT_RAW} and $N $A - no fastboot device ever appeared"
      exit 5
    fi
  fi
  N=$((N + 1))

  printf '[%s] #%d  ' "$(date +%H:%M:%S)" "$N"
  probe_print
  printf '\n'

  $TO_DRY sh "$HERE/flash.sh" -n $PASS > "$LOG" 2>&1
  RC=$?
  if [ "$RC" -eq 0 ]; then
    say ""
    say "== the device is attached and every check passed (attempt $N):"
    sed 's/^/   /' "$LOG"
    if [ "$CHECK_ONLY" -eq 1 ]; then
      say ""
      say "== --check-only: nothing was written. To flash now:"
      say "   sh $HERE/flash.sh$PASS"
      exit 0
    fi
    say ""
    say "== flashing now"
    if sh "$HERE/flash.sh" $PASS; then
      say "== done: flash exited 0"
      exit 0
    else
      RC=$?
      say "== flash exited $RC - read the messages above, nothing else will be tried"
      exit "$RC"
    fi
  else
    case "$RC" in
      3) grep -q 'no fastboot device' "$LOG" || fatal "$RC" "stopping on a device check that is not 'not there yet'" ;;
      124) say ""
           say "== the dry run hit its 240 s watchdog: the link stopped answering."
           say "   That is not a wrong phone, so the wait continues. If this repeats,"
           say "   the cable, port or driver is the problem - see rescue/README.md." ;;
      *) fatal "$RC" "stopping: flash.sh -n failed with exit $RC, which waiting will not fix" ;;
    esac
  fi

  sleep "$INTERVAL"
done
