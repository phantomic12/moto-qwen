#!/system/bin/sh
# test_write_audit.sh - reproducible checks for bench/write_audit.sh
#
# The audit script is the enforcement mechanism described in section 27 of the
# design doc, so its four outcomes need to be re-checkable rather than trusted.
# This generates its own fixtures in a temp dir, runs the audit against them via
# the WA_DISKSTATS / WA_SWAPS / WA_PHYS overrides, and asserts the exit code.
#
# Cases:
#   1 pass            steady counters + zram-only swap          -> 0
#   2 over_budget     counters move inside the window           -> 1
#   3 swapfile        swap backed by a file on flash            -> 3
#   4 missing_device  a device named but absent from diskstats  -> 2
#   5 both            over budget AND swapfile (3 wins)         -> 3
#
# Runs on the phone (mksh) and on a desktop (dash/bash). Uses a real /proc for
# the counters only when no fixture is supplied; here everything is injected.
#
# Usage:  sh bench/test_write_audit.sh
# Exit:   0 if every case matched, 1 otherwise.

set -u

HERE=$(cd "$(dirname "$0")" && pwd)
AUDIT="$HERE/write_audit.sh"

if [ ! -f "$AUDIT" ]; then
    echo "FAIL: cannot find $AUDIT"
    exit 1
fi

TMP=${TMPDIR:-/tmp}/wa_test.$$
mkdir -p "$TMP" || { echo "FAIL: cannot create $TMP"; exit 1; }
trap 'rm -rf "$TMP"' EXIT INT TERM HUP

# --- fixtures ---------------------------------------------------------
# diskstats layout: $3 = device, $6 = sectors read, $10 = sectors written
ds() { # <file> <sectors_written>
    printf '8    16   sda      1000 0 8000 0 500 0 %s 0 0 0 0\n' "$2" > "$1"
}

sw_zram() {
    printf 'Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n'
    printf '/dev/zram0                              partition\t2097148\t\t1024\t\t-2\n'
} 

sw_file() {
    printf 'Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n'
    printf '/data/swapfile                          file\t\t4194300\t\t0\t\t-2\n'
}

ds "$TMP/ds_pass" 200
ds "$TMP/ds_over" 900
sw_zram > "$TMP/sw_zram"
sw_file > "$TMP/sw_file"

SEEN=0
BAD=0

# --- assertion helper -------------------------------------------------
# expect <name> <got_rc> <want_rc> <output> [required substring ...]
expect() {
    name=$1; got=$2; want=$3; out=$4
    shift 4
    SEEN=$((SEEN + 1))
    problem=""
    [ "$got" = "$want" ] || problem="exit $got, wanted $want"
    for p in "$@"; do
        printf '%s' "$out" | grep -qF "$p" || problem="${problem:+$problem; }missing \"$p\""
    done
    if [ -z "$problem" ]; then
        printf 'ok   %-16s exit=%s\n' "$name" "$got"
    else
        printf 'FAIL %-16s %s\n' "$name" "$problem"
        printf '%s\n' "$out" | sed 's/^/     | /'
        BAD=$((BAD + 1))
    fi
}

echo "=== write_audit.sh contract tests ==="

# 1. clean run: counters do not move, swap is zram
out=$(WA_DISKSTATS="$TMP/ds_pass" WA_SWAPS="$TMP/sw_zram" WA_PHYS=sda \
      sh "$AUDIT" 2 100 sda 2>&1); rc=$?
expect pass "$rc" 0 "$out" "PASS(0)" "NOT a measurement of this device"

# 2. counters advance mid-window: 200 -> 900 sectors = 358400 B
cp "$TMP/ds_pass" "$TMP/ds_live"
( sleep 1; ds "$TMP/ds_live" 900 ) &
out=$(WA_DISKSTATS="$TMP/ds_live" WA_SWAPS="$TMP/sw_zram" WA_PHYS=sda \
      sh "$AUDIT" 3 100 sda 2>&1); rc=$?
wait
expect over_budget "$rc" 1 "$out" "FAIL(1)"

# 3. swapfile on flash - the case that used to report "OK: zram-only"
out=$(WA_DISKSTATS="$TMP/ds_pass" WA_SWAPS="$TMP/sw_file" WA_PHYS=sda \
      sh "$AUDIT" 2 100 sda 2>&1); rc=$?
expect swapfile "$rc" 3 "$out" "FAIL: swap is backed by: /data/swapfile"

# 4. a device that is named but not present must never yield 0 MB/day
out=$(WA_DISKSTATS="$TMP/ds_pass" WA_SWAPS="$TMP/sw_zram" WA_PHYS=sdzz \
      sh "$AUDIT" 2 100 sda 2>&1); rc=$?
expect missing_device "$rc" 2 "$out" "refusing to report 0 MB/day"

# 5. both violations at once: every failure reported, swap takes precedence
cp "$TMP/ds_pass" "$TMP/ds_live2"
( sleep 1; ds "$TMP/ds_live2" 900 ) &
out=$(WA_DISKSTATS="$TMP/ds_live2" WA_SWAPS="$TMP/sw_file" WA_PHYS=sda \
      sh "$AUDIT" 3 100 sda 2>&1); rc=$?
wait
expect both "$rc" 3 "$out" "FAIL(1)" "FAIL(3)"

# --- summary ----------------------------------------------------------
echo
if [ "$BAD" -eq 0 ]; then
    echo "PASS: $SEEN/$SEEN cases matched"
    exit 0
fi
echo "FAIL: $BAD of $SEEN cases did not match"
exit 1
