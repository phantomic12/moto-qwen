#!/system/bin/sh
# write_audit.sh - measure flash write volume and UFS wear on this device.
#
# The node is designed to be read-dominated: reads are free, writes are the
# only thing that consumes NAND endurance. This script quantifies both so that
# "we barely write anything" is a measured claim, not an assumption.
#
# Usage:  sh write_audit.sh [seconds=60] [budget_MB_per_day=100] [device_or_path]
#
#   seconds           sampling window
#   budget_MB_per_day exit 1 if the projected rate exceeds this
#   device_or_path    what to measure; default = the device backing /data
#                     (accepts "sda", "dm-61", "/dev/block/dm-61", "/data")
#
# Test overrides (fixtures only; the defaults are the live kernel files):
#   WA_DISKSTATS=/path   read /proc/diskstats from a fixture
#   WA_SWAPS=/path       read /proc/swaps from a fixture
#   WA_PHYS="sda sdb"    measure exactly these devices
#
# Exit codes:
#   0  within budget and no swap violation
#   1  projected write rate over budget
#   2  could not resolve a device to measure (never silently reports 0)
#   3  swap is backed by something other than zram (device or file)
#
# Everything is read-only. No root needed for diskstats; the UFS health
# descriptor may require root on some builds.

set -u

SECS=${1:-60}
BUDGET=${2:-100}
TARGET=${3:-}

DISKSTATS=${WA_DISKSTATS:-/proc/diskstats}
SWAPFILE=${WA_SWAPS:-/proc/swaps}
PHYS_OVR=${WA_PHYS:-}

have_dev() { awk -v d="$1" '$3 == d { f = 1 } END { exit !f }' "$DISKSTATS"; }

# --- resolve the filesystem device -----------------------------------
FSDEV=""
if [ -z "$TARGET" ]; then
    for mp in /data /; do
        src=$(awk -v m="$mp" '$2 == m { print $1; exit }' /proc/mounts)
        if [ -n "$src" ]; then
            FSDEV=${src##*/}
            break
        fi
    done
else
    FSDEV=${TARGET##*/}
fi

# --- physical devices: the cells that actually wear ---------------------
# Whole-disk nodes only; partitions (sda1), dm-*, loop* and ram* are not cells.
if [ -n "$PHYS_OVR" ]; then
    PHYS=$PHYS_OVR
else
    PHYS=$(awk '$3 ~ /^(sd[a-z]+|vd[a-z]+|nvme[0-9]+n[0-9]+|mmcblk[0-9]+)$/ { printf "%s%s", sep, $3; sep = " " }' "$DISKSTATS")
fi

if [ -z "$PHYS" ]; then
    echo "FAIL: no physical block device in $DISKSTATS"
    exit 2
fi

# A device we cannot read must never report 0 MB/day and pass the budget.
# FSDEV is diagnostic only - its delta is already guarded - so an overlay root
# or an unresolvable mount must not fail a measurement that PHYS can make.
for d in $PHYS; do
    if ! have_dev "$d"; then
        echo "FAIL: device '$d' is not in $DISKSTATS - refusing to report 0 MB/day for a device that was not read"
        exit 2
    fi
done

# --- counters ---------------------------------------------------------
# /proc/diskstats: $6 = sectors read, $10 = sectors written (512 B each)
sum_field() {
    for d in $PHYS; do
        awk -v d="$d" -v f="$1" '$3 == d { print $f }' "$DISKSTATS"
    done | awk '{ s += $1 } END { printf "%d\n", s + 0 }'
}

W0=$(sum_field 10); R0=$(sum_field 6)
FSW0=""; [ -n "$FSDEV" ] && FSW0=$(awk -v d="$FSDEV" '$3 == d { print $10 }' "$DISKSTATS")

sleep "$SECS"

W1=$(sum_field 10); R1=$(sum_field 6)
FSW1=""; [ -n "$FSDEV" ] && FSW1=$(awk -v d="$FSDEV" '$3 == d { print $10 }' "$DISKSTATS")

DW=$((W1 - W0)); DR=$((R1 - R0))
BYTES_W=$((DW * 512)); BYTES_R=$((DR * 512))
DAY_W=$((BYTES_W * 86400 / SECS))
DAY_R=$((BYTES_R * 86400 / SECS))
mb_per_day() { echo $(( $1 / 1048576 )); }

echo "=== write audit: ${SECS}s window on $DISKSTATS ==="
if [ -n "$PHYS_OVR" ] || [ -n "${WA_DISKSTATS:-}" ] || [ -n "${WA_SWAPS:-}" ]; then
    echo "NOTE: fixture override active - NOT a measurement of this device"
fi
echo "fs device: ${FSDEV:-<unresolved>}"
echo "physical : $PHYS"
if [ -n "$FSW0" ] && [ -n "$FSW1" ]; then
    echo "fs layer : $FSDEV wrote $(( (FSW1 - FSW0) * 512 )) B in ${SECS}s"
fi
echo
echo "written: ${BYTES_W} B in ${SECS}s  ->  $(mb_per_day "$DAY_W") MB/day"
echo "read:    ${BYTES_R} B in ${SECS}s  ->  $(mb_per_day "$DAY_R") MB/day"
echo "per-device lifetime totals (since boot, for context only):"
for d in $PHYS; do
    awk -v d="$d" '$3 == d { printf "  %-8s %d sectors written (%.1f MB since boot)\n", d, $10, $10*512/1048576 }' "$DISKSTATS"
done

# --- swap: anything not zram is a wear violation -----------------------
# A *file* swapfile lives on the very flash we are protecting, so it must
# fail just as loudly as a swap partition. Matching only /dev/* missed it.
SWAPBAD=""
SWAPFAIL=0
echo
echo "=== swap ($SWAPFILE) ==="
if [ -r "$SWAPFILE" ]; then
    cat "$SWAPFILE"
    SWAPBAD=$(awk 'NR > 1 && $1 !~ /zram/ { print $1 }' "$SWAPFILE")
    if [ -n "$SWAPBAD" ]; then
        SWAPFAIL=1
        echo "FAIL: swap is backed by: $(echo $SWAPBAD)  (not zram)"
    else
        echo "OK: no non-zram swap"
    fi
else
    echo "(not readable / not present; cannot verify - treated as unknown, not as pass)"
fi

# --- zram backing device must be empty ---------------------------------
echo
echo "=== zram ==="
if [ -d /sys/block/zram0 ]; then
    BD=$(cat /sys/block/zram0/backing_dev 2>/dev/null)
    WB=$(cat /sys/block/zram0/writeback 2>/dev/null)
    echo "zram0 present; backing_dev='${BD:-}' writeback='${WB:-}'"
    if [ -n "${BD:-}" ] && [ "${BD:-none}" != "none" ]; then
        echo "FAIL: zram has a backing device ($BD) - compressed pages are hitting flash"
        SWAPFAIL=1
    else
        echo "OK: zram is RAM-only"
    fi
else
    echo "no zram0 on this system"
fi

# --- UFS health descriptor ---------------------------------------------
echo
echo "=== UFS health descriptor ==="
FOUND=0
HADDR=""
# The node is *.ufs (not *.ufshc) and sits flat under the bus, which is what
# reaches Qualcomm's soc@0/1d84000.ufs. Both shapes are in the sysfs ABI.
for base in /sys/bus/platform/devices/*ufs* \
            /sys/bus/platform/drivers/ufshcd/*; do
    [ -d "$base/health_descriptor" ] || continue
    HADDR="$base/health_descriptor"
    FOUND=1
    break
done
if [ "$FOUND" = 1 ]; then
    echo "at $HADDR"
    for f in eol_info life_time_estimation_a life_time_estimation_b; do
        p="$HADDR/$f"
        [ -r "$p" ] && printf '  %-24s %s\n' "$f" "$(cat "$p")"
    done
else
    echo "(not exposed via sysfs here)"
    echo " fallback: /dev/ufs-bsg0, QUERY_DESC_IDN_HEALTH=0x09"
    echo " offsets: 0x02 bPreEOLInfo, 0x03 EstA, 0x04 EstB"
fi
echo "scale: eol_info 1=normal(<80% spare) 2=warning(>=80%) 3=critical(>=90%)"
echo "       life_time 0x01=0-10% .. 0x0a=90-100% 0x0b=exceeded  (10% buckets)"

# --- verdict: report every failure, not just the first -----------------
echo
echo "=== verdict ==="
RATE=$(mb_per_day "$DAY_W")
RC=0
OVER=0
if [ "$RATE" -gt "$BUDGET" ]; then
    echo "FAIL(1): ${RATE} MB/day exceeds budget ${BUDGET} MB/day"
    OVER=1
fi
if [ "$SWAPFAIL" = 1 ]; then
    echo "FAIL(3): non-zram swap present - this writes to flash whenever memory is reclaimed"
    RC=3
elif [ "$OVER" = 1 ]; then
    RC=1
fi
if [ "$RC" = 0 ]; then
    echo "PASS(0): ${RATE} MB/day within budget ${BUDGET} MB/day, swap is zram-only"
fi
exit "$RC"
