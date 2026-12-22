#!/bin/sh
# tests/run-all.sh - one command, one verdict.
#
#   sh tests/run-all.sh
#
# Runs the suites in the order they depend on each other:
#
#   1 tests_flash.sh    builds tests/.work/bundle, so it must go first
#   2 tests_wait.sh     reuses that bundle
#   3 tests_usbvm.sh    independent; stub usbipd/wsl/powershell only
#   4 tests_doctor.sh   independent, but last because it is the slowest
#
# Every assertion is against stub fastboot/adb; tests/lib.sh refuses to run if
# the stubs are not first on PATH, because some of them issue flash commands.
# Exit: 0 all passed, 1 anything failed (including a suite that died early).

set -u
TESTS=$(cd "$(dirname "$0")" && pwd)
WORK="$TESTS/.work"
mkdir -p "$WORK"

TOTAL_P=0
TOTAL_F=0
BROKE=""
SUITES="tests_flash.sh tests_wait.sh tests_usbvm.sh tests_doctor.sh"
NSUITES=0

for s in $SUITES; do
  # the waiter suite needs the stand-in bundle, so say so plainly rather than
  # dumping a dozen confusing failures when the first suite died early
  if [ "$s" = "tests_wait.sh" ] && [ ! -f "$WORK/bundle/SHA256SUMS" ]; then
    printf '=== %s\nSKIP  no stand-in bundle (%s did not build one)\n\n' "$s" "tests_flash.sh"
    BROKE="$BROKE $s"
    continue
  fi

  printf '=== %s\n' "$s"
  LOG="$WORK/$s.log"
  sh "$TESTS/$s" > "$LOG" 2>&1
  RC=$?
  cat "$LOG"
  p=$(grep -c '^PASS  ' "$LOG")
  f=$(grep -c '^FAIL  ' "$LOG")
  TOTAL_P=$((TOTAL_P + p))
  TOTAL_F=$((TOTAL_F + f))
  NSUITES=$((NSUITES + 1))
  [ "$RC" -eq 0 ] || BROKE="$BROKE $s (exit $RC)"
  printf '\n'
done

printf '=====================================================================\n'
if [ "$TOTAL_F" -eq 0 ] && [ -z "$BROKE" ]; then
  printf 'PASS  %s assertions, %s suites, all green\n' "$TOTAL_P" "$NSUITES"
  exit 0
fi
printf 'FAIL  %s assertion(s) failed' "$TOTAL_F"
[ -n "$BROKE" ] && printf '; broken:%s' "$BROKE"
printf '\n'
exit 1
