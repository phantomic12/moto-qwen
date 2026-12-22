#!/bin/sh
# tests/lib.sh - shared setup for the stub suites. Source it, never run it.
#
# Gives a suite: where the project is, where throwaway state goes, a PATH whose
# fastboot and adb are the stubs, and the assertion helpers.
#
#   . "$(dirname "$0")/lib.sh"
#
# State lives in tests/.work (ignored), so a run leaves nothing behind outside
# the project and nothing at all in %TEMP%.

set -u

TESTS=$(cd "$(dirname "$0")" && pwd)
PROJ=$(cd "$TESTS/.." && pwd)
MQ_T=${MQ_T:-$TESTS/.work}
B=$MQ_T/bundle
export MQ_T
export PATH="$TESTS/bin:$PATH"

mkdir -p "$MQ_T"

# A suite may only ever talk to the stubs: some assertions issue `fastboot flash`.
# So prove it by asking each tool who it is - the stubs answer with '-stub' in
# their version line. tests/bin is prepended above, so this catches a missing or
# replaced stub, or a shell function answering in its place; in any of those the
# real platform-tools would get the call, and that must never reach a device.
# (A permission check is useless here: on MSYS, chmod -x does not clear the
# execute bit as far as `[ -x ]` is concerned.)
for spec in fastboot:--version adb:version; do
  tool=${spec%%:*}
  flag=${spec#*:}
  resolved=$(command -v "$tool" 2>/dev/null)
  if [ -z "$("$tool" "$flag" 2>&1 | grep -m1 -- '-stub')" ]; then
    printf '!! %s did not answer as the stub (resolved to "%s")\n' \
      "$tool" "${resolved:-nothing}" >&2
    printf '!! refusing to run: these tests issue flash commands\n' >&2
    exit 99
  fi
done

pass=0
fail=0

chk() {   # chk <name> <expected> <actual>
  if [ "$2" = "$3" ]; then
    printf 'PASS  %s  (%s)\n' "$1" "$3"
    pass=$((pass + 1))
  else
    printf 'FAIL  %s  expected %s, got %s\n' "$1" "$2" "$3"
    fail=$((fail + 1))
  fi
}
has() { case "$1" in *"$2"*) echo 1 ;; *) echo 0 ;; esac; }
count_in() {   # count_in <string> - occurrences in the stub fastboot call log
  [ -f "$MQ_T/fb.calls" ] || { echo 0; return; }
  awk -v p="$1" 'index($0, p) { n++ } END { print n + 0 }' "$MQ_T/fb.calls"
}
count_out() {  # count_out <string> - occurrences in $OUT, the last command's output
  printf '%s\n' "$OUT" | awk -v p="$1" 'index($0, p) { n++ } END { print n + 0 }'
}
reset_stubs() { rm -f "$MQ_T/fb.calls" "$MQ_T/fb.state" "$MQ_T/fb.booting" "$MQ_T/fb.transient.done" "$MQ_T/focus.calls"; }

# A fake `timeout` that can fake a watchdog hit. When one of the wrapped
# command's arguments equals $FB_TO_KILL it exits 124 without running anything,
# which is what GNU timeout does when it fires - the one branch the stubs never
# reach, because a stub answers instantly. It is written to its own directory,
# not tests/bin, so a suite has to put it on PATH deliberately and the real
# guard around a suite keeps working.
mk_fake_timeout() {
  _d="$MQ_T/tobin"
  mkdir -p "$_d"
  cat > "$_d/timeout" <<'EOF'
#!/bin/sh
shift                       # the duration; this fake never waits
if [ -n "${FB_TO_KILL:-}" ]; then
  for a in "$@"; do
    [ "$a" = "$FB_TO_KILL" ] && exit 124
  done
fi
exec "$@"
EOF
  chmod +x "$_d/timeout"
  printf '%s\n' "$_d"
}
summary() {    # summary <suite name>; exits nonzero if anything failed
  printf '\n== %s: %s passed, %s failed\n' "$1" "$pass" "$fail"
  [ "$fail" -eq 0 ] || exit 1
  exit 0
}
