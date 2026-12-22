#!/bin/sh
# tests/tests_usbvm.sh - exercise rescue/usbvm.sh against stub usbipd, wsl.exe
# and powershell.exe. No real USB device, WSL distro or Windows process is
# touched: the stubs keep all state under tests/.work/uv.
#
# The point of these cases: attach starts `usbipd attach ... --auto-attach` so
# the VM gets the rtwo back after the USB reset into fastbootd; `run` attaches
# by itself first; `detach` stops the VM-side loop before it detaches, or the
# loop attaches the device again right away.
set -u
. "$(dirname "$0")/lib.sh"

UV="$MQ_T/uv"
UVBIN="$MQ_T/uvbin"
mkdir -p "$UVBIN"

cat > "$UVBIN/usbipd" <<'EOF'
#!/bin/sh
UV="$MQ_T/uv"
printf '%s\n' "$*" >> "$UV/usbipd.calls"
sub=$1; shift
case "$sub" in
  list)
    st="Not shared"; [ -f "$UV/bound" ] && st="Shared"; [ -f "$UV/attached" ] && st="Attached"
    printf 'Connected:\nBUSID  VID:PID    DEVICE                                                        STATE\n'
    printf '2-1    %s  Motorola ADB Interface                                        %s\n' "${UV_UPID:-22b8:2e80}" "$st"
    ;;
  bind)
    if [ -f "$UV/bind_denied" ]; then printf 'Access is denied.\n' >&2; exit 1; fi
    : > "$UV/bound"
    printf 'Motorola ADB Interface bound\n'
    ;;
  attach)
    printf 'attach\n' >> "$UV/order"
    : > "$UV/attached"
    printf 'attached\n'
    ;;
  detach)
    printf 'detach %s\n' "$*" >> "$UV/order"
    rm -f "$UV/attached"
    printf 'Motorola ADB Interface detached\n'
    ;;
esac
exit 0
EOF

cat > "$UVBIN/powershell.exe" <<'EOF'
#!/bin/sh
UV="$MQ_T/uv"
printf '%s\n' "$*" >> "$UV/ps.calls"
cmd="$*"
case "$cmd" in
  *Stop-Process*)
    printf 'stop-win\n' >> "$UV/order"
    rm -f "$UV/watcher"
    exit 0 ;;
  *Win32_Process*)
    [ -f "$UV/watcher" ] && printf '4242\n'
    exit 0 ;;
  *Start-Process*)
    printf 'start-autoattach\n' >> "$UV/order"
    [ -f "$UV/start_fail" ] && exit 1
    : > "$UV/watcher"; : > "$UV/attached"
    exit 0 ;;
  *Get-PnpDevice*)
    [ -f "$UV/instances" ] && cat "$UV/instances"
    exit 0 ;;
esac
exit 0
EOF

cat > "$UVBIN/wsl.exe" <<'EOF'
#!/bin/sh
UV="$MQ_T/uv"
printf '%s\n' "$*" >> "$UV/wsl.calls"
case "$*" in
  "-l -q")
    printf '%s\n' "${UV_VM_NAME:-rtwo-usb}" ;;
  "-l -v"*|*"-l -v"*)
    printf '  NAME              STATE           VERSION\n* rtwo-usb          Running         2\n' ;;
  *pkill*)
    printf 'pkill-linux\n' >> "$UV/order"
    : > "$UV/loop_stopped"
    exit 0 ;;
  *flash.sh*)
    printf 'flash\n' >> "$UV/order"
    printf 'flash.sh ran in the VM\n'
    exit "${UV_FLASH_RC:-0}" ;;
  *"adb devices"*|*"fastboot devices"*)
    [ -n "${UV_VM_DEVICE:-}" ] && printf '%s\n' "$UV_VM_DEVICE"
    exit 0 ;;
esac
exit 0
EOF

# The waits and settles in usbvm.sh take seconds; in these tests they take none.
cat > "$UVBIN/sleep" <<'EOF'
#!/bin/sh
exit 0
EOF
# usbvm.sh is a Windows helper (Git Bash + WSL). On a host without Git Bash
# there is no cygpath, so give the tests a stand-in: usbvm.sh only needs it to
# spell a path. On Windows the real cygpath stays in use.
if ! command -v cygpath >/dev/null 2>&1; then
  cat > "$UVBIN/cygpath" <<'EOF'
#!/bin/sh
case "$1" in -m|-w|-u) shift ;; esac
printf '%s\n' "$1"
EOF
  chmod +x "$UVBIN/cygpath"
fi
chmod +x "$UVBIN/usbipd" "$UVBIN/powershell.exe" "$UVBIN/wsl.exe" "$UVBIN/sleep"
PATH="$UVBIN:$PATH"
export PATH

count_file() {   # count_file <file> <text> - lines of <file> that contain <text>
  [ -f "$1" ] || { echo 0; return; }
  awk -v p="$2" 'index($0, p) { n++ } END { print n + 0 }' "$1"
}

reset_uv() {
  rm -rf "$UV"; mkdir -p "$UV"
  : > "$UV/usbipd.calls"; : > "$UV/ps.calls"; : > "$UV/wsl.calls"; : > "$UV/order"
  : > "$UV/bound"
  printf 'USB\\VID_22B8&PID_2E80\\PHONE_SERIAL\n' > "$UV/instances"
}
DEV='PHONE_SERIAL	fastboot'

# ------------------------------------------------- A attach starts auto-attach
reset_uv
OUT=$(UV_VM_DEVICE="$DEV" sh "$PROJ/rescue/usbvm.sh" attach 2>&1); RC=$?
chk "A attach exit" 0 "$RC"
chk "A asks usbipd for auto-attach" 1 "$(awk 'index($0,"Start-Process") && index($0,"--auto-attach") { n++ } END { print n + 0 }' "$UV/ps.calls")"
chk "A targets the VM" 1 "$(count_file "$UV/ps.calls" "'--wsl','rtwo-usb'")"
chk "A targets the busid" 1 "$(count_file "$UV/ps.calls" "'--busid','2-1'")"
chk "A does not bind again when already shared" 0 "$(count_file "$UV/usbipd.calls" "bind ")"
chk "A waits with the auto-attach loop" 1 "$(has "$OUT" 'waiting for the rtwo inside the VM (usbipd auto-attach)')"
chk "A reports the phone in the VM" 1 "$(has "$OUT" 'PHONE_SERIAL')"
chk "A says auto-attach stays on" 1 "$(has "$OUT" 'auto-attach keeps it attached across resets')"

# --------------------------------------- B attach refuses another Motorola
reset_uv
printf 'USB\\VID_22B8&PID_2E81\\OTHER_SERIAL\n' > "$UV/instances"
OUT=$(UV_VM_DEVICE="$DEV" sh "$PROJ/rescue/usbvm.sh" attach 2>&1); RC=$?
chk "B wrong serial exit" 3 "$RC"
chk "B names the expected serial" 1 "$(has "$OUT" 'PHONE_SERIAL')"
chk "B starts no auto-attach" 0 "$(count_file "$UV/ps.calls" "Start-Process")"
chk "B never binds" 0 "$(count_file "$UV/usbipd.calls" "bind ")"

# --------------------------------------------- C bind refused needs admin (5)
reset_uv
rm -f "$UV/bound"; : > "$UV/bind_denied"
OUT=$(UV_VM_DEVICE="$DEV" sh "$PROJ/rescue/usbvm.sh" attach 2>&1); RC=$?
chk "C refused bind exit" 5 "$RC"
chk "C tried to bind 2-1" 1 "$(count_file "$UV/usbipd.calls" "bind --busid 2-1")"
chk "C starts no auto-attach" 0 "$(count_file "$UV/order" "start-autoattach")"

# ---------------------------------- D not shared yet: bind, then auto-attach
reset_uv
rm -f "$UV/bound"
OUT=$(UV_VM_DEVICE="$DEV" sh "$PROJ/rescue/usbvm.sh" attach 2>&1); RC=$?
chk "D bind-then-attach exit" 0 "$RC"
chk "D bound first" 1 "$(count_file "$UV/usbipd.calls" "bind --busid 2-1")"
chk "D then started auto-attach" 1 "$(count_file "$UV/order" "start-autoattach")"

# ----------------------------- E the VM never sees the phone: exit 4, no lie
reset_uv
OUT=$(UV_VM_DEVICE="" sh "$PROJ/rescue/usbvm.sh" attach 2>&1); RC=$?
chk "E no phone in VM exit" 4 "$RC"
chk "E names the wait" 1 "$(has "$OUT" 'did not appear in rtwo-usb')"
chk "E does not claim the phone is there" 0 "$(has "$OUT" 'phone inside the VM now')"

# --------------------------- E2 usbipd auto-attach could not even be started
reset_uv
: > "$UV/start_fail"
OUT=$(UV_VM_DEVICE="$DEV" sh "$PROJ/rescue/usbvm.sh" attach 2>&1); RC=$?
chk "E2 failed start exit" 4 "$RC"
chk "E2 says auto-attach was not started" 1 "$(has "$OUT" "could not start 'usbipd attach --auto-attach'")"

# ----------------------- F an earlier plain attach is replaced by the loop
reset_uv
: > "$UV/attached"
OUT=$(UV_VM_DEVICE="$DEV" sh "$PROJ/rescue/usbvm.sh" attach 2>&1); RC=$?
chk "F re-attach exit" 0 "$RC"
chk "F detached the plain attach" 1 "$(count_file "$UV/order" "detach --busid 2-1")"
chk "F detach came before auto-attach" 1 \
  "$(awk '/detach --busid 2-1/{d=NR} /start-autoattach/{s=NR} END{print (d && s && d < s) ? 1 : 0}' "$UV/order")"
chk "F auto-attach started" 1 "$(count_file "$UV/order" "start-autoattach")"

# -------------------------------- G detach stops the loop before detaching
reset_uv
UV_VM_DEVICE="$DEV" sh "$PROJ/rescue/usbvm.sh" attach >/dev/null 2>&1
: > "$UV/order"
OUT=$(sh "$PROJ/rescue/usbvm.sh" detach 2>&1); RC=$?
chk "G detach exit" 0 "$RC"
chk "G killed the VM-side loop" 1 "$(count_file "$UV/order" "pkill-linux")"
chk "G stopped the Windows watcher" 1 "$(count_file "$UV/order" "stop-win")"
chk "G issued usbipd detach" 1 "$(count_file "$UV/order" "detach --busid 2-1")"
chk "G loop killed before detach" 1 \
  "$(awk '/pkill-linux/{p=NR} /detach --busid 2-1/{d=NR} END{print (p && d && p < d) ? 1 : 0}' "$UV/order")"

# ------------------------------------------ H run attaches by itself, one command
reset_uv
OUT=$(UV_VM_DEVICE="$DEV" sh "$PROJ/rescue/usbvm.sh" run -n 2>&1); RC=$?
chk "H run exit" 0 "$RC"
chk "H started auto-attach first" 1 "$(count_file "$UV/order" "start-autoattach")"
chk "H ran flash.sh in the VM" 1 "$(count_file "$UV/order" "flash")"
chk "H auto-attach before flash" 1 \
  "$(awk '/start-autoattach/{a=NR} /^flash$/{f=NR} END{print (a && f && a < f) ? 1 : 0}' "$UV/order")"
chk "H passed the arguments through" 1 "$(count_file "$UV/wsl.calls" "flash.sh -n")"

# ------------------------------------- I run keeps the flash.sh exit code
reset_uv
OUT=$(UV_VM_DEVICE="$DEV" UV_FLASH_RC=3 sh "$PROJ/rescue/usbvm.sh" run -n 2>&1); RC=$?
chk "I run returns flash.sh exit" 3 "$RC"

# --------------------- J run does not re-attach when the watcher is already on
reset_uv
: > "$UV/watcher"; : > "$UV/attached"
OUT=$(UV_VM_DEVICE="$DEV" sh "$PROJ/rescue/usbvm.sh" run -n 2>&1); RC=$?
chk "J run exit" 0 "$RC"
chk "J no new auto-attach started" 0 "$(count_file "$UV/order" "start-autoattach")"
chk "J watcher left alone" 0 "$(count_file "$UV/ps.calls" "Start-Process")"
chk "J flash still ran" 1 "$(count_file "$UV/order" "flash")"

# -------------- L the Android ID 22B8:2E76 is the rtwo, on the serial check
reset_uv
printf 'USB\\VID_22B8&PID_2E76\\PHONE_SERIAL\n' > "$UV/instances"
OUT=$(UV_UPID=22b8:2e76 UV_VM_DEVICE="$DEV" sh "$PROJ/rescue/usbvm.sh" attach 2>&1); RC=$?
chk "L 2E76 attach exit" 0 "$RC"
chk "L 2E76 started auto-attach" 1 "$(count_file "$UV/order" "start-autoattach")"
chk "L 2E76 bound to busid 2-1" 1 "$(count_file "$UV/ps.calls" "'--busid','2-1'")"

# ------------------------------------------------ K status shows the watcher
reset_uv
: > "$UV/watcher"
OUT=$(sh "$PROJ/rescue/usbvm.sh" status 2>&1); RC=$?
chk "K status exit" 0 "$RC"
chk "K status says running" 1 "$(has "$OUT" 'running (usbipd pid 4242)')"
reset_uv
OUT=$(sh "$PROJ/rescue/usbvm.sh" status 2>&1); RC=$?
chk "K status says not running" 1 "$(has "$OUT" 'not running')"

summary "usbvm"
