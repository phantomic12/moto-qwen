# AGENTS.md

## What this project is

A rescue and setup kit for one Motorola "rtwo" phone (serial `PHONE_SERIAL`), used as a
local AI node. The phone's USB is flaky in the bootloader, so read this before you
touch it.

- `rescue/` - the stock images, `SHA256SUMS`, `flash.sh`, `wait-and-flash.sh`,
  `doctor.sh`, `usbcheck.ps1`, `README.md`.
- `bench/` - scripts that run work on the phone.
- `tests/` - the shell test suites. `sh tests/run-all.sh` runs all of them.

On Windows, all scripts run in Git Bash. `sh tests/run-all.sh` takes about 4 minutes.
On the Fedora machine at `192.0.2.10`, the kit runs from a normal shell (see the
Fedora facts below).

## Facts learned on real hardware

- **The phone only answers fastboot after a clean `adb reboot bootloader` from
  recovery.** Twice, a bootloader session bound to WinUSB in Windows but every
  `fastboot getvar` failed with `Write to device failed (no link)` after 5 s, and
  `fastboot devices` printed `????????????`. A fresh `adb reboot bootloader` fixed it
  both times. If fastboot shows `????????????`, reboot to the bootloader again before
  you look for a cable or driver fault.
- **Windows binds `22B8:2E80` (fastboot) to WinUSB from `oem59.inf`.** The correct
  Motorola package is installed. `usbcheck.ps1 -v` and `doctor.sh` show this.
- **The Google USB driver r13 declares no `VID_22B8`.** It is installed as
  `oem97.inf` with only `VID_18D1`, so it cannot bind this phone in fastboot. Do not
  treat its presence as a pass for fastboot.
- **`adb shell` is broken in this recovery.** Every `adb shell` and `adb exec-out`
  command dies with `Could not set SELinux context for subprocess` and
  `Fatal signal 6 (SIGABRT)`. `adb devices -l`, `adb get-state` and the transport work
  fine, so read device facts from `fastboot getvar` or from `flash.sh --from-adb`, not
  from a recovery shell.
- **`fastboot reboot fastboot` can return non-zero although the phone does reach
  fastbootd.** The phone disconnects during the reboot, and the command reports a
  failure for that. Check `fastboot getvar is-userspace` for `yes` before you call the
  step failed. `flash.sh` ignores a non-zero exit here and waits up to 60 s for
  `is-userspace=yes`. If fastbootd does not appear, it exits 3 and says to run
  `sh rescue/usbvm.sh attach`. `wait-and-flash.sh` waits for the same state.
- The bootloader rejects `init_boot` with `preflash validation failed`. The write must
  go through fastbootd (`is-userspace: yes`).
- Slot is `b`, `slot-count` is 2, `init_boot_b` is 8,388,608 bytes, matching the stock
  image exactly.
- **usbipd cannot attach the phone in the bootloader on this PC (measured
  2026-12-20).** In the bootloader `usbipd list` shows `2-1 22b8:2e80 Motorola ADB
  Interface` as `Shared`. The `usbvm.sh attach` auto-attach loop tries to attach it
  (log: `Device 2-1 is available. Attempting to attach...` then `Failed to attach
  device 2-1`). `usbipd-win` then logs `System.IO.FileNotFoundException` in
  `Usbipd.VBoxUsb.ClaimDevice`. After that the port shows `0000:0002 Unknown USB
  Device (Device Descriptor Request Failed)`, not shared, Code 43, and the loop logs
  `Device BUSID 2-1 is not available`. A cable replug brings `22b8:2e80` back and
  the loop fails the same way again. The VM never saw the phone in the bootloader.
- **What the USB VM has proven, and what it has not.** Proven: the loop attached the
  phone in Android (`22b8:2e76`) and the VM showed `PHONE_SERIAL device`; `usbvm.sh
  run` flashed `init_boot_b` from fastbootd and exited 0. Not proven: automatic
  attach after the phone resets from the bootloader into fastbootd, or any USB VM
  use while the phone sits in the bootloader. `flash.sh` needs the bootloader to
  send `fastboot reboot fastboot`, so start from Android (`--from-adb`) or from
  fastbootd. The bootloader path through the VM is unproven.
- **Replug does not fix the bootloader attach, and the forced bind is lost on
  replug (measured 2026-12-20 20:25-20:26).** A cable replug brought `22b8:2e80`
  back as `Shared` (not `Shared (forced)`) with the normal Motorola driver on the
  2E80 instance. `usbipd attach` failed again at 20:26:18 with the same
  `System.IO.FileNotFoundException` in `Usbipd.VBoxUsb.ClaimDevice`, and the port
  fell back to `0000:0002`, not shared. The persisted 2E80 description changed
  back from `USBIP Shared Device` to `Motorola ADB Interface`, and `StubInstanceId`
  was empty. The one working bootloader attach (earlier on 2026-12-20) was after
  `usbipd bind --force` plus a Windows restart. A restart was not tested again
  because the phone then moved to the Fedora machine.
- **Driver mismatch found on the Windows PC (2026-12-20).** usbipd-win 5.3.0
  ships `VBoxUSB.sys` and `VBoxUSBMon.sys` 7.2.2.170484, while VirtualBox 7.2.4
  has its own 7.2.4.170995 drivers. `pnputil /enum-drivers` shows `oem99.inf`
  (`vboxusb.inf` 7.2.2) and `oem90.inf` (`vboxusbmon.inf` 7.2.4) in the driver
  store. The usbipd maintainer says VirtualBox and usbipd clash when driver
  versions differ (usbipd issue #458). Not fixed, not tested.
- **No VM can own the USB port directly on this PC.** There is one xHCI
  controller (`8086:7AE0`), and it also serves Bluetooth and other USB devices.
  VirtualBox USB passthrough uses the same `VBoxUSB`/`VBoxUSBMon` driver as
  usbipd, so it does not bypass Windows. The working bypass is the Fedora machine.
- **Fedora 45 machine at `192.0.2.10` (measured 2026-12-20).** SSH works as
  `user` with `~/.ssh/your-key`. The phone is plugged into it directly and
  shows as `22b8:2e80 Motorola PCS Fastboot rtwo S`. Android platform-tools
  37.0.3 are in `/home/user/platform-tools`. The kit is copied to
  `/home/user/rtwo-kit` (`rescue/`, `tests/`, `bench/`). `fastboot devices` shows
  `PHONE_SERIAL fastboot`; `getvar` gives product `rtwo` and current-slot `b`.
  `sh rescue/flash.sh -n` exited 0 (read-only dry run, 6/6 checks).
  `sh rescue/wait-and-flash.sh --check-only --timeout 20s --usbcheck-every 0`
  exited 0. `sh rescue/doctor.sh` exited 2 (GO WITH WARNINGS: `powercfg`,
  `powershell.exe`, and the `usbcheck.ps1` verdict are Windows-only). Tests on
  Fedora: `sh tests/run-all.sh` exited 0, 244 assertions in 4 suites (flash+bench
  93, waiter 34, usbvm 48, doctor 69). The waiter and usbvm suites add small
  `powershell.exe` and `cygpath` stand-ins only when the host lacks those Windows
  tools; Windows runs keep the real ones. Power settings on Fedora: idle-delay 0,
  idle-dim false, sleep-inactive
  AC and battery `nothing`, lid switch `ignore`, AC online; the phone's USB port
  has `power/control=on`. The phone was flashed from Fedora on 2026-12-20 (see
  the Magisk attempt below).
- **The `-1-5` Magisk image was flashed from Fedora and did not boot (measured
  2026-12-20).** Backups on Fedora: `/home/user/rtwo-backups/1-5-stock/` holds
  `init_boot-1-5-stock.img` (sha256
  `9eb7a0b980813d3ee81b9e475799b8cba42cca2248b203a222592db27f24b7df`),
  `init_boot-magisk-31100-from-1-3.img`, and `SHA256SUMS`.
  `/home/user/rtwo-backups/1-5-magisk/` holds the new patched image
  `init_boot-magisk-31100-1-5.img`, 8,388,608 bytes, header `ANDROID!`, sha256
  `ab4cd935875ceac706cacf408288ce5c968bc388f9e61e988c5addef7e9ec8d3`.
  Fedora patch steps (with platform-tools on `PATH`):
  1. Download the official Magisk v31.1 APK to
     `/home/user/magisk/Magisk-v31.1.apk`; verify sha256
     `89cefac0a318afa39fb3880c45c87b036c05bc1ebf02a7a715b7f8d7c26ac6e7`.
  2. Unpack the APK. Rename `lib/arm64-v8a/libmagiskboot.so` to `magiskboot`,
     `libmagiskinit.so` to `magiskinit`, `libmagisk.so` to `magisk`, and
     `libinit-ld.so` to `init-ld`. Keep `assets/boot_patch.sh` and
     `assets/util_functions.sh`.
  3. Push those files and the stock `-1-5` image (as `init_boot-1-5-stock.img`)
     to `/data/local/tmp/rtwo-magisk-1-5/` on the phone.
  4. On the phone: `cd /data/local/tmp/rtwo-magisk-1-5 && chmod 755 magiskboot
     magiskinit magisk init-ld boot_patch.sh util_functions.sh && BOOTMODE=true
     sh boot_patch.sh init_boot-1-5-stock.img`. It detected a stock boot image,
     used `RAMDISK_FMT [lz4_legacy]`, and wrote `new-boot.img` (exit 0).
  5. Pull `new-boot.img` to
     `/home/user/rtwo-backups/1-5-magisk/init_boot-magisk-31100-1-5.img`; check
     8,388,608 bytes, header `ANDROID!`, and the sha256 above.
  6. Dry run
     `sh rescue/flash.sh -n --from-adb --image /home/user/rtwo-backups/1-5-magisk/init_boot-magisk-31100-1-5.img`
     exited 0. Then
     `sh rescue/flash.sh --image /home/user/rtwo-backups/1-5-magisk/init_boot-magisk-31100-1-5.img`
     exited 0, reached fastbootd, and wrote `init_boot_b`.
  The phone did not boot. After the reboot at 21:35:58 it showed one
  `22b8:2e80` "Kalama for arm64" device for one second, then no USB, adb, or
  fastboot for about 10 minutes. Forced bootloader entry was needed to recover.
  Rollback command (worked, exit 0):
  `sh rescue/flash.sh --image /home/user/rtwo-backups/1-5-stock/init_boot-1-5-stock.img`.
  Android booted at 21:49:46 on stock `W1TRS36H.56-13-1-5`, slot `_b`,
  `verifiedbootstate` orange, no `su`. Magisk root did not work with this
  image; the cause is unknown. The phone temp dir
  `/data/local/tmp/rtwo-magisk-1-5` was removed. Never flash the old `-1-3`
  image `init_boot-magisk-31100.img` on `-1-5`.
- **Cause of the failed `-1-5` Magisk boot, and the working fix (measured
  2026-12-20).** The stock image has `footer original_image_size=2,019,328` and
  its embedded 768-byte vbmeta hash descriptor `image_size=2,019,328`. Magisk
  v31.1 repacks a smaller ramdisk (stock 2,014,890 -> 1,737,616 host patch or
  1,737,622 app patch), so the embedded vbmeta and AVB footer move down to
  1,744,896, but the unchanged stock vbmeta still says `image_size=2,019,328`.
  The vbmeta is unsigned (`auth_size=0`, algorithm 0). Motorola's bootloader
  rejects a footer whose `original_image_size` is smaller than the vbmeta
  descriptor `image_size` (Magisk issue #8389 / #10297); 2,019,328 > 1,744,896.
  Patching on the phone with the Magisk 31.1 app gives the same mismatch, so
  app patching alone does not fix it: the app image
  `/home/user/rtwo-backups/1-5-magisk-app/init_boot-magisk-31100-1-5-app.img`
  (sha256 `e8368316e7bd9e973b7f1557d7e79f3ecb66ec5d188dd477025cb9bd0537b629`)
  differs from the host image only in `.backup/.magisk` flags (`KEEPVERITY=true`,
  `KEEPFORCEENCRYPT=true` vs false/false); boot does not use those flags. A
  Magisk 26.4 patch on the phone has a larger ramdisk (2,619,958; footer
  2,625,536 > 2,019,328) and would satisfy the check; it is kept at
  `/home/user/rtwo-backups/1-5-magisk-264/init_boot-magisk-26400-1-5.img`
  (sha256 `d8d0cbc113d90601a9bb9d23b6b9f7f2a3b39013e712c60211e36f3682fbde9a`)
  and was not flashed. Working fix: copy the stock image's last 8192 bytes onto
  the app-patched v31.1 image (issue #10297 workaround), which changes 4 bytes
  in the footer (`original_image_size` and `vbmeta_offset` back to 2,019,328)
  and leaves the ramdisk untouched. The working image is
  `/home/user/rtwo-backups/1-5-magisk-fixed/init_boot-magisk-31100-1-5-avbfix.img`,
  8,388,608 bytes, sha256
  `1fc263e26c9a310b185998cbeddfe2c62b71e17da1fccdf6f2fd6edfb9b20e9e`. Dry run
  exited 0, then `sh rescue/flash.sh --image <that path>` exited 0 and wrote
  `init_boot_b`. Android booted in 25 s; Magisk app shows `31.1 (31100)` and
  `Ramdisk Yes`. Magisk 31.1 denies `adb shell su` silently by default; grant
  `Shell` in the Magisk app (Superuser tab -> + -> menu -> Show system apps ->
  Shell). Then `adb shell su -c id` gives `uid=0(root) gid=0(root)
  groups=0(root) context=u:r:magisk:s0`, `magisk -v` gives `31.1:MAGISK:R`,
  `magisk -V` gives 31100, and the build is still `W1TRS36H.56-13-1-5` on slot
  `_b` with `verifiedbootstate` orange and `sys.boot_completed=1`.
  `/data/adb/modules` is empty; Zygisk is Disabled (default). The Shell grant
  stays in place for adb root; revoke it in the Superuser tab if not wanted.
  Phone temp dirs `/data/local/tmp/rtwo-magisk-264` and
  `/data/local/tmp/rtwo-magisk-1-5` were removed; screen timeout is back to
  30000.

## Rules for agents

- **Capture the phone display when you diagnose a boot or app state.** With Android
  up and the screen unlocked, `adb -s PHONE_SERIAL exec-out screencap -p > screen.png`
  saves the display (wake with `input keyevent KEYCODE_WAKEUP` and
  `wm dismiss-keyguard` first), and `adb -s PHONE_SERIAL logcat -d > logcat.txt` saves
  the log. On Fedora, `magick screen.png -resize 540x1200 screen_small.png` makes a
  viewable copy. A dark phone with no USB/adb cannot be captured this way; record
  that it did not enumerate. `rescue/flash.sh` now does this around a flash:
  `rescue/captures/before-<time>.png` on the `--from-adb` path (after wake and
  2 s for the display to draw), and
  `rescue/captures/after-<time>.png` after the reboot waits up to 120 s for
  Android and for the launcher window to take focus (the "Phone is starting"
  screen appears after `sys.boot_completed=1`) and still hold it 2 s later, so
  the home screen has drawn. A dry run saves nothing, and a capture failure
  never changes the flash exit code.
- **Check the captures on the next real flash from Android.** Run the flash from
  the `--from-adb` path and record: the `screen   before ->` and `screen   after ->`
  lines, both files in `rescue/captures/`, the flash exit code (must stay 0), and
  the time from the reboot to Android (`sys.boot_completed=1`, about 25 s before
  the capture step). The phone must not boot slower or fail to boot. Report these
  facts with the real output.
- **Carry the work to the end. Do not ask for a yes on each step.** These need no
  approval: rebooting the phone into recovery or the bootloader, running read-only
  checks, running `doctor.sh`, running the test suite, and editing or reading the repo.
- **Ask first before anything that erases or wipes phone data, formats a partition,
  locks the bootloader, or spends money.**
- **Never flash without the dry run passing first.** Run `sh rescue/flash.sh -n` (or
  `sh rescue/wait-and-flash.sh --check-only`) and see it exit 0.

## Honesty rule

If a check cannot be proven on this hardware, say it is unproven. Never report a pass
you did not see. Do not turn a missing driver, a stub, or a timed-out read into a
pass. Show the real command output and the real exit code.
