# rescue/ — Rtwo stock restore

**Updated 2026-12-22: every image in this directory is now build `-1-5`, and
`SHA256SUMS` lists only `-1-5` files. The old `-1-3` images were moved to
`old-1-3/` and must not be flashed on this phone. The one place that says which
file is which build, and the first check to run before flashing, is
[RESTORE-PLAN.md](RESTORE-PLAN.md).**

One page. Every size, hash and header field below was read out of the files in
this directory on 2026-12-06, not from notes. Where a statement comes from the
earlier session and could not be re-checked today, it says so.

Device: Motorola Edge+ 2023 (`rtwo`, XT2301-1). The zip these came from is
`fw.zip` (6,271,836,385 B), firmware build
`XT2301-1_RTWO_RETUS_16_W1TRS36H.56-13-1-3` per the design doc; its members are
dated 2026-06-25 11:34.

Updated 2026-12-20: the kit runs on the Fedora machine at `192.0.2.10` over
direct USB (`flash.sh -n` and the check-only wait both exit 0 there). On the
Windows PC, usbipd cannot attach the phone in the bootloader; see
[The USB VM](#the-usb-vm-wsl2---keep-linux-and-usb-out-of-windows). A fresh
Magisk-patched `-1-5` image was flashed from Fedora on the same day and did not
boot; the phone was restored with the stock backup. Later that day the cause
was found and a footer-fixed image booted with Magisk 31.1 root active; see
[Re-rooting](#re-rooting-rooted-2026-12-20).

Updated 2026-12-17: `init_boot.img` in this bundle is now the stock image from
the RSA-downloaded `W1TRS36H.56-13-1-5` package (8,388,608 B, `ANDROID!`, sha256
`9eb7a0b980813d3e`). The other stock images and the Magisk image are still from
the `-1-3` zip above. The kernel inside `boot.img` is
`5.15.189-android13-8-00018-g9c82b71884fd-ab14885418` and the string `rtwo`
appears in `boot`, `vendor_boot` and `init_boot` — these are this device's
images.

## What is in the bundle

| File | Bytes | sha256 (16) | What it is, verified from the file |
|---|---|---|---|
| `init_boot.img` | 8,388,608 | `9eb7a0b980813d3e` | `ANDROID!` v4, kernel 0, ramdisk 2,014,890 (lz4) — stock, from `-1-5` |
| `init_boot-magisk-31100.img` | 8,388,608 | `7bca9b02a25fb7a7` | same header, ramdisk 1,738,645 — Magisk 31.1 (31100) |
| `boot.img` | 100,663,296 | `40b632ee4d387c65` | `ANDROID!` v4, kernel 47,512,064, ramdisk 0 |
| `vendor_boot.img` | 100,663,296 | `3a0f52f071f8a7a2` | `VNDRBOOT` v4, page 4096, vendor_ramdisk 9,839,743 |
| `dtbo.img` | 12,582,912 | `f87166a740132cf7` | dtbo magic `0xd7b7ab1e` |
| `vbmeta.img` | 8,192 | `720aedab135a0cf1` | `AVB0` |

Full hashes: `SHA256SUMS`. Check the whole bundle with:

```sh
cd rescue && sha256sum -c SHA256SUMS
```

Three scripts live beside these images - `doctor.sh` (can this PC see the phone
at all; needs no phone), `flash.sh` (one command, every check first, then the
flash) and `wait-and-flash.sh` (waits for the phone to appear, then fires) - and
`sh tests/run-all.sh` drives stub `fastboot`/`adb` to prove the three of them
still behave. That is the documented route. Everything below is the reference
those scripts encode. The hand-typed command list is kept as the fallback, and
nothing here has run against the phone yet - see
[Restore to stock](#restore-to-stock).

`init_boot.img` was confirmed byte-identical to the `init_boot.img` member of
`fw.zip`; all six were extracted from it and their CRCs verified on extraction.

### What the patched image actually changes

Both `init_boot` images carry an AVB footer (`AVBf`, last 64 bytes) and an
embedded 768-byte `vbmeta` (`AVB0`) at the next 4 KiB boundary after the ramdisk:

| | stock | Magisk |
|---|---|---|
| ramdisk | 4096 – 2,018,962 | 4096 – 1,742,740 |
| vbmeta | at 2,019,328 | at 1,744,896 |
| footer `original_image_size` | 2,019,328 | 1,744,896 |

The 768 vbmeta bytes are **identical** in both files, as are header bytes
16–4095 and all padding. So the difference is exactly: ramdisk replaced,
`ramdisk_size` updated, vbmeta relocated, footer updated.

Consequence worth knowing: the patched image's vbmeta still describes the stock
ramdisk, so a locking/verifying bootloader would reject it. It is bootable only
because this device is unlocked (`ro.boot.verifiedbootstate=orange`, recorded
earlier, not re-checked today). The embedded vbmeta hash descriptor also still
says `image_size=2,019,328` while the Magisk footer says `original_image_size
=1,744,896`; that mismatch is what stopped the `-1-5` v31.1 image from booting
(see [Cause and working fix](#cause-and-working-fix-measured-2026-12-20)).

## Restore to stock

Verified here: the files, the partition each one belongs to (by its header), and
that `init_boot` is the ramdisk carrier on this device — `boot.img` holds the
47 MB kernel with **no** ramdisk, so the generic ramdisk lives in `init_boot`.
That is why root is won and lost on `init_boot`, not `boot`.

**Nothing in this directory has ever run against the phone.** The phone has not
enumerated on USB since the last session (`adb devices` empty, no `VID_22B8` on
the bus), so no command on this page - scripted or hand-typed - has ever written
a byte to this device. What *was* run, on 2026-12-06: every refusal path of all
three scripts, and their full flow against stub `fastboot`/`adb`, which is what
`sh tests/run-all.sh` does - 183 assertions over three suites, all green, so that
claim can be re-checked rather than believed. Plus `sh rescue/flash.sh -n` on
this machine, where it verified all six files and then stopped at exit 3 because
no device was attached. `doctor.sh` has run for real against this PC; it read the
PC, not the phone, and now ends `GO` (exit 0) with all five checks passing:
bundle, tools, power, driver and bus. The driver line is now decided by hardware
ID: it reads `oem59.inf`'s `22B8:2E80` declaration from `C:\Windows\INF`, and the
phone-free tests replay a package with that ID and one without, so both answers
are pinned. The bus line went from WARN to PASS on
2026-12-07, when `--fix` run from an Administrator prompt removed the port-reset
failure node latched on the hub port the phone last used - and what turned the
line green is the next enumeration, not pnputil's answer. From this non-elevated
shell the same command had been refused with `Access is denied` and left the node
in place, so the denial and the real removal have both now run against the real
tool; the probe still lists `VID_0000` history on other ports and another hub,
which is exactly the history the port scoping is there to leave alone. The first
real run is still the first real test of the flash step itself.

### The route: one phone-free check, then two commands, one of which writes

```sh
sh rescue/doctor.sh        # no phone needed: is this PC the thing in the way?
sh rescue/flash.sh -n      # dry run - every check, nothing written
sh rescue/flash.sh         # the same checks, then the flash
```

`doctor.sh` is the GO/NO-GO, and it is the one to run before anything is plugged
in. It checks the bundle hashes, that `sha256sum`, `fastboot` and `adb` are on
`PATH`, whether the active power plan lets Windows suspend the port mid-write,
whether an installed driver package declares the phone's hardware IDs, and what is
on the USB bus right now, then prints a single verdict. Exit `0` GO, `2`
GO with warnings (something is unproven - read the notes under it), `1` NO-GO,
`4` usage. GO does not mean the phone, the cable or the port work; it means
nothing on this PC is sitting there to block them.

The driver line is decided by hardware ID, read from the installed driver files
`C:\Windows\INF\oem*.inf`, and never by a device name. The phone reports
`22B8:2E80` in fastboot mode and `22B8:2E81` in adb mode. A package that declares
`2E80` passes that line; a package that declares only `2E81` proves adb mode and
leaves fastboot mode unproven. The read is text only: no Administrator, no
driver install, no change to the bus. Its USB probe is
`usbcheck.ps1`, which ships beside this script - a `USBCHECK` path overrides it,
and `/tmp` (= `%TEMP%` in Git Bash) is only a last-resort fallback, so the bus
line is the live enumeration and not whatever copy happens to be lying in temp.
Without the probe that line is a warning, not a failure.

That line does one more thing than repeat the verdict: it compares the hub port
in the probe's failed-node history against the port the phone's own history
shows. When they match, "nothing attached" is downgraded to a warning naming the
port, because that failure sits where the next arrival will land - a latched
node, not somebody else's leftover. A failure on any other port stays history.

`--fix` acts on that finding instead of describing it: from an Administrator
prompt it removes only the `VID_0000` failure nodes on the phone's own port,
never a `VID_22B8` node, then re-runs the probe and reports whether the port came
back clean - so the `PASS` is the next enumeration's verdict, not pnputil's own
word. If pnputil reports success but the node is still enumerated, the line says
so and asks for a reboot instead of calling the port clean; that state is covered
by a test, so it is not a claim about either `pnputil` or the bus. Without
elevation it reports the denial and changes nothing; with no such node present it
does not call `pnputil` at all.

`-n` is not a formality, it is the gate. The second command re-runs every check
rather than trusting the first, and refuses unless all of these hold:

1. All six files match `SHA256SUMS`.
2. Exactly one fastboot device is attached and its serial is `PHONE_SERIAL`
   (`--serial S` if you know some other serial is the rtwo).
3. That device reports `product: rtwo`.
4. It is in fastbootd. If it is sitting in the bootloader the script sends
   `fastboot reboot fastboot`, waits up to 60 s and re-checks, because the
   bootloader refuses this partition with `preflash validation failed`.
5. It can read `current-slot` and turn it into `init_boot_a` or `init_boot_b`.
   It never guesses a partition.
6. That partition answers `getvar partition-size` and is at least as large as the
   image, and the device reports a `slot-count` that includes the slot. Read-only
   `getvar`, so `-n` proves it too. `max-download-size` is read and printed as
   well, but that is the size of one download chunk, not a limit on the image -
   the host splits a larger image - so it never refuses a flash.

Exit codes: `0` flashed (or dry run clean), `1` usage or setup (no `sha256sum`,
no `fastboot`), `2` the bundle does not match `SHA256SUMS`, `3` device problem
(none attached, more than one, wrong serial, wrong product, never reached
fastbootd, partition too small or missing), `4` the flash itself failed, `5` the
phone's firmware build is not the bundle's (only `--from-adb` can see it).

`--magisk` flashes `init_boot-magisk-31100.img` instead of the stock image,
`--image FILE` flashes something you patched yourself, and `--from-adb` reboots
a phone sitting in Android into the bootloader first - after comparing the
phone's `ro.build.display.id` with the bundle's build string, because that is
the last moment it can be read. A mismatch stops at exit 5 without rebooting or
writing, unless `--allow-build-mismatch` is passed. With `-n`, `--from-adb`
never reboots: it checks the bundle and the build, then stops and exits 0. To
dry-run the fastboot checks, put the phone in the bootloader first and omit
`--from-adb`.

The build string lives in one place, `BUILD_EXPECTED` at the top of `flash.sh`,
and it names the OTA the bundle's `init_boot.img` came from: `W1TRS36H.56-13-1-5`. Only
`ro.build.display.id` is compared with it. `ro.build.version.incremental` is a
different kind of value - the OTA build id, `5397f0-6e6e1` on this phone - so it
is printed as detail and never compared. Comparing the two would fail on every
phone: a display id and a build id are never equal.

The dry run writes nothing anywhere. The fastboot checks hash ~220 MiB from
local disk and run `fastboot getvar` against the phone; a `--from-adb` dry run
only reads adb properties and does not reboot the phone. The only file any dry
run writes is `rescue/fastboot-getvar-all.txt`, once, when a fastboot device
finally answers.

`flash.sh` also saves the phone display around a real flash. On the `--from-adb`
path it wakes the screen, waits 2 s for it to draw, and saves
`rescue/captures/before-<time>.png` before the reboot to the bootloader. After a
successful flash and reboot it waits up to
120 s for Android and then for the launcher window to take focus (the display
shows "Phone is starting" after `sys.boot_completed` turns 1), checks the
launcher focus again after 2 s so the home screen has drawn, then saves
`rescue/captures/after-<time>.png`. The captures are
ignored by git. A dry run saves none, and a capture failure is printed but never
changes the flash exit code. If the flash starts in fastboot, there was no adb
device to capture the before screen.

### Proving the scripts still work, with no phone at all

```sh
sh tests/run-all.sh        # three suites, one verdict
```

`tests_flash.sh`, `tests_wait.sh` and `tests_doctor.sh` run against the stub
`fastboot` and `adb` in `tests/bin`, which log every call and never touch a
device; `tests/lib.sh` refuses to start unless those stubs are first on `PATH`,
because some of them issue `flash` commands. Exit `0` all green, `1` anything
failed, including a suite that died early. Run it after changing any of the three
scripts - several assertions pin the exact exit codes and the wording this page
quotes. The driver line is covered in both directions: one replayed package
declares `22B8:2E80` and the line passes, while a package that declares only
`22B8:2E81`, or nothing at all, leaves fastboot-mode binding unproven - including
the case where a Google-style package is installed. It proves the scripts are
self-consistent; it cannot prove the flash
works, because no stub has ever written to flash.

### The route for a phone that is not enumerating yet

That is the case this phone is actually in, so this is the command to reach for:

```sh
sh rescue/wait-and-flash.sh --check-only   # wait; report the moment it appears
sh rescue/wait-and-flash.sh                # wait, then flash on its own
```

It polls `fastboot devices` every 10 s and runs the `flash.sh -n` dry run on each
tick; the moment that dry run exits 0 it runs the real flash and exits with its
status. It also prints the usbcheck verdict, at most once a minute, because
PowerShell costs ~19 s per run. It keeps waiting for exactly one thing, "no
fastboot device" - a checksum failure, a wrong device or a missing `fastboot`
stops it at once with the reason instead of looping on a lie.

It does **not** ask before flashing: the dry run on that same tick has already
proved everything, and a prompt cannot be answered by an unattended loop. Use
`--check-only` to see the gate pass and decide yourself. `--timeout 45` (or
`90s`, `30m`) ends the wait, `--interval 30` polls less often, and
`--usbcheck-every 0` turns the PowerShell probe off entirely.

### Making the USB link itself steadier

Nothing in this directory can make a dead port enumerate. But it can stop
treating a blip as a verdict, and the rest of the work is outside the scripts:

- **Windows USB selective suspend - cleared on this PC on 2026-12-07.** It was
  on, and that is exactly the "enumerates once, then vanishes mid-flash" failure.
  The Balanced plan had *USB selective suspend* **enabled on both AC and DC**, no
  USB device here carried an `EnhancedPowerManagementEnabled` or
  `SelectiveSuspendEnabled` override, so nothing was opted out, and because the
  setting is global it followed the phone to every port. Both indexes now read
  `0x00000000` and `doctor.sh` passes the check. Read it:

  ```sh
  powercfg -q SCHEME_CURRENT 2a737441-1930-4402-8d77-b2bebba308a3 \
                 48e6b7a6-50f5-4782-a5d4-53bb8f07e226
  # Current AC/DC Power Setting Index: 0x00000001 = Enabled, 0x00000000 = Off
  ```

  Use `-q`, not `/q`: Git Bash rewrites an argument that starts with `/` into a
  Windows path, and `powercfg /q` answers `Invalid Parameters` (-L shows the
  scheme GUIDs, `SCHEME_CURRENT` works as an alias). Turn it off with
  `powercfg -setacvalueindex SCHEME_CURRENT 2a737441-1930-4402-8d77-b2bebba308a3
  48e6b7a6-50f5-4782-a5d4-53bb8f07e226 0`, the same with `-setdcvalueindex`,
  then `powercfg -setactive SCHEME_CURRENT`. To put it back, set the same two
  indexes to `1` and reactivate. That is a machine-wide change and the scripts
  will not make it for you. The per-device equivalent is Device
  Manager -> the USB root hub and the Motorola device -> Power Management ->
  clear "Allow the computer to turn off this device to save power".
- **Port, not cable.** The cable is data-capable, and this PC proves it carried
  traffic: the registry has `VID_22B8&PID_2E80` and `PID_2E81` for serial
  `PHONE_SERIAL` bound to WinUSB as "Motorola ADB Interface" (`oem59.inf`). So the
  remaining port question is which controller, not whether the cable works: use
  a rear port on the motherboard, not a hub, front-panel header or USB-C/
  Thunderbolt dock. fastboot is markedly steadier on USB 2.0 than USB 3.x; this
  machine has two `ROOT_HUB30` controllers, so a 2.0-only port or a powered USB
  2.0 hub is the fallback when the phone appears and then vanishes.
- **If `adb devices` works and `fastboot devices` is still empty.** Then the
  link and the driver are both fine and the phone is simply not visible to
  `fastboot.exe` in that mode. A bound driver can still be invisible that way
  when its `DeviceInterfaceGUIDs` is not the Android interface GUID, so read
  `HKLM\SYSTEM\CurrentControlSet\Enum\USB\VID_22B8&PID_2E80\<serial>\Device Parameters`
  before reinstalling anything; on this PC it already matches, so a reinstall
  would change nothing.
- **One phone at a time.** Unplug other Android devices, phones and USB serial
  adapters. The scripts refuse to flash when more than one fastboot device is
  attached, but two devices on one controller also make both less stable.
- **Reset the host side, not the phone.** `adb kill-server; adb start-server;
  adb devices`, and for a device stuck `offline` or `unauthorized`,
  `adb reconnect offline`. For a stale fastboot node, unplug, wait five
  seconds and replug; a reboot clears ghost USB entries.
- **Drivers - already in place on this PC, and read by hardware ID.**
  `oem59.inf` (Motorola, `DriverVer 07/07/2013, 2.0.2.0`) declares both IDs this
  phone shows: `22B8:2E80` in fastboot mode and `22B8:2E81` in adb mode. The
  phone's own `2E80` instance is bound to WinUSB, and that interface publishes
  `{F72FE0D4-CBCB-407D-8814-9ED673D0DD6B}`, the Android interface
  GUID `fastboot.exe` enumerates by. `sh rescue/doctor.sh` proves this by reading
  `C:\Windows\INF\oem*.inf` for those two IDs, not by looking for the word
  "bootloader": Motorola names `2E80` "Motorola ADB Interface" and never uses
  that word, so the old text match called a working driver unproven.
- **The Google USB Driver does not settle that line, even installed.** It is on
  this PC as `oem97.inf` (`DriverVer 08/28/2014, 11.0.0000.00000`, revision 13),
  and it declares no `VID_22B8` at all: its bootloader interface is Google's own
  `18D1`, and its only `22B8` entry is `22B8:41DB` from 2009. So when no package
  declares `22B8:2E80`, `doctor.sh` reports fastboot-mode binding as unproven and
  the verdict is `GO WITH WARNINGS` - even with Google's driver in place. That is
  the honest answer, not a fault. The package that would settle it is Motorola's
  `motoandroid2.inf`, shipped in `Motorola_Mobile_Drivers_64bit.msi`
  (motorola.com/usb-drivers). Read the evidence yourself, no Administrator:

  ```sh
  Select-String -Path C:\Windows\INF\oem*.inf -Pattern 'VID_22B8&PID_2E80' -List
  Select-String -Path C:\Windows\INF\oem*.inf -Pattern 'VID_22B8&PID_2E81' -List
  ```
- **When USB will not cooperate.** Wireless debugging plus
  `sh bench/run_on_device.sh -s PHONE:5555` gets numbers over Wi-Fi, and
  `adb reboot bootloader` over wireless still lands the phone in fastboot for
  the flash.

Inside the scripts, a read-only probe that comes back empty is now retried once
and every `fastboot`/`adb` call is bounded, so a single dropped read is not read
as "no device" and one wedged endpoint cannot stall the wait loop. The write is
bounded too, but never retried: a flash that times out is reported as an unknown
device state, because re-writing without re-checking is how a phone is left
half-flashed (see the comments at the top of `flash.sh` and
`wait-and-flash.sh`).

### The USB VM (WSL2) - keep Linux and USB out of Windows

Instead of letting Windows bind drivers to the phone, a small dedicated WSL2
distro named `rtwo-usb` can own the USB device. It is Ubuntu 24.04 base with
Google platform-tools (adb + fastboot 37.0.3), usbutils and the `vhci-hcd`
module, about 0.5 GB on disk, stored at
`C:\Users\<you>\AppData\Local\rtwo-wsl\rtwo-usb`. `usbipd-win` hands the
phone's USB device to that VM; Windows keeps its own drivers out of the way.

```sh
sh rescue/usbvm.sh status              # VM state, vhci, adb/fastboot, usbipd list
sh rescue/usbvm.sh attach              # share the rtwo with the VM and keep it attached
sh rescue/usbvm.sh run -n --from-adb   # attach if needed, then run flash.sh in the VM
sh rescue/usbvm.sh detach              # stop auto-attach and give the device back to Windows
sh rescue/usbvm.sh shell               # shell inside the VM
```

`attach` only accepts the rtwo's IDs (`22B8:2E80` fastboot, `22B8:2E81` adb)
and refuses any other USB device, so the other Motorola phone on this PC
(`22B8:2EB7`) is never touched. The first bind of a new bus ID needs an
Administrator prompt once: `usbipd bind --busid <id>`. `run` executes the same
`rescue/flash.sh` from `/mnt/c/...` with the VM's adb and fastboot and returns
its exit code.

`attach` starts `usbipd attach --wsl rtwo-usb --busid <id> --auto-attach` in the
background (output in `%TEMP%\rtwo-usbipd-autoattach.out` and `.err`). The
intent is that the loop gives the phone back to the VM after a USB reset, for
example when the phone reboots from the bootloader into fastbootd. `detach` stops
the auto-attach loop (the VM-side part first, then the Windows process) before it
detaches the device.

Seen on 2026-12-20: the loop attached the phone in Android (`22b8:2e76`) and the
VM showed `PHONE_SERIAL device`. `usbvm.sh run -n` passed every check (exit 0) and
`usbvm.sh run` flashed `init_boot_b` with `init_boot.img` from fastbootd (exit
0). The phone booted to the Android lock screen.

**The bootloader does not attach (measured 2026-12-20).** With the phone in the
bootloader, `usbipd list` shows `2-1 22b8:2e80 Motorola ADB Interface` as
`Shared`, and the auto-attach loop tries to attach it. The attach fails: the
loop logs `Failed to attach device 2-1`, and the `usbipd-win` event log shows
`System.IO.FileNotFoundException` in `Usbipd.VBoxUsb.ClaimDevice`. The port
then shows `0000:0002 Unknown USB Device (Device Descriptor Request Failed)`,
not shared, Code 43. The VM never saw the phone in the bootloader.

A cable replug was tested at 20:25 on 2026-12-20. It brought `22b8:2e80` back
for a moment as `Shared` (not `Shared (forced)`), with the normal Motorola
driver on the 2E80 instance. `usbipd attach` failed again at 20:26:18 with the
same `System.IO.FileNotFoundException` in `Usbipd.VBoxUsb.ClaimDevice`, and
the port fell back to `0000:0002`, not shared. The forced bind did not survive
the replug: the 2E80 entry went back from `USBIP Shared Device` to `Motorola
ADB Interface`, with `StubInstanceId` empty. The one bootloader attach that
worked earlier on 2026-12-20 followed `usbipd bind --force --busid 2-1` and a
Windows restart. That restart was not tested again because the phone moved to
the Fedora machine.

One likely cause was found on the Windows PC: a driver version mismatch.
usbipd-win 5.3.0 ships `VBoxUSB`/`VBoxUSBMon` 7.2.2.170484, while VirtualBox
7.2.4 owns `VBoxUSBMon` 7.2.4.170995. `pnputil /enum-drivers` lists `oem99.inf`
(`vboxusb.inf` 7.2.2) and `oem90.inf` (`vboxusbmon.inf` 7.2.4). The usbipd
maintainer says VirtualBox and usbipd clash when driver versions differ. That
was not fixed or tested.

No VM on this PC can own the USB port directly. There is one xHCI controller
(`8086:7AE0`), and it also serves Bluetooth and other USB devices. VirtualBox
USB passthrough uses the same `VBoxUSB`/`VBoxUSBMon` driver as usbipd. The
working bypass is a second machine with Linux on the USB port.

So the VM has worked with the phone in Android and in fastbootd, but not in the
bootloader. Not proven: automatic attach across the bootloader to fastbootd
reset. `flash.sh` needs the bootloader to send `fastboot reboot fastboot`, so
start from Android (`run --from-adb`) or from fastbootd. Do not expect the VM to
receive the phone while it sits in the bootloader.

### Direct USB on the Fedora machine (measured 2026-12-20)

A Fedora 45 machine at `192.0.2.10` now holds the phone directly over USB.
No usbipd or VM is in the way. SSH works as `user` with the key
`~/.ssh/your-key`. The phone shows in `lsusb` as `22b8:2e80 Motorola PCS
Fastboot rtwo S`.

Setup used on that machine:

- platform-tools 37.0.3 in `/home/user/platform-tools` (put it on `PATH`)
- the kit copied to `/home/user/rtwo-kit` (`rescue/`, `tests/`, `bench/`)
- power settings: idle-delay 0, idle-dim false, sleep-inactive AC and battery
  `nothing`, lid switch `ignore`; the phone port has `power/control=on`

Measured there with `PATH="$HOME/platform-tools:$PATH"`:

- `fastboot devices` -> `PHONE_SERIAL fastboot`; `getvar product` -> `rtwo`;
  `getvar serialno` -> `PHONE_SERIAL`; `getvar current-slot` -> `b`
- `sh rescue/flash.sh -n` -> exit 0. Checksums, serial, product, slot and
  `init_boot_b` size (8,388,608 bytes, fits the 8,388,608-byte image) all
  passed. Nothing was written.
- `sh rescue/wait-and-flash.sh --check-only --timeout 20s --usbcheck-every 0`
  -> exit 0, stopped after the dry run. Nothing was written.
- `sh rescue/doctor.sh` -> exit 2 (GO WITH WARNINGS). Bundle and tools passed.
  The three warnings are Windows-only checks: `powercfg`, `powershell.exe`,
  and the `usbcheck.ps1` verdict (no PowerShell on Fedora).
- `sh tests/run-all.sh` -> exit 0, 244 assertions in 4 suites (`flash + bench`
  93, `waiter` 34, `usbvm` 48, `doctor` 69). On a host without `powershell.exe`
  or `cygpath`, the waiter and usbvm suites add small stand-ins for those tools;
  the assertions are the same on Windows and Fedora.

The phone was flashed from Fedora on 2026-12-20: a Magisk-patched `-1-5` image
was written to `init_boot_b` and did not boot, then the stock `-1-5` backup was
flashed and Android booted. See
[Re-rooting](#re-rooting-rooted-2026-12-20).

### The fallback: hand-typed, when a script cannot run

The block below is the same procedure written out. It exists for a machine
without Git Bash (`sha256sum`, `timeout`), or for the day the scripts are wrong
and you need to see each step happen. It checks nothing for you: no hashes, no
serial, no product, no slot detection - a wrong `fastboot flash` here goes
through.

```sh
cd rescue
adb devices                      # expect PHONE_SERIAL

adb reboot bootloader
fastboot devices
fastboot getvar current-slot     # it was _b when this bundle was made; use what it says
fastboot reboot fastboot         # fastbootd, not the bootloader
fastboot devices

fastboot flash init_boot_b init_boot.img    # …_a if current-slot is a
fastboot reboot
```

Why fastbootd: the bootloader refuses this partition with `preflash validation
failed`; userspace fastboot accepts it (earlier session's finding, unverified
today). `flash.sh` will not flash from the bootloader and reboots into fastbootd
itself, because that is the step in the hand-typed list easiest to get wrong.

Then confirm it is stock:

```sh
adb shell getprop ro.boot.verifiedbootstate   # orange = unlocked, expected
adb shell su -c id                            # must fail: no su on a stock build
```

If a custom `boot`, `vendor_boot`, `dtbo` or `vbmeta` was ever flashed, flash the
matching stock image to the same slot the same way, e.g.
`fastboot flash boot_b boot.img`. The images are all here.

## Re-rooting (rooted 2026-12-20)

`init_boot-magisk-31100.img` in this bundle is from `-1-3` and was never flashed
to this phone. Do not flash it on `-1-5`. `sh rescue/flash.sh --magisk` still
points at that old image.

On 2026-12-20 a fresh `-1-5` image was patched on Fedora with the official
Magisk v31.1 (31100), flashed, and did not boot. The cause was found the same
day, and a footer-fixed image now boots with Magisk 31.1 root active. The failed
first attempt is kept below as history.

### Cause and working fix (measured 2026-12-20)

The stock image, the host-patched v31.1 image and the Magisk-app-patched v31.1
image were compared (all 8,388,608 bytes, header `ANDROID!`, page 4096):

| Image | ramdisk_size | footer original_image_size | emb. vbmeta hash image_size |
|---|---|---|---|
| stock `-1-5` | 2,014,890 | 2,019,328 | 2,019,328 |
| host-patched v31.1 (`ab4cd935...`) | 1,737,616 | 1,744,896 | 2,019,328 |
| app-patched v31.1 (`e8368316...`) | 1,737,622 | 1,744,896 | 2,019,328 |

Magisk v31.1 compresses the ramdisk smaller than stock, so `magiskboot` moves the
embedded vbmeta and AVB footer down. The vbmeta bytes are copied unchanged from
stock, so its hash descriptor still says `image_size=2,019,328` while the footer
now says `original_image_size=1,744,896`. The vbmeta is unsigned (`auth_size=0`,
algorithm 0). On this Motorola bootloader the footer size must not be smaller
than the vbmeta descriptor `image_size` (the Magisk issue #8389 / #10297 footer
check). `2,019,328 > 1,744,896`, so the image did not boot. Patching on the
phone with the Magisk v31.1 app gives the same mismatch: only the
`.backup/.magisk` flags differ (app `KEEPVERITY=true`, `KEEPFORCEENCRYPT=true`;
host false/false), and boot does not use those flags. A Magisk 26.4 patch on
the phone has a larger ramdisk (2,619,958; footer 2,625,536 > 2,019,328) and
would satisfy the check; it is kept at
`/home/user/rtwo-backups/1-5-magisk-264/init_boot-magisk-26400-1-5.img` (sha256
`d8d0cbc113d90601a9bb9d23b6b9f7f2a3b39013e712c60211e36f3682fbde9a`) and was not
flashed.

Working fix: copy the last 8192 bytes of the stock `-1-5` image onto the
app-patched v31.1 image (Magisk issue #10297 workaround). This changes 4 bytes
in the footer (`original_image_size` and `vbmeta_offset` back to 2,019,328); the
ramdisk is untouched. The vbmeta at 1,744,896 stays in the file, but the footer
now points at 2,019,328 (zeros); `magiskboot unpack` still parses the image
(exit 0).

- Working image (on Fedora, not in this repo):
  `/home/user/rtwo-backups/1-5-magisk-fixed/init_boot-magisk-31100-1-5-avbfix.img`
- 8,388,608 bytes, header `ANDROID!`, ramdisk 1,737,622
- sha256 `1fc263e26c9a310b185998cbeddfe2c62b71e17da1fccdf6f2fd6edfb9b20e9e`

Commands that worked (from Android, with platform-tools on `PATH`):

```sh
sh rescue/flash.sh -n --from-adb --image /home/user/rtwo-backups/1-5-magisk-fixed/init_boot-magisk-31100-1-5-avbfix.img   # exit 0
sh rescue/flash.sh --image /home/user/rtwo-backups/1-5-magisk-fixed/init_boot-magisk-31100-1-5-avbfix.img          # exit 0, wrote init_boot_b
```

The phone booted Android in 25 s. The Magisk app showed `31.1 (31100)` and
`Ramdisk Yes`. Magisk v31.1 denies `adb shell su` silently by default (no
prompt); grant `Shell` in the Magisk app: Superuser tab -> + (Grant Superuser)
-> menu -> Show system apps -> Shell. Then:

```sh
adb shell su -c id        # uid=0(root) gid=0(root) groups=0(root) context=u:r:magisk:s0
adb shell su -c 'magisk -v; magisk -V; getprop ro.build.display.id; getprop ro.boot.slot_suffix'
# 31.1:MAGISK:R / 31100 / W1TRS36H.56-13-1-5 / _b
```

`ro.boot.verifiedbootstate` is `orange`, `sys.boot_completed` is `1`, and
`/data/adb/modules` is empty. Zygisk is `Disabled` (default). The Shell
superuser grant stays in place so `adb shell su` works; revoke it in the Magisk
app Superuser tab if not wanted. Phone temp dirs
`/data/local/tmp/rtwo-magisk-264` and `/data/local/tmp/rtwo-magisk-1-5` were
removed, and the screen timeout is back to 30000.

Failed first-attempt image on Fedora (not in this repo):

- `/home/user/rtwo-backups/1-5-magisk/init_boot-magisk-31100-1-5.img`
- 8,388,608 bytes, header `ANDROID!`
- sha256 `ab4cd935875ceac706cacf408288ce5c968bc388f9e61e988c5addef7e9ec8d3`

Patch steps on Fedora (with platform-tools on `PATH`):

1. Download the official Magisk v31.1 APK to
   `/home/user/magisk/Magisk-v31.1.apk`; verify sha256
   `89cefac0a318afa39fb3880c45c87b036c05bc1ebf02a7a715b7f8d7c26ac6e7`.
2. Unpack the APK. Rename `lib/arm64-v8a/libmagiskboot.so` to `magiskboot`,
   `libmagiskinit.so` to `magiskinit`, `libmagisk.so` to `magisk`, and
   `libinit-ld.so` to `init-ld`. Keep `assets/boot_patch.sh` and
   `assets/util_functions.sh`.
3. Push those files and the stock `-1-5` image (as `init_boot-1-5-stock.img`) to
   `/data/local/tmp/rtwo-magisk-1-5/` on the phone.
4. On the phone:

```sh
cd /data/local/tmp/rtwo-magisk-1-5
chmod 755 magiskboot magiskinit magisk init-ld boot_patch.sh util_functions.sh
BOOTMODE=true sh boot_patch.sh init_boot-1-5-stock.img
```

   It detected a stock boot image, used `RAMDISK_FMT [lz4_legacy]`, and wrote
   `new-boot.img` (exit 0).
5. Pull `new-boot.img` to the patched image path above. Check 8,388,608 bytes,
   header `ANDROID!`, and the sha256 above.
6. Dry run and flash:

```sh
sh rescue/flash.sh -n --from-adb --image /home/user/rtwo-backups/1-5-magisk/init_boot-magisk-31100-1-5.img
sh rescue/flash.sh --image /home/user/rtwo-backups/1-5-magisk/init_boot-magisk-31100-1-5.img
```

   The dry run exited 0. The flash exited 0, reached fastbootd, and wrote
   `init_boot_b`.

Result: the phone did not boot. After the reboot at 21:35:58 it showed one
`22b8:2e80` "Kalama for arm64" device for one second, then no USB, adb, or
fastboot for about 10 minutes. Forced bootloader entry was needed to recover.
The phone temp dir `/data/local/tmp/rtwo-magisk-1-5` was removed.

Rollback command (worked, exit 0):

```sh
sh rescue/flash.sh --image /home/user/rtwo-backups/1-5-stock/init_boot-1-5-stock.img
```

Android booted at 21:49:46 on stock `W1TRS36H.56-13-1-5`, slot `_b`,
`verifiedbootstate` orange, no `su`. The backups are in
`/home/user/rtwo-backups/1-5-stock/`: `init_boot-1-5-stock.img` (sha256
`9eb7a0b980813d3ee81b9e475799b8cba42cca2248b203a222592db27f24b7df`),
`init_boot-magisk-31100-from-1-3.img`, and `SHA256SUMS`. If a newer Magisk
patches a fresh image, keep the version code in the filename and regenerate
`SHA256SUMS`.

## The bench (needs a booted Android, not fastboot)

`bench/run_on_device.sh` is the one command for the UFS random-read numbers. It
pushes the aarch64 binary to `/data/local/tmp/motoqwen`, verifies the push by
sha256, parses the script on the device, runs the sweep and keeps the transcript
in `bench/out/`.

```sh
sh bench/run_on_device.sh                # read a *.gguf it finds; writes nothing
sh bench/run_on_device.sh --target FILE  # read one specific file
sh bench/run_on_device.sh --scratch 8192 # no model: 8 GB scratch, costs flash writes
sh bench/run_on_device.sh -s 192.0.2.30:5555   # wireless adb, no USB at all
```

Exit `0` means O_DIRECT was honoured and the numbers are real flash numbers, `1`
means it could not run, `4` means it ran but the numbers are not from flash
(O_DIRECT refused, or a sparse target). Also never run against the phone - only
against stubs. The `-s` form matters while the USB port is dead: enable wireless
debugging, then you can get numbers without the cable ever working.

## The `fastboot getvar all` dump

There is none yet, because the phone never appeared on USB while this bundle was
built. `flash.sh` captures it automatically the first time a device answers, and
skips it afterwards once the file has content:

```sh
fastboot -s PHONE_SERIAL getvar all > rescue/fastboot-getvar-all.txt 2>&1
```

`getvar` writes to stderr, hence the redirect. It records `current-slot`,
`max-download-size`, `slot-count` and the rest of what a restore needs to be
exact rather than assumed.
