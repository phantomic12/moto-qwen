# Boot straight into AI on the rtwo phone

Research date: 2026-12-23. Scope: repo docs and the bootai README only. No phone
command was sent for the research. **Update 2026-12-23:** `tools/boot-ai/` was
later installed and tested on the phone over USB adb; real results and timings
are in `tools/boot-ai/README.md` section 2.1 and `tools/boot-ai/proof/phone-run.txt`.
Short version: `cmd wifi start-softap` works on Android 16, the hotspot
(`rtwo-ai` / `rtwo-qwen4-ai`) comes up at boot, and reboot-to-serving was about
53 s.

Target: Motorola Edge+ 2023 (`rtwo`, Snapdragon 8 Gen 2 / SM8550, Adreno 740,
Hexagon v73, 7.13 GiB RAM, UFS 4.0), Android 16 build
`W1TRS36H.56-13-1-5`, slot `_b`, bootloader unlocked, Magisk 31100 on the
patched `init_boot`. The phone has **no screen** and is driven over adb
(`tcpip 5555` on Wi-Fi) from the PC or the Fedora box. SIM is dead. Termux is
kept as a backup shell. The model side already works:
`/data/local/tmp/qwen4/bin/llama-server-pager` with Qwen4-35B-A3B UD-IQ1_S and
the expert pager (`docs/qwen4-35b-phone.md`, `docs/tarkh.md`).

The goal: the phone boots, starts the model and serves it. A laptop or a second
phone on the same Wi-Fi or hotspot opens a chat page. It must work offline on an
unstable network. A stronger agent can log in over the network to tune the
device, with that access off by default.

---

## 1. What "boot straight into AI" means here, and why bootai does not map

### 1.1 What bootai does

`https://github.com/dcherrera/bootai` is an **x86-64 UEFI application**. It
runs on bare metal in UEFI boot services, with no kernel and no OS. It does its
own model forward pass, its own tokenizer, its own HTTP server, a hand-written
TCP/IP stack, and drivers for Intel `iwn` Wi-Fi and `e1000e` Ethernet. It runs
small Qwen2/Qwen3 models in Q8, and `PROD=1` boots straight into chat; `serve`
adds an HTTP API and `bootai.local` mDNS.

That path needs three things this phone does not give you:

1. **A user-visible UEFI firmware with boot services and an app loader.** The
   phone has no BIOS, no UEFI shell, and no way to run a `.efi` file. Its
   bootloader chain is locked to signed/AVB-checked Android boot images. You
   cannot point it at an arbitrary EFI binary.
2. **An x86-64 CPU and PC hardware.** The phone is AArch64 with a Qualcomm
   SoC. Even if an EFI loader existed, bootai's drivers do not exist for
   Adreno, Hexagon, Qualcomm UFS, or the phone's Wi-Fi chip.
3. **A boot environment with no kernel drivers.** The phone needs a Linux
   kernel for UFS storage, Wi-Fi, power, thermal, and the CPU features the
   pager uses (NEON dot products, `i8mm`). Those drivers are in the Android
   kernel and its vendor modules.

So "bootai on the phone" is not a port. The phone equivalent is "boot a minimal
environment that brings up Wi-Fi and the model server with the least OS
overhead", and that environment is still Linux-based.

### 1.2 The real boot chain on this device

In order, from power-on:

1. **Qualcomm boot chain + Motorola bootloader (ABL).** Loads the boot
   partition for the active slot (`_b`), checks `vbmeta` (AVB). The bootloader
   is unlocked (`verifiedbootstate` orange), so unsigned images are accepted.
2. **`boot.img`** holds the Linux kernel. The stock file is 100,663,296 bytes
   and is build `-1-5` (`rescue/RESTORE-PLAN.md`).
3. **`init_boot_b`** holds the generic ramdisk (first-stage `init`). The stock
   image is 8,388,608 bytes. Magisk 31100 is patched into this image, which is
   why root works this way (`rescue/init_boot-magisk-31100-1-5-avbfix.img`).
4. **`vendor_boot.img`** holds the vendor ramdisk and kernel modules.
5. **Kernel + first-stage init** mount the vendor/system parts from `super` and
   start Android `init` in the second stage.
6. **Android userspace**: `init.rc`, `zygote`, `system_server`, PackageManager,
   SystemUI, launcher. Measured on this phone: about 30 s to adb, about 37 s to
   `sys.boot_completed=1`, about 40-41 s to the home screen
   (`rescue/debloat/REPORT.md`).

The stock `super` partition holds system, vendor and product. `/data` is
encrypted by Android (FBE). The 21.27 GB model and the pager binary live on
`/data/local/tmp`, so any environment that wants the model must be able to
mount and decrypt `/data`.

---

## 2. Options, worst to best

### 2.1 Option b (worst): minimal Linux initramfs booted with `fastboot boot`

**Idea:** put a small initramfs in a boot image, use `fastboot boot` on the
existing rtwo kernel, and start only Wi-Fi + the model server.

**What is missing:**

- **Wi-Fi firmware and modules.** The SM8550 Wi-Fi is Qualcomm FastConnect.
  Its kernel modules live in `vendor_boot`/`vendor_dlkm`, the firmware and
  calibration live in `/vendor/firmware` and `/persist`, and userspace needs
  `wpa_supplicant` (station) or `hostapd` (hotspot). A generic initramfs has
  none of these. Extracting the exact matching modules and firmware for build
  `-1-5` and making them load without Android's vendor init is the hard part.
- **Encrypted `/data`.** The model is on the FBE-encrypted `/data`. A minimal
  initramfs cannot mount it without Android's keymaster/fscrypt stack. You
  would need to move the 21 GB model to an unencrypted partition, an external
  drive, or rework the partition layout. That is a data-loss risk.
- **No thermal/power management.** Android's thermal and power services are
  not present. A long run of the 6 tok/s pager could overheat the phone with
  no thermal shutoff.
- **No adb and no UI.** With no screen, if the initramfs does not bring up
  Wi-Fi or the USB gadget, the phone is unreachable until a forced reboot.
  Diagnosis needs USB/UART.
- **`fastboot boot` is unproven on this phone.** `AGENTS.md` records that the
  bootloader USB path is fragile, and `fastboot boot` has never been tested
  here. It may be rejected, and it is not a supported path in `rescue/`. It is
  also temporary (no flash write), so a reboot returns to Android.

**Can the rtwo kernel boot a generic initramfs?** In principle yes: the kernel
accepts an initramfs in the boot ramdisk. In practice no one has built one for
this phone, and the Wi-Fi + encrypted `/data` gaps are the blockers. This is a
multi-week bring-up project with no guarantee.

**Effort:** high (weeks). **Risk:** low to brick because `fastboot boot` writes
nothing, but high risk of losing Wi-Fi on that boot and of wasted time. Not
for v1.

### 2.2 Option c (middle): stripped Android ROM, no launcher, no Google apps

**Idea:** keep Android, but cut it to a headless node that boots into the
server: no launcher, no Google apps/framework, minimal SystemUI, same boot
script starts the server.

**How close the current strip plan gets.** The repo already has this work in
`rescue/debloat/REPORT.md` and its scripts:

- 59 packages removed in two debloat batches, then 118 more in the personal
  wipe (177 removed in total). Only Magisk and Termux remain as third-party
  apps.
- 20 more packages disabled per user in the round-2 trim
  (`docs/qwen4-35b-phone.md` 11.8), including `com.google.android.gms`,
  `com.google.android.setupwizard`, `com.google.android.as.oss`,
  `com.motorola.securityhub`, and the OMA/carrier helpers.
- Kept on purpose: launcher `com.motorola.launcher3`, SystemUI, Settings,
  Phone, Dialer, Messaging, keyboard, WebView, network stack, Magisk, Termux.
- Kept tuning: Magisk boot script `/data/adb/service.d/99-tuning.sh` sets
  cpusets after `sys.boot_completed=1`. No system file was deleted; every
  removal is per-user `pm uninstall --user 0`.
- Measured result after trim: PSS about 2.00 GB, `MemAvailable` about 4.64 GB
  (4.43 GiB), boot to home still about 40 s.

So the current phone is already roughly **80-90% of the headless-node idea in
software**: heavy apps and Google background services are gone or disabled by
the plan already. What the plan does **not** do is remove Android itself:

- The launcher, SystemUI, Settings and Android framework still run. Removing
  the launcher moves the home to `FallbackHome` and can leave a blank/odd
  state; `flash.sh` and `check.sh` also wait for the launcher window to focus
  (`AGENTS.md`).
- Removing GMS APKs from `system`/`product` and removing the launcher needs
  edits to the read-only `super` partition (custom ROM/GSI build or a Magisk
  overlay module), not `pm uninstall --user 0`. Motorola does not publish a
  full source tree for build `-1-5`. A GSI may boot on this Treble device but
  has unproven modem/thermal/camera behavior and needs a wipe.
- It saves some RAM and boot time, but the Android framework + kernel still
  take roughly 1-2 GB. It does not remove the overhead the same way an
  initramfs would.

**Effort:** medium to high (days to weeks for real ROM edits; a Magisk overlay
that hides the launcher is a smaller day-scale experiment). **Risk:** medium
to high (bootloop, data wipe, need full stock restore from Fedora, hard to
debug with no screen). It also does not remove the need for the boot script.
Not for v1, and not needed to prove the product.

### 2.3 Option a (best for v1): current cleaned Android + model server at boot

**Idea:** keep the proven Android 16 + Magisk setup as-is. Add a Magisk
`service.d` boot script that starts `llama-server-pager` (and a tiny chat
proxy) after boot, keeps the screen off, sets `oom_score_adj=-1000`, and
starts Wi-Fi or the hotspot. The UI stays installed for recovery but is not
used for daily operation.

**Why this is the low-risk pick:**

- The boot chain, Magisk root, Wi-Fi, adb, the pager binary, and the measured
  6.0 tok/s settings all already work on this phone. No flash, no partition
  change, no new image.
- The whole change is text files in `/data/adb/service.d/` and
  `/data/local/tmp/` and is reversible by deleting one file and rebooting.
  `rescue/RESTORE-PLAN.md` and `rescue/flash.sh` cover recovery.
- The existing debloat/trim work already gives about 3.7-4.6 GiB
  `MemAvailable` at idle. The measured Qwen4 run at 2.5 GB cache + 512 ctx had
  peak RSS 3,894 MiB and 0 LMK kills with `oom_score_adj=-1000`, which is the
  design the app and pager scripts already use.
- Boot time is about 40 s to the home screen; a boot script can start the
  server right after `sys.boot_completed=1` without waiting for a launcher.

**Honest limits:** Android still uses about 2 GB, so the expert cache stays at
2.5 GB (the docs already show 3.5-4.0 GB cache is slower on this phone). The
first request after boot still pays model page-in and prompt prefill (a 4k
prompt was 12.9 tok/s, about 310 s per turn, `docs/qwen4-35b-phone.md`). The
server start itself is fast because the model is lazy-mmaped, but
boot-to-first-token has not been measured. Also, starting the Android hotspot
from a root shell at boot is plausible (`cmd wifi start-softap`) but **not
tested on this phone**; see section 3.

**Effort:** 1-3 days. **Risk:** low.

---

## 3. Connectivity: how the laptop reaches the phone offline

The server binds `0.0.0.0` and the app passes `--api-key`. Both network choices
below are local only; no internet is needed.

### 3.1 Phone hotspot (recommended for a pocket device)

- Android's built-in Wi-Fi hotspot runs on the phone. The phone becomes the
  gateway/DHCP server; the laptop joins that SSID.
- With no internet upstream, the phone still hands out an IP and the laptop
  reaches the phone at the hotspot gateway address. On Android the hotspot
  subnet varies by version/device (commonly `192.168.43.1` or
  `192.168.1.x`), so do not hard-code it.
- **How the laptop finds the address:**
  - Best: the laptop reads its own default gateway on the hotspot interface
    (`ip route` on Linux, `ipconfig` on Windows). That gateway is the phone.
    This needs no discovery protocol and works with no internet.
  - Simple fallback: the boot script prints the phone's `wlan0`/hotspot IP to
    a log and the page URL can be put in a QR/note. Android hotspot settings
    also show connected devices.
  - Avoid relying on mDNS/`phone.local`: Android does not run a general mDNS
    responder by default, and hotspot clients may not resolve it.
- **No internet:** DHCP from the phone is enough. The page is served locally,
  with no CDN, no web fonts, no external requests.
- **Caveats:** hotspot + 6 tok/s model is heavy on battery and heat; the
  phone should be on power or charging. Starting/keeping the hotspot on at
  boot must be tested on Android 16 (root shell `cmd wifi` or a saved hotspot
  config).
- **Bluetooth tethering:** already in Android (PAN). It is a second built-in
  path and uses less power, but bandwidth is low (about 1-2 Mbit/s). Fine for
  text chat, slow for a large first page or long streaming. Use as a fallback,
  not v1 default.

### 3.2 Laptop shares its hotspot instead (fixed lab setup)

- The laptop runs the hotspot (Windows Mobile hotspot, Fedora `nmcli`/hostapd)
  and the phone joins it as a Wi-Fi client. The laptop is the gateway.
- Advantages: the laptop controls the subnet and can set a static lease for
  the phone, so the phone address is stable and easy to discover; the laptop
  can run its own mDNS or reverse proxy; the phone uses its saved Wi-Fi path
  (already proven with `HOME_WIFI`).
- Disadvantages: less portable. The phone must join the laptop's network, the
  laptop must stay awake and hosting, and if the laptop sleeps the link drops.
  The phone alone in a pocket cannot serve a second device without the laptop.
- Both sides still talk over local Wi-Fi; "laptop hotspot" does not remove the
  need for the phone's IP, it only makes it easier to fix.

**Comparison:** phone hotspot is better for "portable AI device in a pocket";
laptop hotspot is better for a desk/lab where the laptop is always on. It is
worth supporting both in the boot script (prefer phone hotspot; if it cannot
start at boot, join a saved network).

---

## 4. The chat page

### 4.1 What the page needs

- **One small static HTML file**: inline CSS and JS, no CDN, no external
  fonts, no analytics. It must render with the internet off.
- **Same-origin API proxy**: the page posts to `/api/chat` (or
  `/v1/chat/completions`) on the phone. The proxy adds
  `Authorization: Bearer <api-key>` before forwarding to
  `http://127.0.0.1:8080`. That way the API key is never typed into a browser
  and the page has no CORS problem.
- **Simple request flow first**: non-streaming JSON, temperature 0, seed 1,
  one request at a time (llama-server runs `-np 1`). Disable the Send button
  while a reply is pending and show "thinking / prompt prefill can take
  minutes".
- **Load state**: show a clear message when the model server is still
  starting or not reachable. The first prompt after boot is slow; do not set a
  short fetch timeout.
- **Nice to have, not v1**: SSE streaming tokens, chat history in
  `localStorage`, model picker, stop button, copy/share. Mobile+desktop
  responsive layout is enough.
- **Exposure:** bind the proxy on the Wi-Fi interface (or `0.0.0.0`) on a
  known port. The API key stays in the proxy config; keep the same key the
  app already generates.

### 4.2 App (v0.1.3) or a tiny standalone server?

**The app cannot do this today.** v0.1.3 has a Chat tab, but it is a native
Android screen that talks to `127.0.0.1` and runs inside the app process. It
does not serve a web page. Adding an HTTP server to `ServerService` is
possible, but it ties the web page to the Android app lifecycle, foreground
service rules, the launcher, and app updates; and a stripped/headless setup
would still need the app running.

**A tiny standalone proxy in front of llama-server is better:**

- It is independent of the Android UI and of app updates. The same binary
  works in option a today and in option c or b later.
- It can be started by the same Magisk boot script as `llama-server-pager`,
  with its log and pid next to the server's.
- It is small (a single static Go/C binary, or a short script under Termux)
  with no third-party dependencies.
- It can inject the API key and serve exactly one page, so the browser sees
  one URL (`http://<phone-ip>:8000/`).

**Zero-code alternative:** llama-server has a bundled web UI, but the app
starts it with `--no-webui` (`app/README.md`). Removing that flag would give a
web UI with no new code, but the UI is larger, it asks for the API key in the
browser when auth is on, and it exposes more than the single chat page. Keep
that as a debug fallback; ship the small proxy for v1.

---

## 5. The way in for a stronger agent

Goal: a remote shell over the network for tuning, **off by default**, and able
to stay shut.

### 5.1 How it works with Magisk (built and tested 2026-12-23)

Built in `tools/boot-ai/`: the boot script `start_agent` opens the door only
when BOTH switches are on: `AGENT_SSH=1` in
`/data/local/tmp/boot-ai/config.sh` and the flag file
`/data/adb/boot-ai/agent.enable`. Default is `AGENT_SSH=0` and no flag, so
nothing listens. Dropbear runs key-only (`-s`), on port **2222**, as root (the
same as Magisk `su`), with `agent.log` under `/data/local/tmp/boot-ai/`.

- Binary: `dropbear-aarch64-linux-android` from release `DROPBEAR_2026.95` of
  `github.com/ribbons/android-dropbear` (319,416 bytes, bionic, needs only
  `/system/bin/linker64`). Installed at
  `/data/local/tmp/boot-ai/bin/dropbear`.
- Host key: `/data/adb/boot-ai/ssh_host_key`, made on the phone with the same
  package's `dropbearkey -t ed25519`.
- Authorized keys: `/data/adb/boot-ai/.ssh/authorized_keys` (mode 600, one
  ed25519 test key during the 2026-12-23 test).
- Android quirks solved by the script: `/system/etc/passwd` is empty, so the
  script writes a root entry (`root:x:0:0:root:/data/adb/boot-ai:/system/bin/sh`)
  and bind-mounts it on `/system/etc/passwd`. Dropbear also rejects
  `authorized_keys` under `/data` (owned `system:system 771`), so the script
  copies the keys to root-only `/debug_ramdisk/rtwo-agent` and starts Dropbear
  with `-D /debug_ramdisk/rtwo-agent`.
- Real test: `AGENT_SSH=1` + flag + reboot -> `agent-ssh: started`, login over
  USB adb forward gave `uid=0(root)`, `motorola edge plus 2023`, then
  `AGENT_SSH=0` + reboot with the flag still present -> `agent-ssh: off
  (AGENT_SSH=0)`, no dropbear, no listener on 2222, SSH refused; flag then
  removed. Exact on/off commands: `tools/boot-ai/README.md` section 4.
- **adb itself is also a control path.** The phone has `adb tcpip 5555` on
  Wi-Fi, which listens on all interfaces once enabled. Treat it as part of the
  same rule: keep USB adb as the safe local path, and turn `adb tcpip` off at
  boot (`adb usb`) when not needed, or accept it as the existing agent path.

### 5.2 With a stripped ROM (option c) or initramfs (option b)

- **Stripped Android ROM:** Magisk still lives in `init_boot`, so the same
  flag-file + `service.d` script works. There may be no app or launcher to
  toggle it, so enable/disable over adb (USB or already-enabled Wi-Fi) or by
  editing the flag over an existing session. If the ROM is a GSI without
  Magisk, keep USB adb and add the SSH daemon to the system image instead;
  then the toggle as a normal init service reading a flag file.
- **Initramfs:** the init script starts `sshd` only if the flag file is
  present in the initramfs or on a mounted partition. No UI exists, so the
  same flag-file rule applies; the flag must be reachable without booting
  Android (for example on a small unencrypted partition or in the boot
  ramdisk).
- **How it stays shut in all cases:** no daemon runs by default; key-only
  auth; non-default port; optional single-client allowlist; the flag file is
  the single on/off switch; removing the flag and rebooting leaves no
  listener. Keep the model API key and the shell login separate: the API key
  only protects the chat API, not the phone.

---

## 6. Speed to a first useful version, and what to cut

### 6.1 Estimate

On option a, with the phone free from the current test run:

- **Day 1 - boot to server.** Write
  `/data/adb/service.d/91-motoqwen-boot.sh`: wait for `sys.boot_completed=1`,
  wait for Wi-Fi (or start the hotspot), set `oom_score_adj=-1000`, start
  `llama-server-pager` with the measured settings and the app's API key,
  restart on exit, log everything. Test 3 cold reboots: server answers on the
  LAN, no LMK kills, temperature stable. (About 1 day.)
- **Day 2 - chat page.** Tiny static HTML + proxy on a second port. Test from
  the laptop over the phone hotspot with Wi-Fi and internet off. (About 1
  day.)
- **Day 3 - agent access + notes.** Flag-file SSH start/stop, one reboot with
  flag off to prove no listener, one with flag on, short runbook. (Half a
  day.)

**v1 end state:** power on, wait about 40 s plus server start, laptop joins
the phone hotspot, opens the page, chats. No flash, no ROM change.

### 6.2 What to cut from v1

- No initramfs and no custom ROM/GSI; no launcher or Google removal beyond
  what the existing debloat plan already did.
- No Bluetooth tethering (fallback only).
- No token streaming, chat history, multi-session queue, or model picker.
- No app changes; the app stays as a maintenance/debug UI over adb.
- No hotspot auto-start requirement for the very first test: if
  `cmd wifi start-softap` is not reliable at boot, test with the laptop
  sharing its hotspot or with the hotspot toggled once, then automate.
- No NPU/GPU work, no new pager patches, no custom boot logo/animation.
- No remote SSH in the first demo: add it after the boot-to-chat loop is
  stable, and leave it off.

---

## 7. Recommendation

**v1: Option a.** Keep the current cleaned Android 16 + Magisk build. Add a
Magisk boot script that starts `llama-server-pager` and a tiny one-page chat
proxy, keeps the screen off, and connects over the phone's hotspot or a saved
Wi-Fi. This uses only pieces already proven on this phone and can be removed
by deleting files and rebooting. Built in `tools/boot-ai/` (proxy, boot
script, agent door, tests, and install/recovery steps); the phone hotspot is
the chosen v1 connection.

**Status after the real phone test (2026-12-23):** the boot script was
installed at `/data/adb/service.d/91-boot-ai.sh` (99-tuning.sh kept) and the
phone was rebooted with no screen. Results: `cmd wifi start-softap` works from
the root boot script (`rc=0`, interface `wlan2`), model and proxy came up,
reboot to serving was about 53 s, `started.log` had `model_alive=1
proxy_alive=1 agent_alive=0`, and the Windows laptop joined the hotspot and got
a real streamed reply from Qwen4 at 6.05 tok/s (`MemAvailable` about 1.0 GiB
after the reply, no LMK kill). The hotspot subnet changes per start, so use
the laptop's default gateway as the phone IP. Details:
`tools/boot-ai/README.md` section 2.1 and `tools/boot-ai/proof/phone-run.txt`.

**Three repeat cold reboots (2026-12-23):** all three passed over USB adb.
`adb reboot` -> `/api/status=ready` took 54 s, 55 s, 55 s; the hotspot came up
each time (`cmd wifi start-softap` rc=0); the laptop read a different gateway
each boot (10.224.172.13, 10.168.246.219, 10.95.63.115) and got a real 63-char
reply; `MemAvailable` after the reply was 944,764 / 938,288 / 833,820 KiB; LMK
kills 0 each time; gen 6.84 / 6.15 / 5.90 t/s. `--reasoning off
--no-reasoning-preserve` is passed, so reasoning is fully off and the old
warning is gone. Full table: `tools/boot-ai/README.md` section 2.2 and
`tools/boot-ai/proof/reboots.txt`.

**Memory test and trimmed default (2026-12-23):** two real page turns (~4.56k
then ~9.1k tokens of context) showed the old 2500 MiB pager / hot 32 / idx_hot
16 config left only 648,188 KiB after 4k and 425,408 KiB after 8k `MemAvailable`
(swap used 1.04 then 1.27 GiB, 0 LMK kills). The trimmed config (pager 2000
MiB, hot 16, idx_hot 8) left 851,748 KiB after 4k and 681,092 KiB after 8k
(swap 783 then 951 MiB, 0 LMK kills). The trimmed config is the new default.
The safe tested chat is ~9.1k tokens; **16k is out as a safe default**
(`MemAvailable` would be much lower). `LLAMA_CTX` is now 12288. Details:
`tools/boot-ai/README.md` section 2.3 and `proof/memory-watchdog-failsafe.txt`.

**Watchdog:** the boot script now checks the model pid every 30 s and restarts
it if gone, max 3 restarts in an hour, with every restart logged. Real test:
three `kill -9` restarts succeeded (new pid, `/api/status` ready), the 4th was
stopped by the limit with a log line and no spin.

**Fail-safe tested for real (2026-12-23):** with `LLAMA_MODEL` pointed at a
missing file and a reboot over USB, the model logged `SKIP, model file
missing`, but the proxy (`/healthz` ok, `/api/status` loading, page 9188 bytes),
hotspot (`wlan2` 10.141.248.48), adb TCP 5555 and USB adb all came up. The
watchdog tried 3 times, logged each `SKIP` with the reason, then hit its limit.
The saved config was restored over USB adb and rebooted: serving ready in 55 s,
`n_ctx_slot=12288`, and the laptop got a real reply over the hotspot. Rollback:
push the saved good config to `/data/local/tmp/restore-cfg.tmp`, `su -c` copy
it over `/data/local/tmp/boot-ai/config.sh`, `chmod 644`, `adb reboot`.

**Final config repeat reboots (2026-12-23):** two clean cold reboots on
12288 / 2000 MiB pager / hot 16 / idx 8, each with a short real page chat over
the hotspot. Both: `sys.boot_completed` 36 s, serving ready 54 s and 55 s,
hotspot up, first token at 0:04 from the page, 63-char reply in 8 s wall
(server 6.6 s: 38 prompt tokens ~10.5 t/s, 19 reply tokens ~6 t/s), 0 LMK
kills, `MemAvailable` after reply 1,335,920 / 1,271,356 KiB, hotspot IPs
10.137.145.68 and 10.140.214.119 (each read as the laptop gateway). Watchdog
started on both. Details: `tools/boot-ai/README.md` section 2.6 and
`proof/final-reboots.txt`.

**Page states (never looks dead):** while a request runs the page shows a live
spinner, elapsed time, and phase. It sends `return_progress: true` to
llama-server and reads the `prompt_progress` stream data, so a long prompt
shows `Reading prompt… 13 / 38 tokens (34%) · 0:01 · 9.7 tok/s` (and
`X / Y` climbs during a 4.5k prompt), then switches to `Writing reply… 0:04
(first token at 0:04) · 15 chars`, and after the end shows `Reply done in
0:06 · first token at 0:04`. Without progress data it still shows `Reading
prompt… 0:42 · waiting for the first token`. It stays one inline file, no new
page files, no internet.

**What to expect:** boot to serving 54-55 s; short prompt ~4 s to first token
and ~8 s wall; long prompt (~4.5k tokens) about 5.5-7 minutes to first token
(final page run: 4,559 tokens, first token at 5:44, 345 s total, progress
13 -> 2,061 at 2:21 -> 4,043 at 5:01 -> 4,555 at 5:44, then `Writing reply…`);
safe context about 9.1k tokens with ~0.65 GiB free at the end; default
`LLAMA_CTX=12288`; 16k is out; generation about 6 tok/s.

**Hotspot idle shutdown fixed in the stored SoftApConfiguration (2026-12-23):**
the exact logcat line is `SoftApManager[wlan2]: Timeout message received.
Stopping soft AP.` The timer is the SoftApManager idle timeout: it is set from
`SoftApConfiguration.AutoShutdownEnabled` and the default timeout resource
`config_wifiFrameworkSoftApShutDownTimeoutMilliseconds = 600000` (10 min). It
is not a battery, thermal or data-saver rule: `rescheduleTimeoutMessageIfNeeded
wlan2, timeoutEnabled=true, isPlugged=false, clientNumber=0`, then `Timeout
message scheduled, on wlan2, delay = 600000`. The old `settings global
soft_ap_timeout_enabled 0` is not read for this path. `cmd wifi start-softap`
builds a config with `AutoShutdownEnabled=true` and has no flag for it. The
framework's stored config (`/data/misc/apexdata/com.android.wifi/WifiConfigStoreSoftAp.xml`)
was SSID `FBI Surveillance Van`, dual-band WPA3 (Band 3, SecurityType 2), so
Tethering's update with the stored config was rejected as restart-only
(`Ignore the config ... update since it requires restart`). Fix: edit the
stored config to `rtwo-ai` / `rtwo-qwen4-ai`, WPA2 (SecurityType 1), 2.4 GHz
(Band 1), `AutoShutdownEnabled=false`, and reload it without a graceful
shutdown writeback (write the file, then `kill -9 $(pidof system_server)`).
After that logcat shows `Configuration changed to ... AutoShutdownEnabled =
false ... rescheduleTimeoutMessageIfNeeded wlan2, timeoutEnabled=false ...
Timeout message canceled on wlan2` and `SoftApInfo ...
mIdleShutdownTimeoutMillis=0`. Test with no client joined: wlan2 stayed UP for
22 minutes (samples every 30 s, 18:40:27-19:02:27), 0 DOWN samples. The 60 s
hotspot watchdog stays in the boot script as a backup. Details:
`tools/boot-ai/README.md` section 2.8, `proof/hotspot-fix.txt`, and the
earlier watchdog test in `proof/hotspot-watchdog.txt`.

**Agent SSH door tested on and off (2026-12-23):** with the same hook
(md5 e3f99753dece77e1e3cac45bd86aff4a, 52 stub checks pass) and
dropbear-aarch64-linux-android from `ribbons/android-dropbear` release
DROPBEAR_2026.95: `AGENT_SSH=1` + flag + reboot at 04:38:26 started Dropbear
pid 6966 on port 2222 at 04:39:15 (`agent_alive=1`); the script bind-mounted a
root entry on `/system/etc/passwd` (the image's passwd was empty) and staged
`authorized_keys` in `/debug_ramdisk/rtwo-agent` for `-D` (Dropbear rejects
`/data`, owned `system:system 771`). SSH over USB adb forward with the ed25519
key returned `uid=0(root) gid=0(root) context=u:r:magisk:s0` and
`motorola edge plus 2023`, exit 0. Then `AGENT_SSH=0` (flag still present) and
reboot at 04:39:47: boot finished 04:40:37, `boot.log` says `agent-ssh: off
(AGENT_SSH=0)`, `agent_alive=0`, `pidof dropbear` empty, no listener on 2222,
SSH failed (exit 255); the flag was then removed. Final state: `AGENT_SSH=0`,
flag absent, `/healthz` ok, `/api/status` ready, hotspot `wlan2` up
`10.38.191.201/24`, door shut. Exact on/off steps: `tools/boot-ai/README.md`
section 4; proof: `proof/agent-door.txt`.

**Main risk:** memory and laptop Wi-Fi timing. The model needs most of free
RAM, and `MemAvailable` after a long chat reply is now about 0.65 GiB at 9k
tokens. Keep `oom_score_adj=-1000`, keep `LLAMA_CTX=12288` (16k out), and watch
`MemAvailable` and thermal. On the laptop, wait for `State connected` + SSID
and 5-6 s (or `ipconfig /renew`) before reading the default gateway; Windows
can show the old gateway from a past boot for a few seconds. A stale gateway
was seen on reboot 3 and once in the fail-safe test; a clean join fixed it.

**Laptop connection (verified):** the laptop joins the phone's Wi-Fi hotspot
`rtwo-ai` (password `rtwo-qwen4-ai`), finds the phone's address as its own
default gateway on that interface (it was `10.187.184.8`, then
`10.132.123.31` after a reboot), and opens `http://<phone-ip>:8000/`. No
internet is needed; the page and proxy are local. `adb connect <phone-ip>:5555`
also worked over the hotspot with the already-authorized PC key.

## 8. Hardware way in with no screen (and how to get back)

If the phone stops answering adb and Wi-Fi, use the buttons and USB:

1. **Reach the bootloader:** hold **Vol Down + Power** until the phone vibrates
   (about 5-10 s from off; on a live phone hold both through a forced reboot).
   The bootloader shows up on USB as `22b8:2e80` and answers `fastboot devices`
   (serial `ZY22JH55BV fastboot`). A plain `adb reboot bootloader` from a running
   Android also works when adb is still alive.
2. **Check the fastboot link:** `fastboot devices` and `fastboot getvar product`
   (expect `rtwo`). Read the USB notes in `AGENTS.md` first: the bootloader USB
   link can be flaky; if `fastboot devices` shows `????????????`, reboot to the
   bootloader again before blaming the cable or driver.
3. **Back to Android without wiping:** run `fastboot reboot`. That boots the
   current slot (`_b`) normally and does not touch `/data`. Do **not** run
   `fastboot oem lock`, `fastboot erase userdata`, `fastboot -w`, or any
   `flash`/`erase` command. Do **not** change the slot.
4. **If `fastboot reboot` does not get to Android:** hold Power alone for about
   10 s to force a power-off, then power on normally. If fastboot cannot
   reboot, `fastboot reboot fastboot` enters fastbootd (check
   `fastboot getvar is-userspace` shows `yes`) and `fastboot reboot` from there
   also returns to Android.
5. **After Android boots:** run `sh tools/phone-reconnect.sh` (or
   `tools/phone-reconnect.ps1` on Windows) to find the phone over USB, LAN
   `192.168.1.147:5555`, or hotspot `10.21.243.215:5555` and turn wireless adb
   (`adb tcpip 5555`) back on. The script prints the path that worked and the
   battery level.

On Fedora the same steps work: `fastboot reboot` from the bootloader returns to
Android with no wipe; see the Fedora facts in `AGENTS.md`.

### 8.1 Battery monitor

`tools/phone-battery.sh` starts and stops a small sampler for charger swaps and
power tests. Each 15 s it finds the phone (USB, LAN `192.168.1.147:5555`, or
hotspot `10.21.243.215:5555`) and appends one line to `bench/phone-battery.log`:

    timestamp, level, status, voltage_now, current_now

- Start detached: `sh tools/phone-battery.sh start` (uses `nohup`, PID in
  `bench/phone-battery.pid`).
- Check: `sh tools/phone-battery.sh status`.
- Stop: `sh tools/phone-battery.sh stop`.
- The values come from `/sys/class/power_supply/battery/` (`capacity`, `status`,
  `voltage_now`, `current_now`), with `dumpsys battery` as a fallback. A line
  with `no-device` means the phone did not answer at that sample.

To see which charger is feeding the phone, read
`/sys/class/power_supply/usb/online`, `/sys/class/power_supply/wireless/online`,
and `dumpsys battery` (`USB powered`, `Wireless powered`, `AC powered`). Only
one source is reported as powered at a time; `battery/status` is `Charging`
when any source is charging it.

**The one decision that is Yoav's:** whether the phone should be the Wi-Fi
hotspot (portable, laptop joins the phone, hotspot must start at boot) or the
laptop/another device should share its hotspot (fixed lab address, laptop must
stay on). This choice sets the boot script's network path and how the laptop
finds the phone.

## 9. Step 38 phone rebuild gate and speed (2026-12-25)

Rebuilt the phone ARM binary from repo HEAD `5dfebc1` with the 16k maxseq
build (`bench/build_maxseq.sh 16384 16k.s38` on the Fedora host, NDK r27c):

| Binary on phone | sha256 |
|---|---|
| old default `/data/local/tmp/qwen4chat/bin/qwen4_stack_16k` | `376f74a78e44597c38e86aa5c2fcd49d034e5e162be17eaed561617b6a30d0ae` |
| new candidate `/data/local/tmp/qwen4chat/bin/qwen4_stack_16k.s38` | `eed25d0e707a93330785f7da7a4ede0f9dc0d3a699e48a08fec202d86b6941e1` |

**Gate rule.** The gate is phone against phone, not phone against host AVX2:
ARM NEON and x86 AVX2 sum floats in different orders, so their float results
are not equal. Commands used `Q4_THREADS=4 Q4_ACCEL=off Q4_PREFILL_BATCH=1024
Q4_PROFILE=0 Q4_PPL=1 Q4_KV=<kv>`, both model shards, and the existing 4k PPL
text on the phone (same window and scorer as the host check). Results:

| Gate | Old phone binary | New binary | Result |
|---|---:|---:|---|
| 256 tokens, `Q4_KV=q8_0`, sum_nll | `709.078517617741` | `709.078517617741` | exact match |
| 1,024 tokens, `Q4_KV=q8_0`, sum_nll | `2276.76471166766` | `2276.76471166766` | exact match |
| 4,000-token PPL, `Q4_KV=q8_0`, 16k maxseq | PPL `7.24546348379984`, sum_nll `7921.50218658279` | PPL `7.24546348379984`, sum_nll `7921.50218658279` | exact match |
| 256 tokens, `f32c` | - | sum_nll `706.847684673805` | reference |
| 256 tokens, `turbo4` | - | sum_nll `704.516921082067` | see below |
| 1,024 tokens, `f32c` | - | sum_nll `2276.44906006836` | reference |
| 1,024 tokens, `turbo4` | - | sum_nll `2273.7934214598` | see below |

**Turbo4 verdict: not accepted.** At 1,024 tokens, phone `q8_0` is `+0.31565`
above phone `f32c`, while phone `turbo4` is `-2.65564` below it: 8.4x larger
gap and opposite sign. For comparison, host `turbo4` is `+8.03517` above host
`f32c` and host `q8_0` is `+5.32864` above it (1.5x, same sign). At 256 tokens
phone `q8_0` is `+2.23083` above `f32c` and `turbo4` is `-2.33076` below it.
The turbo4 NEON path is treated as suspect/wrong and was not fixed in this
task. `q8_0` stays the KV default (the `start.sh` rule already chooses `q8_0`
up to 64k context; at 16k the server uses `q8_0`).

**Phone speed, 3 cooled rounds, medians.** Phone was stopped between rounds;
server defaults were `LLAMA_CTX=16384 Q4_ACCEL=gpu Q4_GPU_TB=4 Q4_GPU_LWS=64
Q4_PREFILL_BATCH=1024 Q4_KV=q8_0`. `Q4_NO_PREFIX=1` was set for fresh fixed
prompts; cooling waited for the hottest CPU/GPU sensor <= 41.5 C and front/back
skin <= 33 C (some always-on CPU sensors idle near 40 C; charging PMIC sensors
stay warmer and were not the stop condition). Fixed prompts used the same chat
template and exact 256/1,024 prompt tokens, 24 reply tokens; rates are prompt
tokens / prefill time and reply tokens after the first / decode time.

| Workload | Old phone binary | New binary | New vs old |
|---|---:|---:|---:|
| 256-token prefill time / rate | 50.70 s / 5.050 tok/s | 50.69 s / 5.051 tok/s | same |
| 256-token decode time / rate | 9.23 s / 2.492 tok/s | 10.09 s / 2.279 tok/s | slower |
| 1,024-token prefill time / rate | 144.25 s / 7.099 tok/s | 137.87 s / 7.427 tok/s | -4.4% time |
| 1,024-token decode time / rate | 11.44 s / 2.010 tok/s | 10.61 s / 2.168 tok/s | faster |
| 8-turn agent session total, median | 273.43 s | 274.58 s | +1.15 s |
| session prefill / decode, median | 176.90 s / 93.90 s | 174.36 s / 97.34 s | -2.54 s / +3.44 s |

Session rounds (8 turns, 24 max reply tokens, `LLAMA_CTX=16384`, `Q4_KV=q8_0`):
old `273.43`, `277.13`, `271.51` s; new `272.97`, `274.58`, `274.71` s. Both
beat the historical `286.27 s` baseline (old by 12.84 s, new by 11.69 s).
`simpleperf` cycles/token was not measured (skipped to avoid another model
round).

**Default decision.** The new binary did not beat the old binary's session
median (274.58 s vs 273.43 s; +1.15 s, +0.42%), although its 1,024-token
prefill and session prefill were faster. Under the rule "install only if the
session median beats the old binary and no gate regressed", the new binary is
not installed as default. `start.sh` is unchanged and still chooses
`/data/local/tmp/qwen4chat/bin/qwen4_stack_16k` (sha256 `376f74a7...`) for
`LLAMA_CTX<=16384`; the new binary stays on the phone as
`qwen4_stack_16k.s38` (sha256 `eed25d0e...`). The old default server was
restarted on :8090 with `LLAMA_CTX=16384` and `q8_0` KV; a real `/chat` request
(`What is 2+2? Answer in one short sentence.`) returned `2 + 2 = 4.` (8 reply
tokens, prompt 37 tokens, 20.47 s wall).

**Next host/kernel job (not fixed here):** the NEON turbo4 path sits 2.66 below
`f32c` at 1,024 while `q8_0` sits 0.32 above, and host turbo4 sits 8.04 above,
so the NEON WHT or the sign table order on ARM is probably wrong. Do not fix it
in this task and do not touch host code; keep `q8_0` as the KV default.

## 10. Step 39 turbo4 ARM investigation (2026-12-26)

No turbo4 NEON code defect was found, and `blood/src/q4_kv.c` was not changed.
Host turbo4 numbers did not move. The phone gate still fails: at 1,024 tokens
phone `turbo4` is still `2273.7934214598` against `f32c` `2276.44906006836`
(`-2.65564`), while `q8_0` is `2276.76471166766` (`+0.31565`). The 4k PPL and
speed runs were not done because the gate did not pass.

Checks and results:

- Fresh phone rebuild from local HEAD was byte-identical to `.s38` (sha256
  `eed25d0e...`), so the deployed binary is not stale.
- Fixed-block test `blood/tests/q4_turbo4_block_test.c` (7 seeded blocks:
  random, 100x, 0.001x, int8 edge, sparse, alternating, zero) was run on x86
  gcc and ARM NDK clang. Packed and scalar checksums match exactly on every
  block (`0x0bf80efa`, `0x35cd3307`, `0xd371f2f8`, `0x4797f17d`, `0x09eaba2a`,
  `0x95b87c27`, `0x4d7705c5`); ARM NEON dequant is bit-exact with ARM scalar
  (`maxabs=0x0p+0`, `neon_equal=1`).
- `blood/tests/q4_kv_test.c` on ARM matches the host metrics exactly
  (`turbo4 real rel_l2=0.095286 max_abs=0.096979`, `dot vs scalar 0.00000000`).
- Synthetic attention test `blood/tests/q4_turbo4_attn_test.c` on ARM differs
  from scalar only by FMA rounding (`maxabs=0x1.bp-23`, about `2e-7`). The
  host-vs-ARM scalar checksum also differs only from FMA contraction in scalar
  C; first/last values are identical.
- On the phone with `Q4_KV_VERIFY=1`, turbo4 prefill scalar-vs-NEON `maxabs` is
  `1.8e-6..3.9e-6` (f32c `1.9e-6..5.4e-6`). Turbo4 PPL stayed
  `704.516921082067`.
- A diagnostic build with all NEON attention dispatch disabled (scalar C
  fallback) gave phone 256-token `turbo4` `704.1103512338385` and `f32c`
  `707.9042712380291`: the scalar phone path is also below `f32c`. So the
  sign flip is not in the NEON turbo4 WHT, dequant or dot path.

Note that host and phone `q8_0` are not equal (`709.078517617741` vs
`708.2539109266949` at 256; `2276.76471166766` vs `2275.5808135425455` at
1,024): the remaining host-vs-phone gap comes from upstream non-KV SIMD/FMA
rounding, not from `q4_kv.c`. `q8_0` stays the default; `start.sh` was not
changed; the old default server was restarted on :8090 with `LLAMA_CTX=16384`.
Added `blood/tests/q4_turbo4_block_test.c`, `blood/tests/q4_turbo4_attn_test.c`
and `blood/tests/run-kv-tests.sh`.

## 11. Step 40 revised turbo4 gate, 4k PPL, speed and RAM (2026-12-26)

**Gate rule replaced.** The old "turbo4 must sit above f32c, near 1.5x the q8_0
gap" rule is dropped. It compared a small NLL sign gap against cross-platform
x86/ARM float noise; Step 39 proved the turbo4 block math is bit-exact, NEON
attention differs only by FMA rounding, and the scalar phone path is also below
`f32c`. The new gate is phone-against-phone only: 4k PPL with turbo4 must be
within **+2% of f32c** on the same window/scorer, and the scored tokens must be
sane. Nothing else compares across x86 and ARM.

**4k PPL at 16k maxseq** (`Q4_THREADS=4 Q4_ACCEL=off Q4_PREFILL_BATCH=1024
Q4_PROFILE=0 Q4_PPL=1`, binary `qwen4_stack_16k.s38`, existing 4k text and
scorer; f32c/turbo4 run in Step 40, q8_0 is the Step 38 `.s38` run on the same
setup). Logs: `bench/s40_phone/f32c_4k.log`, `turbo4_4k.log`, `q8_0_4k.log`.

| KV | count | sum_nll | PPL | vs f32c |
|---|---:|---:|---:|---:|
| f32c | 4000 | 7935.142867938439 | 7.270213926090 | 0.0000% |
| q8_0 | 4000 | 7921.502186582790 | 7.245463483800 | -0.3404% |
| turbo4 | 4000 | 7913.224660478011 | 7.230485358591 | -0.5465% |

Scored tokens are sane: four chunks of 1024/1024/1024/928 tokens, all with
finite decreasing NLL from 9.24 to 5.69 (f32c), 9.21 to 5.62 (turbo4) and 9.24
to 5.64 (q8_0). **Turbo4 verdict: PASS** (-0.55% vs f32c, inside +2%).

**Speed at 1,024 tokens** (`.s38`, 16k context, `Q4_NO_PREFIX=1`, fixed
1,024-token prompt, 24 reply tokens; two rounds, alternating order;
`bench/s40_phone/speed.log`):

| Round / KV | prefill ms | prefill tok/s | decode ms | decode tok/s |
|---|---:|---:|---:|---:|
| r1 q8_0 | 147730.1 | 6.932 | 11659.5 | 1.973 |
| r1 turbo4 | 146943.5 | 6.969 | 12293.6 | 1.871 |
| r2 turbo4 | 148687.3 | 6.887 | 12162.6 | 1.891 |
| r2 q8_0 | 161966.7 | 6.322 | 15037.4 | 1.530 |

Round 1 is the clean pair (q8_0 first, turbo4 second, same thermal state):
turbo4 prefill is the same within 0.5% (6.969 vs 6.932 tok/s) and turbo4 decode
is about 5% slower (1.871 vs 1.973 tok/s). Round 2 ran q8_0 last after three
heavy runs and was thermally slower; turbo4's own two rounds are consistent
(146.9/148.7 s prefill, 1.871/1.891 tok/s decode).

**RAM at 32k and 64k context** (measured on the phone, not arithmetic):

| Context | KV | Full-touch KV RSS (measured) | Chat server min MemAvailable | Chat server peak RSS |
|---:|---|---:|---:|---:|
| 32k | turbo4 | 252.6 MiB (258,660 KiB) | 2076 MiB | 3062 MiB |
| 32k | q8_0 | 340.0 MiB (348,124 KiB) | 1807 MiB | 3006 MiB |
| 64k | turbo4 | 505.0 MiB (517,152 KiB) | 2097 MiB | 2952 MiB |
| 64k | q8_0 | 679.9 MiB (696,264 KiB) | 2040 MiB | 2930 MiB |

Full-touch KV RSS is from `/data/local/tmp/s40_kv_rss` (`bench/s40_kv_rss.c`):
it calls `q4_kv_cache_init(10, MAXSEQ)`, touches every 4 KiB page in all K/V
slot buffers, and reads `VmRSS` from `/proc/self/status`. This is the real
committed KV footprint: turbo4 saves **87.4 MiB at 32k** and **174.9 MiB at
64k** against q8_0. The chat-server columns are the bash probe
(`bench/s40_phone_mem.sh`, 32k/64k binaries `qwen4_stack_s40_32k/64k`, 228-token
prompt, GPU accel) where `calloc` KV pages are lazy, so those MemAvailable/RSS
numbers mostly reflect model/GPU working memory, not the full KV size.

**Real 64k chat turn, turbo4 vs q8_0** (`qwen4_stack_s40_64k`,
`LLAMA_CTX=65536`, same prompt and chat template, `max_tokens=128`; logs
`bench/s40_phone/chat64_turbo4.json` and `chat64_q8_0.json`): both answers are
coherent and near-identical in content. Turbo4 (64 tokens): "The sky is blue
because sunlight is scattered by tiny particles in the atmosphere, a phenomenon
known as Rayleigh scattering. Blue light has a shorter wavelength ... scatters
much more easily ... reaches our eyes from every part of the sky." q8_0 (118
tokens): same Rayleigh-scattering explanation, with an extra note that violet
scatters more but our eyes are less sensitive to it. **Turbo4 accepted for
long context.**

`start.sh` was left unchanged; `q8_0` remains the default, and the old default
binary `qwen4_stack_16k` was restarted on :8090 with `LLAMA_CTX=16384` and
`q8_0` (reply `2 + 2 = 4.`). No upstream non-KV float work was done in this
step.

## 12. Step 41 128k turbo4, long docs prompt and decode-cost cause (2026-12-26)

Built `qwen4_stack_s40_128k` (MAXSEQ 131072) plus 96k/80k fallbacks from the
same source (no engine changes) and pushed them to the phone as
`/data/local/tmp/q4_128k_s40`, `q4_96k_s40`, `q4_80k_s40`.

**128k allocation and short real chat turn** (`Q4_ACCEL=gpu` defaults, 228-token
chat prompt, 16-token reply; logs `bench/s40_phone/mem_128k_*.log` and
`kv_rss_128k.log`):

| KV | maxseq seen | full-touch KV RSS | min MemAvailable | peak RSS | reply |
|---|---:|---:|---:|---:|---|
| turbo4 | 131072 | 1,010.0 MiB (1,034,292 KiB) | 2081 MiB | 2954 MiB | coherent |
| q8_0 | 131072 | 1,360.1 MiB (1,392,760 KiB) | 1904 MiB | 3012 MiB | coherent |

q8_0 at 128k also fits for a short turn on this phone, but uses 350 MiB more KV
and leaves less MemAvailable. Both servers reached `SERVE ready maxseq=131072`
and returned a real reply.

**Real docs prompt at 128k with turbo4** (`prompt_4k.json` = first 12,000 bytes
of `docs/*.md`, 4,201 docs tokens + chat template = 4,245 prompt tokens,
`max_tokens=128`; log `bench/s40_phone/long_128k_turbo4.log`):

- prefill: **625,615.8 ms** (10.43 min), **6.785 tok/s**; first token at
  626,650.8 ms
- decode: total 718,765.6 ms, decode phase 92,114.8 ms for 112 new tokens,
  **1.216 tok/s**
- during the turn: min MemAvailable **1496 MiB**, peak RSS **3276 MiB**
- reply: coherent and on topic - identifies the docs as performance tuning and
  optimization of the local LLM inference stack ("Blood" engine, Qwen4 on
  Android), covering agent serving/KV cache, benchmarks, and memory
  optimization including `q4_0` KV for 128k context.

**100k-token prompt not completed.** A 109k-token docs prompt was tokenized
(108,962 tokens, 284,741 bytes JSON); it was not run to completion because
phone prefill attention grows with prefix length. Measured chunks: 4k PPL
chunk times rose from 157.6 s at start 0 to 204.3 s at start 2048, and the
4,245-token docs turn took 625.6 s; extrapolating that growth to 109k tokens
projects roughly a day of continuous prefill. The largest context that serves
a real turn is **128k with turbo4** (tested with 228-token and 4,245-token
docs prompts); largest long docs prompt tested is 4,245 tokens. Step-down
contexts 96k/80k were not needed because 128k did not fail. This is a prefill
compute limit, not a memory or allocation failure.

**Decode 5% loss cause (host, same shapes).** `bench/s40_decode_bench.c`
(x86 gcc -O3, `bench/s40_phone/host_decode_bench.log`):

| Component / shape | turbo4 | q8_0 |
|---|---:|---:|
| unpack 256 values (ns) | 427.6 | 23.5 (extra 404.2) |
| axpy 256 values (ns) | 460.0 | 28.0 |
| attention row, npos=1024 (ms) | 2.391 | 1.664 (+43.7%) |

Per 128-value block: WHT **160.2 ns**, centroid lookup 29.5 ns, both sign-table
passes 15.4 ns, norm+s1 7.3 ns. The 7-stage WHT is about **75%** of turbo4
dequant cost; centroid lookup is ~14%; the sign tables are only ~7% of dequant
cost. The 5% phone decode loss is the turbo4 V dequant/WHT in the attention
decode path, not the sign tables. No engine code was changed: a bit-exact
faster WHT needs a fused/register-level NEON rewrite, which is real work, not
an easy win. The code is left alone.

Verdict: **128k turbo4 is accepted**; largest working context **128k**; turbo4
needs `/data/local/tmp/q4_128k_s40` (build `qwen4_stack_s40_128k`) for 128k,
`q4_64k_s40` for 64k, `q4_32k_s40` for 32k. `start.sh` is unchanged; the old
default `qwen4_stack_16k` is running again on :8090 with `LLAMA_CTX=16384` and
`q8_0`. The 109k-token long prompt is parked as not run; it would take about a
day of phone prefill and is not worth testing after the measured 4k scaling.

## 13. Step 42 persistent KV cache (2026-12-26)

**What already existed.** `serve_loop` in `blood/src/qwen4_stack.blood` keeps an
in-memory prefix cache only: `cached_ids` (prompt plus reply tokens),
`cached_kv_n` (valid KV positions) and `cache_valid`. In one server process a
new prompt that starts with at least `cached_kv_n` cached tokens and is longer
reuses the KV and recurrent state and prefills only the suffix; the log line is
`serve_prefix: cached=$cached_kv_n lcp=$lcp reuse=$reuse start=$prefill_start np=$np`.
`Q4_NO_PREFIX=1` disables that reuse. Killing or restarting the server spawns
a fresh Blood child with a zeroed KV cache, so a restart prefills the whole
prompt again. Nothing wrote KV state to disk.

**What was built.** Persistent cache support was added in
`blood/src/q4_kv.c`, `blood/src/qwen4_stack.blood` and `blood/package.blood`.
Two environment variables control it (passed through `start.sh`, which was not
changed):

- `Q4_KV_LOAD=/data/local/tmp/qwen4chat/kv/<name>.kv`: at child startup load
  the cache before serving. The normal `serve_prefix` logic then sees the
  loaded token IDs and reuses the loaded prefix (including the exact case
  where the new prompt equals the cached prefix, with zero prefill).
- `Q4_KV_SAVE=/data/local/tmp/qwen4chat/kv/<name>.kv`: after each chat turn
  write the state to that path through a `.tmp` file and rename.
- `Q4_DUMP_LOGITS=<path>` (diagnostic): dump the `nv=248320` next-token logits
  as f32 after the turn's prefill, to compare runs byte for byte.

Cache file format (little-endian, 128-byte header): magic `QW4KVC01`, version,
model hash, KV-settings hash, `n_tokens`, `maxseq`, `nslots`, `nv`, recurrent
`states` / `conv` / `ple` lengths, KV payload size, header size; then
`ids[n_tokens]` (u64), the raw packed KV bytes in the engine's current format
for each slot, K and V, both KV heads, positions `0..n_tokens-1`, then the
next-token logits (f32), recurrent `states` (f32), `conv_hist` (f32) and
`ple_hist` (f32). The packed KV bytes are copied unchanged, so turbo4 stays
K q8_0 + V turbo4 and q8_0 stays q8_0; no dequantize/re-quantize happens on
save or load. `model_hash` is FNV-1a 64 over the two GGUF shard sizes and the
first 1 MiB of each shard. The settings hash covers the `Q4_KV` name, `maxseq`,
`nslots`, and each slot's K/V format and vector bytes. On any mismatch the
loader prints `kv_load: REFUSED path=... reason=model_mismatch`,
`reason=kv_settings_mismatch`, `reason=shape_mismatch`, `reason=bad_header` or
`reason=short_read` and the child exits 1 instead of loading. Example refusal:
a cache saved with `Q4_KV=turbo4` loaded with `Q4_KV=q8_0` gave
`reason=kv_settings_mismatch file=ae604c50c8f2b59b current=757a64364b092301`.

New binary: `/data/local/tmp/q4_64k_s40cache` (build
`qwen4_stack_64k_s40cache`, MAXSEQ 65536). It was built from the same source
as `q4_64k_s40` plus the cache support. `start.sh` and the default 16k binary
are unchanged. Cache support works for the packed KV formats; the measured gate
below uses turbo4 on the 64k build, which is the format for contexts above
32k.

**Smoke gate (37-token prompt, 64k build, turbo4, max_tokens=1).**
No-cache save run: prefill 14,620.3 ms, first token 14,665.9 ms, reply `2`;
`kv_save: ok ... tokens=37 bytes=67451256 model_hash=abbc233b93a56fed
cfg_hash=ae604c50c8f2b59b`. Fresh-process restore: `kv_restore: ok ... tokens=37
ms=28`; same prompt request returned reply `2` with `first_token_ms=45.9` and
`prefill_ms=16.3`. `Q4_DUMP_LOGITS` files before and after restore were
byte-identical (sha256
`ecd00e43ff2143d654402926265c1923ac24110450537baff966bbd25c874848`,
`cmp` exit 0). This was bit-exact on the smoke prompt; logits matched exactly.

**32k-token prompt cache build and restore gate.** `bench/s42/prompt_32k.json`
contains the first 83,320 bytes of `docs/*.md` plus the chat template and a
question; the phone tokenizer counted 32,725 docs tokens and the engine
reported `np=32768`. The build ran on the 64k turbo4 cache binary with
`Q4_THREADS=8`, `Q4_FULL_BATCH=8` and
`Q4_KV_SAVE=/data/local/tmp/qwen4chat/kv/docs32.kv`, `max_tokens=1`. Phone log:

- prefill time **8,194,202.8 ms** (2 h 16 min 34.2 s, 3.999 tok/s) for 32,768
  prompt tokens; prompt encoding 7,485.4 ms; first token 8,201,688.2 ms
  (2 h 16 min 41.7 s); total 8,201,688.9 ms; reply token ` thinking`
- `kv_save: ok ... tokens=32768 bytes=332179584
  model_hash=abbc233b93a56fed cfg_hash=ae604c50c8f2b59b`; save took 951 ms
- cache file `/data/local/tmp/qwen4chat/kv/docs32.kv` is **332,179,584 bytes
  (316.8 MiB)** = 252.6 MiB of used 32k turbo4 KV bytes (the 64k capacity
  KV buffer is 505 MiB, but only positions 0..32767 are saved) plus 64.2 MiB
  of recurrent state (60.0 MiB states + 2.81 MiB conv + 0.28 MiB ple), next-token
  logits (0.95 MiB) and token IDs (0.25 MiB).

Fresh-process restore with `Q4_KV_LOAD=/data/local/tmp/qwen4chat/kv/docs32.kv`,
same binary/KV settings and same 32k prompt:

- `kv_load: ok ... tokens=32768 model_hash=abbc233b93a56fed
  cfg_hash=ae604c50c8f2b59b`; `kv_restore: ok ... tokens=32768 ms=479`
- restore time **479 ms** vs **8,194,202.8 ms** build prefill time (about
  17,100x faster); server start to restore log 2 s
- exact same prompt turn: `serve_prefix: cached=32768 lcp=32768 reuse=true
  start=32768 np=32768`, `first_token_ms=11250.5`, of which prompt encoding
  `encode_ms=11228.6` and prefill `prefill_ms=21.9`; reply token ` thinking`
  matched the original build reply ` thinking`
- `Q4_DUMP_LOGITS` before/after restore: both sha256
  `c87e2ba8f7f6e07c420006a0967cad0ae5111fa13196abd45154dcc2e19a3215`, `cmp`
  exit 0 (bit-exact next-token logits)
- practical follow-up turn from the restored 32k prefix (`prompt_32k` + reply
  ` thinking` + follow-up question, 32,796 prompt tokens, `max_tokens=32`):
  `serve_prefix: cached=32768 lcp=32769 reuse=true start=32768 np=32796`;
  `first_token_ms=45210.6` (encode 12,358.5 ms + suffix prefill 32,852.1 ms),
  total 94,551.1 ms for 32 tokens; decode phase 49,340.5 ms for 31 new tokens
  = 0.628 tok/s. Reply (32 tokens): `The 8-turn HTTP agent session total of
  **315.32 s** (prefill 205.10 s,` - on topic and cites a docs benchmark.
  Without a cache this same 32k+suffix prompt would need the measured 32k
  prefill baseline of ~8,194 s plus suffix prefill, so time to first token drops
  from ~2 h 17 min to 45 s.
- refusal checks: loading the smoke turbo4 cache with `Q4_KV=q8_0` gave
  `reason=kv_settings_mismatch`; corrupting one byte of the saved model hash
  gave `reason=model_mismatch file=abbc233b93a56fff current=abbc233b93a56fed`
  and the child exited 1.

This 32k restore gate is bit-exact. The old default `qwen4_stack_16k` q8_0
server was restarted on :8090 with `LLAMA_CTX=16384` after the cache tests;
"What is 2 + 2? Answer in one short sentence." returned `2 + 2 = 4.` (8 tokens,
18,200.7 ms) and the server processes were `qwen4-chat-server` PID 20713 and
`qwen4_stack_16k` PID 20720.

## 14. Step 43 automatic KV cache and cache binaries (2026-12-26)

**Automatic cache in the server.** For a packed KV mode (`Q4_KV` set) the server
now caches without env paths. Before every prefill `serve_loop` asks the C
cache code to find the longest cached token prefix in `Q4_KV_DIR` (default
`kv`, in `start.sh` `$DIR/kv` = `/data/local/tmp/qwen4chat/kv`). Each `.kv`
file is named `<prompt-prefix-hash>.kv`, where the hash is FNV-1a 64 over the
cached token IDs (u64 little-endian); the file is the Step 42 format. The scan
checks version, model hash, KV-settings hash and shape, reads the stored token
IDs and picks the longest stored prefix that is a prefix of the new prompt and
is longer than the in-process prefix. That cache is loaded (log `kv_load: ok ...`
and `kv_restore: ok ... ms=...`) and the existing `serve_prefix` logic reuses
it. If the in-process cache already covers the same or a longer prefix, the disk
file is not reloaded. If nothing matches, the full prompt is prefilled. After
every turn the state is written through `.tmp` and rename to
`<ctx>/kv/<hash>.kv` (log `kv_save: ok path=...` and
`kv_save_turn: ok=1 path=auto ...`). Loads and saves touch the file mtime; after
each save/load the directory is capped at **4 `.kv` files**, deleting the least
recently used (log `kv_cache: evict path=...`). Incompatible cache files in the
directory are skipped with `kv_cache: skip path=... reason=model_mismatch` or
`kv_settings_mismatch` and do not stop the turn.

**Overrides and refusals.** `Q4_KV_LOAD=0` disables loading; `Q4_KV_SAVE=0`
disables writing. `Q4_KV_LOAD=<path>` and `Q4_KV_SAVE=<path>` keep the old
fixed-file behaviour and override the automatic cache. `Q4_KV_DIR=<dir>`
changes the cache directory. The Step 42 refusal rule is unchanged for an
explicit load path: wrong model (`reason=model_mismatch`), wrong KV settings
(`reason=kv_settings_mismatch`), bad header or shape prints
`kv_load: REFUSED path=... reason=...` and the child exits 1. Test on the new
128k binary with the 64k `docs32.kv` cache:
`kv_load: REFUSED path=/data/local/tmp/qwen4chat/kv/docs32.kv reason=kv_settings_mismatch file=ae604c50c8f2b59b current=eabb6f2185e6e263`
then `blood child exited: exit status 1`.

**start.sh and binaries.** `tools/qwen4-chat/start.sh` now exports
`Q4_KV_DIR="${Q4_KV_DIR:-$DIR/kv}"`, creates it, and prefers the cache builds at
`/data/local/tmp/qwen4_stack_16k_cache` (for `LLAMA_CTX <= 16384`) and
`/data/local/tmp/qwen4_stack_128k_cache` (for `LLAMA_CTX > 65536`) when present;
otherwise it uses the old `$DIR/bin/...` binaries. `QWEN4_CHAT_BLOOD` still
overrides the binary choice. Both cache builds were built on Fedora from current
source with `build_maxseq.sh`:

- `/data/local/tmp/qwen4_stack_16k_cache`: MAXSEQ 16384, 877,248 bytes, sha256
  `86c61be03821fe8057ca82c4911e0cd6d995ec8a73c855a3c7877ade93203130`
- `/data/local/tmp/qwen4_stack_128k_cache`: MAXSEQ 131072, 877,312 bytes,
  sha256 `d0bfe1edfd3bb764328586ed3e3933b75ef80702d6709d8c754537bde217a0ce`

**Short phone smoke (37-token prompt, max_tokens=1, automatic mode).** Host unit
test `bench/s42_cache_auto_test.c` passed: longest prefix selected, 4-file LRU
cap, incompatible skip, disable override. Phone, fresh process each run:

- 16k cache binary, q8_0: run 1 wrote
  `/data/local/tmp/qwen4chat/kv_smoke_16k/fb79bf67fcfe1898.kv` (67,554,856
  bytes, save 95 ms), reply `2`, prefill 13,423.4 ms; run 2 auto-loaded in
  **23 ms**, `serve_prefix: cached=37 lcp=37 reuse=true start=37 np=37`, reply
  `2`, prefill 19.5 ms / first token 81.6 ms; logits sha256
  `47e1bc84e36bbc630f2f7325171d48f03eb06afef4e60a2fb788be5cd5e19484` matched
  exactly (`cmp` exit 0).
- 128k cache binary, turbo4: run 1 wrote
  `/data/local/tmp/qwen4chat/kv_smoke_128k/fb79bf67fcfe1898.kv` (67,451,256
  bytes, save 87 ms), reply `2`, prefill 14,425.0 ms; run 2 auto-loaded in
  **37 ms**, reuse 37 tokens, reply `2`, prefill 19.9 ms / first token 89.7 ms;
  logits sha256 `ecd00e43ff2143d654402926265c1923ac24110450537baff966bbd25c874848`
  matched exactly.

**Real cost of an agent turn at 32k context (Step 42 follow-up).** The cache
does not make decode faster and does not remove suffix prefill. At 32k context
the measured decode rate is **0.628 tokens/s** (about 1.6 s per generated
token), and a **28-token suffix still costs 32.9 s of prefill** (32,852.1 ms at
32,768 cached tokens). So a practical 32k agent turn still costs about 45 s to
first token (12.4 s prompt encode + 32.9 s suffix prefill, plus 0.5 s restore)
and about 49 s to generate the next 31 tokens; a 64-token reply is about 100 s
of decode. The cache only removes the repeated full 32k prefill (2 h 17 min).

After the smoke tests the default `LLAMA_CTX=16384` server was restarted with
the updated `start.sh`; it selected `/data/local/tmp/qwen4_stack_16k_cache`
(PID 26684/26691) and `/healthz` returned `ok`. Existing `.kv` files in
`/data/local/tmp/qwen4chat/kv` were not touched during the smoke tests.
