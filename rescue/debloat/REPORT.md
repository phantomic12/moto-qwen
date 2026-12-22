# Debloat and tuning report, 2026-12-21

Phone: Motorola Edge+ 2023 (`rtwo`), serial `PHONE_SERIAL`, slot `_b`, stock
`W1TRS36H.56-13-1-5`, Magisk `31100` (root works). US retail carrier build.
Host with USB: Fedora `192.0.2.10`; commands run there with `adb`.

All changes are per-user (`pm uninstall --user 0 <pkg>`) and settings changes.
No system file was deleted. No flash, wipe, or new image. Nothing was pushed.

The raw dump folders (`baseline*`, `final*`, `tune-*`), `logs/` and
`PERSONAL-DATA.md` are kept on disk only and are not in the public repo,
because they list personal apps, accounts and the Wi-Fi name.

## Files

- `baseline-20261221/`: `packages-system.txt`, `packages-thirdparty.txt`,
  `packages-system-enabled.txt`, `packages-disabled.txt`,
  `packages-all-including-uninstalled.txt`, `settings-global.txt`,
  `settings-secure.txt`, `settings-system.txt`, `proc-meminfo.txt`,
  `dumpsys-meminfo.txt`, `processes.txt`, `storage-df.txt`, `diskstats.txt`,
  `cpu-governor.txt`, `dumpsys-cpuinfo.txt`, `dumpsys-activity-processes.txt`,
  `dumpsys-package-touched.txt`, `pm-users.txt`, `measure.txt`, `raw/`.
- `final-20261221/raw/`: the same raw dumps after the first batch.
- `baseline2-20261221/`: package lists, settings, meminfo, processes,
  `dumpsys-package-candidates.txt`, and `raw/` for the second batch.
- `final2-20261221/raw/`: raw dumps after the second batch.
- `tune-baseline-20261221/raw/`: raw dumps for the pre-tuning baseline
  (boot events, SystemServer timing, dumpsys, packages, settings).
- `tune-final-20261221/raw/`: raw dumps for the final tuning state.
- `99-tuning.sh`: copy of the kept Magisk boot script
  (`/data/adb/service.d/99-tuning.sh`). Delete that file on the phone and
  reboot to undo the kept cpuset tuning.
- `logs/`: uninstall logs, batch checks, tuning measurements, restore list,
  second-batch logs (`batch4-*`, `batch5-*`, `batch6-*`,
  `measure-batch2-before.txt`, `measure-batch2-after.txt`), and tuning logs
  (`tune-probe-*`, `tune-baseline.txt`, `tune-m1*`, `tune-m2*`, `tune-c1*`,
  `tune-io-*`, `tune-l1-*`, `tune-battery-*`, `tune-final.txt`).
- `measure.sh`: repeatable measurement script (run on the host with adb:
  `sh measure.sh [--no-reboot] [--raw DIR] [--after-apps]`).
- `check.sh`: boot and health check (`sh check.sh --reboot`).
- `restore.sh`: puts back every removed package and setting.
- `PERSONAL-DATA.md` (local only): inventory of personal data and accounts
  before the wipe on 2026-12-21, plus the final result.
- Personal wipe helpers (run on Fedora over SSH, `sh -s < script`):
  `inventory-remote.sh`, `inventory-remote2.sh`, `wipe-media-remote.sh`,
  `wipe-apps-remote.sh`, `wipe-accounts-remote.sh`, `wipe-comm-remote.sh`,
  `inspect-residual-remote.sh`, `wipe-residual-remote.sh`,
  `verify-personal-remote.sh`. Logs: `logs/personal-*.txt`.

## Before and after

Both runs used the same script: reboot, wait for home screen, 2 minutes idle,
then measure. Baseline UTC 19:31:38, final UTC 20:12:43.

| Metric | Before | After | Change |
|---|---:|---:|---:|
| Reboot to adb device (s) | 29 | 30 | +1 |
| Reboot to `sys.boot_completed=1` (s) | 36 | 37 | +1 |
| Reboot to home screen (s) | 40 | 40 | 0 |
| Free RAM, `MemAvailable` (MB) | 3,775 | 3,810 | +35 |
| Free RAM, `/proc/meminfo MemFree` (MB) | 593 | 327 | -266 |
| Free RAM, `dumpsys meminfo` (MB) | 4,395 | 4,530 | +135 |
| Used RAM, `dumpsys meminfo` (MB) | 3,509 | 3,252 | -257 |
| Lost RAM, `dumpsys meminfo` (MB) | 518 | 496 | -22 |
| Running app processes | 78 | 68 | -10 |
| Running packages | 74 | 62 | -12 |
| Installed packages (`pm list packages`) | 544 | 493 | -51 |
| System packages (`-s`) | 437 | 386 | -51 |
| Idle CPU busy, 10 s `/proc/stat` sample | 2.0% | 2.2% | +0.2 |
| Idle 1-minute load average | 18.84 | 9.49 | -9.35 |
| Storage used (`df -h /data`) | 102G (22%) | 101G (22%) | -1G |
| App launch Settings (ms) | 555 | 437 | -118 |
| App launch Dialer (ms) | 326 | 239 | -87 |
| App launch Contacts (ms) | 211 | 184 | -27 |
| App launch Messages (ms) | 353 | 335 | -18 |
| App launch Camera (ms) | 302 | 309 | +7 |
| Five launches, sum (ms) | 1,747 | 1,504 | -243 |

Notes on the numbers:

- Boot time did not change (40 s before and after).
- Free RAM is mixed: `dumpsys meminfo` free RAM rose by 135 MB and used RAM
  fell by 257 MB. `MemFree` went down while cached memory changed; page cache
  moves between those fields. `MemAvailable` is the stable free-memory figure.
- Idle CPU busy did not change. The 1-minute load average was noisy on both
  runs; the 10 s CPU sample is the reliable idle figure.
- The five app launch times are one cold launch each (`am start -W`, after
  `am force-stop`). They moved down overall, but a single run has noise. The
  governor test below repeated launches 3 times and showed no gain.
- Camera launch did not improve. Camera was not touched.
- Storage shows 1G less used. Most removed packages are system apps that had
  small or no data. `df -h` rounds to whole G.

## Tuning kept

Kept from the first pass (animation scales):

- `settings put global window_animation_scale 0`
- `settings put global transition_animation_scale 0`
- `settings put global animator_duration_scale 0`

Baseline values were `1.0`, `1.0`, and unset (`null`). This removes window and
transition animations. It is a feel change, not a measured CPU or memory gain.
The table above cannot separate it from the removed packages.

Kept from the later tuning pass (2026-12-21 evening):

- Magisk boot script `/data/adb/service.d/99-tuning.sh` (saved as
  `rescue/debloat/99-tuning.sh`). After `sys.boot_completed=1` it writes
  `3-7` to `/dev/cpuset/foreground/cpus` and `/dev/cpuset/top-app/cpus`, so
  little cores 0-2 stay with background work. Warm medians: Settings
  54.5 -> 45.0 ms, Chrome 167.0 -> 156.5 ms; same-boot A/B Settings 52.5
  -> 42.0/45.5 ms, Chrome 173.5 -> 158.5/158.0 ms. Battery sample: +69 mAh
  vs +68 mAh over 10 min idle on USB (no extra drain seen). Details below.

## Tuning tested and reverted

- CPU governor `performance` on all CPUs, as root. I compared `performance`
  and stock `walt` back-to-back with warm cache, 3 rounds per app, median
  `TotalTime` in ms:

  | App | `performance` | `walt` |
  |---|---:|---:|
  | Settings | 277 | 272 |
  | Dialer | 218 | 218 |
  | Contacts | 158 | 146 |
  | Messages | 226 | 232 |
  | Camera | 186 | 182 |

  `performance` gave no real gain and keeps CPUs at max clocks. Reverted to
  `walt`. No persistent governor change was made.

- Bigger zram (8 GiB) + swappiness 150: worse on RAM, CPU, and launches.
  Reverted (M1). `vm.vfs_cache_pressure=50` alone: no gain. Reverted (M2).
  Numbers are in "Tuning tests, later on 2026-12-21" below.
- I/O scheduler `none` and read-ahead 2048 KB: no proven gain. Both
  reverted (I1, I2 below).
- Logging/debug (stop Perfetto tracing, 64 KiB log buffers, smaller dropbox
  limits): no proven gain. Reverted live (L1 below).
- Removed packages already stop their background services. `com.motorola.installer`
  (a Motorola app poller that installs recommended apps) refused removal with
  `Failure: package is non-disable`. It was not forced. No other background
  sync setting was changed.

## Removed packages (51)

All removals use `pm uninstall --user 0 <pkg>` and returned `Success`.
The system APK stays on the read-only system partition.

### Batch 1: preload, feedback, and telemetry (14)

| Package | Reason |
|---|---|
| `com.motorola.demo` | Retail demo mode app |
| `com.motorola.help` | Help app |
| `com.motorola.help.extlog` | Help app extended log |
| `com.motorola.motocare` | Motorola support and offers app |
| `com.motorola.bug2go` | Bug report and screenshot tool |
| `com.motorola.lifetimedata` | Device lifetime data collection |
| `com.motorola.wifi.motowifimetrics` | Wi-Fi metrics collection |
| `com.motorola.bach.modemstats` | Modem statistics collection |
| `com.google.android.feedback` | Google feedback |
| `com.google.mainline.telemetry` | Google telemetry module |
| `udc.lenovo.com.udclient` | Lenovo usage data collection client |
| `com.motorola.playautoinstallext` | Play preload app install extension |
| `com.motorola.appforecast` | App usage prediction |
| `com.motorola.android.nativedropboxagent` | Dropbox log upload agent |

Not removed: `com.motorola.installer` (refused, "package is non-disable").

### Batch 2: Motorola extra apps and desktop features (25)

| Package | Reason |
|---|---|
| `com.motorola.smartfeed` | Smart Feed panel |
| `com.motorola.timeweatherwidget` | Time and weather widget |
| `com.motorola.personalize` | Motorola personalize app |
| `com.motorola.gamemode` | Game Mode |
| `com.motorola.freeform` | Freeform window mode |
| `com.motorola.mobiledesktop` | Ready For desktop app |
| `com.motorola.mobiledesktop.core` | Ready For desktop core |
| `com.motorola.motcameradesktop` | Ready For camera desktop |
| `com.motorola.livewallpaper3` | Live wallpaper app |
| `com.motorola.livewallpaper3.prebuilt.alloy_drift` | Live wallpaper |
| `com.motorola.livewallpaper3.prebuilt.sunlit_smile` | Live wallpaper |
| `com.motorola.motolights` | Moto lights |
| `com.motorola.dynamicvolume` | Dynamic volume adjustment |
| `com.motorola.dolby.dolbyui` | Dolby UI (sound service `com.dolby.daxservice` kept) |
| `com.motorola.mykey` | My Key app |
| `com.motorola.android.fmradio` | FM radio |
| `com.motorola.screenshoteditor` | Screenshot editor |
| `com.motorola.audiorecorder` | Audio recorder |
| `com.motorola.faceunlock` | Face unlock |
| `com.motorola.actions` | Moto Actions (chop flashlight, twist camera, etc.) |
| `com.motorola.gesture` | Moto gestures |
| `com.motorola.moto` | Moto app |
| `com.motorola.spaces` | Moto Spaces |
| `com.motorola.enterprise.service` | Enterprise/work profile service |
| `com.motorola.enterprise.adapter.service` | Enterprise adapter service |

### Batch 3: Google and Android extras (12)

| Package | Reason |
|---|---|
| `com.google.android.videos` | Google TV / Play Movies |
| `com.google.android.apps.youtube.music.setupwizard` | Setup wizard for disabled YouTube Music |
| `com.google.android.apps.subscriptions.red` | Google media subscription service |
| `com.google.android.apps.tachyon` | Google Meet / Duo |
| `com.google.android.apps.wellbeing` | Digital Wellbeing |
| `com.google.android.apps.restore` | Setup restore helper |
| `com.google.android.apps.nbu.files` | Files by Google |
| `com.google.android.apps.turbo` | Device Health Services (adaptive battery helper) |
| `com.google.android.projection.gearhead` | Android Auto |
| `com.google.ar.core` | ARCore |
| `com.google.android.tag` | NFC tag app |
| `com.android.providers.partnerbookmarks` | Partner browser bookmarks |

### Already disabled before this work (not touched)

The stock build already had 65 packages disabled, for example:
`com.amazon.appmanager`, `com.facebook.appmanager`, `com.facebook.services`,
`com.facebook.system`, `com.aura.oobe.motorola`, `com.aura.oobe.solutions`,
`com.dti.motorola`, `cci.usage`, `com.google.android.youtube`,
`com.google.android.apps.youtube.music`, `com.motorola.dimo`,
`com.motorola.easyprefix`, `com.motorola.brapps`, `com.motorola.smartmode`,
`com.motorola.sprint.setupext`, DISH, Spectrum, and AT&T/T-Mobile overlays.
See `baseline-20261221/packages-disabled.txt`. No Netflix, Spotify, TikTok,
or Alexa package was found in the system package list.

## Kept on purpose

- Launcher `com.motorola.launcher3`, SystemUI, Settings, phone (`com.android.phone`,
  `com.google.android.dialer`), SMS (`com.google.android.apps.messaging`),
  Contacts, camera, Gboard, Play Store, Google Play services, GMS/GSF, WebView.
- ADB/USB, Magisk, and root packages.
- Wi-Fi, modem, and all Verizon carrier packages (`com.vzw.apnlib`,
  `com.motorola.omadm.vzw`, `com.verizon.mips.services`, etc.), because the SIM
  is Verizon and calls/data must keep working.
- `com.motorola.thermalservice`, `com.motorola.slpc_sys`, `com.motorola.smart5g`,
  `com.motorola.msimsettings`, `com.dolby.daxservice` (power, thermal, radio,
  SIM, and audio base services).
- Remaining Motorola apps that hold user data or have unclear purpose:
  `com.motorola.securevault`, `com.motorola.securityhub`, `com.motorola.securityhubext`,
  `com.motorola.motosecurecore`, `com.motorola.revoker.services`, signature apps,
  `com.motorola.aiservices`, `com.motorola.genie`, `com.motorola.hiddenmenuapp`,
  `com.motorola.motocit`, `com.motorola.systemserver` (system service),
  `com.motorola.sstservice`, `com.motorola.dciservice`, `com.motorola.iotservice`,
  `com.motorola.ccc.*` (contains OTA and device management),
  `com.motorola.contacts.preloadcontacts(+overlay.vzw)`.
- All 107 user-installed third-party apps (`pm list packages -3`), including
  the games and shopping apps. They hold user data; ask before removing.

## Settings changed

| Namespace | Key | Before | After |
|---|---|---|---|
| `global` | `window_animation_scale` | `1.0` | `0` |
| `global` | `transition_animation_scale` | `1.0` | `0` |
| `global` | `animator_duration_scale` | unset | `0` |

No other setting, permission, or governor was changed permanently.

## Second batch, later on 2026-12-21

New baseline dump: `baseline2-20261221/`. Final dump after this batch:
`final2-20261221/raw/`. Logs: `logs/batch4-*`, `batch5-*`, `batch6-*`,
`measure-batch2-before.txt`, `measure-batch2-after.txt`. Same method:
reboot, wait for home screen, 2 minutes idle, then measure. Before UTC
20:25:00, after UTC 20:42:29. State before this batch: 493 installed
packages, 51 packages removed in the first batch.

| Metric | Before | After | Change |
|---|---:|---:|---:|
| Reboot to adb device (s) | 29 | 30 | +1 |
| Reboot to `sys.boot_completed=1` (s) | 36 | 37 | +1 |
| Reboot to home screen (s) | 40 | 41 | +1 |
| Free RAM, `MemAvailable` (MB) | 3,893 | 3,944 | +51 |
| Free RAM, `/proc/meminfo MemFree` (MB) | 618 | 571 | -47 |
| Free RAM, `dumpsys meminfo` (MB) | 4,296 | 4,678 | +382 |
| Used RAM, `dumpsys meminfo` (MB) | 3,405 | 3,125 | -280 |
| Lost RAM, `dumpsys meminfo` (MB) | 517 | 514 | -3 |
| Running app processes | 70 | 66 | -4 |
| Running packages | 64 | 60 | -4 |
| Installed packages (`pm list packages`) | 493 | 485 | -8 |
| System packages (`-s`) | 386 | 378 | -8 |
| Idle CPU busy, 10 s `/proc/stat` sample | 2.1% | 2.0% | -0.1 |
| Idle 1-minute load average | 11.19 | 7.83 | -3.36 |
| Storage used (`df -h /data`) | 101G (22%) | 101G (22%) | 0 |
| App launch Settings (ms) | 440 | 446 | +6 |
| App launch Dialer (ms) | 249 | 246 | -3 |
| App launch Contacts (ms) | 182 | 199 | +17 |
| App launch Messages (ms) | 346 | 335 | -11 |
| App launch Camera (ms) | 301 | 304 | +3 |
| Five launches, sum (ms) | 1,518 | 1,530 | +12 |

Notes:

- The eight removed packages are system preloads. Boot time and app launches
  did not improve in this batch (five-launch sum +12 ms, within noise).
  `dumpsys meminfo` used RAM fell by 280 MB and running packages fell by 4.
- RAM numbers vary by about 200 MB between idle runs on this phone (the
  before run here shows 4,296 MB free; the first batch after run showed
  4,530 MB). Compare only runs from the same before/after pair.
- Running processes and packages fell by 4, not 8: the other four removed
  packages were not running after boot.

### Removed in this batch (8, `pm uninstall --user 0`)

| Package | Method | Reason |
|---|---|---|
| `com.motorola.ccc.mainplm` | `pm uninstall --user 0` (Success) | Motorola Services Main; cloud/check-in/OTA shared service |
| `com.motorola.ccc.notification` | `pm uninstall --user 0` (Success) | Motorola Notifications |
| `com.motorola.aiservices` | `pm uninstall --user 0` (Success) | Moto AI services |
| `com.motorola.genie` | `pm uninstall --user 0` (Success) | Moto AI / Genie app |
| `com.motorola.securevault` | `pm uninstall --user 0` (Success) | Moto Secure Vault secure folder |
| `com.motorola.motocit` | `pm uninstall --user 0` (Success) | CQATest engineering and factory test menu |
| `com.motorola.hiddenmenuapp` | `pm uninstall --user 0` (Success) | HiddenMenu factory/engineering menu |
| `com.motorola.dciservice` | `pm uninstall --user 0` (Success) | Moto DCI Service (cellular/SIM status statistics) |

All eight stayed `installed=false` after reboot. The phone and SMS packages
stayed enabled, and cellular voice and data stayed `IN_SERVICE` after each
batch and in the after run.

### Protected packages that refused removal (no change)

For each package I tried `pm uninstall --user 0`, `pm disable-user --user 0`,
and `su -c 'pm disable-user --user 0'` (root). Every attempt printed
`Failure: package is non-disable`. No method took effect; all four stayed
`installed=true`.

| Package | Result |
|---|---|
| `com.motorola.ccc.ota` | Not removed and not disabled. The OTA updater stays installed. If it could be removed, OTA updates would stop working (accepted). |
| `com.motorola.ccc.devicemanagement` | Not removed and not disabled (protected device management service) |
| `com.motorola.installer` | Not removed and not disabled (protected Motorola app installer) |
| `com.motorola.paks.notification` | Not removed and not disabled (protected preload notification service) |

`com.motorola.paks` was already disabled by the stock build (baseline
`enabled=2`). It was left that way and is not counted as a change.

### Skipped and why

- `com.motorola.sstservice`: run by Spatial Sound (MotoSstSoundService), an
  audio effect service, not telemetry. Kept.
- `com.motorola.iotservice`: Moto IoT Service for Moto Buds and Moto Tag
  accessories, not telemetry. Kept.
- `com.motorola.nfwlocationattribution`: NFW location attribution
  (location/emergency). Kept.
- `com.motorola.securityhub`, `securityhubext`, `motosecurecore`,
  `revoker.services`, `motosignature.app`, `motosignature2.app`: Motorola
  security apps; effect unclear. Kept.
- `com.motorola.systemserver`: system service bound by `system_server` at boot;
  might affect boot. Kept.
- `com.motorola.smart5g`, `com.motorola.msimsettings`,
  `com.motorola.thermalservice`, `com.motorola.slpc_sys`,
  `com.motorola.entitlement`, `com.motorola.omadm.*`,
  `com.verizon.mips.services`, `com.vzw.apnlib`, carrier overlays: modem, SIM,
  thermal, power, or Verizon service. Kept.
- `com.motorola.hce`: NFC payments. Kept.
- `com.motorola.contacts.preloadcontacts` (+overlay.vzw): Verizon preloaded
  contacts. Kept.
- `com.motorola.setup`, `com.motorola.android.provisioning`,
  `com.motorola.systemui.desk`: setup and system UI helpers. Kept.
- Google user apps (Gmail, Maps, Photos, Google app, Assistant, Calendar,
  Chrome, Drive) and all 107 user-installed third-party apps were not touched
  in this turn, as requested.
- No other enabled Lenovo package was found (`udc.lenovo.com.udclient` was
  removed in the first batch).

### What broke in this batch

- After the batch 6 reboot, Fedora adb first showed the phone as
  "no permissions". `adb kill-server` then `adb start-server` fixed it. The
  phone had booted normally; the health check passed right after the server
  restart (home screen, adb, root, Wi-Fi, Verizon service, Magisk 31100).
- No bootloop, no lost Wi-Fi, no lost ADB, no lost root, no lost phone/SMS
  service after any batch.

## Tuning tests, later on 2026-12-21

Goal: tune the existing debloated build. Change one thing at a time, measure
the same numbers, and keep a change only if it beats the pre-tuning baseline
outside noise. The baseline is the phone after both debloat batches (stock
kernel values, animation scales 0). No tuning script is active except the
final kept one described below.

Tool: `sh rescue/debloat/measure.sh --after-apps` (run on Fedora). It reboots,
waits for the home screen, waits 2 minutes idle, then reads memory, running
processes/packages, 10 s idle CPU bus, load average, storage, kernel knobs,
and runs app launches. Cold launch = one `am start -W` each after
`am force-stop` for Settings, Dialer, Contacts, Messages, Camera. Warm-cache
launch = the app process is already running; the script starts the app once,
then does 10 rounds of HOME then `am start -W`, and takes the median
`TotalTime` for Settings and Chrome. `--after-apps` then opens Messages,
Camera, Contacts, Dialer, Settings, and Chrome, leaves them in the
background, and measures RAM and the two warm medians again.

Persistent changes go in one Magisk boot script,
`/data/adb/service.d/99-tuning.sh` (mode 755). Delete that one file and
reboot to undo all kept tuning. The kept script is saved in
`rescue/debloat/99-tuning.sh`.

### Baseline (stock kernel values, UTC 2026-12-21T20:55:58Z)

| Metric | Baseline |
|---|---:|
| Reboot to adb device / boot_completed / home (s) | 31 / 37 / 41 |
| Idle CPU busy, 10 s sample | 1.5% |
| `MemAvailable` | 4,001.2 MB |
| `/proc/meminfo MemFree` | 423.8 MB |
| `dumpsys meminfo` free / used RAM | 4,654 / 3,123 MB |
| Running app processes / packages | 66 / 60 |
| zram disksize / swappiness / vfs_cache_pressure | 5,744,377,856 B / 100 / 100 |
| Swap total / free | 5,609,740 / 4,116,492 kB |
| Cold launch sum (5 apps) | 1,414 ms |
| Warm median Settings / Chrome | 54.5 / 167.0 ms |
| After a few apps: `MemAvailable` | 3,218.2 MB |
| After a few apps: `dumpsys` free / used RAM | 3,761 / 3,932 MB |
| After a few apps: warm median Settings / Chrome | 52.0 / 176.0 ms |

### 1. Memory: tested and reverted

Current stock values: zram 5,744,377,856 bytes (about 5.35 GiB, lz4),
swappiness 100, `vm.vfs_cache_pressure` 100. Swap total 5,609,740 kB;
1,493,248 kB was used at baseline.

Two memory changes were tested, one at a time:

- **M1: bigger zram (8 GiB) + swappiness 150.** Tested once with only the
  bigger zram because Motorola init (`init.mmi.rc`) resets swappiness to 100
  when `sys.boot_completed=1`; the first log showed the 8 GiB zram and
  swappiness 100. The script was fixed to set swappiness after boot
  completes, and the test was repeated (result table below). Result: worse.
  `MemAvailable` fell 236 MB idle and 108 MB after apps, used RAM rose
  230 MB, idle CPU rose to 3.3%, cold launch sum rose 161 ms, and warm
  Settings rose 3.5 ms idle and 7.0 ms after apps. **Reverted.**
- **M2: `vm.vfs_cache_pressure=50` alone.** Applied at boot via
  `service.d`. Result: no gain. Cold launch sum rose 107 ms, warm Settings
  rose 5.5 ms idle and 5.5 ms after apps, warm Chrome rose 2.0 ms idle and
  4.0 ms after apps, and `MemAvailable` fell 100.6 MB idle and 59.4 MB after
  apps. **Reverted.**

| Metric | Baseline (stock) | M1: 8 GiB zram + swappiness 150 | M2: vfs_cache_pressure 50 |
|---|---:|---:|---:|
| reboot device / boot_completed / home (s) | 31 / 37 / 41 | 31 / 38 / 41 | 30 / 37 / 40 |
| Idle CPU busy | 1.5% | 3.3% | 1.7% |
| `MemAvailable` (MB) | 4,001.2 | 3,765.0 | 3,900.6 |
| `MemFree` (MB) | 423.8 | 325.8 | 409.0 |
| `dumpsys` free / used RAM (MB) | 4,654 / 3,123 | 4,417 / 3,353 | 4,733 / 3,086 |
| Running app processes / packages | 66 / 60 | 66 / 60 | 67 / 61 |
| zram disksize (bytes) | 5,744,377,856 | 8,589,934,592 | 5,744,377,856 |
| swappiness / vfs_cache_pressure | 100 / 100 | 150 / 100 | 100 / 50 |
| Cold launch sum (ms) | 1,414 | 1,575 | 1,521 |
| Warm Settings / Chrome median (ms) | 54.5 / 167.0 | 58.0 / 170.0 | 60.0 / 169.0 |
| After apps: `MemAvailable` (MB) | 3,218.2 | 3,110.4 | 3,158.8 |
| After apps: free / used RAM (MB) | 3,761 / 3,932 | 3,673 / 4,019 | 3,775 / 3,940 |
| After apps: warm Settings / Chrome (ms) | 52.0 / 176.0 | 59.0 / 173.5 | 57.5 / 180.0 |

Logs: `logs/tune-baseline.txt`, `logs/tune-m1b-zram-swappiness.txt`,
`logs/tune-m2-vfs-cache-pressure.txt`, `logs/tune-zram-live-test.txt`,
`logs/tune-m1-swappiness-debug.txt`. Raw baseline dumps:
`tune-baseline-20261221/raw/`.

### 2. CPU: available governors, cpuset test

Available governors on all three clusters: `walt conservative powersave
performance schedutil`. Stock and current governor: `walt` on policy0
(CPUs 0-2, max 2.016 GHz), policy3 (CPUs 3-6, max 2.803 GHz), and policy7
(CPU 7, max 3.187 GHz). Stock cpusets: `background`, `system-background`,
and `restricted` = CPUs 0-2 (little cores); `foreground` = 0-6; `top-app`
= 0-7. The blanket `performance` governor was already tested and reverted
(see the earlier Tuning section).

- **C1: keep little cores 0-2 for background; move `foreground` and
  `top-app` to big cores 3-7.** Stock already keeps background on little
  cores; this test also keeps foreground/top-app off the little cores. The
  first boot script ran too early: Android overwrote the cpusets during
  boot (read back `0-6` / `0-7`). The script was fixed to wait for
  `sys.boot_completed=1`, sleep 10 s, then write the cpusets. The second
  run showed `foreground=3-7`, `top-app=3-7`, `background=0-2`,
  `system-background=0-2` at the end of the measurement.

C1 full measurement (UTC 2026-12-21, `logs/tune-c1b-cpuset.txt`):

| Metric | Baseline | C1 cpuset |
|---|---:|---:|
| Reboot device / boot_completed / home (s) | 31 / 37 / 41 | 30 / 37 / 41 |
| Idle CPU busy | 1.5% | 1.8% |
| `MemAvailable` (MB) | 4,001.2 | 3,949.4 |
| `MemFree` (MB) | 423.8 | 633.0 |
| `dumpsys` free / used RAM (MB) | 4,654 / 3,123 | 4,575 / 3,258 |
| Running app processes / packages | 66 / 60 | 69 / 63 |
| Cold launch sum (ms) | 1,414 | 1,387 |
| Warm median Settings / Chrome (ms) | 54.5 / 167.0 | 45.0 / 156.5 |

Because warm-launch noise is a few ms, I repeated the warm test three
times in the same boot, switching the cpusets live between blocks
(`logs/tune-c1b-cpuset-ab.txt`):

| Block | `foreground` / `top-app` | Warm Settings (ms) | Warm Chrome (ms) |
|---|---|---:|---:|
| 1, script active | 3-7 / 3-7 | 42.0 | 158.5 |
| 2, stock live | 0-6 / 0-7 | 52.5 | 173.5 |
| 3, candidate live | 3-7 / 3-7 | 45.5 | 158.0 |

Settings improved by 9.5 ms and Chrome by 10.5 ms in the full run; the
same-boot A/B repeated the gain (Settings -7 to -10.5 ms, Chrome -15 ms).
The first run with stock cpusets during the measurement (script overwritten)
gave cold launch sum 1,500 ms and warm 62.0 / 175.5 ms; that shows the
run-to-run noise band and was not counted as the candidate.

Battery: two 10-minute idle samples, both on USB power, so this is net
charge and not a clean discharge (`logs/tune-battery-baseline.txt`,
`logs/tune-battery-cpu-c1b.txt`).

| Sample (600 s, screen off) | Baseline | C1 cpuset |
|---|---:|---:|
| Charge counter before to after (uAh) | 2,799,000 to 2,867,000 | 2,854,000 to 2,923,000 |
| Net charge change | +68 mAh | +69 mAh |
| Capacity before to after | 79% to 81% | 80% to 82% |
| USB status | Charging | Charging |
| `current_now` before / after (uA) | 465,000 / 473,000 | 465,000 / 436,000 |

The +1 mAh difference in 10 min is inside noise. No extra idle drain was
seen. A true discharge test was not possible because adb runs over USB.
The C1 sample logged `background=0-2`, `foreground=3-7`, `top-app=3-7` at
start, so the change was active. **C1 was kept.** The kept boot script is
`/data/adb/service.d/99-tuning.sh` (copy saved as `rescue/debloat/99-tuning.sh`).

Logs: `logs/tune-c1-cpuset.txt` (first script, overwritten),
`logs/tune-c1b-cpuset.txt`, `logs/tune-c1b-cpuset-ab.txt`,
`logs/tune-cpuset-live.txt`, `logs/tune-battery-baseline.txt`,
`logs/tune-battery-cpu-c1b.txt`.

### 3. I/O: tested and reverted

Storage devices: UFS LUNs `/sys/block/sda` to `sdf` use scheduler `bfq`
(available `mq-deadline kyber [bfq] none`), `read_ahead_kb=512`,
`nr_requests=62`. `/dev/block/dm-61` is `userdata`; its scheduler is `none`
and `read_ahead_kb=512` (all dm devices: scheduler `none`, 512 KB).

Baseline clean read test (`logs/tune-io-read-baseline.txt`): 1 GiB file in
`/data/local/tmp`, `sync; echo 3 > /proc/sys/vm/drop_caches; dd if=file
of=/dev/null bs=1M`, 3 rounds: 0.708, 0.670, 0.614 s; median 0.670 s
(1.4 to 1.6 GB/s in `dd` output).

Same-boot A/B with C1 active (`logs/tune-io-ab.txt`), 10-round warm medians
and 3-round clean read per block:

| Block | Settings | Chrome | Clean read median |
|---|---:|---:|---:|
| A: stock `bfq`, read-ahead 512 | 44.5 ms | 161.5 ms | 0.740 s (1.2-1.3 GB/s) |
| B: scheduler `none` on sda-sdf, read-ahead 512 | 45.5 ms | 166.5 ms | 0.730 s (1.2-1.4 GB/s) |
| C: `bfq`, read-ahead 2048 on sda-sdf and dm-61 | 41.0 ms | 163.0 ms | 0.768 s (1.1-1.4 GB/s) |
| D: stock again | 42.0 ms | 165.5 ms | not run |

- **I1 scheduler `none`:** worse in launches (+1.0 ms Settings, +5.0 ms
  Chrome vs A); read median 0.730 s vs 0.740 s is inside noise. No proven
  gain. **Reverted** (scheduler back to `bfq`).
- **I2 read-ahead 2048:** mixed (Settings -3.5 ms, Chrome +1.5 ms vs A) and
  read median 0.768 s was 0.028 s slower than A. No proven gain.
  **Reverted** (read-ahead back to 512 on sda-sdf and dm-61).
- Drift between the two stock blocks (D vs A: Settings -2.5 ms, Chrome +4.0 ms)
  shows the launch noise band, larger than both candidate effects. Values
  were read back stock after the test (`bfq`, 512 KB).

### 4. Logging and debug: tested and reverted

Probe (`logs/tune-logging-probe.txt`): `logd` RSS 6.3 MB, `statsd` 7.7 MB,
`traced` 3.5 MB, `traced_probes` 2.9 MB, `tombstoned` 2.8 MB. Log buffers
were already small: main/system/crash/kernel each 256 KiB. Perfetto tracing
was running (`persist.traced.enable=1`). Dropbox settings were
`dropbox_max_files=1000`, `dropbox_quota_kb=5242880` (5 GB). `statsd` (the
system metrics daemon) was left running.

**L1 test (live, same boot):** set `persist.traced.enable=0` (init stopped
`traced` and `traced_probes`), shrink all four log buffers to 64 KiB with
`logcat -G 64K`, lower dropbox limits to 50 files and 64 MB, wait 60 s
screen off, then measure idle CPU (two 10 s samples) and RAM
(`logs/tune-l1-logging-ab.txt`).

| Metric | Baseline | L1 logging changes |
|---|---:|---:|
| Idle CPU, sample 1 / 2 | 4.5% / 9.9% | 6.5% / 2.4% |
| `MemAvailable` | 3,558.4 MB | 3,618.2 MB |
| `MemFree` | 1,610.8 MB | 1,365.8 MB |
| `dumpsys` free / used RAM | 3,849 / 3,761 MB | 4,533 / 3,243 MB |
| Running app processes / packages | 66 / 60 | 66 / 60 |

Stopping tracing and `traced_probes` freed about 6.5 MB RSS and logd lost
about 84 KiB, but the measured changes were hundreds of MB of cache and
idle CPU varied from 2.4% to 9.9% on both sides (the system was still
settling after the I/O test). No gain is proven. **Reverted live:** log
buffers back to 256 KiB, dropbox limits back to 1000 / 5242880,
`persist.traced.enable=1`, and `traced` / `traced_probes` running again. No
boot script was installed for L1.

### 5. Boot time: analysis only (no change)

Read from `tune-baseline-20261221/raw/boot-events.txt` and
`boot-main-timing.txt`, captured right after boot. No service was disabled
for boot time.

`boot_progress_*` values are milliseconds from boot start:

| Event | ms | Step |
|---|---:|---|
| `boot_progress_start` | 4,503 | kernel/init before `system_server` main |
| `boot_progress_preload_start` | 5,215 | +712 ms |
| `boot_progress_preload_end` | 6,069 | zygote preload 854 ms |
| `boot_progress_system_run` | 6,385 | +316 ms |
| `boot_progress_pms_start` | 7,021 | +636 ms |
| `boot_progress_pms_system_scan_start` | 7,415 | +394 ms |
| `boot_progress_pms_data_scan_start` | 8,184 | system scan 769 ms |
| `boot_progress_pms_scan_end` | 8,708 | data scan 524 ms |
| `boot_progress_pms_ready` | 8,812 | +104 ms; PMS start to ready 1,791 ms |
| `boot_progress_ams_ready` | 9,895 | +1,083 ms |
| `boot_progress_enable_screen` | 11,018 | +1,123 ms |

Biggest parts:

- `system_server` run to ActivityManager ready: 3,510 ms (`system_run` to
  `ams_ready`). PackageManagerService start to ready is 1,791 ms; its
  package scans are 769 ms system + 524 ms data.
- After ActivityManager ready to screen on: 1,123 ms.
- Before `system_server` main (`boot_progress_start`): 4,503 ms. This covers
  bootloader/kernel/init/zygote startup; the log does not break it down.
- `ActivityManagerTiming: TotalBootTime took to complete: 9101ms`.
- In the main log (system_server clock): `StartSystemUI` at 15:53:46.824 is
  2,225 ms after `isUserUnlocked-USER_SYSTEM` at 15:53:44.599;
  `WaitInitThreadPoolShutdown` is 2,566 ms after `StartSystemUI`;
  `SystemUserUnlock took to complete: 313ms`; async
  `ssm.CompletedEventUser-0` is at 15:53:54.861 (4,681 ms after the last
  `isUserUnlocked-USER_SYSTEM` entry). The async user event does not hold
  the screen. `OnBootPhase_550` spans 326 ms over 189 callbacks;
  `MakeConnectivityServiceReady` to `MakeVpnManagerServiceReady` is 399 ms.
- Early app processes started from `am_proc_start` (all left alone):
  SystemUI, two WebViewLoader processes, networkstack, Bluetooth, aptxmode,
  dataservices, qtidataservices, `com.qti.phone`, Dolby, NFC, IMS, SE,
  `com.motorola.hce`, `vendor.qti.frameworks.utils`, `sstservice`, phone,
  qcc, Settings FallbackHome, `com.motorola.process.system`, launcher3,
  cellbroadcastreceiver, euicc, GMS, provisioning, permissioncontroller,
  carrier, `omadm.vzw`, carrierdefaultapp. No service bound to system_server
  was disabled.
- The main log buffer is only 256 KiB and wraps fast, so early
  `SystemServerTiming` lines before 15:53:43.087 were lost; the events log
  kept all `boot_progress` values above.
- Reboot-to-home stayed 40-41 s in all tuning runs, so no boot change was
  kept.

### Final state compared with the stock tuning baseline

Final run UTC 2026-12-21T22:07:17Z (`logs/tune-final.txt`,
`tune-final-20261221/raw/`), with the kept C1 cpuset script active:
`foreground=3-7`, `top-app=3-7`, `background=0-2`,
`system-background=0-2`. All other knobs are stock: swappiness 100,
vfs_cache_pressure 100, zram 5,744,377,856 bytes, scheduler `bfq`,
read-ahead 512 KB, log buffers 256 KiB, tracing enabled, dropbox limits
1000 / 5242880.

| Metric | Stock baseline | Final (C1 kept) | Change |
|---|---:|---:|---:|
| Reboot device / boot_completed / home (s) | 31 / 37 / 41 | 30 / 38 / 41 | same |
| Idle CPU busy, 10 s | 1.5% | 1.6% | +0.1 |
| `MemAvailable` (MB) | 4,001.2 | 3,689.9 | -311.4 |
| `MemFree` (MB) | 423.8 | 410.1 | -13.7 |
| `dumpsys` free / used RAM (MB) | 4,654 / 3,123 | 4,366 / 3,505 | -288 / +382 |
| Lost RAM (MB) | 502 | 526 | +24 |
| Running app processes / packages | 66 / 60 | 67 / 60 | +1 / 0 |
| Swap used (kB) | 1,493,248 | 1,715,456 | +222,208 |
| Cold launch sum, 5 apps (ms) | 1,414 | 1,318 | -96 |
| Cold launches S / D / C / M / Cam (ms) | 418 / 237 / 195 / 357 / 207 | 371 / 227 / 179 / 259 / 282 | Camera +75, others lower |
| Warm median Settings / Chrome (ms) | 54.5 / 167.0 | 48.0 / 158.5 | -6.5 / -8.5 |
| After apps: `MemAvailable` (MB) | 3,218.2 | 3,051.2 | -167.0 |
| After apps: free / used RAM (MB) | 3,761 / 3,932 | 3,446 / 4,300 | -315 / +368 |
| After apps: warm Settings / Chrome (ms) | 52.0 / 176.0 | 44.5 / 158.5 | -7.5 / -17.5 |

Notes on the final numbers:

- Launch speed is the proven gain: warm medians improved in the full runs
  (54.5 to 48.0 ms Settings, 167.0 to 158.5 ms Chrome), after opening apps
  (52.0 to 44.5, 176.0 to 158.5), and in the repeated same-boot A/B. The
  cold sum also fell 96 ms, though Camera was 75 ms slower in this run.
- Idle CPU (1.6% vs 1.5%), boot time (41 s both), and battery sample (+69 vs
  +68 mAh) are the same. The cpuset change does not set any memory knob.
- RAM readings were worse in this final run: `MemAvailable` -311 MB and
  used RAM +382 MB. RAM moved by about 200 MB between idle runs before, and
  the two earlier C1 runs were -52 MB and +135 MB used; the change is not
  proven to cause this, but no memory gain is claimed.
- All temporary test files on the phone were removed. `service.d` contains
  only `99-tuning.sh`.
- Health check after the final reboot (`logs/tune-final-check.txt`): home
  focus `CustomizationPanelLauncher`, adb device, root `uid=0` Magisk
  context, Wi-Fi connected to "HOME_WIFI", Verizon voice and data `IN_SERVICE`,
  launcher/SystemUI/Settings/Phone/Dialer/Messaging enabled, Magisk 31100.

What to try next:

- Repeat the final idle measurement on two or three fresh boots to measure
  the RAM drift, and try zram compression `zstd` instead of `lz4` (available
  in `/sys/block/zram0/comp_algorithm`) without changing zram size.
- Try CPU governor `schedutil` or the `walt` tunables (`hispeed_load`,
  `target_loads`, `up_rate_limit_us`) on the big cluster only, and compare
  with the kept cpuset change.
- Try pinning only `top-app` (not `foreground`) to big cores, to keep the
  launch gain with less idle CPU impact.
- For battery, test with adb over Wi-Fi and USB unplugged for a real
  discharge sample. For I/O, repeat with more rounds before changing a
  scheduler, because run-to-run storage noise was about 0.1 s on 1 GiB.
- Boot time: the main costs are before `system_server` main (4.5 s) and
  `system_server` start to AMS ready (3.5 s, including 1.8 s PackageManager
  scans). The early service log was lost because the 256 KiB main log
  wrapped; a larger log buffer or `dmesg` could show more.

## Personal data wipe, later on 2026-12-21

Goal: make the phone a clean local AI node with no personal data. No
factory reset; no flash; /data not formatted; boot partition untouched.
Inventory first: `PERSONAL-DATA.md`. Raw logs: `logs/personal-*.txt`.

### What went and space freed

Storage used on `/data`: 103G before, 13G after. Freed about 90G.

| Step | What went | Result |
|---|---|---|
| 1. Media | `/data/media/0` contents: DCIM/Camera 18.1G (919 files), Download 9.8G, Android/data 5.2G, WhatsApp media 1.5G, Pictures 0.29G, Movies 0.13G, root screenshots/xml. Kept empty stock folders. | 103G -> 69G used (34G freed) |
| 2. Apps | `pm clear` then `pm uninstall --user 0` on 118 packages: 105 user apps (all except Magisk and Termux) + 13 Google/system apps (Gmail, Maps, Photos, Google app, Assistant, Calendar, Chrome, Drive/Docs editors, YouTube, YouTube Music, Play Store, Google Contacts, TTS, TalkBack, Android System Intelligence, Safety Hub). | 121 `Success` (first loop + system loop), 69G -> ~18G |
| 3. Accounts | Cleared GMS/GSF data, set `auto_sync=0`, removed `accounts_ce.db` / `accounts_de.db` (all 14 accounts cleared). | 0 accounts after reboot |
| 4. Comms | Call log 939 rows, SMS 794, MMS 501, contacts; cleared contacts/dialer/messaging/phone app data; clipboard null; recent tasks/images cleared; logcat, ANR, tombstones, dropbox cleared. | 0 rows each (`No result found`), logs empty |
| 5. Residual | Termux home contents (old data, caches, downloads), Gboard data (763M), download provider history, `/data/backup` staging, `.transforms` picker caches, Wi-Fi list reduced from 22 saved networks to `HOME_WIFI` only, WhatsApp re-removed. | 13G used total |

### What is left on purpose

- Magisk (`com.topjohnwu.magisk`) and Termux (`com.termux`, home folder
  empty; its `usr` tools stay, 1.94G total app data). Termux kept to run
  the local AI node; remove it with `pm uninstall --user 0 com.termux` if
  not needed.
- `/data/local/tmp`: `llama/` 410 MB, `models/` 1,033 MB, `mp/` 28 MB,
  `dalvik-cache/` 7 KB. Untouched as asked.
- `/data/adb/service.d/99-tuning.sh` (618 B), cpusets still `3-7`.
- System packages for boot and use: `com.motorola.launcher3`,
  `com.android.systemui`, `com.android.settings`, `com.android.phone`,
  `com.google.android.dialer`, `com.google.android.apps.messaging`,
  `com.google.android.gms`, `com.google.android.gsf`,
  `com.google.android.inputmethod.latin` (keyboard, data cleared),
  `com.google.android.webview`, `com.google.android.networkstack*`,
  `com.google.android.captiveportallogin`, permission controller, MediaProvider.
- Wi-Fi network `HOME_WIFI` (network id 17); all 21 other saved networks forgotten.
- Verizon mobile service works (`IN_SERVICE` voice and data).
- System app data rebuilt after clear: Messaging 152 MB (145 MB of
  `datadownload` app resources, no messages), Gboard 129 MB, GMS 26 MB.
- Kept on disk only, not published: `rescue/debloat/logs/` raw logs and `PERSONAL-DATA.md` (they list personal apps, accounts and data).

### Health checks after each batch

Every check passed (`logs/personal-check-after-media-apps.txt`,
`logs/personal-final-verify.txt`, plus the check in the step 4 run):
`boot_completed=1`, home focus `CustomizationPanelLauncher`, root
`uid=0(root) context=u:r:magisk:s0`, Wi-Fi connected to "HOME_WIFI", Verizon
voice+data `IN_SERVICE`, launcher/SystemUI/Settings/Phone/Dialer/Messaging
enabled, Magisk `31100`.

Notes:
- WhatsApp is a preinstall at
  `/product/preinstall/facebook-whatsapp/facebook-whatsapp.apk`. It came
  back after the first reboot, so it was uninstalled again. After the next
  reboot `pm list packages -3` showed only Magisk and Termux.
- Removing accounts was needed via the accounts databases because
  `cmd account` has no remove command and there is no `sqlite3` on the phone.
  `restore.sh` cannot restore accounts, message history, Wi-Fi passwords, or
  deleted files; those need new sign-ins and data.
- Contacts app and its provider data were cleared; call log/SMS/MMS return
  `No result found`.

### Exact commands to redo

Run on Fedora (host with adb), from the repo folder:

```sh
export PATH="$HOME/platform-tools:$PATH"
A="adb -s PHONE_SERIAL"

# 0. inventory first (saves to logs/personal-inventory-raw*.txt)
ssh -o BatchMode=yes -i ~/.ssh/your-key user@fedora-host 'sh -s' < rescue/debloat/inventory-remote.sh > rescue/debloat/logs/personal-inventory-raw.txt
ssh -o BatchMode=yes -i ~/.ssh/your-key user@fedora-host 'sh -s' < rescue/debloat/inventory-remote2.sh > rescue/debloat/logs/personal-inventory-raw2.txt

# 1. media
ssh -o BatchMode=yes -i ~/.ssh/your-key user@fedora-host 'sh -s' < rescue/debloat/wipe-media-remote.sh

# 2. clear old app data, uninstall user apps except Magisk and Termux, uninstall Google apps
ssh -o BatchMode=yes -i ~/.ssh/your-key user@fedora-host 'sh -s' < rescue/debloat/wipe-apps-remote.sh

# 3. accounts and sync (reboots the phone)
ssh -o BatchMode=yes -i ~/.ssh/your-key user@fedora-host 'sh -s' < rescue/debloat/wipe-accounts-remote.sh

# 4. calls, SMS/MMS, contacts, clipboard, recents, logs
ssh -o BatchMode=yes -i ~/.ssh/your-key user@fedora-host 'sh -s' < rescue/debloat/wipe-comm-remote.sh

# 5. residual personal data, Termux home, Wi-Fi list (keeps HOME_WIFI only)
ssh -o BatchMode=yes -i ~/.ssh/your-key user@fedora-host 'sh -s' < rescue/debloat/wipe-residual-remote.sh

# 6. verify
ssh -o BatchMode=yes -i ~/.ssh/your-key user@fedora-host 'sh -s' < rescue/debloat/verify-personal-remote.sh
```

Key direct commands used:

```sh
# media
su -c 'rm -rf /data/media/0/DCIM/* /data/media/0/Pictures/* /data/media/0/Movies/* /data/media/0/Download/* /data/media/0/Documents/* /data/media/0/Music/* /data/media/0/Android/data/* /data/media/0/Android/media/* /data/media/0/Android/obb/*'
# apps
pm clear --user 0 <pkg>
pm uninstall --user 0 <pkg>
# accounts
su -c 'rm -f /data/system_ce/0/accounts_ce.db* /data/system_de/0/accounts_de.db*' && reboot
settings put global auto_sync 0
# comms
su -c 'content delete --uri content://call_log/calls'
su -c 'content delete --uri content://sms'
su -c 'content delete --uri content://mms'
# wifi: keep TI (id 17), forget others
cmd wifi list-networks
cmd wifi forget-network <id>
# termux home
su -c 'rm -rf /data/data/com.termux/files/home/* /data/data/com.termux/files/home/.[!.]*'
```

## Restore

Run on the host that owns the phone's USB (for example Fedora):

```sh
sh rescue/debloat/restore.sh --list   # prints 180 actions, changes nothing
sh rescue/debloat/restore.sh          # re-installs 177 packages and puts the 3 settings back
adb -s PHONE_SERIAL reboot
```

`restore.sh` runs `cmd package install-existing <pkg>` for each removed
package and restores the three animation settings (`1.0`, `1.0`, delete
`animator_duration_scale`). It lists 177 packages: 59 from the first debloat
batches and 118 from the personal data wipe. Accounts, messages, call log,
contacts, Wi-Fi passwords, and deleted files are not restored. The full
restore run was not executed because it would undo the changes.

Tuning: the only kept kernel change is the cpuset boot script. Remove it
from a shell and reboot:

```sh
adb -s PHONE_SERIAL shell "su -c 'rm /data/adb/service.d/99-tuning.sh'"
adb -s PHONE_SERIAL reboot
```

A copy is saved as `rescue/debloat/99-tuning.sh`. No other tuning setting
persisted; the memory, I/O, and logging tests were reverted.

Tests: `sh tests/run-all.sh` exited 0 on this PC (267 assertions, 4 suites,
all green) after both batches and again after the tuning tests and report
updates. No existing rescue script was changed.

## What broke and was fixed

- After batch 2, the 25 Motorola packages came back installed at the next boot.
  Cause: package state is saved about 10 s after a change; the batch script
  rebooted immediately after the uninstalls. Batch 2 was redone and the script
  waited 20 s before the reboot. After the reboot the count stayed at 493
  installed packages and the batch 2 packages stayed `installed=false`. No
  restore of the packages was needed.
- Voice registration shows `OUT_OF_SERVICE` for up to about 3 minutes after
  each boot, then becomes `IN_SERVICE` on LTE with data in service. This
  happened before and after every batch and is not caused by the removals.
- No bootloop, no lost Wi-Fi, no lost ADB, no lost root, and no dialer/SMS
  break after any batch. Each batch check showed home screen focus
  (`CustomizationPanelLauncher`), Wi-Fi connected to "HOME_WIFI", Verizon
  `IN_SERVICE`, Magisk `31100`, and root `uid=0(root)`.

## What is left (next batch)

- The four protected packages above cannot be changed with `pm` or as root.
  Another route would need a Magisk module or a system file change; that was
  not done.
- Moto leftovers kept for a later decision: `com.motorola.iotservice`
  (Moto Buds/Tag accessory service), `com.motorola.sstservice` (Spatial
  Sound), `com.motorola.nfwlocationattribution`, security apps
  (`securityhub*`, `motosecurecore`, `revoker.services`, `motosignature*`),
  `com.motorola.hce`, `com.motorola.contacts.preloadcontacts(+overlay.vzw)`,
  `com.motorola.systemui.desk`, `com.motorola.setup`,
  `com.motorola.android.provisioning`.
- Google user apps and 107 third-party user apps: removed in the personal
  data wipe below (only Magisk and Termux remain).
- 65 packages already disabled by the stock build (for example Amazon
  App Manager, Facebook, aura.oobe, dti.motorola, cci.usage, YouTube):
  left as-is; real uninstall would be cleanup only.

## Re-measure

```sh
# reboot + 2 min idle + raw dumps
sh rescue/debloat/measure.sh --raw /tmp/measure-next
# check boot, adb, root, Wi-Fi, mobile, launcher
sh rescue/debloat/check.sh --reboot
```

Run both on Fedora with `PATH="$HOME/platform-tools:$PATH"`.
