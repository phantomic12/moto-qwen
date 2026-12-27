# Lowering Android memory use on rtwo (Qwen4-35B-A3B node)

Research date: 2026-12-27. Read-only research only: no package was disabled,
no setting was written, no process was killed, and the phone was not rebooted.
Read-only `adb` dumps were taken on the PC over USB from `ZY22JH55BV`
(Android 16, build `W1TRS36H.56-13-1-5`, slot `_b`, Magisk 31100, screen off,
adb uid 2000). The phone runs a Blood engine server on `:8090`
(`qwen4-chat-server` -> `qwen4_stack_16k_cache`) and, as measured below, still
has the older llama.cpp stack from the boot-ai script running on `:8080` /
`:8000`.

Everything marked **measured** is in this turn's dump or in the named repo
report. Numbers marked **derived** are arithmetic on measured counters.
Numbers marked **estimate** are not measured on rtwo.

---

## 0. Short answer

| Rank | Change | Main gain | Root / screen tap |
|---:|---|---|---|
| 1 | Stop the stale `llama-server-pager` `:8080` + `boot-ai-proxy` `:8000` stack (1.93 GiB in zram swap) | **~1.39 GiB** RAM (derived from VmSwap and ZRAM) | Root (kill) via boot script; no screen tap |
| 2 | Disable/force-stop the headless user apps: Messaging (+RCS), Gboard (+train), Dialer, Settings, Launcher | **~499 MiB** PSS measured (MemAvailable gain lower) | No root; no screen tap |
| 3 | Cut cached-app cap (`max_cached_processes` 32 -> 6) + `am kill-all` + disable the remaining small background apps (Health Connect, Calendar, AR Core, carrier/Moto extras) | **~200-350 MiB** (estimate; 499 MiB cached PSS measured today) | No root for the settings; no screen tap |

Expected total: about **1.9-2.1 GiB** more free RAM (derived + measured PSS,
before real-session verification). The 1.39 GiB for item 1 assumes the stale
server is not needed. If the `:8080` stack must stay, item 1 is 0 and the total
drops to about 0.5-0.7 GiB.

The 3 changes in one line each:

1. Stop the unused `llama-server-pager` on `:8080` (its 1.93 GiB sits in zram
   swap and costs ~1.39 GiB of physical RAM).
2. Disable and stop the no-screen user stack: `com.google.android.apps.messaging`
   (+`:rcs`), `com.google.android.inputmethod.latin` (+`:train`),
   `com.google.android.dialer`, `com.android.settings`, `com.motorola.launcher3`.
3. Lower Android's cached-process cap to 6-8, run `am kill-all`, and disable
   the small background apps that still start by themselves.

Safe order: (1) stale server stack first (biggest, reversible), then one app
group at a time with a check after each, then the cached-process cap and small
background apps, then optional root-only items. Do not touch zram size,
swappiness, `vfs_cache_pressure` or `min_free_kbytes`; the tested ones were
worse or had no gain (`rescue/debloat/REPORT.md`).

---

## 1. What uses RAM today

### 1.1 Measured state (2026-12-27 03:43 UTC, idle after a prior session)

Phone uptime was 185,294 s (~51.5 h), load average `0.42 0.48 0.48`. No
request was active during the dump (the server process was sleeping).
The 36 app processes (`u0_a*`) were running; 365 packages were enabled, 83
disabled, 3 third-party apps (Magisk, MotoQwen, Termux).

| Counter | Value | Note |
|---|---:|---|
| `MemTotal` | 7,479,660 kB = **7.13 GiB** | fixed |
| `MemAvailable` | 2,740,828 kB = **2,676.6 MiB** | today's idle, see stale swap below |
| `MemFree` | 264,132 kB = 257.9 MiB | |
| `Cached` | 2,708,584 kB = 2,645.1 MiB | includes mapped model pages |
| `SwapTotal` / `SwapFree` | 5,609,740 / 2,763,924 kB | swap used **2,845,816 kB = 2,779 MiB** |
| `dumpsys meminfo` ZRAM | **2,100,812K physical** for 2,820,984K swap | zram is RAM, not free |
| `dumpsys meminfo` Total RAM | 7,479,660K (status normal) | |
| Free RAM | 2,146,632K = 499,508K cached PSS + 1,333,192K cached kernel + 313,932K free | |
| Used RAM | 5,462,595K = 4,528,879K used PSS + 933,716K kernel | |
| Lost RAM | 580,658K | |
| DMA-BUF / GPU | 145,100K / 170,124K | graphics |
| `dumpsys` Tuning line | `256 (large 512), oom 322,560K, restore limit 107,520K (high-end-gfx)` | framework limits |
| `activity_manager_constants` | `max_cached_processes=32`, `mCustomizedMaxCachedProcesses=60` | |
| `cached_apps_freezer` | `null` (not set) | `freezer_cutoff_adj=900` |
| `ro.config.low_ram` | empty (not a low-RAM build) | |
| `dalvik.vm.heapsize` / `heapgrowthlimit` | `512m` / `256m` | read-only props |
| `zram_enabled` | 1 | |
| `zram0` size / comp_algorithm | 5,744,377,856 B lz4 (from REPORT) | uid 2000 cannot read sysfs |
| `vm.swappiness` / `vfs_cache_pressure` | 100 / 100 (from REPORT) | uid 2000 gets permission denied |

**Important comparison:** the live 8-turn session recording for this task had a
minimum `MemAvailable` of **3,082 MiB**. Today's *idle* `MemAvailable` is
**2,676.6 MiB**, lower than that session minimum. The cause is visible below:
the old llama.cpp server (`pid 6848`) is completely swapped out into zram
(1,931,952 kB VmSwap), and zram physical use is 2,100,812K. That swapped
process alone accounts for about 68% of the swap in use (`derived`:
1,931,952 / 2,820,984) and about **1.39 GiB of physical RAM**. Freeing it
should raise idle `MemAvailable` well above today's value.

### 1.2 Top RAM users at idle (measured, `dumpsys meminfo`)

`dumpsys meminfo` prints swap PSS in the per-process total. For `pid 6848`
that is the whole 1,931,927K; `/proc/6848/status` shows `VmRSS 368 kB`,
`VmSwap 1,931,952 kB`, `RssAnon 0`, `RssFile 44 kB`. It is not resident; it is
zram storage.

| Process | pid | PSS (K) | MiB | What it is |
|---|---:|---:|---:|---|
| `llama-server-pager` | 6848 | 1,931,927 | 1,886.6 | old boot-ai llama.cpp server on `:8080`, **swapped out** |
| `qwen4_stack_16k_cache` | 21247 | 1,080,873 | 1,055.5 | live Blood child on `:8090` (975 MiB RssFile = model page cache; 5 MiB anon; 100 MiB swap) |
| `system_server` (`system`) | 2990 | 255,651 | 249.7 | framework |
| `com.android.systemui` | 3971 | 172,457 | 168.4 | persistent |
| `com.google.android.apps.messaging` | 24133 | 131,193 | 128.1 | cached app |
| `vendor.qti.camera.provider-service_64` | 1958 | 109,008 | 106.5 | camera provider HAL |
| `com.google.android.dialer` | 26421 | 82,994 | 81.0 | cached app |
| `com.android.settings` | 24881 | 76,608 | 74.8 | cached app |
| `surfaceflinger` | 2094 | 71,126 | 69.5 | graphics |
| `com.google.android.inputmethod.latin:train` | 24895 | 70,629 | 69.0 | Gboard training process |
| `com.topjohnwu.magisk:root:0` | 24546 | 69,470 | 67.8 | root shell held by the app |
| `com.google.android.inputmethod.latin` | 24029 | 54,677 | 53.4 | Gboard |
| `com.google.android.apps.messaging:rcs` | 24030 | 47,752 | 46.6 | Messaging RCS |
| `com.motorola.launcher3` | 23623 | 47,280 | 46.2 | launcher |
| `zygote` | 1678 | 39,468 | 38.5 | ART |
| `com.android.phone` | 4307 | 38,425 | 37.5 | telephony |
| `com.google.android.permissioncontroller` | 25493 | 28,540 | 27.9 | system app |
| `com.google.android.providers.media.module` | 5158 | 27,306 | 26.7 | persistent |
| `qcrilNrd` (x2) | 2761, 2898 | 25,106 + 11,878 | 36.1 | modem RIL |
| `com.android.bluetooth` | 4149 | 19,138 | 18.7 | bluetooth |
| `com.google.android.ext.services` | 30516 | 17,647 | 17.2 | ExtServices (visible) |
| `com.motorola.coresettingsext` | 27184 | 17,166 | 16.8 | Moto settings ext |
| `com.motorola.ccc.ota` | 26043 | 16,087 | 15.7 | Moto OTA |
| `com.android.networkstack.process` | 4166 | 15,049 | 14.7 | persistent |
| `android.process.acore` | 26638 | 14,490 | 14.2 | contacts provider |
| `android.process.media` | 26419 | 13,766 | 13.4 | media/download provider |
| `com.google.android.healthconnect.controller` | 26546 | 12,360 | 12.1 | Health Connect |
| `com.motorola.msimsettings` | 23997 | 11,999 | 11.7 | SIM settings |
| `com.motorola.ccc` (`ccc.devicemanagement`) | 23995 | 11,920 | 11.6 | Moto device management |
| `media.metrics` / `media.swcodec` / `media.extractor` / `mediaserver64` | | 11,838 / 11,195 / 10,513 / 12,882 | 45.3 | media stack |
| `com.qti.qcc` | 27663 | 10,838 | 10.6 | QTI QCC |
| `com.topjohnwu.magisk` | 24524 | 10,768 | 10.5 | Magisk app |
| `com.google.android.carrier` | 29916 | 10,491 | 10.2 | carrier settings |
| `android.hardware.wifi@1.0-service` | 1824 | 10,032 | 9.8 | wifi HAL |
| `.qtidataservices` / `org.codeaurora.ims` / `com.qti.phone` / `.dataservices` | | 9,633 / 9,074 / 8,537 / 7,488 | 34.0 | telephony/IMS |
| `com.android.providers.calendar` | 28070 | 8,093 | 7.9 | calendar provider |
| `webview_zygote` | 4048 | 7,750 | 7.6 | ART/WebView |
| `adbd` | 27916 | 7,537 | 7.4 | adb |
| `com.android.nfc` | 4235 | 7,521 | 7.3 | NFC (`mState=off`) |
| `com.android.se` | 4253 | 5,112 | 5.0 | secure element |
| `com.motorola.hce` | 4270 | 4,927 | 4.8 | NFC payments |
| `com.thundercomm.ar.core` | 23996 | 5,488 | 5.4 | ARCore vendor service |
| `com.android.providers.media.module` | 5158 | 27,306 | 26.7 | media provider |
| `com.google.android.apps.messaging:rcs` etc. | | | | see above |

Other measured groups (PSS from the same dump):

| Group | Processes | PSS (K) | MiB |
|---|---|---:|---:|
| OOM Native | all native processes incl. both model servers | 3,787,511 | 3,698.7 |
| System | `system_server` | 255,651 | 249.7 |
| Persistent | SystemUI, phone, bluetooth, nfc, se, networkstack, etc. | 333,497 | 325.7 |
| Persistent Service | provider services | 52,009 | 50.8 |
| Visible | ExtServices, launcher, etc. | 64,927 | 63.4 |
| Perceptible / Perceptible Low | Moto services, cached services | 102,429 / 29,407 | 100.0 / 28.7 |
| Cached | Messaging, Dialer, Settings, Gboard, calendar, health, etc. | **499,508** | **487.8** |
| Total PSS by category: Dalvik + Dalvik Other + `.dex` + `.art` + `.oat` | ART across processes | 123,726 + 44,739 + 92,837 + 81,697 + 12,877 | 347.5 |
| Graphics | `surfaceflinger` 71,126 + display composer 14,780; GPU 170,124; EGL mtrack 103,812 | | see table |

### 1.3 What is already gone or disabled (do not redo)

From `rescue/debloat/REPORT.md` (2026-12-21) and today's read-only package
check:

- Uninstalled for user 0 or disabled: **177 packages** in the two debloat
  batches and the personal wipe, then 20 more disabled in the round-2 trim.
  Today `pm list packages -d` has **83** packages, including
  `com.google.android.gms`, `com.google.android.setupwizard`,
  `com.google.android.as.oss`, `com.motorola.securityhub`,
  `com.motorola.camera3`, `com.android.settings.intelligence`,
  `com.google.android.apps.wallpaper`, `com.google.android.euicc`,
  `com.google.android.cellbroadcastreceiver`, `com.motorola.omadm.vzw`,
  `com.verizon.mips.services`, `com.android.devicelockcontroller`,
  `com.motorola.vzw.pco.extensions.pcoreceiver`,
  `com.motorola.carriersettingsext`, and the carrier/launcher overlays.
- Not present at all today: `com.google.android.apps.wellbeing` (Digital
  Wellbeing), `com.google.android.apps.turbo` (Device Health Services),
  `com.google.android.as` (Android System Intelligence), and the Google
  user apps (Gmail, Maps, Photos, Google app, Assistant, Calendar app,
  Chrome, Drive, YouTube, Play Store, Contacts, TTS, TalkBack, Safety Hub).
- Third-party packages today: only `com.topjohnwu.magisk`,
  `com.phantomic12.motoqwen`, `com.termux`.
- Already applied: animation scales 0, cpuset boot script
  `/data/adb/service.d/99-tuning.sh` (`foreground`/`top-app` = 3-7,
  `background`/`system-background` = 0-2), and the boot-ai script
  `/data/adb/service.d/91-boot-ai.sh` (hotspot, old `:8080` server, proxy,
  watchdog). `su` from adb needs a screen tap (absent screen); the Magisk
  boot scripts and the MotoQwen app already have root.

### 1.4 Notes by category (what the task asked to check)

| Category | Measured today / repo facts | Can be cut? |
|---|---|---|
| `system_server` / framework | 255,651K PSS, 403,928K RSS; 4,528,879K total used PSS | no; don't touch |
| Google Play Services | `com.google.android.gms` disabled today (not in PSS list); `com.google.android.gsf` enabled but not in top list | already done |
| Motorola / carrier / Moto extras | `coresettingsext` 17,166; `ccc.ota` 16,087; `ccc` 11,920; `msimsettings` 11,999; `carrier` 10,491; `sstservice` 4,965; `thermalservice` 5,549; `nrmodemservice` 6,089; `process.system` 5,565; `process.slpc` 4,775; `hce` 4,927 | small items; some are protected (`ccc.ota`, `ccc.devicemanagement`, `installer`, `paks.notification` gave `Failure: package is non-disable` in REPORT) |
| Digital Wellbeing / Device Health | uninstalled for user 0 / not present | done |
| Logs and metrics | `statsd` 4,540; `logd` 3,938; `traced` 2,408; `traced_probes` 2,491; `tombstoned` 1,437 | tested and reverted in REPORT L1; no proven gain (~16 MiB total) |
| ART / virtual machines | Dalvik + Dalvik Other + dex/art/oat = **347.5 MiB**; `zygote` 39,468 + `zygote64` 5,458 + `webview_zygote` 7,750; `qcrosvm` 6,441 | fewer apps = less ART; per-app heapsize is not the idle driver |
| Graphics | `surfaceflinger` 71,126; display composer 14,780; GPU 170,124K; EGL mtrack 103,812K; Gfx dev 17,312K | screen is off; cannot cut much without ROM work |
| Media / audio | `mediaserver64` 12,882; `media.metrics` 11,838; `media.swcodec` 11,195; `media.extractor` 10,513; `media.hwcodec` 7,376; `audioserver` 14,392; audio HAL 17,594; `media.codec` 2,670; `media.audio.qc.codec` 2,939; `dolby` 6,208 | some are native services with no per-user package; stopping needs root and is unproven |
| Camera | `vendor.qti.camera.provider-service_64` **109,008K**; `cameraserver` 7,222K; camera external HAL 4,048K; camera desktop 2,164K; `com.motorola.camera3` already disabled | big root-only target; camera HAL stays up even with camera3 disabled |
| NFC | `com.android.nfc` 7,521K (`mState=off`); `com.android.se` 5,112K; `com.motorola.hce` 4,927K | ~17 MiB, low risk if NFC not used |
| Phone / telephony | `com.android.phone` 38,425; `qcrilNrd` 36,984; `qti.qcc` 10,838; `ims` 9,074; `qti.phone` 8,537; `dataservices` 7,488; `imsdaemon` 6,104; `netmgrd` 6,744; `msimsettings` 11,999; `carrier` 10,491; `nrmodemservice` 6,089 | **Verizon is IN_SERVICE today** (voice+data LTE); cutting ~150 MiB breaks calls/SMS/data; do not do unless Yoav chooses offline |
| Bluetooth | `com.android.bluetooth` 19,138K; `aptxmode` 5,460K; BT HALs ~4,000K | ~25-30 MiB; state ON (`bluetooth_manager enabled: true`), no clients connected |
| Location | `com.qualcomm.location` 5,614; GNSS HAL 5,743; `xtra-daemon` 4,229; `lowi-server` 2,181; `loc_launcher` 1,148; `qsap_location` 1,432 | ~17-20 MiB; app can be disabled, vendor HAL services need root |
| Print / backup | `com.android.printspooler`, `com.google.android.printservice.recommendation`, `calllogbackup`, `sharedstoragebackup`, `backupconfirm`, `wallpaperbackup` are installed/enabled but **not running** today (0 PSS) | disable now to stop future starts; measured idle gain 0 |
| App standby / preload / cached apps | `app_standby_enabled=1`; 36 app processes; **cached PSS 499,508K**; `max_cached_processes=32`; launcher is home; Messaging/Gboard/Dialer/Settings/Calendar/Health cached | lower cap + disable default apps = the real win |
| Kernel zram / swap | swap total 5.35 GiB, used 2.78 GiB, ZRAM physical 2.05 GiB; swappiness 100; vfs_cache_pressure 100; `persist.lmk.debug=true`; `ro.lmk.use_moto_strategy=true`; `ro.lmk.filecache_min_kb=300000` | tested zram/swappiness/vfs changes in REPORT: worse or none; see section 3 |
| `min_free_kbytes`, dirty ratios | uid 2000 gets `Permission denied` on `/proc/sys/vm/*`; root only; no rtwo measurement | leave stock |

### 1.5 During a live session (what is known and what to capture)

This turn did not start an inference request (that would change the phone's
state and write KV cache files), so no new during-session dump was taken.
Facts on record:

- This task's live 8-turn session: minimum `MemAvailable` **3,082 MiB**.
- Today's idle snapshot: `qwen4_stack_16k_cache` (`pid 21247`) has
  `VmHWM` 3,014,564 kB = **2,944 MiB** peak RSS, `VmRSS` 980,888 kB, `VmSwap`
  99,740 kB, `RssAnon` 5,160 kB, `RssFile` 975,392 kB, `oom_score_adj -1000`,
  uid 2000, 4 threads.
- Its parent `qwen4-chat-server` (`pid 21240`) is 1,436 KiB RSS,
  `oom_score_adj -1000`, listens on `:8090`.
- The repo's 16k/32k/64k/128k KV measurements (see section 4) and the boot-ai
  4k/8k page-chat tests are the only other session-scale numbers.

Capture this on the next real session (read-only; do not run these while the
phone is serving if you want an idle table):

```sh
S=ZY22JH55BV
# Find the live Blood server pid (and confirm the old llama server pid)
adb -s $S shell 'ps -A -o PID,PPID,USER,RSS,NAME | grep -E "qwen4|llama|chat-server"'
PID=$(adb -s $S shell pidof qwen4_stack_16k_cache | tr -d '\r')

# Idle and during-session snapshots (run the same block at least twice)
adb -s $S shell 'cat /proc/meminfo' > meminfo.txt
adb -s $S shell 'dumpsys meminfo' > dumpsys-meminfo.txt
adb -s $S shell 'ps -A -o PID,USER,RSS,NAME --sort=-RSS' > ps.txt
adb -s $S shell 'dumpsys activity lru' > activity-lru.txt
adb -s $S shell 'dumpsys procstats --hours 3' > procstats.txt
adb -s $S shell "cat /proc/$PID/status; cat /proc/$PID/smaps_rollup; cat /proc/$PID/oom_score_adj" > model-pid.txt

# Sample every 5 s during the 8-turn session and keep the minimum
adb -s $S shell 'while :; do awk "/^MemAvailable|^MemFree|^SwapFree|^SwapTotal/ {printf \"%s %s %s | \", \$1,\$2,\$3}"; echo; sleep 5; done' > session-meminfo.log

# LMK kills and restart reason
adb -s $S shell 'logcat -d -b all | grep -iE "lmkd|lowmemorykiller|Killing" | tail -50' > lmk.log
```

Fill this template from the two states (numbers in MiB):

| Metric | Idle today | Live 8-turn session (min) |
|---|---:|---:|
| `MemAvailable` | 2,676.6 (measured) | 3,082 (recorded; not re-run) |
| `MemFree` | 257.9 (measured) | to capture |
| `Cached` | 2,645.1 (measured) | to capture |
| Swap used (`SwapTotal - SwapFree`) | 2,779 (measured) | to capture |
| ZRAM physical used | 2,051.6 (measured) | to capture |
| `system_server` PSS | 249.7 (measured) | to capture |
| `qwen4_stack_*` PSS / RSS / VmHWM | 1,055.5 PSS / 957.9 RSS / 2,944 HWM (measured) | to capture |
| Old `llama-server-pager` PSS / VmSwap | 1,886.6 / 1,886.7 (measured) | to capture |
| Top 5 app PSS | Messaging 128.1, camera HAL 106.5, Dialer 81.0, Settings 74.8, surfaceflinger 69.5 (measured) | to capture |
| Cached PSS | 487.8 (measured) | to capture |
| LMK kills | to capture | to capture |

---

## 2. Ranked changes (package and setting level)

Measurement method for every row: take the read-only dumps in section 1.5,
change one group, wait, take them again. Compare `MemAvailable`, swap used,
ZRAM physical used, total used PSS from `dumpsys meminfo`, and a real 8-turn
session minimum. In the 2026-12-21 debloat, `dumpsys` used PSS fell 280 MiB in
one batch while `MemAvailable` only rose 51 MiB, because page cache/free
fields moved (`rescue/debloat/REPORT.md`). Treat PSS numbers as the upper
bound of the gain, not as guaranteed `MemAvailable`.

| # | Change | Package / setting | Expected saved | Measured or estimate | Risk / what breaks | Undo | Root / tap |
|---:|---|---|---|---|---|---|---|
| 1 | Stop the stale `:8080` llama.cpp stack | kill `llama-server-pager` (pid 6848, 24 threads), `boot-ai-proxy` (6870), watchdog (7002). Boot script: `/data/adb/service.d/91-boot-ai.sh` (root-owned; not readable by uid 2000). Keep `:8090` `qwen4-chat-server` + `qwen4_stack_16k_cache`. | **~1,393 MiB** physical RAM from zram (1,931,952 kB `VmSwap` of 2,820,984 kB swap, ZRAM 2,100,812K) + 0.4 MiB RSS | **Derived** from measured VmSwap, ZRAM and smaps; not tested by killing | If the `:8080` chat page/llama fallback is still used, that path stops. Killing only the child makes the watchdog restart it 3x/hour then stop. Hotspot and adb-TCP also come from `91-boot-ai.sh`; if you remove the whole script, they stop at next boot. | Reboot (boot-ai script restarts the stack) or run `/data/local/tmp/boot-ai/boot-ai.sh` as root. Do not delete the script unless you arrange replacement for hotspot + adb-tcp. | **Root** (processes are root; kills must come from an already-rooted boot script/app). No screen tap. |
| 2.1 | Messaging + RCS | `com.google.android.apps.messaging`, `com.google.android.apps.messaging:rcs` | **174.8 MiB** PSS (131,193K + 47,752K) | **Measured** idle PSS | SMS/MMS/RCS stops; no screen so no messages UI needed. Check `com.android.mms` not needed. | `pm enable --user 0 com.google.android.apps.messaging` (or `cmd package install-existing` if uninstalled) | No root, no tap |
| 2.2 | Gboard + training | `com.google.android.inputmethod.latin` (`:train` too) | **122.4 MiB** PSS (54,677K + 70,629K) | **Measured** idle PSS | No on-screen keyboard. adb shell and the server do not need it. A screen reconnect would have no IME until re-enabled. | `pm enable --user 0 com.google.android.inputmethod.latin`; `am force-stop` | No root, no tap |
| 2.3 | Dialer | `com.google.android.dialer` | **81.0 MiB** PSS (82,994K) | **Measured** idle PSS | Call UI gone; `com.android.phone` (telephony stack) still runs unless also cut; emergency calling UI gone (keep if phone must make calls). | `pm enable --user 0 com.google.android.dialer` | No root, no tap |
| 2.4 | Settings UI | `com.android.settings` | **74.8 MiB** PSS (76,608K) | **Measured** idle PSS | Settings UI gone; adb `settings`/`cmd` still work; recovery UI harder if the phone needs manual screen use. Some boot/check scripts launch Settings as a test (`measure.sh`), so measurement runs will fail to launch it. | `pm enable --user 0 com.android.settings` | No root, no tap |
| 2.5 | Launcher | `com.motorola.launcher3` | **46.2 MiB** PSS (47,280K) | **Measured** idle PSS | Home goes to `FallbackHome`; `rescue/flash.sh` capture step waits for a launcher window to focus, and `measure.sh` waits for launcher focus; boot itself still reaches `sys.boot_completed=1`. Keep if flash captures matter. | `pm enable --user 0 com.motorola.launcher3` | No root, no tap |
| 3.1 | Lower cached-process cap | `settings put global activity_manager_constants max_cached_processes=6` (today 32; stock `mCustomizedMaxCachedProcesses=60`). Alternate if supported: `device_config put activity_manager max_cached_processes 6`. | **150-300 MiB** (estimate) from the 487.8 MiB cached PSS pool; today's top cached 5 alone are 499 MiB before adb overhead | **Estimate**; pool measured | Cached apps are killed sooner and start colder; no user-visible cost on a headless node, but processes may respawn and add churn. If `device_config put` is refused on production, use the `settings` key and check `dumpsys activity settings`. | `settings delete global activity_manager_constants` (or `device_config delete activity_manager max_cached_processes`) | No root, no tap |
| 3.2 | One-shot kill of all cached processes | `am kill-all` (shell can do it) | Frees whatever is cached now; ~0.5 GiB cached PSS is the ceiling | **Measured** cached PSS 487.8 MiB; effect after one command not tested | Background apps restart later when needed; no persistent state change. | nothing to undo | No root, no tap |
| 3.3 | Health Connect | `com.google.android.healthconnect.controller` | **12.1 MiB** PSS (12,360K) | **Measured** idle PSS | Health data APIs unavailable; unused on this node. | `pm enable --user 0 ...` | No root, no tap |
| 3.4 | Calendar provider | `com.android.providers.calendar` | **7.9 MiB** PSS (8,093K) | **Measured** idle PSS | Calendar data provider unavailable; no calendar app left. | `pm enable --user 0 com.android.providers.calendar` | No root, no tap |
| 3.5 | ExtServices | `com.google.android.ext.services` | **17.2 MiB** PSS (17,647K) | **Measured** idle PSS | System intelligence/autofill helpers; may restart via apex; uninstall for user 0 may be refused for apex modules. Test with `pm disable-user --user 0`. | `pm enable --user 0 ...` | No root, no tap |
| 3.6 | ARCore vendor service | `com.thundercomm.ar.core` | **5.4 MiB** PSS (5,488K) | **Measured** idle PSS | AR features unavailable; unused. | `pm enable --user 0 com.thundercomm.ar.core` | No root, no tap |
| 3.7 | Moto / carrier extras | `com.motorola.coresettingsext` (16.8), `com.motorola.msimsettings` (11.7), `com.google.android.carrier` (10.2), `com.motorola.ccc.ota` (15.7), `com.motorola.ccc` (11.6), `com.motorola.sstservice` (4.9), `com.motorola.hce` (4.8) | ~70-75 MiB PSS total | **Measured** idle PSS | `ccc.ota`, `ccc.devicemanagement` refused disable in REPORT (`package is non-disable`); try only the ones that accept it. OTA stops; SIM/carrier settings may affect mobile service; `sstservice` is Spatial Sound, `hce` is NFC payments. | `pm enable --user 0 <pkg>` | No root, no tap |
| 3.8 | Contacts provider + media/download helpers | `android.process.acore` (14.2), `android.process.media` (13.4) | ~27.6 MiB PSS (two processes share names; PSS is per process) | **Measured** idle PSS | Contacts sync/legacy providers and Download/Media provider stop; adb file push to `/data/local/tmp` does not need them; app installs may. Keep `com.google.android.providers.media.module` (26.7 MiB, persistent, needed for media/file providers). | `am force-stop` / `pm enable`; they may restart from their providers | No root, no tap |
| 4.1 | Bluetooth stack | `com.android.bluetooth` (18.7), `com.bluetooth.aptxmode` (5.3), BT HALs (~4) | ~26 MiB PSS | **Measured** PSS | No Bluetooth audio/input; hotspot and Wi-Fi are unaffected. Must re-enable for a BT keyboard/audio. | `pm enable --user 0 com.android.bluetooth`; `cmd bluetooth_manager enable` | No root, no tap (pm disable) |
| 4.2 | NFC + HCE + secure element | `com.android.nfc` (7.3), `com.motorola.hce` (4.8), `com.android.se` (5.0) | ~17 MiB PSS | **Measured** PSS | No NFC tags/payments; `mState=off` today. `com.android.se` also serves SIM security; risk low-medium on a phone S. | `pm enable --user 0 ...` | No root, no tap |
| 4.3 | Location helpers | `com.qualcomm.location` (5.5); GNSS HAL 5.7, `xtra-daemon` 4.2, `lowi-server` 2.2 are native | ~5.5 MiB app PSS, ~18 MiB if root stops vendor services | **Measured** PSS | Location/GNSS unavailable; emergency location and geofencing stop; no LLM dependency. Vendor HAL stop is unproven and needs root. | `pm enable --user 0 com.qualcomm.location` | App: no root. Vendor HAL: root |
| 4.4 | Print + backup services | `com.android.printspooler`, `com.google.android.printservice.recommendation`, `com.android.calllogbackup`, `com.android.sharedstoragebackup`, `com.android.backupconfirm`, `com.android.wallpaperbackup`, `com.android.bookmarkprovider` | **0 MiB measured today** (not running); prevents future starts | **Measured** 0 idle PSS | Printing/backup/restore intents gone; nothing else. | `pm enable --user 0 <pkg>` | No root, no tap |
| 4.5 | Camera provider (root) | `vendor.qti.camera.provider-service_64` 106.5 MiB + `cameraserver` 7.2 + camera HALS ~6 | **~120 MiB** PSS | **Measured** PSS; stopping not tested | Camera completely gone; the service is a vendor init daemon, so `stop`/`setprop ctl.stop <name>` or a Magisk overlay is needed (service name must be checked in `/vendor/etc/init`). Unproven and can be restarted by init. | reboot; remove overlay | **Root** |
| 4.6 | Telephony / modem stack | `com.android.phone` (37.5), `qcrilNrd` x2 (36.1), `qti.qcc` (10.6), `ims`/`imsdaemon`/`qti.phone`/`dataservices`/`netmgrd` (~38), `msimsettings`/`carrier`/`nrmodemservice` (~28), `se` | **~150-160 MiB** PSS | **Measured** PSS | **Verizon voice+data is IN_SERVICE today** (`mVoiceRegState=0`, `mDataRegState=0`, LTE). Cutting breaks calls, SMS, mobile data and emergency service; do not do on a phone that may need the SIM. Airplane mode (`cmd connectivity airplane-mode enable`) is a reversible no-root test, but it only idles the radio; it does not remove the processes. | `pm enable --user 0 ...` / reboot / `airplane-mode disable` | Mostly **root** for native daemons; app disable no root |
| 5.1 | Magisk root shell held for the app | `com.topjohnwu.magisk:root:0` 67.8 MiB PSS | up to ~68 MiB | **Measured** PSS | Needed if MotoQwen uses root to start/restart the `:8090` server or set `oom_score_adj=-1000`. A boot-script start without a live root shell would avoid it, but the server must keep `-1000`. | app restarts it | Root/app design |
| 5.2 | SystemUI | `com.android.systemui` 168.4 MiB | large, but **not recommended** | **Measured** PSS | Removing SystemUI can break the boot UI, status, adb-over-UI and recovery; docs say keep it. | reboot/re-enable | root/ROM |
| 5.3 | Zram / VM knobs | zram 5.35 GiB lz4, swappiness 100, vfs_cache_pressure 100 | 0 today; zstd unproven | **Measured** worse for 8 GiB+150 and vfs 50 in REPORT | Changing zram resets swap (could lose live swapped pages), needs root, and larger zram + swappiness 150 was worse on every metric. zstd may compress the stale 1.93 GiB better but untested and needs swap reset. | revert props/reboot | **Root** |
| 5.4 | LMK / framework limits | `cmd lmkd` does not exist ("Can't find service"); `ro.lmk.*` are read-only props (`filecache_min_kb=300000`, `use_moto_strategy=true`, `swap_free_low_percentage=10`); `Tuning: 256 (large 512), oom 322,560K, restore 107,520K` | unknown; no rtwo gain shown | **Estimate/unproven** | Changing `ro.lmk.*` needs Magisk `resetprop` + reboot; a wrong limit can make LMK kill the server or apps. Leave alone; protect the server with `oom_score_adj=-1000` (already set). | reboot | **Root** |
| 5.5 | ART heapsize | `dalvik.vm.heapsize=512m`, `heapgrowthlimit=256m` | none proven | **Estimate** | Read-only props; lowering needs root resetprop + reboot and only caps app heaps (346 MiB total ART across all apps); can break apps. No idle driver. | reboot | **Root** |

### Protected packages and root route (for later)

`com.motorola.ccc.ota`, `com.motorola.ccc.devicemanagement`, `com.motorola.installer`,
and `com.motorola.paks.notification` refused both `pm uninstall --user 0` and
`pm disable-user --user 0` (and root disable) in the 2026-12-21 REPORT
(`Failure: package is non-disable`). A Magisk overlay or systemless removal
would be needed. Expected gain is small (~16 MiB `ccc.ota`, ~12 MiB `ccc`,
`installer` not in top PSS; `paks.notification` not running). Risk: OTA/device
management lost, bootloop if an overlay hides a needed service. Keep this
below the no-root changes.

Do not flash or edit `super`; a GSI/custom ROM could remove launcher/SystemUI
and the framework, but needs a wipe and is medium-high risk with no recovery
screen (`docs/phone-boot-ai.md` section 2.2). Not part of this list.

---

## 3. Kernel and system tuning knobs

### 3.1 What uid 2000 can read/write without root

- **Readable**: `/proc/meminfo`, `dumpsys meminfo` (including ZRAM line and
  `Tuning`), `ps`, `/proc/<pid>/status` and `smaps_rollup` for processes owned
  by uid 2000 (the Blood child), `dumpsys activity settings`,
  `dumpsys activity lru`, `getprop` (including all `ro.lmk.*`), `settings get`,
  `pm list packages`, `dumpsys procstats`.
- **Denied to uid 2000**: `/proc/sys/vm/swappiness`, `vfs_cache_pressure`,
  `min_free_kbytes`, `dirty_ratio`, `dirty_background_ratio`, `/proc/swaps`,
  `/sys/block/zram0/disksize`, `/sys/block/zram0/comp_algorithm`,
  `/data/adb/service.d`, `/data/adb/modules`.
- **Writable via adb** (not changed this turn):
  - `pm disable-user --user 0 <pkg>` / `pm enable --user 0 <pkg>` /
    `pm uninstall --user 0 <pkg>` / `cmd package install-existing <pkg>`
  - `am force-stop <pkg>`, `am kill-all`, `am compact <process>` /
    `am compact system` (compaction may shrink RSS a little; not measured)
  - `settings put global activity_manager_constants max_cached_processes=6`
    (read back with `dumpsys activity settings`; undo `settings delete`)
  - `device_config put activity_manager ...` (test permission on production;
    shell may be refused — no write was tested this turn)
  - `settings put global wifi_scan_always_enabled 0` and
    `ble_scan_always_enabled 0` (today both are 1; low RAM effect, reduces
    background scan work; undo `settings put ... 1`)
  - `settings put global always_finish_activities 1` (developer "don't keep
    activities"; only affects apps that still run activities; no screen)
  - `cmd connectivity airplane-mode enable` (reversible; cuts radio work, not
    the persistent telephony processes)
  - `pm trim-caches <bytes>` trims disk cache files, **not RAM**.
- **Needs root** (via Magisk boot script or an already-rooted app; `adb shell
  su` needs a screen tap): `/proc/sys/vm/*`, zram disksize/comp_algorithm,
  `resetprop` for `dalvik.vm.*` and `ro.lmk.*`, stopping vendor HALs (camera,
  GNSS), killing root-owned processes, editing `/data/adb/service.d`, Magisk
  overlays for protected packages.

### 3.2 Values and evidence

| Knob | Current (measured/REPORT) | Action | Why |
|---|---|---|---|
| zram size | 5,744,377,856 B (~5.35 GiB) lz4 | **keep** | 8 GiB zram + swappiness 150 tested worse in REPORT: `MemAvailable` -236 MB idle, used RAM +230 MB, idle CPU 3.3%, slower launches |
| swappiness | 100 | **keep** | 150 tested worse; Android/Motorola init resets it at `sys.boot_completed=1` |
| `vfs_cache_pressure` | 100 | **keep** | 50 tested no gain, slower launches |
| zram comp_algorithm | lz4 (from REPORT) | optional root test: `zstd` | zstd could shrink the compressed swap (currently 2,820,984K swap in 2,100,812K physical, ratio 1.34) especially with the stale server; but changing comp_algorithm needs a zram reset, loses swap contents, and is unproven. Only run when the stale server is gone/after backup and with a session-free window. |
| `min_free_kbytes`, `dirty_ratio`, `dirty_background_ratio` | cannot read as uid 2000; root only | **leave stock** | no rtwo measurement; changing can increase reclaim stalls or dirty writeback during model reads |
| `lmkd` | native init service; no `cmd lmkd` service; `ro.lmk.filecache_min_kb=300000`, `use_moto_strategy=true`, `persist.lmk.debug=true`, `swap_free_low_percentage=10`, `medium_min_adj=920`, `critical_min_adj=201` | **leave** | no rtwo evidence; wrong values can kill apps or the model; protect the model with `oom_score_adj=-1000` instead |
| framework memory limits | `Tuning: 256 (large 512), oom 322,560K, restore limit 107,520K`; `max_cached_processes=32`; `max_phantom_processes=32` | lower **cached cap only** | cached PSS 487.8 MiB measured; cap 32 -> 6 is the cheap lever |
| ART heapsize | `dalvik.vm.heapsize=512m`, `heapgrowthlimit=256m` | **leave** | 346 MiB ART total is spread over 36 app processes; lowering per-app ceiling does not free idle RAM and needs root |
| background process limit | API via `max_cached_processes` and `am kill-all` | same as cached cap | no separate `settings` key found; `mCustomizedMaxCachedProcesses=60` is Motorola's override, `max_cached_processes=32` is the effective one in `dumpsys activity settings` |
| `cached_apps_freezer` | `null`; `freezer_cutoff_adj=900`; many cached processes show `CEM` | optional `settings put global cached_apps_freezer enabled` | mainly CPU/power; cached processes are already frozen; no RAM freed by freezing |
| `wifi_scan_always_enabled` / `ble_scan_always_enabled` | 1 / 1 | optional set to 0 | small CPU/power win; verify Wi-Fi/hotspot still scans normally |

---

## 4. Does q8_0 KV above 32k buy context, and do file cache / swap help weights?

### 4.1 q8_0 KV cost

Measured on rtwo (repo `docs/phone-boot-ai.md` sections 11-12, full-touch KV
RSS from `bench/s40_kv_rss.c`):

| Context | q8_0 KV | turbo4 KV | Difference | Min `MemAvailable` in a short chat turn |
|---:|---:|---:|---:|---:|
| 32k | 340.0 MiB | 252.6 MiB | 87.4 MiB | q8_0 1,807 MiB, turbo4 2,076 MiB |
| 64k | 679.9 MiB | 505.0 MiB | 174.9 MiB | q8_0 2,040 MiB, turbo4 2,097 MiB |
| 128k | 1,360.1 MiB | 1,010.0 MiB | 350.1 MiB | q8_0 1,904 MiB, turbo4 2,081 MiB |

- q8_0 is **10,625 B/token** by code layout; 1 MiB buys **~98.6 tokens**.
  The measured 32k figure (340.0 MiB) matches ~10,880 B/token including
  overhead; **~96 tokens per MiB**.
- Freeing **1.39 GiB** from the stale server buys **~131,000-137,000 tokens**
  of q8_0 KV (derived). That is enough to move from the current 16k binary
  to a 64k q8_0 build (+510 MiB over 16k) or 128k q8_0 (+1,190 MiB over 16k)
  and still keep about 3.1-4.0 GiB minimum `MemAvailable` during a session.
- Quality: the 4k phone PPL gate gave f32c 7.2702, q8_0 7.2455 (-0.34%),
  turbo4 7.2305 (-0.55%). q8_0 is inside the +2% gate. Decode with q8_0 is
  about 5% faster than turbo4 (turbo4 V dequant WHT), and q8_0 is the current
  default at 16k.
- **Status of turbo4:** repo Step 40-41 accepted turbo4 at 128k (PPL pass,
  real 4,245-token docs turn, coherent answers), but this task states the
  turbo4 ARM path is buggy right now. Treat turbo4 as **not usable** until
  that bug is fixed; do not depend on its 87-350 MiB saving. **Decision for
  Yoav:** either fix the ARM turbo4 path (then long context gets cheaper), or
  raise the q8_0 context ceiling now using the freed RAM. q8_0 at 64k/128k is
  the safe memory-quality path; the real limit at >4k is **prefill time**
  (4,245-token docs turn took 625.6 s at 128k; a 109k prompt was not
  completed and is estimated at about a day), not RAM.

### 4.2 Mapped 19.8 GiB weight file, page cache and swap

The model files are two shards: 9.75 GB + 11.52 GB = **21.27 GB (19.8 GiB)**.
Today the Blood process `qwen4_stack_16k_cache` has `RssFile` 975,392 kB
(~952 MiB) and `RssAnon` only 5,160 kB; its `VmHWM` is 2,944 MiB. So the
weights are clean file-backed mmap pages, not anonymous memory.

- **Swapping does not help the weight file.** Clean file-backed pages are
  dropped and re-faulted from UFS; the kernel does not copy them to zram.
  zram only holds anonymous pages (framework/apps, the server's own buffers,
  and the stale `llama.cpp` process today). A UFS swap file would add flash
  wear and compete with expert reads; do not add one (`docs/qwen4-35b-phone.md`
  section 7 step 4).
- **Larger file cache helps only within free RAM.** Any MiB freed from apps or
  the stale server automatically becomes free/cached RAM; keeping the dense
  and hot expert pages in page cache reduces UFS reads (about 1.80 GB/token
  read by the model, 37 MB/token of routed experts in the llama.cpp pager
  numbers). Do not cap page cache, and do not run `drop_caches` before a
  session (it throws away warm model pages; `REPORT`/`scripts` only use it
  between test runs).
- **Page-cache warmth rules already in use:** boot-ai exports
  `LLAMA_MMAP_ADVICE=random`; `read_ahead_kb=512` stock; read-ahead 2048 KB
  tested no proven gain (REPORT I2); `madvise(MADV_SEQUENTIAL)` and
  `MADV_WILLNEED` on the dense range tested worse/hurt (npu-accel,
  compute-orchestration); previous-token prefetch rejected. Keep those
  settings; don't re-test them.
- **mlock is not the answer:** RLIMIT_MEMLOCK is 64 MiB; a 60 MiB lock showed
  no benefit (`npu-accel.md`); pinning the ~1.7 GB dense path risks LMK/reboot
  (POCO lesson in `docs/qwen4-35b-phone.md`). Leave mmap pages reclaimable.

---

## 5. Keeping the Blood server alive and warm during a session

Current state (measured today):

- `qwen4-chat-server` pid 21240 (uid 2000) on `0.0.0.0:8090`, RSS 1,436 KiB,
  `oom_score_adj -1000`.
- child `qwen4_stack_16k_cache` pid 21247 (uid 2000), 4 threads,
  `oom_score_adj -1000`, `VmHWM` 2,944 MiB, `VmRSS` 957.9 MiB (mostly file
  pages), `VmSwap` 97.4 MiB.
- Old `llama-server-pager` pid 6848 (root) on `127.0.0.1:8080`,
  `oom_score_adj -1000`, fully swapped (1.93 GiB in zram); `boot-ai-proxy`
  pid 6870 (root) on `:8000`; boot-ai watchdog pid 7002 (root) checks
  `llama.pid` every 30 s and restarts the **old** server (max 3/hour), not the
  `:8090` Blood server.

What protects the model today and what to keep:

1. **Keep `oom_score_adj=-1000`** on both `qwen4-chat-server` and its child.
   It is what stops `lmkd` killing the server; Android cannot kill a uid-2000
   native process through the app lifecycle anyway. If the server is ever
   restarted by a script or app, that restart path must write `-1000` again
   before a session. The observed root shell `magisk:root:0` (68 MiB) is the
   source of root for the app; removing it is a decision, not a free win.
2. **There is a watchdog gap for `:8090`.** The only watchdog in
   `/data/local/tmp/boot-ai/boot-ai.sh` watches the old `llama.pid` (`:8080`).
   Add an equivalent 30 s pid + `/api/status` check for `qwen4-chat-server`
   (same max-restart policy, root boot script) before relying on the node
   unattended. Do not add a new watchdog for `:8080` if item 1 is applied.
3. **Keep the model file warm:** do not `drop_caches`, do not run heavy
   storage jobs during a session, keep zram for anonymous memory only, and
   let freed RAM become page cache. Don't raise `read_ahead_kb` or add
   `MADV_SEQUENTIAL`/`WILLNEED`.
4. **Watch the headroom:** the repo safe chat was ~9.1k tokens with 0 LMK
   kills at ~0.65 GiB `MemAvailable` under the trimmed 12k config; this task's
   8-turn session recorded 3,082 MiB minimum, which is much healthier. With
   freed RAM, keep a minimum of ~0.5-0.7 GiB and watch ZRAM physical and swap
   used during the longest turn. `dumpsys` swap PSS includes swapped pages;
   read `VmRSS`/`VmSwap` from `/proc/<pid>/status` to see real residency.
5. **Server restarts reset the prefix cache.** The persistent `.kv` cache
   (`Q4_KV_DIR`, up to 4 files LRU, `docs/phone-boot-ai.md` section 13-14)
   mitigates a restart, but a kill during a session still loses the in-process
   prefix. Fix the watchdog and avoid LMK pressure; don't kill the server to
   "clean up" while it is serving.

---

## 6. Top 3 and safe order

**Top 3**

1. Stop the stale `:8080` `llama-server-pager` + `:8000` proxy stack
   (1.93 GiB in zram; ~1.39 GiB physical RAM derived).
2. Disable and stop the no-screen user stack: Messaging (+RCS), Gboard
   (+train), Dialer, Settings, Launcher (~499 MiB PSS measured).
3. Lower `max_cached_processes` from 32 to 6, run `am kill-all`, and disable
   the small background apps (Health Connect, Calendar provider, ExtServices,
   AR Core, Moto/carrier extras) (~200-350 MiB estimated).

**Safe order**

1. **Snapshot** the current state with the read-only commands in section 1.5
   (keep the files; baseline today is in this doc).
2. **Decide on the `:8080` stack** (Yoav's call). If it is not needed, stop
   the watchdog, `llama-server-pager` and `boot-ai-proxy` from a rooted path,
   and measure `MemAvailable`, swap used and ZRAM physical. If it is still
   needed, skip this and note that the ~1.39 GiB is not available.
3. **App group 2.1-2.4 first** (Messaging, Gboard, Dialer, Settings): for each
   package run `am force-stop` to measure the immediate effect, then
   `pm disable-user --user 0 <pkg>`. Wait ~20 s before any reboot (REPORT: the
   package state is saved about 10 s after a change). Check after each group:
   `adb get-state` = device, `:8090` `/api/status` ready, Wi-Fi/hotspot
   still up, `dumpsys meminfo` and `/proc/meminfo`. Keep launcher (2.5)
   separate and only disable if flash captures and home focus are not needed.
4. **Cached cap + `am kill-all`** (3.1-3.2). Read back `dumpsys activity
   settings` to confirm the new `max_cached_processes`. Measure again.
5. **Small background trims** (3.3-3.8, 4.1-4.4): one package or small group
   at a time, check health after each, and restore anything that respawns or
   breaks Wi-Fi/adb/server. Skip the protected Moto packages and telephony.
6. **Telephony (4.6) only on Yoav's decision** if the phone must no longer
   make calls/use mobile data (Verizon is IN_SERVICE today). Do not disable
   `com.android.phone` by default.
7. **Root-only items last** (camera HAL, zram comp_algorithm, LMK/ART props)
   with a fresh baseline and a real 8-turn session minimum. Do not change
   zram size/swappiness/vfs_cache_pressure; they were already tested worse.
8. **Final check:** a real 8-turn session, minimum `MemAvailable` and swap
   used, 0 LMK kills, server `oom_score_adj=-1000`, old prefix cache intact,
   and the new minimum compared with today's 3,082 MiB.

---

## 7. Decisions that are Yoav's

1. **Is the `:8080` boot-ai stack still needed?** It holds 1.93 GiB in zram
   today and its boot script also starts the hotspot, adb-TCP and the model
   watchdog. Removing only the model/proxy while keeping hotspot/adb-TCP needs
   a small edit to `/data/adb/service.d/91-boot-ai.sh` (root).
2. **Keep mobile service and recovery UI?** Verizon voice+data is IN_SERVICE
   today. Telephony/IMS is ~150 MiB and the camera HAL is ~120 MiB; disabling
   them breaks calls/SMS/data and camera. Launcher/Settings removal saves
   ~121 MiB but breaks home focus (`flash.sh` capture and `measure.sh` wait
   for launcher) and manual recovery UI.
3. **q8_0 context vs turbo4 ARM bug.** With the freed RAM, q8_0 can go to 64k
   (~680 MiB) or 128k (~1,360 MiB) without turbo4, with quality inside the
   gate; the cost is long prefill times. Or fix the ARM turbo4 bug and keep
   the smaller KV. Do not rely on turbo4 while it is buggy.
4. **Root route without a screen.** `adb shell su` needs a screen tap. Root
   changes must go through an existing Magisk boot script or the MotoQwen
   app's granted root. Confirm that this is allowed for the stale-server stop,
   camera HAL stop and any zram experiment.

---

## 8. Commands used for this read-only dump

All commands were read-only and sent from the PC with `adb -s ZY22JH55BV`.
No package, setting, process or file was changed.

```sh
adb -s ZY22JH55BV shell 'cat /proc/meminfo'
adb -s ZY22JH55BV shell 'dumpsys meminfo'
adb -s ZY22JH55BV shell 'ps -A -o PID,USER,RSS,NAME --sort=-RSS'
adb -s ZY22JH55BV shell 'dumpsys activity processes'
adb -s ZY22JH55BV shell 'dumpsys activity lru'
adb -s ZY22JH55BV shell 'dumpsys activity settings'
adb -s ZY22JH55BV shell 'dumpsys procstats --hours 3'
adb -s ZY22JH55BV shell 'pm list packages -d; pm list packages -e; pm list packages -3'
adb -s ZY22JH55BV shell 'getprop | grep -i lmk; getprop dalvik.vm.heapsize; getprop dalvik.vm.heapgrowthlimit'
adb -s ZY22JH55BV shell 'cat /proc/6848/status; cat /proc/6848/smaps_rollup'
adb -s ZY22JH55BV shell 'cat /proc/21247/status; cat /proc/21247/smaps_rollup'
adb -s ZY22JH55BV shell 'cat /proc/net/tcp /proc/net/tcp6'
```

---

## 9. Applied 2026-12-27 (Yoav approved full trim)

All changes below were done on the phone with root via `/debug_ramdisk/su`
(no screen tap). The phone was rebooted once at the end and checked over
`192.168.1.147:5555`.

### 9.1 Measured before / after

| Counter | Before (05:0x UTC idle) | After final reboot + trims (05:15 UTC) |
|---|---:|---:|
| `MemAvailable` | 2,737,404 kB = **2,672.7 MiB (2.61 GiB)** | 5,181,952 kB = **5,060.5 MiB (4.94 GiB)** |
| `MemFree` | 275,100 kB | 391,272 kB |
| `SwapFree` / used | 2,797,972 / 2,811,768 kB | 4,639,756 / 969,984 kB |
| ZRAM physical used | 2,093,292K | 312,712K |
| `dumpsys` Free RAM | 2,133,565K | 5,744,613K |
| `dumpsys` Used PSS | 4,565,786K | 980,777K |

Net gain: **+2,444,548 kB = +2,386.7 MiB (~2.33 GiB)** `MemAvailable`.
ZRAM physical use fell by 1,780,580K (~1.70 GiB).

### 9.2 What changed

1. **Old `:8080` / `:8000` stack removed for good.**
   `tools/boot-ai/boot/boot-ai.sh` (installed as `/data/adb/service.d/91-boot-ai.sh`
   and copied to `/data/local/tmp/boot-ai/boot-ai.sh`) no longer calls
   `start_model` or `start_proxy`; the model watchdog restart was removed. Live
   `llama-server-pager`, `boot-ai-proxy` and the old watchdog were killed. The
   hotspot, `wlan2` watchdog and `adb tcp 5555` remain. The script now also
   starts `/data/local/tmp/qwen4chat/start.sh` as shell uid 2000 with
   `LLAMA_CTX=16384 Q4_KV=q8_0` so `:8090` comes back after reboot.
2. **Camera HAL and cellular native daemons stopped at boot** (`trim_services`
   in the same script: `vendor.camera-provider`, `vendor.camera-provider-2-4-ext`,
   `cameraserver`, camera desktop HAL, `vendor.qcrild*`, `vendor.ims*`,
   `vendor.modemManager`; also kills any `llama-server-pager`/`boot-ai-proxy`).
   Verified after reboot: those processes are gone while `wlan0`, `wlan2`,
   `adbd :5555` and `:8090 /healthz` (`ok`) work.
3. **Safe app trims applied:** disabled-user for `com.google.android.apps.messaging`,
   `com.google.android.dialer`, `com.google.android.healthconnect.controller`,
   `com.thundercomm.ar.core`, `com.qualcomm.location`, `com.motorola.sstservice`,
   `com.motorola.hce`, `com.motorola.coresettingsext`, `com.motorola.msimsettings`,
   `com.google.android.carrier`, `com.android.printspooler`,
   `com.google.android.printservice.recommendation`, `com.android.calllogbackup`,
   `com.android.sharedstoragebackup`, `com.android.backupconfirm`,
   `com.android.wallpaperbackup`, `com.android.bookmarkprovider`, `com.qti.qcc`.
   Disabled package count: 83 -> 101.
4. **Cached-process cap:** `device_config put activity_manager max_cached_processes 6`
   (verified `CUR_MAX_CACHED_PROCESSES=6` in `dumpsys activity settings`).
   The legacy `settings put global activity_manager_constants` key is still
   written but Android 16 ignores it (`dumpsys` still shows 32); DeviceConfig is
   the effective one. `wifi_scan_always_enabled=0`, `ble_scan_always_enabled=0`,
   `am force-stop` on Messaging/Dialer/Gboard and `am kill-all` were run.
5. **Gboard** (`com.google.android.inputmethod.latin`) is a protected package:
   both `pm disable-user` and `pm uninstall --user 0` return
   `Failure: package is non-disable`. It was force-stopped and killed; it can
   respawn if something asks for an IME.

### 9.3 Not applied (boot safety)

Disabling `com.android.phone`, `com.android.settings`, `com.motorola.launcher3`,
`com.google.android.ext.services`, `com.android.providers.calendar`,
`com.android.bluetooth`, `com.android.nfc`, `com.android.se` in one batch made
the next boot stall at user 0 `BOOTING` (no `sys.boot_completed`, Wi-Fi/hotspot
not up). Two such failed boots also triggered Magisk safe mode (bootloop count
>= 2), which skips `service.d` for one boot; the counter reset on a successful
boot. Those packages were restored to their pre-trim state so the phone boots
cleanly. Messaging, Dialer and the background apps above stay disabled.

Also found and killed a leftover PC-side `adb shell` PPL benchmark
(`qwen4_stack_plefast`, 4.69 GB RSS on the phone) from an earlier test; its
adb client process on the PC was stopped. If it reappears, check for a stale
`adb.exe shell` process on the PC.
