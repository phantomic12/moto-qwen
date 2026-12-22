# rescue/RESTORE-PLAN.md — get the rtwo back to stock and booting

**This page is the one place that says which image is which build.**
Checked and updated on 2026-12-22 from the PC and the Fedora host. No command
was sent to the phone. Device: Motorola Edge+ 2023 (`rtwo`, XT2301-1, serial
`PHONE_SERIAL`), Android 16, build `W1TRS36H.56-13-1-5`, slot `_b` (from
`rescue/fastboot-getvar-all.txt`), bootloader unlocked (`flashing_unlocked`).

## Check first: is this file -1-5?

One line, from the repo root: `cd rescue && sha256sum -c SHA256SUMS`
(8 lines, all OK = every listed image is build `-1-5`). For a file outside
`rescue/`: `sha256sum /path/x.img`, then find that hash in `rescue/SHA256SUMS`.
No `-1-3` file is in `SHA256SUMS`. Old `-1-3` files live in `rescue/old-1-3/`
and **must not be flashed on this phone**.

## 1. Which image is which build

### In `rescue/` (all `-1-5`, all listed in `rescue/SHA256SUMS`)

| File | Bytes | SHA256 | What it is |
|---|---|---|---|
| `init_boot.img` | 8,388,608 | `9eb7a0b980813d3ee81b9e475799b8cba42cca2248b203a222592db27f24b7df` | stock `-1-5`, default flash image |
| `init_boot-magisk-31100-1-5-avbfix.img` | 8,388,608 | `1fc263e26c9a310b185998cbeddfe2c62b71e17da1fccdf6f2fd6edfb9b20e9e` | `-1-5` + Magisk 31100, AVB footer fixed, root; `--magisk` image |
| `boot.img` | 100,663,296 | `882a0f201358a9c568a92f24d0c4795af7af873c18555824d0197d58479e6c50` | stock `-1-5` |
| `vendor_boot.img` | 100,663,296 | `093d5124a0d3e2e6da2865898afc83d81c63eb3e4ecc417c2f6f08b8223f5b83` | stock `-1-5` |
| `dtbo.img` | 12,582,912 | `1e4906440ddff05a91c4caa9e32224f47aa70d9c4f8cfd25220bf27fd7e19960` | stock `-1-5` |
| `vbmeta.img` | 8,192 | `f4a80bb31f76acfb026b67e907e5657f369fccfc20649b8e12a77ec3dbd8613e` | stock `-1-5` |
| `vbmeta_system.img` | 4,096 | `ffcb360cd62941fe39be1f20260dd711e3ba937ef7520f186b7c5a3df12a2b07` | stock `-1-5` |
| `recovery.img` | 104,857,600 | `8d80014a5f4a3c0b27c82a392bac7e023ece5f01d3188bc27a8d9ad47a529872` | stock `-1-5` |

`rescue/SHA256SUMS` lists those 8 files; `sha256sum -c` = 8/8 OK.

`boot.img`, `vendor_boot.img` and `recovery.img` are over 50 MB, so they are
not in git. Copy them from the `-1-5` full firmware into `rescue/` before the
check; the hashes in `SHA256SUMS` tell you the copy is the right build.

### In `rescue/old-1-3/` — **do not flash** (kept for history, moved here 2026-12-22, not in git)

`boot-1-3.img`, `vendor_boot-1-3.img`, `dtbo-1-3.img`, `vbmeta-1-3.img`,
`init_boot-magisk-31100-1-3.img`. They are the old `-1-3` images that used to
sit in `rescue/`. Their hashes are in `old-1-3/SHA256SUMS` so nobody confuses
them with the `-1-5` files. The old `-1-3` `init_boot-magisk-31100.img` was the
`--magisk` image before; it is not used now. The folder is local only and is
not in git.

### Full stock firmware, build `W1TRS36H.56-13-1-5` (two copies, both MD5-checked)

- PC: `C:\ProgramData\RSA\Download\RomFiles\RTWO_G_W1TRS36H.56_13_1_5_subsidy_DEFAULT_regulatory_DEFAULT_cid50_CFC.xml`
- Fedora: `/home/user/rtwo-backups/fw-1-5/`
- 36 files, 8,001,975,039 bytes (7.5 GiB); super chunks: 16 files, 7,326,497,252 bytes.
- The downloaded zip is gone: Software Fix deletes it after unpack. There is no
  SHA256SUMS file in the folder; the OEM metadata is MD5 in `flashfile.xml`:
  29 flash steps, `md5sum -c` = all OK on both copies. Re-check either copy:
  ```sh
  cd <folder>
  awk -F'"' '/<step MD5=/{print $2" *"$4}' flashfile.xml > /tmp/cfc-md5.txt
  md5sum -c /tmp/cfc-md5.txt
  ```
- `flashfile.xml` also erases `apdp`, `apdpb`, `carrier`, `userdata`, `metadata`, `ddr`.
- `flashfile.xml` / `servicefile.xml` / `*.info.txt` / `signing-info.txt` /
  `cid_template.dat` / `slcf_rev_d_default_v1.0.nvm` / `regulatory_info_default.png`
  are metadata, not images.

### Other files on Fedora (`/home/user/rtwo-backups/`)

- `1-5-stock/init_boot-1-5-stock.img`: same stock `init_boot` (`9eb7a0b9…27b7df`).
- `1-5-magisk-fixed/init_boot-magisk-31100-1-5-avbfix.img`: same rooted image
  (`1fc263e2…9b20e9e`), also copied to `rescue/`; `1-5-magisk-fixed/SHA256SUMS` exists.
- `1-5-magisk/init_boot-magisk-31100-1-5.img` (`ab4cd935…`): failed first root
  build, **did not boot — never flash**.
- `1-5-magisk-app/init_boot-magisk-31100-1-5-app.img` (`e8368316…`): app-patched,
  same footer problem, **never flash**.
- `1-5-magisk-264/init_boot-magisk-26400-1-5.img` (`d8d0cbc1…`): Magisk 26.4 patch,
  never flashed, **not tested on this phone**.

### Can `flash.sh` restore stock `init_boot` on slot b?

Yes by code and by test, not re-run live this day (phone busy):
- `flash.sh` reads `current-slot` and builds `init_boot_b` for slot `b`; it never
  guesses. `fastboot-getvar-all.txt` records `current-slot: b`, `slot-count: 2`.
- It verifies `SHA256SUMS` (8/8 OK), then `partition-size:init_boot_b` must be ≥
  8,388,608. Tests cover `flash init_boot_b` (test F) and
  `partition init_boot_b  8388608 bytes` (test K).
- Default image is `rescue/init_boot.img` = stock `-1-5`. `--magisk` is now the
  `-1-5` avbfix image. `rescue/old-1-3/` is not listed and not reachable by the script.
- Fedora `/home/user/rtwo-kit/rescue/` is an older copy (old `-1-3` images, older
  `flash.sh`). Copy the repo `rescue/` over it before a restore, or use the
  `fw-1-5/` folder directly.

## 2. Ordered restore steps

Work on Fedora (direct USB; phone shows as `22b8:2e80`). On the PC use Git Bash or
the USB VM, but the bootloader path through usbipd is unproven. Always:
```sh
ssh -o BatchMode=yes -i ~/.ssh/your-key user@fedora-host
export PATH="$HOME/platform-tools:$PATH"
cd /home/user/rtwo-kit
CFC=/home/user/rtwo-backups/fw-1-5
```
Sync the bundle to Fedora once:
```sh
scp -o BatchMode=yes -i ~/.ssh/your-key -r rescue user@fedora-host:/home/user/rtwo-kit/
```

### Case A — Android boots, adb works (soft brick, bad init_boot, bad root)

```sh
sh rescue/flash.sh -n --from-adb --image "$CFC/init_boot.img"   # dry run, must exit 0
sh rescue/flash.sh    --from-adb --image "$CFC/init_boot.img"   # flash stock init_boot_b, reboot
```
Fastest path and the proven one (`flash.sh --image …` has flashed `init_boot_b`
before, exit 0). It turns root off by restoring stock `init_boot`.

### Case B — Android does not boot, but fastboot/fastbootd answers

Put the phone in the bootloader: hold **Volume Down + Power** ~3 s (from off), or
`adb reboot bootloader` if adb is alive. Then:
```sh
sh rescue/flash.sh -n --image "$CFC/init_boot.img"   # dry run, exit 0
sh rescue/flash.sh    --image "$CFC/init_boot.img"   # bootloader -> fastbootd -> init_boot_b
```
`flash.sh` sends `fastboot reboot fastboot` itself because the bootloader rejects
`init_boot` with `preflash validation failed`. Works for slot `b` only if
`current-slot` still reports `b`; if it reports `a`, re-run and it selects `init_boot_a`.
No script, hand path:
```sh
fastboot devices
fastboot reboot fastboot
fastboot devices
fastboot flash init_boot_b "$CFC/init_boot.img"   # …_a if current-slot is a
fastboot reboot
```

### Case C — bad Magisk module (bootloop after installing a module)

1. Try Magisk safe mode: hold **Volume Down** while the boot animation runs; Magisk
   skips all modules for this boot. When Android starts:
   `adb shell su -c 'rm -rf /data/adb/modules/<bad-module>'` then reboot. (Or
   `adb shell su -c 'magisk --remove-modules'` if that Magisk build has the option.)
2. If safe mode does not bring Android up, do Case B (stock `init_boot`). Phone boots
   because Magisk and all modules are inert without the patched `init_boot`. To clear
   modules later: root again with the avbfix image (step 3), remove the folder, or
   wipe `/data` (Case E) if root access cannot be reached.
3. Root again after a restore:
   `sh rescue/flash.sh -n --from-adb --magisk` then `sh rescue/flash.sh --from-adb --magisk`
   (or `--image "$CFC/../1-5-magisk-fixed/init_boot-magisk-31100-1-5-avbfix.img"`).
   Only the `-1-5` avbfix image boots here; never flash the `1-5-magisk`,
   `1-5-magisk-app` or `1-5-magisk-264` files.

### Case D — damaged system, boot, vendor_boot, dtbo, vbmeta or recovery

Full stock restore from fastbootd. Start in Android (`adb reboot bootloader`) or in
the bootloader, then `fastboot reboot fastboot`:
```sh
CFC=/home/user/rtwo-backups/fw-1-5
fastboot reboot fastboot
fastboot flash vbmeta        "$CFC/vbmeta.img"
fastboot flash vbmeta_system "$CFC/vbmeta_system.img"
fastboot flash boot          "$CFC/boot.img"
fastboot flash init_boot     "$CFC/init_boot.img"
fastboot flash vendor_boot   "$CFC/vendor_boot.img"
fastboot flash dtbo          "$CFC/dtbo.img"
fastboot flash recovery      "$CFC/recovery.img"
i=0; while [ $i -le 15 ]; do fastboot flash super "$CFC/super.img_sparsechunk.$i"; i=$((i+1)); done
fastboot erase userdata
fastboot erase metadata
fastboot erase apdp; fastboot erase apdpb; fastboot erase carrier; fastboot erase ddr
fastboot reboot
```
Add `fastboot flash logo logo.bin` and `fastboot flash radio radio.img` (and `BTFM.bin`
→ `bluetooth`, `dspso.bin` → `dsp`) only if those look wrong; if fastbootd refuses a
physical partition, run that one from the bootloader. The super step writes ~7 GB and
takes minutes. This whole sequence has **not** run on this phone; the proven part is
`init_boot` in fastbootd. The OEM tool (Software Fix → Rescue) runs the same
`flashfile.xml` automatically and is the fallback if the commands refuse.
Only if the partition table or bootloader is damaged (rare; only from ROM work):
from the **bootloader**, `fastboot flash partition gpt.bin` then
`fastboot flash bootloader bootloader.img`, `fastboot reboot bootloader`, then the
sequence above. Same-version files: anti-rollback is not crossed. Do not flash an older build.

### Case E — wiped `/data`, no adb pairing (the case with no backup)

`/data` holds the adb keys (`/data/misc/adb/adb_keys`), so after a wipe `adb devices`
shows `unauthorized` and no backup can bring the pairing back. No backup is needed:
the phone boots to the setup wizard and fastboot needs no pairing.
- Fastest: finish the on-screen setup (Wi-Fi, no account needed) → Settings → About
  phone → tap Build number 7× → Developer options → USB debugging on → accept the RSA
  prompt on the phone (`adb devices` shows `device`). Then use Case A/B for root or stock.
- Or skip Android: Volume Down + Power to the bootloader → Recovery mode → **Wipe
  data/factory reset** (stock recovery needs no adb). Then reboot.
- If the phone loops before the wizard: Case B restores the boot chain, then Recovery
  factory reset. Nothing of value is in `/data` (it is already wiped).
- Root after a wipe: `/data/adb` is gone, so Magisk has no modules/superuser list;
  flash the avbfix image (Case C step 3) and grant `Shell` in the Magisk app again.

## 3. What is still missing for a complete backup

1. **Raw dump of the unique partitions** (IMEI/radio calibration, sensor/Wi-Fi
   calibration, device info, FRP, carrier). `flashfile.xml` never writes them, so stock
   firmware cannot restore them: `persist`, `prodpersist`, `modemst1`, `modemst2`,
   `fsg_a`, `fsg_b`, `devinfo`, `utags`, `utagsBackup`, `secdata`, `secdataBackup`,
   `apdp`, `apdpb`, `carrier`, `metadata`, `misc`, `logfs`. Sizes are read on the phone
   and recorded; total is small (well under 1 GB, fits on Fedora's 203 GB free).
2. The dump has no second copy (the firmware now does: PC and Fedora).
3. Fedora `/home/user/rtwo-kit` is still the old copy; sync it before use.
4. No written note of IMEI/IMEI2 outside the phone (`fastboot-getvar-all.txt` lists them).

Commands to run later, on the phone, once it is free (Android booted, root working,
`Shell` granted in Magisk; writes to Fedora only, `/home/user/rtwo-backups/raw-20261222/`):
```sh
ssh -o BatchMode=yes -i ~/.ssh/your-key user@fedora-host
export PATH="$HOME/platform-tools:$PATH"
D=/home/user/rtwo-backups/raw-20261222; mkdir -p "$D"
adb -s PHONE_SERIAL shell su -c 'ls -l /dev/block/by-name' > "$D/by-name.txt"
for p in persist prodpersist modemst1 modemst2 fsg_a fsg_b devinfo utags utagsBackup \
         secdata secdataBackup apdp apdpb carrier metadata misc logfs; do
  sz=$(adb -s PHONE_SERIAL shell su -c "blockdev --getsize64 /dev/block/by-name/$p" | tr -d '\r')
  adb -s PHONE_SERIAL exec-out su -c "cat /dev/block/by-name/$p" > "$D/$p.img"
  echo "$p $sz $(sha256sum "$D/$p.img" | cut -d' ' -f1)" >> "$D/MANIFEST.txt"
done
sha256sum "$D"/*.img > "$D/SHA256SUMS"
```

## 4. What to do on the phone next, when the benchmark is done

1. Make the raw dump above and check the hashes and sizes in `MANIFEST.txt`.
2. Run the read-only dry run on Fedora: `sh rescue/flash.sh -n --from-adb` (expect exit 0,
   slot `b` → `init_boot_b`).
3. Sync `/home/user/rtwo-kit/rescue` with the repo `rescue/` (the kit copy is old).
4. Only then start ROM experiments (own software, patched images). Each new image goes
   through `flash.sh -n --image …` first.
