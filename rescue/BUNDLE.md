# rescue/BUNDLE.md - which build these images belong to

**Updated 2026-12-22: the history below is kept for reference. The bundle in
`rescue/` now holds only `-1-5` images (`boot`, `vendor_boot`, `dtbo`, `vbmeta`,
`vbmeta_system`, `recovery`, `init_boot`, and the rooted `init_boot` avbfix).
The old `-1-3` files are in `rescue/old-1-3/`. For the current build table and
the pre-flash check, use [RESTORE-PLAN.md](RESTORE-PLAN.md).**

Dated 2026-12-17. Reads on this page were taken from the real phone and from
the downloaded package on that day, not from notes.

## The images in this bundle

`init_boot.img` is from `W1TRS36H.56-13-1-5`, downloaded with Motorola Software
Fix (RSA) on 2026-12-17. That string is `BUILD_EXPECTED` at the top of
`flash.sh`, and it is compared with the phone's `ro.build.display.id`.

- file: `init_boot.img`
- size: 8,388,608 bytes
- magic: `ANDROID!` (Android boot image v4)
- SHA256: `9eb7a0b980813d3ee81b9e475799b8cba42cca2248b203a222592db27f24b7df`
- source: `C:\ProgramData\RSA\Download\RomFiles\RTWO_G_W1TRS36H.56_13_1_5_subsidy_DEFAULT_regulatory_DEFAULT_cid50_CFC.xml\init_boot.img`

The other stock images in this bundle (`boot.img`, `vendor_boot.img`,
`dtbo.img`, `vbmeta.img`) and `init_boot-magisk-31100.img` are still from the
older `-1-3` package. `flash.sh` flashes only `init_boot.img` by default.

The old `-1-3` `init_boot.img` had SHA256
`1ac78f33ac8990b7b8c5b0156d8ea6bbaca005b64f3a4198b96d26c089bf9803`. It was
replaced, not renamed.

## The phone

- `ro.build.display.id`: **`W1TRS36H.56-13-1-5`**
- `ro.build.version.incremental`: **`5397f0-6e6e1`**
- fingerprint: `motorola/rtwo_gu/rtwo:16/W1TRS36H.56-13-1-5/5397f0-6e6e1:user/release-keys`
- carrier: `retus`, slot `_b`, Android 16, serial `PHONE_SERIAL`

The phone and the bundle now match on `ro.build.display.id`.

## RSA download, 2026-12-17

Software Fix 7.7.3.15, signed in, phone in the bootloader (`fastboot devices`
showed `PHONE_SERIAL fastboot`). The Rescue card showed:

- Target firmware `W1TRS36H.56-13-1-5`, Android 16
- File `RTWO_G_W1TRS36H.56-13-1-5_subsidy-DEFAULT_regulatory-DEFAULT_cid50_CFC.xml.zip`, 5.8 GB

The `Download` button was pressed at 15:03:07. RSA logged `DOWNLOADING`,
`UNZIPPING` at 15:05:49 and `UNZIPSUCCESS` at 15:06:32. RSA removed the zip
after unpacking it. The unpacked folder is:

`C:\ProgramData\RSA\Download\RomFiles\RTWO_G_W1TRS36H.56_13_1_5_subsidy_DEFAULT_regulatory_DEFAULT_cid50_CFC.xml`

It holds 36 files, 7.5 GB. Its info file gives Build Id
`W1TRS36H.56-13-1-5` and fingerprint
`motorola/rtwo_g/rtwo:16/W1TRS36H.56-13-1-5/5397f0-6e6e1:user/release-keys`.
The `init_boot.img` in it was copied to `rescue/init_boot.img` and checked:
8,388,608 bytes, starts with `ANDROID!`, SHA256 as above.

## Earlier notes (kept for history)

- 2026-12-10: no public full `-1-5` package on mirrors; RSA 7.7.3.12 offered
  `-1-5` but the Download button could not be pressed from the tool side.
- 2026-12-17: mirror check again found no public full `-1-5`; the Boost build
  `W1TR36H.56-17` is another channel and does not match.
- RSA 7.7.3.15 self-updated on 2026-12-17 04:02; exe at
  `C:\Program Files\Software Fix\Software Fix.exe`.

Do not put a `-1-3` image in the bundle and rename it. The build string must
match what the image really is.
