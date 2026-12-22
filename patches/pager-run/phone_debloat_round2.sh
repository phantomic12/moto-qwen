#!/system/bin/sh
# Round 2 (2026-12-22) background memory reduction for the dedicated AI node.
# Per-user disable only; no system file is removed. To restore:
#   for p in <list>; do pm enable --user 0 "$p"; done
for p in \
  com.google.android.as.oss \
  com.google.android.rkpdapp \
  com.google.android.apps.work.clouddpc \
  com.google.android.adservices.api \
  com.google.android.configupdater \
  com.google.android.partnersetup \
  com.motorola.vzw.pco.extensions.pcoreceiver \
  com.verizon.mips.services \
  com.motorola.omadm.vzw \
  com.motorola.carriersettingsext
do
  pm disable-user --user 0 "$p"
done
for p in com.termux com.motorola.ccc.ota com.google.android.apps.messaging:rcs; do
  am force-stop "$p"
done
