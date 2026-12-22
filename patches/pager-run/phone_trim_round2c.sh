#!/system/bin/sh
# Round 2c: remove remaining heavy unused background services (dedicated AI node).
for p in \
  com.google.android.gms \
  com.google.android.setupwizard \
  com.google.android.verifier \
  com.google.android.euicc \
  com.google.android.cellbroadcastreceiver \
  com.motorola.securityhub
do
  pm disable-user --user 0 "$p"
done
for p in \
  com.google.android.gms \
  com.google.android.providers.media.module \
  com.google.android.apps.messaging \
  com.google.android.inputmethod.latin \
  com.google.android.setupwizard \
  com.google.android.euicc \
  com.motorola.msimsettings \
  com.motorola.ccc.ota \
  android.process.media \
  android.process.acore
do
  am force-stop "$p"
done
sleep 12
reboot
