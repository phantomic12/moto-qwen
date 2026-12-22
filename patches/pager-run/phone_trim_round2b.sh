#!/system/bin/sh
# More background trim for the dedicated AI node (per-user disable only).
for p in \
  com.android.settings.intelligence \
  com.google.android.accessibility.switchaccess \
  com.motorola.camera3 \
  com.google.android.apps.wallpaper
do
  pm disable-user --user 0 "$p"
done
for p in \
  com.google.android.gms \
  com.google.android.apps.messaging \
  com.google.android.inputmethod.latin \
  com.google.android.setupwizard \
  com.google.android.cellbroadcastreceiver \
  com.google.android.euicc \
  com.google.android.ext.services \
  com.google.android.providers.media.module \
  com.google.android.verifier \
  com.motorola.ccc \
  com.motorola.ccc.ota \
  com.motorola.installer \
  com.motorola.msimsettings \
  com.motorola.coresettingsext \
  com.motorola.systemui.desk \
  android.process.media \
  android.process.acore \
  org.codeaurora.ims \
  com.qti.qcc \
  .qtidataservices \
  com.qti.phone
do
  am force-stop "$p"
done
