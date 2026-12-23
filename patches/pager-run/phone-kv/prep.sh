#!/system/bin/sh
# Stop nonessential background apps before a measurement; keep launcher, phone,
# settings, Magisk and adb alive. Matches the earlier phone trim force-stop list.
for p in \
  com.google.android.gms \
  com.google.android.providers.media.module \
  com.google.android.apps.messaging \
  com.google.android.inputmethod.latin \
  com.google.android.setupwizard \
  com.google.android.cellbroadcastreceiver \
  com.google.android.euicc \
  com.google.android.ext.services \
  com.google.android.verifier \
  com.google.android.apps.wallpaper \
  com.google.android.cellbroadcastreceiver \
  com.android.settings.intelligence \
  com.android.settings.intelligence \
  com.google.android.accessibility.switchaccess \
  com.motorola.camera3 \
  com.motorola.setup \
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
  am force-stop "$p" 2>/dev/null
done
sleep 2
