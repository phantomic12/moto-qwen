#!/bin/sh
export PATH="$HOME/platform-tools:$PATH"
A="adb -s PHONE_SERIAL"
R() { $A shell "su -c '$1'" </dev/null 2>&1 | tr -d '\r'; }
S() { $A shell "$@" </dev/null 2>&1 | tr -d '\r'; }

KEEP="com.topjohnwu.magisk com.termux"

# Google and other system apps that are not needed for the AI node.
REMOVE_SYSTEM="
com.google.android.gm
com.google.android.apps.maps
com.google.android.apps.photos
com.google.android.googlequicksearchbox
com.google.android.apps.googleassistant
com.google.android.apps.bard
com.google.android.calendar
com.android.chrome
com.google.android.apps.docs
com.google.android.apps.docs.editors.docs
com.google.android.apps.docs.editors.sheets
com.google.android.apps.docs.editors.slides
com.google.android.apps.magazines
com.google.android.apps.googlevoice
com.google.android.apps.walletnfcrel
com.google.android.apps.adm
com.google.android.apps.chromecast.app
com.google.android.apps.safetyhub
com.google.android.youtube
com.google.android.apps.youtube.music
com.google.android.apps.wellbeing
com.google.android.contacts
com.google.android.tts
com.google.android.marvin.talkback
com.google.android.as
com.android.vending
"

echo "== user apps to remove =="
USER_APPS=$($A shell "pm list packages -3" </dev/null | tr -d '\r' | sed 's/^package://')
COUNT=0
for p in $USER_APPS; do
  skip=0
  for k in $KEEP; do [ "$p" = "$k" ] && skip=1; done
  [ "$skip" = 1 ] && continue
  printf '%s\n' "$p"
  COUNT=$((COUNT + 1))
done
echo "user app count: $COUNT"

echo "== pm clear old app data =="
for p in $USER_APPS $REMOVE_SYSTEM; do
  skip=0
  for k in $KEEP; do [ "$p" = "$k" ] && skip=1; done
  [ "$skip" = 1 ] && continue
  out=$($A shell "pm clear $p" </dev/null 2>&1 | tr -d '\r')
  case "$out" in *Success*) ;; *) echo "clear $p: $out" ;; esac
done
echo "clear done"

echo "== uninstall user apps =="
for p in $USER_APPS; do
  skip=0
  for k in $KEEP; do [ "$p" = "$k" ] && skip=1; done
  [ "$skip" = 1 ] && echo "KEPT $p" && continue
  out=$($A shell "pm uninstall --user 0 $p" </dev/null 2>&1 | tr -d '\r')
  echo "$p: $out"
done

echo "== uninstall google/system apps =="
for p in $REMOVE_SYSTEM; do
  out=$($A shell "pm uninstall --user 0 $p" </dev/null 2>&1 | tr -d '\r')
  echo "$p: $out"
done

echo "== remaining user apps =="
S "pm list packages -3"
echo "== end =="
