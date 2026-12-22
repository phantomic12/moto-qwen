#!/bin/sh
# Restore what rescue/debloat/ removed or changed on the phone.
# Usage:
#   sh rescue/debloat/restore.sh --list    print the actions, change nothing
#   sh rescue/debloat/restore.sh           run the actions over adb
# Environment: SERIAL (default PHONE_SERIAL), ADB (default adb)
# Run on the host that owns the phone's USB. Reboot the phone after a restore.
set -u
SER="${SERIAL:-PHONE_SERIAL}"
ADB="${ADB:-adb}"
A="$ADB -s $SER"

# Packages removed with `pm uninstall --user 0 <pkg>`.
REMOVED_PACKAGES="
com.motorola.demo
com.motorola.help
com.motorola.help.extlog
com.motorola.motocare
com.motorola.bug2go
com.motorola.lifetimedata
com.motorola.wifi.motowifimetrics
com.motorola.bach.modemstats
com.google.android.feedback
com.google.mainline.telemetry
udc.lenovo.com.udclient
com.motorola.playautoinstallext
com.motorola.appforecast
com.motorola.android.nativedropboxagent
com.motorola.smartfeed
com.motorola.timeweatherwidget
com.motorola.personalize
com.motorola.gamemode
com.motorola.freeform
com.motorola.mobiledesktop
com.motorola.mobiledesktop.core
com.motorola.motcameradesktop
com.motorola.livewallpaper3
com.motorola.livewallpaper3.prebuilt.alloy_drift
com.motorola.livewallpaper3.prebuilt.sunlit_smile
com.motorola.motolights
com.motorola.dynamicvolume
com.motorola.dolby.dolbyui
com.motorola.mykey
com.motorola.android.fmradio
com.motorola.screenshoteditor
com.motorola.audiorecorder
com.motorola.faceunlock
com.motorola.actions
com.motorola.gesture
com.motorola.moto
com.motorola.spaces
com.motorola.enterprise.service
com.motorola.enterprise.adapter.service
com.google.android.videos
com.google.android.apps.youtube.music.setupwizard
com.google.android.apps.subscriptions.red
com.google.android.apps.tachyon
com.google.android.apps.wellbeing
com.google.android.apps.restore
com.google.android.apps.nbu.files
com.google.android.apps.turbo
com.google.android.projection.gearhead
com.google.ar.core
com.google.android.tag
com.android.providers.partnerbookmarks
com.motorola.ccc.mainplm
com.motorola.ccc.notification
com.motorola.aiservices
com.motorola.genie
com.motorola.securevault
com.motorola.motocit
com.motorola.hiddenmenuapp
com.motorola.dciservice
"

# Packages removed in the personal data wipe on 2026-12-21 with
# `pm uninstall --user 0 <pkg>` (105 user apps except Magisk and Termux,
# plus 13 Google/system apps). Google accounts, messages, calls, contacts,
# Wi-Fi passwords, and removed app data are NOT restored by this script.
REMOVED_PACKAGES_PERSONAL="
and.brainworks.holeemall
app.alextran.immich
app.morphe.android.youtube
app.revanced.android.gms
bbl.intl.bambulab.com
ch.protonmail.android
co.bird.android
com.adobe.scan.android
com.aimo.labelife
com.alibaba.aliexpresshd
com.alibaba.intl.android.apps.poseidon
com.alphainventor.filemanager
com.android.chrome
com.android.vending
com.anthropic.claude
com.ants.box
com.artoon.bee.buzz.pixel.puzzle
com.atomczak.notepat
com.aurora.store
com.awesome.puzzlehexasort
com.baopals.android
com.brave.browser
com.brother.printservice
com.cdt.sandout.puzzle
com.chase.sig.android
com.citi.citimobile
com.costco.app.android
com.discord
com.easybrain.water.sorting.game
com.ebay.mobile
com.ecffri.arrows
com.fingersoft.hcr2
com.fredrikburmester.streamyfin
com.game.bubblematch.connect.puzzle
com.game5mobile.circlesort
com.gogames.sandsout
com.google.ai.edge.gallery
com.google.android.apps.adm
com.google.android.apps.bard
com.google.android.apps.chromecast.app
com.google.android.apps.docs
com.google.android.apps.docs.editors.docs
com.google.android.apps.docs.editors.sheets
com.google.android.apps.docs.editors.slides
com.google.android.apps.googleassistant
com.google.android.apps.googlevoice
com.google.android.apps.magazines
com.google.android.apps.maps
com.google.android.apps.photos
com.google.android.apps.safetyhub
com.google.android.apps.walletnfcrel
com.google.android.apps.youtube.music
com.google.android.as
com.google.android.calendar
com.google.android.contactkeys
com.google.android.contacts
com.google.android.gm
com.google.android.googlequicksearchbox
com.google.android.marvin.talkback
com.google.android.safetycore
com.google.android.tts
com.google.android.youtube
com.gsmarena.android
com.hole.black.eat.relax.match3d.puzzle
com.inmobi.weather
com.j4ckgrey.anfiteatro
com.jedi.renovation
com.life360.android.safetymapd
com.limebike
com.makd.afinity
com.mcdonalds.app
com.metrolist.music
com.microdose.balljam
com.microsoft.office.outlook
com.microsoft.teams
com.milestonesys.mobile
com.nextcloud.client
com.ninjakiwi.bloonstd6
com.nothing.smartcenter
com.oceanwing.battery.cam
com.overlook.android.fing
com.paypal.android.p2pmobile
com.pdanet
com.planetfitness
com.pokeworks.app
com.puzzle.wool.away
com.reddit.frontpage
com.roku.remote
com.rotatelab.cubeblast
com.shopify.arrive
com.splendapps.shark
com.staplesconnect.app.twa
com.stremio.one
com.tailscale.ipn
com.thetransitapp.droid
com.upside.consumer.android
com.valvesoftware.android.steam.community
com.vigafun.colorflow
com.vzw.hss.myverizon
com.waze
com.whatsapp
connect.knots.rope.cozy.logic.puzzle
eu.easytether.pro
eu.faircode.netguard
gps.speedometer.digihud.odometer
io.state.fight
net.indigobunting.elevatorsorting
nl.jknaapen.fladder
org.airvpn.eddie
org.chromium.webapk.a8c020b326c1e6cf8_v2
org.fdroid.fdroid
org.jellyfin.mobile
org.telegram.messenger
org.zwanoo.android.speedtest
ru.ylrimpbl.fgkqtbhdo
solitaire.word.association.connections.puzzle
tv.parsec.client
us.zoom.videomeetings
"

# Not changed (installed and enabled as before; pm refuses uninstall and
# disable with "Failure: package is non-disable"):
#   com.motorola.ccc.ota, com.motorola.ccc.devicemanagement,
#   com.motorola.installer, com.motorola.paks.notification
# com.motorola.paks was already disabled by the stock build.

# Settings to put back as they were on 2026-12-21.
# Format: namespace|key|value   ("-" means delete the key, as it was unset).
SETTINGS="
global|window_animation_scale|1.0
global|transition_animation_scale|1.0
global|animator_duration_scale|-
"

MODE="${1:-run}"
case "$MODE" in
  --list) LIST=1 ;;
  run) LIST=0 ;;
  *) echo "usage: sh rescue/debloat/restore.sh [--list]" >&2; exit 2 ;;
esac

if [ "$LIST" = 1 ]; then
  for p in $REMOVED_PACKAGES $REMOVED_PACKAGES_PERSONAL; do echo "reinstall package: $p"; done
  for s in $SETTINGS; do
    ns=${s%%|*}; rest=${s#*|}; key=${rest%%|*}; val=${rest#*|}
    if [ "$val" = "-" ]; then echo "delete setting: $ns $key"; else echo "set setting: $ns $key = $val"; fi
  done
  exit 0
fi

rc=0
for p in $REMOVED_PACKAGES $REMOVED_PACKAGES_PERSONAL; do
  out=$($A shell "cmd package install-existing $p" 2>&1)
  st=$?
  echo "$out" | tr -d '\r'
  if [ "$st" -ne 0 ]; then echo "FAILED package: $p"; rc=1; fi
done
for s in $SETTINGS; do
  ns=${s%%|*}; rest=${s#*|}; key=${rest%%|*}; val=${rest#*|}
  if [ "$val" = "-" ]; then
    $A shell "settings delete $ns $key" >/dev/null || { echo "FAILED setting: $ns $key"; rc=1; }
  else
    $A shell "settings put $ns $key $val" >/dev/null || { echo "FAILED setting: $ns $key"; rc=1; }
  fi
done
echo "restore done, rc=$rc. Reboot the phone to apply all changes."
exit $rc
