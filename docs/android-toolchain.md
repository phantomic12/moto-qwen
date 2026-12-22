# Headless Android build toolchain on the PC

Notes for building `app/` without Android Studio. The tools live outside the
repo at `C:/Users/Yoav/android-toolchain`; nothing from the SDK, Gradle or build
output is committed.

## What was installed (2026-12-22)

The PC had Android Studio (with JBR 21) but no Android SDK and no Gradle.

- JDK: Android Studio JBR (`C:/Program Files/Android/Android Studio/jbr`), Java 21.
- Command-line tools:
  `https://dl.google.com/android/repository/commandlinetools-win-11076708_latest.zip`
  unpacked to `C:/Users/Yoav/android-toolchain/sdk/cmdline-tools/latest`.
- SDK packages via `sdkmanager`:
  - `platforms;android-36`
  - `build-tools;36.0.0`
  - `platform-tools`
  - licenses accepted with `yes | sdkmanager --licenses`.
- Gradle: `https://services.gradle.org/distributions/gradle-8.13-bin.zip`
  unpacked to `C:/Users/Yoav/android-toolchain/gradle-8.13`.

## Build and unit tests

From Git Bash:

```sh
export JAVA_HOME="/c/Program Files/Android/Android Studio/jbr"
export PATH="$JAVA_HOME/bin:$PATH"
export ANDROID_HOME="C:/Users/Yoav/android-toolchain/sdk"

cd app
/c/Users/Yoav/android-toolchain/gradle-8.13/bin/gradle --no-daemon assembleRelease testDebugUnitTest
```

Release APK: `app/app/build/outputs/apk/release/app-release.apk`.
Debug APK: `assembleDebug` -> `app/app/build/outputs/apk/debug/app-debug.apk`.
Unit test report: `app/app/build/reports/tests/testDebugUnitTest/index.html`.

Gradle uses AGP 8.11.1 and Kotlin 2.1.21; dependencies are fetched from Google
Maven and Maven Central on first build. The release build is signed with the
debug key (see `app/app/build.gradle.kts`). The repo `.gitignore` excludes
`app/.gradle/`, `app/build/`, `app/app/build/` and `app/local.properties`.
