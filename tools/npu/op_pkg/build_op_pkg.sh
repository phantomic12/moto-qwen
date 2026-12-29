#!/bin/sh
# Build blood.OpPackage for Hexagon v73 and x86_64 (for offline context generation).
# Run inside the podman image d4f828389f8a with /home/yoav mounted.
set -eu
SDK=/home/yoav/qairt-sdk/qairt/2.53.0.261127
H=/opt/hexagon/6.7.0.0
TOOLS=$H/tools/HEXAGON_Tools/21.0.04/Tools
CXX=$TOOLS/bin/hexagon-clang++
PKG=blood.OpPackage
SRC=/home/yoav/npu-work/op-pkg
OUT=$SRC/build
mkdir -p "$OUT/hexagon-v73" "$OUT/x86_64"
INC="-I$SDK/include/QNN -I$SDK/include/QNN/HTP/core"
COM="-std=c++17 -fPIC -fvisibility=default -Wno-unused-function -Wno-format -Wno-unused-command-line-argument -DQNN_API=__attribute__((visibility(\"default\"))) -D__QAIC_HEADER_EXPORT=__attribute__((visibility(\"default\"))) -DTHIS_PKG_NAME=$PKG"
HFLAGS="$COM $INC -stdlib=libc++ -I$TOOLS/target/hexagon/include/c++/v1 -mhvx -mhvx-length=128B -mhmx -DUSE_OS_QURT -O2 -DPREPARE_DISABLED -mv73 -I$H/rtos/qurt/computev73/include/qurt -I$H/rtos/qurt/computev73/include/posix -I$H/incs -I$H/incs/stddef"
for f in BloodOpPackageInterface.cpp BloodW8MatMulBlock32.cpp; do
  $CXX $HFLAGS -c "$SRC/$f" -o "$OUT/hexagon-v73/${f%.cpp}.o"
done
$CXX -mv73 -fPIC -std=c++17 -shared -o "$OUT/hexagon-v73/libbloodOpPackage.so" \
  "$OUT"/hexagon-v73/*.o \
  -nodefaultlibs -Wl,-Bstatic -lc++ -lc++abi -lc_eh -lgcc -Wl,-Bdynamic

NDK=/home/yoav/blood/ndk/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64
mkdir -p "$SRC/libcxx"
sed 's/#define _LIBCPP_ABI_NAMESPACE __ndk1/#define _LIBCPP_ABI_NAMESPACE __1/' "$NDK/sysroot/usr/include/c++/v1/__config_site" > "$SRC/libcxx/__config_site"
XFLAGS="$COM $INC -stdlib=libc++ -I$SRC/libcxx -I$NDK/sysroot/usr/include/c++/v1 -D__HVXDBL__ -I$TOOLS/libnative/include -DUSE_OS_LINUX -fomit-frame-pointer -Wno-invalid-offsetof -Wno-error=unknown-warning-option"
for f in BloodOpPackageInterface.cpp BloodW8MatMulBlock32.cpp; do
  clang++ $XFLAGS -c "$SRC/$f" -o "$OUT/x86_64/${f%.cpp}.o"
done
clang++ -stdlib=libc++ -shared -o "$OUT/x86_64/libbloodOpPackage.so" "$OUT"/x86_64/*.o \
  -L"$NDK/lib/x86_64-unknown-linux-gnu" -Wl,-rpath-link,"$NDK/lib/x86_64-unknown-linux-gnu" \
  -Wl,--whole-archive -L"$TOOLS/libnative/lib" -lnative -Wl,--no-whole-archive \
  -L"$SDK/lib/x86_64-linux-clang" -lQnnHtp -lc++ -lc++abi -lpthread
ls -l "$OUT/hexagon-v73/libbloodOpPackage.so" "$OUT/x86_64/libbloodOpPackage.so"
