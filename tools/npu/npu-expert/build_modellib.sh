#!/bin/sh
# Build a QNN model library .so from converter output .cpp/.bin without make.
# Run inside a container/host that has clang++, tar and objcopy.
# usage: build_modellib.sh SDK_ROOT model.cpp model.bin libname outdir
set -eu
SDK="$1"
CPP="$2"
BIN="$3"
NAME="$4"
OUTDIR="$5"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/jni" "$WORK/obj/binary" "$WORK/lib"
cp "$SDK/share/QNN/converter/jni/"*.cpp "$SDK/share/QNN/converter/jni/"*.hpp "$WORK/jni/"
cp "$SDK/share/QNN/converter/jni/linux/QnnModelPal.cpp" "$WORK/jni/"
cp "$CPP" "$WORK/jni/model_impl.cpp"
cp "$BIN" "$WORK/jni/model.bin"
tar xf "$BIN" -C "$WORK/obj/binary"
(cd "$WORK" && for f in obj/binary/*.raw; do
  objcopy -I binary -O elf64-x86-64 -B i386:x86-64 "$f" "${f%.raw}.o"
done)
for f in "$WORK"/jni/*.cpp; do
  clang++ -c -std=c++11 -march=x86-64 -O3 -fno-exceptions -fno-rtti -fPIC \
    "-DQNN_API=__attribute__((visibility(\"default\")))" \
    -I"$WORK/jni" -I"$SDK/include/QNN" "$f" -o "$WORK/obj/$(basename "$f" .cpp).o"
done
clang++ -shared -o "$WORK/lib/lib$NAME.so" "$WORK/obj/"*.o "$WORK/obj/binary/"*.o
mkdir -p "$OUTDIR"
cp "$WORK/lib/lib$NAME.so" "$OUTDIR/lib$NAME.so"
echo "built $OUTDIR/lib$NAME.so"
