#!/bin/sh
# Build boot-ai-proxy for the host (test) and the phone (linux/arm64).
# Usage: sh tools/boot-ai/build.sh [outdir]
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out="${1:-$here/bin}"
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$here/proxy"
ld="-s -w -buildid="
echo "host build..."
go build -trimpath -ldflags "$ld" -o "$out/boot-ai-proxy" .
echo "phone build (linux/arm64, static)..."
CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -trimpath -ldflags "$ld" -o "$out/boot-ai-proxy-arm64" .
ls -lh "$out"
