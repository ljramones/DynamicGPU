#!/bin/sh
# From any directory: sh build-interval-bridge.sh /absolute/path/to/libtrace.dylib
set -eu
test "$#" = 1
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
repo=$(CDPATH='' cd -- "$here/../../../.." && pwd)
src="$repo/dynamis-gpu-metal/src/main/native"
scratch=$(mktemp -d)
trap 'rm -f "$scratch/dynamis_metal.m" && rmdir "$scratch"' EXIT
cp "$src/dynamis_metal.m" "$scratch"
patch -s -d "$scratch" -p1 < "$here/metal-intervals.patch"
xcrun clang -std=c11 -fno-objc-arc -fblocks -dynamiclib -mmacosx-version-min=13.0 -I"$src" \
  -framework Foundation -framework Metal -Wl,-install_name,@rpath/libdynamis_metal.dylib "$scratch/dynamis_metal.m" -o "$1"
