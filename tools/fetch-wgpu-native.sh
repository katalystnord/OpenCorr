#!/bin/sh
# Fetches wgpu-native, the library through which a graphics card is reached (oc_compute_device.h), ready-built
# as its makers publish it, and checks that it is the one meant.
#
#   tools/fetch-wgpu-native.sh linux-x86_64|linux-aarch64|macos-x86_64|macos-aarch64|windows-x86_64-gnu|windows-x86_64-msvc FOLDER
#
# FOLDER then holds the library and its two licenses. The version is that of the headers in deps/wgpu-native.
set -eu
version=v29.0.1.1
case "$1" in
    linux-x86_64) sum=95a4d90c071005a98d03eab348beaa6b07e16eb00d1dcdb9f8348f75eb97ec5a; file=libwgpu_native.so ;;
    linux-aarch64) sum=015fcdf1dbae82e614a783cc38017e5399ae0927a889fe9b69c9b664bc61b47a; file=libwgpu_native.so ;;
    macos-x86_64) sum=8e2f7378548ddd0e2cf21e7d864dda46e953f0af724855a33778b85ead206d41; file=libwgpu_native.dylib ;;
    macos-aarch64) sum=a5797a37b1adf720bcd5dcffb291edbbd5b7b14be0a3874c28e6393a655a7a3e; file=libwgpu_native.dylib ;;
    windows-x86_64-gnu) sum=d471e3614733c1d4ddd61bfd19868356477d0d37bf531bf8c6cb64a7f579bd2a; file=wgpu_native.dll ;;
    windows-x86_64-msvc) sum=7e67d7445c42aeb85e30f88930fd8d7d83ee769e3390aeb1ada75ebf3cf78132; file=wgpu_native.dll ;;
    *) echo "no such system: $1" >&2; exit 2 ;;
esac
here=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$2"
into=$(cd "$2" && pwd)
work=$(mktemp -d "$into/fetch.XXXXXX")
trap 'rm -rf "$work"' EXIT
curl -fsSL --retry 4 -o "$work/a.zip" \
    "https://github.com/gfx-rs/wgpu-native/releases/download/$version/wgpu-$1-release.zip"
is=$( (sha256sum "$work/a.zip" 2>/dev/null || shasum -a 256 "$work/a.zip") | cut -d' ' -f1)
if [ "$is" != "$sum" ]; then
    echo "wgpu-native $version for $1 is not the file meant: $is" >&2
    exit 1
fi
unzip -q -j "$work/a.zip" "lib/$file" -d "$work"
mv "$work/$file" "$into/$file"
cp "$here/deps/wgpu-native/LICENSE.MIT" "$here/deps/wgpu-native/LICENSE.APACHE" "$into/"
echo "$into/$file"
