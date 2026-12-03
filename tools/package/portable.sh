#!/bin/sh
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
# tools/package/portable.sh DEB - the portable archive for any current Linux from the Ubuntu package tools/package/build.sh
# made: the same programs, with the libraries other distributions have in other versions, and install.sh, which needs no
# administrator rights.  Needs bsdtar, zstd and rootless Podman (the libraries come from the package's own distribution).
#
#   tools/package/portable.sh build/pkg/ubuntu26.04-free/xestrata-free_VERSION_amd64.deb
#
# Out: icarus-VARIANT-VERSION-linux-x86_64.tar.zst beside the deb.  Ubuntu's libssl, libcrypto, libblosc2 and libhwloc go
# in (free software, their texts in licenses/), GPU makers' libraries and drivers do not.
set -eu
[ $# -eq 1 ] && [ -f "$1" ] || { echo "usage: $0 DEB" >&2; exit 2; }
deb=$(readlink -f "$1")
root=$(cd "$(dirname "$0")/../.." && pwd)
image=$(sed -n 's/^  ubuntu26.04 | windows) image=\([^ ]*\) .*/\1/p' "$root/tools/package/build.sh")
[ -n "$image" ] || { echo "build.sh's Ubuntu image was not found" >&2; exit 1; }
work=$(mktemp -d "$(dirname "$deb")/portable.XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir "$work/deb" "$work/libs"
bsdtar -xf "$deb" -C "$work/deb"
bsdtar -xf "$work"/deb/data.tar.* -C "$work/deb"
name=$(bsdtar -xOf "$work"/deb/control.tar.* ./control | sed -n 's/^Package: *//p')
version=$(bsdtar -xOf "$work"/deb/control.tar.* ./control | sed -n 's/^Version: *//p')
out=$work/icarus-${name#xestrata-}-$version-linux-x86_64
engine=$(find "$work/deb/usr/lib" -type d -path '*/xestrata/engine')
mkdir -p "$out/licenses"
cp -R "$work/deb/usr/share/xestrata" "$out/app"
cp -R "$engine" "$out/app/engine"
cp -R "$work/deb/usr/share/doc/$name/." "$out/licenses/"
podman run --rm -v "$work/libs:/out:Z" "$image" sh -c '
  set -e
  apt-get update -q > /dev/null
  apt-get install -y -q --no-install-recommends libssl3t64 libblosc2-7 libhwloc15 > /dev/null 2>&1
  for l in libssl.so.3 libcrypto.so.3 libblosc2.so.7 libhwloc.so.15; do cp -L /usr/lib/x86_64-linux-gnu/$l /out/; done
  for p in libssl3t64 libblosc2-7 libhwloc15; do cp -L /usr/share/doc/$p/copyright /out/LICENSE-$p.txt; done'
mv "$work"/libs/*.so* "$out/app/engine/lib/"
mv "$work"/libs/LICENSE-* "$out/licenses/"
# the engine's folder is the program's own here (the Windows 7z's PACKAGED record has it relative too)
printf '{"engine": "engine", "version": "%s", "portable": true}\n' "$version" > "$out/app/PACKAGED"
find "$out/app/engine" -type f \( -name 'icarus-*' -o -name '*.so*' \) -exec objdump -T {} + 2> /dev/null |
  grep -oE 'GLIBC_2\.[0-9]+' | sort -uV | tail -n 1 | sed 's/GLIBC_//' > "$out/GLIBC"
cp "$root/NOTICE" "$out/NOTICE"
cp "$root/requirements.txt" "$out/requirements.txt"
cp "$root/tools/package/install.sh" "$out/install.sh"
bsdtar -cf - -C "$work" "$(basename "$out")" | zstd -q -T0 -10 -f -o "$(dirname "$deb")/$(basename "$out").tar.zst"
command ls -l "$(dirname "$deb")/$(basename "$out").tar.zst"
