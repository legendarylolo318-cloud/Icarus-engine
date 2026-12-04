#!/bin/sh
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
# tools/package/portable.sh PACKAGE - the portable archive for any current Linux from an Ubuntu deb or a Fedora rpm
# tools/package/build.sh made: the same programs, with the libraries other distributions have in other versions, and
# install.sh, which needs no administrator rights.  Needs bsdtar, zstd and rootless Podman (the libraries come from the
# package's own distribution).  The archive runs where the glibc and libstdc++ are at least the package distribution's
# that the programs use (GLIBC, GLIBCXX in it; install.sh checks both).
#
#   tools/package/portable.sh build/pkg/ubuntu26.04-free/icarus-free_VERSION_amd64.deb
#   tools/package/portable.sh build/pkg/fedora44-cuda13.4/icarus-contrib-cuda13.4-VERSION-REL.fc44.x86_64.rpm
#
# Out: icarus-VARIANT-VERSION-linux-x86_64.tar.zst beside the package.  The distribution's libssl, libcrypto, libblosc2
# and libhwloc go in (free software, their texts in licenses/), GPU makers' libraries and drivers do not.
set -eu
[ $# -eq 1 ] && [ -f "$1" ] || { echo "usage: $0 DEB|RPM" >&2; exit 2; }
deb=$(readlink -f "$1")
root=$(cd "$(dirname "$0")/../.." && pwd)
work=$(mktemp -d "$(dirname "$deb")/portable.XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir "$work/deb" "$work/libs"
case $deb in
  *.deb)
    dist=ubuntu26.04
    bsdtar -xf "$deb" -C "$work/deb"
    bsdtar -xf "$work"/deb/data.tar.* -C "$work/deb"
    name=$(bsdtar -xOf "$work"/deb/control.tar.* ./control | sed -n 's/^Package: *//p')
    version=$(bsdtar -xOf "$work"/deb/control.tar.* ./control | sed -n 's/^Version: *//p') ;;
  *.rpm)
    # NAME-VERSION-RELEASE.fcNN.x86_64.rpm: the distribution from fcNN, the version as the deb's (VERSION-RELEASE)
    base=$(basename "$deb" .x86_64.rpm)
    dist=fedora${base##*.fc}
    base=${base%.fc*}
    name=${base%-*-*}
    version=${base#"$name"-}
    bsdtar -xf "$deb" -C "$work/deb" ;;
  *) echo "$0: $deb is neither a deb nor an rpm" >&2; exit 2 ;;
esac
image=$(sed -n "s/^  \(.*[ |]\)\{0,1\}$dist\( | [a-z0-9.]*\)*) image=\([^ ]*\) .*/\3/p" "$root/tools/package/build.sh")
[ -n "$image" ] || { echo "build.sh's $dist image was not found" >&2; exit 1; }
out=$work/icarus-${name#icarus-}-$version-linux-x86_64
engine=$(find "$work/deb/usr" -type d -path '*/xestrata/engine')
mkdir -p "$out/licenses"
cp -R "$work/deb/usr/share/xestrata" "$out/app"
cp -R "$engine" "$out/app/engine"
cp -R "$work/deb/usr/share/doc/$name/." "$out/licenses/"
case $dist in
  ubuntu*)
    podman run --rm -v "$work/libs:/out:Z" "$image" sh -c '
      set -e
      apt-get update -q > /dev/null
      apt-get install -y -q --no-install-recommends libssl3t64 libblosc2-7 libhwloc15 > /dev/null 2>&1
      for l in libssl.so.3 libcrypto.so.3 libblosc2.so.7 libhwloc.so.15; do cp -L /usr/lib/x86_64-linux-gnu/$l /out/; done
      for p in libssl3t64 libblosc2-7 libhwloc15; do cp -L /usr/share/doc/$p/copyright /out/LICENSE-$p.txt; done' ;;
  fedora*)
    # the sonames the programs need (blosc2's changes between Fedora releases), each from the package that has it
    sonames=$(find "$engine" -type f \( -name 'icarus-*' -o -name '*.so*' \) -exec objdump -p {} + 2> /dev/null |
      awk '/NEEDED/ {print $2}' | grep -E '^lib(ssl|crypto|blosc2|hwloc)\.so' | sort -u | tr '\n' ' ')
    podman run --rm -v "$work/libs:/out:Z" -e "SONAMES=$sonames" "$image" sh -c '
      set -e
      dnf install -y -q --setopt=tsflags= openssl-libs blosc2 hwloc-libs > /dev/null 2>&1   # with their documentation
      for l in $SONAMES; do cp -L /usr/lib64/$l /out/; done
      # what those link besides the C and C++ runtimes (blosc2 links zlib-ng, which Arch does not install by default)
      pkgs="openssl-libs blosc2 hwloc-libs"
      for d in $(ldd /out/*.so* | awk "/=> \// {print \$3}" | sort -u); do
        case ${d##*/} in libz.so.1|libzstd.so.1|liblz4.so.1|liblzma.so.5|libudev.so.1) continue ;; esac   # in every distribution
        o=$(rpm -qf --qf "%{NAME}" "$d")
        case $o in glibc|libgcc|libstdc++|openssl-libs|blosc2|hwloc-libs) continue ;; esac
        cp -L "$d" /out/
        case " $pkgs " in *" $o "*) ;; *) pkgs="$pkgs $o" ;; esac
      done
      dnf reinstall -y -q --setopt=tsflags= $pkgs > /dev/null 2>&1 || true   # one the image had without its documentation
      for p in $pkgs; do
        # its license files, and a COPYING or LICENSE filed as documentation (hwloc-libs has its text only there)
        for f in $({ rpm -qL "$p"; rpm -ql "$p" | grep -iE "/(copying|license)[^/]*$"; } | sort -u); do
          cp -L "$f" "/out/LICENSE-$p-$(basename "${f%.txt}").txt"
        done
      done' ;;
esac
mv "$work"/libs/*.so* "$out/app/engine/lib/"
mv "$work"/libs/LICENSE-* "$out/licenses/"
# the engine's folder is the program's own here (the Windows 7z's PACKAGED record has it relative too)
printf '{"engine": "engine", "version": "%s", "portable": true}\n' "$version" > "$out/app/PACKAGED"
find "$out/app/engine" -type f \( -name 'icarus-*' -o -name '*.so*' \) -exec objdump -T {} + 2> /dev/null |
  grep -oE 'GLIBC_2\.[0-9]+' | sort -uV | tail -n 1 | sed 's/GLIBC_//' > "$out/GLIBC"
find "$out/app/engine" -type f \( -name 'icarus-*' -o -name '*.so*' \) -exec objdump -T {} + 2> /dev/null |
  grep -oE 'GLIBCXX_3\.4\.[0-9]+' | sort -uV | tail -n 1 > "$out/GLIBCXX"
cp "$root/NOTICE" "$out/NOTICE"
cp "$root/requirements.txt" "$out/requirements.txt"
cp "$root/tools/package/install.sh" "$out/install.sh"
bsdtar -cf - -C "$work" "$(basename "$out")" | zstd -q -T0 -10 -f -o "$(dirname "$deb")/$(basename "$out").tar.zst"
command ls -l "$(dirname "$deb")/$(basename "$out").tar.zst"
