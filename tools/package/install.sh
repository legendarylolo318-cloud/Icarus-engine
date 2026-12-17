#!/bin/sh
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
# Icarus's installer for Linux without administrator rights: run from the unpacked portable archive
# (tools/package/portable.sh).  It asks for no password and changes nothing outside this user's home.
#
#   ./install.sh             install or update; then `icarus` sets a model up
#   ./install.sh --helper    the same, and this PC becomes another PC's helper (docs/NET_EXPERTS.md)
#   ./install.sh --uninstall take the program out (models, settings and pairings stay: `icarus --remove-data` first)
#
# The program goes to ~/.local/lib/icarus, its command to ~/.local/bin/icarus.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
lib=$HOME/.local/lib/icarus
bin=$HOME/.local/bin
die() { echo "Icarus cannot be installed: $1" >&2; exit 1; }

helper=0
case "${1:-}" in
  "") ;;
  --helper) helper=1 ;;
  --uninstall)
    if [ -x "$bin/icarus" ]; then "$bin/icarus" --helper off || true; fi
    rm -rf "$lib"
    rm -f "$bin/icarus"
    echo "Icarus is removed.  Models, settings and pairings are still in ~/.local/share/xestrata and ~/.config/xestrata."
    exit 0 ;;
  *) echo "usage: $0 [--helper|--uninstall]" >&2; exit 2 ;;
esac

[ "$(id -u)" != 0 ] || die "run it as your own user, not as root"
[ "$(uname -m)" = x86_64 ] || die "it needs a 64-bit Intel or AMD processor"
grep -qw avx2 /proc/cpuinfo || die "this processor has no AVX2, which the package is built for; with AVX, build Icarus from the source (./setup.sh builds it for this CPU)"
need=$(cat "$here/GLIBC")
have=$(getconf GNU_LIBC_VERSION 2>/dev/null | sed 's/.* //')
[ -n "$have" ] || die "this Linux does not use glibc"
[ "$(printf '%s\n%s\n' "$need" "$have" | sort -V | head -n 1)" = "$need" ] ||
  die "this Linux is too old (glibc $have, $need is needed: Fedora 44, Ubuntu 26.04, or a current Arch)"
# the C++ runtime: the newest GLIBCXX version the programs use must be in this Linux's libstdc++
cxx=$(cat "$here/GLIBCXX" 2> /dev/null || true)
if [ -n "$cxx" ]; then
  stdcxx=$(/sbin/ldconfig -p 2> /dev/null | sed -n 's/.*libstdc++\.so\.6 (libc6,x86-64) => //p' | head -n 1)
  for f in /usr/lib64/libstdc++.so.6 /usr/lib/x86_64-linux-gnu/libstdc++.so.6 /usr/lib/libstdc++.so.6; do
    [ -n "$stdcxx" ] || [ ! -e "$f" ] || stdcxx=$f
  done
  [ -z "$stdcxx" ] || grep -q "$cxx" "$stdcxx" ||
    die "this Linux's C++ runtime is too old ($cxx is needed: Fedora 44, or a current Arch)"
fi
command -v python3 > /dev/null || die "Python 3.10 or later is missing: install your distribution's python3"
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || die "Python 3.10 or later is needed"
if [ -e /proc/driver/nvidia/version ] && ! grep -q '"license": *"contrib"' "$here/app/engine/BUILD.json"; then
  echo "Note: this PC has an NVIDIA GPU, which this archive (free) does not compute on.  Take the contrib archive for it."
fi

# an installation under the project's earlier name: its program goes, the settings, models and pairings stay
if [ -d "$HOME/.local/lib/xestrata" ] && [ -f "$bin/xestrata" ] && grep -q "installer" "$bin/xestrata"; then
  echo "replacing the earlier installation (xestrata) ..."
  rm -rf "$HOME/.local/lib/xestrata"
  rm -f "$bin/xestrata"
fi
echo "installing into $lib ..."
mkdir -p "$(dirname "$lib")" "$bin"
new=$lib.new
rm -rf "$new"
mkdir -p "$new"
cp -R "$here/app" "$here/licenses" "$here/NOTICE" "$new/"
echo "installing the Python packages ..."
if command -v uv > /dev/null; then
  uv venv -q --relocatable "$new/venv" && uv pip install -q --python "$new/venv/bin/python" -r "$here/requirements.txt" ||
    die "the Python packages could not be installed (no internet?)"
else
  python3 -m venv --copies "$new/venv" 2> /dev/null ||
    die "Python's venv is missing (Debian and Ubuntu: sudo apt install python3-venv)"
  "$new/venv/bin/python" -m pip install -q --disable-pip-version-check -r "$here/requirements.txt" ||
    die "the Python packages could not be installed (no internet?)"
fi
# the new one in place of the old in one step; a running helper is restarted below
old=$lib.old
rm -rf "$old"
[ ! -d "$lib" ] || mv "$lib" "$old"
mv "$new" "$lib"
rm -rf "$old"
cat > "$bin/icarus" <<EOF
#!/bin/sh
# written by Icarus's installer
PYTHONDONTWRITEBYTECODE=1
export PYTHONDONTWRITEBYTECODE
app="$lib/app"
python="$lib/venv/bin/python"
case "\${1:-}" in
  chat) shift; exec "\$python" "\$app/chat.py" "\$@" ;;
  monitor) shift; exec "\$python" "\$app/monitor.py" "\$@" ;;
  images) shift; exec "\$python" "\$app/tools/image/install.py" "\$@" ;;
  gui) shift; exec "\$python" "\$app/setup.py" --gui "\$@" ;;
esac
exec "\$python" "\$app/setup.py" "\$@"
EOF
chmod +x "$bin/icarus"
if systemctl --user is-enabled icarus-helper.service > /dev/null 2>&1; then systemctl --user restart icarus-helper.service; fi

echo
echo "Icarus is installed."
case ":$PATH:" in
  *":$bin:"*) cmd=icarus ;;
  *) cmd=$bin/icarus; echo "Your shell does not look in $bin: use the whole path below, or log in again." ;;
esac
if [ "$helper" = 1 ]; then
  "$bin/icarus" --helper on
  "$bin/icarus" --helper pair
else
  echo "Set a model up and start it:  $cmd"
  echo "Make this PC a helper:        $cmd --helper on"
fi
