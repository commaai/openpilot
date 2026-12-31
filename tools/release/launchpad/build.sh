#!/usr/bin/env bash
# Makes the launch pad, see launch_openpilot.sh. It's all of what's in the old release branches, and it never has to change:
# it installs whatever the newest version of the channel is. Runs on arm64.
#
#   build.sh OUTPUT_DIR CHANNEL ABCTL     ABCTL is agnos-builder's userspace/root/usr/sbin/abctl
set -euo pipefail

OUT="$(realpath -m "$1")"
CHANNEL="$2"
ABCTL="$(realpath "$3")"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
ROOT="$(realpath "$DIR/../../..")"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# the last one that takes over from NetworkManager. since AGNOS 21 it's in AGNOS
NETWORKD=7853f12bab3f215011f4abbe5b62294aee959e83
git -C "$ROOT" cat-file -e "$NETWORKD^{commit}" 2>/dev/null || git -C "$ROOT" fetch -q --depth=1 https://github.com/commaai/openpilot.git "$NETWORKD"
git -C "$ROOT" show "$NETWORKD:openpilot/system/networkd.py" > "$WORK/networkd.py"

EXTRA_APP="$WORK/networkd.py" "$ROOT/tools/release/pack.sh" "$WORK"
APP="$WORK/agnos-apps"

# bring our own libc and everything else that's from this machine. then all it needs from AGNOS is the kernel
find "$APP" -type f \( -name '*.so*' -o -name agnos-apps \) -exec ldd {} + | awk '$2 == "=>" && $3 ~ "^(/usr)?/lib/" {print $3}' | sort -u | xargs cp -Lnt "$APP"
cp -L /lib/ld-linux-aarch64.so.1 "$APP/"
patchelf --set-interpreter /data/openpilot/app/ld-linux-aarch64.so.1 "$APP/agnos-apps"  # it has to be a full path

rm -rf "$OUT"
mkdir -p "$OUT/common" "$OUT/openpilot/common"
mv "$APP" "$OUT/app"
install -m 755 "$ABCTL" "$OUT/abctl"
install -m 755 "$DIR/launch_openpilot.sh" "$OUT/"
ln -s launch_openpilot.sh "$OUT/launch_chffrplus.sh"  # the old updater starts this
touch "$OUT/launchpad"  # the new version's launch_openpilot.sh deletes all of this if it has this file
printf '{"installed_from": {"url": "https://github.com/commaai/openpilot.git", "branch": "%s"}}\n' "$CHANNEL" > "$OUT/app/build.json"

# what the old updater looks at. it would install another AGNOS if this wasn't the one that's running
echo 'export AGNOS_VERSION="$(< /VERSION)"' > "$OUT/launch_env.sh"
cp "$ROOT/RELEASES.md" "$OUT/"
cp "$ROOT/openpilot/common/version.h" "$OUT/common/"
cp "$ROOT/openpilot/common/version.h" "$OUT/openpilot/common/"
du -sh "$OUT"
