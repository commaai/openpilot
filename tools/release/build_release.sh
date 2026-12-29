#!/usr/bin/env bash
# Builds, tests and publishes a release, on a device. The commit that's checked out here has to be pushed.
set -ex

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
SOURCE_DIR="$(git -C "$DIR" rev-parse --show-toplevel)"
cd "$SOURCE_DIR"
export PYTHONPATH="$SOURCE_DIR"

# RELEASE_DEVICES is for when a build is only for some of the devices, they all get it by default
read -ra DEVICES <<< "${RELEASE_DEVICES:-tizi mici}"
: "${RELEASE_CHANNEL:?}"
: "${STORE_URL:?where the store is served from}"

OUT="${OUT:-/data/release}"
URL="$(git remote get-url origin)"
COMMIT="$(git rev-parse HEAD)"
mkdir -p "$OUT"

# use the full CPU available for speeding up the build.
# openpilot resets the CPU frequencies when test_onroad.py runs below.
for policy in /sys/devices/system/cpu/cpufreq/policy*; do
  [ -d "$policy" ] || continue
  hardware_max="$(cat "$policy/cpuinfo_max_freq")"
  echo "$hardware_max" | sudo tee "$policy/scaling_max_freq" >/dev/null
done

# the API serves manifests/<channel>/<device>.json from the store. this branch has the same files, for when it's down
source "$DIR/identity.sh"
MANIFESTS="$OUT/api/manifests"
function get_manifests() {
  rm -rf "$MANIFESTS"
  EXISTS="$(git ls-remote "$URL" refs/heads/manifests)"  # not being able to reach it isn't the same as not having one
  if [ -n "$EXISTS" ]; then git clone --depth=1 --branch manifests "$URL" "$MANIFESTS"; else git init -b manifests "$MANIFESTS"; fi
  mkdir -p "$MANIFESTS/$RELEASE_CHANNEL"
}

# the image is made from the last one. updates only download what's different then
get_manifests
PARENT=()
for manifest in "$MANIFESTS/$RELEASE_CHANNEL"/*.json; do
  if [ -f "$manifest" ]; then PARENT=(--parent "$manifest"); fi
done

echo "[-] building T=$SECONDS"
if [ -z "$PANDA_DEBUG_BUILD" ]; then
  export CERT=/data/pandaextra/certs/release
fi
tools/release/release_image.py build "$OUT/app.img" "$URL" "${SOURCE_BRANCH:-$(git symbolic-ref --short -q HEAD || echo "$RELEASE_CHANNEL")}" "$COMMIT" "${PARENT[@]}"

echo "[-] testing T=$SECONDS"
sudo mkdir -p /tmp/release
sudo mount -o loop,ro "$OUT/app.img" /tmp/release
trap 'sudo umount /tmp/release' EXIT
(cd /tmp/release && source .venv/bin/activate && PYTHONPATH="$PWD" RELEASE=1 ./openpilot/selfdrive/test/test_onroad.py "$@")
sudo umount /tmp/release
trap - EXIT

echo "[-] publishing T=$SECONDS"
rm -rf "$OUT/store"
tools/release/release_image.py publish "$OUT/app.img" "$OUT" --url "$STORE_URL"

# the store goes first, so that what's in a manifest can always be downloaded
"${UPLOAD_STORE:?command that uploads a folder to the store}" "$OUT/store"

# another channel can get released at the same time
VERSION="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["build"]["openpilot"]["version"])' "$OUT/manifest.json")"
for attempt in 1 2 3 4 5; do
  get_manifests
  for device in "${DEVICES[@]}"; do
    cp "$OUT/manifest.json" "$MANIFESTS/$RELEASE_CHANNEL/$device.json"
  done
  git -C "$MANIFESTS" add .
  git -C "$MANIFESTS" commit --allow-empty -m "$RELEASE_CHANNEL: openpilot v$VERSION" -m "source: $COMMIT"
  if git -C "$MANIFESTS" push "$URL" HEAD:refs/heads/manifests; then break; fi
  if [ "$attempt" == 5 ]; then exit 1; fi
done
rm -rf "$MANIFESTS/.git"
find "$MANIFESTS" -mindepth 1 -maxdepth 1 ! -name "$RELEASE_CHANNEL" -exec rm -rf {} +
"$UPLOAD_STORE" "$OUT/api"

echo "[-] done T=$SECONDS"
