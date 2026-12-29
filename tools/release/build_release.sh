#!/usr/bin/env bash
# Builds, tests and publishes a release, on a device. The commit that's checked out here has to be pushed.
set -ex

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
SOURCE_DIR="$(git -C "$DIR" rev-parse --show-toplevel)"
cd "$SOURCE_DIR"
export PYTHONPATH="$SOURCE_DIR"

# RELEASE_DEVICES is for when a build is only for some of the devices, they all get it by default
read -ra DEVICES <<< "$RELEASE_DEVICES"
NAMES="$(python3 openpilot/common/channels.py "${RELEASE_CHANNEL:?}" "${DEVICES[@]}")"
mapfile -t BRANCHES <<< "$NAMES"
: "${STORE_URL:?where the store is served from}"
[ -n "${MANIFEST_KEY:+set}" ] || { echo "MANIFEST_KEY is what signs the manifest"; exit 1; }  # -x prints what this expands to

OUT="${OUT:-/data/release}"
URL="$(git remote get-url origin)"
COMMIT="$(git rev-parse HEAD)"
mkdir -p "$OUT/parents"

# use the full CPU available for speeding up the build.
# openpilot resets the CPU frequencies when test_onroad.py runs below.
for policy in /sys/devices/system/cpu/cpufreq/policy*; do
  [ -d "$policy" ] || continue
  hardware_max="$(cat "$policy/cpuinfo_max_freq")"
  echo "$hardware_max" | sudo tee "$policy/scaling_max_freq" >/dev/null
done

echo "[-] building T=$SECONDS"
if [ -z "$PANDA_DEBUG_BUILD" ]; then
  export CERT=/data/pandaextra/certs/release
fi
tools/release/release_image.py build "$OUT/system.img" "$URL" "${SOURCE_BRANCH:-$(git rev-parse --abbrev-ref HEAD)}" "$COMMIT"

echo "[-] testing T=$SECONDS"
sudo mkdir -p /tmp/release
sudo mount -o loop,ro "$OUT/system.img" /tmp/release
trap 'sudo umount /tmp/release' EXIT
(cd /tmp/release/openpilot && source .venv/bin/activate && PYTHONPATH="$PWD" RELEASE=1 ./openpilot/selfdrive/test/test_onroad.py "$@")
sudo umount /tmp/release
trap - EXIT

echo "[-] publishing T=$SECONDS"
# deltas are from what's in the branches now
PARENTS=()
for branch in "${BRANCHES[@]}"; do
  if git fetch --depth=1 origin "$branch" && git show FETCH_HEAD:manifest.jwt > "$OUT/parents/$branch.jwt"; then
    PARENTS+=(--parent "$OUT/parents/$branch.jwt")
  fi
done
tools/release/release_image.py publish "$OUT/system.img" "$OUT" --url "$STORE_URL" "${PARENTS[@]}"

tools/release/release_image.py sign "$OUT/manifest.json" "$OUT/manifest.jwt" "${BRANCHES[@]}"

# the store goes first, so that what's in a manifest can always be downloaded
"${UPLOAD_STORE:?command that uploads a folder to the store}" "$OUT/store"

# the API serves these
rm -rf "$OUT/api"
mkdir -p "$OUT/api/manifests"
for branch in "${BRANCHES[@]}"; do
  cp "$OUT/manifest.jwt" "$OUT/api/manifests/$branch"
done
"$UPLOAD_STORE" "$OUT/api"

# and these are for when it's down
source "$DIR/identity.sh"
rm -rf "$OUT/branch"
mkdir "$OUT/branch"
cd "$OUT/branch"
cp "$OUT/manifest.jwt" .
git init -q
git add -f .
git commit -qm "openpilot v$(python3 -c 'import json; print(json.load(open("../manifest.json"))["build"]["openpilot"]["version"])')

source: $COMMIT"
REFS=()
for branch in "${BRANCHES[@]}"; do
  REFS+=("HEAD:refs/heads/$branch")
done
git push -f "$URL" "${REFS[@]}"

echo "[-] done T=$SECONDS"
