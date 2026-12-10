#!/usr/bin/env bash
set -euo pipefail

url=$1
expected=$2
ref=${3:-}

branch_moved() {
  [ -n "$ref" ] || return 1
  local remote
  remote=$(git ls-remote "https://github.com/${GIT_REPO:-commaai/openpilot}.git" "$ref" | awk -v ref="$ref" '$2 == ref { print $1 }') || return 1
  if [ "$remote" != "$expected" ]; then
    echo "Skipping: $ref is now ${remote:-deleted} (expected $expected)"
    return 0
  fi
  return 1
}

if branch_moved; then
  exit 0
fi

data=$(mktemp -d /data/test-install.XXXXXX)
cleanup() {
  local rc=$?
  cd /
  rm -rf "$data"
  if [ "$rc" -ne 0 ] && branch_moved; then
    exit 0
  fi
  exit "$rc"
}
trap cleanup EXIT
cd "$data"

curl -fsSL -A "AGNOSSetup-$(cat /VERSION)" -H "X-openpilot-device-type: mici" "$url" -o installer
chmod +x installer

sudo unshare --mount sh -ec '
  mount --bind . /data
  runuser --login comma -c /data/installer &
  while [ ! -f /data/continue.sh ] && kill -0 "$!" 2>/dev/null; do sleep 0.1; done
  [ -f /data/continue.sh ] && kill "$!" 2>/dev/null || true
  wait "$!" || [ -f /data/continue.sh ]
'

test -x continue.sh
cd openpilot
test -x ./launch_openpilot.sh
expected_commit=$(git rev-parse --verify "$expected^{commit}")
test "$(git rev-parse HEAD)" = "$expected_commit"
git submodule status --recursive | awk '/^[-+U]/ { print; exit 1 }'
git lfs ls-files | awk '$2 == "-" { print "Unresolved LFS pointer:", $0; exit 1 }'
