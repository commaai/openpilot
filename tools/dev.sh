#!/usr/bin/env bash
# Work on openpilot on a device. / is read-only and replaced by updates, so changes go in an overlay on /data:
#
#   /data/dev/<build>/upper
#
# It belongs to the build it was made on. A different build in the slot doesn't get it, so old files
# never end up on top of new ones. Updates are paused while it's in use.
set -e

TREE="${DEV_TREE:-/openpilot}"
DEV="${DEV_ROOT:-/data/dev}"

if mountpoint -q "$TREE"; then
  ACTIVE=1
  BUILD="$(cat "$DEV/active" 2>/dev/null)"
else
  BUILD="$(sha256sum "$TREE/build.json" 2>/dev/null | cut -c1-12)"
fi
OVERLAY="$DEV/$BUILD"

function mount_overlay() {
  sudo mount -t overlay overlay -o "lowerdir=$TREE,upperdir=$OVERLAY/upper,workdir=$OVERLAY/work" "$TREE"
  echo "$BUILD" > "$DEV/active"
}

case "$1" in
  # for launch_openpilot.sh: succeeds if it mounted something
  mount)
    [ -z "$ACTIVE" ] && [ -n "$BUILD" ] && [ -d "$OVERLAY/upper" ] && mount_overlay
    ;;

  setup)
    if [ -n "$ACTIVE" ]; then
      echo "$TREE is already set up, changes are in $OVERLAY"
      exit 0
    fi
    [ -n "$BUILD" ] || { echo "$TREE isn't a build"; exit 1; }
    mkdir -p "$OVERLAY/upper" "$OVERLAY/work"
    mount_overlay
    # don't leave half a checkout behind, like when there's no internet
    trap 'cd / && sudo umount -l "$TREE" && sudo rm -rf "${OVERLAY:?}" && echo "failed, nothing changed"' ERR
    cd "$TREE"
    if [ ! -d .git ]; then
      # a release only has what's needed to run it, so get its source
      function build_info() { python3 -c "import json; print(json.load(open('build.json'))['openpilot']['$1'])"; }
      git init -q
      git remote add origin "$(build_info git_origin)"
      git fetch --depth=1 origin "$(build_info git_commit)"
      git checkout -q --force -B dev FETCH_HEAD
      git config --file .gitmodules --get-regexp '\.path$' | cut -d" " -f2 | xargs rm -rf
      git submodule update --init --depth=1
      ./lfs.py pull
    fi
    # from now on, this is a normal checkout: launching it builds it, and git has the version
    rm -f build.json
    echo "$TREE is ready to work in. restart openpilot to use it: op start"
    ;;

  undo)
    [ -d "$OVERLAY" ] || { echo "nothing to undo"; exit 0; }
    mv "$OVERLAY" "$DEV/old-$BUILD-$(date +%s)"
    echo "back to the installed build after a reboot. your changes are still in $DEV"
    ;;

  *)
    echo "usage: dev.sh setup|undo"
    exit 1
    ;;
esac
