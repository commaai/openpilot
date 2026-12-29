#!/usr/bin/env bash
# Everything that has to be done to a checkout before it can run on a device.
#
#   build.sh            do it
#   build.sh check      is there nothing left to do? launch_openpilot.sh runs this on every boot
#   build.sh can_build  can it be done here? if not, openpilot has to be installed again
#   build.sh image      do it, and get it ready for a read-only image. with RELEASE=1, also remove what isn't needed to run
#   build.sh slot       build in a slot with AGNOS in it. updated.py runs this
set -e

UPDATED="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
ROOT="${UPDATED%/openpilot/system/updated}"
cd "$ROOT"

export XDG_CACHE_HOME=/data/updater/cache
export UV_PROJECT_ENVIRONMENT="$ROOT/.venv" UV_PYTHON=/usr/bin/python3 UV_PYTHON_PREFERENCE=only-system UV_LINK_MODE=copy
export PATH="$ROOT/.venv/bin:$PATH" PYTHONPATH="$ROOT"
PACKAGES=(msgq_repo/msgq opendbc_repo/opendbc rednose_repo/rednose teleoprtc_repo/teleoprtc tinygrad_repo/tinygrad)

function sync_venv() {
  # the submodules are imported from the checkout instead
  uv sync --quiet --frozen --no-default-groups --extra submodules --no-install-project \
    --no-install-package={msgq-ipc,opendbc,pandacan,rednose,teleoprtc,tinygrad} "$@"
}

function is_right_agnos() {
  grep -q "\"agnos\": \"$(cat /VERSION)\"" "$UPDATED/os.json"
}

function limit_memory() {
  # without this, a build that needs too much freezes the whole device. with it, something in the build gets killed instead
  sudo sh -c 'cd /sys/fs/cgroup && mkdir -p build && awk "/MemAvailable/ {printf \"%dK\", \$2 - 300000}" /proc/meminfo > build/memory.max && echo "$0" > build/cgroup.procs' "$1"
}

function build() {
  echo "step: getting dependencies"
  sync_venv
  for p in "${PACKAGES[@]}"; do ln -sfn "$p" "${p#*/}"; done

  echo "step: building"
  # some files need 1 GB to compile. if it was too much, what's done stays done
  scons -j"${JOBS:-4}" || scons -j2 || scons -j1
}

case "$1" in
  "")
    if [ "$ROOT" != "/openpilot" ]; then limit_memory $$; fi  # that's in a slot, which has it already
    build
    ;;

  check)
    # this can't write anything to /data. it could be full, and that doesn't make openpilot broken
    is_right_agnos && sync_venv --check --no-cache || exit 1
    # an installed build is read-only, and it doesn't have the source to check
    [ -f build.json ] || scons -q >/dev/null 2>&1
    ;;

  can_build) [ ! -f build.json ] && is_right_agnos ;;

  image)
    env -u RELEASE bash "$UPDATED/build.sh"
    if [ -n "$CERT" ]; then
      scons panda/  # release firmware, signed with this
    fi
    echo "step: finishing"
    if [ -n "$RELEASE" ]; then
      tools/release/release_files.py --remove
      find . -path ./.venv -prune -o -type f \( -name '*.a' -o -name '*.o' -o -name '*.os' -o -name '*.onnx' \) -print0 | xargs -0 rm -f
      rm -rf .git ./*/.git .sconsign.dblite compile_commands.json alfred.toml tools/release
    else
      git status >/dev/null  # refreshes the index. it's slow without this, and can't be written later
    fi
    # neither can python's caches. checked-hash doesn't depend on timestamps, and notices edits
    find . -name __pycache__ -prune -exec rm -rf {} +
    python -W ignore -m compileall -qq -j "${JOBS:-6}" --invalidation-mode checked-hash . || true
    ;;

  slot)
    # root runs this, with its own mounts and session. the updater that's calling can be older than this file
    DEVICE="$2" USER_ID="$3" CACHE="$4" SLOT="$4/slot"
    # openpilot goes after AGNOS. a release has its own file for it, which is only large while building
    APP="$DEVICE"
    OFFSET="$(dumpe2fs -h "$DEVICE" 2>/dev/null | awk '/^Block count:/ {n=$3} /^Block size:/ {printf "%d", n*$3}')"
    if [ -n "$APP_IMAGE" ]; then APP="$APP_IMAGE" OFFSET=0; fi
    if [ -b "$APP" ]; then SIZE="$(blockdev --getsize64 "$APP")"; else SIZE="$(stat -c %s "$APP")"; fi
    # stdin closes when the updater is gone. everything in this session stops then
    exec 3<&0
    (read -r <&3 || kill -9 0) &
    trap "kill $!" EXIT

    limit_memory $$

    echo "step: copying"
    mkdir -p "$SLOT"
    mkfs.ext4 -qF -b 4096 -m 0 -O ^has_journal -E "nodiscard,offset=$OFFSET" "$APP" "$(((SIZE - OFFSET) / 4096))"
    mount -o ro,noload "$DEVICE" "$SLOT"
    mount -o "noatime,loop,offset=$OFFSET" "$APP" "$SLOT/openpilot"
    rmdir "$SLOT/openpilot/lost+found"
    cp -a "$ROOT/." "$SLOT/openpilot"
    rm -rf "$SLOT/openpilot/.venv"  # it has the path it was made for

    mount -t proc proc "$SLOT/proc"
    for d in dev sys; do mount --rbind "/$d" "$SLOT/$d"; done
    for d in tmp run var home data; do mount -t tmpfs tmpfs "$SLOT/$d"; done
    chmod 1777 "$SLOT/tmp"
    install -d -o "$USER_ID" "$SLOT/home/comma" "$CACHE/cache" /data/scons_cache
    mkdir -p "$SLOT/data/updater/cache" "$SLOT/data/scons_cache"
    mount --bind "$CACHE/cache" "$SLOT/data/updater/cache"
    mount --bind /data/scons_cache "$SLOT/data/scons_cache"
    install -D -m 644 /etc/resolv.conf "$SLOT/run/systemd/resolve/stub-resolv.conf"  # where /etc/resolv.conf links to
    if [ -n "$CERT" ]; then
      install -m 600 -o "$USER_ID" "$CERT" "$SLOT/data/cert"
      export CERT=/data/cert
    fi

    export HOME=/home/comma CC=clang CXX=clang++ LANG=C.UTF-8
    chroot --userspec="$USER_ID:$USER_ID" --groups="$(id -G "$USER_ID" | tr ' ' ',')" "$SLOT" \
      /openpilot/openpilot/system/updated/build.sh image
    # python and git can leave helpers running for a bit, and the slot can't be unmounted until they're gone
    while pkill -9 --session 0 --uid "$USER_ID"; do sleep 0.1; done

    if [ -n "$APP_IMAGE" ]; then
      # just the files, without what got deleted and all the free space
      MB="$(du -sm "$SLOT/openpilot" | cut -f1)"
      # always the same UUID. it's in the checksum of every folder, so a random one makes all of them new in every update
      mkfs.ext4 -qF -b 4096 -m 0 -O ^has_journal -U 6f70656e-7069-4c6f-9400-000000000000 -d "$SLOT/openpilot" "$APP_IMAGE.new" "$((MB * 105 / 100 + 32))M"
    fi
    umount --recursive "$SLOT"
    if [ -n "$APP_IMAGE" ]; then mv "$APP_IMAGE.new" "$APP_IMAGE"; fi
    ;;

  *) echo "unknown command: $1"; exit 1 ;;
esac
