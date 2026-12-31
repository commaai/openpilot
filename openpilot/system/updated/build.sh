#!/usr/bin/env bash
# Everything that has to be done to a checkout before it can run on a device.
#
#   build.sh            do it
#   build.sh check      is there nothing left to do? launch_openpilot.sh runs this on every boot
#   build.sh can_build  can it be done here? if not, openpilot has to be installed again
#   build.sh submodules, build.sh files     download what git clone doesn't
#   build.sh image      do it, and get it ready for a read-only image. with RELEASE=1, also remove what isn't needed to run
#   build.sh slot       build in a slot with AGNOS in it. updated.py runs this
set -e

UPDATED="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
ROOT="${UPDATED%/openpilot/system/updated}"
cd "$ROOT"

export PATH="/usr/local/venv/bin:$PATH" PYTHONPATH="$ROOT"  # AGNOS has the dependencies
PACKAGES=(msgq_repo/msgq opendbc_repo/opendbc rednose_repo/rednose teleoprtc_repo/teleoprtc tinygrad_repo/tinygrad)

function is_right_agnos() {
  grep -q "\"agnos\": \"$(cat /VERSION)\"" "$UPDATED/os.json"
}

function limit_memory() {
  # without this, a build that needs too much freezes the whole device. with it, something in the build gets killed instead.
  # openpilot is at -500, and at that score the kernel kills the shell just as likely as a large compiler
  sudo sh -c 'cd /sys/fs/cgroup && mkdir -p build && awk "/MemAvailable/ {m = \$2 - 300000; printf \"%dK\", (m > 100000) ? m : 100000}" /proc/meminfo > build/memory.max && echo "$0" > build/cgroup.procs && echo 0 > "/proc/$0/oom_score_adj"' "$1"
}

function build() {
  for p in "${PACKAGES[@]}"; do ln -sfn "$p" "${p#*/}"; done

  echo "step: building"
  # losing power leaves empty files in scons's cache, and it would use those, or give up on its lock
  find /data/scons_cache -type f -size 0 -delete 2>/dev/null || true
  # some files need 1 GB to compile. if it was too much, what's done stays done
  scons -j4 || scons -j2 || scons -j1
}

case "$1" in
  "")
    if [ "$ROOT" != "/app" ]; then limit_memory $$; fi  # that's in a slot, which has it already
    build
    ;;

  check)
    # this can't write anything to /data. it could be full, and that doesn't make openpilot broken
    is_right_agnos || exit 1
    # an installed build is read-only, and it doesn't have the source to check
    [ -f build.json ] || scons -q >/dev/null 2>&1
    ;;

  # updated.py has its own checkout, and gives us its cache. in someone else's, there could be work in the submodules
  submodules)
    if [ -n "$2" ]; then
      git submodule sync -q
      git submodule update --progress --init --force --depth=1
    else
      git submodule status | sed -n 's/^-[0-9a-f]* //p' | xargs -r git submodule update --progress --init --depth=1 --
    fi
    ;;

  files)
    if [ -n "$2" ]; then export OPENPILOT_LFS_STORE="$2/lfs"; fi  # or there would be a second copy of them in the slot
    if [ "$BIG_MODEL" != 1 ]; then SKIP=(--exclude "openpilot/selfdrive/modeld/models/big_*"); fi  # it's large, and only a chestnut can run it
    ./lfs.py pull "${SKIP[@]}"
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
      find . -type f \( -name '*.a' -o -name '*.o' -o -name '*.os' -o -name '*.onnx' \) -print0 | xargs -0 rm -f
      rm -rf .git ./*/.git .sconsign.dblite compile_commands.json alfred.toml tools/release
    else
      git config core.checkStat minimal  # the copy has new inodes. git would read it all, and store the LFS files again
      git status >/dev/null  # refreshes the index. it's slow without this, and can't be written later
    fi
    # neither can python's caches. checked-hash doesn't depend on timestamps, and notices edits
    find . -name __pycache__ -prune -exec rm -rf {} +
    python -W ignore -m compileall -qq -j6 --invalidation-mode checked-hash . || true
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
    (read -r <&3 || kill -9 0) >/dev/null 2>&1 &  # the updater reads our output until nobody has it open
    trap "kill $!; pkill -9 --cgroup /build --uid $USER_ID || true" EXIT

    limit_memory $$

    echo "step: copying"
    mkdir -p "$SLOT"
    mkfs.ext4 -qF -b 4096 -m 0 -O ^has_journal -E "nodiscard,offset=$OFFSET" "$APP" "$(((SIZE - OFFSET) / 4096))"
    mount -o ro,noload "$DEVICE" "$SLOT"
    mount -o "noatime,loop,offset=$OFFSET" "$APP" "$SLOT/app"
    rmdir "$SLOT/app/lost+found"
    cp -a "$ROOT/." "$SLOT/app"

    mount -t proc proc "$SLOT/proc"
    for d in dev sys; do mount --rbind "/$d" "$SLOT/$d"; done
    for d in tmp run var home data; do mount -t tmpfs tmpfs "$SLOT/$d"; done
    chmod 1777 "$SLOT/tmp"
    install -d -o "$USER_ID" "$SLOT/home/comma" /data/scons_cache
    mkdir -p "$SLOT/data/scons_cache"
    mount --bind /data/scons_cache "$SLOT/data/scons_cache"
    if [ -n "$CERT" ]; then
      install -m 600 -o "$USER_ID" "$CERT" "$SLOT/data/cert"
      export CERT=/data/cert
    fi

    export HOME=/home/comma CC=clang CXX=clang++ LANG=C.UTF-8
    chroot --userspec="$USER_ID:$USER_ID" --groups="$(id -G "$USER_ID" | tr ' ' ',')" "$SLOT" \
      /app/openpilot/system/updated/build.sh image
    # python and git can leave helpers running for a bit, and the slot can't be unmounted until they're gone
    while pkill -9 --cgroup /build --uid "$USER_ID"; do sleep 0.1; done

    if [ -n "$APP_IMAGE" ]; then
      # just the files, without what got deleted. they go into a copy of the last release, so what's the same in this one
      # stays where it is, and updates don't have to write it again
      NEW="$SLOT/tmp/new"
      mkdir "$NEW"
      if ! mount -o loop,noatime "$APP_IMAGE.new" "$NEW" ||
         ! rsync -rlpgoD --checksum --inplace --delete-before --exclude=/lost+found "$SLOT/app/" "$NEW"; then
        echo "making a new filesystem"  # it's the first one, or it doesn't fit
        umount "$NEW" || true
        rm -f "$APP_IMAGE.new"
        MB="$(du -sm "$SLOT/app" | cut -f1)"
        # always the same UUID. it's in the checksum of every folder, so a random one makes all of them new in every update
        # and a multiple of 128 MB (ext4's block group). otherwise, 1 MB more or less can move almost every file
        mkfs.ext4 -qF -b 4096 -m 0 -O ^has_journal -U 6f70656e-7069-4c6f-9400-000000000000 -d "$SLOT/app" "$APP_IMAGE.new" "$(((MB + 200) / 128 * 128))M"
      fi
    fi
    umount --recursive "$SLOT"
    if [ -n "$APP_IMAGE" ]; then e2fsck -fn "$APP_IMAGE.new"; mv "$APP_IMAGE.new" "$APP_IMAGE"; fi
    ;;

  *) echo "unknown command: $1"; exit 1 ;;
esac
