#!/usr/bin/env bash

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null && pwd )"

source "$DIR/launch_env.sh"

function agnos_init {
  # set success flag for current boot slot. nothing until an AGNOS update needs it, so it runs alongside
  sudo abctl --set_success &
  local abctl_pid=$!

  # TODO: move this to agnos
  if compgen -G "/data/etc/NetworkManager/system-connections/*.nmmeta" > /dev/null; then
    sudo rm -f /data/etc/NetworkManager/system-connections/*.nmmeta
  fi
  rm -f /data/scons_cache/config.lock

  # Check if AGNOS update is required
  if [ "$(< /VERSION)" != "$AGNOS_VERSION" ]; then
    # an update switches slots, so this boot's slot has to be marked successful first
    wait "$abctl_pid"
    AGNOS_PY="$DIR/openpilot/common/hardware/comma/agnos.py"
    MANIFEST="$DIR/openpilot/system/hardware/comma/agnos.json"
    if "$AGNOS_PY" --verify "$MANIFEST"; then
      sudo reboot
    fi
    while true; do
      "$DIR/openpilot/common/hardware/comma/updater" "$AGNOS_PY" "$MANIFEST"
    done
  fi
}

function launch {
  # Remove orphaned git lock if it exists on boot
  [ -f "$DIR/.git/index.lock" ] && rm -f "$DIR/.git/index.lock"

  # Check to see if there's a valid overlay-based update available. Conditions
  # are as follows:
  #
  # 1. The DIR init file has to exist, with a newer modtime than anything in
  #    the DIR Git repo. This checks for local development work or the user
  #    switching branches/forks, which should not be overwritten.
  # 2. The FINALIZED consistent file has to exist, indicating there's an update
  #    that completed successfully and synced to disk.

  # The Git repo is only walked when there's an update to install.
  if [ -f "${STAGING_ROOT}/finalized/.overlay_consistent" ] && [ -f "${DIR}/.overlay_init" ]; then
    if find "${DIR}/.git" -newer "${DIR}/.overlay_init" | grep -q '.' 2> /dev/null; then
      echo "${DIR} has been modified, skipping overlay update installation"
    elif [ ! -d /data/safe_staging/old_openpilot ]; then
      echo "Valid overlay update found, installing"
      LAUNCHER_LOCATION="${BASH_SOURCE[0]}"

      mv "$DIR" /data/safe_staging/old_openpilot
      mv "${STAGING_ROOT}/finalized" "$DIR"
      cd "$DIR"
      # releases before the openpilot/ move can't swap AGNOS on newer AGNOS, use ours
      [ ! -L system/hardware/tici/agnos.json ] && /data/safe_staging/old_openpilot/openpilot/common/hardware/comma/agnos.py --verify system/hardware/tici/agnos.json && sudo reboot

      echo "Restarting launch script ${LAUNCHER_LOCATION}"
      unset AGNOS_VERSION
      exec "${LAUNCHER_LOCATION}"
    else
      echo "openpilot backup found, not updating"
      # TODO: restore backup? This means the updater didn't start after swapping
    fi
  fi

  # write tmux scrollback to a file. Nothing below prints on the way to the manager, so it's taken alongside
  tmux capture-pane -pq -S-1000 > /tmp/launch_log &
  local capture_pid=$!

  # handle pythonpath
  ln -sfn "$(pwd)" /data/pythonpath
  export PYTHONPATH="$PWD"

  # submodule package symlinks for PYTHONPATH imports on device.
  # on PC these come from editable installs via pyproject.toml / uv.
  ln -sfn msgq_repo/msgq msgq
  ln -sfn opendbc_repo/opendbc opendbc
  ln -sfn rednose_repo/rednose rednose
  ln -sfn teleoprtc_repo/teleoprtc teleoprtc
  ln -sfn tinygrad_repo/tinygrad tinygrad

  # hardware specific init
  if [ -f /AGNOS ]; then
    agnos_init
    # after agnos_init, the AGNOS updater needs NetworkManager. systemd-cat: errors go to the journal
    until setsid -w systemd-cat -t networkd python3 "$DIR/openpilot/system/networkd.py" < /dev/null; do sleep 1; done &
  fi

  # the manager's bootlog reads it
  wait "$capture_pid"

  # start manager
  cd openpilot/system/manager
  if [ ! -f "$DIR/prebuilt" ]; then
    ./build.py
  fi
  ./manager.py

  # if broken, keep on screen error
  while true; do sleep 1; done
}

launch
