#!/usr/bin/env bash

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null && pwd )"
cd "$DIR"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

if [ -f /AGNOS ]; then
  # this slot boots. the bootloader goes back to the other one if we never get here
  sudo abctl --set_success

  # AGNOS starts /app/launch.sh, a link to this. someone's own checkout runs instead of that
  if [ "$DIR" == "/app" ]; then
    if [ -e /data/openpilot/launchpad ]; then  # it's how we got here from the old updater
      sudo rm -rf /data/openpilot /data/safe_staging /data/continue.sh
    fi
    TREE="$DIR"
    if [ -e /data/openpilot ]; then TREE=/data/openpilot; fi

    # if there's anything left to do, AGNOS's setup does it, and shows it on the screen. it works no matter what's broken here
    until "$TREE/openpilot/system/updated/build.sh" check; do
      /usr/comma/setup "$TREE" || sleep 1
      if [ ! -e "$TREE" ]; then exec "$DIR/launch_openpilot.sh"; fi  # they went back to what's in the slot
    done
    if [ "$TREE" != "$DIR" ]; then exec "$TREE/launch_openpilot.sh"; fi
  fi

  source "$DIR/.venv/bin/activate"

  # write tmux scrollback to a file
  tmux capture-pane -pq -S-1000 > /tmp/launch_log
else
  scons || exit 1
fi

export PYTHONPATH="$DIR"

# start manager
cd openpilot/system/manager
./manager.py

# if broken, keep on screen error
while true; do sleep 1; done
