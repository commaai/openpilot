#!/usr/bin/env bash

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null && pwd )"
cd "$DIR"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

if [ -f /AGNOS ]; then
  # with local changes from "op setup dev", start those instead
  if tools/dev.sh mount; then
    cd /
    exec "$DIR/launch_openpilot.sh"
  fi

  # this slot boots. the bootloader goes back to the other one if we never get here
  sudo abctl --set_success

  # if there's anything left to do, AGNOS's setup does it, and shows it on the screen. it works no matter what's broken here
  until openpilot/system/updated/build.sh check; do
    /usr/comma/setup "$DIR" || sleep 1
  done

  source "$DIR/.venv/bin/activate"
  until setsid -w systemd-cat -t networkd python3 "$DIR/openpilot/system/networkd.py" < /dev/null; do sleep 1; done &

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
