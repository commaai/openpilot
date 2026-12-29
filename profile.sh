# AGNOS's login shells source /app/profile.sh

OPENPILOT_DIR="/app"
if [ -e /data/openpilot ]; then OPENPILOT_DIR="/data/openpilot"; fi  # runs instead of what's installed

export PYTHONPATH="$OPENPILOT_DIR"
if [ -f "$OPENPILOT_DIR/.venv/bin/activate" ]; then source "$OPENPILOT_DIR/.venv/bin/activate"; fi

alias op="/app/tools/op.sh"

# new windows in the tmux session that openpilot runs in
if [[ $- == *i* && -n "$TMUX" && "$(tmux display-message -p '#{session_name}')" == "comma" ]]; then
  cd "$OPENPILOT_DIR"
fi
