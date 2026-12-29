#!/usr/bin/env python3
"""
AGNOS runs this when there's no openpilot yet. launch_openpilot.sh runs it as "setup /openpilot" if
openpilot isn't ready to run, to finish that. It's compiled, so it works no matter what's wrong with openpilot.
"""
import sys
from pathlib import Path

from openpilot.system.ui.lib.application import gui_app
import openpilot.system.ui.tici_setup as tici_setup
import openpilot.system.ui.mici_setup as mici_setup


def main():
  tree = Path(sys.argv[1]) if len(sys.argv) > 1 else None
  if gui_app.big_ui():
    tici_setup.main(tree)
  else:
    mici_setup.main(tree)


if __name__ == "__main__":
  main()
