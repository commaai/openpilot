#!/usr/bin/env python3
"""
AGNOS runs this when there's no openpilot in the slot. It downloads an installer, and AGNOS runs that.

  setup install URL BRANCH   # our installer runs this, see installer.c
  setup /openpilot           # launch_openpilot.sh runs this if openpilot isn't ready to run, to finish that

It's compiled, so it works no matter what's wrong with openpilot.
"""
import sys
from pathlib import Path

from openpilot.system.ui.lib.application import gui_app
import openpilot.system.ui.tici_setup as tici_setup
import openpilot.system.ui.mici_setup as mici_setup
from openpilot.system.updated.updated import Target


def main():
  job: Path | Target | None = None
  if len(sys.argv) == 4 and sys.argv[1] == "install":
    job = Target(sys.argv[2], sys.argv[3])
  elif len(sys.argv) > 1:
    job = Path(sys.argv[1])
  (tici_setup if gui_app.big_ui() else mici_setup).main(job)


if __name__ == "__main__":
  main()
