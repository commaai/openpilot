#!/usr/bin/env python3
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../.."))

blacklist = [
  ".git/",
  ".venv/",
  ".github/workflows/",

  "matlab.*.md",

  # release scripts configure LFS for the big driving model and warps
  ".lfsconfig",
  ".gitattributes",
  ".git$",
  ".gitmodules",
]

# gets you through the blacklist
whitelist: list[str] = [r"^\.lfsconfig$"] if os.getenv("INCLUDE_BIG_MODEL") else []

if __name__ == "__main__":
  # --remove: delete what isn't released, instead of listing what is
  remove = "--remove" in sys.argv[1:]
  tracked_files = subprocess.check_output(["git", "ls-files", "-z", "--recurse-submodules"], cwd=ROOT).split(b"\0")
  for tracked_file in tracked_files:
    if not tracked_file:
      continue

    rf = os.fsdecode(tracked_file)
    released = os.getenv("INCLUDE_BIG_MODEL") or not rf.startswith("openpilot/selfdrive/modeld/models/big_")
    if any(re.search(p, rf) for p in blacklist) and not any(re.search(p, rf) for p in whitelist):
      released = False

    if remove:
      if not released:
        Path(ROOT, rf).unlink(missing_ok=True)
    elif released:
      sys.stdout.buffer.write(tracked_file + b"\0")
