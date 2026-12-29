#!/usr/bin/env python3
"""
Builds a release from a pushed commit and installs it in the other slot, all on this device. It gets installed
like any release does: by the updater, from a branch with a manifest and a store. Those are just local.

  install_release.py https://github.com/commaai/openpilot.git my-branch
"""
import argparse
import http.server
import json
import subprocess
import threading
from functools import partial
from pathlib import Path

from openpilot.system.updated.test_updated import Store
from openpilot.system.updated.updated import PARTITIONS, Target, install
from tools.release.release_image import build, publish, show


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("url")
  parser.add_argument("branch")
  parser.add_argument("commit", nargs="?")
  parser.add_argument("--dir", type=Path, default=Path("/data/release"))
  args = parser.parse_args()

  store, branch = args.dir / "store", args.dir / "branch"
  for d in (store, branch):
    d.mkdir(parents=True, exist_ok=True)
  info = build(args.dir / "system.img", args.url, args.branch, args.commit)

  server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), partial(Store, directory=store))
  threading.Thread(target=server.serve_forever, daemon=True).start()
  images = {name: path for name in PARTITIONS if (path := args.dir / f"{name}.img").exists()}
  manifest = publish(store, f"http://127.0.0.1:{server.server_port}", info, images, [], level=1)

  (branch / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
  git = ["git", "-C", str(branch), "-c", "user.name=release", "-c", "user.email=release", "-c", "core.hooksPath=/dev/null"]
  for cmd in (["init", "-q", "-b", "release"], ["add", "."], ["commit", "-qm", "release"]):
    subprocess.run([*git, *cmd], check=True)
  installed = install(Target(f"file://{branch}", "release"), show)
  print(f"\n{installed['openpilot']['version']} ({installed['openpilot']['git_commit']}) is ready, reboot to start it")


if __name__ == "__main__":
  main()
