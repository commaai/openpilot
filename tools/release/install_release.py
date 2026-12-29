#!/usr/bin/env python3
"""
Builds a release from a pushed commit and installs it in the other slot, all on this device. It gets installed
like any release does: by the updater, from the API and the store. Those are just local, with their own key.

  install_release.py https://github.com/commaai/openpilot.git my-branch
"""
import argparse
import http.server
import threading
from functools import partial
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from openpilot.system.updated import updated
from openpilot.system.updated.test_updated import Store
from openpilot.system.updated.updated import PARTITIONS, Target
from tools.release.release_image import build, publish, show, sign


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("url")
  parser.add_argument("branch")
  parser.add_argument("commit", nargs="?")
  parser.add_argument("--dir", type=Path, default=Path("/data/release"))
  args = parser.parse_args()

  store = args.dir / "store"
  store.mkdir(parents=True, exist_ok=True)
  info = build(args.dir / "system.img", args.url, args.branch, args.commit)

  server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), partial(Store, directory=store))
  threading.Thread(target=server.serve_forever, daemon=True).start()
  url = f"http://127.0.0.1:{server.server_port}"
  images = {name: path for name in PARTITIONS if (path := args.dir / f"{name}.img").exists()}
  manifest = publish(store, url, info, images, [], level=1)

  target, key = Target.parse("nightly"), Ed25519PrivateKey.generate()
  (store / target.branch).write_text(sign(manifest, [target.branch], key))
  updated.ENDPOINTS, updated.KEYS = (f"{url}/{{branch}}",), (key.public_key().public_bytes_raw().hex(),)
  installed = updated.install(target, show)
  print(f"\n{installed['openpilot']['version']} ({installed['openpilot']['git_commit']}) is ready, reboot to start it")


if __name__ == "__main__":
  main()
