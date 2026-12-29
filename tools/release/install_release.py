#!/usr/bin/env python3
"""
Builds a release from a pushed commit and installs it in the other slot, all on this device. It gets installed
like any release does: by the updater, from the API and the store. Those are just local.

  install_release.py https://github.com/commaai/openpilot.git my-branch
"""
import argparse
import http.server
import json
import threading
from functools import partial
from pathlib import Path

from openpilot.common.channels import get_device_type
from openpilot.system.updated import updated
from openpilot.system.updated.test_updated import Store
from openpilot.system.updated.updated import PARTITIONS, Target
from tools.release.release_image import build, publish, show
from tools.release.update_api import make_server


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
  url = f"http://127.0.0.1:{server.server_port}"
  images = {name: path for name in PARTITIONS if (path := args.dir / f"{name}.img").exists()}
  manifest = publish(store, url, info, images, [], level=1)

  target = Target.parse("nightly")
  path = store / f"manifests/{target.branch}/{get_device_type()}.json"
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(manifest))
  api = make_server(f"{url}/manifests")
  for s in (server, api):
    threading.Thread(target=s.serve_forever, daemon=True).start()
  updated.ENDPOINTS = (f"http://127.0.0.1:{api.server_port}/v1/updates/{{channel}}?device={{device}}",)
  installed = updated.install(target, show)
  print(f"\n{installed['openpilot']['version']} ({installed['openpilot']['git_commit']}) is ready, reboot to start it")


if __name__ == "__main__":
  main()
