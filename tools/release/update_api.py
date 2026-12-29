#!/usr/bin/env python3
"""
The API that devices get their manifest from. It only needs python.

  PYTHONPATH=. tools/release/update_api.py https://.../manifests          # where build_release.sh uploads them
  curl localhost:8080/v1/updates/release-mici

This doesn't have to be up for updates to work, see ENDPOINTS in updated.py.
"""
import argparse
import http.server
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from openpilot.common.channels import CHANNELS, DEVICES

PREFIX = "/v1/updates/"
BRANCHES = {c.branch(d) for c in CHANNELS for d in DEVICES}
MAX_AGE = 60  # seconds


class Manifests:
  """Keeps the last ones, so that this works when the store is slow or down."""

  def __init__(self, url: str):
    self.url = url.rstrip("/")
    self.cache: dict[str, tuple[float, bytes]] = {}

  def get(self, branch: str) -> bytes:
    checked, manifest = self.cache.get(branch, (0., None))
    if manifest is None or time.monotonic() - checked > MAX_AGE:
      try:
        with urllib.request.urlopen(f"{self.url}/{branch}", timeout=5) as r:
          manifest = r.read()
      except OSError:
        if manifest is None:
          raise
      self.cache[branch] = time.monotonic(), manifest
    return manifest


class Handler(http.server.BaseHTTPRequestHandler):
  manifests: Manifests
  timeout = 10

  def do_GET(self) -> None:
    # the query has the dongle_id. for a rollout, this is where some devices would get the previous manifest
    path = urlsplit(self.path).path
    branch = path.removeprefix(PREFIX)
    if not path.startswith(PREFIX) or branch not in BRANCHES:
      return self.send_error(404)
    try:
      manifest = self.manifests.get(branch)
    except OSError as e:
      return self.send_error(404 if isinstance(e, urllib.error.HTTPError) and e.code == 404 else 502)
    self.send_response(200)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(manifest)))
    self.end_headers()
    self.wfile.write(manifest)

  def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
    pass


def make_server(manifests: str, host: str = "127.0.0.1", port: int = 0) -> http.server.ThreadingHTTPServer:
  return http.server.ThreadingHTTPServer((host, port), type("Handler", (Handler,), {"manifests": Manifests(manifests)}))


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("manifests", help="URL of the folder with them")
  parser.add_argument("--host", default="0.0.0.0")
  parser.add_argument("--port", type=int, default=8080)
  args = parser.parse_args()
  make_server(args.manifests, args.host, args.port).serve_forever()
