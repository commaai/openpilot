#!/usr/bin/env python3
"""
The API that devices get their manifest from. It only needs python.

  PYTHONPATH=. tools/release/update_api.py https://.../manifests          # where build_release.sh uploads them
  curl "localhost:8080/v1/updates/release?device=mici"

This doesn't have to be up for updates to work, see MIRROR in updated.py.
"""
import argparse
import http.client
import http.server
import json
import time
import urllib.error
import urllib.request
from urllib.parse import parse_qs, urlsplit

from openpilot.common.channels import CHANNEL_NAMES, DEVICES

PREFIX = "/v1/updates/"
MAX_AGE = 60  # seconds


class Manifests:
  """Keeps the last ones, so that this works when the store is slow or down."""

  def __init__(self, url: str):
    self.url = url.rstrip("/")
    self.cache: dict[str, tuple[float, bytes]] = {}

  def get(self, name: str) -> bytes:
    checked, manifest = self.cache.get(name, (0., None))
    if manifest is None or time.monotonic() - checked > MAX_AGE:
      try:
        with urllib.request.urlopen(f"{self.url}/{name}", timeout=5) as r:
          new = r.read()
        json.loads(new)["partitions"]  # it could be any page
        manifest = new
      except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        if manifest is None:
          raise
      self.cache[name] = time.monotonic(), manifest
    return manifest


class Handler(http.server.BaseHTTPRequestHandler):
  manifests: Manifests
  timeout = 10

  def do_GET(self) -> None:
    # this also gets the dongle_id. for a rollout, this is where some devices would get the previous manifest
    url = urlsplit(self.path)
    channel, device = url.path.removeprefix(PREFIX), parse_qs(url.query).get("device", [""])[0]
    if not url.path.startswith(PREFIX) or channel not in CHANNEL_NAMES or device not in DEVICES:
      return self.send_error(404)
    try:
      manifest = self.manifests.get(f"{channel}/{device}.json")
    except Exception as e:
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
