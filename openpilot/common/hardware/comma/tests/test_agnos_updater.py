import hashlib
import http.server
import json
import lzma
import os
import struct
import tempfile
from functools import partial
from pathlib import Path

import requests

from openpilot.common.hardware.comma.agnos import StreamingDecompressor, unsparsify
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.test.helpers import http_server_context

TEST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(TEST_DIR, "../agnos.json")


class TestAgnosUpdater(OpenpilotTestCase):

  def test_manifest(self):
    with open(MANIFEST) as f:
      m = json.load(f)

    for img in m:
      r = requests.head(img['url'], timeout=10)
      r.raise_for_status()
      assert r.headers['Content-Type'] == "application/x-xz"
      if not img['sparse']:
        assert img['hash'] == img['hash_raw']

  def test_plain_and_xz(self):
    raw = os.urandom(3 * 1024 * 1024)
    sparse = struct.pack("<I4H4I", 0xed26ff3a, 1, 0, 28, 12, 4096, len(raw) // 4096 + 2, 2, 0)
    sparse += struct.pack("<2H2I", 0xcac1, 0, len(raw) // 4096, 12 + len(raw)) + raw
    sparse += struct.pack("<2H2I", 0xcac2, 0, 2, 16) + bytes(4)

    for name, data in (("system.img", sparse), ("system.img.xz", lzma.compress(sparse, preset=0))):
      with tempfile.TemporaryDirectory() as d, http_server_context(partial(http.server.SimpleHTTPRequestHandler, directory=d)) as (host, port):
        (Path(d) / name).write_bytes(data)
        f = StreamingDecompressor(f"http://{host}:{port}/{name}")
        assert b"".join(unsparsify(f)) == raw + bytes(2 * 4096)
        assert f.sha256.digest() == hashlib.sha256(sparse).digest()
