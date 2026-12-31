import http.server
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from openpilot.system.ui.lib import installer

SOURCE = Path(__file__).parents[1] / "installer/installer.c"


class Server(http.server.BaseHTTPRequestHandler):
  files: dict[str, bytes] = {}

  def do_GET(self):
    data = self.files.get(self.path)
    self.send_response(409 if self.path == "/409" else 404 if data is None else 200)
    self.send_header("content-length", str(len(data or b"")))
    self.end_headers()
    self.wfile.write(data or b"")

  def log_message(self, *args, **kwargs):
    pass


class TestInstaller(unittest.TestCase):
  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.tmp = Path(tmp.name)
    self.enterContext(mock.patch.multiple(installer, INSTALLER=self.tmp / "installer", INSTALLER_ERROR=self.tmp / "error"))

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    self.addCleanup(server.server_close)
    self.addCleanup(server.shutdown)
    self.url = f"http://127.0.0.1:{server.server_port}"

  def download(self, path: str) -> None:
    installer.download_installer(self.url + path, lambda *_: None)

  def build(self) -> bytes:
    setup = self.tmp / "setup"
    setup.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > {self.tmp}/args\nexit 3\n')
    setup.chmod(0o755)
    out = self.tmp / "built"
    subprocess.run(["cc", "-O2", "-Wall", "-Werror", '-DBRANCH="release"', f'-DSETUP="{setup}"', SOURCE, "-o", out], check=True)
    return out.read_bytes()

  def test_install(self):
    ours = self.build()
    # what installer.comma.ai does for a fork
    fork = ours.replace(b"commaai/openpilot.git?" + b" " * 6, b"someone/openpilot.git?" + b" " * 6)
    fork = fork.replace(b"release?" + b" " * 9, b"my/long-branch-1?")
    self.assertEqual(len(ours), len(fork))

    for data, args in ((ours, ["commaai", "release"]), (fork, ["someone", "my/long-branch-1"])):
      Server.files = {"/ok": data}
      self.download("/ok")
      self.assertEqual(subprocess.run([installer.INSTALLER]).returncode, 3)  # it's up to setup if it worked
      self.assertEqual((self.tmp / "args").read_text().split(), ["install", f"https://github.com/{args[0]}/openpilot.git", args[1]])

  def test_refused(self):
    Server.files = {"/html": b"<html>", "/empty": b"", "/old": b"\x7fELF...cp /data/continue.sh.new /data/continue.sh\0"}
    for path, reason in (("/html", "No custom software"), ("/empty", "No custom software"), ("/old", "doesn't support this version of AGNOS"),
                         ("/409", "Incompatible"), ("/404", "Server error \\(404\\)")):
      with self.subTest(path), self.assertRaisesRegex(RuntimeError, reason):
        self.download(path)
    with self.assertRaisesRegex(RuntimeError, "Check the URL"):
      installer.download_installer("http://127.0.0.1:1/", lambda *_: None)
    self.assertFalse(installer.INSTALLER.exists())

  def test_url(self):
    for text, url in (("someone/branch", "https://installer.comma.ai/someone/branch"), (" openpilot.comma.ai ", "https://openpilot.comma.ai"),
                      ("http://192.168.0.2/x", "http://192.168.0.2/x"), ("example.com/x", "https://example.com/x")):
      self.assertEqual(installer.installer_url(text), url)

  def test_error(self):
    self.assertIsNone(installer.take_installer_error())
    installer.INSTALLER_ERROR.write_text("Not enough space\n")
    self.assertEqual(installer.take_installer_error(), "Not enough space")
    self.assertIsNone(installer.take_installer_error())


if __name__ == "__main__":
  unittest.main()
