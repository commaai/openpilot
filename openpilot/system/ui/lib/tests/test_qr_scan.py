import os
import signal
import subprocess
import sys
import time
import urllib.error

import numpy as np
from msgq.visionipc import VisionIpcClient

from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common import qrcode
from openpilot.common.test import OpenpilotTestCase
from openpilot.system.ui.lib.qr_scan import (CameradProcess, GithubBranch, NotInstallable, WifiCredentials, github_installer_url,
                                             parse_github_branch, parse_software_qr, parse_wifi_qr)


class TestParseWifi(OpenpilotTestCase):
  def test_basic(self):
    self.assertEqual(parse_wifi_qr("WIFI:T:WPA;S:comma;P:password123;;"),
                     WifiCredentials("comma", "password123", "WPA", False))

  def test_any_order_lowercase_prefix_hidden(self):
    self.assertEqual(parse_wifi_qr("wifi:H:true;P:password123;S:home net;T:WPA2;;"),
                     WifiCredentials("home net", "password123", "WPA2", True))

  def test_escapes(self):
    creds = parse_wifi_qr(r'WIFI:S:my\;net\:\,x;T:WPA;P:pa\\ss\;word\";;')
    assert creds is not None
    self.assertEqual(creds.ssid, "my;net:,x")
    self.assertEqual(creds.password, 'pa\\ss;word"')

  def test_open_network(self):
    self.assertEqual(parse_wifi_qr("WIFI:S:cafe;T:nopass;P:;;"), WifiCredentials("cafe", "", "nopass", False))
    self.assertEqual(parse_wifi_qr("WIFI:S:cafe;;"), WifiCredentials("cafe", "", "nopass", False))

  def test_password_without_type_is_wpa(self):
    creds = parse_wifi_qr("WIFI:S:x;P:password123;;")
    assert creds is not None
    self.assertEqual(creds.security, "WPA")

  def test_raw_psk(self):
    self.assertIsNotNone(parse_wifi_qr("WIFI:S:x;T:WPA;P:" + "ab" * 32 + ";;"))

  def test_rejected(self):
    for text in ("", "https://comma.ai", "WIFI:", "WIFI:T:WPA;P:password123;;",  # no ssid
                 "WIFI:S:x;T:WEP;P:abcde;;", "WIFI:S:x;T:WPA2-EAP;E:PEAP;I:me;P:password123;;",  # unsupported security
                 "WIFI:S:x;T:WPA;P:short;;", "WIFI:S:x;T:WPA;P:" + "z" * 64 + ";;",  # not a valid passphrase
                 "WIFI:S:x;garbage;;"):
      self.assertIsNone(parse_wifi_qr(text), text)


class TestParseSoftware(OpenpilotTestCase):
  def test_accepted(self):
    for text in ("https://installer.comma.ai/commaai/master", "http://example.com/installer", "installer.comma.ai/x/y",
                 "commaai/nightly", "  sunnypilot/release  "):
      self.assertEqual(parse_software_qr(text), text.strip(), text)

  def test_rejected(self):
    for text in ("", "hello", "WIFI:S:x;;", "ftp://example.com/x", "https://localhost/x", "has space/branch", "a/b/c"):
      self.assertIsNone(parse_software_qr(text), text)


class TestGithubBranch(OpenpilotTestCase):
  REDIRECTS = {  # github.com/<owner>/openpilot -> where GitHub sends it
    "sunnypilot": "https://github.com/sunnypilot/sunnypilot",
    "FrogAi": "https://github.com/FrogAi/FrogPilot",
    "dragonpilot": "https://github.com/dragonpilot/dragonpilot",
  }

  def final_url(self, url, timeout):
    owner = url.split("/")[3].lower()  # GitHub owners are case insensitive
    return next((v for k, v in self.REDIRECTS.items() if k.lower() == owner), None)  # None: 404

  def test_parse(self):
    for url, expected in [
      ("https://github.com/sunnypilot/sunnypilot/tree/release", GithubBranch("sunnypilot", "sunnypilot", "release")),
      ("github.com/FrogAi/FrogPilot/tree/FrogPilot-Testing", GithubBranch("FrogAi", "FrogPilot", "FrogPilot-Testing")),
      ("https://www.github.com/commaai/openpilot/tree/feature/new-ui?tab=readme#top", GithubBranch("commaai", "openpilot", "feature/new-ui")),
      ("https://github.com/commaai/openpilot.git/tree/nightly", GithubBranch("commaai", "openpilot", "nightly")),
    ]:
      self.assertEqual(parse_github_branch(url), expected, url)

  def test_not_a_branch_link(self):
    for url in ("https://installer.comma.ai/commaai/nightly", "commaai/nightly", "https://github.com/commaai/openpilot/blob/master/README.md",
                "https://gitlab.com/a/openpilot/tree/b", "https://github.com/commaai"):
      self.assertIsNone(parse_github_branch(url), url)

  def test_repo_without_branch(self):
    with self.assertRaises(NotInstallable):
      parse_github_branch("https://github.com/sunnypilot/sunnypilot")

  def test_installer_url(self):
    for gh, url in [
      (GithubBranch("commaai", "openpilot", "release-mici"), "https://installer.comma.ai/commaai/release-mici"),
      (GithubBranch("sunnypilot", "sunnypilot", "staging"), "https://installer.comma.ai/sunnypilot/staging"),
      (GithubBranch("frogai", "frogpilot", "FrogPilot"), "https://installer.comma.ai/frogai/FrogPilot"),  # GitHub ignores case
      (GithubBranch("dragonpilot", "dragonpilot", "beta"), "https://installer.comma.ai/dragonpilot/beta"),
    ]:
      self.assertEqual(github_installer_url(gh, self.final_url), url)

  def test_not_installable(self):
    for gh in (GithubBranch("someone", "mypilot", "main"),  # no <owner>/openpilot at all
               GithubBranch("sunnypilot", "other-repo", "main")):  # <owner>/openpilot is a different repo
      with self.assertRaises(NotInstallable):
        github_installer_url(gh, self.final_url)

  def test_github_unreachable(self):
    def offline(url, timeout):
      raise urllib.error.URLError("no network")
    with self.assertRaisesRegex(NotInstallable, "reach GitHub"):
      github_installer_url(GithubBranch("sunnypilot", "sunnypilot", "staging"), offline)


class TestCameradPipeline(OpenpilotTestCase):
  """CameradProcess -> VisionIPC cabin stream -> decoder -> parser: the path the setup scanner takes,
  with a fake camerad that shows a QR code to the cabin camera."""

  def scan(self, payload: str) -> str | None:
    camerad = CameradProcess([sys.executable, "-m", "openpilot.system.ui.lib.tests.fake_qr_camerad", payload])
    client = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_CABIN, True)
    camerad.start()
    try:
      deadline = time.monotonic() + 15
      while not client.connect(False):
        self.assertLess(time.monotonic(), deadline, "camerad didn't come up")
        time.sleep(0.1)
      buf = client.recv()
      assert buf is not None
      y = np.frombuffer(buf.data, dtype=np.uint8, count=buf.height * buf.stride).reshape(buf.height, buf.stride)
      return qrcode.decode(y[:, :buf.width].copy())
    finally:
      camerad.stop()

  def test_wifi(self):
    payload = "WIFI:T:WPA;S:comma-test;P:hunter2hunter2;;"
    decoded = self.scan(payload)
    assert decoded is not None
    self.assertEqual(decoded, payload)
    self.assertEqual(parse_wifi_qr(decoded), WifiCredentials("comma-test", "hunter2hunter2", "WPA", False))

  def test_software_url(self):
    payload = "https://installer.comma.ai/commaai/release3"
    decoded = self.scan(payload)
    assert decoded is not None
    self.assertEqual(decoded, payload)
    self.assertEqual(parse_software_qr(decoded), payload)


class TestCameradProcess(OpenpilotTestCase):
  def test_stop_kills_process_group(self):
    camerad = CameradProcess(["sh", "-c", "sleep 60 & sleep 60"])
    camerad.start()
    proc = camerad._proc
    assert proc is not None
    camerad.stop()
    self.assertIsNotNone(proc.poll())
    with self.assertRaises(ProcessLookupError):
      os.killpg(proc.pid, 0)  # the backgrounded child is gone too

  def test_camerad_dies_with_setup(self):
    # setup crashing (no atexit, no stop()) must not leave camerad holding the camera
    code = "\n".join(["import os", "from openpilot.system.ui.lib.qr_scan import CameradProcess",
                      "c = CameradProcess(['sleep', '60'])", "c.start()", "print(c._proc.pid, flush=True)", "os._exit(1)"])
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30, check=False)
    pid = int(out.stdout.split()[0])
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
      try:
        os.kill(pid, 0)
      except ProcessLookupError:
        return
      time.sleep(0.05)
    os.killpg(pid, signal.SIGKILL)
    self.fail("camerad outlived setup")

  def test_no_command(self):
    camerad = CameradProcess([])
    camerad.start()  # logs and does nothing
    camerad.stop()

