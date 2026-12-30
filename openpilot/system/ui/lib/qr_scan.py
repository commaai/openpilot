"""QR payload parsing and the camera for scanning setup input (Wi-Fi credentials, software URLs).

Frames come from camerad over VisionIPC, like the eSIM scanner. openpilot's manager runs camerad,
but AGNOS setup runs before openpilot is installed, so setup starts the camerad bundled next to it
(agnos-apps/camerad) while the scanner is open. CAMERAD overrides the command, e.g. on a PC:
  CAMERAD="python -m openpilot.system.camerad.webcam.camerad"  (with DRIVER_CAM=<n>)

Some phones share Wi-Fi as a stylized code rather than a standard square one: ring-and-dot finders,
dot and pill modules on a rounded card. common/qrcode.py retries such codes with looser finders and
darkest-point module sampling; like a standard code, it needs about 3 px per module.
"""

import atexit
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from openpilot.common.hardware import COMMA_HARDWARE
from openpilot.common.swaglog import cloudlog

# ---- payloads ----

SOFTWARE_SHORTHAND_RE = re.compile(r"^([^/.\s]+)/([^/\s]+)$")  # user/branch, as typed in the custom software URL box


@dataclass(frozen=True)
class WifiCredentials:
  ssid: str
  password: str
  security: str  # WPA, WEP, SAE or nopass, as given by T:
  hidden: bool


def _split_unescaped(text: str, sep: str) -> list[str]:
  parts, cur, escaped = [], [], False
  for ch in text:
    if escaped:
      cur.append(ch)
      escaped = False
    elif ch == "\\":
      cur.append(ch)
      escaped = True
    elif ch == sep:
      parts.append("".join(cur))
      cur = []
    else:
      cur.append(ch)
  parts.append("".join(cur))
  return parts


def _unescape(value: str) -> str:
  return re.sub(r"\\(.)", r"\1", value)


def parse_wifi_qr(text: str) -> WifiCredentials | None:
  """Parse the de facto Wi-Fi QR format, e.g. WIFI:T:WPA;S:my network;P:pass\\;word;H:false;;
  Fields come in any order; \\ escapes ; , : " and \\. Returns None if the text isn't a usable Wi-Fi code."""
  if not text[:5].upper() == "WIFI:":
    return None

  fields: dict[str, str] = {}
  for part in _split_unescaped(text[5:], ";"):
    if not part:
      continue
    key, colon, value = part.partition(":")
    if not colon:
      return None
    fields[key.upper()] = value

  ssid = _unescape(fields.get("S", ""))
  if not ssid:
    return None

  password = _unescape(fields.get("P", ""))
  security = fields.get("T", "WPA" if password else "nopass").upper() or "nopass"
  if security == "NOPASS":
    security = "nopass"
    password = ""
  elif security not in ("WPA", "WPA2", "WPA3", "SAE"):
    return None  # WEP and enterprise (WPA2-EAP) networks aren't supported by the setup Wi-Fi connect
  elif not 8 <= len(password) <= 63 and not re.fullmatch(r"[0-9a-fA-F]{64}", password):
    return None  # not a valid WPA passphrase or raw PSK

  hidden = fields.get("H", "").lower() == "true"
  return WifiCredentials(ssid, password, security, hidden)


def parse_software_qr(text: str) -> str | None:
  """Accept an installer URL (http/https), a bare host/path, or the user/branch shorthand that the
  custom software box takes. Returns the text to hand to Setup._download, or None."""
  text = text.strip()
  if not text or any(c.isspace() for c in text) or text[:5].upper() == "WIFI:":
    return None

  if SOFTWARE_SHORTHAND_RE.match(text):
    return text

  parsed = urlparse(text if "://" in text else f"https://{text}")
  if parsed.scheme not in ("http", "https") or "." not in parsed.netloc:
    return None
  return text


# ---- GitHub branch links ----

INSTALLER_URL = "https://installer.comma.ai"


@dataclass(frozen=True)
class GithubBranch:
  owner: str
  repo: str
  branch: str


class NotInstallable(Exception):
  """A GitHub link that installer.comma.ai can't install. The message is shown to the user."""


def parse_github_branch(url: str) -> GithubBranch | None:
  """github.com/<owner>/<repo>/tree/<branch>, with or without https:// or www., branch names may have
  slashes. Returns None for anything else. Raises NotInstallable for a repo link without a branch."""
  parsed = urlparse(url if "://" in url else f"https://{url}")
  if parsed.netloc.lower() not in ("github.com", "www.github.com"):
    return None
  parts = [p for p in parsed.path.split("/") if p]
  if len(parts) >= 4 and parts[2] == "tree":
    return GithubBranch(parts[0], parts[1].removesuffix(".git"), "/".join(parts[3:]))
  if len(parts) == 2:
    raise NotInstallable(f"Pick a branch: github.com/{parts[0]}/{parts[1]} has no branch in it")
  return None


def _final_url(url: str, timeout: float) -> str | None:
  """Where a GitHub page ends up after redirects, None if it doesn't exist."""
  req = urllib.request.Request(url, headers={"User-Agent": "AGNOSSetup"})
  try:
    with urllib.request.urlopen(req, timeout=timeout) as response:
      return response.geturl()
  except urllib.error.HTTPError as e:
    if e.code == 404:
      return None
    raise


def github_installer_url(gh: GithubBranch, final_url=_final_url, timeout: float = 10) -> str:
  """installer.comma.ai/<owner>/<branch> always clones github.com/<owner>/openpilot. Forks renamed from
  openpilot (sunnypilot/sunnypilot, FrogAi/FrogPilot, dragonpilot/dragonpilot, ...) keep that name as a
  redirect, so their branches install that way: check that the redirect leads to the linked repo."""
  if gh.repo.lower() != "openpilot":
    try:
      end = final_url(f"https://github.com/{gh.owner}/openpilot", timeout)
    except (urllib.error.URLError, OSError) as e:
      raise NotInstallable("Couldn't reach GitHub to check this link") from e
    path = [p.lower() for p in urlparse(end).path.split("/") if p] if end else []
    if path[:2] != [gh.owner.lower(), gh.repo.lower()]:
      raise NotInstallable(f"github.com/{gh.owner}/{gh.repo} can't be installed through installer.comma.ai")
  return f"{INSTALLER_URL}/{gh.owner}/{gh.branch}"


# ---- camerad ----

def _bundled_camerad() -> str | None:
  # agnos-apps/{setup,camerad}: setup is a symlink to the agnos-apps binary
  path = Path(os.path.realpath(sys.argv[0])).with_name("camerad")
  return str(path) if path.is_file() else None


def _camerad_running() -> bool:
  for comm in Path("/proc").glob("[0-9]*/comm"):
    try:
      if comm.read_text().strip() == "camerad":
        return True
    except OSError:
      pass
  return False


class CameradProcess:
  """Runs camerad while a scanner is open, unless one is already running."""

  def __init__(self, cmd: list[str] | None = None):
    if cmd is None:
      env = os.getenv("CAMERAD")
      bundled = _bundled_camerad() if COMMA_HARDWARE else None
      cmd = shlex.split(env) if env else ([bundled] if bundled else [])
    self._cmd = cmd
    self._proc: subprocess.Popen | None = None
    self._atexit_registered = False

  def start(self):
    if self._proc is not None and self._proc.poll() is None:
      return
    if not self._cmd:
      cloudlog.warning("no camerad to start for the QR scanner")
      return
    if _camerad_running():
      return
    cloudlog.info(f"starting camerad for the QR scanner: {self._cmd}")
    try:
      # its own session, so stop() reaches its children too. if setup dies without stopping it, camerad goes too
      cmd = (["setpriv", "--pdeathsig", "TERM"] if shutil.which("setpriv") else []) + self._cmd
      self._proc = subprocess.Popen(cmd, start_new_session=True)
    except OSError:
      cloudlog.exception("failed to start camerad")
      return
    if not self._atexit_registered:
      atexit.register(self.stop)
      self._atexit_registered = True

  def stop(self):
    proc, self._proc = self._proc, None
    if proc is None or proc.poll() is not None:
      return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
      proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
      os.killpg(proc.pid, signal.SIGKILL)
      proc.wait()
