import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from openpilot.common.hardware import HARDWARE

# AGNOS runs this once setup is done, see installer.c
INSTALLER = Path("/tmp/installer")
INSTALLER_ERROR = Path("/tmp/installer_error")


def installer_url(text: str) -> str:
  """What people type: a link, or just user/branch"""
  text = text.strip()
  if re.match("^([^/.]+)/([^/]+)$", text):
    text = f"installer.comma.ai/{text}"
  return text if "://" in text else f"https://{text}"


def download_installer(url: str, progress: Callable[[str, int, int], None]) -> None:
  """The message of what this raises is for people."""
  try:
    request = urllib.request.Request(url, headers={"User-Agent": f"AGNOSSetup-{HARDWARE.get_os_version()}",
                                                   "X-openpilot-serial": HARDWARE.get_serial(),
                                                   "X-openpilot-device-type": HARDWARE.get_device_type()})
    data = bytearray()
    with urllib.request.urlopen(request, timeout=30) as r:
      total = int(r.headers.get("content-length", 0))
      while chunk := r.read(64 * 1024):
        data += chunk
        progress("downloading", len(data), total)
  except urllib.error.HTTPError as e:
    raise RuntimeError("Incompatible openpilot version" if e.code == 409 else f"Server error ({e.code})") from e
  except Exception as e:
    raise RuntimeError("Check the URL and the internet connection") from e

  if not data.startswith(b"\x7fELF"):
    raise RuntimeError("No custom software found at this URL")
  if b"/data/continue.sh" in data:  # how installers worked before openpilot was in the slots. nothing would start after it
    raise RuntimeError("This software doesn't support this version of AGNOS yet")

  new = INSTALLER.with_suffix(".new")
  new.write_bytes(data)
  new.chmod(0o755)
  os.replace(new, INSTALLER)


def take_installer_error() -> str | None:
  """Why the last installer failed."""
  try:
    error = INSTALLER_ERROR.read_text(errors="replace").strip()
    INSTALLER_ERROR.unlink()
    return error or None
  except OSError:
    return None
