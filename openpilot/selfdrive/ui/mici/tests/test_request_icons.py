"""The model request icons: real PNG files, not Git LFS pointers or LFS-tracked, and a missing or pointer file is detected so the
alert renderer falls back instead of stopping the UI."""
import shutil
import subprocess

from openpilot.selfdrive.ui.mici.onroad.alert_renderer import REQUEST_ARROW, REQUEST_REVERSE, is_png
from openpilot.system.ui.lib.application import ASSETS_DIR

ICONS = (REQUEST_ARROW, REQUEST_REVERSE)
LFS_POINTER = b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"0" * 64 + b"\nsize 1\n"


def test_icons_are_png():
  for icon in ICONS:
    assert is_png(icon), f"{icon} is missing or not a PNG"


def test_icons_not_lfs_tracked():
  git = shutil.which("git")
  paths = [str(ASSETS_DIR.joinpath(icon)) for icon in ICONS]
  if git is None or subprocess.run([git, "rev-parse"], cwd=ASSETS_DIR, capture_output=True).returncode != 0:
    return
  out = subprocess.run([git, "check-attr", "filter", "--", *paths], cwd=ASSETS_DIR, capture_output=True, text=True, check=True)
  assert [line for line in out.stdout.splitlines() if line.endswith(": lfs")] == []


def test_pointer_and_missing_detected(tmp_path, monkeypatch):
  (tmp_path / "pointer.png").write_bytes(LFS_POINTER)
  monkeypatch.setattr("openpilot.selfdrive.ui.mici.onroad.alert_renderer.ASSETS_DIR", tmp_path)
  assert not is_png("pointer.png")
  assert not is_png("missing.png")
