"""Installs openpilot, and the AGNOS it needs. Runs on the Python of whichever AGNOS the device has."""
import argparse
import datetime
import json
import os
import pkgutil
import re
import runpy
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

GIT_SSH_URL = "git@github.com:commaai/openpilot.git"

CONTINUE_PATH = Path("/data/continue.sh")
INSTALL_PATH = Path("/data/openpilot")
TMP_INSTALL_PATH = Path("/data/tmppilot")
VALID_CACHE_PATH = Path("/data/.openpilot_cache")
PARAMS_PATH = Path("/data/params/d")

# newest location first
AGNOS_MANIFESTS = [
  "openpilot/system/hardware/comma/agnos.json",
  "openpilot/system/hardware/tici/agnos.json",
  "system/hardware/tici/agnos.json",
]

# https://github.com/commaci2.keys
INTERNAL_PARAMS = {
  "SshEnabled": "1",
  "RecordFrontLock": "1",
  "AlwaysOnDMLock": "1",
  "GithubSshKeys": "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMX2kU8eBZyEWmbq0tjMPxksWWVuIV/5l64GabcYbdpI",
}

BRANCH_MIGRATIONS = {
  "tici": {
    "release3": "release-tici",
    "release-tici": "release-tici",
    "release3-staging": "release-tici",
    "nightly": "release-tici",
    "nightly-dev": "release-tici",
    "master": "master-tici",
  },
  "tizi": {
    "release3": "release-tizi",
    "release3-staging": "release-tizi-staging",
  },
  "mici": {
    "release3": "release-mici",
    "release3-staging": "release-mici-staging",
  },
}

# prefix and weight in percentage. the rest is for the checkout
GIT_STAGES = [
  ("Receiving objects: ", 73),
  ("Resolving deltas: ", 2),
  ("Updating files: ", 5),
]


def get_device_type() -> str:
  return Path("/sys/firmware/devicetree/base/model").read_text().strip("\0\n").split("comma ")[-1]


def migrate_branch(branch: str, device_type: str) -> str:
  return BRANCH_MIGRATIONS.get(device_type, {}).get(branch, branch)


def system_time_valid() -> bool:
  # the default time is the systemd build time
  min_date = datetime.datetime.fromtimestamp(os.stat("/lib/systemd/systemd").st_mtime) + datetime.timedelta(days=1)
  return datetime.datetime.now() > max(min_date, datetime.datetime(2024, 8, 26))


class UI:
  def __init__(self, device_type: str):
    # every AGNOS with magic has pyray, only newer ones have raylib_nb
    import pyray as rl
    self.rl = rl
    self.big = device_type in ("tici", "tizi")
    self.last_progress: tuple[str, int] | None = None

    rl.init_window(*((2160, 1080) if self.big else (536, 240)), "Installer")
    self.font_inter = self._load_font("inter-ascii.ttf")
    self.font_display = self._load_font("Inter-Bold.ttf")

  def _load_font(self, name: str):
    data = pkgutil.get_data(__name__, name)
    assert data is not None
    font = self.rl.load_font_from_memory(".ttf", data, len(data), 160, None, 0)
    self.rl.set_texture_filter(font.texture, self.rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
    return font

  def _text(self, font, text: str, x: float, y: float, size: int, alpha: float = 1.0):
    self.rl.draw_text_ex(font, text, self.rl.Vector2(x, y), size, 0, self.rl.Color(255, 255, 255, int(255 * alpha)))

  def progress(self, title: str, percent: float):
    progress = (title, max(0, min(100, int(percent))))
    if progress == self.last_progress:
      return
    self.last_progress = progress

    rl = self.rl
    rl.begin_drawing()
    rl.clear_background(rl.BLACK)
    if self.big:
      self._text(self.font_inter, f"{title.capitalize()}...", 150, 290, 110)
      width = rl.get_screen_width() - 300
      rl.draw_rectangle_rec(rl.Rectangle(150, 570, width, 72), rl.Color(41, 41, 41, 255))
      rl.draw_rectangle_rec(rl.Rectangle(150, 570, width * progress[1] / 100, 72), rl.Color(70, 91, 234, 255))
      self._text(self.font_inter, f"{progress[1]}%", 150, 670, 85)
    else:
      self._text(self.font_display, f"{title}...", 12, 0, 77, 0.9)
      self._text(self.font_inter, f"{progress[1]}%", 12, rl.get_screen_height() - 154 + 20, 154, 0.9 * 0.65)
    rl.end_drawing()

  def message(self, text: str):
    rl = self.rl
    self.last_progress = None
    rl.begin_drawing()
    rl.clear_background(rl.BLACK)
    if self.big:
      text = f"{text.capitalize()}..."
      size = rl.measure_text_ex(self.font_display, text, 160, 0)
      self._text(self.font_display, text, (rl.get_screen_width() - size.x) / 2, (rl.get_screen_height() - size.y) / 2, 160)
    else:
      self._text(self.font_display, text, 12, 0, 77, 0.9)
    rl.end_drawing()


def run(*cmd: str | Path, cwd: Path | None = None) -> None:
  subprocess.run(cmd, cwd=cwd, check=True)


def run_with_output(cmd: list[str | Path], on_line: Callable[[str], None], cwd: Path | None = None) -> None:
  # text mode also splits lines at git's carriage returns
  with subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace") as proc:
    assert proc.stdout is not None
    for line in proc.stdout:
      on_line(line)
  if proc.returncode != 0:
    raise subprocess.CalledProcessError(proc.returncode, cmd)


def parse_git_progress(line: str) -> int | None:
  base = 0
  for prefix, weight in GIT_STAGES:
    if (m := re.search(rf"{prefix}\s*(\d+)%", line)) is not None:
      return base + int(m[1]) * weight // 100
    base += weight
  return None


def install_openpilot(ui: UI, git_url: str, branch: str, internal: bool) -> None:
  def on_line(line: str):
    if (percent := parse_git_progress(line)) is not None:
      ui.progress("installing", percent)
    elif "%" not in line:
      print(line, end="", flush=True)

  ui.progress("installing", 0)
  while not system_time_valid():
    print("waiting for valid time", flush=True)
    time.sleep(0.5)

  # cleanup previous install attempts
  run("rm", "-rf", TMP_INSTALL_PATH)

  if INSTALL_PATH.exists() and VALID_CACHE_PATH.exists():
    print("fetching with cache", flush=True)
    run("cp", "-rp", INSTALL_PATH, TMP_INSTALL_PATH)
    run("git", "remote", "set-url", "origin", git_url, cwd=TMP_INSTALL_PATH)
    run("git", "remote", "set-branches", "--add", "origin", branch, cwd=TMP_INSTALL_PATH)
    ui.progress("installing", 10)
    run_with_output(["git", "fetch", "--progress", "origin", branch], on_line, cwd=TMP_INSTALL_PATH)
  else:
    print("doing fresh clone", flush=True)
    run_with_output(["git", "clone", "--progress", git_url, "-b", branch, "--depth=1", "--recurse-submodules", TMP_INSTALL_PATH], on_line)

  # ensure correct branch is checked out
  run("git", "checkout", branch, cwd=TMP_INSTALL_PATH)
  run("git", "reset", "--hard", f"origin/{branch}", cwd=TMP_INSTALL_PATH)
  run("git", "submodule", "update", "--init", cwd=TMP_INSTALL_PATH)
  if subprocess.check_output(["git", "ls-files", ":(attr:filter=lfs)"], cwd=TMP_INSTALL_PATH):
    if (TMP_INSTALL_PATH / "tools/lfs.sh").exists():
      run("./tools/lfs.sh", "pull", cwd=TMP_INSTALL_PATH)
    else:
      run("git", "lfs", "pull", cwd=TMP_INSTALL_PATH)
  ui.progress("installing", 100)

  # move into place
  run("rm", "-f", VALID_CACHE_PATH)
  run("rm", "-rf", INSTALL_PATH)
  run("mv", TMP_INSTALL_PATH, INSTALL_PATH)

  if internal:
    PARAMS_PATH.mkdir(parents=True, exist_ok=True)
    for key, value in INTERNAL_PARAMS.items():
      (PARAMS_PATH / key).write_text(value)
    run("git", "remote", "set-url", "origin", "--push", GIT_SSH_URL, cwd=INSTALL_PATH)
    run("git", "config", "--replace-all", "remote.origin.fetch", "+refs/heads/*:refs/remotes/origin/*", cwd=INSTALL_PATH)


def get_agnos_manifest(install_path: Path, current_version: str) -> Path | None:
  """The manifest to flash, or None if the device already has the AGNOS this openpilot needs."""
  if not (install_path / "launch_env.sh").exists():
    return None
  env = {k: v for k, v in os.environ.items() if k != "AGNOS_VERSION"}
  version = subprocess.check_output(["bash", "-c", 'source ./launch_env.sh >&2; echo "$AGNOS_VERSION"'],
                                    cwd=install_path, env=env, text=True).strip()
  if version in ("", current_version):
    return None
  print(f"AGNOS {current_version} -> {version}", flush=True)
  return next((p for m in AGNOS_MANIFESTS if (p := install_path / m).exists()), None)


def parse_agnos_progress(line: str, partitions: list[dict]) -> float | None:
  if (m := re.match(r"Installing (\S+): (\d+)$", line.strip())) is None:
    return None
  done = 0.
  for partition in partitions:
    if partition["name"] == m[1]:
      done += partition["size"] * int(m[2]) / 100
      return 100 * done / sum(p["size"] for p in partitions)
    done += partition["size"]
  return None


def update_agnos(ui: UI) -> bool:
  """Returns whether to reboot into a new AGNOS."""
  try:
    manifest = get_agnos_manifest(INSTALL_PATH, Path("/VERSION").read_text().strip())
    if manifest is None:
      return False
    partitions = json.loads(manifest.read_text())

    def on_line(line: str):
      if (percent := parse_agnos_progress(line, partitions)) is not None:
        ui.progress("updating", percent)
      else:
        print(line, end="", flush=True)

    ui.progress("updating", 0)
    run_with_output([sys.executable, "-I", sys.argv[0], "--agnos", manifest], on_line)
    ui.progress("updating", 100)
    return True
  except Exception as e:
    # openpilot's launch script has its own AGNOS updater, which can retry and change networks
    print(f"AGNOS update failed, leaving it to openpilot: {e!r}", flush=True)
    return False


def write_continue() -> None:
  data = pkgutil.get_data(__name__, "continue_openpilot.sh")
  assert data is not None
  tmp = CONTINUE_PATH.with_suffix(".sh.new")
  tmp.write_bytes(data)
  tmp.chmod(0o755)
  os.sync()
  # AGNOS launches openpilot as soon as this exists
  tmp.replace(CONTINUE_PATH)


def main() -> None:
  if sys.argv[1:2] == ["--agnos"]:
    sys.argv[1:] = ["--swap", sys.argv[2]]
    runpy.run_module("agnos", run_name="__main__")
    return

  parser = argparse.ArgumentParser()
  parser.add_argument("git_url")
  parser.add_argument("branch")
  parser.add_argument("--internal", action="store_true")
  args = parser.parse_args()

  # git shouldn't fetch LFS files during the checkout
  os.environ["GIT_LFS_SKIP_SMUDGE"] = "1"

  device_type = get_device_type()
  ui = UI(device_type)

  finishing = "finishing install" if ui.big else "finishing setup"

  if CONTINUE_PATH.exists():
    ui.message(finishing)
  else:
    # the values end at the ?, the rest is padding for the fork installer
    branch = migrate_branch(args.branch.split("?")[0], device_type)
    install_openpilot(ui, args.git_url.split("?")[0], branch, args.internal)
    reboot = update_agnos(ui)
    ui.message(finishing)
    write_continue()
    if reboot:
      os.sync()
      run("sudo", "reboot")

  # wait for the installed software's UI to take over
  time.sleep(60)


if __name__ == "__main__":
  main()
