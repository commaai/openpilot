#!/usr/bin/env python3
"""
The updater. The device has two slots, and each has a full copy of AGNOS and openpilot. We run from one, and
updates are written to the other one, which starts on the next boot.

A slot's system partition has AGNOS, and then openpilot. That's its own filesystem, which AGNOS mounts at /openpilot:

  | AGNOS (never changes) | openpilot, and build.json | unused |
                          ^ where AGNOS's filesystem ends. every slot can have this somewhere else

There are two things to install
 - a channel: an image with AGNOS and openpilot. The manifest that says where to download it comes from our API
 - any other branch: a git checkout. os.json is the manifest for the AGNOS it runs on, and build.sh builds it on that

Someone's own checkout in /data/openpilot runs instead of what's in the slot. Nothing gets updated while it's there.

It's fine to get killed or lose power at any point. The other slot can't boot until it's complete, and the next
attempt continues from what's already in it.

  updated.py install nightly
  updated.py install someone/their-branch
  updated.py checkout   # what's installed, to /data/openpilot
  updated.py leave      # moves that away
"""
import argparse
import contextlib
import datetime
import fcntl
import functools
import hashlib
import http.client
import json
import mmap
import os
import re
import signal
import struct
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import zstandard

# NOTE: don't import anything here that needs to be built. setup runs this, without a build
from openpilot.common.basedir import BASEDIR
from openpilot.common.channels import CHANNEL_NAMES, get_device_type

COMMA = "https://github.com/commaai/openpilot.git"
DEFAULT_BRANCH = "release"

# Where a channel's manifest comes from. The mirror is only for when the API is gone for good, like if we lose the domain.
# Whoever has one of these can put anything on a device, so take it out before giving up its domain.
API: str = "https://api.comma.ai/v1/updates/{channel}?device={device}&dongle_id={dongle_id}"
MIRROR: str = "https://raw.githubusercontent.com/commaai/openpilot/manifests/{channel}/{device}.json"
API_GONE = 7 * 24 * 3600  # seconds without it. an outage shouldn't switch to the mirror, it can have another version

SLOTS = Path("/dev/disk/by-partlabel")
ABCTL = "abctl"

CACHE = Path("/data/updater")
CHECKOUT = Path("/data/openpilot")
RESET_TRIGGER = Path("/data/__system_reset__")  # AGNOS runs reset with this
USERDATA = SLOTS / "userdata"
LOCK = "/tmp/updater.lock"
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
UPDATED = "openpilot/system/updated"

Progress = Callable[[str, int, int], None]  # step, done, total


# *** slots ***

def abctl(*args: str) -> str:
  return subprocess.check_output(["sudo", ABCTL, *args], encoding="utf8", stderr=subprocess.STDOUT)


def current_slot() -> str:
  return abctl("--boot_slot").strip()[-1]


def other_slot() -> str:
  return "b" if current_slot() == "a" else "a"


def partition(name: str, slot: str) -> Path:
  # anything that has a copy in both slots. an update can need more of them than this version knows about
  if not re.fullmatch(r"\w+", name) or not all((SLOTS / f"{name}_{s}").exists() for s in "ab"):
    raise ValueError(f"{name} can't be updated")
  return SLOTS / f"{name}_{slot}"


def openpilot_offset(system: Path) -> int | None:
  """AGNOS does the same to find it. Don't use a number from anywhere else."""
  with open(system, "rb") as f:
    superblock = f.read(2048)[1024:]
  if superblock[56:58] != b"\x53\xef":  # not ext4
    return None
  low, block_size, features, high = (struct.unpack_from("<I", superblock, i)[0] for i in (4, 24, 96, 336))
  return (low | (high << 32 if features & 0x80 else 0)) * (1024 << block_size)


def boot_from(slot: str) -> None:
  """If it doesn't boot, the bootloader goes back to the other one."""
  if "as boot lun" not in (out := abctl("--set_active", str("ab".index(slot)))):  # it exits with 0 on failure
    raise RuntimeError(f"failed to switch to slot {slot}: {out}")


def unstage() -> None:
  """Stay in this slot, and never boot what's in the other one."""
  (CACHE / "staged.json").unlink(missing_ok=True)
  os.sync()  # or it can be back after losing power
  boot_from(current_slot())
  abctl("--set_success")
  abctl("--set_unbootable", str("ab".index(other_slot())))


def staged() -> dict | None:
  """The build that starts on the next boot. After that, it's either what's running or it didn't work."""
  s = read_json(CACHE / "staged.json")
  return s["build"] if s is not None and s.get("boot") == BOOT_ID.read_text() else None


def read_json(path: Path) -> Any:
  try:
    return json.loads(path.read_text())
  except (OSError, ValueError):
    return None


# *** images ***
#
# This is what old versions need to be able to update, so it can never change: the URL in API, and this manifest.
#
#   {"format": 1, "build": {...}, "partitions": [{"name", "url", "size", "sha256"}, ...]}
#
# The url has the image, exactly as it gets written to the partition with that name, in the other slot. "partition" and
# "offset" are for when it goes somewhere else, like openpilot. Everything else is optional.
#
# "delta" is only there to download less, and can change in any release. It's one file, and the image is cut into chunks:
#
#   | index: [[hash, compressed size], ...] | chunk | chunk | ...     all of these are compressed
#
# We only get the chunks that are different from what's at the same place on this device. So releases have to keep what
# didn't change where it is, see release_image.py. Nothing has to trust the delta: what counts is the image's sha256.

DELTA_FORMAT = 1
CHUNK = 32 * 1024
READ = 32 * CHUNK
SAVE_EVERY = 32 * READ  # for downloads of a whole image. losing power loses this much of it


@dataclass
class Image:
  url: str
  size: int
  sha256: str
  delta: Any
  target: Path
  offset: int
  source: Path  # where the version that's running has it
  source_offset: int


@dataclass
class Chunk:
  offset: int
  hash: str
  start: int  # in the delta
  end: int


def sha256(data: bytes | memoryview) -> str:
  return hashlib.sha256(data).hexdigest()


def chunk_hash(data: bytes | memoryview) -> str:
  return sha256(data)[:16]  # short, they're most of a small update


def fetch(url: str, start: int = 0, end: int | None = None, attempts: int = 10) -> Iterator[bytes]:
  """The only way anything gets downloaded. It continues where it broke, and gives up when nothing new comes in anymore."""
  attempt = 0
  while attempt < attempts and (end is None or start < end):
    headers = {"User-Agent": "openpilot-updater", "Range": f"bytes={start}-{'' if end is None else end - 1}"}
    try:
      with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as r:
        if r.status != 206:  # this server always starts at the beginning
          if end is not None:
            raise ValueError("this server can't send a part of a file")
          skip = start
          while skip:
            if not (data := r.read(min(CHUNK, skip))):
              raise ConnectionError("this is something else, like a login page")
            skip -= len(data)
        while data := r.read(CHUNK):
          start, attempt = start + len(data), 0
          yield data
        if start == end or (end is None and not r.length):
          return
    except urllib.error.HTTPError as e:
      if e.code in (403, 404, 416):
        raise
    except (OSError, http.client.HTTPException):
      pass
    time.sleep(min(2 ** attempt / 10, 30))
    attempt += 1
  if attempt == attempts:
    raise ConnectionError(f"failed to download {url.partition('?')[0]}")


def read(path: Path, offset: int, size: int) -> Iterator[tuple[int, memoryview]]:
  """
  Reads the next part while this one gets hashed, and its memory is used again after that. O_DIRECT is what's really
  there, and not what's still in memory. It also takes less CPU, but can only read whole blocks.
  """
  buffers = [mmap.mmap(-1, READ) for _ in range(2)]  # aligned, unlike bytes
  with open(path, "rb", buffering=0, opener=lambda p, flags: os.open(p, flags | os.O_DIRECT)) as f, ThreadPoolExecutor(1) as pool:
    def read_part(start: int) -> memoryview:
      buffer = buffers[start // READ % 2]
      try:
        done = os.preadv(f.fileno(), [buffer], offset + start)
      except OSError:  # what can't be read is wrong too. writing it can repair that
        done = 0
      return memoryview(buffer)[:min(done, max(size - start, 0))]

    ahead = pool.submit(read_part, 0)
    for start in range(0, size, READ):
      data = ahead.result()
      ahead = pool.submit(read_part, start + READ)
      yield start, data


def write_images(images: list[Image], progress: Progress) -> None:
  """What's wrong gets fixed, and checked again. So it doesn't matter what an earlier attempt left there."""
  def each(images: list[Image]) -> Iterator[tuple[Image, Progress]]:
    before, total = 0, sum(image.size for image in images)
    for image in images:
      yield image, lambda step, done, n, image=image, before=before: progress(step, before + image.size * done // n, total)
      before += image.size

  def check(images: list[Image], step: str) -> list[Image]:
    os.sync()
    return [image for image, report in each(images) if not is_right(image, functools.partial(report, step))]

  wrong = check(images, "checking")
  for image, report in each(wrong):
    try:
      patch(image, report)
    except Exception as e:
      if isinstance(e, OSError) and not isinstance(e, urllib.error.HTTPError):
        raise  # the connection or the storage. a much larger download doesn't help with that
      print(f"can't use the delta for {image.target.name}: {e!r}")
  wrong = check(wrong, "verifying")
  for image, report in each(wrong):
    download(image, report)
  if wrong := check(wrong, "verifying"):
    raise ValueError(f"{wrong[0].target.name} is wrong after writing it")


def is_right(image: Image, report: Callable[[int, int], None]) -> bool:
  h = hashlib.sha256()
  for start, data in read(image.target, image.offset, image.size):
    h.update(data)
    report(start + len(data), image.size)
  return h.hexdigest() == image.sha256


def patch(image: Image, progress: Progress) -> None:
  """Makes it from what's already on the device, and a download of the rest."""
  if not isinstance(image.delta, dict) or image.delta.get("format") != DELTA_FORMAT:
    raise ValueError("there's none that this version can use")
  url, index_size = image.delta["url"], image.delta["index"]
  index = json.loads(zstandard.ZstdDecompressor().decompress(b"".join(fetch(url, 0, index_size))))
  if len(index) != len(range(0, image.size, CHUNK)):
    raise ValueError("this is for another image")

  # they're in the same order as in the image
  chunks, start = [], index_size
  for offset, (h, size) in zip(range(0, image.size, CHUNK), index, strict=True):
    chunks.append(Chunk(offset, h, start, start + size))
    start += size

  requests: list[list[Chunk]] = []
  with open(image.target, "r+b", buffering=0) as target, open(image.source, "rb", buffering=0) as source:
    for part, data in read(image.target, image.offset, image.size):
      for chunk in chunks[part // CHUNK:(part + READ) // CHUNK]:
        if chunk_hash(data[chunk.offset - part:chunk.offset - part + CHUNK]) == chunk.hash:
          continue
        try:
          running = os.pread(source.fileno(), min(CHUNK, image.size - chunk.offset), image.source_offset + chunk.offset)
        except OSError:
          running = b""
        if chunk_hash(running) == chunk.hash:
          os.pwrite(target.fileno(), running, image.offset + chunk.offset)
        elif requests and chunk.start - requests[-1][-1].end < CHUNK and len(requests[-1]) < 128:
          requests[-1].append(chunk)  # get what's close to each other in one request
        else:
          requests.append([chunk])
      progress("copying", min(part + READ, image.size), image.size)

    def get(chunks: list[Chunk]) -> int:
      first, last = chunks[0].start, chunks[-1].end
      data = b"".join(fetch(url, first, last))
      for c in chunks:
        os.pwrite(target.fileno(), zstandard.ZstdDecompressor().decompress(data[c.start - first:c.end - first]), image.offset + c.offset)
      return last - first

    done, total = 0, sum(chunks[-1].end - chunks[0].start for chunks in requests)
    pool = ThreadPoolExecutor(4)
    try:
      for size in pool.map(get, requests):
        done += size
        progress("downloading", done, total)
    finally:
      pool.shutdown(cancel_futures=True)


def download(image: Image, progress: Progress) -> None:
  """The whole image. This works with any server, and continues where it was if the server can do that."""
  h, done, saved_at = hashlib.sha256(), 0, 0
  partial = CACHE / "download"
  saved = read_json(partial)
  if saved is not None and saved["image"] == image.sha256:
    for _, data in read(image.target, image.offset, saved["done"]):
      h.update(data)
    if h.hexdigest() == saved["sha256"]:
      done = saved["done"]
    else:  # something else was written there since
      h = hashlib.sha256()
  with open(image.target, "r+b", buffering=0) as target:
    for data in fetch(image.url, done):
      if done + len(data) > image.size:
        raise ValueError("this isn't the image, it's too large")
      os.pwrite(target.fileno(), data, image.offset + done)
      h.update(data)
      done += len(data)
      progress("downloading", done, image.size)
      if done - saved_at >= SAVE_EVERY and done < image.size:
        saved_at = done
        partial.write_text(json.dumps({"image": image.sha256, "done": done, "sha256": h.hexdigest()}))
        os.sync()
  if done < image.size:
    raise ConnectionError("the download ended too early")
  partial.unlink(missing_ok=True)


# *** source ***

# no prompts, nothing from the user's config, and old commits don't pile up
GIT_ENV = {"GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1", "GIT_LFS_SKIP_SMUDGE": "1"}
GIT = ("git", "-c", "safe.directory=*", "-c", "core.logAllRefUpdates=false", "-c", "gc.autoPackLimit=5", "-c", "gc.autoDetach=false",
       "-c", "gc.pruneExpire=now", "-c", "pack.threads=2", "-c", "pack.windowMemory=100m",
       "-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=60")  # or it waits forever when a connection dies


def git(*args: str, cwd: Path | str = "/") -> str:
  return subprocess.check_output([*GIT, *args], cwd=cwd, env=os.environ | GIT_ENV, stderr=subprocess.PIPE, encoding="utf8").strip()


def online() -> bool:
  """It checks the certificate, so the login page of a Wi-Fi doesn't count."""
  try:
    urllib.request.urlopen("https://github.com", timeout=10).close()
    return True
  except OSError:
    return False


def run(cmd: list[str], step: str, progress: Progress, cwd: Path | str = "/") -> None:
  """For what takes long. Its output has the progress."""
  progress(step, 0, 0)
  output: list[str] = []
  # build.sh stops when stdin closes, also if that's because we got killed
  if cmd[0] != "sudo":  # and this is for everything else
    cmd = ["setpriv", "--pdeathsig", "KILL", *cmd]
  with subprocess.Popen(cmd, cwd=cwd, env=os.environ | GIT_ENV, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        encoding="utf8", errors="replace") as p:
    assert p.stdout is not None
    for line in p.stdout:  # this also splits on \r
      if m := re.match(r"step: (.*)", line):
        step = m[1]
        progress(step, 0, 0)
      elif m := re.match(r"(?:progress|Receiving objects): +(\d+)", line):
        progress(step, int(m[1]), 100)
      elif line.strip() and "%" not in line:
        print(line, end="", flush=True)
        output = [*output[-20:], line]
  if p.returncode != 0:
    error = next((line.strip() for line in output if "error:" in line.lower()), output[-1].strip() if output else "")
    raise (RuntimeError if online() else ConnectionError)(f"failed while {step}. {error}\n{''.join(output)}")


def needs_big_model() -> bool:
  """It's most of what a branch downloads, and only a chestnut can run it. A build with it stays like that, the chestnut could be unplugged now."""
  from openpilot.common.hardware.usb import get_usb_state, is_chestnut_usb_id
  installed_from = (staged() or read_json(Path(BASEDIR) / "build.json") or {}).get("installed_from", {})
  return "big_model" in installed_from or \
    any(is_chestnut_usb_id(d["vendorId"], d["productId"], include_bootloader=True) for d in get_usb_state())


def checkout(url: str, branch: str, commit: str, progress: Progress, big_model: bool = False) -> Path:
  """A normal checkout. This one stays in the cache, so that updating it is quick."""
  tree = CACHE / "source"
  for attempt in range(3):
    try:
      update_checkout(tree, url, branch, commit, progress)
      break
    except ConnectionError:
      raise  # what's there already is fine
    except Exception as e:
      if attempt == 2:
        raise
      print(f"trying again: {e}")
      if attempt == 1:  # losing power can break it in many ways, so start over
        subprocess.run(["sudo", "rm", "-rf", str(tree)], check=True)
  if (tree / "lfs.py").exists():
    exclude = [] if big_model else ["--exclude", "openpilot/selfdrive/modeld/models/big_*"]
    run(["env", f"OPENPILOT_LFS_STORE={CACHE / 'lfs'}", "./lfs.py", "pull", *exclude], "downloading files", progress, tree)
  return tree


def update_checkout(tree: Path, url: str, branch: str, commit: str, progress: Progress) -> None:
  git("init", "-q", str(tree))
  git("config", "remote.origin.url", url, cwd=tree)
  git("config", "remote.origin.fetch", "+refs/heads/*:refs/remotes/origin/*", cwd=tree)
  run([*GIT, "fetch", "--progress", "--depth=1", "--no-tags", "origin", f"+{commit}:refs/remotes/origin/{branch}"], "downloading", progress, tree)
  git("checkout", "-q", "--force", "-B", branch, "--track", f"origin/{branch}", cwd=tree)
  git("clean", "-ffdxq", cwd=tree)
  git("submodule", "sync", "-q", cwd=tree)
  run([*GIT, "submodule", "update", "--progress", "--init", "--force", "--depth=1"], "downloading submodules", progress, tree)


def build_info(tree: Path) -> dict:
  """What's in build.json, and the same for a checkout."""
  if (info := read_json(tree / "build.json")) is not None:
    return info
  url = re.sub(r"^git@([^:]+):", r"https://\1/", git("remote", "get-url", "origin", cwd=tree))
  branch = git("branch", "--show-current", cwd=tree)
  return {"channel": branch, "installed_from": {"url": url, "branch": branch}, "openpilot": {
    "version": (tree / "openpilot/common/version.h").read_text().split('"')[1],
    "release_notes": (tree / "RELEASES.md").read_text().split("\n\n", 1)[0],
    "git_branch": branch,
    "git_commit": git("rev-parse", "HEAD", cwd=tree),
    "git_origin": url,
    "git_commit_date": git("show", "--no-patch", "--format=%ct %ci", cwd=tree),
    "build_style": "release" if os.getenv("RELEASE") else "branch",
  }}


def build(system: Path, tree: Path, progress: Progress) -> None:
  """Puts openpilot after AGNOS. This runs the new version's script."""
  options = [f"{k}={os.environ[k]}" for k in ("RELEASE", "APP_IMAGE", "CERT", "PANDA_DEBUG_BUILD") if k in os.environ]
  # its mounts are gone when it exits, no matter how. with its own session, it can kill everything it started
  run(["sudo", "unshare", "--mount", "setsid", "--wait", "nice", "-n19", "env", *options,
       str(tree / UPDATED / "build.sh"), "slot", str(system), str(os.getuid()), str(CACHE)], "building", progress)


def label(system: Path, info: dict) -> None:
  """The last step. An image doesn't know what branch it's for: staging and release can be the same one."""
  (CACHE / "slot").mkdir(exist_ok=True)
  script = 'set -e; mount -o "noatime,loop,offset=$2" "$0" "$1"; cat > "$1/build.json"; umount "$1"'
  subprocess.run(["sudo", "unshare", "--mount", "sh", "-c", script, str(system), str(CACHE / "slot"), str(openpilot_offset(system))],
                 input=json.dumps(info, indent=2) + "\n", encoding="utf8", check=True)


# *** updates ***

def api_is_gone() -> bool:
  try:
    return datetime.datetime.now().timestamp() - (CACHE / "api_worked").stat().st_mtime > API_GONE
  except OSError:
    return True  # it never worked here, like in setup


def channel_manifest(channel: str) -> dict:
  """The API can give every device a different one, like for a rollout."""
  dongle_id = ""
  with contextlib.suppress(OSError):
    dongle_id = Path("/data/params/d/DongleId").read_text()

  def get(endpoint: str) -> dict:
    url = endpoint.format(channel=channel, device=get_device_type(), dongle_id=dongle_id)
    try:
      manifest = json.loads(b"".join(fetch(url, attempts=3)))
      manifest["build"]["openpilot"]["git_commit"]
      return manifest
    except urllib.error.HTTPError as e:  # it's not the connection, that's a ConnectionError
      raise ValueError(f"no channel named {channel}") from e
    except (OSError, ValueError, KeyError, TypeError) as e:  # it could be any page
      raise ConnectionError(f"can't get {channel} from {urlparse(url).netloc}: {e!r}") from e

  try:
    manifest = get(API)
  except (ConnectionError, ValueError):
    if not api_is_gone():
      raise
    return get(MIRROR)
  CACHE.mkdir(parents=True, exist_ok=True)
  (CACHE / "api_worked").touch()
  return manifest


@dataclass(frozen=True)
class Target:
  url: str
  branch: str

  @staticmethod
  def parse(text: str) -> "Target":
    """nightly, user/branch, or https://any.host/repo.git#branch"""
    text = text.strip()
    if m := re.fullmatch(r"(\w+://[^#]+)#([\w./-]+)", text):
      return Target(m[1], m[2])
    if m := re.fullmatch(r"([\w-]+)/([\w./-]+)", text):
      return Target(f"https://github.com/{m[1]}/openpilot.git", m[2])
    if re.fullmatch(r"[\w-]+", text):
      return Target(COMMA, text)
    raise ValueError(f"not a branch: {text}")

  @staticmethod
  def is_valid(text: str) -> bool:
    with contextlib.suppress(ValueError):
      return bool(Target.parse(text))
    return False

  @staticmethod
  def of(info: dict) -> "Target":
    """Where a build came from."""
    return Target(info["installed_from"]["url"], info["installed_from"]["branch"] or DEFAULT_BRANCH)  # /data/openpilot doesn't have to be on one

  def __str__(self) -> str:
    """What people see, and can type to get here again."""
    if self.url == COMMA and re.fullmatch(r"[\w-]+", self.branch):  # with a / it would be someone's fork
      return self.branch
    if m := re.fullmatch(r"https://github\.com/([\w-]+)/openpilot\.git", self.url):
      return f"{m[1]}/{self.branch}"
    return f"{self.url}#{self.branch}"

  def latest(self) -> tuple[dict, dict | None]:
    """What's in the build.json of a build that's up to date, and the manifest if it's a channel."""
    if self.url == COMMA and self.branch in CHANNEL_NAMES:
      manifest = channel_manifest(self.branch)
      return {"url": self.url, "branch": self.branch, "commit": manifest["build"]["openpilot"]["git_commit"],
              "images": sha256("".join(p["sha256"] for p in manifest["partitions"]).encode())}, manifest
    try:
      out = git("ls-remote", "--heads", self.url, f"refs/heads/{self.branch}")
    except subprocess.CalledProcessError as e:
      # it's also this for a repo that's gone, but then we're online
      raise (ConnectionError if "unable to access" in e.stderr else ValueError)(f"can't reach {self.url}") from e
    if not out:
      raise ValueError(f"no branch named {self}")
    # with the big model it's another build, so plugging in a chestnut is an update
    return {"url": self.url, "branch": self.branch, "commit": out.split()[0]} | ({"big_model": True} if needs_big_model() else {}), None


@contextlib.contextmanager
def locked() -> Generator[None]:
  with open(LOCK, "a") as lock:
    try:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
      raise RuntimeError("another update is running") from e
    CACHE.mkdir(parents=True, exist_ok=True)
    yield


def get_images(manifest: dict) -> list[Image]:
  """Checks that they can be written, without writing anything."""
  if manifest["format"] != 1:
    raise ValueError("this needs a newer updater")
  images = []
  for p in manifest["partitions"]:
    name, offset = p.get("partition", p["name"]), p.get("offset", 0)
    source, target = partition(name, current_slot()), partition(name, other_slot())
    with open(target, "r+b", opener=lambda path, flags: os.open(path, flags | os.O_EXCL)) as f:  # fails if it's mounted anywhere
      if f.seek(0, os.SEEK_END) < offset + p["size"]:
        raise ValueError("this doesn't fit in the slot")
    # what we're running can have openpilot at another offset
    images.append(Image(p["url"], p["size"], p["sha256"], p.get("delta"), target, offset, source, (openpilot_offset(source) or 0) if offset else 0))
  return images


def install(target: Target, progress: Progress, latest: tuple[dict, dict | None] | None = None, tree: Path | None = None) -> dict:
  """The whole update. Returns the build, which starts on the next boot. With a tree, it's for that and not what's in the branch."""
  with locked():
    if tree is not None:
      latest = {"url": target.url, "branch": target.branch, "commit": "local"}, None  # so that the branch is always an update
    installed_from, manifest = latest or target.latest()
    if manifest is None:
      tree = tree or checkout(**installed_from, progress=progress)
      manifest = read_json(tree / UPDATED / "os.json")
      if manifest is None or not (tree / UPDATED / "build.sh").exists():
        raise ValueError(f"{target} is too old to install")
      info = build_info(tree)
    else:
      info = manifest["build"]
    info |= {"channel": target.branch, "installed_from": installed_from}

    images = get_images(manifest)
    unstage()
    write_images(images, progress)
    system = partition("system", other_slot())
    if tree is not None:
      build(system, tree, progress)
    label(system, info)
    # what can fail, like when /data is full, goes before the switch
    new = CACHE / "staged.json.new"
    new.write_text(json.dumps({"boot": BOOT_ID.read_text(), "build": info}))
    os.sync()
    boot_from(other_slot())
    new.rename(CACHE / "staged.json")
    os.sync()
    return info


def finish(tree: Path, progress: Progress) -> bool:
  """
  For when launch_openpilot.sh finds that openpilot isn't ready to run. Returns whether that needs a reboot.
   - /data/openpilot gets built in place. If it's for another AGNOS, that gets installed first, with a copy of this in it
   - what's in the slot gets installed again
  """
  if tree == CHECKOUT and not (tree / UPDATED / "build.sh").exists():
    raise ValueError(f"what's in {tree} is too old for this AGNOS")
  if subprocess.run([tree / UPDATED / "build.sh", "can_build"], check=False).returncode == 0:
    run([str(tree / UPDATED / "build.sh")], "building", progress)
    return False
  install(Target.of(build_info(tree)), progress, tree=tree if tree == CHECKOUT else None)
  return True


# *** /data/openpilot ***

def start_checkout(progress: Progress) -> None:
  """For working on what's installed."""
  if CHECKOUT.exists():
    raise RuntimeError(f"{CHECKOUT} already exists")
  info = read_json(Path(BASEDIR) / "build.json")["openpilot"]
  with locked():
    tree = checkout(info["git_origin"], info["git_branch"], info["git_commit"], progress, needs_big_model())
    unstage()  # it's for the AGNOS we're on
    tree.rename(CHECKOUT)
  run([str(CHECKOUT / UPDATED / "build.sh")], "building", progress)


def leave_checkout() -> None:
  """What's in the slot starts after this. Nobody's work gets deleted."""
  CHECKOUT.rename(CHECKOUT.with_name(f"{CHECKOUT.name}-{datetime.datetime.now():%Y-%m-%d--%H-%M-%S}"))
  os.sync()


# *** factory reset ***

def factory_reset() -> None:
  """Only AGNOS is left after this, and it starts setup. If it's interrupted, the next boot asks to reset again."""
  with contextlib.suppress(OSError):  # /data could be broken, that's also a reason to reset
    RESET_TRIGGER.touch()
    os.sync()
  for slot in "ab":
    system = partition("system", slot)
    if (offset := openpilot_offset(system)) is not None:
      with open(system, "r+b") as f:
        f.seek(offset)
        f.write(bytes(READ))  # it doesn't mount without this. the rest makes the next install a small download
        os.fsync(f.fileno())
  subprocess.run(["sudo", "umount", str(USERDATA)], check=False)
  subprocess.run(["sudo", "mkfs.ext4", "-qF", str(USERDATA)], check=True)


# *** the process that manager runs while offroad ***

# don't allow engaging after this many hours and routes without a connection, and warn before that
HOURS_MAX, ROUTES_MAX = 27, 84
HOURS_PROMPT, ROUTES_PROMPT = 23, 80
METERED_INTERVAL = datetime.timedelta(days=3)

FETCH, CHECK = signal.SIGHUP, signal.SIGUSR1  # the UI sends these


class Updater:
  def __init__(self) -> None:
    from openpilot.common.params import Params
    self.params = Params()
    self.failed_count = 0
    self.last_progress = 0.
    self.current = build_info(Path(BASEDIR))

  def put(self, **params: Any) -> None:
    for k, v in params.items():
      self.params.put(k, v, block=True)

  def progress(self, step: str, done: int, total: int) -> None:
    if (t := time.monotonic()) - self.last_progress > 0.5 or done == total:
      self.last_progress = t
      self.put(UpdaterState=f"{step} {done * 100 // total}%" if total else f"{step}...")

  def write_params(self) -> None:
    from openpilot.common.markdown import parse_markdown
    self.put(UpdateAvailable=staged() is not None)
    for name, info in {"Current": self.current, "New": staged()}.items():
      if info:
        op = info["openpilot"]
        date = datetime.datetime.fromtimestamp(int(op.get("git_commit_date", "0").split()[0])).strftime("%b %d")
        self.put(**{f"Updater{name}Description": f"{op.get('version')} / {info['channel']} / {op['git_commit'][:7]} / {date}",  # split by the UI
                    f"Updater{name}ReleaseNotes": parse_markdown(op.get("release_notes", "")).encode()})
    if not self.params.get("UpdaterTargetBranch"):
      self.put(UpdaterTargetBranch=str(Target.of(staged() or self.current)))

  def update(self, requested: int | None = None) -> None:
    """One check for an update. Installs it if there is one, except if the UI only asked for a check."""
    if CHECKOUT.exists() or Path(BASEDIR) == CHECKOUT:  # paused, also after leaving it until the restart
      self.put(UpdaterFetchAvailable=False)
      return
    self.put(UpdaterState="checking...")
    target = Target.parse(self.params.get("UpdaterTargetBranch"))
    if (new := staged()) is not None and Target.of(new) != target:
      with locked():
        unstage()  # they switched to another branch after it was installed
    latest = installed_from, _ = target.latest()
    available = installed_from != (staged() or self.current)["installed_from"]
    self.put(UpdaterFetchAvailable=available)

    last = self.params.get("UpdaterLastFetchTime")
    wait_for_wifi = self.params.get_bool("NetworkMetered") and last is not None and self.now() - last < METERED_INTERVAL
    tried = read_json(CACHE / "staged.json")  # we're not running this, so if it's from another boot it didn't work
    didnt_work = tried is not None and tried["build"]["installed_from"] == installed_from
    if available and (requested == FETCH or not (requested == CHECK or wait_for_wifi or didnt_work)):
      self.put(UpdateAvailable=False)  # this replaces what's ready
      install(target, self.progress, latest)
      self.put(UpdaterFetchAvailable=False, UpdaterLastFetchTime=self.now())

  def update_alerts(self, error: Exception | None) -> None:
    from openpilot.selfdrive.selfdrived.alertmanager import set_offroad_alert
    if error is None:
      self.params.remove("LastUpdateException")
      self.put(LastUpdateTime=self.now(), LastUpdateUptimeOnroad=self.params.get("UptimeOnroad", return_default=True),
               LastUpdateRouteCount=self.params.get("RouteCount", return_default=True))
    else:
      self.put(LastUpdateException=str(error) or repr(error))

    hours = (self.params.get("UptimeOnroad", return_default=True) - self.params.get("LastUpdateUptimeOnroad", return_default=True)) / 3600
    routes = self.params.get("RouteCount", return_default=True) - self.params.get("LastUpdateRouteCount", return_default=True)
    offline = isinstance(error, ConnectionError)
    failed = self.failed_count > 4 and not offline
    needed = offline and hours > HOURS_MAX and routes > ROUTES_MAX
    prompt = offline and not needed and hours > HOURS_PROMPT and routes > ROUTES_PROMPT
    remaining = max(round(HOURS_MAX - hours), 1)
    set_offroad_alert("Offroad_UpdateFailed", failed)
    set_offroad_alert("Offroad_ConnectivityNeeded", needed)
    set_offroad_alert("Offroad_ConnectivityNeededPrompt", prompt, extra_text=f"{remaining} hour{'' if remaining == 1 else 's'}")

  @staticmethod
  def now() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC).replace(tzinfo=None)

  def run(self) -> None:
    from openpilot.common.swaglog import cloudlog
    from openpilot.common.time_helpers import system_time_valid

    signal.signal(signal.SIGINT, signal.SIG_DFL)  # stopping halfway is fine

    if not self.params.get("InstallDate"):
      self.put(InstallDate=self.now())
    self.put(UpdaterState="idle")
    self.write_params()

    minutes = 1  # let the device settle, and get the time
    while True:
      requested = info.si_signo if (info := signal.sigtimedwait((FETCH, CHECK), minutes * 60)) is not None else None
      if not system_time_valid():
        continue
      error, minutes = None, 90
      try:
        try:
          self.update(requested)
        finally:
          self.write_params()
        self.failed_count = 0
      except Exception as e:
        cloudlog.exception("update failed")
        error = e
        # trying a build again is a lot of work, and will probably fail again. being offline isn't a reason to wait longer
        self.failed_count = 1 if isinstance(e, ConnectionError) else self.failed_count + 1
        minutes = min(5 * 2 ** (self.failed_count - 1), 90)
      self.update_alerts(error)
      self.put(UpdaterState="idle")  # the UI looks at the rest once it's this


def main() -> None:
  signal.pthread_sigmask(signal.SIG_BLOCK, (FETCH, CHECK))  # they wait until we ask for them
  updater = Updater()
  if not updater.params.get_bool("DisableUpdates"):
    updater.run()


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("cmd", choices=["install", "checkout", "leave"])
  parser.add_argument("branch", nargs="?", default=DEFAULT_BRANCH)

  def show(step: str, done: int, total: int) -> None:
    print(f"\r\033[K{step} {done * 100 // total}%" if total else f"\r\033[K{step}...", end="", flush=True)

  signal.signal(signal.SIGINT, signal.SIG_DFL)
  args = parser.parse_args()
  if args.cmd == "checkout":
    start_checkout(show)
    print(f"\r\033[K{CHECKOUT} is ready to work in, and updates are paused. openpilot runs from there after a restart: op restart")
  elif args.cmd == "leave":
    leave_checkout()
    print("what's installed runs after a restart: op restart")
  else:
    target = Target.parse(args.branch)
    new = install(target, show)
    from openpilot.common.params import Params
    Params().put("UpdaterTargetBranch", str(target), block=True)  # or the updater goes back to the one in the settings
    print(f"\r\033[K{new['openpilot']['version']} ({new['channel']}) is ready, reboot to start it")
    if CHECKOUT.exists():
      print(f"{CHECKOUT} still runs instead of it, until you do: op setup undo")
