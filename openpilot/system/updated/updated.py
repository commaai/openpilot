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
from collections import defaultdict
from collections.abc import Callable, Generator, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import zstandard

# NOTE: don't import anything here that needs to be built. setup runs this, without a build
from openpilot.common.basedir import BASEDIR
from openpilot.common.channels import CHANNELS, find_channel, get_device_type, shown_name

COMMA = "https://github.com/commaai/openpilot.git"
DEFAULT_BRANCH = "release"

# Where a channel's manifest comes from: our API. The others are for when it's gone for good, like if we lose the
# domain, so they shouldn't have one or a host in common. Whoever has one of these can put anything on a device, so take one out before giving up its domain.
ENDPOINTS: tuple[str, ...] = (
  "https://api.comma.ai/v1/updates/{channel}?device={device}&dongle_id={dongle_id}",
  "https://raw.githubusercontent.com/commaai/openpilot/manifests/{channel}/{device}.json",
)

API_GONE = 7 * 24 * 3600  # seconds without it. it can have another version than the others, so an outage shouldn't switch to them

SLOTS = Path("/dev/disk/by-partlabel")
ABCTL = "abctl"

CACHE = Path("/data/updater")
CHECKOUT = Path("/data/openpilot")
SETUP_DONE = Path("/data/setup_done")  # AGNOS runs setup without this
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
# This is what old versions need to be able to update, so it can never change: the URL in ENDPOINTS, and this manifest.
#
#   {"format": 1, "build": {...}, "partitions": [{"name", "url", "size", "sha256"}, ...]}
#
# The url has the image, exactly as it gets written to the partition with that name, in the other slot. "partition" and "offset" are for
# when it goes somewhere else, like openpilot. Everything else is optional, and "delta" is only there to download less.
# If there's none, or it's another format, or it doesn't work, the whole image is downloaded instead.

BLOCK = 4096
EXTENT = 256 * BLOCK
READ = 32 * BLOCK  # when a connection breaks, we lose what we have of this


def sha256(data: bytes | memoryview) -> str:
  return hashlib.sha256(data).hexdigest()


def read(path: Path, offset: int, size: int, extents: Sequence[int], report: Callable[[int, int], None]) -> Iterator[tuple[int, memoryview]]:
  """
  Reads the next extent while this one gets hashed, and its memory is used again after that. O_DIRECT is what's really
  there, and not what's still in memory. It also takes less CPU, but can only read whole blocks.
  """
  buffers = [mmap.mmap(-1, EXTENT) for _ in range(2)]  # aligned, unlike bytes
  with open(path, "rb", buffering=0, opener=lambda p, flags: os.open(p, flags | os.O_DIRECT)) as f, ThreadPoolExecutor(1) as pool:
    def read_extent(n: int) -> memoryview:
      start = extents[n] * EXTENT
      try:
        done = os.preadv(f.fileno(), [buffers[n % 2]], offset + start)
      except OSError:  # what can't be read is wrong too. writing it can repair that
        done = 0
      return memoryview(buffers[n % 2])[:min(done, size - start)]

    ahead = pool.submit(read_extent, 0)
    for n, i in enumerate(extents):
      data = ahead.result()
      ahead = pool.submit(read_extent, n + 1)  # fails after the last one, but nobody asks for that
      yield i, data
      report(n + 1, len(extents))


def request(url: str, byte_range: str = "") -> http.client.HTTPResponse:
  headers = {"User-Agent": "openpilot-updater"} | ({"Range": f"bytes={byte_range}"} if byte_range else {})
  return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30)


def backoff(attempt: int) -> None:
  time.sleep(min(2 ** attempt / 10, 30))


def fetch(url: str, start: int = 0, end: int | None = None, attempts: int = 10) -> Iterator[bytes]:
  """The only way anything gets downloaded. It continues where it broke, and gives up when nothing new comes in anymore."""
  attempt = 0
  while attempt < attempts:
    try:
      with request(url, f"{start}-{'' if end is None else end - 1}" if start or end is not None else "") as r:
        if r.status != 206:
          if end is not None:
            raise ValueError("this server can't send a part of a file")
          skip = start
          while skip and (data := r.read(min(READ, skip))):
            skip -= len(data)
        while data := r.read(READ):
          start, attempt = start + len(data), 0
          yield data
        if not r.length:
          return
    except urllib.error.HTTPError as e:
      if e.code in (403, 404, 416):
        raise
    except (OSError, http.client.HTTPException):
      pass
    backoff(attempt)
    attempt += 1
  raise ConnectionError(f"failed to download {url.partition('?')[0]}")


@dataclass
class Partition:
  url: str
  size: int
  sha256: str
  target: Path
  offset: int
  delta: "Delta | None" = None


class Installer:
  """Writes a manifest's images."""

  def __init__(self, manifest: dict, source: Callable[[str], Path], target: Callable[[str], Path], progress: Progress):
    """Works out what to do, without writing anything."""
    if manifest["format"] != 1:
      raise ValueError("this needs a newer updater")
    self.progress = progress
    self.partitions: list[Partition] = []
    before, total = 0, sum(p["size"] for p in manifest["partitions"])
    for entry in manifest["partitions"]:
      name, size, offset = entry.get("partition", entry["name"]), entry["size"], entry.get("offset", 0)
      p = Partition(entry["url"], size, entry["sha256"], target(name), offset)
      with open(p.target, "rb") as f:
        if f.seek(0, os.SEEK_END) < offset + size:
          raise ValueError("this doesn't fit in the slot")

      def report(step: int, done: int, n: int, before: int = before, size: int = size) -> None:
        progress("checking", before + size * (step * n + done) // (2 * n), total)

      before += size
      # AGNOS usually is already there. then we don't need the list of its blocks, that's most of a small update
      if not offset and self._is_right(p, functools.partial(report, 0)):
        continue
      self.partitions.append(p)
      if isinstance(delta := entry.get("delta"), dict) and delta.get("format") == Delta.FORMAT:
        try:
          # what we're running can have openpilot at another offset
          p.delta = Delta(delta, p, source(name), offset and (openpilot_offset(source(name)) or offset), report)
        except ConnectionError:
          raise
        except Exception as e:
          print(f"can't use the delta for {name}: {e!r}")
    self.downloaded, self.download_size = 0, sum(p.delta.download_size if p.delta is not None else p.size for p in self.partitions)

  def _is_right(self, p: Partition, report: Callable[[int, int], None]) -> bool:
    h = hashlib.sha256()
    for _, data in read(p.target, p.offset, p.size, range((p.size + EXTENT - 1) // EXTENT), report):
      h.update(data)
    return h.hexdigest() == p.sha256

  def _count(self, size: int) -> None:
    self.downloaded += size
    self.progress("downloading", self.downloaded, self.download_size)

  def install(self) -> None:
    resume = read_json(CACHE / "download")
    (CACHE / "download").unlink(missing_ok=True)  # what's written from here on could be over it
    fds: dict[Path, int] = {}
    try:
      for p in self.partitions:
        if p.target not in fds:
          fds[p.target] = os.open(p.target, os.O_RDWR | os.O_EXCL)  # fails if it's mounted anywhere
      for p in self.partitions:
        try:
          if p.delta is not None:
            p.delta.apply(fds[p.target], self.progress, self._count)
        except ConnectionError:
          raise  # it'll work another time, and that's a lot less to download
        except Exception as e:
          print(f"delta failed: {e!r}")

      before, total = 0, sum(p.size for p in self.partitions)
      for p in self.partitions:
        def verify(done: int, n: int, before: int = before, size: int = p.size) -> None:
          self.progress("verifying", before + size * done // n, total)

        os.fsync(fds[p.target])
        if p.delta is None or not self._is_right(p, verify):
          self._download(p, fds[p.target], resume)
          os.fsync(fds[p.target])
          (CACHE / "download").unlink(missing_ok=True)  # it's complete, there's nothing to continue
          if not self._is_right(p, verify):
            raise ValueError(f"{p.target.name} is wrong after writing it")
        before += p.size
    finally:
      for fd in fds.values():
        os.close(fd)

  def _download(self, p: Partition, fd: int, resume: dict | None) -> None:
    """The whole image. This works with any server, and continues where it was if the server can do that."""
    key = [str(p.target), p.offset, p.sha256]
    done, saved = resume["done"] if resume is not None and resume["key"] == key else 0, 0  # saves it again soon
    if p.delta is not None:
      self.download_size = self.downloaded + p.size
    self._count(done)
    for data in fetch(p.url, done) if done < p.size else ():
      if done + len(data) > p.size:
        raise ValueError("this isn't the image, it's too large")
      os.pwrite(fd, data, p.offset + done)
      os.posix_fadvise(fd, p.offset + done, len(data), os.POSIX_FADV_DONTNEED)  # starts writing it, so that fsync has less to wait for
      done += len(data)
      self._count(len(data))
      if done - saved >= 32 * EXTENT:
        os.fsync(fd)
        (CACHE / "download").write_text(json.dumps({"key": key, "done": (saved := done)}))
        os.sync()  # it's empty after losing power otherwise
    if done < p.size:
      raise ConnectionError("the download ended too early")


# *** deltas ***
#
# An image is cut into 4K blocks. A block is stored once and shared by all the images that have it, so an update is only
# the new ones. This can change in any release, with another number in "format".
#
#   <store>/packs/<sha256>   zstd frames, each with some blocks
#   <store>/images/<sha256>  the hash of every block, and what frame it's in
#
# Block hashes are short since they're most of a small update. They're only for finding blocks, the result is always
# checked with the image's sha256.

ENTRY = struct.Struct("<8sIB")  # hash, frame, index in the frame


def block_hashes(data: bytes | memoryview) -> list[bytes]:
  return [hashlib.sha256(data[i:i + BLOCK]).digest()[:8] for i in range(0, len(data), BLOCK)]


ZERO_BLOCK, = block_hashes(bytes(BLOCK))


class Image:
  def __init__(self, data: bytes):
    header, self.entries = zstandard.ZstdDecompressor().decompress(data).split(b"\n", 1)
    self.size, self.extents, self.frames = (json.loads(header)[k] for k in ("size", "extents", "frames"))  # frames are pack, offset, size

  def blocks(self, extent: int) -> Iterator[tuple[int, bytes, int, int]]:
    """offset in the image, hash, frame, index in the frame"""
    n = EXTENT // BLOCK * ENTRY.size
    for i, entry in enumerate(ENTRY.iter_unpack(self.entries[extent * n:(extent + 1) * n])):
      yield extent * EXTENT + i * BLOCK, *entry


def add_block(runs: list[tuple[int, int, int]], src: int, dst: int) -> None:
  """Blocks that are next to each other get written together. One by one takes a lot more CPU."""
  if runs and (runs[-1][0] + runs[-1][2], runs[-1][1] + runs[-1][2]) == (src, dst) and runs[-1][2] < EXTENT:
    runs[-1] = (*runs[-1][:2], runs[-1][2] + BLOCK)
  else:
    runs.append((src, dst, BLOCK))


class Delta:
  """Makes an image from what's already on the device, and a download of the rest."""
  FORMAT = 1

  def __init__(self, delta: dict, p: Partition, source: Path, source_offset: int, report: Callable[[int, int, int], None]):
    self.store, self.offset, self.source, self.source_offset = delta["store"], p.offset, source, source_offset
    if sha256(data := b"".join(fetch(f"{self.store}/images/{delta['image']}"))) != delta["image"]:
      raise ValueError("corrupt download")
    self.image = image = Image(data)
    if image.size != p.size:
      raise ValueError("this is for another image")
    self.copies: list[tuple[int, int, int]] = []  # offset in the source, offset in the image, size
    self.zeros: list[tuple[int, int, int]] = []
    self.downloads: dict[int, list[tuple[int, int, int]]] = defaultdict(list)  # frame: [(offset in the frame, offset in the image, size)]

    # reading and hashing is most of what an update costs. the other slot usually has almost all of it already,
    # so only look at the rest in the slot we're running, and only look for what moved where that's different too
    wrong = [i for i, data in read(p.target, p.offset, p.size, range(len(image.extents)), functools.partial(report, 0)) if sha256(data) != image.extents[i]]
    moved: dict[bytes, int] = {}
    rest = []
    for i, data in read(source, source_offset, p.size, wrong, functools.partial(report, 1)):
      if sha256(data) == image.extents[i]:
        self.copies.append((i * EXTENT, i * EXTENT, EXTENT))
      else:
        rest.append(i)
        moved.update((h, i * EXTENT + n * BLOCK) for n, h in enumerate(block_hashes(data)))
    for i in rest:
      for offset, h, frame, index in image.blocks(i):
        if h == ZERO_BLOCK:
          add_block(self.zeros, offset, offset)
        elif h in moved:
          add_block(self.copies, moved[h], offset)
        else:
          add_block(self.downloads[frame], index * BLOCK, offset)

    # get frames that are close to each other in one request
    self.requests: list[tuple[str, int, int, list[int]]] = []  # pack, offset, size, frames in it
    for frame in sorted(self.downloads, key=lambda i: image.frames[i]):
      pack, offset, size = image.frames[frame]
      if self.requests:
        last_pack, start, length, frames = self.requests[-1]
        if last_pack == pack and offset - (start + length) < 32 * 1024 and offset + size - start < 4 * EXTENT:
          self.requests[-1] = (pack, start, offset + size - start, [*frames, frame])
          continue
      self.requests.append((pack, offset, size, [frame]))
    self.download_size = sum(size for _, _, size, _ in self.requests)
    image.entries = b""  # only needed up to here, and it's 10 MB

  def apply(self, fd: int, progress: Progress, count: Callable[[int], None]) -> None:
    with open(self.source, "rb") as source:
      for n, (src, dst, size) in enumerate(self.copies):
        os.pwrite(fd, os.pread(source.fileno(), min(size, self.image.size - dst), self.source_offset + src), self.offset + dst)
        if n % 64 == 0:
          os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)  # starts writing it, so that fsync has less to wait for
        progress("copying", n + 1, len(self.copies))
    for _, dst, size in self.zeros:
      os.pwrite(fd, bytes(min(size, self.image.size - dst)), self.offset + dst)

    def download(pack: str, start: int, length: int, frames: list[int]) -> int:
      data = b"".join(fetch(f"{self.store}/packs/{pack}", start, start + length))
      for frame in frames:
        _, offset, compressed = self.image.frames[frame]
        blocks = zstandard.ZstdDecompressor().decompress(data[offset - start:offset - start + compressed])
        for src, dst, size in self.downloads[frame]:
          os.pwrite(fd, blocks[src:src + size], self.offset + dst)
      return length

    with ThreadPoolExecutor(4) as pool:
      try:
        for future in as_completed([pool.submit(download, *r) for r in self.requests]):
          count(future.result())
          os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
      finally:
        pool.shutdown(cancel_futures=True)


# *** source ***

# no prompts, nothing from the user's config, and old commits don't pile up
GIT_ENV = {"GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1", "GIT_LFS_SKIP_SMUDGE": "1"}
GIT = ("git", "-c", "safe.directory=*", "-c", "core.logAllRefUpdates=false", "-c", "gc.autoPackLimit=5", "-c", "gc.autoDetach=false",
       "-c", "gc.pruneExpire=now", "-c", "pack.threads=2", "-c", "pack.windowMemory=100m")


def git(*args: str, cwd: Path | str = "/") -> str:
  return subprocess.check_output([*GIT, *args], cwd=cwd, env=os.environ | GIT_ENV, stderr=subprocess.PIPE, encoding="utf8").strip()


def run(cmd: list[str], step: str, progress: Progress, cwd: Path | str = "/") -> None:
  """For what takes long. Its output has the progress."""
  progress(step, 0, 0)
  output: list[str] = []
  # build.sh stops when stdin closes, also if that's because we got killed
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
    raise RuntimeError(f"failed while {step}. {error}\n{''.join(output)}")


def needs_big_model() -> bool:
  """It's most of what a branch downloads, and only a chestnut can run it. A build with it stays like that, the chestnut could be unplugged now."""
  from openpilot.common.hardware.usb import get_usb_state, is_chestnut_usb_id
  installed_from = (read_json(Path(BASEDIR) / "build.json") or {}).get("installed_from", {})
  return "big_model" in installed_from or \
    any(is_chestnut_usb_id(d["vendorId"], d["productId"], include_bootloader=True) for d in get_usb_state())


def checkout(url: str, branch: str, commit: str, progress: Progress, big_model: bool = False) -> Path:
  """
  A normal checkout. This one stays in the cache, so that updating it is quick.
  """
  tree = CACHE / "source"
  try:
    update_checkout(tree, url, branch, commit, progress, big_model)
  except Exception as e:  # losing power can break it in many ways
    if subprocess.run([*GIT, "ls-remote", url, "HEAD"], cwd="/", env=os.environ | GIT_ENV, capture_output=True).returncode != 0:
      raise ConnectionError(str(e)) from e  # what's there already is fine
    print(f"starting over: {e}")
    subprocess.run(["sudo", "rm", "-rf", str(tree)], check=True)
    update_checkout(tree, url, branch, commit, progress, big_model)
  return tree


def update_checkout(tree: Path, url: str, branch: str, commit: str, progress: Progress, big_model: bool) -> None:
  git("init", "-q", str(tree))
  run([*GIT, "fetch", "--progress", "--depth=1", "--no-tags", url, commit], "downloading", progress, tree)
  git("checkout", "-q", "--force", "-B", branch, commit, cwd=tree)
  git("clean", "-ffdxq", cwd=tree)
  for key, value in {"remote.origin.url": url, "remote.origin.fetch": "+refs/heads/*:refs/remotes/origin/*",
                     f"branch.{branch}.remote": "origin", f"branch.{branch}.merge": f"refs/heads/{branch}"}.items():
    git("config", key, value, cwd=tree)
  git("update-ref", f"refs/remotes/origin/{branch}", commit, cwd=tree)
  git("submodule", "sync", "-q", cwd=tree)
  run([*GIT, "submodule", "update", "--progress", "--init", "--force", "--depth=1"], "downloading submodules", progress, tree)
  if (tree / "lfs.py").exists():
    exclude = [] if big_model else ["--exclude", "openpilot/selfdrive/modeld/models/big_*"]
    run(["env", f"OPENPILOT_LFS_STORE={CACHE / 'lfs'}", "./lfs.py", "pull", *exclude], "downloading files", progress, tree)


def source_info(tree: Path, url: str) -> dict:
  return {"openpilot": {
    "version": (tree / "openpilot/common/version.h").read_text().split('"')[1],
    "release_notes": (tree / "RELEASES.md").read_text().split("\n\n", 1)[0],
    "git_branch": git("branch", "--show-current", cwd=tree),
    "git_commit": git("rev-parse", "HEAD", cwd=tree),
    "git_origin": url,
    "git_commit_date": git("show", "--no-patch", "--format=%ct %ci", cwd=tree),
    "build_style": "release" if os.getenv("RELEASE") else "branch",
  }}


def build(system: Path, tree: Path, progress: Progress) -> None:
  """Puts openpilot after AGNOS. This runs the new version's script."""
  options = [f"{k}={os.environ[k]}" for k in ("RELEASE", "APP_IMAGE", "JOBS", "CERT", "PANDA_DEBUG_BUILD") if k in os.environ]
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
    return True  # it never worked here


def channel_manifest(channel: str, backup: bool = True) -> dict:
  """The API can give every device a different one, like for a rollout."""
  dongle_id, errors = "", []
  with contextlib.suppress(OSError):
    dongle_id = Path("/data/params/d/DongleId").read_text()
  for i, endpoint in enumerate(ENDPOINTS if backup else ENDPOINTS[:1]):
    url = endpoint.format(channel=channel, device=get_device_type(), dongle_id=dongle_id)
    try:
      manifest = json.loads(b"".join(fetch(url, attempts=3)))
      if manifest["build"]["openpilot"]:
        if i == 0:
          CACHE.mkdir(parents=True, exist_ok=True)
          (CACHE / "api_worked").touch()
        return manifest
    except (OSError, ValueError, KeyError, TypeError) as e:  # it could be any page
      errors.append(f"{urlparse(url).netloc}: {e!r}")
  raise ConnectionError(f"can't get {channel}. {', '.join(errors)}")


@dataclass(frozen=True)
class Latest:
  installed_from: dict  # what's in the build.json of a build that's up to date
  manifest: dict | None = None  # for a channel


@dataclass(frozen=True)
class Target:
  url: str
  branch: str

  @staticmethod
  def parse(text: str) -> "Target":
    """nightly, user/branch, a GitHub or installer.comma.ai link to a branch, or https://any.host/repo.git#branch"""
    text = text.strip()
    if m := re.fullmatch(r"([^#]+)#([\w./-]+)", text):
      return Target(m[1] if "://" in m[1] else f"https://{m[1]}", m[2])
    parsed = urlparse(text if "://" in text else f"//{text}")
    path = parsed.path.strip("/")
    if parsed.netloc in ("github.com", "www.github.com"):
      if m := re.fullmatch(r"([\w-]+)/([\w.-]+?)(?:\.git)?/tree/([\w./-]+)", path):
        return Target(f"https://github.com/{m[1]}/{m[2]}.git", m[3])
    elif parsed.netloc == "openpilot.comma.ai" and not path:
      return Target.parse(DEFAULT_BRANCH)
    else:
      name = path if parsed.netloc == "installer.comma.ai" else text
      if m := re.fullmatch(r"([\w-]+)/([\w./-]+)", name):
        return Target(f"https://github.com/{m[1]}/openpilot.git", m[2])
      if (channel := find_channel(name)) is not None:
        return Target(COMMA, channel.name)
      if re.fullmatch(r"[\w-]+", name):
        return Target(COMMA, name)
    raise ValueError(f"not a branch: {text}")

  @staticmethod
  def is_valid(text: str) -> bool:
    with contextlib.suppress(ValueError):
      return bool(Target.parse(text))
    return False

  @staticmethod
  def of(tree: Path, new: dict | None = None) -> "Target":
    """Where this openpilot came from, or the one that's going to replace it."""
    if (info := new or read_json(tree / "build.json")) is not None:
      return Target(info["installed_from"]["url"], info["installed_from"]["branch"])
    url = re.sub(r"^git@([^:]+):", r"https://\1/", git("remote", "get-url", "origin", cwd=tree))
    return Target(url, git("branch", "--show-current", cwd=tree))

  def __str__(self) -> str:
    """What people see, and can type to get here again."""
    if self.url == COMMA and re.fullmatch(r"[\w-]+", self.branch):  # with a / it would be someone's fork
      return shown_name(self.branch)
    if m := re.fullmatch(r"https://github\.com/([\w-]+)/openpilot\.git", self.url):
      return f"{m[1]}/{self.branch}"
    return f"{self.url}#{self.branch}"

  def latest(self, backup: bool = True) -> Latest:
    if self.url == COMMA and find_channel(self.branch) is not None:
      manifest = channel_manifest(self.branch, backup)
      return Latest({"url": self.url, "branch": self.branch, "commit": manifest["build"]["openpilot"]["git_commit"],
                     "manifest": sha256(json.dumps(manifest, sort_keys=True).encode())}, manifest)
    try:
      out = git("ls-remote", "--heads", self.url, f"refs/heads/{self.branch}")
    except subprocess.CalledProcessError as e:
      # it's also this for a repo that's gone, but then we're online
      raise (ConnectionError if "unable to access" in e.stderr else ValueError)(f"can't reach {self.url}") from e
    if not out:
      raise ValueError(f"no branch named {self}")
    # with the big model it's another build, so plugging in a chestnut is an update
    return Latest({"url": self.url, "branch": self.branch, "commit": out.split()[0]} | ({"big_model": True} if needs_big_model() else {}))


@contextlib.contextmanager
def locked() -> Generator[None]:
  with open(LOCK, "a") as lock:
    try:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
      raise RuntimeError("another update is running") from e
    CACHE.mkdir(parents=True, exist_ok=True)
    yield


def install(target: Target, progress: Progress, latest: Latest | None = None, tree: Path | None = None) -> dict:
  """The whole update. Returns the build, which starts on the next boot. With a tree, it's for that and not what's in the branch."""
  with locked():
    if tree is not None:
      latest = Latest({"url": target.url, "branch": target.branch, "commit": "local"})  # so that the branch is always an update
    latest = latest or target.latest()
    manifest = latest.manifest
    if manifest is None:
      tree = tree or checkout(**latest.installed_from, progress=progress)
      manifest = read_json(tree / UPDATED / "os.json")
      if manifest is None or not (tree / UPDATED / "build.sh").exists():
        raise ValueError(f"{target} is too old to install")
      info = source_info(tree, target.url)
    else:
      info = manifest["build"]
    info |= {"channel": target.branch, "installed_from": latest.installed_from}

    current, other = current_slot(), other_slot()
    installer = Installer(manifest, lambda name: partition(name, current), lambda name: partition(name, other), progress)
    unstage()
    installer.install()
    system = partition("system", other)
    if tree is not None:
      build(system, tree, progress)
    label(system, info)
    os.sync()
    boot_from(other)
    (CACHE / "staged.json").write_text(json.dumps({"slot": other, "boot": BOOT_ID.read_text(), "build": info}))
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
  install(Target.of(tree), progress, tree=tree if tree == CHECKOUT else None)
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
        f.write(bytes(EXTENT))  # it doesn't mount without this. the rest makes the next install a small download
        os.fsync(f.fileno())
  subprocess.run(["sudo", "umount", str(USERDATA)], check=False)
  subprocess.run(["sudo", "mkfs.ext4", "-qF", str(USERDATA)], check=True)


# *** the process that manager runs while offroad ***

# don't allow engaging after this many hours and routes without a connection, and warn before that
HOURS_MAX, ROUTES_MAX = 27, 84
HOURS_PROMPT, ROUTES_PROMPT = 23, 80
METERED_INTERVAL = datetime.timedelta(days=3)


class Updater:
  def __init__(self) -> None:
    from openpilot.common.params import Params
    self.params = Params()
    self.failed_count = 0
    self.last_progress = 0.
    tree = Path(BASEDIR)
    self.current: dict[str, Any] = read_json(tree / "build.json") or source_info(tree, Target.of(tree).url) | {"channel": Target.of(tree).branch}

  def put(self, **params: Any) -> None:
    for k, v in params.items():
      self.params.put(k, v, block=True)

  def progress(self, step: str, done: int, total: int) -> None:
    if (t := time.monotonic()) - self.last_progress > 0.5 or done == total:
      self.last_progress = t
      self.put(UpdaterState=f"{step} {done * 100 // total}%" if total else f"{step}...")

  def write_params(self) -> None:
    from openpilot.common.markdown import parse_markdown
    for name, info in {"Current": self.current, "New": staged()}.items():
      if info:
        op = info["openpilot"]
        date = datetime.datetime.fromtimestamp(int(op.get("git_commit_date", "0").split()[0])).strftime("%b %d")
        self.put(**{f"Updater{name}Description": f"{op.get('version')} / {shown_name(info['channel'])} / {op['git_commit'][:7]} / {date}",  # split by the UI
                    f"Updater{name}ReleaseNotes": parse_markdown(op.get("release_notes", "")).encode()})
    self.put(UpdateAvailable=staged() is not None, UpdaterAvailableBranches=",".join(c.shown for c in CHANNELS), UpdateFailedCount=self.failed_count)

  def update(self, fetch_requested: bool, check_requested: bool) -> None:
    """One check for an update. Installs it if there is one."""
    if CHECKOUT.exists():  # paused
      self.put(UpdaterFetchAvailable=False)
      return
    self.put(UpdaterState="checking...")
    target = Target.parse(self.params.get("UpdaterTargetBranch"))
    if (new := staged()) is not None and Target.of(Path(BASEDIR), new) != target:
      unstage()  # they switched to another branch after it was installed
    latest = target.latest(backup=api_is_gone())
    available = latest.installed_from != (staged() or self.current).get("installed_from")
    self.put(UpdaterFetchAvailable=available)

    last = self.params.get("UpdaterLastFetchTime")
    wait_for_wifi = self.params.get_bool("NetworkMetered") and last is not None and self.now() - last < METERED_INTERVAL
    tried = read_json(CACHE / "staged.json")  # we're not running this, so if it's from another boot it didn't work
    didnt_work = tried is not None and tried["build"]["installed_from"] == latest.installed_from
    if available and (fetch_requested or not (check_requested or wait_for_wifi or didnt_work)):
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

    fetch, check = signal.SIGHUP, signal.SIGUSR1  # the UI sends these. they wait until we ask for them
    signal.pthread_sigmask(signal.SIG_BLOCK, (fetch, check))
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # stopping halfway is fine

    if not self.params.get("InstallDate"):
      self.put(InstallDate=self.now())
    if not self.params.get("UpdaterTargetBranch"):
      self.put(UpdaterTargetBranch=str(Target.of(Path(BASEDIR), staged())))
    self.put(UpdaterState="idle")
    self.write_params()

    minutes = 1  # let the device settle, and get the time
    while True:
      requested = info.si_signo if (info := signal.sigtimedwait((fetch, check), minutes * 60)) is not None else None
      if not system_time_valid():
        continue
      error, minutes = None, 90
      try:
        self.update(requested == fetch, requested == check)
        self.failed_count = 0
      except Exception as e:
        cloudlog.exception("update failed")
        error = e
        # trying a build again is a lot of work, and will probably fail again. being offline isn't a reason to wait longer
        self.failed_count = 1 if isinstance(e, ConnectionError) else self.failed_count + 1
        minutes = min(5 * 2 ** (self.failed_count - 1), 90)
      self.write_params()
      self.update_alerts(error)
      self.put(UpdaterState="idle")  # the UI looks at the rest once it's this


def main() -> None:
  updater = Updater()
  if not updater.params.get_bool("DisableUpdates"):
    updater.run()


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("cmd", choices=["install", "checkout", "leave"])
  parser.add_argument("branch", nargs="?", default=DEFAULT_BRANCH)

  def show(step: str, done: int, total: int) -> None:
    size = f" of {total / 1e6:.1f} MB" if step == "downloading" and total > 100 else ""
    print(f"\r\033[K{step} {done * 100 // total}%{size}" if total else f"\r\033[K{step}...", end="", flush=True)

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
    print(f"\r\033[K{new['openpilot']['version']} ({shown_name(new['channel'])}) is ready, reboot to start it")
    if CHECKOUT.exists():
      print(f"{CHECKOUT} still runs instead of it, until you do: op setup undo")
