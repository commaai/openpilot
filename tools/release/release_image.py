#!/usr/bin/env python3
"""
Makes a release: an image with openpilot, and the manifest that devices find it with. AGNOS is in there too, but that's
the same one that os.json has.

  # build it, the same way a device does when it installs a source branch
  release_image.py build app.img https://github.com/commaai/openpilot.git zerotentwo

  # add it to the store. for AGNOS, that's every image in the folder. only the blocks that aren't in the parents are new
  release_image.py publish app.img OUT --url https://... --parent old_manifest.json

OUT/store has the files to upload: the whole image, and what's needed for deltas. And OUT/manifest.json is what devices look for.
AGNOS is published the same way, with --agnos VERSION instead of a build. Its manifest is os.json.
"""
import argparse
import functools
import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import zstandard

from openpilot.system.updated import updated
from openpilot.system.updated.updated import BLOCK, ENTRY, EXTENT, ZERO_BLOCK, Delta, Image, Installer, block_hashes, fetch, openpilot_offset, sha256

APP_SIZE = 4 * 1024**3  # while building, there's no free space in the release
FRAME = 64  # blocks


def show(step: str, done: int, total: int) -> None:
  print(f"\r\033[K{step} {done * 100 // total}%" if total else f"\r\033[K{step}...", end="", flush=True)


def build(app: Path, url: str, branch: str, commit: str | None, parent: dict | None = None) -> dict:
  """Returns the manifest, without the app."""
  os.environ["RELEASE"] = "1"
  if not os.getenv("CERT") and not os.getenv("PANDA_DEBUG_BUILD"):
    raise ValueError("set CERT to the panda release key, or PANDA_DEBUG_BUILD=1")
  updated.CACHE.mkdir(parents=True, exist_ok=True)
  tree = updated.checkout(url, branch, commit or updated.Target(url, branch).latest().installed_from["commit"], show,
                          big_model=bool(os.getenv("INCLUDE_BIG_MODEL")))
  manifest = json.loads((tree / updated.UPDATED / "os.json").read_text())
  agnos, = (p for p in manifest["partitions"] if p["name"] == "system")
  # build.sh puts the new files in the last release
  last = [p | {"partition": "last", "offset": 0} for p in (parent or {"partitions": []})["partitions"] if p["name"] == "app"]
  system, new = app.with_name("system.img"), Path(f"{app}.new")
  for path, size in ((system, agnos["size"]), (app, APP_SIZE), (new, sum(p["size"] for p in last))):
    path.unlink(missing_ok=True)  # the build made the last one as root
    with open(path, "wb") as f:
      f.truncate(size)
  files = {"system": system, "last": new}
  Installer(manifest | {"partitions": [agnos, *last]}, files.__getitem__, files.__getitem__, show).install()
  os.environ["APP_IMAGE"] = str(app.resolve())
  updated.build(system, tree, show)
  return manifest | {"build": updated.source_info(tree, url)}


def publish(store: Path, url: str, info: dict, images: dict[str, Path], parents: list[dict], level: int = 19, agnos: dict | None = None) -> dict:
  """Returns the manifest. The store is a folder, which gets the files that are new. With agnos, the image is an app for it."""
  for kind in ("raw", "packs", "images"):
    (store / kind).mkdir(parents=True, exist_ok=True)

  known: dict[bytes, tuple[str, int, int, int]] = {ZERO_BLOCK: ("", 0, 0, 0)}  # pack, offset, size, index in the frame
  for parent in parents:
    for p in parent["partitions"]:
      if (delta := p.get("delta", {})).get("format") != Delta.FORMAT or delta["store"] != url:
        continue
      image = Image(b"".join(fetch(f"{url}/images/{delta['image']}")))
      for i in range(len(image.extents)):
        for _, h, frame, index in image.blocks(i):
          known.setdefault(h, (*image.frames[frame], index))

  partitions: list[dict] = []
  where = {}
  if agnos is not None:
    partitions = list(agnos["partitions"])
    where = {"partition": "system", "offset": next(p["size"] for p in partitions if p["name"] == "system")}
  for name, path in images.items():
    # put the new blocks in a pack
    extents: list[str] = []
    blocks: list[bytes] = []
    new: dict[bytes, int] = {}
    whole = hashlib.sha256()
    with open(path, "rb") as f:
      while extent := f.read(EXTENT):
        for n, h in enumerate(block_hashes(extent)):
          blocks.append(h)
          if h not in known and h not in new:
            new[h] = len(extents) * EXTENT + n * BLOCK
        whole.update(extent)
        extents.append(sha256(extent))
      new_blocks = list(new.items())
      new_frames = [new_blocks[i:i + FRAME] for i in range(0, len(new_blocks), FRAME)]

      def compress(fd: int, frame: list[tuple[bytes, int]]) -> bytes:
        return zstandard.ZstdCompressor(level=level).compress(b"".join(os.pread(fd, BLOCK, offset) for _, offset in frame))
      with ThreadPoolExecutor(int(os.getenv("JOBS", os.cpu_count() or 1))) as pool:
        compressed = list(pool.map(functools.partial(compress, f.fileno()), new_frames))
    pack, offset = sha256(b"".join(compressed)), 0
    if new:
      (store / "packs" / pack).write_bytes(b"".join(compressed))
    for new_frame, data in zip(new_frames, compressed, strict=True):
      known |= {h: (pack, offset, len(data), i) for i, (h, _) in enumerate(new_frame)}
      offset += len(data)

    # and say where all of them are
    frames: dict[tuple[str, int, int], int] = {}
    entries = b"".join(ENTRY.pack(h, frames.setdefault(known[h][:3], len(frames)), known[h][3]) for h in blocks)
    header = json.dumps({"size": path.stat().st_size, "extents": extents, "frames": list(frames)}).encode()
    data = zstandard.ZstdCompressor(level=level).compress(header + b"\n" + entries)
    (store / "images" / sha256(data)).write_bytes(data)
    raw = f"raw/{whole.hexdigest()}"
    shutil.copyfile(path, store / raw)
    partitions.append({"name": name, **where, "url": f"{url}/{raw}", "size": path.stat().st_size, "sha256": whole.hexdigest(),
                       "delta": {"format": Delta.FORMAT, "store": url, "image": sha256(data)}})
    print(f"{name}: {offset / 1e6:.1f} MB of new blocks, {len(data) / 1e6:.1f} MB to list them all, " +
          f"{sum(size for _, _, size in frames) / 1e6:.1f} MB for a fresh install, {path.stat().st_size / 1e6:.1f} MB without deltas", flush=True)
  return {"format": 1, "build": info, "partitions": partitions}


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = parser.add_subparsers(dest="cmd", required=True)
  cmd = sub.add_parser("build")
  cmd.add_argument("image", type=Path)
  cmd.add_argument("source", help="git url")
  cmd.add_argument("branch")
  cmd.add_argument("commit", nargs="?")
  cmd.add_argument("--parent", type=Path, help="manifest of the last release. what didn't change stays where it is in the image")
  cmd = sub.add_parser("publish")
  cmd.add_argument("image", type=Path)
  cmd.add_argument("out", type=Path)
  cmd.add_argument("--url", required=True, help="where OUT/store is served from")
  cmd.add_argument("--agnos", help="this is just AGNOS, and not a release")
  cmd.add_argument("--parent", type=Path, action="append", default=[], help="manifest to reuse blocks from")
  cmd.add_argument("--level", type=int, default=19)
  args = parser.parse_args()

  if args.cmd == "build":
    parent = json.loads(args.parent.read_text()) if args.parent else None
    args.image.with_suffix(".json").write_text(json.dumps(build(args.image, args.source, args.branch, args.commit, parent), indent=2) + "\n")
  else:
    if args.agnos:
      if openpilot_offset(args.image) != args.image.stat().st_size:
        raise ValueError("the filesystem isn't as large as the image, and its size says where openpilot starts")
      agnos, info = None, {"agnos": args.agnos}
      images = {path.stem: path for path in sorted(args.image.parent.glob("*.img"))}
    else:
      agnos = json.loads(args.image.with_suffix(".json").read_text())
      info, images = agnos["build"], {"app": args.image}
    manifest = publish(args.out / "store", args.url, info, images, [json.loads(p.read_text()) for p in args.parent], args.level, agnos)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
