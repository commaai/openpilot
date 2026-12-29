#!/usr/bin/env python3
"""
Makes a release: an image with AGNOS and openpilot, and the manifest that devices find it with.

  # build it, the same way a device does when it installs a source branch
  release_image.py build system.img https://github.com/commaai/openpilot.git zerotentwo

  # add it to the store. only the blocks that aren't in the parents are new
  release_image.py publish system.img OUT --url https://... --parent old_manifest.jwt

  # release it, by signing the manifest for the branches that get it. The public half of the key is in updated.py.
  # going back to an old release, or making staging the release, is only this
  MANIFEST_KEY=... release_image.py sign OUT/manifest.json manifest.jwt release-mici release-tizi

OUT/store has the files to upload. AGNOS is published the same way, with --agnos VERSION instead of a build. Its manifest is os.json.
"""
import argparse
import functools
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jwt
import zstandard
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from openpilot.system.updated import updated
from openpilot.system.updated.updated import BLOCK, ENTRY, EXTENT, PARTITIONS, ZERO_BLOCK, Image, Installer, block_hashes, fetch, sha256

FRAME = 64  # blocks


def show(step: str, done: int, total: int) -> None:
  print(f"\r\033[K{step} {done * 100 // total}%" if total else f"\r\033[K{step}...", end="", flush=True)


def build(system: Path, url: str, branch: str, commit: str | None) -> dict:
  os.environ["RELEASE"] = "1"
  if not os.getenv("CERT") and not os.getenv("PANDA_DEBUG_BUILD"):
    raise ValueError("set CERT to the panda release key, or PANDA_DEBUG_BUILD=1")
  updated.CACHE.mkdir(parents=True, exist_ok=True)
  tree = updated.checkout(url, branch, commit or updated.Target(url, branch).latest().installed_from["commit"], show)
  manifest = json.loads((tree / updated.UPDATED / "os.json").read_text())
  images = {p["name"]: system.with_name(f"{p['name']}.img") for p in manifest["partitions"]} | {"system": system}
  for p in manifest["partitions"]:
    with open(images[p["name"]], "wb") as f:
      f.truncate(p["size"])
  Installer(manifest, lambda name: Path("/dev/null"), lambda name: images[name], show).install()
  updated.build(system, tree, show)
  return updated.source_info(tree, url)


def publish(store: Path, url: str, info: dict, images: dict[str, Path], parents: list[dict], level: int = 19) -> dict:
  """Returns the manifest. The store is a folder, which gets the files that are new."""
  for kind in ("packs", "images"):
    (store / kind).mkdir(parents=True, exist_ok=True)

  known: dict[bytes, tuple[str, int, int, int]] = {ZERO_BLOCK: ("", 0, 0, 0)}  # pack, offset, size, index in the frame
  for parent in parents:
    for p in parent["partitions"]:
      image = Image(fetch(f"{parent['store']}/images/{p['image']}"))
      for i in range(len(image.extents)):
        for _, h, frame, index in image.blocks(i):
          known.setdefault(h, (*image.frames[frame], index))

  partitions = []
  for name, path in images.items():
    # put the new blocks in a pack
    extents: list[str] = []
    blocks: list[bytes] = []
    new: dict[bytes, int] = {}
    with open(path, "rb") as f:
      while extent := f.read(EXTENT):
        for n, h in enumerate(block_hashes(extent)):
          blocks.append(h)
          if h not in known and h not in new:
            new[h] = len(extents) * EXTENT + n * BLOCK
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
    partitions.append({"name": name, "size": path.stat().st_size, "image": sha256(data)})
    print(f"{name}: {offset / 1e6:.1f} MB of new blocks, {len(data) / 1e6:.1f} MB to list them all, " +
          f"{sum(size for _, _, size in frames) / 1e6:.1f} MB for a fresh install", flush=True)
  return {"format": 1, "store": url, "build": info, "partitions": partitions}


def sign(manifest: dict, branches: list[str], key: Ed25519PrivateKey) -> str:
  return jwt.encode(manifest | {"aud": branches, "iat": int(time.time())}, key, algorithm="EdDSA")  # noqa: TID251


def read_manifest(path: Path) -> dict:
  if path.suffix == ".jwt":
    return jwt.decode(path.read_text(), options={"verify_signature": False})
  return json.loads(path.read_text())


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = parser.add_subparsers(dest="cmd", required=True)
  cmd = sub.add_parser("build")
  cmd.add_argument("image", type=Path)
  cmd.add_argument("source", help="git url")
  cmd.add_argument("branch")
  cmd.add_argument("commit", nargs="?")
  cmd = sub.add_parser("publish")
  cmd.add_argument("image", type=Path)
  cmd.add_argument("out", type=Path)
  cmd.add_argument("--url", required=True, help="where OUT/store is served from")
  cmd.add_argument("--agnos", help="this is just AGNOS, and not a release")
  cmd.add_argument("--parent", type=Path, action="append", default=[], help="manifest to reuse blocks from")
  cmd.add_argument("--level", type=int, default=19)
  cmd = sub.add_parser("sign")
  cmd.add_argument("manifest", type=Path)
  cmd.add_argument("out", type=Path)
  cmd.add_argument("branches", nargs="+")
  args = parser.parse_args()

  if args.cmd == "sign":
    key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(os.environ["MANIFEST_KEY"]))
    args.out.write_text(sign(read_manifest(args.manifest), args.branches, key))
  elif args.cmd == "build":
    args.image.with_suffix(".json").write_text(json.dumps(build(args.image, args.source, args.branch, args.commit), indent=2) + "\n")
  else:
    info = {"agnos": args.agnos} if args.agnos else json.loads(args.image.with_suffix(".json").read_text())
    images = {name: args.image.with_name(f"{name}.img") for name in PARTITIONS if name != "system"}
    images = {name: path for name, path in images.items() if path.exists()} | {"system": args.image}
    manifest = publish(args.out / "store", args.url, info, images, [read_manifest(p) for p in args.parent], args.level)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
