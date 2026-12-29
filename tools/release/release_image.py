#!/usr/bin/env python3
"""
Makes a release: an image with openpilot, and the manifest that devices find it with. AGNOS is in there too, but that's
the same one that os.json has.

  # build it, the same way a device does when it installs a source branch
  release_image.py build app.img https://github.com/commaai/openpilot.git zerotentwo

  # add it to the store
  release_image.py publish app.img OUT --url https://...

  # AGNOS is published the same way, with every image in the folder. Its manifest is os.json
  release_image.py publish system.img OUT --url https://... --agnos VERSION --parent old_os.json

OUT/store has the files to upload: the whole images, and deltas. And OUT/manifest.json is what devices look for.

Devices only download what's different from the same place in the image they have. So both have to be made from the last
one, with --parent. It always works without that, but then everything moves, and it's a large update for everyone.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import zstandard

from openpilot.system.updated import updated
from openpilot.system.updated.updated import CHUNK, DELTA_FORMAT, Image, chunk_hash, openpilot_offset, write_images

APP_SIZE = 4 * 1024**3  # while building, there's no free space in the release


def show(step: str, done: int, total: int) -> None:
  print(f"\r\033[K{step} {done * 100 // total}%" if total else f"\r\033[K{step}...", end="", flush=True)


def download(manifest: dict | None, name: str, path: Path) -> bool:
  """An image that was published before."""
  p = next((p for p in (manifest or {"partitions": []})["partitions"] if p["name"] == name), None)
  path.unlink(missing_ok=True)  # the build made the last one as root
  if p is None:
    return False
  with open(path, "wb") as f:
    f.truncate(p["size"])
  write_images([Image(p["url"], p["size"], p["sha256"], p.get("delta"), path, 0, path, 0)], show)
  return True


@updated.locked()  # the checkout is the same one that updates use
def build(app: Path, url: str, branch: str, commit: str | None, parent: dict | None = None) -> dict:
  """Returns the manifest, without the app."""
  os.environ["RELEASE"] = "1"
  if not os.getenv("CERT") and not os.getenv("PANDA_DEBUG_BUILD"):
    raise ValueError("set CERT to the panda release key, or PANDA_DEBUG_BUILD=1")
  tree = updated.checkout(url, branch, commit or updated.Target(url, branch).latest()[0]["commit"], show,
                          big_model=bool(os.getenv("INCLUDE_BIG_MODEL")))
  manifest = json.loads((tree / updated.UPDATED / "os.json").read_text())
  system = app.with_name("system.img")
  if not download(manifest, "system", system):
    raise ValueError("there's no AGNOS in os.json")
  download(parent, "app", Path(f"{app}.new"))  # build.sh puts the new files in this
  app.unlink(missing_ok=True)
  with open(app, "wb") as f:
    f.truncate(APP_SIZE)
  os.environ["APP_IMAGE"] = str(app.resolve())
  updated.build(system, tree, show)
  return manifest | {"build": updated.build_info(tree)}


def put_in_last(image: Path, last: Path) -> None:
  """Moves AGNOS's files to its last image, like build.sh does for openpilot."""
  script = """set -e
    tune2fs -O ^has_journal "$1"
    mkdir -p /tmp/new /tmp/last
    mount -o ro,noload,loop "$0" /tmp/new
    mount -o noatime,loop "$1" /tmp/last
    rsync -aHAX --checksum --inplace --no-whole-file --delete-before --exclude=/lost+found /tmp/new/ /tmp/last"""
  subprocess.run(["sudo", "unshare", "--mount", "sh", "-c", script, str(image), str(last)], check=True)
  subprocess.run(["e2fsck", "-fn", str(last)], check=True)
  os.replace(last, image)


def publish(store: Path, url: str, info: dict, images: dict[str, Path], level: int = 19, agnos: dict | None = None) -> dict:
  """Returns the manifest. The store is a folder, which gets the files. With agnos, the image is an app for it."""
  store.mkdir(parents=True, exist_ok=True)

  def compress(data: bytes) -> bytes:
    return zstandard.ZstdCompressor(level=level).compress(data)

  partitions: list[dict] = []
  where = {}
  if agnos is not None:
    partitions = list(agnos["partitions"])
    where = {"partition": "system", "offset": next(p["size"] for p in partitions if p["name"] == "system")}
  for name, path in images.items():
    size = path.stat().st_size
    with open(path, "rb") as f:
      sha256 = hashlib.file_digest(f, "sha256").hexdigest()

      def make_chunk(offset: int, fd: int = f.fileno()) -> tuple[str, bytes]:
        data = os.pread(fd, CHUNK, offset)
        return chunk_hash(data), compress(data)
      with ThreadPoolExecutor(os.cpu_count()) as pool:
        chunks = list(pool.map(make_chunk, range(0, size, CHUNK)))
    index = compress(json.dumps([(h, len(data)) for h, data in chunks]).encode())
    delta = store / f"{sha256}.delta"
    with open(delta, "wb") as f:
      f.writelines([index, *(data for _, data in chunks)])
    shutil.copyfile(path, store / f"{sha256}.img")
    partitions.append({"name": name, **where, "url": f"{url}/{sha256}.img", "size": size, "sha256": sha256,
                       "delta": {"format": DELTA_FORMAT, "url": f"{url}/{sha256}.delta", "index": len(index)}})
    print(f"{name}: {size / 1e6:.1f} MB, {delta.stat().st_size / 1e6:.1f} MB compressed, {len(index) / 1e6:.2f} MB of that is the index", flush=True)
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
  cmd.add_argument("--parent", type=Path, help="with --agnos, os.json of the last one")
  cmd.add_argument("--level", type=int, default=19)
  args = parser.parse_args()

  parent = json.loads(args.parent.read_text()) if args.parent else None
  if args.cmd == "build":
    args.image.with_suffix(".json").write_text(json.dumps(build(args.image, args.source, args.branch, args.commit, parent), indent=2) + "\n")
  else:
    if args.agnos:
      if openpilot_offset(args.image) != args.image.stat().st_size:
        raise ValueError("the filesystem isn't as large as the image, and its size says where openpilot starts")
      last = args.image.with_suffix(".last")  # not an .img, those all get published
      if download(parent, "system", last) and last.stat().st_size == args.image.stat().st_size:
        put_in_last(args.image, last)
      agnos, info = None, {"agnos": args.agnos}
      images = {path.stem: path for path in sorted(args.image.parent.glob("*.img"))}
    else:
      agnos = json.loads(args.image.with_suffix(".json").read_text())
      info, images = agnos["build"], {"app": args.image}
    manifest = publish(args.out / "store", args.url, info, images, args.level, agnos)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
