#!/usr/bin/env python3
"""
Follows a device through its updates. The partitions, git remotes, downloads and mounts are all real.
What's not is the bootloader, and that the source branches here don't take long to build.
"""
import contextlib
import http.server
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from openpilot.common.params import Params
from openpilot.common.prefix import OpenpilotPrefix
from openpilot.system.updated import updated
from openpilot.system.updated.updated import COMMA, Target, Updater, git, install, partition, staged
from tools.release import update_api
from tools.release.release_image import publish, put_in_last

MB = 1024 * 1024
SLOT_SIZE = 48 * MB
AGNOS_SIZE = 16 * MB
APP_SIZE = 24 * MB
OPENPILOT = {"version": "1.0", "release_notes": "Better", "git_commit": "0" * 40, "git_branch": "master", "git_origin": COMMA, "git_commit_date": "1 1",
             "build_style": "release"}

ABCTL = """#!/bin/sh
cd "$(dirname "$(readlink -f "$0")")"
case "$1" in
  --boot_slot) echo "_$(cat booted)" ;;
  --set_active) echo "$2" | tr 01 ab > active; rm -f unbootable; echo "slot $2 as boot lun" ;;
  --set_unbootable) echo "$2" | tr 01 ab > unbootable ;;
esac
"""

# has the same arguments as the real one
BUILD = """#!/bin/sh
set -e
[ "$1" != can_build ] || exec grep -q for-this-agnos "$(dirname "$0")/os.json"
[ "$1" != submodules ] && [ "$1" != files ] || exit 0
[ "$1" = slot ] || exec touch "$(dirname "$0")/../../../.git/built_here"
offset=$(dumpe2fs -h "$2" 2>/dev/null | awk '/^Block count:/ {n=$3} /^Block size:/ {printf "%d", n*$3}')
mkfs.ext4 -qF -b4096 -E "nodiscard,offset=$offset" "$2" 5000
mkdir -p "$4/slot"
mount -o "loop,offset=$offset" "$2" "$4/slot"
echo "progress: 50"
cp -a "$(git -c safe.directory='*' -C "$(dirname "$0")" rev-parse --show-toplevel)/." "$4/slot"
echo built > "$4/slot/output"
umount "$4/slot"
"""


class Store(http.server.SimpleHTTPRequestHandler):
  """Like the real one, with range requests. It can have some problems."""
  sent = 0  # for deltas
  sent_raw = 0
  ranges = True
  drop_every = 0
  drop_after = 0  # bytes
  redirect = False
  corrupt = ""
  requests = 0

  def log_message(self, format, *args):  # noqa: A002
    pass

  def do_GET(self):
    self.get()

  def get(self):
    Store.requests += 1
    if Store.redirect and "?" not in self.path:
      self.send_response(302)
      self.send_header("Location", f"{self.path}?here")
      return self.end_headers()
    path = Path(self.translate_path(self.path))
    if not path.is_file():
      return self.send_error(404)
    m = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", "") if Store.ranges else "")
    with open(path, "rb") as f:  # install_release.py uses this with real images
      start = f.seek(int(m[1])) if m else 0
      data = f.read(int(m[2]) + 1 - start if m and m[2] else -1)
    if Store.corrupt and re.search(Store.corrupt, self.path):
      data = bytes(b ^ 1 for b in data)
    self.send_response(206 if m else 200)
    self.send_header("Content-Length", str(len(data)))
    self.end_headers()
    if Store.drop_every and Store.requests % Store.drop_every == 0:
      data = data[:len(data) // 2]
    data = data[:Store.drop_after or len(data)]
    self.wfile.write(data)
    Store.sent += len(data) if ".delta" in self.path else 0
    Store.sent_raw += len(data) if ".img" in self.path else 0


@unittest.skipIf(subprocess.run(["sudo", "-n", "losetup", "-f"], capture_output=True, check=False).returncode != 0, "needs to mount images")
class TestUpdated(unittest.TestCase):
  def setUp(self):
    self.tmp = Path(tempfile.mkdtemp())
    self.addCleanup(shutil.rmtree, self.tmp)
    for d in ("cache", "slots", "store", "remote"):
      (self.tmp / d).mkdir()
    for name, value in {"CACHE": self.tmp / "cache", "SLOTS": self.tmp / "slots", "ABCTL": str(self.tmp / "slots/abctl"), "LOCK": str(self.tmp / "lock"),
                        "CHECKOUT": self.tmp / "openpilot", "BOOT_ID": self.tmp / "slots/boot_id",
                        "get_device_type": lambda: "mici", "online": lambda: True}.items():
      self.enterContext(mock.patch.object(updated, name, value))
    self.enterContext(mock.patch("time.sleep"))
    self.enterContext(OpenpilotPrefix())

    Store.sent = Store.sent_raw = Store.requests = Store.drop_every = Store.drop_after = 0
    Store.corrupt, Store.ranges, Store.redirect = "", True, False
    def serve(server: http.server.ThreadingHTTPServer) -> str:
      threading.Thread(target=server.serve_forever, daemon=True).start()
      self.addCleanup(server.server_close)
      self.addCleanup(server.shutdown)
      return f"http://127.0.0.1:{server.server_port}"
    self.url = serve(http.server.ThreadingHTTPServer(("127.0.0.1", 0), lambda *args: Store(*args, directory=self.tmp / "store")))
    self.enterContext(mock.patch.object(update_api, "MAX_AGE", -1))
    api = serve(update_api.make_server(f"{self.url}/manifests"))
    self.enterContext(mock.patch.object(updated, "API", f"{api}/v1/updates/{{channel}}?device={{device}}&dongle_id={{dongle_id}}"))
    self.enterContext(mock.patch.object(updated, "MIRROR", f"{self.url}/mirror/{{channel}}/{{device}}.json"))

    # a new device: nothing in the slots
    (self.tmp / "slots/abctl").write_text(ABCTL)
    (self.tmp / "slots/abctl").chmod(0o755)
    (self.tmp / "slots/booted").write_text("a")
    (self.tmp / "slots/active").write_text("a")
    (self.tmp / "slots/boot_id").write_text("0")
    for slot in "ab":
      for name, size in (("boot", 2 * MB), ("system", SLOT_SIZE)):
        with open(self.tmp / f"slots/{name}_{slot}", "wb") as f:
          f.truncate(size)

    self.files = {"agnos": os.urandom(8 * MB), "openpilot/model": os.urandom(4 * MB), "openpilot/code": os.urandom(10000)}
    self.agnos_size = AGNOS_SIZE
    self.built_agnos: tuple = ()
    self.kernel = os.urandom(MB + 1234)  # not a multiple of the block size, like xbl
    git("init", "-q", str(self.tmp / "remote"))
    git("config", "uploadpack.allowAnySHA1InWant", "true", cwd=self.tmp / "remote")

  # *** what comma does ***

  def push(self, branch: str, files: dict[str, str]) -> Target:
    remote = self.tmp / "remote"
    git("checkout", "-q", "--orphan", "tmp", cwd=remote)
    git("rm", "-rfq", "--ignore-unmatch", ".", cwd=remote)
    for name, data in files.items():
      (remote / name).parent.mkdir(parents=True, exist_ok=True)
      (remote / name).write_text(data)
      (remote / name).chmod(0o755)
    git("add", "-A", cwd=remote)
    git("-c", "user.name=t", "-c", "user.email=t", "commit", "-qm", "t", cwd=remote)
    git("branch", "-M", branch, cwd=remote)
    return Target(f"file://{remote}", branch)

  def make_image(self, name: str, files: dict[str, bytes], size: int) -> Path:
    root, image, last = self.tmp / "root", self.tmp / f"{name}.img", self.tmp / f"{name}.last"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir()
    for file, data in files.items():
      (root / file).write_bytes(data)
    if image.exists():
      image.rename(last)
    subprocess.run(["mkfs.ext4", "-qF", "-b4096", "-O^has_journal", "-d", root, image, f"{size // 1024}k"], check=True)
    if last.exists() and last.stat().st_size == size:
      put_in_last(image, last)
    return image

  def publish_agnos(self) -> dict:
    if self.built_agnos != (built := (self.files["agnos"], self.agnos_size)):
      self.built_agnos, self.agnos = built, self.make_image("system", {"agnos": self.files["agnos"]}, self.agnos_size)
    (kernel := self.tmp / "boot.img").write_bytes(self.kernel)
    return publish(self.tmp / "store", self.url, {"agnos": "1"}, {"boot": kernel, "system": self.agnos}, level=1)

  def publish(self) -> dict:
    """Makes a release with self.files."""
    agnos = self.publish_agnos()
    app = self.make_image("app", {k.removeprefix("openpilot/"): v for k, v in self.files.items() if k != "agnos"}, APP_SIZE)
    return publish(self.tmp / "store", self.url, {"openpilot": OPENPILOT}, {"app": app}, level=1, agnos=agnos)

  def push_release(self) -> tuple[Target, dict]:
    manifest = self.publish()
    return self.release(manifest), manifest

  def release(self, manifest: dict, branch: str = "release", endpoints: tuple[str, ...] = ("manifests", "mirror")) -> Target:
    for endpoint in endpoints:
      path = self.tmp / "store" / endpoint / branch / "mici.json"
      path.parent.mkdir(parents=True, exist_ok=True)
      path.write_text(json.dumps(manifest))
    return Target(COMMA, branch)

  def push_source(self, code: str) -> Target:
    return self.push("master", {"openpilot/system/updated/os.json": json.dumps(self.publish_agnos()), "openpilot/system/updated/build.sh": BUILD,
                                "openpilot/common/version.h": '#define V "2.0"', "RELEASES.md": "New\n\nOld", "code": code})

  # *** what the device does ***

  def reboot(self) -> str:
    shutil.copy(self.tmp / "slots/active", self.tmp / "slots/booted")
    updated.BOOT_ID.write_text(updated.BOOT_ID.read_text() + "0")
    return updated.current_slot()

  def read(self, slot: str, name: str) -> bytes:
    system = str(partition("system", slot))
    if name.startswith("openpilot/"):
      system += f"?offset={updated.app_offset(partition('system', slot))}"
    return subprocess.check_output(["debugfs", "-R", f"cat {name.removeprefix('openpilot/')}", system], stderr=subprocess.DEVNULL)

  def assert_untouched(self) -> None:
    """The next boot is this slot, and the bootloader never tries the other one."""
    self.assertEqual((self.tmp / "slots/active").read_text().strip(), "a")
    self.assertEqual((self.tmp / "slots/unbootable").read_text().strip(), "b")
    self.assertIsNone(staged())

  def assert_installed(self, slot: str, target: Target) -> None:
    self.assertEqual((self.tmp / "slots/active").read_text().strip(), slot)
    self.assertFalse((self.tmp / "slots/unbootable").exists())
    for name, data in self.files.items():
      if target.url == COMMA or name == "agnos":
        self.assertEqual(self.read(slot, name), data)
    self.assertEqual(partition("boot", slot).read_bytes()[:len(self.kernel)], self.kernel)
    info = json.loads(self.read(slot, "openpilot/build.json"))
    self.assertEqual(info["installed_from"], target.latest()[0])
    self.assertEqual(staged(), info)
    # AGNOS is exactly what we published
    agnos, system = self.agnos.read_bytes(), partition("system", slot)
    self.assertEqual(system.read_bytes()[:len(agnos)], agnos)
    subprocess.run(["e2fsck", "-fn", f"{system}?offset={len(agnos)}"], check=True, capture_output=True)

  def test_updates(self):
    # out of the box
    steps: dict[str, list[int]] = {}
    def progress(step: str, done: int, total: int) -> None:
      steps.setdefault(step, []).append(done * 100 // total if total else 0)
    release, _ = self.push_release()
    install(release, progress)
    self.assert_installed("b", release)
    self.assertGreater(Store.sent, 12 * MB)
    for step in "checking", "copying", "downloading":  # it's one bar for all of the images
      self.assertEqual((steps[step], steps[step][-1]), (sorted(steps[step]), 100))
    self.assertEqual(self.reboot(), "b")
    self.assertIsNone(staged())

    # a small update is a small download
    Store.sent = 0
    self.files["openpilot/code"] = os.urandom(300000)
    release, _ = self.push_release()
    install(release, progress)
    self.assert_installed("a", release)
    self.assertLess(Store.sent, MB)
    self.reboot()

    # and the kernel can change. so can anything else that's in both slots
    self.kernel = os.urandom(MB)
    for slot in "ab":
      (self.tmp / f"slots/modem_{slot}").write_bytes(bytes(2 * MB))
    modem = self.tmp / "modem.img"
    modem.write_bytes(os.urandom(MB))
    _, manifest = self.push_release()
    manifest["partitions"] += publish(self.tmp / "store", self.url, {}, {"modem": modem}, level=1)["partitions"]
    install(self.release(manifest), progress)
    self.assert_installed("b", release)
    self.assertEqual(partition("modem", "b").read_bytes()[:MB], modem.read_bytes())
    self.assertEqual(partition("modem", "a").read_bytes(), bytes(2 * MB))
    self.reboot()

    # someone's branch, twice since the second one is from the cache
    for slot, code in ("a", "one"), ("b", "two"):
      master = self.push_source(code)
      info = install(master, progress)
      self.assert_installed(slot, master)
      self.assertEqual((info["channel"], info["openpilot"]["version"], info["openpilot"]["release_notes"]), ("master", "2.0", "New"))
      self.assertEqual(self.read(slot, "openpilot/code").decode(), code)
      self.assertEqual(self.read(slot, "openpilot/output").decode(), "built\n")
      self.reboot()

    # a normal checkout, to work in
    tree = self.tmp / "cache/source"
    self.assertEqual(git("status", "--short", "--branch", cwd=tree), "## master...origin/master")
    self.assertEqual(Target.of(updated.build_info(tree)), master)

    # back to a release. it's the same AGNOS, so only openpilot gets downloaded
    Store.sent = 0
    release, _ = self.push_release()
    install(release, progress)
    self.assert_installed("a", release)
    self.assertLess(Store.sent, 5 * MB)

  def test_power_loss(self):
    """At any point, we stay on what we have. The next attempt finishes it, without downloading everything again."""
    for target, steps in ((self.push_release()[0], ("checking", "copying", "downloading", "verifying")), (self.push_source("x"), ("building",))):
      for step in steps:
        with self.subTest(step=step):
          def cut(s: str, done: int, total: int, step: str = step) -> None:
            if s == step and done >= total // 2:
              os.kill(os.getpid(), signal.SIGKILL)
          # something to copy
          with open(partition("system", "a"), "r+b") as f, open(self.agnos, "rb") as image:
            f.write(image.read(2 * MB))
          with open(partition("system", "b"), "r+b") as f:
            f.write(bytes(4 * MB))
          if (pid := os.fork()) == 0:
            try:
              install(target, cut)
            finally:
              os._exit(0)
          self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), -signal.SIGKILL)
          if step != "checking":
            self.assert_untouched()
      Store.sent = 0
      install(target, lambda *_: None)
      self.assert_installed("b", target)
      self.assertLess(Store.sent, 5 * MB)

    # git can leave anything in the cache
    for name in ("index", "index.lock", "HEAD"):
      (self.tmp / "cache/source/.git" / name).write_bytes(b"")
      install(target, lambda *_: None)
      self.assert_installed("b", target)

  def test_raw(self):
    """Deltas are optional. This is all an old version needs to be able to do."""
    release, manifest = self.push_release()
    size = sum(p["size"] for p in manifest["partitions"])
    self.assertEqual({k for p in manifest["partitions"] for k in p}, {"name", "partition", "offset", "url", "size", "sha256", "delta"})

    def with_delta(delta: dict | None) -> dict:
      return manifest | {"partitions": [p | {"delta": delta} for p in manifest["partitions"]]}

    def clean() -> None:
      for name in ("boot", "system"):
        partition(name, "b").write_bytes(bytes(partition(name, "b").stat().st_size))
      Store.sent = Store.sent_raw = Store.requests = 0

    no_delta = manifest | {"partitions": [{k: v for k, v in p.items() if k != "delta"} for p in manifest["partitions"]]}
    for name, m, corrupt in (("none", no_delta, ""), ("newer", with_delta({"format": 2}), ""), ("missing", with_delta({"format": 1}), ""),
                             ("strange", with_delta(None), ""),
                             ("wrong image", with_delta(manifest["partitions"][0]["delta"]), ""), ("bad delta", manifest, "delta")):
      with self.subTest(name):
        clean()
        Store.corrupt = corrupt
        release = self.release(m)
        sizes = []
        install(release, lambda step, done, total, sizes=sizes: sizes.append((done, total)) if step == "downloading" else None)
        self.assert_installed("b", release)
        self.assertGreater(Store.sent_raw, AGNOS_SIZE)
        self.assertEqual(*sizes[-1])
    Store.corrupt = ""

    # what's already there isn't downloaded again
    release = self.release(no_delta)
    Store.sent_raw = 0
    install(release, lambda *_: None)
    self.assert_installed("b", release)
    self.assertLessEqual(Store.sent_raw, APP_SIZE)  # we wrote build.json in that
    release = self.release(manifest)
    with mock.patch.object(updated, "patch", wraps=updated.patch) as patch:
      install(release, lambda *_: None)
    self.assertEqual(patch.call_count, 1)  # and AGNOS didn't need its index for that
    release = self.release(no_delta)

    # the connection drops all the time, and the server might only be able to start over
    clean()
    Store.drop_every = 2
    install(release, lambda *_: None)
    self.assert_installed("b", release)
    self.assertLess(Store.sent_raw, 1.1 * size)
    clean()
    Store.drop_every, Store.ranges = 3, False
    install(release, lambda *_: None)
    self.assert_installed("b", release)

    # power loss. it saves where it was every 32 MB, so this needs a large one
    clean()
    Store.drop_every, Store.ranges = 0, True
    large = self.tmp / "large.img"
    large.write_bytes(os.urandom(40 * MB))
    entry = publish(self.tmp / "store", self.url, {}, {"system": large}, level=1)["partitions"][0]
    def write(progress) -> None:
      updated.write_images(updated.get_images({"format": 1, "partitions": [entry | {"delta": {}}]}), progress)
    def cut(step: str, done: int, total: int) -> None:
      if step == "downloading" and done >= 36 * MB:
        os.kill(os.getpid(), signal.SIGKILL)
    if (pid := os.fork()) == 0:
      try:
        write(cut)
      finally:
        os._exit(0)
    self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), -signal.SIGKILL)
    saved = (updated.CACHE / "download").read_bytes()
    Store.sent_raw = 0
    write(lambda *_: None)
    self.assertEqual(partition("system", "b").read_bytes()[:40 * MB], large.read_bytes())
    self.assertEqual(Store.sent_raw, 8 * MB)

    # it only counts if it's still there
    (updated.CACHE / "download").write_bytes(saved)
    clean()
    write(lambda *_: None)
    self.assertEqual(partition("system", "b").read_bytes()[:40 * MB], large.read_bytes())
    self.assertEqual(Store.sent_raw, 40 * MB)

  def test_network(self):
    release, manifest = self.push_release()
    no_delta = manifest | {"partitions": [p | {"delta": {}} for p in manifest["partitions"]]}
    size = sum(p["size"] for p in manifest["partitions"])

    def setup(m: dict = manifest, **options: bool | int | str) -> None:
      for name in ("boot", "system"):
        partition(name, "b").write_bytes(bytes(partition(name, "b").stat().st_size))
      for k, v in ({"sent": 0, "sent_raw": 0, "requests": 0, "corrupt": "", "ranges": True, "redirect": False, "drop_after": 0} | options).items():
        setattr(Store, k, v)
      self.release(m)

    def check() -> None:
      install(release, lambda *_: None)
      self.assert_installed("b", release)

    setup()
    check()
    needed = Store.sent
    self.assertEqual(Store.sent_raw, 0)

    # every answer breaks, and nothing is downloaded twice
    setup(drop_after=20000)
    check()
    self.assertEqual((Store.sent, Store.sent_raw), (needed, 0))
    setup(no_delta, drop_after=MB)
    check()
    self.assertEqual((Store.sent, Store.sent_raw), (0, size))

    setup(redirect=True)
    check()
    self.assertEqual((Store.sent, Store.sent_raw), (needed, 0))

    # a login page isn't the rest of a download
    def login(handler: Store) -> None:
      Store.requests += 1
      if Store.requests > 1:
        handler.send_response(200)
        handler.send_header("Content-Length", "6")
        handler.end_headers()
        handler.wfile.write(b"<html>")
      else:
        Store.get(handler)
    setup(drop_after=20000)
    with mock.patch.object(Store, "do_GET", login), self.assertRaises(ConnectionError):
      list(updated.fetch(manifest["partitions"][0]["url"]))

    # without ranges, there's only the whole image. it gives up if that never gets further
    setup(ranges=False)
    check()
    self.assertEqual(Store.sent_raw, size)
    setup(no_delta, ranges=False, drop_after=100000)
    with self.assertRaisesRegex(ConnectionError, "failed to download"):
      check()
    self.assertLess(Store.requests, 20)

    # one bad delta doesn't matter to the others
    boot = manifest["partitions"][0]
    setup(corrupt=f"{boot['sha256']}.delta")
    check()
    self.assertEqual(Store.sent_raw, boot["size"])

    # it's not the network if it can't be written
    setup(no_delta)
    with mock.patch.object(updated.os, "pwrite", side_effect=OSError("disk is full")) as pwrite, self.assertRaisesRegex(OSError, "disk is full"):
      check()
    self.assertEqual(pwrite.call_count, 1)
    setup()
    with mock.patch.object(updated.os, "pwrite", side_effect=OSError("disk is full")), self.assertRaisesRegex(OSError, "disk is full"):
      check()
    self.assertEqual(Store.sent_raw, 0)
    self.assert_untouched()

  def test_layout(self):
    """Where openpilot is only depends on AGNOS, and can be different in every slot."""
    release, _ = self.push_release()
    install(release, lambda *_: None)
    self.reboot()
    model = self.files["openpilot/model"]
    for slot, size in ("a", 20 * MB), ("b", 12 * MB):
      self.agnos_size = size
      release, manifest = self.push_release()
      Store.sent = 0
      install(release, lambda *_: None)
      self.assert_installed(slot, release)
      self.assertEqual(updated.app_offset(partition("system", slot)), size)
      agnos = manifest["partitions"][1]["url"].rsplit("/")[-1].replace(".img", ".delta")
      self.assertLess(Store.sent, (self.tmp / "store" / agnos).stat().st_size + MB)  # openpilot moved, but it's not downloaded again
      self.assertEqual(self.read(slot, "openpilot/model"), model)
      self.reboot()

    # the manifest has to say the same as AGNOS
    manifest = json.loads(json.dumps(self.publish()))
    manifest["partitions"][-1]["offset"] += MB
    with self.assertRaises(subprocess.CalledProcessError):
      install(self.release(manifest), lambda *_: None)
    self.assertIsNone(staged())

  def test_factory_reset(self):
    release, _ = self.push_release()
    for _ in range(2):
      install(release, lambda *_: None)
      self.reboot()
    userdata, trigger = self.tmp / "slots/userdata", self.tmp / "trigger"
    userdata.write_bytes(bytes(8 * MB))
    self.enterContext(mock.patch.object(updated, "USERDATA", userdata))
    self.enterContext(mock.patch.object(updated, "RESET_TRIGGER", trigger))

    def mounts(system: Path, offset: int) -> bool:
      return subprocess.run(["sudo", "unshare", "--mount", "mount", "-o", f"ro,loop,offset={offset}", system, "/mnt"], capture_output=True,
                            check=False).returncode == 0
    systems = [partition("system", slot) for slot in "ab"]
    self.assertTrue(all(mounts(s, AGNOS_SIZE) for s in systems))

    # it's not done until everything is, and starts again if it was interrupted
    with mock.patch.object(updated, "USERDATA", self.tmp / "nope"), self.assertRaises(subprocess.CalledProcessError):
      updated.factory_reset()
    self.assertTrue(trigger.exists())
    updated.factory_reset()
    self.assertEqual(userdata.read_bytes()[1080:1082], b"\x53\xef")
    for s in systems:
      self.assertFalse(mounts(s, AGNOS_SIZE))
      self.assertTrue(mounts(s, 0))
      self.assertEqual(s.read_bytes()[:AGNOS_SIZE], self.agnos.read_bytes())

    # setup doesn't have to download much after this
    shutil.rmtree(updated.CACHE)
    Store.sent = 0
    install(release, lambda *_: None)
    self.assert_installed("b" if updated.current_slot() == "a" else "a", release)
    self.assertLess(Store.sent, 2 * MB)

  def test_source_problems(self):
    """What git has is only thrown away when that can help."""
    master = self.push_source("x")
    commit = master.latest()[0]["commit"]
    marker = updated.checkout(master.url, master.branch, commit, lambda *_: None) / ".git/marker"
    marker.touch()

    def flaky(fails: int, online: bool = True):
      """The first downloads fail."""
      calls = iter(range(100))
      cmd = lambda args: ["sh", "-c", "echo 'fatal: early EOF'; exit 1"] if next(calls) < fails else args  # noqa: E731
      run = updated.run
      return mock.patch.multiple(updated, online=lambda: online, run=lambda args, *rest: run(cmd(args), *rest))

    with flaky(1):
      updated.checkout(master.url, master.branch, commit, lambda *_: None)
    self.assertTrue(marker.exists())
    with flaky(100, online=False), self.assertRaisesRegex(ConnectionError, "early EOF"):
      updated.checkout(master.url, master.branch, commit, lambda *_: None)
    self.assertTrue(marker.exists())
    with flaky(2):  # it could be broken
      updated.checkout(master.url, master.branch, commit, lambda *_: None)
    self.assertFalse(marker.exists())

  def test_problems(self):
    release, manifest = self.push_release()
    install(release, lambda *_: None)  # so that there's something staged

    def assert_fails(message: str, target: Target = release) -> None:
      with self.assertRaisesRegex(Exception, message):
        install(target, lambda *_: None)

    # these don't get to the point of touching what's staged
    self.files["agnos"] = os.urandom(8 * MB)
    release, manifest = self.push_release()
    (self.tmp / "slots/userdata").touch()  # exists, but not in both slots
    for message, change in (("newer updater", {"format": 2}),
                            ("can't be updated", {"partitions": [manifest["partitions"][0] | {"name": "userdata"}]}),
                            ("can't be updated", {"partitions": [manifest["partitions"][0] | {"name": "../slots/boot"}]}),
                            ("doesn't fit", {"partitions": [manifest["partitions"][1] | {"name": "boot"}]})):
      assert_fails(message, self.release(manifest | change))
    release = self.release(manifest)
    assert_fails("no branch named", Target(self.push_source("x").url, "nope"))
    assert_fails("can't reach", Target("file:///nope", "nope"))
    assert_fails("too old", self.push("old", {"launch_env.sh": ""}))
    with open(updated.LOCK, "a") as lock:
      updated.fcntl.flock(lock, updated.fcntl.LOCK_EX)
      assert_fails("another update")
    self.assertIsNotNone(staged())

    # the daemon doesn't throw it away either while something else is updating
    params, daemon = Params(), Updater()
    params.put("UpdaterTargetBranch", "nightly", block=True)
    with updated.locked(), self.assertRaisesRegex(RuntimeError, "another update"):
      daemon.update()
    self.assertIsNotNone(staged())

    # these do
    write_text = Path.write_text
    def full(path: Path, *args, **kwargs) -> int:
      if path.name.startswith("staged.json"):
        raise OSError("disk is full")
      return write_text(path, *args, **kwargs)
    with mock.patch.object(Path, "write_text", full):
      assert_fails("disk is full")
    self.assert_untouched()
    with mock.patch.object(updated, "label", side_effect=RuntimeError("no label")):
      assert_fails("no label")
    self.assert_untouched()
    missing = {"partitions": [manifest["partitions"][0] | {"url": f"{self.url}/nope", "sha256": "0" * 64, "delta": {}}]}
    assert_fails("404", self.release(manifest | missing))
    self.assert_untouched()
    release = self.release(manifest)
    Store.corrupt = "img|delta"
    partition("system", "b").write_bytes(bytes(SLOT_SIZE))
    assert_fails("wrong after writing")
    self.assert_untouched()
    with mock.patch.object(Store, "do_GET", lambda handler: handler.send_error(503) if ".delta" in handler.path else Store.get(handler)):
      Store.corrupt, Store.sent_raw = "", 0
      assert_fails("failed to download")  # this isn't a reason to download everything
    self.assertEqual(Store.sent_raw, 0)
    self.assert_untouched()

    # a bad connection only makes it slower
    Store.drop_every = 3
    release, _ = self.push_release()
    install(release, lambda *_: None)
    self.assert_installed("b", release)

  def test_checkout(self):
    """Someone's own version runs instead of what's installed, and isn't touched by updates."""
    master = self.push_source("x")
    install(master, lambda *_: None)
    self.reboot()
    slot = self.tmp / "slot"
    (slot / "openpilot").mkdir(parents=True)
    (slot / "build.json").write_bytes(self.read("b", "openpilot/build.json"))
    self.enterContext(mock.patch.object(updated, "BASEDIR", str(slot)))
    params = Params()
    params.put("UpdaterTargetBranch", str(master), block=True)

    tree = updated.CHECKOUT
    git("clone", "-q", "--branch", "master", master.url, str(tree))
    self.assertEqual(Target.of(updated.build_info(tree)), master)

    # updates are paused, and the UI has what's running
    self.push_source("y")
    with mock.patch.object(updated, "BASEDIR", str(tree)):
      daemon = Updater()
    daemon.update(asked=True)
    daemon.write_params()
    self.assertFalse(params.get_bool("UpdaterFetchAvailable") or params.get_bool("UpdateAvailable"))
    self.assertEqual(params.get("UpdaterCurrentDescription").split(" / ")[:2], ["2.0", "master"])

    # if it's for the AGNOS we have, it gets built in place
    (tree / "code").write_text("changed")
    os_json = tree / "openpilot/system/updated/os.json"
    manifest = os_json.read_text()
    os_json.write_text(manifest[:-1] + ', "for-this-agnos": 1}')
    self.assertFalse(updated.finish(tree, lambda *_: None))
    self.assertTrue((tree / ".git/built_here").exists())
    self.assertIsNone(staged())

    # Wi-Fi isn't there right after booting
    steps: list[str] = []
    with mock.patch.object(updated, "run", side_effect=[ConnectionError(), None, None, None]):
      self.assertFalse(updated.finish(tree, lambda step, *_: steps.append(step)))
    self.assertEqual(steps, ["waiting for internet"])
    with mock.patch.object(updated, "run", side_effect=ConnectionError), self.assertRaises(ConnectionError):
      updated.finish(tree, lambda *_: None)

    # for another one, the other slot gets that AGNOS with a copy of it
    os_json.write_text(manifest)
    self.assertTrue(updated.finish(tree, lambda *_: None))
    self.assertEqual(self.read("a", "openpilot/code"), b"changed")
    self.assertEqual(self.reboot(), "a")

    # and when they're done, everything they had is still there
    updated.leave_checkout()
    self.assertFalse(tree.exists())
    self.assertEqual([p.read_text() for p in self.tmp.glob("openpilot-*/code")], ["changed"])
    (slot / "build.json").write_bytes(self.read("a", "openpilot/build.json"))
    daemon = Updater()
    daemon.update()
    self.assertIsNotNone(staged())

  def test_launchpad(self):
    """All it has is the name of a channel, and what's running is an old AGNOS without an app."""
    release, _ = self.push_release()
    launchpad = self.tmp / "launchpad"
    launchpad.mkdir()
    (launchpad / "build.json").write_text(json.dumps({"installed_from": {"url": release.url, "branch": release.branch}}))
    self.assertTrue(updated.finish(launchpad, lambda *_: None))
    self.assert_installed("b", release)

  def test_endpoints(self):
    """There's always somewhere to get updates from."""
    manifest = self.publish()
    old, new = (manifest | {"build": {"openpilot": OPENPILOT | {"version": v}}} for v in ("old", "new"))
    release = self.release(old)
    self.assertEqual(release.latest()[1], old)

    # the API doesn't need the store to be up
    with mock.patch.object(Store, "do_GET", lambda handler: handler.send_error(503)):
      self.assertEqual(release.latest()[1], old)

    # it decides, also when others already have a newer one
    self.release(new, endpoints=("mirror",))
    self.assertEqual(release.latest()[1], old)

    # it's down, or there's a login page in the way. that has to be for a while, or it never worked, like in setup
    for page in ("", "<html>", "[]", "{}"):
      (updated.CACHE / "api_worked").touch()
      (self.tmp / "store/manifests/release/mici.json").write_text(page)
      self.assertEqual(release.latest()[1], old)  # the API doesn't pass that on
      with mock.patch.object(updated, "API", f"{self.url}/manifests/{{channel}}/{{device}}.json"), self.assertRaises(ConnectionError):
        release.latest()
      with mock.patch.object(updated, "API", f"{self.url}/manifests/{{channel}}/{{device}}.json"):
        os.utime(updated.CACHE / "api_worked", (0, 0))
        self.assertEqual(release.latest()[1], new)
        (updated.CACHE / "api_worked").unlink()
        self.assertEqual(release.latest()[1], new)

    # nothing works
    with mock.patch.object(updated, "API", f"{self.url}/nothing"), mock.patch.object(updated, "MIRROR", "http://127.0.0.1:1"):
      with self.assertRaises(ConnectionError):
        release.latest()

    # a channel that's gone isn't a reason to ask for an internet connection
    (updated.CACHE / "api_worked").touch()
    with self.assertRaisesRegex(ValueError, "no channel named staging"):
      Target(COMMA, "staging").latest()

  def test_daemon(self):
    """What the UI sees."""
    release, old = self.push_release()
    old_code = self.files["openpilot/code"]
    master = self.push_source("x")
    params = Params()
    params.put("UpdaterTargetBranch", str(release), block=True)
    daemon = Updater()

    def update(asked: bool = False) -> str:
      states = []
      put = daemon.put
      with mock.patch.object(daemon, "put", side_effect=lambda **kw: (states.append(kw.get("UpdaterState")), put(**kw))):
        daemon.update(asked)
      daemon.write_params()
      return " ".join({s.split()[0].strip(".") for s in states if s})

    # installs it, once
    self.assertTrue("downloading" in update())
    self.assertFalse(params.get_bool("UpdaterFetchAvailable"))
    self.assertTrue(params.get_bool("UpdateAvailable"))
    self.assertEqual(params.get("UpdaterNewDescription").split(" / ")[:3], ["1.0", "release", "0000000"])
    self.assertEqual(update(), "checking")
    self.reboot()
    daemon.current = json.loads(self.read("b", "openpilot/build.json"))
    self.assertEqual(update(), "checking")
    self.assertFalse(params.get_bool("UpdateAvailable"))
    self.release(old | {"note": "it's the same images"})
    self.assertEqual(update(), "checking")
    self.assertFalse(params.get_bool("UpdaterFetchAvailable"))

    # an older one is an update too, if that's what we're given
    self.files["openpilot/code"] = b"new"
    self.push_release()
    self.assertTrue("downloading" in update())
    self.release(old)
    self.assertTrue("downloading" in update())
    self.assertEqual(self.read("a", "openpilot/code"), old_code)

    # the bootloader went back, so it doesn't work. it's only installed again if they ask for it. some of what the UI shows can be missing
    self.release(old | {"build": {"openpilot": {"git_commit": "1" * 40}}})
    update()
    (self.tmp / "slots/active").write_text("b")
    self.reboot()
    self.assertEqual(update(), "checking")
    self.assertTrue(params.get_bool("UpdaterFetchAvailable"))
    self.assertFalse(params.get_bool("UpdateAvailable"))
    self.assertTrue("copying" in update(asked=True))
    self.assertTrue(params.get_bool("UpdateAvailable"))

    # doesn't use a metered connection that much, unless they ask for it
    params.put_bool("NetworkMetered", True, block=True)
    params.put("UpdaterTargetBranch", str(master), block=True)
    self.assertEqual(update(), "checking")
    self.assertTrue(params.get_bool("UpdaterFetchAvailable"))
    self.assertTrue("building" in update(asked=True))
    self.assertTrue(params.get_bool("UpdateAvailable"))

    # plugging in a chestnut is an update too, once
    with mock.patch("openpilot.common.hardware.usb.get_usb_state", return_value=[{"vendorId": 0xADD1, "productId": 1}]):
      self.assertTrue("building" in update(asked=True))
      self.assertEqual(update(asked=True), "checking")
    self.assertEqual(update(asked=True), "checking")  # unplugging it isn't

    # they left /data/openpilot, but this still runs from there until the restart
    with mock.patch.object(updated, "BASEDIR", str(updated.CHECKOUT)):
      self.assertEqual(update(), "")

    # and they can change their mind
    params.put("UpdaterTargetBranch", str(release), block=True)
    self.assertEqual(update(), "checking")
    self.assertFalse(params.get_bool("UpdateAvailable"))
    self.assertEqual(self.reboot(), "b")

  def test_waiting(self):
    params, daemon = Params(), Updater()
    params.put("UpdaterTargetBranch", "nightly", block=True)
    def run(*results) -> list[tuple]:
      """What the UI sent and what happened then, or None if the clock is wrong. Returns how many minutes it waits before each."""
      waits, steps = [], iter(results)
      now: list = []
      def wait(_, seconds):
        waits.append(seconds // 60)
        now[:] = [next(steps)]
      def update(*_):
        if now[0]:
          raise now[0]
      with mock.patch("signal.sigtimedwait", wait), mock.patch.object(daemon, "update", update), \
           mock.patch("openpilot.common.time_helpers.system_time_valid", lambda: now[0] is not None), contextlib.suppress(StopIteration):
        daemon.run()
      return waits
    self.assertEqual(run(None, None, False, False), [1, 1, 1, 90, 90])
    self.assertEqual(run(*[ConnectionError()] * 6, RuntimeError(), False), [1, 5, 5, 5, 5, 5, 5, 10, 90])
    self.assertEqual(run(*[RuntimeError()] * 6, False), [1, 5, 10, 20, 40, 80, 90, 90])

  def test_alerts(self):
    params, daemon = Params(), Updater()
    for failed, hours, routes, error, alert in [(0, 0, 0, None, None), (1, 24, 81, ConnectionError(), "ConnectivityNeededPrompt"),
                                                (1, 24, 5, ConnectionError(), None), (20, 28, 85, ConnectionError(), "ConnectivityNeeded"),
                                                (20, 28, 85, ValueError(), "UpdateFailed"), (1, 28, 85, ValueError(), None),
                                                (0, 28, 85, None, None)]:
      with self.subTest(failed=failed, hours=hours, error=error):
        daemon.failed_count = failed
        params.put("UptimeOnroad", hours * 3600., block=True)
        params.put("RouteCount", routes, block=True)
        daemon.update_alerts(error)
        shown = {a for a in ("UpdateFailed", "ConnectivityNeeded", "ConnectivityNeededPrompt") if params.get(f"Offroad_{a}")}
        self.assertEqual(shown, {alert} - {None})

  def test_names(self):
    for text, url, branch in [
      ("nightly", COMMA, "nightly"),
      ("master", COMMA, "master"),
      ("commaai/master", COMMA, "master"),
      ("commaai/feature/x", COMMA, "feature/x"),
      ("commaai/v1.0", COMMA, "v1.0"),
      ("someone/nightly", "https://github.com/someone/openpilot.git", "nightly"),
      ("someone/feature/x", "https://github.com/someone/openpilot.git", "feature/x"),
      ("https://gitlab.com/a/b.git#main", "https://gitlab.com/a/b.git", "main"),
    ]:
      with self.subTest(text=text):
        self.assertEqual(Target.parse(text), Target(url, branch))
        self.assertEqual(Target.parse(str(Target.parse(text))), Target(url, branch))
    for text in ("", " ", "example.com", "https://example.com/installer", "a b", "#x", "x#", "https://github.com/someone"):
      self.assertFalse(Target.is_valid(text), text)


if __name__ == "__main__":
  unittest.main()
