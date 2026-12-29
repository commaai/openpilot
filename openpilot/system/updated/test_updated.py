#!/usr/bin/env python3
"""
Follows a device through its updates. The partitions, git remotes, downloads and mounts are all real.
What's not is the bootloader, and that the source branches here don't take long to build.
"""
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
from tools.release.release_image import publish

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
  sent = 0
  drop_every = 0
  corrupt = False
  requests = 0

  def log_message(self, format, *args):  # noqa: A002
    pass

  def do_GET(self):
    Store.requests += 1
    path = Path(self.translate_path(self.path))
    if not path.is_file():
      return self.send_error(404)
    data = path.read_bytes()
    if m := re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", "")):
      data = data[int(m[1]):int(m[2]) + 1]
    if Store.corrupt and "images" in self.path:
      data = bytes(b ^ 1 for b in data)
    self.send_response(206 if m else 200)
    self.send_header("Content-Length", str(len(data)))
    self.end_headers()
    if Store.drop_every and Store.requests % Store.drop_every == 0:
      data = data[:len(data) // 2]
    self.wfile.write(data)
    Store.sent += len(data) if "packs" in self.path else 0


@unittest.skipIf(subprocess.run(["sudo", "-n", "losetup", "-f"], capture_output=True, check=False).returncode != 0, "needs to mount images")
class TestUpdated(unittest.TestCase):
  def setUp(self):
    self.tmp = Path(tempfile.mkdtemp())
    self.addCleanup(shutil.rmtree, self.tmp)
    for d in ("cache", "slots", "store", "remote"):
      (self.tmp / d).mkdir()
    for name, value in {"CACHE": self.tmp / "cache", "SLOTS": self.tmp / "slots", "ABCTL": str(self.tmp / "slots/abctl"), "LOCK": str(self.tmp / "lock"),
                        "CHECKOUT": self.tmp / "openpilot",
                        "get_device_type": lambda: "mici"}.items():
      self.enterContext(mock.patch.object(updated, name, value))
    self.enterContext(mock.patch("time.sleep"))
    self.enterContext(OpenpilotPrefix())

    Store.sent = Store.requests = Store.drop_every = 0
    Store.corrupt = False
    def serve(server: http.server.ThreadingHTTPServer) -> str:
      threading.Thread(target=server.serve_forever, daemon=True).start()
      self.addCleanup(server.server_close)
      self.addCleanup(server.shutdown)
      return f"http://127.0.0.1:{server.server_port}"
    self.url = serve(http.server.ThreadingHTTPServer(("127.0.0.1", 0), lambda *args: Store(*args, directory=self.tmp / "store")))
    self.enterContext(mock.patch.object(update_api, "MAX_AGE", -1))
    api = serve(update_api.make_server(f"{self.url}/manifests"))
    self.enterContext(mock.patch.object(updated, "ENDPOINTS", (f"{api}/v1/updates/{{channel}}?device={{device}}&dongle_id={{dongle_id}}",
                                                               f"{self.url}/mirror/{{channel}}/{{device}}.json")))

    # a new device: nothing in the slots
    (self.tmp / "slots/abctl").write_text(ABCTL)
    (self.tmp / "slots/abctl").chmod(0o755)
    (self.tmp / "slots/booted").write_text("a")
    (self.tmp / "slots/active").write_text("a")
    for slot in "ab":
      for name, size in (("boot", 2 * MB), ("system", SLOT_SIZE)):
        with open(partition(name, slot), "wb") as f:
          f.truncate(size)

    self.files = {"agnos": os.urandom(8 * MB), "openpilot/model": os.urandom(4 * MB), "openpilot/code": os.urandom(10000)}
    self.agnos_size = AGNOS_SIZE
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
    root, image = self.tmp / "root", self.tmp / f"{name}.img"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir()
    for file, data in files.items():
      (root / file).write_bytes(data)
    image.unlink(missing_ok=True)
    # these are the same every time, like a real AGNOS that's only built once
    subprocess.run(["mkfs.ext4", "-qF", "-b4096", "-O^has_journal", "-U", "1" * 8 + "-1111-1111-1111-" + "1" * 12, "-E", "hash_seed=" + "1" * 8 +
                    "-1111-1111-1111-" + "1" * 12, "-d", root, image, f"{size // 1024}k"], check=True, env=os.environ | {"SOURCE_DATE_EPOCH": "1"})
    return image

  def publish_agnos(self) -> dict:
    self.agnos = self.make_image("system", {"agnos": self.files["agnos"]}, self.agnos_size)
    (kernel := self.tmp / "boot.img").write_bytes(self.kernel)
    return publish(self.tmp / "store", self.url, {"agnos": "1"}, {"boot": kernel, "system": self.agnos}, [], level=1)

  def publish(self, parents: tuple[dict, ...] = ()) -> dict:
    """Makes a release with self.files."""
    agnos = self.publish_agnos()
    app = self.make_image("app", {k.removeprefix("openpilot/"): v for k, v in self.files.items() if k != "agnos"}, APP_SIZE)
    return publish(self.tmp / "store", self.url, {"openpilot": OPENPILOT}, {"app": app}, list(parents), level=1, agnos=agnos)

  def push_release(self, *parents: dict) -> tuple[Target, dict]:
    manifest = self.publish(parents)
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
    return updated.current_slot()

  def read(self, slot: str, name: str) -> bytes:
    system = str(partition("system", slot))
    if name.startswith("openpilot/"):
      system += f"?offset={updated.openpilot_offset(partition('system', slot))}"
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
    self.assertEqual(info["installed_from"], target.latest().installed_from)
    self.assertEqual(staged(), info)
    # AGNOS is exactly what we published
    agnos, system = self.agnos.read_bytes(), partition("system", slot)
    self.assertEqual(system.read_bytes()[:len(agnos)], agnos)
    subprocess.run(["e2fsck", "-fn", f"{system}?offset={len(agnos)}"], check=True, capture_output=True)

  def test_updates(self):
    # out of the box
    sizes: dict[str, int] = {}
    def progress(step: str, done: int, total: int) -> None:
      sizes[step] = total
    release, first = self.push_release()
    install(release, progress)
    self.assert_installed("b", release)
    self.assertGreater(Store.sent, 12 * MB)
    self.assertEqual(self.reboot(), "b")
    self.assertIsNone(staged())

    # a small update is a small download, and we know the size of it. files move when another one grows
    Store.sent = 0
    self.files["openpilot/code"] = os.urandom(300000)
    release, second = self.push_release(first)
    install(release, progress)
    self.assert_installed("a", release)
    self.assertLess(Store.sent, MB)
    self.assertEqual(Store.sent, sizes["downloading"])
    self.reboot()

    # and the kernel can change
    self.kernel = os.urandom(MB)
    release, _ = self.push_release(second)
    install(release, progress)
    self.assert_installed("b", release)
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
    self.assertEqual(Target.of(tree), master)

    # back to a release. it's the same AGNOS, so only openpilot gets downloaded
    Store.sent = 0
    release, _ = self.push_release(first)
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

  def test_layout(self):
    """Where openpilot is only depends on AGNOS, and can be different in every slot."""
    release, first = self.push_release()
    install(release, lambda *_: None)
    self.reboot()
    model = self.files["openpilot/model"]
    for slot, size in ("a", 20 * MB), ("b", 12 * MB):
      self.agnos_size = size
      release, _ = self.push_release(first)
      Store.sent = 0
      install(release, lambda *_: None)
      self.assert_installed(slot, release)
      self.assertEqual(updated.openpilot_offset(partition("system", slot)), size)
      self.assertLess(Store.sent, MB)  # it moved, but it's not downloaded again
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

  def test_problems(self):
    release, manifest = self.push_release()
    install(release, lambda *_: None)  # so that there's something staged

    def assert_fails(message: str, target: Target = release) -> None:
      with self.assertRaisesRegex(Exception, message):
        install(target, lambda *_: None)

    # these don't get to the point of touching what's staged
    self.files["agnos"] = os.urandom(8 * MB)
    release, manifest = self.push_release()
    for message, change in (("newer updater", {"format": 2}),
                            ("can't be updated", {"partitions": [manifest["partitions"][0] | {"name": "userdata"}]}),
                            ("doesn't fit", {"partitions": [manifest["partitions"][1] | {"name": "boot"}]}),
                            ("404", {"partitions": [manifest["partitions"][0] | {"image": "0" * 64}]})):
      assert_fails(message, self.release(manifest | change))
    release = self.release(manifest)
    assert_fails("no branch named", Target(self.push_source("x").url, "nope"))
    assert_fails("can't reach", Target("file:///nope", "nope"))
    assert_fails("too old", self.push("old", {"launch_env.sh": ""}))
    with open(updated.LOCK, "a") as lock:
      updated.fcntl.flock(lock, updated.fcntl.LOCK_EX)
      assert_fails("another update")
    self.assertIsNotNone(staged())

    # these do
    with mock.patch.object(updated, "label", side_effect=RuntimeError("no label")):
      assert_fails("no label")
    self.assert_untouched()
    with mock.patch.object(updated.Image, "blocks", lambda self, extent: iter(())):  # nothing gets written
      partition("system", "b").write_bytes(bytes(SLOT_SIZE))
      assert_fails("wrong after writing")
    self.assert_untouched()
    Store.corrupt = True
    assert_fails("corrupt")
    self.assert_untouched()

    # a bad connection only makes it slower
    Store.corrupt, Store.drop_every = False, 3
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

    # it's a normal checkout, and nothing's waiting to replace the slot under it
    updated.start_checkout(lambda *_: None)
    tree = updated.CHECKOUT
    self.assertEqual(git("status", "--short", "--branch", cwd=tree), "## master...origin/master")
    self.assertEqual(Target.of(tree), master)
    self.assertIsNone(staged())
    with self.assertRaisesRegex(RuntimeError, "already exists"):
      updated.start_checkout(lambda *_: None)

    # updates are paused, and the UI has what's running
    self.push_source("y")
    with mock.patch.object(updated, "BASEDIR", str(tree)):
      daemon = Updater()
    daemon.update(True, False)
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
    daemon.update(False, True)
    self.assertTrue(params.get_bool("UpdaterFetchAvailable"))

  def test_endpoints(self):
    """There's always somewhere to get updates from."""
    manifest = self.publish()
    old, new = (manifest | {"build": {"openpilot": OPENPILOT | {"version": v}}} for v in ("old", "new"))
    release = self.release(old)
    self.assertEqual(release.latest().manifest, old)

    # the API doesn't need the store to be up
    with mock.patch.object(Store, "do_GET", lambda handler: handler.send_error(503)):
      self.assertEqual(release.latest().manifest, old)

    # it decides, also when others already have a newer one
    self.release(new, endpoints=("mirror",))
    self.assertEqual(release.latest().manifest, old)

    # it's down, or there's a login page in the way
    for page in ("", "<html>", "[]", "{}"):
      (self.tmp / "store/manifests/release/mici.json").write_text(page)
      self.assertEqual(release.latest().manifest, new)

    # after setup, that has to be for a while
    params, daemon = Params(), Updater()
    params.put("UpdaterTargetBranch", "release", block=True)
    with self.assertRaises(ConnectionError):
      daemon.update(False, True)
    os.utime(updated.CACHE / "api_worked", (0, 0))
    daemon.update(False, True)
    self.assertTrue(params.get_bool("UpdaterFetchAvailable"))

    # nothing works
    (self.tmp / "store/mirror/release/mici.json").unlink()
    with self.assertRaises(ConnectionError):
      release.latest()

  def test_daemon(self):
    """What the UI sees."""
    release, old = self.push_release()
    old_code = self.files["openpilot/code"]
    master = self.push_source("x")
    params = Params()
    params.put("UpdaterTargetBranch", str(release), block=True)
    daemon = Updater()

    def update(fetch: bool = False, check: bool = False) -> str:
      states = []
      put = daemon.put
      with mock.patch.object(daemon, "put", side_effect=lambda **kw: (states.append(kw.get("UpdaterState")), put(**kw))):
        daemon.update(fetch, check)
      daemon.write_params()
      return " ".join({s.split()[0].strip(".") for s in states if s})

    # only checks if that's what was asked
    self.assertEqual(update(check=True), "checking")
    self.assertTrue(params.get_bool("UpdaterFetchAvailable"))
    self.assertFalse(params.get_bool("UpdateAvailable"))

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

    # an older one is an update too, if that's what we're given
    self.files["openpilot/code"] = b"new"
    self.push_release()
    self.assertTrue("downloading" in update())
    self.release(old)
    self.assertTrue("downloading" in update())
    self.assertEqual(self.read("a", "openpilot/code"), old_code)

    # doesn't use a metered connection that much, unless they ask for it
    params.put_bool("NetworkMetered", True, block=True)
    params.put("UpdaterTargetBranch", str(master), block=True)
    self.assertEqual(update(), "checking")
    self.assertTrue(params.get_bool("UpdaterFetchAvailable"))
    self.assertTrue("building" in update(fetch=True))
    self.assertTrue(params.get_bool("UpdateAvailable"))

    # and they can change their mind
    params.put("UpdaterTargetBranch", str(release), block=True)
    self.assertEqual(update(), "checking")
    self.assertFalse(params.get_bool("UpdateAvailable"))
    self.assertEqual(self.reboot(), "b")

  def test_alerts(self):
    params, daemon = Params(), Updater()
    for failed, hours, routes, error, alert in [(0, 0, 0, None, None), (1, 24, 81, ConnectionError(), "ConnectivityNeededPrompt"),
                                                (1, 24, 5, ConnectionError(), None), (20, 28, 85, ConnectionError(), "ConnectivityNeeded"),
                                                (20, 28, 85, ValueError(), "UpdateFailed"), (0, 28, 85, None, None)]:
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
      ("someone/nightly", "https://github.com/someone/openpilot.git", "nightly"),
      ("someone/feature/x", "https://github.com/someone/openpilot.git", "feature/x"),
      ("https://github.com/someone/repo/tree/feature/x", "https://github.com/someone/repo.git", "feature/x"),
      ("https://installer.comma.ai/someone/branch", "https://github.com/someone/openpilot.git", "branch"),
      ("openpilot.comma.ai", COMMA, "release"),
      ("https://gitlab.com/a/b.git#main", "https://gitlab.com/a/b.git", "main"),
      ("git.example.com/a#v1.0", "https://git.example.com/a", "v1.0"),
    ]:
      with self.subTest(text=text):
        self.assertEqual(Target.parse(text), Target(url, branch))
        self.assertEqual(Target.parse(str(Target.parse(text))), Target(url, branch))
    for text in ("", " ", "example.com", "https://example.com/installer", "a b", "#x", "x#", "https://github.com/someone"):
      self.assertFalse(Target.is_valid(text), text)


if __name__ == "__main__":
  unittest.main()
