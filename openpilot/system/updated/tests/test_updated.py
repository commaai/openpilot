import errno
import hashlib
import os
import shutil
import signal
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from openpilot.common.basedir import BASEDIR
from openpilot.common.parameterized import parameterized
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.system.updated import updated

KILL_STRIDE = int(os.getenv("KILL_STRIDE", "40"))
GIT_ENV = {
  "GIT_AUTHOR_NAME": "a", "GIT_AUTHOR_EMAIL": "a@a", "GIT_COMMITTER_NAME": "a", "GIT_COMMITTER_EMAIL": "a@a",
  "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1",
  "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "protocol.file.allow", "GIT_CONFIG_VALUE_0": "always",
}


def git(path: Path, *args: str) -> str:
  return updated.run(["git", *args], str(path)).strip()


def read_tree(root: Path) -> dict:
  tree = {}
  for path in root.rglob("*"):
    name = path.relative_to(root)
    if ".git" in name.parts or name.name in (".overlay_consistent", ".overlay_init"):
      continue
    if path.is_symlink():
      tree[str(name)] = os.readlink(path)
    elif path.is_file():
      tree[str(name)] = (path.read_bytes(), bool(path.stat().st_mode & 0o100))
  return tree


class Device:
  def __init__(self, root: Path):
    self.root = root
    self.remote = root / "remote" / "openpilot"
    self.submodule = root / "remote" / "sub"
    self.basedir = root / "openpilot"
    self.finalized = root / "safe_staging" / "finalized"
    self.objects = root / "objects"
    self.trees: dict[str, dict] = {}

    for repo in (self.remote, self.submodule):
      repo.mkdir(parents=True)
      git(repo, "init", "-q", "-b", "master")
    (self.remote / "tools").mkdir()
    (self.remote / "openpilot/common").mkdir(parents=True)
    shutil.copy(Path(BASEDIR) / "lfs.py", self.remote / "lfs.py")
    shutil.copy(Path(BASEDIR) / "tools/lfs.sh", self.remote / "tools/lfs.sh")
    (self.remote / ".gitattributes").write_text("*.onnx filter=lfs diff=lfs merge=lfs -text\n")
    (self.remote / ".gitignore").write_text("*.o\n.overlay_init\n.overlay_consistent\n")
    (self.submodule / "sub.py").write_text("0")
    git(self.submodule, "add", ".")
    git(self.submodule, "commit", "-qm", "0")
    git(self.remote, "submodule", "add", "-q", "../sub", "sub_repo")
    os.symlink("version.py", self.remote / "link.py")

  def commit(self, version: str, submodule: bool = False, model: bool = False) -> str:
    """A new commit on the remote's current branch, with the tree an update to it must have"""
    (self.remote / "version.py").write_text(version)
    (self.remote / "openpilot/common/version.h").write_text(f'#define COMMA_VERSION "{version}"')
    (self.remote / "launch_env.sh").write_text(f"export AGNOS_VERSION={version}\n")
    os.chmod(self.remote / "launch_env.sh", 0o755)
    (self.remote / f"only_{version}.py").write_text(version)
    if submodule:
      (self.submodule / "sub.py").write_text(version)
      git(self.submodule, "commit", "-qam", version)
      git(self.remote / "sub_repo", "pull", "-q", "origin", "master")
    data = version.encode() * 2000
    if model:
      digest = hashlib.sha256(data).hexdigest()
      (self.remote / "model.onnx").write_text(f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize {len(data)}\n")
      path = self.objects / digest[:2] / digest[2:4] / digest
      path.parent.mkdir(parents=True)
      path.write_bytes(data)
    git(self.remote, "-c", "filter.lfs.clean=cat", "add", ".")
    git(self.remote, "commit", "-qm", version)

    commit = git(self.remote, "rev-parse", "HEAD")
    tree = read_tree(self.remote)
    pointer = tree["model.onnx"][0].decode().split()[3].removeprefix("sha256:")
    tree["model.onnx"] = ((self.objects / pointer[:2] / pointer[2:4] / pointer).read_bytes(), False)
    self.trees[commit] = tree
    return commit

  def setup(self) -> None:
    git(self.root, "clone", "-q", "--recurse-submodules", str(self.remote), str(self.basedir))
    self.add_models()
    updated.run(["tools/lfs.sh", "pull"], str(self.basedir))
    (self.basedir / "build.o").write_text("not in git")

  def add_models(self) -> None:
    # stands in for the download
    shutil.copytree(self.objects, self.basedir / ".git/lfs/objects", dirs_exist_ok=True)

  def update(self, branch: str = "master", start: bool = True) -> updated.Updater:
    Params().put("UpdaterTargetBranch", branch, block=True)
    updater = updated.Updater()
    updated.init_overlay()
    if start:
      updater.check_for_update()
      updater.fetch_update()
    updater.set_params(start, 0, None)
    return updater

  @property
  def installs_update(self) -> bool:
    # same checks as launch_chffrplus.sh
    init = self.basedir / ".overlay_init"
    if not init.is_file() or updated.run(["find", str(self.basedir / ".git"), "-newer", str(init)]):
      return False
    return (self.finalized / ".overlay_consistent").is_file() and not (self.root / "safe_staging/old_openpilot").exists()

  def reboot(self) -> None:
    updated.dismount_overlay()
    if self.installs_update:
      self.basedir.rename(self.root / "safe_staging/old_openpilot")
      self.finalized.rename(self.basedir)

  def check(self, path: Path, commit: str, branch: str = "master") -> None:
    assert git(path, "rev-parse", "HEAD") == commit
    assert git(path, "rev-parse", "--abbrev-ref", "HEAD") == branch
    assert read_tree(path) == self.trees[commit]
    assert git(path, "--no-optional-locks", "status", "--porcelain") == ""
    git(path, "fsck", "--strict")
    git(path / "sub_repo", "fsck", "--strict")
    for obj in (path / ".git/lfs/objects").glob("??/??/*"):
      assert hashlib.sha256(obj.read_bytes()).hexdigest() == obj.name


def device(monkeypatch):
  if shutil.which("sudo") is None or subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode != 0:
    raise unittest.SkipTest("mounting the overlay needs sudo")

  os.environ.update(GIT_ENV)
  root = Path(tempfile.mkdtemp())
  staging = root / "safe_staging"
  for name, path in (("BASEDIR", root / "openpilot"), ("STAGING_ROOT", staging), ("OVERLAY_UPPER", staging / "upper"),
                     ("OVERLAY_METADATA", staging / "metadata"), ("OVERLAY_MERGED", staging / "merged"), ("FINALIZED", staging / "finalized")):
    monkeypatch.setattr(updated, name, str(path))
  monkeypatch.setattr(updated, "OVERLAY_INIT", root / "openpilot/.overlay_init")
  monkeypatch.setattr(updated, "LOCK_FILE", str(root / "lock"))

  try:
    device = Device(root)
    device.commit("1", model=True)
    device.setup()
    yield device
  finally:
    updated.dismount_overlay()
    subprocess.check_call(["sudo", "rm", "-rf", str(root)])


class TestUpdated(OpenpilotTestCase):
  def test_update(self, device):
    commit = device.commit("2", submodule=True, model=True)
    device.add_models()
    updater = device.update()
    assert updater.update_ready and not updater.update_available
    assert Params().get_bool("UpdateAvailable")
    device.check(device.finalized, commit)

    # only the objects are shared with the running openpilot
    running = {p.stat().st_ino for p in device.basedir.rglob("*") if p.is_file() and not p.is_symlink()}
    shared = [p.relative_to(device.finalized) for p in device.finalized.rglob("*") if p.is_file() and not p.is_symlink() and p.stat().st_ino in running]
    assert len(shared) > 0
    assert all(p.parts[0] == ".git" and "objects" in p.parts for p in shared)

    device.reboot()
    device.check(device.basedir, commit)

  def test_edits_stay_out_of_the_update(self, device):
    commit = device.commit("2")
    device.update()
    for path in device.basedir.rglob("*"):
      name = path.relative_to(device.basedir)
      if path.is_file() and not path.is_symlink() and "objects" not in name.parts and name.name != ".overlay_init":
        with open(path, "ab") as f:
          f.write(b"edited")
    device.check(device.finalized, commit)

  @parameterized.expand([False, True])
  def test_dates_set_while_finalizing(self, delete):
    """git and lfs.py set the date of objects they use, or delete them after. BASEDIR has to stay as it was"""
    device, monkeypatch = self._fixture("device"), self._fixture("monkeypatch")
    run = updated.run

    def run_and_touch(cmd, cwd=None):
      if cwd == updated.FINALIZED and not (device.finalized / ".overlay_consistent").exists():
        for path in (device.finalized / ".git").rglob("*"):
          if path.is_file():
            path.touch()
        if delete:
          (device.finalized / ".git/lfs/objects" / unused).unlink(missing_ok=True)
      return run(cmd, cwd)

    digest = hashlib.sha256(b"unused").hexdigest()
    unused = f"{digest[:2]}/{digest[2:4]}/{digest}"
    (device.basedir / ".git/lfs/objects" / unused).parent.mkdir(parents=True)
    (device.basedir / ".git/lfs/objects" / unused).write_bytes(b"unused")
    commit = device.commit("2")
    monkeypatch.setattr(updated, "run", run_and_touch)
    device.update()
    assert device.installs_update
    device.reboot()
    device.check(device.basedir, commit)

  def test_modified_while_finalizing(self, device, monkeypatch):
    run = updated.run
    edits = [lambda: git(device.basedir, "config", "edited.here", "1")]

    def run_and_edit(cmd, cwd=None):
      if cwd == updated.FINALIZED and edits:
        edits.pop()()
      return run(cmd, cwd)

    monkeypatch.setattr(updated, "run", run_and_edit)
    commit = device.commit("2")
    with self.assertRaises(RuntimeError):
      device.update()
    assert not device.installs_update

    # the next round has it
    device.update()
    assert device.installs_update
    device.reboot()
    device.check(device.basedir, commit)

  def test_changes_branch_and_goes_back(self, device):
    first = device.commit("2")
    git(device.remote, "checkout", "-qb", "other")
    other = device.commit("3", submodule=True, model=True)
    device.add_models()

    device.update("other")
    device.check(device.finalized, other, "other")
    # another request before the first one is installed
    device.update("master")
    device.check(device.finalized, first)
    device.update("other")
    device.reboot()
    device.check(device.basedir, other, "other")

    # the remote goes back to an older commit
    git(device.remote, "reset", "-q", "--hard", "HEAD~1")
    device.update("other")
    device.reboot()
    device.check(device.basedir, first, "other")

  def test_nothing_new(self, device):
    updater = device.update()
    assert not device.finalized.exists() and not updater.update_available and not updater.update_ready

    device.commit("2")
    device.update()
    inode = device.finalized.stat().st_ino
    device.update()
    assert device.finalized.stat().st_ino == inode
    assert device.installs_update

  def test_back_to_running_version(self, device):
    running = git(device.basedir, "rev-parse", "HEAD")
    device.commit("2")
    device.update()
    assert device.installs_update
    git(device.remote, "reset", "-q", "--hard", running)
    updater = device.update()
    assert not device.installs_update and not updater.update_available and not updater.update_ready

  def test_restart_keeps_update(self, device):
    commit = device.commit("2")
    device.update()
    updater = device.update(start=False)
    assert updater.update_ready
    device.reboot()
    device.check(device.basedir, commit)

  def test_local_changes(self, device):
    # openpilot was modified since the overlay was made, so the update can't be installed
    device.commit("2")
    device.update()
    time.sleep(0.01)
    git(device.basedir, "commit", "--allow-empty", "-qm", "local")
    assert not device.installs_update
    updater = device.update(start=False)
    assert not updater.update_ready and not device.finalized.exists()

  def test_agnos_before_ready(self, device, monkeypatch):
    device.commit("2")
    device.update()
    commit = device.commit("3")
    ready = []
    monkeypatch.setattr(updated, "AGNOS", True)
    monkeypatch.setattr(updated, "handle_agnos_update", lambda: ready.append(device.installs_update))
    device.update()
    assert ready == [False]
    device.check(device.finalized, commit)

  def test_no_internet_keeps_update(self, device, monkeypatch):
    device.commit("2")
    device.update()
    device.remote.rename(device.root / "gone")

    class Stop(Exception):
      pass

    # one round of the main loop
    monkeypatch.setattr(updated, "system_time_valid", lambda: True)
    monkeypatch.setattr(updated.os, "setpgrp", lambda: None)
    sleeps = []

    def sleep(_, seconds):
      sleeps.append(seconds)
      if len(sleeps) == 2:
        raise Stop

    monkeypatch.setattr(updated.WaitTimeHelper, "sleep", sleep)
    with self.assertRaises(Stop):
      updated.main()
    assert Params().get("LastUpdateException") is not None
    assert Params().get_bool("UpdateAvailable")
    assert device.installs_update

  @parameterized.expand(["submodule", "lfs", "lfs_missing"])
  def test_broken_openpilot_is_not_up_to_date(self, broken):
    device = self._fixture("device")
    commit = git(device.basedir, "rev-parse", "HEAD")
    if broken == "submodule":
      git(device.basedir, "submodule", "deinit", "-f", "--all")
    elif broken == "lfs":
      (device.basedir / "model.onnx").write_text(git(device.basedir, "show", "HEAD:model.onnx") + "\n")
    else:
      (device.basedir / "model.onnx").unlink()
    device.update()
    device.check(device.finalized, commit)
    device.reboot()
    device.check(device.basedir, commit)

  def test_copies_when_links_fail(self, device, monkeypatch):
    def link(src, dst):
      raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(updated.os, "link", link)
    commit = device.commit("2", submodule=True, model=True)
    device.add_models()
    device.update()
    device.check(device.finalized, commit)

  @parameterized.expand(["basedir", "finalized", "merged"])
  def test_git_and_lfs_leave_the_other_tree_alone(self, changed):
    device = self._fixture("device")
    device.commit("2", submodule=True, model=True)
    device.add_models()
    device.update()
    device.commit("3", submodule=True, model=True)

    trees: dict[str, Path] = {"basedir": device.basedir, "finalized": device.finalized, "merged": device.root / "safe_staging/merged"}
    tree = trees.pop(changed)
    trees.pop("merged", None)  # shows what is in basedir

    def read_objects():
      return {p: (p.read_bytes(), p.stat().st_mode) for other in trees.values() for p in (other / ".git").rglob("*") if p.is_file()}

    before = read_objects()
    shutil.copytree(device.objects, tree / ".git/lfs/objects", dirs_exist_ok=True)
    for repo in (tree, tree / "sub_repo"):
      git(repo, "gc")
      git(repo, "repack", "-adf")
      git(repo, "fetch", "-q", "origin", "master")
      git(repo, "-c", "gc.auto=1", "gc", "--auto")
      git(repo, "reset", "-q", "--hard", "FETCH_HEAD")
      git(repo, "prune", "--expire=now")
      git(repo, "gc", "--prune=now", "--aggressive")
    os.utime(next((tree / ".git/lfs/objects").glob("??/??/*")), (0, 0))
    updated.run(["tools/lfs.sh", "pull"], str(tree))
    updated.run(["tools/lfs.sh", "prune"], str(tree))
    assert read_objects() == before

  @parameterized.expand([False, True])
  def test_killed(self, power_loss):
    """Kill the updater at its steps. The running openpilot and an update marked as ready are always complete"""
    device, monkeypatch = self._fixture("device"), self._fixture("monkeypatch")
    first = git(device.basedir, "rev-parse", "HEAD")
    commits = [first, device.commit("2", submodule=True, model=True)]
    device.add_models()

    def update_and_die(step: int) -> bool:
      pid = os.fork()
      if pid == 0:
        steps = 0

        def dies(func):

          def wrapped(*args, **kwargs):
            nonlocal steps
            steps += 1
            if steps == step:
              os.kill(os.getpid(), signal.SIGKILL)
            return func(*args, **kwargs)

          return wrapped

        monkeypatch.setattr(updated, "run", dies(updated.run))
        monkeypatch.setattr(updated.os, "sync", dies(os.sync))
        monkeypatch.setattr(updated, "link_or_copy", dies(updated.link_or_copy))
        device.update()
        os._exit(0)
      return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == -signal.SIGKILL

    step = 1 + power_loss * KILL_STRIDE // 2
    while update_and_die(step):
      assert git(device.basedir, "rev-parse", "HEAD") == first
      assert read_tree(device.basedir).items() >= device.trees[first].items()
      if power_loss:
        updated.dismount_overlay()
      if device.installs_update:
        ready = git(device.finalized, "rev-parse", "HEAD")
        assert ready in commits
        device.check(device.finalized, ready)
      if len(commits) % 2 == 0:
        # a new start finishes the update, and the next one is killed with an update ready
        device.update()
        device.check(device.finalized, commits[-1])
      commits.append(device.commit(str(len(commits) + 1)))
      step += KILL_STRIDE
    assert step > 50
    device.update()
    device.check(device.finalized, commits[-1])
