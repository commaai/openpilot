import json
import tempfile
from pathlib import Path

from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.ui.installer import installer


class TestInstaller(OpenpilotTestCase):
  def _install(self, files: dict[str, str]) -> Path:
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    for name, content in files.items():
      path = Path(tmp.name) / name
      path.parent.mkdir(parents=True, exist_ok=True)
      path.write_text(content)
    return Path(tmp.name)

  def test_migrate_branch(self):
    for device, branch, expected in (
      ("tici", "nightly", "release-tici"),
      ("tici", "master", "master-tici"),
      ("tizi", "release3", "release-tizi"),
      ("mici", "release3-staging", "release-mici-staging"),
      ("mici", "nightly", "nightly"),
      ("mici", "my-branch", "my-branch"),
      ("unknown", "release3", "release3"),
    ):
      assert installer.migrate_branch(branch, device) == expected

  def test_git_progress(self):
    assert installer.parse_git_progress("Receiving objects:   0% (1/3734)") == 0
    assert installer.parse_git_progress("Receiving objects: 100% (3734/3734), 1.00 GiB | 9.00 MiB/s, done.") == 73
    assert installer.parse_git_progress("Resolving deltas:  50% (1/2)") == 74
    assert installer.parse_git_progress("Updating files: 100% (3/3), done.") == 80
    assert installer.parse_git_progress("remote: Compressing objects:  74% (2482/3353)") is None

  def test_agnos_progress(self):
    partitions = [{"name": "xbl", "size": 10}, {"name": "boot", "size": 40}, {"name": "system", "size": 50}]
    assert installer.parse_agnos_progress("Installing xbl: 100\n", partitions) == 10
    assert installer.parse_agnos_progress("Installing system: 50\n", partitions) == 75
    assert installer.parse_agnos_progress("Installing other: 50\n", partitions) is None
    assert installer.parse_agnos_progress("INFO:agnos:Already flashed xbl\n", partitions) is None

  def test_agnos_manifest(self):
    launch_env = 'if [ -z "$AGNOS_VERSION" ]; then\n  export AGNOS_VERSION="2"\nfi\n'
    old, new = "system/hardware/tici/agnos.json", "openpilot/system/hardware/comma/agnos.json"

    install = self._install({"launch_env.sh": launch_env, old: "[]"})
    assert installer.get_agnos_manifest(install, "1") == install / old
    assert installer.get_agnos_manifest(install, "2") is None
    install = self._install({"launch_env.sh": launch_env, old: "[]", new: "[]"})
    assert installer.get_agnos_manifest(install, "1") == install / new

    # forks that don't manage AGNOS
    assert installer.get_agnos_manifest(self._install({}), "1") is None
    assert installer.get_agnos_manifest(self._install({"launch_env.sh": ""}), "1") is None
    assert installer.get_agnos_manifest(self._install({"launch_env.sh": launch_env}), "1") is None

  def test_this_checkout(self):
    root = Path(__file__).parents[4]
    manifest = installer.get_agnos_manifest(root, "0")
    assert manifest is not None
    partitions = json.loads(manifest.read_text())
    assert installer.parse_agnos_progress(f"Installing {partitions[-1]['name']}: 100", partitions) == 100
