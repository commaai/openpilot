from unittest.mock import call

from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
import openpilot.system.updated.updated as updated


class TestUpdated(OpenpilotTestCase):
  def setup_method(self):
    self.params = Params()
    self.params.put("UpdaterTargetBranch", "master", block=True)
    self.updater = updated.Updater()

  def _mock_git(self, mocker, head="a" * 40, branch="master"):
    def fake_run(cmd, cwd=None):
      if cmd[:2] == ["git", "rev-parse"]:
        if "--abbrev-ref" in cmd:
          return branch + "\n"
        if cmd[2:] == ["HEAD"]:
          return head + "\n"
      return ""

    return mocker.patch.object(updated, "run", side_effect=fake_run)

  def test_fetch_update_skips_when_up_to_date(self, mocker):
    mocker.patch.object(updated, "OVERLAY_MERGED", updated.BASEDIR)
    run = self._mock_git(mocker)
    finalize_update = mocker.patch.object(updated, "finalize_update")
    set_consistent_flag = mocker.patch.object(updated, "set_consistent_flag")
    self.updater.branches["master"] = "a" * 40

    self.updater.fetch_update()

    assert finalize_update.call_count == 0
    assert set_consistent_flag.call_count == 0
    assert [c.args[0] for c in run.call_args_list] == [
      ["git", "rev-parse", "HEAD"],
      ["git", "rev-parse", "--abbrev-ref", "HEAD"],
    ]
    assert self.params.get("UpdaterState") is None

  def test_fetch_update_runs_when_update_available(self, mocker):
    mocker.patch.object(updated, "OVERLAY_MERGED", updated.BASEDIR)
    run = self._mock_git(mocker)
    finalize_update = mocker.patch.object(updated, "finalize_update")
    set_consistent_flag = mocker.patch.object(updated, "set_consistent_flag")
    self.updater.branches["master"] = "b" * 40

    self.updater.fetch_update()

    assert finalize_update.call_count == 1
    assert call(False) in set_consistent_flag.call_args_list
    assert any(c.args[0][:2] == ["git", "fetch"] for c in run.call_args_list)
    assert self.params.get("UpdaterState") == "finalizing update..."

  def test_fetch_update_runs_on_branch_mismatch(self, mocker):
    mocker.patch.object(updated, "OVERLAY_MERGED", updated.BASEDIR)
    run = self._mock_git(mocker, branch="release3")
    finalize_update = mocker.patch.object(updated, "finalize_update")
    mocker.patch.object(updated, "set_consistent_flag")
    self.updater.branches["master"] = "a" * 40

    self.updater.fetch_update()

    assert finalize_update.call_count == 1
    assert any(c.args[0][:2] == ["git", "fetch"] for c in run.call_args_list)

  def test_fetch_update_runs_without_branch_info(self, mocker):
    mocker.patch.object(updated, "OVERLAY_MERGED", updated.BASEDIR)
    run = self._mock_git(mocker)
    finalize_update = mocker.patch.object(updated, "finalize_update")
    mocker.patch.object(updated, "set_consistent_flag")

    self.updater.fetch_update()

    assert finalize_update.call_count == 1
    assert any(c.args[0][:2] == ["git", "fetch"] for c in run.call_args_list)
