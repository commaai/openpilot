from openpilot.common.test import OpenpilotTestCase
from openpilot.common.timeout import TimeoutException
import openpilot.selfdrive.test.process_replay.process_replay as pr


class TestProcessReplay(OpenpilotTestCase):
  def test_crash_times_out(self, mocker):
    mocker.patch("openpilot.system.ubloxd.ubloxd.main", side_effect=Exception)
    cfg = pr.get_process_config("ubloxd")
    cfg.timeout = 1
    with self.assertRaises(TimeoutException):
      pr.replay_process(cfg, [], disable_progress=True)  # no messages, so only the last flush waits
