import time
from unittest.mock import MagicMock

from opendbc.car.structs import car
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.system.manager import process
from openpilot.system.manager.process import NativeProcess, ensure_running


class TestProcessDeath(OpenpilotTestCase):
  def _errors(self, monkeypatch, command: str, stop: bool = False) -> list[str]:
    log = MagicMock()
    monkeypatch.setattr(process, "cloudlog", log)
    proc = NativeProcess("test", "", ["sh", "-c", command], lambda started, params, CP: started)
    for i in range(30):
      ensure_running({"test": proc}.values(), not (stop and i > 10), Params(), car.CarParams.new_message())
      time.sleep(0.01)
    proc.stop()
    return [call.args[0] for call in log.error.call_args_list]

  def test_exit_code(self, monkeypatch):
    assert self._errors(monkeypatch, "exit 3") == ["test died, exit code 3"]

  def test_signal(self, monkeypatch):
    assert self._errors(monkeypatch, "kill -9 $$") == ["test died, exit code -9"]

  def test_running_and_stopped(self, monkeypatch):
    assert self._errors(monkeypatch, "exec sleep 10") == []
    assert self._errors(monkeypatch, "exec sleep 10", stop=True) == []
