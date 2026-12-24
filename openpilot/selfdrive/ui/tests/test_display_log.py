from types import SimpleNamespace
from unittest.mock import MagicMock

from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.ui import ui_state as ui


class Home:
  pass


class Search:
  text = "a private text"


class TestDisplayLog(OpenpilotTestCase):
  def test_logged_on_change(self, monkeypatch):
    log, app = MagicMock(), MagicMock(target_fps=60, mouse_events=[])
    monkeypatch.setattr(ui, "PC", False)
    monkeypatch.setattr(ui, "HARDWARE", MagicMock())
    monkeypatch.setattr(ui, "cloudlog", log)
    monkeypatch.setattr(ui, "ui_state", SimpleNamespace(ignition=False, started=False))
    monkeypatch.setattr(ui, "gui_app", app)
    monkeypatch.setattr(ui.Device, "_start_brightness_thread", lambda _: None)
    device = ui.Device()

    for page, timeout in ((Home(), 30), (Search(), 30), (Search(), -1), (Home(), 30)):
      app.get_active_widget.return_value = page
      device.set_override_interactive_timeout(timeout)
      for _ in range(3):
        device.update()

    assert [call.args[0] for call in log.info.call_args_list] == [
      "display on, page Home", "display on, page Search", "display off, page Search", "display on, page Home"]
