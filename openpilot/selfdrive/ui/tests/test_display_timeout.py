from types import SimpleNamespace
from unittest.mock import MagicMock

from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.ui import ui_state as ui

DT = 1 / 60


class TestDisplayTimeout(OpenpilotTestCase):
  def test_page_with_own_timeout(self, monkeypatch):
    """parked, the timeout closes a page with its own timeout: the display goes off once and stays off"""
    now = 100.0
    touches: list = []
    hardware = MagicMock()
    monkeypatch.setattr(ui, "PC", False)
    monkeypatch.setattr(ui, "HARDWARE", hardware)
    monkeypatch.setattr(ui, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(ui, "ui_state", SimpleNamespace(ignition=False, started=False))
    monkeypatch.setattr(ui, "gui_app", MagicMock(target_fps=60, mouse_events=touches))
    monkeypatch.setattr(ui.Device, "_start_brightness_thread", lambda _: None)

    device = ui.Device()
    # like NavigateLayout: shown with its own timeout, the timeout closes it and its hide_event ends the override
    device.set_override_interactive_timeout(30)
    device.add_interactive_timeout_callback(lambda: device.set_override_interactive_timeout(None))

    def run(seconds: float) -> list[bool]:
      nonlocal now
      hardware.set_display_power.reset_mock()
      for _ in range(round(seconds / DT)):
        now += DT
        device.update()
      return [call.args[0] for call in hardware.set_display_power.call_args_list]

    assert run(29) == []
    assert run(90) == [False]

    # a touch turns it on for the normal time
    touches.append(SimpleNamespace(left_down=True))
    assert run(DT) == [True]
    touches.clear()
    assert run(29) == []
    assert run(90) == [False]
