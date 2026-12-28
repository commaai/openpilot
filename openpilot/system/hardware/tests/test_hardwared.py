from unittest.mock import call, patch

from openpilot.common.test import OpenpilotTestCase
from openpilot.system.hardware import hardwared


class TestHardwared(OpenpilotTestCase):
  def test_offroad_temperature_alert_changes(self):
    alert = "Offroad_TemperatureTooHigh"
    with patch.dict(hardwared.prev_offroad_states, clear=True), patch.object(hardwared, "set_offroad_alert") as set_alert:
      for visible, temp in [(False, 60), (False, 61), (True, 90), (True, 90), (True, 91), (False, 70), (False, 69)]:
        hardwared.set_offroad_alert_if_changed(alert, visible, f"{temp:.1f}C")

      assert set_alert.call_args_list == [
        call(alert, False, None),
        call(alert, True, "90.0C"),
        call(alert, True, "91.0C"),
        call(alert, False, None),
      ]
