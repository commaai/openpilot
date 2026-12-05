from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from opendbc.car.can_definitions import CanData
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.car.card import Car
from openpilot.system.hardware.hardwared import ECU_TEARDOWN_TIMEOUT, check_offroad_teardown


class TestEcuTeardown(OpenpilotTestCase):
  def test_card_teardown_completes_the_offroad_transition(self):
    params = Params()
    params.put_bool("ControlsReady", True, block=True)
    waiting, deadline = check_offroad_teardown(params, False, True, None)
    assert waiting and deadline is not None
    assert params.get_bool("CarEcuTeardownRequested")

    card = Car.__new__(Car)
    card.params = params
    card.CP = SimpleNamespace(passive=False)
    card.sm = MagicMock()
    card.state_update = Mock(return_value=(None, None))
    card.state_publish = Mock()
    card.controls_update = Mock()
    card.ecu_teardown_requested = True
    card.ecu_teardown_started = False
    can_recv, can_send = Mock(), Mock()
    card.can_callbacks = can_recv, can_send
    frame = CanData(0x700, b"\x00" * 8, 0)

    def deinit(cp, recv, send):
      assert cp is card.CP and recv is can_recv
      assert params.get_bool("ControlsReady")
      send([frame])

    card.CI = Mock()
    card.CI.deinit.side_effect = deinit
    with patch("openpilot.selfdrive.car.card.time.sleep"):
      card.step()
    can_send.assert_called_once_with([frame])
    assert not params.get_bool("ControlsReady")
    assert check_offroad_teardown(params, True, True, deadline) == (False, None)

    card.ecu_teardown_requested = False
    card.step()
    card.CI.deinit.assert_called_once()
    card.controls_update.assert_not_called()

  def test_teardown_wait_is_bounded_and_requires_ignition(self):
    params = Params()
    assert check_offroad_teardown(params, False, True, None) == (False, None)
    params.put_bool("ControlsReady", True, block=True)
    assert check_offroad_teardown(params, False, False, None) == (False, None)
    assert not params.get_bool("CarEcuTeardownRequested")

    with patch("openpilot.system.hardware.hardwared.time.monotonic", return_value=10):
      assert check_offroad_teardown(params, False, True, None) == (True, 10 + ECU_TEARDOWN_TIMEOUT)
      assert check_offroad_teardown(params, True, True, 10) == (False, None)
      assert check_offroad_teardown(params, False, False, 11) == (False, None)
