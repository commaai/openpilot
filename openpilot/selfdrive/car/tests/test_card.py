import time

from opendbc.car.interfaces import RadarInterfaceBase
from opendbc.car.mock.interface import CarInterface as MockCI
from opendbc.car.structs import CarParams, car

from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.car.card import Car


def _wait_for_controls_ready(params: Params, timeout: float = 2.0) -> bool:
  deadline = time.monotonic() + timeout
  while time.monotonic() < deadline:
    if params.get_bool("ControlsReady"):
      return True
    time.sleep(0.005)
  return False


class TestCard(OpenpilotTestCase):
  def test_passive_sets_controls_ready(self):
    cp = CarParams(brand='mock', dashcamOnly=True)
    c = Car(CI=MockCI(cp), RI=RadarInterfaceBase(cp))

    assert c.CP.passive is True
    assert c.CP.safetyConfigs[0].safetyModel == CarParams.SafetyModel.noOutput

    params = Params()
    cp_bytes = params.get("CarParams")
    assert cp_bytes is not None
    stored_cp = messaging.log_from_bytes(cp_bytes, car.CarParams)
    assert stored_cp.safetyConfigs[0].safetyModel == CarParams.SafetyModel.noOutput
    assert _wait_for_controls_ready(params)
    assert params.get_bool("ControlsReady", block=True) is True

  def test_active_defers_controls_ready(self):
    params = Params()
    params.put_bool("OpenpilotEnabledToggle", True, block=True)

    cp = CarParams(brand='mock')
    ci = MockCI(cp)
    assert ci.CC is not None
    c = Car(CI=ci, RI=RadarInterfaceBase(cp))

    assert not c.CP.passive
    time.sleep(0.05)
    assert not params.get_bool("ControlsReady")

    c.controls_update(car.CarState.new_message(), car.CarControl.new_message())
    assert _wait_for_controls_ready(params)
    assert params.get_bool("ControlsReady", block=True) is True
