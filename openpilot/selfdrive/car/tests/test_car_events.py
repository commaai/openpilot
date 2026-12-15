from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.car_helpers import interfaces
from opendbc.car.ford.values import CAR as FORD
from opendbc.car.honda.values import CAR as HONDA
from openpilot.cereal import log
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.car.car_events import CarEvents


class TestCarEvents(OpenpilotTestCase):
  def test_longitudinal_lost(self):
    def alerts(CP, *, cruise=True, lost=True):
      CS = structs.CarState(vEgo=20., longitudinalLost=lost)
      CS.cruiseState.available = True
      CS.cruiseState.enabled = cruise
      CC = structs.CarControl(enabled=cruise)
      events = CarEvents(CP).update(CS.as_reader(), CS.as_reader(), CC.as_reader())
      return log.OnroadEvent.EventName.cruiseDisabled in events.names

    tron = FORD.FORD_F_150_MK14_5
    fp = gen_empty_fingerprint()
    fp[0][0x5A], fp[2][0x3D6] = 8, 16
    CP = interfaces[tron].get_params(tron, fp, [], True, False, False)
    for cruise in (True, False):
      assert alerts(CP, cruise=cruise)
      assert not alerts(CP, cruise=cruise, lost=False)

    assert not alerts(interfaces[tron].get_params(tron, fp, [], False, False, False))
    for model in (FORD.FORD_BRONCO_SPORT_MK1, HONDA.HONDA_CIVIC_2022):
      assert not alerts(interfaces[model].get_non_essential_params(model))
