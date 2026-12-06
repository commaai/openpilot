from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.car_helpers import interfaces
from opendbc.car.ford.values import CAR as FORD, FordFlags
from opendbc.car.honda.values import CAR as HONDA
from openpilot.cereal import log
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.car.car_events import CarEvents

EventName = log.OnroadEvent.EventName


def ford_tron_params(alpha_long: bool) -> structs.CarParams:
  # a TRON F-150 (16-byte LateralMotionControl2 from the camera) with an automatic transmission
  fingerprint = gen_empty_fingerprint()
  fingerprint[0][0x5A] = 8
  fingerprint[2][0x3d6] = 16
  return interfaces[FORD.FORD_F_150_MK14_5].get_params(FORD.FORD_F_150_MK14_5, fingerprint, [], alpha_long, False, False)


def events(CP: structs.CarParams, v_ego: float, enabled: bool = False, longitudinal_lost: bool = False) -> set[int]:
  CS = structs.CarState(vEgo=v_ego, longitudinalLost=longitudinal_lost)
  CS.cruiseState.available = True
  CS.cruiseState.enabled = enabled
  CC = structs.CarControl(enabled=enabled)
  return set(CarEvents(CP).update(CS.as_reader(), CS.as_reader(), CC.as_reader()).names)


class TestFordTronLongitudinalEvents(OpenpilotTestCase):
  def setup_method(self):
    self.CP = ford_tron_params(True)

  def test_alert_on_lost_lead_cancel(self):
    assert EventName.cruiseDisabled in events(self.CP, 20., enabled=True, longitudinal_lost=True)
    assert EventName.cruiseDisabled not in events(self.CP, 20., enabled=True)

  def test_alert_on_both_options(self):
    # the timed copy: TRON with openpilot longitudinal, without the radar silence flag
    CP = ford_tron_params(True)
    CP.flags = (FordFlags.TRON | FordFlags.CANFD).value
    assert EventName.cruiseDisabled in events(CP, 20., enabled=True, longitudinal_lost=True)

  def test_nothing_with_toggle_off(self):
    CP = ford_tron_params(False)
    assert CP.flags & FordFlags.TRON.value and not CP.openpilotLongitudinalControl
    assert EventName.cruiseDisabled not in events(CP, 20., enabled=True, longitudinal_lost=True)

  def test_nothing_for_other_cars(self):
    # a Ford with its own radar (openpilot longitudinal, no radar silence) and another brand
    for car in (FORD.FORD_BRONCO_SPORT_MK1, HONDA.HONDA_CIVIC_2022):
      CP = interfaces[car].get_non_essential_params(car)
      assert EventName.cruiseDisabled not in events(CP, 20., enabled=True, longitudinal_lost=True), car
