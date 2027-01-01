from unittest.mock import patch

from opendbc.car.honda.interface import CarInterface as HondaCI
from opendbc.car.honda.values import CAR as HONDA
from opendbc.car.structs import car
from openpilot.cereal import log, messaging
from openpilot.cereal.services import SERVICE_LIST
from openpilot.common.params import Params
from openpilot.common.realtime import DT_CTRL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.selfdrived.selfdrived import SelfdriveD

ButtonType = car.CarState.ButtonEvent.Type
EventName = log.OnroadEvent.EventName


class TestSelfdriveD(OpenpilotTestCase):
  def test_stale_carstate_clears_transient_buttons_e2e(self):
    Params().put("LongitudinalPersonality", 2, block=True)
    CP = HondaCI.get_non_essential_params(HONDA.HONDA_CIVIC)
    CP.openpilotLongitudinalControl = True
    CP.passive = False

    s = SelfdriveD(CP=CP)
    car_state_pm = messaging.PubMaster(["carState"])
    active_services = [svc for svc in s.sm.services if svc not in s.sm.ignore_alive and SERVICE_LIST[svc].frequency > 0]

    def _build_sm_msg(svc: str):
      if svc == "pandaStates":
        m = messaging.new_message("pandaStates", 1, valid=True)
        m.pandaStates[0].safetyModel = CP.safetyConfigs[0].safetyModel
        m.pandaStates[0].safetyParam = CP.safetyConfigs[0].safetyParam
        m.pandaStates[0].controlsAllowed = True
        return m.as_reader()
      m = messaging.new_message(svc, valid=True)
      if svc == "deviceState":
        m.deviceState.freeSpacePercent = 50
        m.deviceState.memoryUsagePercent = 30
      elif svc == "extrinsicsCalibration":
        m.extrinsicsCalibration.calStatus = log.ExtrinsicsCalibration.Status.calibrated
        m.extrinsicsCalibration.rpyCalib = [0.0, 0.0, 0.0]
      elif svc == "deviceMotion":
        m.deviceMotion.posenetOK = True
        m.deviceMotion.inputsOK = True
      elif svc == "vehicleParameters":
        m.vehicleParameters.valid = True
      return m.as_reader()

    templates = {svc: _build_sm_msg(svc) for svc in active_services}
    now = 100.0
    frame = 0

    def _send_car_state(*, gas_pressed=False, button_enable=False, button_events=()):
      cs = messaging.new_message("carState", valid=True)
      cs.carState.canValid = True
      cs.carState.vEgo = 20.0
      cs.carState.gearShifter = car.CarState.GearShifter.drive
      cs.carState.cruiseState.available = True
      cs.carState.cruiseState.enabled = True
      cs.carState.gasPressed = gas_pressed
      cs.carState.buttonEnable = button_enable
      cs.carState.buttonEvents = list(button_events)
      car_state_pm.send("carState", cs)

    def _step():
      nonlocal now, frame
      now += DT_CTRL
      msgs = [
        templates[svc]
        for svc in active_services
        if frame % max(1, round(100 / SERVICE_LIST[svc].frequency)) == 0
      ]
      with patch.object(s.sm, "update", side_effect=lambda timeout=0: s.sm.update_msgs(now, msgs)):
        s.step()
      frame += 1

    for _ in range(55):
      _send_car_state()
      _step()
    assert s.initialized
    assert s.personality == 2

    buttons = [
      {"type": ButtonType.gapAdjustCruise, "pressed": False},
      {"type": ButtonType.cancel, "pressed": True},
    ]

    # Step 1: fresh carState with buttonEnable + gapAdjustCruise release + cancel
    _send_car_state(gas_pressed=True, button_enable=True, button_events=buttons)
    _step()
    assert s.personality == 1
    assert EventName.personalityChanged in s.events.names
    assert EventName.buttonEnable in s.events.names
    assert EventName.buttonCancel in s.events.names
    assert s.CS_prev.canValid and s.CS_prev.gasPressed

    # Steps 2-3: carState timeout (no message sent -> recv_one returns None)
    for _ in range(2):
      _step()
      assert s.personality == 1
      assert EventName.personalityChanged not in s.events.names
      assert EventName.buttonEnable not in s.events.names
      assert EventName.buttonCancel not in s.events.names
      assert s.CS_prev.canValid and s.CS_prev.gasPressed
      assert EventName.gasPressedOverride in s.events.names

    # Step 4: fresh carState triggers button events and personality decrement normally
    _send_car_state(gas_pressed=True, button_enable=True, button_events=buttons)
    _step()
    assert s.personality == 0
    assert EventName.personalityChanged in s.events.names
    assert EventName.buttonEnable in s.events.names
    assert EventName.buttonCancel in s.events.names
