import copy
import json
import os
import random
from unittest.mock import patch

from openpilot.common.test import OpenpilotTestCase
from openpilot.cereal import log, messaging
from openpilot.cereal.services import SERVICE_LIST
from opendbc.car.honda.interface import CarInterface as HondaCI
from opendbc.car.honda.values import CAR as HONDA
from opendbc.car.structs import car
from openpilot.cereal.messaging import SubMaster
from openpilot.common.basedir import BASEDIR
from openpilot.common.params import Params
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.selfdrived.events import Alert, EVENTS, ET, Events
from openpilot.selfdrive.selfdrived.alertmanager import set_offroad_alert
from openpilot.selfdrive.selfdrived.selfdrived import SelfdriveD
from openpilot.selfdrive.selfdrived.state import State, StateMachine
from openpilot.selfdrive.test.process_replay.process_replay import CONFIGS

AlertSize = log.SelfdriveState.AlertSize

OFFROAD_ALERTS_PATH = os.path.join(BASEDIR, "openpilot/selfdrive/selfdrived/alerts_offroad.json")

# TODO: add callback alerts
ALERTS = []
for event_types in EVENTS.values():
  for alert in event_types.values():
    ALERTS.append(alert)


class TestAlerts(OpenpilotTestCase):

  @classmethod
  def setup_class(cls):
    with open(OFFROAD_ALERTS_PATH) as f:
      cls.offroad_alerts = json.loads(f.read())

      # Create fake objects for callback
      cls.CS = car.CarState.new_message()
      cls.CP = car.CarParams.new_message()
      cfg = [c for c in CONFIGS if c.proc_name == 'selfdrived'][0]
      cls.sm = SubMaster(cfg.pubs)

  def test_events_defined(self):
    # Ensure all events in capnp schema are defined in events.py
    events = log.OnroadEvent.EventName.schema.enumerants

    for name, e in events.items():
      if not name.endswith("DEPRECATED"):
        fail_msg = f"{name} @{e} not in EVENTS"
        assert e in EVENTS.keys(), fail_msg

  def test_alert_sanity_check(self):
    for event_types in EVENTS.values():
      for event_type, a in event_types.items():
        # TODO: add callback alerts
        if not isinstance(a, Alert):
          continue

        if a.alert_size == AlertSize.none:
          assert len(a.alert_text_1) == 0
          assert len(a.alert_text_2) == 0
        elif a.alert_size == AlertSize.small:
          assert len(a.alert_text_1) > 0
          assert len(a.alert_text_2) == 0
        elif a.alert_size == AlertSize.mid:
          assert len(a.alert_text_1) > 0
          assert len(a.alert_text_2) > 0
        else:
          assert len(a.alert_text_1) > 0

        assert a.duration >= 0.

        if event_type not in (ET.WARNING, ET.PERMANENT, ET.PRE_ENABLE):
          assert a.creation_delay == 0.

  def test_offroad_alerts(self):
    params = Params()
    for a in self.offroad_alerts:
      # set the alert
      alert = copy.copy(self.offroad_alerts[a])
      set_offroad_alert(a, True)
      alert['extra'] = ''
      assert alert == params.get(a)

      # then delete it
      set_offroad_alert(a, False)
      assert params.get(a) is None

  def test_offroad_alerts_extra_text(self):
    params = Params()
    for i in range(50):
      # set the alert
      a = random.choice(list(self.offroad_alerts))
      alert = self.offroad_alerts[a]
      set_offroad_alert(a, True, extra_text="a"*i)

      written_alert = params.get(a)
      assert "a"*i == written_alert['extra']
      assert alert["text"] == written_alert['text']

  def test_big_model_failed_blocks_entry(self):
    events = Events()
    events.add(log.OnroadEvent.EventName.bigModelFailed)
    events.add(log.OnroadEvent.EventName.buttonEnable)
    assert events.contains(ET.NO_ENTRY)

    sm = StateMachine()
    enabled, active = sm.update(events)
    assert sm.state == State.disabled
    assert not enabled and not active
    assert ET.NO_ENTRY in sm.current_alert_types

  def test_big_model_failed_no_entry_and_fallback_e2e(self):
    Params().put_bool("ChestnutActive", True, block=True)
    CP = HondaCI.get_non_essential_params(HONDA.HONDA_CIVIC)
    CP.openpilotLongitudinalControl = True
    CP.passive = False

    now = [100.0]
    with patch("openpilot.selfdrive.selfdrived.selfdrived.time.monotonic", side_effect=lambda: now[0]):
      s = SelfdriveD(CP=CP)
      ss_sock = messaging.sub_sock("selfdriveState", conflate=True)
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
          m.deviceState.chestnutPresent = True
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
      frame = 0

      def _step(*, drop_model=False, button_enable=False, cruise_enabled=True):
        nonlocal frame
        now[0] += DT_CTRL
        cs = messaging.new_message("carState", valid=True)
        cs.carState.canValid = True
        cs.carState.vEgo = 20.0
        cs.carState.gearShifter = car.CarState.GearShifter.drive
        cs.carState.cruiseState.available = True
        cs.carState.cruiseState.enabled = cruise_enabled
        cs.carState.buttonEnable = button_enable
        car_state_pm.send("carState", cs)

        msgs = [
          templates[svc]
          for svc in active_services
          if not (drop_model and svc == "modelV2")
          and frame % max(1, round(100 / SERVICE_LIST[svc].frequency)) == 0
        ]
        with patch.object(s.sm, "update", side_effect=lambda timeout=0: s.sm.update_msgs(now[0], msgs)):
          s.step()
        frame += 1
        return messaging.recv_sock(ss_sock)

      for _ in range(55):
        _step()
      assert s.initialized and s.sm.seen["modelV2"] and s.sm.alive["modelV2"]

      # Drop modelV2 while chestnut_active is True, past both model timeout and big-model settling warmup
      for i in range(570):
        ss = _step(drop_model=True, button_enable=(i >= 55), cruise_enabled=(i != 300))
      assert s.big_model_active
      assert not ss.selfdriveState.engageable
      assert not ss.selfdriveState.enabled and not s.enabled
      assert log.OnroadEvent.EventName.bigModelFailed in s.events.names
      assert log.OnroadEvent.EventName.commIssue not in s.events.names

      # Small-model fallback recovery when modelV2 is alive and not enabled
      s.chestnut_active = False
      for _ in range(110):
        ss = _step(drop_model=False, button_enable=False)
      assert ss.selfdriveState.engageable
      assert log.OnroadEvent.EventName.bigModelFailed not in s.events.names

      ss = _step(drop_model=False, button_enable=True)
      assert s.state_machine.state == State.enabled
      assert ss.selfdriveState.enabled
