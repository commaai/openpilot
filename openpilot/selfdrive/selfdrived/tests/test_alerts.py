import copy
import json
import os
import random

from openpilot.common.test import OpenpilotTestCase
from openpilot.cereal import log
from opendbc.car.structs import car
from openpilot.cereal.messaging import SubMaster
from openpilot.common.basedir import BASEDIR
from openpilot.common.params import Params
from openpilot.selfdrive.selfdrived.events import Alert, EVENTS, ET
from openpilot.selfdrive.selfdrived.alertmanager import set_offroad_alert
from openpilot.selfdrive.selfdrived.helpers import ExcessiveActuationType
from openpilot.selfdrive.test.process_replay.process_replay import CONFIGS
from openpilot.system.hardware.chestnut.status import ChestnutStatus
from openpilot.system.updated.updated import HOURS_NO_CONNECTIVITY_PROMPT, ROUTES_NO_CONNECTIVITY_MAX, Updater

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

  def test_offroad_alerts_extras(self, mocker):
    extras = {a: alert["extras"] for a, alert in self.offroad_alerts.items() if "extras" in alert}
    assert extras["Offroad_ExcessiveActuation"] == sorted(ExcessiveActuationType)

    params = Params()
    params.put("RouteCount", ROUTES_NO_CONNECTIVITY_MAX, block=True)
    params.put("UptimeOnroad", (HOURS_NO_CONNECTIVITY_PROMPT + 0.1) * 60 * 60, block=True)
    Updater().set_params(False, 1, None)
    assert params.get("Offroad_ConnectivityNeededPrompt")["extra"] == extras["Offroad_ConnectivityNeededPrompt"][-1]

    set_alert = mocker.Mock()
    for power in ({}, {"power_lost": True}, {"power_lost": True, "power_unavailable": True}, {"power_lost": True, "power_restored": True}):
      status = ChestnutStatus()
      vars(status).update(power, pcie_failed=True)
      status.update(True, "", [], False, False, None, None, set_alert)
    assert {c.args[2] for c in set_alert.call_args_list if c.args[0] == "Offroad_ChestnutPcieUnavailable"} == set(extras["Offroad_ChestnutPcieUnavailable"])
