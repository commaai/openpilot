from typing import Any, cast

from opendbc.car import structs
from opendbc.car.structs import car
from openpilot.cereal import messaging
from openpilot.common.realtime import Ratekeeper
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.car.card import Car


class FakeSubMaster:
  def __init__(self):
    self.frame = 1
    self.data: dict[str, Any] = {'carControl': car.CarControl.new_message(), 'onroadEvents': [], 'pandaStates': []}
    self.logMonoTime = {'carControl': 0}
    self.alive = {'carControl': True}
    self.checks = {'carControl': True}
    self.seen = {'onroadEvents': True}

  def __getitem__(self, key):
    return self.data[key]

  def all_alive(self, service_list=None):
    return all(self.alive.get(k, False) for k in (service_list or self.alive))

  def all_checks(self, service_list=None):
    return all(self.checks.get(k, False) for k in (service_list or self.checks))


class FakePubMaster:
  def __init__(self):
    self.messages: dict[str, list[Any]] = {}

  def send(self, service, msg):
    self.messages.setdefault(service, []).append(msg)


class FakeCarInterface:
  def __init__(self):
    self.outputs: list[float] = []

  def init(self, CP, can_recv, can_send):
    pass

  def apply(self, CC, now_nanos):
    out = structs.CarControl.Actuators()
    out.torque = self.outputs.pop(0) if self.outputs else CC.actuators.torque
    return out, []


def make_card():
  c = Car.__new__(Car)
  sm, pm, ci = FakeSubMaster(), FakePubMaster(), FakeCarInterface()
  c.sm = cast(Any, sm)
  c.pm = cast(Any, pm)
  c.CI = cast(Any, ci)
  c.CP = car.CarParams.new_message()
  c.rk = Ratekeeper(100, print_delay_threshold=None)
  c.can_rcv_cum_timeout_counter = 0
  c.can_log_mono_time = 0
  c.CC_prev = car.CarControl.new_message()
  c.CS_prev = car.CarState.new_message()
  c.initialized_prev = True
  c.last_actuators_output = structs.CarControl.Actuators()
  c.last_car_control_mono_time = 0
  return c, sm, pm, ci


class TestCardCarOutputPairing(OpenpilotTestCase):
  def test_pair_publish_skip_and_reapply(self):
    c, sm, pm, ci = make_card()
    CS = car.CarState.new_message()
    CS.canValid = True

    c.state_publish(CS, None)
    co = pm.messages['carOutput'][-1].carOutput
    assert not co._has('actuatorsInput')
    assert co.carControlMonoTime == 0
    assert not co.latActive

    cc = car.CarControl.new_message()
    cc.latActive = True
    cc.actuators.torque = 0.40
    sm.data['carControl'] = messaging.log_from_bytes(cc.to_bytes(), car.CarControl)
    sm.logMonoTime['carControl'] = 2000

    ci.outputs = [0.25, 0.35]
    c.controls_update(CS, sm['carControl'])
    c.state_publish(CS, None)
    co = pm.messages['carOutput'][-1].carOutput
    assert co._has('actuatorsInput')
    assert abs(co.actuatorsInput.torque - 0.40) < 1e-6
    assert abs(co.actuatorsOutput.torque - 0.25) < 1e-6
    assert co.carControlMonoTime == 2000
    assert co.latActive

    c.state_publish(CS, None)
    co = pm.messages['carOutput'][-1].carOutput
    assert not co._has('actuatorsInput')
    assert co.carControlMonoTime == 0
    assert abs(co.actuatorsOutput.torque - 0.25) < 1e-6

    c.controls_update(CS, sm['carControl'])
    c.state_publish(CS, None)
    co = pm.messages['carOutput'][-1].carOutput
    assert co.carControlMonoTime == 2000
    assert abs(co.actuatorsOutput.torque - 0.35) < 1e-6

  def test_invalid_source_clears_pairing(self):
    c, sm, pm, ci = make_card()
    CS = car.CarState.new_message()
    CS.canValid = True

    cc = car.CarControl.new_message()
    cc.latActive = True
    cc.actuators.torque = 0.50
    sm.data['carControl'] = messaging.log_from_bytes(cc.to_bytes(), car.CarControl)
    sm.logMonoTime['carControl'] = 3000
    sm.checks['carControl'] = False
    ci.outputs = [0.45]

    c.controls_update(CS, sm['carControl'])
    c.state_publish(CS, None)
    co = pm.messages['carOutput'][-1].carOutput
    assert not co._has('actuatorsInput')
    assert co.carControlMonoTime == 0
    assert abs(co.actuatorsOutput.torque - 0.45) < 1e-6
