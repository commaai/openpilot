"""Offline Parallax → planner → controls → Model Y packer. No sockets, Panda or CAN interface."""
from unittest.mock import patch

import numpy as np

from opendbc.can import CANParser
from opendbc.car import Bus, gen_empty_fingerprint
from opendbc.car.tesla.interface import CarInterface
from opendbc.car.tesla.values import CANBUS, CAR, DBC, CarControllerParams
from openpilot.cereal import log, messaging
from openpilot.common.realtime import DT_CTRL, DT_MDL
from openpilot.selfdrive.car import card
from openpilot.selfdrive.controls import controlsd
from openpilot.selfdrive.controls.lib.drive_helpers import clip_curvature
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
from openpilot.selfdrive.modeld.parallax.heads.head import Head
from openpilot.selfdrive.modeld.parallax.tests.test_modeld import simulated_messages

TICKS = round(DT_MDL / DT_CTRL)
STEERING = 'DAS_steeringControl'
LONGITUDINAL = 'DAS_control'


class MemoryParams(dict):
  def get(self, key, **kwargs):
    return super().get(key)

  def get_bool(self, key):
    return bool(self.get(key))

  def put(self, key, value, **kwargs):
    self[key] = value

  put_bool = put


class CapturedMessages(dict):
  """Transport only. Preserve production serialization boundaries, including sendcan."""
  def __init__(self):
    super().__init__()
    self.sock = {'sendcan': None}
    self.logMonoTime = {}
    self.valid = {'lateralManeuverPlan': False, 'driverAssistance': False}
    self.packet = None

  def all_checks(self):
    return True

  def all_alive(self, services):
    return all(name in self for name in services)

  def send(self, name, event):
    payload = event if isinstance(event, bytes) else event.to_bytes()
    with log.Event.from_bytes(payload) as message:
      assert message.which() == name
      self.logMonoTime[name] = message.logMonoTime
      if name == 'sendcan':
        assert message.valid
        self.packet = payload
      else:
        self[name] = getattr(message, name).as_builder()


def replay_can(events, speeds):
  # Model Y test fixture with the documented three-bit EPS firmware and longitudinal option.
  fingerprint = gen_empty_fingerprint()
  fingerprint[CANBUS.party][0x054] = 8  # DI_autonomyHealth
  platform = CAR.TESLA_MODEL_Y
  cp = CarInterface.get_params(platform, fingerprint, [], alpha_long=True, is_release=False, docs=False)
  params = MemoryParams(OpenpilotEnabledToggle=True)
  bus = CapturedMessages()
  with (
    patch.object(controlsd.cloudlog, 'disabled', True),
    patch.object(messaging, 'sub_sock', return_value=None),
    patch.object(messaging, 'PubMaster', return_value=bus),
    patch.object(messaging, 'SubMaster', return_value=bus),
    patch.object(card, 'Params', return_value=params),
    patch.object(controlsd, 'Params', return_value=params),
  ):
    device = card.Car(CI=CarInterface(cp), RI=CarInterface.RadarInterface(cp))
    controls = controlsd.Controls()

  assert not cp.passive and not cp.dashcamOnly and cp.openpilotLongitudinalControl
  planner = LongitudinalPlanner(cp, init_v=float(speeds[0]))
  parser = CANParser(DBC[platform][Bus.party], [(STEERING, 50), (LONGITUDINAL, 25)], CANBUS.party)
  for name in ('selfdriveState', 'controlsState', 'carState', 'carOutput', 'vehicleParameters', 'radarState',
               'lateralDelay', 'driverMonitoringState'):
    bus[name] = getattr(messaging.new_message(name), name)
  bus['onroadEvents'] = []
  bus['selfdriveState'].enabled = bus['selfdriveState'].active = True
  bus['vehicleParameters'].steerRatio = cp.steerRatio
  bus['vehicleParameters'].stiffnessFactor = 1.
  state = bus['carState']
  state.canValid = state.cruiseState.enabled = True
  state.vCruise = state.vCruiseCluster = 100.
  state.gearShifter = 'drive'
  records = {STEERING: [], LONGITUDINAL: []}
  previous_angle = previous_curve = 0.
  for frame, ((event, driving), speed) in enumerate(zip(events, speeds, strict=True)):
    assert event.which() == 'modelV2' and driving.which() == 'drivingModelData'
    assert event.modelV2.frameId == driving.drivingModelData.frameId
    state.vEgo = state.vEgoRaw = float(speed)
    state.standstill = bool(speed < .01)
    device.CI.CS.out = state.as_reader()
    bus.send('modelV2', event)
    planner.update(bus)
    planner.publish(bus, bus)
    assert bus['longitudinalPlan'].modelMonoTime == event.logMonoTime
    for substep in range(TICKS):
      tick = TICKS * frame + substep
      command, lateral = controls.state_control()
      controls.publish(command, lateral)
      assert bus['carControl'].latActive and bus['carControl'].longActive
      assert bus['controlsState'].lateralPlanMonoTime == event.logMonoTime
      assert bus['controlsState'].longitudinalPlanMonoTime == bus.logMonoTime['longitudinalPlan']
      current = bus['carControl'].actuators
      limited, _ = clip_curvature(speed, previous_curve, current.curvature, 0.)
      assert abs(current.curvature - limited) < 1.e-6
      previous_curve = current.curvature
      bus.packet = None
      device.can_log_mono_time = (tick + 1) * round(DT_CTRL * 1.e9)
      device.controls_update(state, bus['carControl'].as_reader())
      device.initialized_prev = True
      bus['carOutput'].actuatorsOutput = device.last_actuators_output
      assert bus.packet is not None
      with log.Event.from_bytes(bus.packet) as captured:
        frames = [(m.address, bytes(m.dat), m.src) for m in captured.sendcan]
        parser.update((device.can_log_mono_time, frames))
        for name, period in ((STEERING, CarControllerParams.STEER_STEP), (LONGITUDINAL, 4)):
          values = parser.vl_all[name]
          signal = 'DAS_steeringAngleRequest' if name == STEERING else 'DAS_accelMin'
          assert len(values[signal]) == int(tick % period == 0)
          if not values[signal]:
            continue
          decoded = parser.vl[name]
          value = decoded[signal]
          if name == STEERING:
            assert decoded['DAS_steeringControlType'] == 1
            assert abs(value + device.last_actuators_output.steeringAngleDeg) <= .051
            assert abs(value) <= CarControllerParams.ANGLE_LIMITS.STEER_ANGLE_MAX + .051
            assert abs(value - previous_angle) <= CarControllerParams.ANGLE_LIMITS.MAX_ANGLE_RATE + .101
            previous_angle = value
          else:
            expected = np.clip(current.accel, CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX)
            assert decoded['DAS_accState'] == 4 and not decoded['DAS_aebEvent']
            assert abs(value - expected) <= .0201
            assert abs(decoded['DAS_accelMax'] - max(expected, 0.)) <= .0201
          address = 1160 if name == STEERING else 697
          payload, = [data for addr, data, src in frames if addr == address and src == CANBUS.party]
          records[name].append((tick, value, payload))
  return records


def test_parallax_to_sendcan():
  # a fixed head output, so the test does not depend on what the weights say about a synthetic road
  with patch.object(Head, 'predict', return_value=np.array([-.5, 3., 0., 0., 0., 0.], np.float32)):
    active = list(simulated_messages(parallax=True))
  baseline = list(simulated_messages(parallax=False))
  speeds = np.full(len(active), 8.5)
  first = next(i for i, (a, b) in enumerate(zip(active, baseline, strict=True)) if a[0].modelV2.action.to_dict() != b[0].modelV2.action.to_dict())
  assert first == 30
  proposed = replay_can(active, speeds)
  previous = replay_can(baseline, speeds)
  for name in (STEERING, LONGITUDINAL):
    pairs = list(zip(proposed[name], previous[name], strict=True))
    assert all(a == b for a, b in pairs if a[0] < first * TICKS)
    assert any(a[1] != b[1] and a[2] != b[2] for a, b in pairs if a[0] >= first * TICKS)
