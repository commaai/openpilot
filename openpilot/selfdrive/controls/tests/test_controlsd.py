import math
from typing import Any, cast
from unittest.mock import patch

from opendbc.car.car_helpers import interfaces
from opendbc.car.structs import car
from opendbc.car.tesla.values import CAR as TESLA
from opendbc.car.toyota.values import CAR as TOYOTA
from opendbc.car.vehicle_model import VehicleModel
from opendbc.car.volkswagen.values import CAR as VOLKSWAGEN
from openpilot.cereal import log, messaging
from openpilot.common.realtime import DT_CTRL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.controlsd import Controls
from openpilot.selfdrive.controls.lib.latcontrol_angle import LatControlAngle, STEER_ANGLE_SATURATION_THRESHOLD
from openpilot.selfdrive.controls.lib.latcontrol_curvature import LatControlCurvature
from openpilot.selfdrive.controls.lib.latcontrol_torque import LatControlTorque
from openpilot.selfdrive.controls.lib.longcontrol import LongControl


class FakeSubMaster:
  def __init__(self):
    self.data: dict[str, Any] = {
      'carState': car.CarState.new_message(),
      'carOutput': car.CarOutput.new_message(),
      'selfdriveState': log.SelfdriveState.new_message(),
      'longitudinalPlan': log.LongitudinalPlan.new_message(),
      'lateralManeuverPlan': log.LateralManeuverPlan.new_message(),
      'lateralDelay': log.LateralDelay.new_message(),
      'lateralTorqueParameters': log.LateralTorqueParameters.new_message(),
      'vehicleParameters': log.VehicleParameters.new_message(),
      'modelV2': log.ModelDataV2.new_message(),
      'onroadEvents': [],
      'driverAssistance': log.DriverAssistance.new_message(),
      'driverMonitoringState': log.DriverMonitoringState.new_message(),
    }
    self.data['carState'].canValid = True
    self.data['carState'].vEgo = 20.0
    self.valid = dict.fromkeys(self.data, True)
    self.valid['lateralManeuverPlan'] = False
    self.updated = dict.fromkeys(self.data, False)
    self.logMonoTime = dict.fromkeys(self.data, 0)
    self.checks = dict.fromkeys(self.data, True)

  def __getitem__(self, key):
    return self.data[key]

  def all_checks(self, service_list=None):
    return all(self.checks.get(k, False) for k in (service_list or self.checks))


class FakePubMaster:
  def __init__(self):
    self.sent: dict[str, list[Any]] = {}

  def send(self, service, msg):
    self.sent.setdefault(service, []).append(msg)


def make_controls(car_name):
  ctrl = Controls.__new__(Controls)
  CP = interfaces[car_name].get_non_essential_params(car_name)
  ctrl.CP = CP.as_reader()
  ctrl.CI = interfaces[car_name](CP)
  sm, pm = FakeSubMaster(), FakePubMaster()
  ctrl.sm = cast(Any, sm)
  ctrl.pm = cast(Any, pm)
  ctrl.steer_limited_by_safety = False
  ctrl.lat_active_since_mono_time = 0
  ctrl.last_car_output_mono_time = 0
  ctrl.curvature = 0.0
  ctrl.desired_curvature = 0.0
  ctrl.calibrated_pose = None
  ctrl.LoC = LongControl(ctrl.CP)
  ctrl.VM = VehicleModel(ctrl.CP)
  if ctrl.CP.steerControlType == car.CarParams.SteerControlType.angle:
    ctrl.LaC = LatControlAngle(ctrl.CP, ctrl.CI, DT_CTRL)
  elif ctrl.CP.steerControlType == car.CarParams.SteerControlType.curvature:
    ctrl.LaC = LatControlCurvature(ctrl.CP, ctrl.CI, DT_CTRL)
  else:
    ctrl.LaC = LatControlTorque(ctrl.CP, ctrl.CI, DT_CTRL)

  seen_flags: list[bool] = []
  orig_update = ctrl.LaC.update

  def spy_update(*args, **kwargs):
    seen_flags.append(args[4])
    return orig_update(*args, **kwargs)

  ctrl.LaC.update = spy_update  # type: ignore[method-assign]
  return ctrl, sm, pm, seen_flags


def make_car_output(req: float, out: float, cc_time: int, *, angle: bool = False,
                    lat_active: bool = True, paired: bool = True, has_output: bool = True,
                    curvature_req: float = 0.0, curvature_out: float = 0.0):
  msg = car.CarOutput.new_message()
  if has_output:
    if angle:
      msg.actuatorsOutput.steeringAngleDeg = out
    else:
      msg.actuatorsOutput.torque = out
    msg.actuatorsOutput.curvature = curvature_out
  if paired:
    if angle:
      msg.actuatorsInput.steeringAngleDeg = req
    else:
      msg.actuatorsInput.torque = req
    msg.actuatorsInput.curvature = curvature_req
    msg.carControlMonoTime = cc_time
    msg.latActive = lat_active
  return messaging.log_from_bytes(msg.to_bytes(), car.CarOutput)


def step(ctrl: Controls, sm: FakeSubMaster, pm: FakePubMaster, active: bool = True) -> int:
  sm.data['selfdriveState'].enabled = active
  sm.data['selfdriveState'].active = active
  CC, lac_log = ctrl.state_control()
  ctrl.publish(CC, lac_log)
  return pm.sent['carControl'][-1].logMonoTime


class TestControlsSteerLimited(OpenpilotTestCase):
  def test_torque_ramp_clip_and_thresholds(self):
    ctrl, sm, pm, seen = make_controls(TOYOTA.TOYOTA_RAV4)
    with patch('openpilot.selfdrive.controls.controlsd.REPLAY', False):
      t0 = step(ctrl, sm, pm, active=True)
      assert seen[-1] is False

      for idx, (req, out, expected) in enumerate([
        (0.10, 0.10, False),
        (0.30, 0.15, True),
        (0.20, 0.195, False),
        (-0.20, -0.189, True),
        (math.nan, 0.10, False),
      ], start=1):
        sm.data['carOutput'] = make_car_output(req, out, t0)
        sm.updated['carOutput'] = True
        sm.logMonoTime['carOutput'] = t0 + idx * 10
        step(ctrl, sm, pm, active=True)
        assert seen[-1] is expected

  def test_angle_and_curvature_modes(self):
    ctrl, sm, pm, seen = make_controls(TESLA.TESLA_MODEL_Y)
    with patch('openpilot.selfdrive.controls.controlsd.REPLAY', False):
      t0 = step(ctrl, sm, pm, active=True)
      sm.data['carOutput'] = make_car_output(5.0, 5.0 - STEER_ANGLE_SATURATION_THRESHOLD, t0, angle=True)
      sm.updated['carOutput'] = True
      sm.logMonoTime['carOutput'] = t0 + 10
      step(ctrl, sm, pm, active=True)
      assert seen[-1] is False

      sm.data['carOutput'] = make_car_output(5.0, 5.0 - (STEER_ANGLE_SATURATION_THRESHOLD + 0.05), t0, angle=True)
      sm.logMonoTime['carOutput'] = t0 + 20
      step(ctrl, sm, pm, active=True)
      assert seen[-1] is True

    curv_ctrl, curv_sm, curv_pm, curv_seen = make_controls(VOLKSWAGEN.VOLKSWAGEN_ID4_MK2)
    with patch('openpilot.selfdrive.controls.controlsd.REPLAY', False):
      t0 = step(curv_ctrl, curv_sm, curv_pm, active=True)
      curv_sm.data['carOutput'] = make_car_output(0.0, 0.0, t0, curvature_req=0.05, curvature_out=0.0)
      curv_sm.updated['carOutput'] = True
      curv_sm.logMonoTime['carOutput'] = t0 + 10
      step(curv_ctrl, curv_sm, curv_pm, active=True)
      assert curv_seen[-1] is False

  def test_validity_freshness_future_invalid_ts_and_reengage_fence(self):
    ctrl, sm, pm, seen = make_controls(TOYOTA.TOYOTA_RAV4)
    with patch('openpilot.selfdrive.controls.controlsd.REPLAY', False):
      t0 = step(ctrl, sm, pm, active=True)

      sm.data['carOutput'] = make_car_output(0.30, 0.10, t0, paired=False)
      sm.updated['carOutput'] = True
      sm.logMonoTime['carOutput'] = t0 + 10
      step(ctrl, sm, pm, active=True)
      assert seen[-1] is False

      sm.data['carOutput'] = make_car_output(0.30, 0.10, t0, has_output=False)
      sm.logMonoTime['carOutput'] = t0 + 20
      step(ctrl, sm, pm, active=True)
      assert seen[-1] is False

      sm.checks['carOutput'] = False
      sm.data['carOutput'] = make_car_output(0.30, 0.10, t0)
      sm.logMonoTime['carOutput'] = t0 + 10_000
      step(ctrl, sm, pm, active=True)
      assert seen[-1] is False
      sm.checks['carOutput'] = True

      sm.logMonoTime['carOutput'] = t0 + 30
      step(ctrl, sm, pm, active=True)
      assert seen[-1] is True

      sm.updated['carOutput'] = False
      step(ctrl, sm, pm, active=True)
      assert seen[-1] is False

      sm.updated['carOutput'] = True
      sm.logMonoTime['carOutput'] = t0 + 30
      step(ctrl, sm, pm, active=True)
      assert seen[-1] is False

      sm.data['carOutput'] = make_car_output(0.30, 0.10, t0)
      sm.logMonoTime['carOutput'] = t0 + 40
      step(ctrl, sm, pm, active=True)
      assert seen[-1] is True

      sm.data['carState'].canValid = False
      step(ctrl, sm, pm, active=True)
      assert seen[-1] is False
      assert ctrl.lat_active_since_mono_time == 0
      sm.data['carState'].canValid = True

      t1 = step(ctrl, sm, pm, active=True)
      assert seen[-1] is False

      sm.data['carOutput'] = make_car_output(0.30, 0.10, t0)
      sm.logMonoTime['carOutput'] = t1 + 10
      step(ctrl, sm, pm, active=True)
      assert seen[-1] is False

      sm.data['carOutput'] = make_car_output(0.30, 0.10, t1)
      sm.logMonoTime['carOutput'] = t1 + 20
      step(ctrl, sm, pm, active=True)
      assert seen[-1] is True

      step(ctrl, sm, pm, active=False)
      assert seen[-1] is False
      assert ctrl.lat_active_since_mono_time == 0

  def test_replay_fence_uses_selfdrive_state_time(self):
    ctrl, sm, pm, seen = make_controls(TOYOTA.TOYOTA_RAV4)
    sm.logMonoTime['selfdriveState'] = 5000
    with patch('openpilot.selfdrive.controls.controlsd.REPLAY', True):
      step(ctrl, sm, pm, active=True)
      assert ctrl.lat_active_since_mono_time == 5000

      sm.data['carOutput'] = make_car_output(0.30, 0.10, 5001)
      sm.updated['carOutput'] = True
      sm.logMonoTime['carOutput'] = 5015
      step(ctrl, sm, pm, active=True)
      assert seen[-1] is True
