from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib import longitudinal_planner
from openpilot.selfdrive.controls.lib.curve_speed import LIMITED_HOLD, LIMITED_MARGIN, LIMITED_TIME, CurveSpeed, CurveSpeedLimited, driven_plan
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.selfdrive.modeld.constants import ModelConstants

T = np.array(ModelConstants.T_IDXS)
PLAN_T = np.array([0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0])
SPEED = 20.0


def message(stock_yaw_rate=0.0, own_yaw_rate=None, stock_speed=SPEED):
  model = log.ModelDataV2.new_message()
  model.position.t = T.tolist()
  model.velocity.x = [stock_speed] * len(T)
  model.orientationRate.z = [stock_yaw_rate] * len(T)
  if own_yaw_rate is not None:
    model.parallaxPlan = {"t": PLAN_T.tolist(), "speed": [SPEED] * len(PLAN_T), "heading": np.degrees(own_yaw_rate * PLAN_T).tolist()}
  return model


def settle(model, a_e2e=0.0):
  curve_speed = CurveSpeed(DT_MDL)
  for _ in range(100):
    accel = curve_speed.update(model, 0.0, a_e2e, SPEED)
  return accel


class TestCurveSpeed:
  def test_own_plan_is_read(self):
    for yaw_rate in (-0.2, 0.2):
      t, speed, yaw = driven_plan(message(own_yaw_rate=yaw_rate, stock_speed=5.0))
      np.testing.assert_allclose(speed, SPEED)
      np.testing.assert_allclose(yaw[t < 10.0], yaw_rate, rtol=1e-3)

  def test_stock_plan_without_own_plan(self):
    _, speed, yaw = driven_plan(message(stock_yaw_rate=0.1, stock_speed=7.0))
    np.testing.assert_allclose(speed, 7.0)
    np.testing.assert_allclose(yaw, 0.1, rtol=1e-6)

  def test_slows_down_for_the_curve_in_the_own_plan(self):
    # 20 m/s at 0.3 rad/s is 6 m/s^2 sideways, over the 2.8 m/s^2 a curve is driven with
    assert settle(message(own_yaw_rate=0.3)) < -1.0
    assert settle(message(own_yaw_rate=-0.3)) < -1.0
    assert settle(message(stock_yaw_rate=0.3)) < -1.0

  def test_stock_plan_is_not_read_when_the_head_drives(self):
    assert settle(message(stock_yaw_rate=0.3, own_yaw_rate=0.0)) == 0.0


def shown(cuts, a_target=-1.0):
  limited = CurveSpeedLimited(DT_MDL)
  out = []
  for cut in cuts:
    limited.update(a_target + cut, a_target)
    out.append(limited.active)
  return out


class TestCurveSpeedLimited:
  WAIT = round(LIMITED_TIME / DT_MDL)
  HOLD = round(LIMITED_HOLD / DT_MDL)

  def test_on_and_off(self):
    active = shown([1.0] * 20 + [0.0] * 60)
    assert active.index(True) == self.WAIT - 1
    assert sum(active) == 20 - self.WAIT + 1 + self.HOLD - 1
    assert not active[-1]

  def test_small_or_short_is_not_shown(self):
    assert not any(shown([LIMITED_MARGIN - 0.05] * 100))
    assert not any(shown(([1.0] * (self.WAIT - 1) + [0.0]) * 20))

  def test_speeding_up_less_is_not_shown(self):
    assert not any(shown([1.0] * 100, a_target=0.5))

  def test_no_flicker(self):
    # around the margin for 10 s, over it for long enough about once a second
    active = shown(([LIMITED_MARGIN + 0.1] * self.WAIT + [LIMITED_MARGIN - 0.1] * (20 - self.WAIT)) * 10)
    assert np.count_nonzero(np.diff(active)) == 1


class Drive:
  """the planner at 20 m/s"""
  def __init__(self):
    with patch.object(longitudinal_planner, 'LongitudinalMpc') as mpc:
      self.planner = longitudinal_planner.LongitudinalPlanner(SimpleNamespace(openpilotLongitudinalControl=True))
    steps = len(longitudinal_planner.T_IDXS_MPC)
    mpc.return_value.configure_mock(v_solution=np.zeros(steps), a_solution=np.zeros(steps), j_solution=np.zeros(steps - 1), crash_cnt=0)

  def run(self, seconds, curve=False, model_accel=0.0, set_speed=30.0, gas=False, engaged=True, stop=False):
    """whether the icon's state was on at any time, and whether it is at the end"""
    model = message(own_yaw_rate=0.3 if curve else 0.0)
    model.action.desiredAcceleration = model_accel
    model.action.shouldStop = stop
    sm = {
      'carState': SimpleNamespace(vEgo=SPEED, aEgo=0.0, vCruise=set_speed * 3.6, standstill=False, gasPressed=gas),
      'selfdriveState': SimpleNamespace(personality=log.LongitudinalPersonality.standard, enabled=engaged),
      'controlsState': SimpleNamespace(forceDecel=False, longControlState=LongCtrlState.pid if engaged else LongCtrlState.off),
      'modelV2': model,
      'vehicleParameters': SimpleNamespace(roll=0.0),
      'radarState': None,
    }
    active = []
    for _ in range(round(seconds / DT_MDL)):
      self.planner.update(sm)
      active.append(self.planner.curve_speed_limited.active)
    return any(active), active[-1]


class TestPlannerCurveSpeedLimited:
  def test_curve(self):
    drive = Drive()
    assert drive.run(3) == (False, False)
    assert drive.run(3, curve=True) == (True, True)
    assert drive.run(6) == (True, False)

  def test_model_brakes_for_a_lead(self):
    assert Drive().run(5, model_accel=-2.0) == (False, False)

  def test_set_speed_slows(self):
    # 0.5 m/s^2 for the set speed. a gentle curve asks for less than that
    drive = Drive()
    drive.run(3, set_speed=15.0)
    drive.planner.curve_speed.update = lambda model, roll, a_e2e, v_ego: a_e2e - 0.4
    assert drive.run(3, set_speed=15.0, model_accel=0.0) == (False, False)

  def test_not_with_gas_a_stop_or_disengaged(self):
    for state in ({'gas': True}, {'stop': True}, {'engaged': False}):
      drive = Drive()
      assert drive.run(3, curve=True) == (True, True)
      assert drive.run(1, curve=True, **state) == (False, False)
