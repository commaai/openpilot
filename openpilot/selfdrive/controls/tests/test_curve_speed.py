import numpy as np

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.curve_speed import CurveSpeed, driven_plan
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
