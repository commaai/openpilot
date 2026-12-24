import math
from types import SimpleNamespace

from openpilot.common.realtime import DT_CTRL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.latcontrol_angle import LatControlAngle


class _FakeVM:
  def get_steer_from_curvature(self, curvature, v_ego, roll):
    return curvature * 50.0


def _make_controller():
  cp = SimpleNamespace(brand="ford", steerLimitTimer=1.0)
  return LatControlAngle(cp, None, DT_CTRL)


class TestLatControlAngle(OpenpilotTestCase):
  def test_normal_lagged_turn_entry_does_not_false_saturate(self):
    ctrl = _make_controller()
    vm = _FakeVM()
    params = SimpleNamespace(roll=0.0, angleOffsetDeg=0.0)
    lat_delay = 0.40
    tau = min(0.12, 0.45 * lat_delay)
    dead_time = lat_delay - tau
    des_hist: list[float] = []
    actual_deg = 0.0

    # Smooth ramp to 25 deg over 1.2 s with a healthy FOPDT EPS plant matching lat_delay
    saturated_any = False
    for step in range(180):
      t = step * DT_CTRL
      des_curv = -0.0087 * min(1.0, t / 1.2)
      des_deg = math.degrees(vm.get_steer_from_curvature(-des_curv, 20.0, 0.0))
      des_hist.append(des_deg)
      d_idx = min(len(des_hist) - 1, int(round(dead_time / DT_CTRL)))
      actual_deg += (1.0 - math.exp(-DT_CTRL / tau)) * (des_hist[-1 - d_idx] - actual_deg)
      cs = SimpleNamespace(vEgo=20.0, steeringAngleDeg=actual_deg, steeringPressed=False)
      _, _, angle_log = ctrl.update(True, cs, vm, params, False, des_curv, False, lat_delay)
      saturated_any |= angle_log.saturated
    self.assertFalse(saturated_any)

  def test_real_eps_wall_still_reports_saturation(self):
    ctrl = _make_controller()
    vm = _FakeVM()
    params = SimpleNamespace(roll=0.0, angleOffsetDeg=0.0)
    # Desired angle is ~25 deg while wheel is genuinely pinned at 10 deg for > steerLimitTimer (1.0 s)
    saturated = False
    for _ in range(150):
      cs = SimpleNamespace(vEgo=20.0, steeringAngleDeg=10.0, steeringPressed=False)
      _, _, angle_log = ctrl.update(True, cs, vm, params, False, -0.0087, False, 0.35)
      saturated |= angle_log.saturated
    self.assertTrue(saturated)


if __name__ == "__main__":
  import unittest
  unittest.main()
