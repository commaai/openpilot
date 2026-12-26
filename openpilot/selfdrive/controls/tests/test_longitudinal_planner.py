import math

from opendbc.car.structs import car
from openpilot.cereal import messaging
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner, get_cruise_accel


def _make_msgs(v_cruise_ms, v_ego=15.0, desired_accel=2.0, force_decel=False):
  rs = messaging.new_message('radarState', valid=True)

  mv = messaging.new_message('modelV2', valid=True)
  mv.modelV2.init('leadsV3', 2)
  mv.modelV2.action.desiredAcceleration = desired_accel

  cs = messaging.new_message('carState', valid=True)
  cs.carState.vEgo = v_ego
  cs.carState.vCruise = float(v_cruise_ms * CV.MS_TO_KPH)

  ctrls = messaging.new_message('controlsState', valid=True)
  ctrls.controlsState.longControlState = LongCtrlState.pid
  ctrls.controlsState.forceDecel = force_decel

  ss = messaging.new_message('selfdriveState', valid=True)
  vp = messaging.new_message('vehicleParameters', valid=True)

  return [m.as_reader() for m in (rs, mv, cs, ctrls, ss, vp)]


class TestLongitudinalPlanner(OpenpilotTestCase):
  def test_cruise_recovers_after_nan_vcruise(self):
    sm = messaging.SubMaster(
      ['radarState', 'modelV2', 'carState', 'controlsState', 'selfdriveState', 'vehicleParameters'],
      poll='modelV2',
    )
    pm = messaging.PubMaster(['longitudinalPlan'])
    plan_sock = messaging.sub_sock('longitudinalPlan')
    planner = LongitudinalPlanner(car.CarParams(openpilotLongitudinalControl=True), init_v=15.0)

    def step(tick, v_cruise_ms, force_decel=False):
      sm.update_msgs(tick * DT_MDL, _make_msgs(v_cruise_ms, force_decel=force_decel))
      planner.update(sm)
      planner.publish(sm, pm)
      msg = messaging.recv_one_or_none(plan_sock)
      assert msg is not None
      return msg

    def assert_plan_finite(msg):
      lp = msg.longitudinalPlan
      self.assertTrue(msg.valid)
      self.assertTrue(math.isfinite(planner.a_cruise))
      self.assertTrue(math.isfinite(planner.output_a_target))
      self.assertTrue(math.isfinite(lp.aTarget))
      self.assertTrue(all(math.isfinite(a) for a in lp.accels))
      self.assertTrue(all(math.isfinite(v) for v in lp.speeds))

    step(1, 15.0)

    nan_msg = step(2, float('nan'))
    assert_plan_finite(nan_msg)

    recovery_msg = step(3, 15.0)
    assert_plan_finite(recovery_msg)
    # FirstOrderFilter(15.0) rounds down by 1 ULP to 14.999999999999998
    self.assertLessEqual(planner.a_cruise, 1e-12)
    self.assertLessEqual(planner.output_a_target, 1e-12)

    decel_msg = step(4, 15.0, force_decel=True)
    assert_plan_finite(decel_msg)
    self.assertLess(planner.a_cruise, 0.0)
    self.assertLess(planner.output_a_target, 0.0)
    self.assertLess(decel_msg.longitudinalPlan.aTarget, 0.0)

  def test_get_cruise_accel_recovers_from_nonfinite_prev(self):
    for a_cruise_prev, a_target_prev in ((float('nan'), 0.0), (float('nan'), float('nan')), (0.0, float('nan'))):
      with self.subTest(a_cruise_prev=a_cruise_prev, a_target_prev=a_target_prev):
        a_cruise = get_cruise_accel(15.0, 15.0, a_cruise_prev, a_target_prev, 0.05)
        self.assertTrue(math.isfinite(a_cruise))
        self.assertEqual(a_cruise, 0.0)
