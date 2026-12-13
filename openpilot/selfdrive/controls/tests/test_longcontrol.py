from types import SimpleNamespace
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.longcontrol import LongControl, LongCtrlState, long_control_state_trans


class TestLongControlStateTransition(OpenpilotTestCase):

  def test_stay_stopped(self):
    active = True
    current_state = LongCtrlState.stopping
    next_state = long_control_state_trans(active, current_state,
                             should_stop=True, brake_pressed=False, cruise_standstill=False)
    assert next_state == LongCtrlState.stopping
    next_state = long_control_state_trans(active, current_state,
                             should_stop=False, brake_pressed=True, cruise_standstill=False)
    assert next_state == LongCtrlState.stopping
    next_state = long_control_state_trans(active, current_state,
                             should_stop=False, brake_pressed=False, cruise_standstill=True)
    assert next_state == LongCtrlState.stopping
    next_state = long_control_state_trans(active, current_state,
                             should_stop=False, brake_pressed=False, cruise_standstill=False)
    assert next_state == LongCtrlState.pid
    active = False
    next_state = long_control_state_trans(active, current_state,
                             should_stop=False, brake_pressed=False, cruise_standstill=False)
    assert next_state == LongCtrlState.off

  def test_engage(self):
    active = True
    current_state = LongCtrlState.off
    next_state = long_control_state_trans(active, current_state,
                             should_stop=True, brake_pressed=False, cruise_standstill=False)
    assert next_state == LongCtrlState.stopping
    next_state = long_control_state_trans(active, current_state,
                             should_stop=False, brake_pressed=True, cruise_standstill=False)
    assert next_state == LongCtrlState.stopping
    next_state = long_control_state_trans(active, current_state,
                             should_stop=False, brake_pressed=False, cruise_standstill=True)
    assert next_state == LongCtrlState.stopping
    next_state = long_control_state_trans(active, current_state,
                             should_stop=False, brake_pressed=False, cruise_standstill=False)
    assert next_state == LongCtrlState.pid


class TestFordLongControlAntiWindup(OpenpilotTestCase):
  def _make_lc(self, brand="ford"):
    cp = SimpleNamespace(
      brand=brand,
      stopAccel=-2.0,
      longitudinalTuning=SimpleNamespace(kiBP=[0.0], kiV=[0.5]),
    )
    return LongControl(cp)

  def test_ford_standstill_launch_and_post_stop_freeze_positive_integrator(self):
    lc = self._make_lc("ford")
    cs_launch = SimpleNamespace(vEgo=0.0, aEgo=0.0, standstill=True, brakePressed=False,
                                cruiseState=SimpleNamespace(standstill=False))
    for _ in range(80):
      lc.update(True, cs_launch, 1.0, False, (-3.5, 2.0))
    assert lc.pid.i <= 0.0

    # Stop achievement with lagging negative aEgo and a_target=0 must not wind positive i
    lc.pid.i = 0.25
    cs_stop = SimpleNamespace(vEgo=0.2, aEgo=-1.0, standstill=False, brakePressed=False,
                              cruiseState=SimpleNamespace(standstill=False))
    lc.update(True, cs_stop, 0.0, False, (-3.5, 2.0))
    assert lc.pid.i <= 0.0

  def test_ford_firm_braking_caps_normal_windup_but_keeps_emergency_authority(self):
    lc = self._make_lc("ford")
    cs_normal = SimpleNamespace(vEgo=15.0, aEgo=-0.8, standstill=False, brakePressed=False,
                                cruiseState=SimpleNamespace(standstill=False))
    # Normal hydraulic lag (error = -1.2 - (-0.8) = -0.4 > -0.8): caps pid.i near -0.20
    for _ in range(150):
      lc.update(True, cs_normal, -1.2, False, (-3.5, 2.0))
    assert lc.pid.i >= -0.21

    # Emergency shortfall (error = -2.5 - (-0.8) = -1.7 < -0.8): full integrator authority allowed
    for _ in range(100):
      lc.update(True, cs_normal, -2.5, False, (-3.5, 2.0))
    assert lc.pid.i < -0.35

    # Easing braking (error = -0.8 - (-1.4) = +0.6 > +0.15): negative integrator unwinds promptly
    i_before = lc.pid.i
    cs_ease = SimpleNamespace(vEgo=15.0, aEgo=-1.4, standstill=False, brakePressed=False,
                              cruiseState=SimpleNamespace(standstill=False))
    lc.update(True, cs_ease, -0.8, False, (-3.5, 2.0))
    assert lc.pid.i > i_before
