import itertools
from types import SimpleNamespace

import numpy as np

from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.modeld.modeld import gate_nav_inputs, get_desire_input

Desire = log.Desire


def car_state(speed_mph, left=False, right=False, torque=0.):
  return SimpleNamespace(vEgo=speed_mph * CV.MPH_TO_MS, leftBlinker=left, rightBlinker=right, steeringPressed=torque != 0.,
                         steeringTorque=torque, leftBlindspot=False, rightBlindspot=False)


def model_inputs(steps, route_active=False, lat_active=True):
  """The desire input the model gets on each frame, through the same steps as modeld."""
  DH, prev, out = DesireHelper(), np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32), []
  for CS in steps:
    DH.update(CS, lat_active, 1.0)
    vec = np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32)
    vec[DH.desire] = 1
    empty = np.zeros(1)
    gate_nav_inputs(empty, empty, empty, empty, vec, has_map=True, has_navigation=True, map_ok=route_active, nav_ok=route_active)
    vec[0] = 0
    out.append(get_desire_input(vec, prev))
    prev[:] = vec
  return np.array(out)


class TestDesireHelper(OpenpilotTestCase):
  def test_turn_is_held_with_the_blinker(self):
    for left, speed_mph, lat_active in itertools.product([True, False], [0., 10., 19.], [True, False]):
      with self.subTest(left=left, speed_mph=speed_mph, lat_active=lat_active):
        desire = Desire.turnLeft if left else Desire.turnRight
        off, on = car_state(speed_mph), car_state(speed_mph, left=left, right=not left)
        out = model_inputs([off] * 20 + [on] * 1200 + [off] * 20, lat_active=lat_active)
        assert (out[20:1220, desire] == 1).all()
        assert (out[:20] == 0).all() and (out[1220:] == 0).all()
        assert (np.delete(out, desire, axis=1) == 0).all()

  def test_no_turn_with_hazards_or_above_lane_change_speed(self):
    assert (model_inputs([car_state(5., left=True, right=True)] * 100) == 0).all()
    assert (model_inputs([car_state(25., left=True)] * 100) == 0).all()

  def test_route_replaces_the_blinker(self):
    assert (model_inputs([car_state(5., left=True)] * 100, route_active=True) == 0).all()

  def test_lane_change_is_one_pulse(self):
    steps = [car_state(40.)] * 5 + [car_state(40., left=True)] * 5 + [car_state(40., left=True, torque=1.)] * 40
    out = model_inputs(steps)
    assert out[:, Desire.laneChangeLeft].sum() == 1 and out.sum() == 1
