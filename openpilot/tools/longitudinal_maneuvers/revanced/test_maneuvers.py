from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.tools.longitudinal_maneuvers.revanced.maneuvers import LaneEntry, LANE_FRAMES, MAX_ACTION_DELTA


def request(sign=-1, speed=20.):
  return SimpleNamespace(vEgo=speed, leftBlinker=sign == -1, rightBlinker=sign == 1,
                         leftBlindspot=False, rightBlindspot=False, steeringPressed=False, steeringTorque=0.)


def test_lane_entry_direction_duration_and_bounds():
  speed = 20.
  velocity = SimpleNamespace(x=[speed]*33, y=[0.]*33)
  for desire, sign in ((log.Desire.laneChangeLeft, -1), (log.Desire.laneChangeRight, 1)):
    entry = LaneEntry()
    model = SimpleNamespace(velocity=velocity, orientationRate=SimpleNamespace(z=[sign*.04]*33), action=SimpleNamespace(desiredCurvature=0.))
    for i in range(LANE_FRAMES + 2):
      model.frameId = i
      result = entry.update(0., 0., request(sign, speed), model, desire, True)
      if i < LANE_FRAMES:
        assert 0. < result * speed**2 * sign <= .200001
      else:
        assert result == 0.
    model.frameId += 1
    assert entry.update(0., 0., request(0), model, log.Desire.none, True) == 0.
    model.frameId += 1
    fit = sign * MAX_ACTION_DELTA / speed**2
    assert abs(entry.update(fit, fit, request(sign, speed), model, desire, True)) <= abs(fit)


@pytest.mark.parametrize('fault', ['inactive', 'drop', 'missing', 'nan', 'slow', 'direction', 'cancel', 'opposed', 'blocked', 'hazards'])
def test_lane_entry_requires_new_edge_after_fault(fault):
  tracker = LaneEntry()
  model = SimpleNamespace(velocity=SimpleNamespace(x=[20.]*33, y=[0.]*33), orientationRate=SimpleNamespace(z=[0.]*33),
                          action=SimpleNamespace(desiredCurvature=0.))
  for i in range(10):
    model.frameId = i + int(fault == 'drop' and i >= 2)
    fit = None if fault == 'missing' and i == 2 else 0.
    measured = np.nan if fault == 'nan' and i == 2 else 0.
    speed = 0. if fault == 'slow' and i == 2 else 20.
    desire = log.Desire.laneChangeRight if fault == 'direction' and i >= 2 else log.Desire.laneChangeLeft
    car = request(1 if desire == log.Desire.laneChangeRight else -1, speed)
    if i == 2:
      car.leftBlinker = fault != 'cancel'
      car.rightBlinker = fault == 'hazards'
      car.leftBlindspot = fault == 'blocked'
      car.steeringPressed = fault == 'opposed'
      car.steeringTorque = -1.
    result = tracker.update(fit, measured, car, model, desire, not (fault == 'inactive' and i == 2))
    if i >= 2:
      assert result == fit
    else:
      assert result < 0.


def test_confirmed_lane_change_uses_only_the_original_desire():
  helper = DesireHelper()
  entry = LaneEntry()
  car = SimpleNamespace(vEgo=20., leftBlindspot=False, rightBlindspot=False, standstill=False, canValid=True,
                        rightBlinker=False, steeringTorque=0.)
  model = log.ModelDataV2.new_message()
  model.velocity.x = [20.] * 33
  model.velocity.y = model.orientationRate.z = [0.] * 33
  for i in range(-1, 25):
    model.frameId = i + 100
    model.timestampEof = round(model.frameId * DT_MDL * 1e9)
    car.leftBlinker = i >= 0
    car.steeringPressed = i == 1
    car.steeringTorque = float(car.steeringPressed)
    desire = helper.desire
    assert desire == (log.Desire.laneChangeLeft if i >= 2 else log.Desire.none)
    curvature = entry.update(0., 0., car, model, desire, True)
    if 2 <= i < 22:
      assert curvature < 0.
    else:
      assert curvature == 0.
    helper.update(car, True, 1.)


def test_lane_feedback_fades_out():
  entry = LaneEntry()
  model = SimpleNamespace(velocity=SimpleNamespace(x=[15.]*33, y=[0.]*33), orientationRate=SimpleNamespace(z=[0.]*33),
                          action=SimpleNamespace(desiredCurvature=0.))
  for i in range(LANE_FRAMES):
    model.frameId = i
    result = entry.update(0., .001, request(1, 15.), model, log.Desire.laneChangeRight, True)
    if i * DT_MDL >= 1.:
      assert result == 0.
    else:
      assert result > 0.


def test_no_repeat_until_signal_clears():
  entry = LaneEntry()
  model = SimpleNamespace(velocity=SimpleNamespace(x=[20.]*33, y=[0.]*33), orientationRate=SimpleNamespace(z=[0.]*33),
                          action=SimpleNamespace(desiredCurvature=0.))
  for i in range(5):
    model.frameId = i
    desire = log.Desire.laneChangeLeft if i % 2 == 0 else log.Desire.none
    value = entry.update(0., 0., request(0 if i == 3 else -1), model, desire, True)
    assert (value < 0.) == (i in (0, 4))
