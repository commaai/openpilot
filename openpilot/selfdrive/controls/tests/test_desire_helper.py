from types import SimpleNamespace

import pytest

from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper, LANE_CHANGE_SPEED_MIN

Desire = log.Desire
LaneChangeState = log.LaneChangeState
SLOW_MPH = [0, 5]
LANE_CHANGE_MPH = [10, 15, 25]


def run(speed_mph, left=True, nudge=False, blindspot=False, frames=20):
  helper = DesireHelper()
  desires = []
  for i in range(frames):
    pressed = nudge and i == 5
    # Driver steering torque is positive to the left.
    torque = (1. if left else -1.) if pressed else 0.
    car = SimpleNamespace(vEgo=speed_mph * CV.MPH_TO_MS, leftBlinker=left and i > 0, rightBlinker=not left and i > 0,
                          steeringPressed=pressed, steeringTorque=torque,
                          leftBlindspot=blindspot and left, rightBlindspot=blindspot and not left)
    helper.update(car, True, 1.)
    desires.append(helper.desire)
  return helper, desires


def test_minimum_speed():
  assert LANE_CHANGE_SPEED_MIN == pytest.approx(3.0)
  assert 5 * CV.MPH_TO_MS < LANE_CHANGE_SPEED_MIN < 10 * CV.MPH_TO_MS


@pytest.mark.parametrize('speed_mph', SLOW_MPH)
@pytest.mark.parametrize('left', [True, False])
def test_no_lane_change_below_minimum_speed(speed_mph, left):
  helper, desires = run(speed_mph, left, nudge=True)
  assert helper.lane_change_state == LaneChangeState.off
  assert set(desires) == {Desire.none}


@pytest.mark.parametrize('speed_mph', LANE_CHANGE_MPH)
@pytest.mark.parametrize('left', [True, False])
def test_blinker_only_waits_for_nudge(speed_mph, left):
  helper, desires = run(speed_mph, left)
  assert helper.lane_change_state == LaneChangeState.preLaneChange
  assert set(desires) == {Desire.none}


@pytest.mark.parametrize('speed_mph', LANE_CHANGE_MPH)
@pytest.mark.parametrize('left', [True, False])
def test_nudge_starts_lane_change(speed_mph, left):
  helper, desires = run(speed_mph, left, nudge=True)
  assert helper.lane_change_state == LaneChangeState.laneChangeStarting
  assert desires[5] == (Desire.laneChangeLeft if left else Desire.laneChangeRight)
  assert set(desires[:5]) == {Desire.none}


@pytest.mark.parametrize('speed_mph', LANE_CHANGE_MPH)
@pytest.mark.parametrize('left', [True, False])
def test_blindspot_blocks_nudge(speed_mph, left):
  helper, desires = run(speed_mph, left, nudge=True, blindspot=True)
  assert helper.lane_change_state == LaneChangeState.preLaneChange
  assert set(desires) == {Desire.none}


def run_slowing(speeds_mph, nudge_at):
  helper = DesireHelper()
  for i, speed_mph in enumerate(speeds_mph):
    car = SimpleNamespace(vEgo=speed_mph * CV.MPH_TO_MS, leftBlinker=i > 0, rightBlinker=False, steeringPressed=i == nudge_at,
                          steeringTorque=1. if i == nudge_at else 0., leftBlindspot=False, rightBlindspot=False)
    helper.update(car, True, 1.)
  return helper


def test_slowing_down_keeps_waiting_above_minimum_speed():
  helper = run_slowing([30, 25, 20, 15, 10, 8], nudge_at=5)
  assert helper.desire == Desire.laneChangeLeft


def test_slowing_below_minimum_speed_cancels():
  helper = run_slowing([30, 25, 20, 15, 10, 5, 2], nudge_at=6)
  assert helper.lane_change_state == LaneChangeState.off
  assert helper.desire == Desire.none
