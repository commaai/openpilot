from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper, LANE_CHANGE_SPEED_MIN
from openpilot.selfdrive.modeld.constants import ModelConstants as MC
from openpilot.tools.longitudinal_maneuvers.revanced.blinker import BlinkerTiming, CONFIRM, LANE_HISTORY, PULSE_MEMORY, TURN_SPEED_MAX

Desire = log.Desire
NUDGE_FRAME = 2


def drive(speed_mph, nudge=False, blindspot=False):
  """Left blinker from frame 0. The helper's desire reaches the blinker logic one frame later, as in modeld."""
  helper = DesireHelper()
  timing = BlinkerTiming()
  # The turn score is always high, so only the gates decide.
  timing.weights.fill(0.)
  timing.weights[0, -1] = 10.
  model = log.ModelDataV2.new_message()
  pred = np.zeros((MC.DESIRE_PRED_LEN, MC.DESIRE_LEN))
  pred[:, Desire.turnLeft] = [.45, .8, .85, .9]
  pred[:, Desire.none] = 1. - pred.sum(axis=1)
  model.meta.desirePrediction = pred.ravel().tolist()

  outputs = []
  for i in range(-LANE_HISTORY-2, PULSE_MEMORY+30):
    pressed = nudge and i == NUDGE_FRAME
    car = SimpleNamespace(vEgo=speed_mph * CV.MPH_TO_MS, leftBlinker=i >= 0, rightBlinker=False, steeringPressed=pressed,
                          steeringTorque=1. if pressed else 0., leftBlindspot=blindspot, rightBlindspot=False,
                          standstill=False, canValid=True)
    model.frameId = i + 200
    model.timestampEof = round(model.frameId * DT_MDL * 1e9)
    desire = timing.select(car, helper.desire, True, model.frameId, model.timestampEof)
    timing.observe(model, car.vEgo, True)
    helper.update(car, True, 1.)
    if desire != Desire.none:
      outputs.append((i, desire))
  return outputs


def test_turn_threshold_unchanged():
  assert TURN_SPEED_MAX == pytest.approx(20 * CV.MPH_TO_MS)


@pytest.mark.parametrize('speed_mph', [5, 10, 15])
def test_blinker_only_turns_at_low_speed(speed_mph):
  assert drive(speed_mph) == [(CONFIRM, Desire.turnLeft)]


def test_blinker_only_no_turn_at_25_mph():
  assert drive(25) == []


@pytest.mark.parametrize('speed_mph', [10, 15, 25])
def test_nudge_gives_lane_change_not_turn(speed_mph):
  outputs = drive(speed_mph, nudge=True)
  assert outputs[0] == (NUDGE_FRAME + 1, Desire.laneChangeLeft)
  assert {desire for _, desire in outputs} == {Desire.laneChangeLeft}


def test_nudge_below_lane_change_speed_stays_a_turn():
  assert 5 * CV.MPH_TO_MS < LANE_CHANGE_SPEED_MIN
  # a nudge below the lane-change speed is not a lane change: the blinker still gives its single turn pulse
  assert [desire for _, desire in drive(5, nudge=True)] == [Desire.turnLeft]


@pytest.mark.parametrize('speed_mph', [5, 10, 15, 25])
def test_blindspot_blocks_turn_and_lane_change(speed_mph):
  assert drive(speed_mph, nudge=True, blindspot=True) == []
