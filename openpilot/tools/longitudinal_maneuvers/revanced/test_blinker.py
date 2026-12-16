from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants as MC
from openpilot.tools.longitudinal_maneuvers.revanced.blinker import APPROACH_MIN_SIGNAL, BlinkerTiming, CONFIRM, LANE_HISTORY, PULSE_MEMORY
from openpilot.tools.longitudinal_maneuvers.revanced.maneuvers import DesireTracker

Desire = log.Desire


def simulate(command, fault='', force=True, approach=False):
  timing = BlinkerTiming(big=approach)
  tracker = DesireTracker()
  left = command in (Desire.turnLeft, Desire.keepLeft)
  keep = command in (Desire.keepLeft, Desire.keepRight)
  if force:
    # Separate gating from the classifier. A high score still needs same-side visual support.
    timing.weights.fill(0.)
    timing.weights[int(keep), -1] = 10.
  model = log.ModelDataV2.new_message()
  pred = np.zeros((MC.DESIRE_PRED_LEN, MC.DESIRE_LEN))
  pred[:, command] = .8 if keep else [.45, .8, .85, .9]
  if approach:
    timing.weights.fill(0.)
    timing.approach_weights.fill(0.)
    timing.approach_weights[0, -1] = 10.
    pred[:, command] = .85
    if fault == 'ambiguous':
      pred[:, 3-command] = .1
  if fault == 'lane':
    pred[:, Desire.laneChangeLeft if left else Desire.laneChangeRight] = .25
  elif fault == 'wrong':
    pred[:, command + (1 if left else -1)] = .9
  elif fault == 'weak':
    pred[:, command] = .3
  elif fault == 'uncertain':
    pred[:, command] = float('nan')
  pred[:, Desire.none] = np.maximum(0., 1. - pred.sum(axis=1))
  model.meta.desirePrediction = pred.ravel().tolist()

  car = SimpleNamespace(leftBlindspot=False, rightBlindspot=False, steeringPressed=False, steeringTorque=0.,
                        standstill=False, canValid=True, vEgo=20. if keep else 5.)
  pulses = []
  for i in range(-LANE_HISTORY-2, PULSE_MEMORY+30):
    model.frameId = i + 200 + int(fault == 'drop' and i >= 2)
    model.timestampEof = round(model.frameId * DT_MDL * 1e9)
    signal = i >= 0 and not (fault == 'cancel' and i >= 3)
    car.leftBlinker = signal and (left or fault == 'hazards')
    car.rightBlinker = signal and (not left or fault == 'hazards')
    car.leftBlindspot = fault == 'blocked' and left
    car.rightBlindspot = fault == 'blocked' and not left
    car.standstill = fault == 'stopped'
    car.steeringPressed = fault == 'nudge'
    car.canValid = fault != 'can'
    if fault == 'fast':
      car.vEgo = 16.
    if fault == 'slowing':
      car.vEgo = max(.0, 3. - i * DT_MDL * 2.)
    prior = Desire.laneChangeRight if fault == 'helper' and i == 3 else Desire.none
    active = fault != 'inactive' and not (fault == 'engage' and i < 2)
    desire = timing.select(car, prior, active, model.frameId, model.timestampEof)
    timing.observe(model, car.vEgo, not (fault == 'invalid' and i == 1))
    selected, age = tracker.update(desire, model.frameId, car, active)
    if desire:
      pulses.append((i, desire, selected, age))
  return pulses


@pytest.mark.parametrize('command', [Desire.turnLeft, Desire.turnRight, Desire.keepLeft, Desire.keepRight])
def test_single_command(command):
  assert simulate(command) == [(CONFIRM, command, command, 0)]
  assert simulate(command, force=False) == [(CONFIRM, command, command, 0)]


@pytest.mark.parametrize('fault', ['inactive', 'drop', 'can', 'invalid', 'cancel', 'hazards', 'blocked', 'stopped',
                                  'nudge', 'lane', 'weak', 'wrong', 'uncertain', 'engage'])
@pytest.mark.parametrize('command', [Desire.turnRight, Desire.keepLeft])
def test_veto(command, fault):
  assert not simulate(command, fault)


def test_lane_change_wins():
  assert simulate(Desire.keepRight, 'helper') == [(3, Desire.laneChangeRight, Desire.laneChangeRight, 0)]


@pytest.mark.parametrize('command', [Desire.turnLeft, Desire.turnRight])
def test_big_approach(command):
  assert simulate(command, approach=True) == [(APPROACH_MIN_SIGNAL, command, command, 0)]
  for fault in ('ambiguous', 'weak', 'wrong', 'fast', 'slowing', 'cancel', 'nudge', 'hazards', 'blocked', 'drop', 'invalid', 'lane', 'inactive'):
    assert not simulate(command, fault, approach=True)


def test_approach():
  assert not simulate(Desire.turnLeft, 'fast')
  assert not simulate(Desire.turnLeft, 'slowing')
