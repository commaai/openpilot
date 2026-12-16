from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.cereal import log, messaging
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.modeld.modeld import model_submaster
from openpilot.tools.longitudinal_maneuvers.revanced.lateral import EDGE_END, MAX_ACTION_DELTA, LateralFit, design, predict, scale
from openpilot.tools.longitudinal_maneuvers.revanced.live import INPUT_WIDTH
from openpilot.tools.longitudinal_maneuvers.revanced.maneuvers import DesireTracker
from openpilot.tools.longitudinal_maneuvers.revanced.wheel_fit import WARMUP

Desire = log.Desire


def request(sign=-1):
  return SimpleNamespace(vEgo=20., leftBlinker=sign == -1, rightBlinker=sign == 1,
                         leftBlindspot=False, rightBlindspot=False, steeringPressed=False, steeringTorque=0.)


@pytest.mark.parametrize('fault', ['inactive', 'drop', 'nan', 'slow', 'direction', 'cancel', 'opposed', 'blocked', 'hazards'])
def test_interruption_requires_new_edge(fault):
  tracker = DesireTracker()
  for i in range(8):
    frame = i + int(fault == 'drop' and i >= 2)
    desire = Desire.laneChangeRight if fault == 'direction' and i >= 2 else Desire.laneChangeLeft
    car = request(1 if desire == Desire.laneChangeRight else -1)
    if i == 2:
      if fault in ('slow', 'nan'):
        car.vEgo = 0. if fault == 'slow' else np.nan
      car.leftBlinker = fault != 'cancel'
      car.rightBlinker = fault == 'hazards'
      car.leftBlindspot = fault == 'blocked'
      car.steeringPressed = fault == 'opposed'
      car.steeringTorque = -1.
    expected = (desire, i) if i < 2 else (Desire.none, 0)
    assert tracker.update(desire, frame, car, not (fault == 'inactive' and i == 2)) == expected


def test_modeld_control_checks_at_camera_rate(monkeypatch):
  monkeypatch.setenv('SIMULATION', '0')
  monkeypatch.setattr(messaging, 'sub_sock', lambda *args, **kwargs: None)
  sm = model_submaster()
  services = ['carState', 'carControl', 'controlsState']
  msgs = [messaging.new_message(s, valid=True).as_reader() for s in services]
  assert not sm.all_checks(services)
  for i in range(21):
    sm.update_msgs(1. + i * DT_MDL, msgs)
  assert sm.all_checks(services)
  sm.update_msgs(2. + DT_MDL, [messaging.new_message('carState', valid=False).as_reader(), *msgs[1:]])
  assert not sm.all_checks(services)
  sm.update_msgs(2. + 2 * DT_MDL, msgs)
  assert sm.all_checks(services)
  sm.update_msgs(2. + 5 * DT_MDL, msgs[1:])
  assert not sm.all_checks(services)


def test_same_frame_as_model_input():
  helper = DesireHelper()
  tracker = DesireTracker()
  for i in range(65):
    car = request(-1 if i > 0 else 0)
    car.steeringPressed = i == 2
    car.steeringTorque = float(car.steeringPressed)
    # Model inference uses the previous update, including the final frame before completion.
    expected = (Desire.laneChangeLeft, i - 3) if 3 <= i <= 60 else (Desire.none, 0)
    assert tracker.update(helper.desire, i, car, True) == expected
    helper.update(car, True, float(i < 60))


def test_no_repeat_until_signal_clears():
  tracker = DesireTracker()
  for i in range(5):
    desire = Desire.laneChangeLeft if i % 2 == 0 else Desire.none
    command, age = tracker.update(desire, i, request(0 if i == 3 else -1), True)
    assert (command == Desire.laneChangeLeft) == (i in (0, 4))
    assert age == 0


@pytest.mark.parametrize('big', [False, True])
@pytest.mark.parametrize('left', [Desire.turnLeft, Desire.laneChangeLeft, Desire.keepLeft])
def test_desire_requires_matching_model_support(big, left):
  fit = LateralFit(big=big)
  frames = np.zeros((WARMUP + 1, INPUT_WIDTH), dtype=np.float32)
  speed = 20.
  reference = fit.curvature(frames, speed)
  assert fit.curvature(frames, speed, left, 0) == reference
  # Mirror the predicted and commanded directions together.
  commands = []
  for desire in (left, left + 1):
    frames.fill(0.)
    frames[:, EDGE_END+12+desire] = 1.
    baseline = fit.curvature(frames, speed)
    assert fit.curvature(frames, speed, 2*left+1-desire, 0) == baseline
    value = fit.curvature(frames, speed, desire, 1)
    assert value != baseline
    assert abs(value) * scale(speed) <= MAX_ACTION_DELTA
    speeds = np.full(len(frames), speed, dtype=np.float32)
    batch = predict(design(frames, speeds), speeds, fit.params, desire, 1)
    assert value == pytest.approx(batch[-1], abs=1e-7)
    commands.append(value)
  assert commands[0] == pytest.approx(-commands[1], abs=1e-7)
