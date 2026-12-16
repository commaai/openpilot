from collections import deque

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import Plan
from openpilot.selfdrive.modeld.modeld import get_action_from_model
from openpilot.tools.longitudinal_maneuvers.revanced.lateral import EDGE_END, LEAD_END, LateralFit, design, predict, scale
from openpilot.tools.longitudinal_maneuvers.revanced.live import INPUT_WIDTH
from openpilot.tools.longitudinal_maneuvers.revanced.test_wheel_fit import model_outputs
from openpilot.tools.longitudinal_maneuvers.revanced.wheel_fit import PLAN_END, WARMUP


def route():
  rng = np.random.default_rng(10)
  inputs = rng.normal(0., .02, (80, INPUT_WIDTH)).astype(np.float32)
  speeds = np.linspace(.4, 32., len(inputs), dtype=np.float32)
  inputs[:, 1] /= scale(speeds)
  inputs[:, 3:PLAN_END].reshape(-1, 18, 33)[:, 6] = speeds[:, None]
  return inputs, speeds


@pytest.mark.parametrize('big', [False, True])
def test_streaming_matches_batch(big):
  inputs, speeds = route()
  fit = LateralFit(big=big)
  batch = predict(design(inputs, speeds), speeds, fit.params)
  frames = deque(maxlen=WARMUP+1)
  for i, (row, speed) in enumerate(zip(inputs, speeds, strict=True)):
    frames.append(row)
    value = fit.curvature(frames, float(speed))
    if i < WARMUP:
      assert value is None
    else:
      assert value == pytest.approx(batch[i], abs=1e-7)
      assert abs(value - row[1]) * scale(speed) <= .90001
  assert fit.curvature(frames, np.nan) is None
  fit.params['coeff'][0] = np.nan
  assert fit.curvature(frames, 15.) is None
  frames.clear()
  assert fit.curvature(frames, 15.) is None


def test_no_held_steering_in_history():
  inputs, speeds = route()
  current = design(inputs, speeds, latest=True)
  inputs[:-1, 1] = .19
  for original, modified in zip(current, design(inputs, speeds, latest=True), strict=True):
    np.testing.assert_array_equal(original, modified)


def test_reflected_model_reverses_command():
  inputs, speed = route()
  reflected = inputs.copy()
  reflected[:, 1] *= -1
  reflected[:, 3:PLAN_END].reshape(-1, 18, 33)[:, [1, 7, 10, 12, 14, 15, 17]] *= -1
  reflected[:, PLAN_END:LEAD_END].reshape(-1, 3, 49)[:, :, 7:13] *= -1
  lines = reflected[:, LEAD_END:EDGE_END].reshape(-1, 6, 2, 33)
  lines[:] = lines[:, [3, 2, 1, 0, 5, 4]]
  lines[:, :, 0] *= -1
  probs = reflected[:, EDGE_END:EDGE_END+10]
  probs[:] = probs[:, [3, 2, 1, 0, 7, 6, 5, 4, 9, 8]]
  desire = reflected[:, EDGE_END+12:EDGE_END+52].reshape(-1, 5, 8)
  desire[:] = desire[:, :, [0, 2, 1, 4, 3, 6, 5, 7]]
  params = LateralFit().params
  np.testing.assert_allclose(predict(design(inputs, speed), speed, params), -predict(design(reflected, speed), speed, params), atol=1e-7)


@pytest.mark.parametrize('speed', [0., .3, .31, 8., 27.])
def test_lateral_preserves_hold_lane_offset_and_longitudinal(speed):
  output = model_outputs(speed, -.4)
  output['action'][0, 0] = -.2
  output['lane_lines'][0, 1:3, :, 0] = 2.
  output['plan'][0, :, Plan.POSITION.start+1] = 2.4
  output['lane_lines_prob'][:] = .9
  previous = log.ModelDataV2.Action(desiredCurvature=.04, desiredAcceleration=.7)

  def run(curvature, changing=False):
    return get_action_from_model(output, previous, .35, .525, speed, FirstOrderFilter(0., 3., DT_MDL),
                                 FirstOrderFilter(0., .5, DT_MDL), changing, -.65, FirstOrderFilter(0., .05, DT_MDL), curvature)

  original = run(None)
  for curvature in (0., .001):
    updated = run(curvature)
    assert updated.desiredAcceleration == original.desiredAcceleration
    assert updated.shouldStop == original.shouldStop
    if speed <= .3:
      assert updated.desiredCurvature == original.desiredCurvature == previous.desiredCurvature
    else:
      correction = original.desiredCurvature - output['action'][0, 0] / max(2.5, speed)**2
      if speed >= 8.:
        assert correction < -1e-6
      assert updated.desiredCurvature == pytest.approx(curvature + correction, abs=1e-8)
      assert run(curvature, changing=True).desiredCurvature == pytest.approx(curvature)
  del output['action']
  assert run(.001).desiredCurvature == run(None).desiredCurvature
