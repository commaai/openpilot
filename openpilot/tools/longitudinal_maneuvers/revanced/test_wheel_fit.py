import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.drive_helpers import smooth_value
from openpilot.selfdrive.modeld.constants import ModelConstants, Plan
from openpilot.selfdrive.modeld.modeld import get_action_from_model, get_fit_input_action
from openpilot.tools.longitudinal_maneuvers.revanced.baseline import SMOOTH_SECONDS
from openpilot.tools.longitudinal_maneuvers.revanced.live import BIG_CHECKPOINT, HEAD, INPUT_WIDTH, MAX_FRAME_GAP_NS, LongFit, load_fits
from openpilot.tools.longitudinal_maneuvers.revanced.wheel_fit import WARMUP, WEIGHTS, features, predict_log, splits, tree_features


def test_wheel_fit_reference():
  outputs = predict_log(np.zeros((40, 1234), dtype=np.float32))
  assert outputs.shape == (40, 4)
  assert np.isnan(outputs[:WARMUP]).all()
  np.testing.assert_allclose(outputs[-1], [.06623706, .04534124, .04421300, .01902376], atol=1e-6)


def test_wheel_fit_is_causal():
  inputs = np.random.default_rng(9).standard_normal((100, 1234)).astype(np.float32)
  result = predict_log(inputs)
  np.testing.assert_allclose(result[:60], predict_log(inputs[:60]), atol=1e-6)
  np.testing.assert_allclose(result[50:], predict_log(inputs[50-WARMUP:])[WARMUP:], atol=1e-6)
  assert np.all((result[WARMUP:] >= -3.5) & (result[WARMUP:] <= 2.))
  assert np.all(tree_features(inputs)[0, 22:] == 0.)
  inputs[40, 0] = np.nan
  with pytest.raises(ValueError, match='finite'):
    predict_log(inputs)


def test_whole_segment_isolation():
  segments = np.repeat(np.arange(82), 12)
  times = np.arange(len(segments)) * 5.
  eligible = (times % 35.) != 0.
  counts = np.zeros(len(times), dtype=int)
  for training, test in splits(times, segments, eligible):
    held = np.isin(segments, np.unique(segments[test]))
    assert np.all(eligible[training])
    assert np.all((times[training] < times[held].min()-60.) | (times[training] > times[held].max()+60.))
    counts[test] += 1
  np.testing.assert_array_equal(counts, eligible.astype(int))


@pytest.fixture
def models():
  random = np.random.default_rng(3)
  frames = []
  for i in range(2 * (WARMUP + 1) + 1):
    model = log.ModelDataV2.new_message()
    model.frameId = i
    model.timestampEof = round((i + 1) * DT_MDL * 1e9)
    for name in ('position', 'velocity', 'acceleration', 'orientation', 'orientationRate'):
      for axis in ('x', 'y', 'z', 'xStd', 'yStd', 'zStd')[:6 if name == 'position' else 3]:
        setattr(getattr(model, name), axis, random.standard_normal(33).tolist())
    for lead in model.init('leadsV3', 3):
      for axis in ('x', 'y', 'v', 'a', 'xStd', 'yStd', 'vStd', 'aStd'):
        setattr(lead, axis, random.standard_normal(6).tolist())
    for line in (*model.init('laneLines', 4), *model.init('roadEdges', 2)):
      line.y = random.standard_normal(33).tolist()
      line.z = random.standard_normal(33).tolist()
    model.laneLineProbs = model.laneLineStds = [0.5] * 4
    model.roadEdgeStds = [0.5] * 2
    model.meta.desireState = [0.] * 8
    model.meta.desirePrediction = [0.] * 32
    predictions = model.meta.disengagePredictions
    for name in ('brakeDisengageProbs', 'gasDisengageProbs', 'steerOverrideProbs', 'brake3MetersPerSecondSquaredProbs',
                 'brake4MetersPerSecondSquaredProbs', 'brake5MetersPerSecondSquaredProbs'):
      setattr(predictions, name, [0.1] * 5)
    predictions.gasPressProbs = predictions.brakePressProbs = [0.1] * 6
    frames.append(model)
  return frames


def test_live_matches_offline(models):
  assert len(features(models[0])) == INPUT_WIDTH
  fit = LongFit()
  live = [fit.update(model) for model in models]
  assert live[:WARMUP] == [None] * WARMUP
  offline = predict_log(np.array([features(model) for model in models], dtype=np.float32))
  np.testing.assert_allclose(live[WARMUP:], offline[WARMUP:, 0], atol=1e-5)
  fit.reset()
  assert fit.update(models[0]) is None


def test_observe_then_estimate_matches_update(models):
  # modeld feeds every frame and asks for the fit only when v3 does not drive
  fit, split = LongFit(), LongFit()
  for i, model in enumerate(models):
    expected = fit.update(model)
    warm = split.observe(model)
    assert warm == (i >= WARMUP)
    if i % 3 == 0 or i == len(models) - 1:
      assert (split.estimate() if warm else None) == expected


def test_chestnut_fit_and_fallback(models):
  assert load_fits(True, True, 'other') == (None, None)
  assert load_fits(False, True, BIG_CHECKPOINT) == (None, None)
  assert load_fits(False, False, '')[1] is None
  big, lateral = load_fits(True, True, BIG_CHECKPOINT)
  small, fallback = load_fits(True, False, '')
  assert big is not None and small is not None and lateral is not None and fallback is not None
  assert not np.array_equal(lateral.params['coeff'], fallback.params['coeff'])
  for model in models:
    model.big = True
  live = [big.update(model) for model in models]
  inputs = np.asarray([features(model) for model in models], dtype=np.float32)
  expected = predict_log(inputs, WEIGHTS.with_name('big_wheel_fit.npz'))
  assert live[:WARMUP] == [None] * WARMUP
  np.testing.assert_allclose(live[WARMUP:], expected[WARMUP:, HEAD], atol=1e-5)
  assert np.isfinite(lateral.curvature(big.frames, 15.))
  assert small.update(models[-1]) is None
  for model in models:
    model.big = False
  assert big.update(models[-1]) is None
  assert not big.frames
  assert [small.update(model) for model in models[:WARMUP]] == [None] * WARMUP
  assert np.isfinite(small.update(models[WARMUP]))


def model_outputs(speed, action_accel):
  plan = np.zeros((1, ModelConstants.IDX_N, Plan.ORIENTATION_RATE.stop))
  plan[0, :, Plan.VELOCITY.start] = speed
  plan[0, :, Plan.POSITION.start] = speed * np.asarray(ModelConstants.T_IDXS)
  return {'plan': plan, 'plan_stds': np.zeros_like(plan), 'action': np.array([[0., action_accel]]),
          'lane_lines': np.zeros((1, ModelConstants.NUM_LANE_LINES, ModelConstants.IDX_N, 2)),
          'lane_lines_prob': np.zeros((1, 2 * ModelConstants.NUM_LANE_LINES))}


def model_action(output, previous, speed, fit, slowdown=None):
  slowdown = slowdown or FirstOrderFilter(0., .05, DT_MDL, initialized=False)
  return get_action_from_model(output, previous, .2, .525, speed, FirstOrderFilter(0., 3., DT_MDL),
                               FirstOrderFilter(0., .5, DT_MDL), False, fit, slowdown)


@pytest.mark.parametrize('accel', [-3.5, 0., 2.])
def test_only_fit_output_skips_smoothing(accel):
  previous = log.ModelDataV2.Action(desiredAcceleration=1.)
  output = model_outputs(10., 0.)
  assert model_action(output, previous, 10., accel).desiredAcceleration == pytest.approx(accel)
  filtered = smooth_value(0., 1., SMOOTH_SECONDS)
  assert model_action(output, previous, 10., None).desiredAcceleration == pytest.approx(filtered)
  assert get_fit_input_action(output, previous, 10.).desiredAcceleration == pytest.approx(filtered)


def test_slowdown_is_filtered_but_fit_is_not():
  previous = log.ModelDataV2.Action()
  clear, slow = model_outputs(10., 0.), model_outputs(10., 0.)
  slow['plan'][0, :, Plan.POSITION.start] *= .8
  slowdown = FirstOrderFilter(0., .05, DT_MDL, initialized=False)
  full = model_action(slow, previous, 10., 1.).desiredAcceleration
  assert full < 0.
  assert model_action(clear, previous, 10., 1., slowdown).desiredAcceleration == pytest.approx(1.)
  assert full < model_action(slow, previous, 10., 1., slowdown).desiredAcceleration < 1.
  for _ in range(20):
    action = model_action(slow, previous, 10., 1., slowdown)
  assert action.desiredAcceleration == pytest.approx(full, abs=1e-3)
  # plan long drives in between, so the next slow down starts at full strength
  model_action(clear, previous, 10., None, slowdown)
  assert model_action(slow, previous, 10., 1., slowdown).desiredAcceleration == pytest.approx(full)


def test_fit_respects_plan_slowdown_and_stop():
  previous = log.ModelDataV2.Action()
  output = model_outputs(10., 0.)
  output['plan'][0, :, Plan.POSITION.start] *= .8
  assert model_action(output, previous, 10., 1.).desiredAcceleration < 0.
  stopped = model_action(model_outputs(0., 0.), previous, 0., 1.)
  assert stopped.shouldStop and stopped.desiredAcceleration <= 0.
  braking = model_action(model_outputs(0., 1.), previous, 0., -.5)
  assert braking.shouldStop and braking.desiredAcceleration == pytest.approx(-.5)


@pytest.mark.parametrize('field,offset', [('frameId', 0), ('frameId', -1), ('frameId', 2),
                                         ('timestampEof', 0), ('timestampEof', -1), ('timestampEof', MAX_FRAME_GAP_NS)])
def test_live_restarts_history_on_discontinuity(models, field, offset):
  fit = LongFit()
  for model in models[:WARMUP + 1]:
    accel = fit.update(model)
  assert accel is not None
  change = getattr(models[WARMUP], field) + offset - getattr(models[WARMUP + 1], field)
  following = models[WARMUP + 1:]
  for model in following:
    setattr(model, field, getattr(model, field) + change)
  results = [fit.update(model) for model in following]
  assert results[:WARMUP] == [None] * WARMUP
  assert np.isfinite(results[WARMUP])


@pytest.mark.parametrize('fault', ['big', 'missing_timestamp', 'short_vector', 'nan_input', 'nan_prediction'])
def test_live_rejects_bad_frame_and_recovers(models, fault):
  fit = LongFit()
  for model in models[:WARMUP + 1]:
    accel = fit.update(model)
  assert accel is not None
  bad = models[WARMUP + 1]
  coeff = fit.params['coeff'][0, HEAD]
  if fault == 'big':
    bad.big = True
  elif fault == 'missing_timestamp':
    bad.timestampEof = 0
  elif fault == 'short_vector':
    bad.laneLineStds = []
  elif fault == 'nan_input':
    bad.action.desiredAcceleration = float('nan')
  elif fault == 'nan_prediction':
    fit.params['coeff'][0, HEAD] = np.nan
  assert fit.update(bad) is None
  fit.params['coeff'][0, HEAD] = coeff
  results = [fit.update(model) for model in models[WARMUP + 2:]]
  assert results[:WARMUP] == [None] * WARMUP
  assert np.isfinite(results[WARMUP])
