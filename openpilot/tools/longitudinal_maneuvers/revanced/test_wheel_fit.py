import numpy as np
import pytest

from openpilot.tools.longitudinal_maneuvers.revanced.wheel_fit import WARMUP, predict_log, splits, tree_features


def test_wheel_fit_reference():
  outputs = predict_log(np.zeros((40, 1234), dtype=np.float32))
  assert outputs.shape == (40, 4)
  assert np.isnan(outputs[:WARMUP]).all()
  np.testing.assert_allclose(outputs[-1], [-.01424086, -.04128629, -.07283377, -.12957023], atol=1e-6)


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
