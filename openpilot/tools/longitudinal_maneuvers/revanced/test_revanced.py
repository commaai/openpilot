from pathlib import Path

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.tools.longitudinal_maneuvers.revanced.dataset import clean_window
from openpilot.tools.longitudinal_maneuvers.revanced.fit import PURGE, bounded_action, history, predict, split_folds
from openpilot.tools.longitudinal_maneuvers.revanced.shadow import FRAMES, Predictor


def test_acceleration_bounds_without_rate_limit():
  np.testing.assert_equal(bounded_action(np.array([-8., 4., -3.5, 2.])), [-3.5, 2., -3.5, 2.])


def test_causal_streaming_and_resets():
  predictor = Predictor(Path(__file__).with_name('weights.npz'))
  rows = np.random.default_rng(3).standard_normal((60, 1234)).astype(np.float32)
  batch = bounded_action(predict(history(rows), predictor.params))
  for i, row in enumerate(rows):
    result = predictor.update(i * DT_MDL, row)
    if i < FRAMES - 1:
      assert result is None
    else:
      np.testing.assert_allclose(result, batch[i], atol=1e-5)
  assert predictor.update(4., rows[0]) is None
  assert predictor.update(4.05, rows[0] * np.nan) is None
  assert len(predictor.frames) == 0


def test_exclusions():
  times = np.arange(0., 30., 0.01)
  stream = times[:, None]
  blocked = (times > 10.) & (times < 11.)
  keep = clean_window(stream, blocked, times, 2., 2., 0.05)
  assert not keep[(times > 8.) & (times < 13.)].any()
  assert keep[(times > 14.) & (times < 27.)].all()
  dropped = (times < 18.) | (times > 19.)
  keep = clean_window(stream[dropped], blocked[dropped], times, 2., 2., 0.05)
  assert not keep[(times > 16.) & (times < 21.)].any()


def test_purged_folds():
  times = np.arange(0., 400., DT_MDL)
  aligned = (times % 15.) < 10.
  counts = np.zeros(len(times), dtype=int)
  for train, test in split_folds(times, aligned):
    assert np.all(aligned[train])
    assert np.all((times[train] < times[test[0]] - PURGE) | (times[train] > times[test[-1]] + PURGE))
    counts[test] += 1
  np.testing.assert_equal(counts, aligned.astype(int))
