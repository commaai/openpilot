"""The CPU savings in the context and the fallback fits must not change any value."""
import numpy as np

from openpilot.selfdrive.modeld.parallax.context import runtime
from openpilot.selfdrive.modeld.parallax.context.runtime import SLOTS_M, SLOTS_S, TTL, History


def context_copy_all(history):
  # the earlier History.context: copies every row each frame
  times, stations, eligible, memory = zip(*history.rows, strict=True)
  t, m = np.asarray(times), np.asarray(stations)
  index = np.r_[t.searchsorted(history.now - SLOTS_S, 'right'), m.searchsorted(history.station - SLOTS_M, 'right')] - 1
  idx = index.clip(min=0)
  ages, distance = history.now - t[idx], history.station - m[idx]
  valid = (index >= 0) & np.asarray(eligible)[idx] & (ages >= 2.) & (history.now - t[-1] <= .215)
  valid[:3] &= ages[:3] <= SLOTS_S + .215
  valid[3:] &= (ages[3:] <= TTL) & (distance[3:] <= SLOTS_M + 8.)
  tags = np.column_stack((np.eye(6), np.log1p(ages) / 3., np.log1p(distance) / 5.))
  older = np.column_stack((np.stack([memory[j] for j in idx]), tags)).astype(np.float32)
  older[~valid] = 0.
  return older, valid


def test_history_context_unchanged(monkeypatch):
  monkeypatch.setattr(runtime, 'project', lambda summary: np.asarray(summary[:64], dtype=np.float32))
  rng = np.random.default_rng(3)
  history = History()
  # drive, stop for longer than the time-to-live, crawl, drive again
  speeds = np.r_[np.full(1200, 12.), np.full(7000, 0.), np.full(600, .4), rng.uniform(0., 25., 2000)]
  for i, speed in enumerate(speeds):
    history.update(speed, rng.normal(size=512), i)
    if i >= 30 and i % 7 == 0:
      older, valid = history.context()
      older_ref, valid_ref = context_copy_all(history)
      np.testing.assert_array_equal(valid, valid_ref)
      np.testing.assert_array_equal(older, older_ref)
