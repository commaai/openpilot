"""Reverse counts as negative distance: a slot 40 m back holds the newest picture taken at least 40 m behind the place where the car is
now, also after it backed up. The expected slots are searched here over all pictures, without the search of the car's code."""
import re
import unittest
from pathlib import Path

import numpy as np

from ..context import indexes, runtime
from ..context.bank import Places, PoseBank
from ..context.v4 import V4Context

ROOT = Path(__file__).resolve().parents[1]
TICK = 50_000_000
FRAMES = 2400


def speeds():
  """forward, stop, back up 45 m, stop, forward again, back up a little"""
  return np.interp(np.arange(FRAMES), [0, 500, 900, 940, 960, 1260, 1290, 1400, 1700, 1800, 1830, 1930, 1960, 2399],
                   [15., 15., 8., 0., -3., -3., 0., 0., 9., 0., -2., -2., 0., 12.])


def context_run(speed):
  ctx = V4Context(max_bridge=2)
  ctx.lamp_hist, ctx.lamp_width = True, 160
  for f, v in enumerate(speed):
    grid = np.full(32 * 512, f % 53, np.float32)
    ctx.blindspot = (f % 400 < 60, False)
    out = ctx.step(f, f * TICK, float(v), .003, f % 300 < 40, False, np.zeros(4), np.zeros(10), grid, np.zeros(128 * 24, np.float32), None)
    yield f, ctx, out


class TestReverse(unittest.TestCase):
  def test_places(self):
    rng = np.random.default_rng(1)
    places, stations = Places(), []
    for n in range(1500):
      stations.append((stations[-1] if stations else 0.) + rng.choice([-1., 0., 0., 1., 2.]) * rng.random())
      places.add(stations[-1], n)
      oldest = max(0, n - 700)
      places.prune(oldest)
      place = stations[-1] - rng.random() * 40.
      behind = [k for k in range(oldest, n + 1) if stations[k] <= place]
      self.assertEqual(places.newest(place), behind[-1] if behind else -1)

  def test_cell_slots(self):
    v = speeds()
    station = np.r_[0., np.cumsum((v[1:] + v[:-1]) / 2. / indexes.RATE)]
    self.assertLess(np.diff(station).min(), -.1)
    bank = PoseBank(max_age=runtime.TTL, stride=runtime.SLOT_STRIDE, reuse=runtime.SLOT_REUSE)
    behind_after_reverse = 0
    for i, speed in enumerate(v):
      index, valid, delta = bank.step(i, i / indexes.RATE, speed, 0., decision_t=(i + indexes.DECISION_TICKS) / indexes.RATE)
      pictures = np.arange(i, -1, -indexes.SLOT_STRIDE)
      for slot, metres in enumerate(indexes.SLOTS_M, 5):
        want = pictures[station[pictures] <= station[i] - metres + 1e-6]
        self.assertEqual(bool(valid[slot]), len(want) > 0)
        if len(want):
          self.assertEqual(index[slot], want[0])
          self.assertAlmostEqual(-delta[slot, 0], station[i] - station[want[0]], places=3)
          self.assertLess(-delta[slot, 0], metres + 4.)
          behind_after_reverse += i > 1000
    self.assertGreater(behind_after_reverse, 1000)

  def test_memory_and_lamp_slots(self):
    v = speeds()
    station = np.r_[0., np.cumsum(v[:-1] / indexes.RATE)]
    ring = np.cumsum(v / indexes.RATE)
    left = np.arange(FRAMES) % 300 < 40
    for f, ctx, out in context_run(v):
      if out is None or f % 7:
        continue
      rows = np.arange(f - (f - indexes.MEMORY_PHASE) % 4, indexes.MEMORY_WARM - 2, -4)
      older, ok = ctx.history.context()
      for slot, metres in enumerate(indexes.SLOTS_M, 3):
        want = rows[station[rows] <= station[f] - metres]
        fits = len(want) > 0 and f - want[0] >= 40
        self.assertEqual(bool(ok[slot]), fits, (f, slot))
        if fits:
          self.assertAlmostEqual(np.expm1(older[slot, -2] * 3.) * indexes.RATE, f - want[0], places=2)
        behind = np.flatnonzero(ring[:f + 1] < ring[f] - metres)
        self.assertEqual(ctx.lamp_inputs[68 + 2 * (slot - 3)], left[behind[-1] + 1 if len(behind) else 0], (f, slot))
      self.assertTrue(np.isfinite(np.concatenate([np.ravel(a) for a in out[:8]])).all())
      self.assertTrue(np.isfinite(ctx.lamp_inputs).all())

  def test_speed_input_of_the_head_reads_reverse_as_standing(self):
    v = speeds()
    for (f, _, signed), (_, _, standing) in zip(context_run(v), context_run(np.maximum(v, 0.)), strict=True):
      if signed is not None:
        np.testing.assert_array_equal(signed[0], standing[0], err_msg=str(f))

  def test_modeld_and_the_offline_replay_keep_the_sign(self):
    # modeld and vision/n0offline.py each give the runner the speed: a clamp in one of them would hide reverse from the history
    for path in (ROOT.parent / 'modeld.py', ROOT / 'vision/n0offline.py'):
      text = path.read_text()
      self.assertIsNone(re.search(r'speed = max\(0', text), path)
      self.assertIn('runner.begin(', text)


if __name__ == '__main__':
  unittest.main()
