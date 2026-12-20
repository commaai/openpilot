"""The plan by time (10 s) and by distance, and the blinker head: decoding, and no effect on the driving outputs."""
import unittest
from unittest.mock import patch

import numpy as np

from ..heads import head as H
from ..heads import v4
from ..heads.v4 import V4Head
from .test_v4 import inputs

PACKAGED = v4.weights   # the packaged loader, kept before the tests patch it
HORIZONS = np.array([.25, .5, 1., 1.5, 2., 3., 4., 6., 8., 10.], np.float32)


def with_heads(blink=True, distance=True, reverse=False, horn=False, seed=0):
  """the packaged V4 weights plus a plan head (time to 10 s, optionally the distance part) and optionally blinker / reverse / horn
  heads"""
  p = dict(PACKAGED())
  rng = np.random.default_rng(seed)
  width = p["plan_head.0.weight"].shape[-1]
  n_out = len(HORIZONS) * len(H.PLAN_CHANNELS) + (len(H.PLAN_DISTANCES) * len(H.DISTANCE_CHANNELS) if distance else 0)
  # the packaged weights may carry their own plan / blinker / reverse / horn heads: the test builds its own
  for k in [k for k in p if k.startswith(("plan_head.", "plan_mean", "plan_std", "plan_horizons", "blink_head.", "reverse_head.", "horn_head."))]:
    del p[k]

  def lin(name, i, o):
    p[f"{name}.weight"] = (rng.standard_normal((1, o, i)) / np.sqrt(i)).astype(np.float32)
    p[f"{name}.bias"] = np.zeros((1, o), np.float32)
  heads = {"plan_head": (128, n_out)} | ({"blink_head": (128, 12)} if blink else {}) | ({"reverse_head": (64, 6)} if reverse else {}) | \
          ({"horn_head": (64, 6)} if horn else {})
  for name, (hidden, out) in heads.items():
    p[f"{name}.0.weight"] = np.ones((1, width), np.float32)
    p[f"{name}.0.bias"] = np.zeros((1, width), np.float32)
    lin(f"{name}.1", width, hidden)
    lin(f"{name}.3", hidden, out)
  p["plan_mean"] = np.zeros(n_out, np.float32)
  p["plan_std"] = np.ones(n_out, np.float32)
  p["plan_horizons"] = HORIZONS
  return p


class TestPlanBlinker(unittest.TestCase):
  def head(self, **kw):
    with patch.object(v4, "weights", lambda: with_heads(**kw)):
      return V4Head()

  def test_blinker_head_does_not_change_actions(self):
    a, b = self.head(blink=False), self.head(blink=True)
    for case in range(3):
      args = inputs(case)
      np.testing.assert_array_equal(a.predict(*args), b.predict(*args))
      np.testing.assert_array_equal(a.path(10.), b.path(10.))
      self.assertIsNone(a.blinker_probs())
      probs = b.blinker_probs()
      self.assertEqual(probs.shape, (len(H.BLINKER_HORIZONS), 2))
      self.assertTrue(((probs > 0) & (probs < 1)).all())

  def test_reverse_head_does_not_change_actions(self):
    a, b = self.head(), self.head(reverse=True)
    for case in range(3):
      args = inputs(case)
      np.testing.assert_array_equal(a.predict(*args), b.predict(*args))
      np.testing.assert_array_equal(a.blinker_probs(), b.blinker_probs())
      self.assertIsNone(a.reverse_probs())
      probs = b.reverse_probs()
      self.assertEqual(probs.shape, (len(H.BLINKER_HORIZONS),))
      self.assertTrue(((probs > 0) & (probs < 1)).all())

  def test_horn_head_does_not_change_actions(self):
    a, b = self.head(reverse=True), self.head(reverse=True, horn=True)
    for case in range(3):
      args = inputs(case)
      np.testing.assert_array_equal(a.predict(*args), b.predict(*args))
      np.testing.assert_array_equal(a.path(10.), b.path(10.))
      np.testing.assert_array_equal(a.blinker_probs(), b.blinker_probs())
      np.testing.assert_array_equal(a.reverse_probs(), b.reverse_probs())
      self.assertIsNone(a.horn_probs())
      probs = b.horn_probs()
      self.assertEqual(probs.shape, (len(H.BLINKER_HORIZONS),))
      self.assertEqual(probs.dtype, np.float32)
      self.assertTrue(((probs > 0) & (probs < 1)).all())

  def test_time_and_distance_plan(self):
    m = self.head()
    m.predict(*inputs(0))
    path = m.path(10.)
    self.assertEqual(path.shape, (len(HORIZONS), 6))
    np.testing.assert_array_equal(path[:, 0], HORIZONS)
    dist = m.distance_path()
    self.assertEqual(dist.shape, (len(H.PLAN_DISTANCES), 4))
    np.testing.assert_array_equal(dist[:, 0], H.PLAN_DISTANCES)
    self.assertTrue((dist[:, 3] >= 0).all())   # time to get there, from log1p

  def test_time_only_plan_has_no_distance_part(self):
    m = self.head(distance=False)
    m.predict(*inputs(0))
    self.assertEqual(m.path(10.).shape, (len(HORIZONS), 6))
    self.assertIsNone(m.distance_path())

  def test_distance_decode(self):
    # a right curve: y and heading right-positive, time = expm1 of the log1p target
    m = self.head()
    m.predict(*inputs(0))
    n = len(HORIZONS) * len(H.PLAN_CHANNELS)
    target = np.stack([np.linspace(.1, 20., 10), np.linspace(1., 45., 10), np.log1p(np.linspace(.4, 9., 10))], 1)
    m.plan = np.concatenate([np.zeros(n, np.float32), target.reshape(-1).astype(np.float32)])
    dist = m.distance_path()
    self.assertTrue((dist[:, 1] > 0).all() and (dist[:, 2] > 0).all())
    np.testing.assert_allclose(dist[:, 3], np.linspace(.4, 9., 10), rtol=1e-5)


if __name__ == "__main__":
  unittest.main()
