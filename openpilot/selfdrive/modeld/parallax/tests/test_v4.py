"""The V4 head on the portable fixtures of test_head.py. Expected values come from the packaged V4 weights' PyTorch network (the plan and
lane-line columns of the motion tokens set to zero, as in training); they are stored with the weights in parallax_v4.json, so a new
weights file brings its own."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from ..heads import v4
from ..heads.geometry import from_grid, make_cells
from ..heads.v4 import V4Head, HIDDEN_COLUMNS
from .test_head import fixture

REFERENCE = json.loads(v4.MANIFEST.read_text())["reference"]

def inputs(case):
  base, raw, early, delta = fixture(case)
  occ = np.stack([from_grid(grid) for grid in raw])
  cells = make_cells(early, occ, delta)
  return (*base[:-1], cells[0], base[-1])


class TestV4Head(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.model = V4Head()

  def test_forecast(self):
    for case, expected in enumerate(REFERENCE):
      args = inputs(case)
      actual = self.model.predict(*args)
      self.assertEqual(actual.shape, (6,))
      self.assertEqual(actual.dtype, np.float32)
      np.testing.assert_allclose(actual, expected, atol=.0002, rtol=.0001)
      np.testing.assert_array_equal(self.model.predict(*(v[None] for v in args)), actual)

  def test_hidden_inputs(self):
    # Big's plan and lane-line columns, masked motion tokens and masked slots have exactly zero influence
    args = list(inputs(2))
    actual = self.model.predict(*args)
    x = args[0].copy()
    x[:, HIDDEN_COLUMNS] += 3.
    args[0] = x
    np.testing.assert_array_equal(self.model.predict(*args), actual)
    args = list(inputs(1))
    actual = self.model.predict(*args)
    args[0][~args[1]] += 5.
    args[2][~args[1]] -= 5.
    args[5][~args[6]] -= 5.
    args[7][~args[8]] += 5.
    np.testing.assert_array_equal(self.model.predict(*args), actual)

  def test_plan(self):
    self.model.predict(*inputs(0))
    plan = self.model.path(10.)
    self.assertEqual(plan.shape, (8, 6))
    self.assertTrue(np.isfinite(plan).all())
    np.testing.assert_allclose(plan[:, 0], [.25, .5, 1., 1.5, 2., 3., 4., 6.])

  def test_archive_damage(self):
    v4.weights.cache_clear()
    try:
      manifest = json.loads(v4.MANIFEST.read_text())
      with patch.object(v4, "MANIFEST", new=type("M", (), {"read_text": lambda self: json.dumps(dict(manifest, sha256="0"*64))})()):
        with self.assertRaises(ValueError):
          v4.weights()
    finally:
      v4.weights.cache_clear()


if __name__ == "__main__":
  unittest.main()
