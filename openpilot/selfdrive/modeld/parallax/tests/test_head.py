"""Portable deterministic fixtures. Expected values come from the packaged Personal v3.5 seed-11 head, checked against its PyTorch network."""
import unittest
from unittest.mock import patch
import numpy as np

from ..heads.head import Head, SHAPES, weights
from ..heads.geometry import from_grid, make_cells


def fixture(case):
  rng = np.random.RandomState(9700+case)
  def values(shape):
    return rng.randint(-512, 513, size=shape).astype(np.float32) / np.float32(512.)
  x, _, sig, summary, grid, older, _, _, _ = [values(shape) for shape in SHAPES]
  raw = values((8, 32, 512))
  early = values((8, 128, 24)).astype(np.float16)
  delta = values((8, 4))
  delta[0] = 0
  delta[:, 0] *= 20.
  delta[:, 3] = [0., .5, 1., 1.5, 3., 4.25, 6.25, 10.]
  valid = np.array([True, case != 0, case == 2, case == 2])
  available = np.array([[False]*6, [True, True, False, True, False, False], [True]*6])[case]
  history = np.array([[True]+[False]*7, [True]*4+[False, True, False, False], [True]*8])[case]
  return (x, valid, sig, summary, grid, older, available, history), raw, early, delta


REFERENCE = [
  [-0.7909952998161316, 0.22439587116241455, -0.12843036651611328, -0.6675126552581787, -0.8036507368087769, 1.6636278629302979],
  [-1.2783704996109009, -2.626842498779297, -0.2921285331249237, -0.8383533954620361, -1.8284721374511719, -5.766340255737305],
  [-0.38023990392684937, 1.0439698696136475, -0.0660136342048645, -0.10134535282850266, 0.16345253586769104, 0.9165410995483398],
]


class TestParallaxHead(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.model = Head()

  def test_forecast(self):
    for case, expected in enumerate(REFERENCE):
      base, raw, early, delta = fixture(case)
      occ = np.stack([from_grid(grid) for grid in raw])
      cells = make_cells(early, occ, delta)
      args = (*base[:-1], cells[0], base[-1])
      actual = self.model.predict(*args)
      self.assertEqual(actual.shape, (6,))
      self.assertEqual(actual.dtype, np.float32)
      np.testing.assert_allclose(actual, expected, atol=.0002, rtol=.0001)
      np.testing.assert_array_equal(self.model.predict(*(v[None] for v in args)), actual)
      # Masked slots must have exactly zero influence with a current motion token available.
      base[0][~base[1]] += 5.
      base[2][~base[1]] -= 5.
      base[5][~base[6]] -= 5.
      cells[0, ~base[-1]] += 5.
      np.testing.assert_array_equal(self.model.predict(*args), actual)

  def test_invalid(self):
    base, raw, early, delta = fixture(1)
    occ = np.stack([from_grid(grid) for grid in raw])
    cells = make_cells(early, occ, delta)
    with self.assertRaises(ValueError):
      self.model.predict(*base[:-1], cells, np.zeros(8, bool))
    with self.assertRaises(ValueError):
      self.model.predict(*base[:-1], cells, base[-1].astype(np.float32))
    with self.assertRaises(ValueError):
      self.model.predict(*base[:-1], cells[:, 1:], base[-1])
    base[0][0, 1] = np.nan
    with self.assertRaises(ValueError):
      self.model.predict(*base[:-1], cells, base[-1])
    delta[2, 3] = -.1
    with self.assertRaises(ValueError):
      make_cells(early, occ, delta)
    with self.assertRaises(ValueError):
      from_grid(raw[1:3])

  def test_archive_damage(self):
    weights.cache_clear()
    with patch("pathlib.Path.read_bytes", return_value=b"damaged"):
      with self.assertRaisesRegex(ValueError, "SHA-256"):
        Head()
    weights.cache_clear()


if __name__ == "__main__":
  unittest.main()
