import unittest

import numpy as np

from openpilot.selfdrive.modeld.parse_model_outputs import safe_exp, softmax


class TestModelOutputs(unittest.TestCase):
  def test_safe_exp(self):
    for dtype in (np.float16, np.float32, np.float64):
      with self.subTest(dtype=dtype):
        x = np.array([[-np.inf, -100, -1, 0, 10, 11, 12, np.inf, np.nan]], dtype=dtype)
        original = x.copy()
        expected = np.exp(np.clip(x, -np.inf, 11))
        np.testing.assert_array_equal(safe_exp(x), expected, strict=True)
        np.testing.assert_array_equal(x, original, strict=True)
        self.assertIs(safe_exp(x, out=x), x)
        np.testing.assert_array_equal(x, expected, strict=True)

  def test_softmax_strided_weights(self):
    # Lead hypothesis weights are strided views into the raw model output.
    raw = np.array([[100, 42, 101, 43]], dtype=np.float32)
    weights = raw[:, ::2]
    expected = np.exp(np.array([[-1, 0]], dtype=np.float32))
    expected /= expected.sum(axis=-1, keepdims=True)
    self.assertIs(softmax(weights), weights)
    np.testing.assert_array_equal(weights, expected, strict=True)
    np.testing.assert_array_equal(raw[:, 1::2], [[42, 43]])
