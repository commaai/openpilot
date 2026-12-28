import unittest

import numpy as np

from openpilot.selfdrive.modeld.dmonitoringmodeld import parse_model_output
from openpilot.selfdrive.modeld.parse_model_outputs import sigmoid, safe_exp


class TestDriverOutputs(unittest.TestCase):
  def test_probability_heads(self):
    names = ('face', 'left_eye', 'right_eye', 'left_blink', 'right_blink', 'sunglasses', 'using_phone', 'sleep')
    keys = ['wheel_on_right'] + [f'{name}_prob_{side}' for side in ('lhd', 'rhd') for name in names]
    logits = np.array([-90, -11, -10, -8, -6, -4, -2, -1, 0, 1, 2, 4, 6, 8, 10, 11, 90], dtype=np.float32)
    heads = {key: logits[i:i+1].reshape(1, 1) for i, key in enumerate(keys)}
    expected = {key: sigmoid(x) for key, x in heads.items()}
    for side, sign in [('lhd', 1), ('rhd', -1)]:
      name = f'face_descs_{side}'
      heads[name] = sign * np.arange(12, dtype=np.float32)[None, :]
      expected[name] = heads[name][:, :6].copy()
      expected[name + '_std'] = safe_exp(heads[name][:, 6:])

    before = {key: x.copy() for key, x in heads.items()}
    actual = parse_model_output(heads)
    self.assertEqual(actual.keys(), expected.keys())
    for key, ref in expected.items():
      with self.subTest(key=key):
        np.testing.assert_allclose(actual[key], ref, rtol=1e-6, atol=0, strict=True)
    for key, ref in before.items():
      np.testing.assert_array_equal(heads[key], ref)
