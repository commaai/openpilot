import base64
import pickle
import unittest

from openpilot.selfdrive.modeld.output_slices import model_output_slices


def artifact(encoded):
  return {'metadata': {'metadata': {'output_slices': encoded}},
          'output_specs': {'outputs': [[1, 12], 'float32', 'CPU']}}


class TestOutputSlices(unittest.TestCase):
  def test_wrapped_and_contiguous_sections(self):
    sections = {'one': slice(0, 4), 'two': slice(4, 12, 1)}
    raw = pickle.dumps(sections)
    for data in (base64.b64encode(raw), base64.encodebytes(raw).decode()):
      self.assertEqual(model_output_slices(artifact(data)), sections)

  def test_malformed_section(self):
    for bad in (None, (), {}, {1: slice(0, 2)}, {'': slice(0, 3)}, {'one': 1}, {'one': range(5)},
                {'one': slice(0, 13)}, {'one': slice(-1, 4)}, {'one': slice(2, 2)},
                {'one': slice(0, 8, 2)}, {'one': slice(0.5, 3)}):
      with self.subTest(bad=bad), self.assertRaises(ValueError):
        model_output_slices(artifact(base64.b64encode(pickle.dumps(bad))))

  def test_malformed_encoding(self):
    raw = pickle.dumps({'one': slice(0, 12)})
    for bad in ('', 'x' * 65537, 'invalid!', base64.b64encode(raw[:-1]), base64.b64encode(raw + b'.')):
      with self.assertRaises(ValueError):
        model_output_slices(artifact(bad))
