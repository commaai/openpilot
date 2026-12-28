from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.modeld import modeld
from openpilot.selfdrive.modeld.parse_model_outputs import Parser


class TestRawPredictions(unittest.TestCase):
  def test_raw_outputs_precede_in_place_softmax(self):
    # Run the real parser on a synthetic model output, with no device or weights.
    logits = np.arange(8, dtype=np.float32)
    state = modeld.ModelState.__new__(modeld.ModelState)
    state.prev_desire = np.zeros(8, dtype=np.float32)
    inputs = {'desire_pulse': state.prev_desire.copy(), 'traffic_convention': np.zeros(2), 'action_t': np.zeros(2)}
    state.npy = {'desire': state.prev_desire.copy(), 'traffic_convention': np.zeros(2), 'action_t': np.zeros(2)}
    state.input_queues, state.warp_inputs, state.outputs, state.state_pairs = {}, {}, {}, {}
    state.chestnut = False
    state.run_warp = lambda: None
    state.run_model = lambda **kwargs: None
    state.output_slices = {'desire_state': slice(None)}
    state.parser = Parser(ignore_missing=True)

    def copy_outputs():
      return SimpleNamespace(numpy=lambda: logits[None].copy())

    with patch.multiple(state, create=True, vision_input_names=(), copy_inputs=lambda: None, copy_outputs=copy_outputs):
      with patch.object(modeld, 'SEND_RAW_PRED', False):
        normal = state.run({}, {}, inputs)
      with patch.object(modeld, 'SEND_RAW_PRED', True):
        debug = state.run({}, {}, inputs)
    self.assertNotIn('raw_pred', normal)
    np.testing.assert_array_equal(debug['desire_state'], normal['desire_state'])
    self.assertEqual(debug['raw_pred'].tobytes(), logits.tobytes())
