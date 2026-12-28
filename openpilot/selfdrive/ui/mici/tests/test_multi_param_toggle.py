from unittest.mock import patch

from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.ui.mici.widgets.button import BigMultiParamToggle, BigToggle


class TestMultiParamToggle(OpenpilotTestCase):
  def test_saved_option(self):
    key = "LongitudinalPersonality"
    params = Params()
    options = ["aggressive", "standard", "relaxed"]
    # Keep the real param read and option lookup, without loading textures.
    with patch.object(BigToggle, "__init__", return_value=None), patch.object(BigMultiParamToggle, "set_value") as display:
      for saved, expected in ((None, 1), (0, 0), (1, 1), (2, 2), (-1, 1), (3, 1), (4, 1)):
        with self.subTest(saved=saved):
          if saved is not None:
            params.put(key, saved, block=True)
          BigMultiParamToggle("driving personality", key, options)
          display.assert_called_with(options[expected])
          assert params.get(key) == saved

      # The default itself can be outside a shorter list.
      BigMultiParamToggle("test", key, ["only"])
      display.assert_called_with("only")
