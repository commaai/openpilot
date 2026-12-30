from openpilot.cereal import log
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.selfdrived.selfdrived import get_personality


class TestPersonality(OpenpilotTestCase):
  def test_saved_personality(self):
    params = Params()
    key = "LongitudinalPersonality"
    for saved in (-1, 3, 4, 0, 1, 2):
      with self.subTest(saved=saved):
        params.put(key, saved, block=True)
        if saved in log.LongitudinalPersonality.schema.enumerants.values():
          assert get_personality(params) == saved
        else:
          assert get_personality(params) == log.LongitudinalPersonality.standard
          assert get_personality(params, log.LongitudinalPersonality.relaxed) == log.LongitudinalPersonality.relaxed
        assert params.get(key) == saved
