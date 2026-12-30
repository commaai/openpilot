import unittest

import numpy as np

from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
from openpilot.tools.sim.lib.camerad import rgb_to_nv12


class TestCamerad(unittest.TestCase):
  def test_nv12_chroma(self):
    red, green, blue, black = (255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 0, 0)
    rgb = np.array(
      [
        [red, red, green, green, blue, blue, red, green, red, (6, 0, 0)],
        [red, red, green, green, blue, blue, blue, black, black, black],
      ],
      dtype=np.uint8,
    )

    stride, y_height, _, _ = get_nv12_info(10, 2)
    uv_offset = stride * y_height
    nv12 = rgb_to_nv12(rgb)
    # The fourth block averages to gray. The final block tests rounding an odd sum.
    self.assertEqual(list(nv12[uv_offset : uv_offset + 10]), [90, 240, 54, 34, 240, 110, 128, 128, 118, 157])
