import unittest

import numpy as np

from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
from openpilot.tools.sim.lib.rgb_to_nv12 import RGBToNV12


class TestCameraConversion(unittest.TestCase):
  def test_bt601_and_aligned_planes(self):
    width, height = 66, 34
    converter = RGBToNV12(width, height)
    colors = [
      ((0, 0, 0), (16, 128, 128)),
      ((255, 255, 255), (235, 128, 128)),
      ((255, 0, 0), (81, 90, 240)),
      ((0, 255, 0), (145, 54, 34)),
      ((0, 0, 255), (41, 240, 110)),
    ]
    try:
      for rgb, yuv in colors:
        with self.subTest(rgb=rgb):
          frame = np.full((height, width, 3), rgb, dtype=np.uint8)
          output = np.frombuffer(converter.convert(frame), dtype=np.uint8)
          stride, y_height, _, size = get_nv12_info(width, height)
          self.assertEqual(output.size, size)
          y = output[:stride * height].reshape(height, stride)[:, :width]
          uv = output[stride * y_height:stride * (y_height + height // 2)].reshape(height // 2, stride)[:, :width]
          np.testing.assert_allclose(y, yuv[0], atol=1)
          np.testing.assert_allclose(uv[:, 0::2], yuv[1], atol=1)
          np.testing.assert_allclose(uv[:, 1::2], yuv[2], atol=1)
          # libswscale may write SIMD tail pixels into horizontal padding.
          self.assertFalse(output[stride * height:stride * y_height].any())
    finally:
      converter.close()


if __name__ == '__main__':
  unittest.main()
