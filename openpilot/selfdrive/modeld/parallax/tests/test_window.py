"""The window that goes to the Chestnut holds each pixel that the warp takes from the whole picture, for every calibration that calibrationd allows."""
import numpy as np

from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.common.transformations.model import MEDMODEL_INPUT_SIZE, get_warp_matrix
from openpilot.selfdrive.locationd.calibrationd import PITCH_LIMITS, YAW_LIMITS
from openpilot.selfdrive.modeld.parallax.vision.window import SIZES, cut, window_bytes, window_start
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

CAMERAS = DEVICE_CAMERAS[('mici', 'os04c10')]
WIDTH, HEIGHT = CAMERAS.narrow_road.width, CAMERAS.narrow_road.height
CHROMA = np.array([[1, 1, .5], [1, 1, .5], [2, 2, 1]], np.float32)


def taken(transform, size, width, height):
  """rows and columns that the warp takes (tinygrad's compile_warp.py)"""
  x, y = np.meshgrid(np.arange(size[0], dtype=np.float32), np.arange(size[1], dtype=np.float32))
  sx, sy, w = (row[0] * x + row[1] * y + row[2] for row in transform)
  return np.round(sy / w).clip(0, height - 1).astype(int), np.round(sx / w).clip(0, width - 1).astype(int)


def test_same_pixels_as_the_whole_picture():
  stride, y_height, uv_height, _ = get_nv12_info(WIDTH, HEIGHT)
  picture = np.random.default_rng(0).integers(0, 256, stride * (y_height + uv_height), dtype=np.uint8)
  rows = picture.reshape(-1, stride)
  model_w, model_h = MEDMODEL_INPUT_SIZE
  for roll in np.radians((-1, 0, 1)):
    for pitch in np.linspace(PITCH_LIMITS[0] - .005, PITCH_LIMITS[1] + .005, 9):
      for yaw in np.linspace(YAW_LIMITS[0] - .005, YAW_LIMITS[1] + .005, 5):
        for camera, big, size in ((CAMERAS.narrow_road, False, SIZES[0]), (CAMERAS.wide_road, True, SIZES[1])):
          transform = get_warp_matrix(np.array([roll, pitch, yaw], np.float32), camera.intrinsics, big).astype(np.float32)
          start = window_start(transform, size, WIDTH, HEIGHT)
          assert start is not None
          window = np.empty(window_bytes(size), np.uint8)
          cut(window, picture, start, size, stride, y_height)
          luma, chroma = window[:size[0] * size[1]].reshape(size), window[size[0] * size[1]:].reshape(size[0] // 2, size[1])
          row, col = taken(transform, (model_w, model_h), WIDTH, HEIGHT)
          assert min((row - start[0]).min(), (col - start[1]).min()) >= 0
          np.testing.assert_array_equal(luma[row - start[0], col - start[1]], rows[row, col])
          row, col = taken(transform * CHROMA, (model_w // 2, model_h // 2), WIDTH // 2, HEIGHT // 2)
          assert min((row - start[0] // 2).min(), (col - start[1] // 2).min()) >= 0
          for i in (0, 1):
            np.testing.assert_array_equal(chroma[:, i::2][row - start[0] // 2, col - start[1] // 2], rows[y_height:][row, 2 * col + i])


def test_no_window_for_a_transform_that_needs_more():
  assert window_start(np.diag([3., 3., 1.]), SIZES[0], WIDTH, HEIGHT) is None
  assert window_start(np.full((3, 3), np.nan), SIZES[0], WIDTH, HEIGHT) is None
