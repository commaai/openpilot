"""Side views for Parallax: two 80x80 luma strips cut from the wide road camera, 43 deg left and right of calibrated
forward, 30 deg wide, with the same live calibration as the model warp (rpyCalib). Pixels outside the sensor are 0.

NumPy only (no OpenCV on the device). Same steps as training (W/park54/fov/strips.py): the luma is halved with a 2x2 mean,
then each strip pixel is sampled bilinearly through the inverse warp, with 0 outside the halved image.
"""
import numpy as np

from openpilot.common.transformations.camera import view_frame_from_device_frame
from openpilot.common.transformations.orientation import rot_from_euler

YAW = 43.
FOV = 30.
SIZE = 80
CY = 48.
FL = SIZE / 2 / np.tan(np.radians(FOV / 2))
# training decodes the wide video with PyAV as 'gray', which maps the limited-range luma to full range: (Y - 16) * 255 / 219, rounded
# and clipped. The camera buffer holds the raw Y, so the same map is applied here before the strips are cut.
FULL_RANGE = np.clip(np.round((np.arange(256) - 16) * 255 / 219.), 0, 255).astype(np.uint8)
# the same map on the sum of a 2x2 block (0 to 1020): it gives the halved pixel in one lookup on the quarter-size image. Training
# rounds after each step (map, then INTER_AREA mean); inside the limited range (16 to 235) this differs from it by at most 1 grey level.
HALF_RANGE = np.clip(np.round((np.arange(1021) / 4. - 16) * 255 / 219.), 0, 255).astype(np.uint8)
PIXELS = np.stack([*np.mgrid[0:SIZE, 0:SIZE][::-1].reshape(2, -1), np.ones(SIZE * SIZE)])  # u, v, 1
PIX_TO_RAY = np.array([[0., 0., 1.], [1 / FL, 0., -SIZE / 2 / FL], [0., 1 / FL, -CY / FL]])


def rot_z(deg):
  a = np.radians(deg)
  return np.array([[np.cos(a), -np.sin(a), 0.], [np.sin(a), np.cos(a), 0.], [0., 0., 1.]])


def strip_warps(rpy, intrinsics, scale=.5):
  """Strip pixel -> (half-size) wide camera pixel, left then right."""
  k = np.diag([scale, scale, 1.]) @ intrinsics @ view_frame_from_device_frame @ rot_from_euler(rpy)
  return [k @ rot_z(side * YAW) @ PIX_TO_RAY for side in (-1, 1)]


class SideStrips:
  """Holds the sampling table for the current calibration. extract() takes the wide camera's full-resolution luma."""
  def __init__(self, intrinsics):
    self.intrinsics = np.asarray(intrinsics, dtype=float)
    self.rpy = None
    self.grid = None
    self.table = self.table_shape = None

  def calibrate(self, rpy):
    rpy = np.asarray(rpy, dtype=float)
    if self.rpy is not None and np.array_equal(rpy, self.rpy):
      return
    grids = []
    for m in strip_warps(rpy, self.intrinsics):
      p = m @ PIXELS
      grids.append(np.stack([p[0] / p[2], p[1] / p[2]], axis=-1))
    self.grid = np.stack(grids)  # [2, SIZE*SIZE, (x, y)] in half-size pixels
    self.rpy = rpy
    self.table = None

  def _build(self, shape):
    """Per side: the box of the half-size image that the strip reads, and for each of the 4 corners of the bilinear
    sample the flat index in that box and the weight (0 outside the image)."""
    hh, hw = shape[0] // 2, shape[1] // 2
    table = []
    for x, y in self.grid.transpose(0, 2, 1):
      x0, y0 = np.floor(x), np.floor(y)
      fx, fy = x - x0, y - y0
      x0, y0 = x0.astype(np.int64), y0.astype(np.int64)
      top, bottom = np.clip([y0.min(), y0.max() + 1], 0, hh - 1)
      left, right = np.clip([x0.min(), x0.max() + 1], 0, hw - 1)
      corners = []
      for dy, dx, weight in ((0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)), (1, 0, (1 - fx) * fy), (1, 1, fx * fy)):
        yi, xi = y0 + dy, x0 + dx
        ok = (xi >= 0) & (yi >= 0) & (xi < hw) & (yi < hh)
        index = (np.clip(yi, top, bottom) - top) * (right + 1 - left) + np.clip(xi, left, right) - left
        corners.append((index, weight * ok))
      table.append((slice(2 * top, 2 * bottom + 2), slice(2 * left, 2 * right + 2), corners))
    self.table, self.table_shape = table, shape

  def extract(self, luma):
    """luma [H, W] uint8 (W, H even) -> [2 sides, 80, 80] uint8."""
    if self.grid is None:
      raise ValueError("Side strips need a calibration first")
    if self.table is None or self.table_shape != luma.shape:
      self._build(luma.shape)
    out = np.empty((2, SIZE * SIZE), np.uint8)
    for side, (rows, cols, corners) in enumerate(self.table):
      # halve by 2x2 mean (cv2.resize INTER_AREA at exactly 2x) and map to full range in one lookup
      box = luma[rows, cols]
      half = np.add(box[::2], box[1::2], dtype=np.uint16)
      half = HALF_RANGE[half[:, ::2] + half[:, 1::2]]
      v = np.full(SIZE * SIZE, .5)
      for index, weight in corners:
        v += half.take(index) * weight
      out[side] = v  # the cast rounds down, v is in [0.5, 255.5]
    return out.reshape(2, SIZE, SIZE)
