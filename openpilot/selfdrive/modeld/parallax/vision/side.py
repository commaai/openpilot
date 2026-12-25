"""Side views for Parallax: two 80x80 luma strips cut from the wide road camera, 43 deg left and right of calibrated
forward, 30 deg wide, with the same live calibration as the model warp (rpyCalib). Pixels outside the sensor are 0.

NumPy only (no OpenCV on the device). The pictures are those of training (fov/strips.py) bit for bit: every pixel goes to full range, the
luma is halved with a 2x2 mean, then each strip pixel is sampled bilinearly through the inverse warp, with 0 outside the halved image.

Weights with a wide side net (vision/sidenet.py) also read one picture of the whole width, 58 deg left to 58 deg right, 80 x 304, a cylinder
round the camera (training: fov/widestrip.py): a column is one direction, a row one slope, the same pixels per degree as the strips.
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
# two neighbours of one line in one lookup (the pair read as uint16): the sum of both after the map. Each step is rounded as in training: at
# night a picture has a spread of a few grey levels, and the nets divide by it
PAIR_SUM = np.add.outer(FULL_RANGE, FULL_RANGE, dtype=np.uint16).ravel()
PARTS = 32  # training's warp (OpenCV) samples at 1/32 pixel, with integer weights
PIXELS = np.stack([*np.mgrid[0:SIZE, 0:SIZE][::-1].reshape(2, -1), np.ones(SIZE * SIZE)])  # u, v, 1
PIX_TO_RAY = np.array([[0., 0., 1.], [1 / FL, 0., -SIZE / 2 / FL], [0., 1 / FL, -CY / FL]])


WIDE_SIZE = 304
_ANGLE, _DOWN = np.meshgrid((np.arange(WIDE_SIZE) - WIDE_SIZE / 2) / FL, (np.arange(SIZE) - CY) / FL)
WIDE_RAYS = np.stack([np.cos(_ANGLE), np.sin(_ANGLE), _DOWN]).reshape(3, -1)   # forward, right, down in the calibrated frame


def rot_z(deg):
  a = np.radians(deg)
  return np.array([[np.cos(a), -np.sin(a), 0.], [np.sin(a), np.cos(a), 0.], [0., 0., 1.]])


def camera_warp(rpy, intrinsics, scale=.5):
  """Direction in the calibrated frame -> (half-size) wide camera pixel."""
  return np.diag([scale, scale, 1.]) @ intrinsics @ view_frame_from_device_frame @ rot_from_euler(rpy)


def strip_warps(rpy, intrinsics, scale=.5):
  """Strip pixel -> (half-size) wide camera pixel, left then right."""
  k = camera_warp(rpy, intrinsics, scale)
  return [k @ rot_z(side * YAW) @ PIX_TO_RAY for side in (-1, 1)]


class SideStrips:
  """Holds the sampling table for the current calibration. extract() takes the wide camera's full-resolution luma."""
  def __init__(self, intrinsics):
    self.intrinsics = np.asarray(intrinsics, dtype=float)
    self.rpy = None
    self.grid = None
    self.table = self.table_for = None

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

  def _build(self, shape, wide):
    """Per picture: the box of the half-size image that it reads, and for each of the 4 corners of the bilinear
    sample the flat index in that box and the weight (0 outside the image). With the wide picture all read one box."""
    hh, hw = shape[0] // 2, shape[1] // 2
    table, places, boxes, grids = [], [], [], list(self.grid)
    if wide:
      p = camera_warp(self.rpy, self.intrinsics) @ WIDE_RAYS
      grids.append(np.stack([p[0] / p[2], p[1] / p[2]], axis=-1).astype(np.float32))   # float32: training's cv2.remap
    for grid in grids:
      (x0, fx), (y0, fy) = (np.divmod(np.rint(p * PARTS).astype(np.int64), PARTS) for p in grid.T)
      places.append((x0, fx, y0, fy))
      boxes.append((*np.clip([y0.min(), y0.max() + 1], 0, hh - 1), *np.clip([x0.min(), x0.max() + 1], 0, hw - 1)))
    if wide:
      top, bottom, left, right = zip(*boxes, strict=True)
      boxes = [(min(top), max(bottom), min(left), max(right))] * len(boxes)
    for (x0, fx, y0, fy), (top, bottom, left, right) in zip(places, boxes, strict=True):
      corners = []
      for dy, dx, weight in ((0, 0, (PARTS - fx) * (PARTS - fy)), (0, 1, fx * (PARTS - fy)), (1, 0, (PARTS - fx) * fy), (1, 1, fx * fy)):
        yi, xi = y0 + dy, x0 + dx
        ok = (xi >= 0) & (yi >= 0) & (xi < hw) & (yi < hh)
        index = (np.clip(yi, top, bottom) - top) * (right + 1 - left) + np.clip(xi, left, right) - left
        corners.append((index, (weight * ok / PARTS**2).astype(np.float32)))  # float32 holds every product and sum exactly
      table.append((slice(2 * top, 2 * bottom + 2), slice(2 * left, 2 * right + 2), corners))
    self.table, self.table_for = table, (shape, wide)

  def extract(self, luma, wide=False):
    """luma [H, W] uint8 (W, H even) -> [2 sides, 80, 80] uint8, with wide also the wide picture [80, 304] uint8."""
    if self.grid is None:
      raise ValueError("Side strips need a calibration first")
    if self.table is None or self.table_for != (luma.shape, wide):
      self._build(luma.shape, wide)
    out, half = [], None
    for rows, cols, corners in self.table:
      if half is None or not wide:
        # full range, then halve by 2x2 mean (cv2.resize INTER_AREA at exactly 2x)
        pairs = PAIR_SUM[luma[rows, cols].view(np.uint16)]
        half = (pairs[::2] + pairs[1::2] + 2) >> 2
      v = np.full(len(corners[0][0]), .5, np.float32)
      for index, weight in corners:
        v += half.take(index) * weight
      out.append(v.astype(np.uint8))  # the cast rounds down, v is in [0.5, 255.5]
    strips = np.stack(out[:2]).reshape(2, SIZE, SIZE)
    return (strips, out[2].reshape(SIZE, WIDE_SIZE)) if wide else strips
