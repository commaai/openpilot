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
PART_BITS = 5
PARTS = 1 << PART_BITS  # training's warp (OpenCV) samples at 1/32 pixel, with integer weights
_FY, _FX = (p.ravel() for p in np.mgrid[0:PARTS, 0:PARTS])
# of each part of a pixel (row, column) the weight of its 4 corners. float32 holds every product and sum exactly
CORNERS = [((0, 0), (PARTS - _FX) * (PARTS - _FY)), ((0, 1), _FX * (PARTS - _FY)), ((1, 0), (PARTS - _FX) * _FY), ((1, 1), _FX * _FY)]
CORNERS = [(corner, (weight / PARTS**2).astype(np.float32)) for corner, weight in CORNERS]
PIXELS = np.stack([*np.mgrid[0:SIZE, 0:SIZE][::-1].reshape(2, -1), np.ones(SIZE * SIZE)])  # u, v, 1
PIX_TO_RAY = np.array([[0., 0., 1.], [1 / FL, 0., -SIZE / 2 / FL], [0., 1 / FL, -CY / FL]])


TABLE_STEP = np.radians(.02)   # 1/20 pixel of the pictures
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
    # the table costs 5 ms in the frame that makes it, and the live calibration moves by .001 to .01 deg every few seconds: the table stays until
    # the calibration is TABLE_STEP away from the one it was made for
    if self.rpy is not None and np.abs(rpy - self.rpy).max() <= TABLE_STEP:
      return
    grids = []
    for m in strip_warps(rpy, self.intrinsics):
      p = m @ PIXELS
      grids.append(np.stack([p[0] / p[2], p[1] / p[2]], axis=-1))
    self.grid = np.stack(grids)  # [2, SIZE*SIZE, (x, y)] in half-size pixels
    self.rpy = rpy
    self.table = None

  def _build(self, shape, wide):
    """The table of all pictures in one row: the lines of the camera image that they read, the number of the upper left corner of each
    bilinear sample in the half-size image of these lines, and for each corner how much farther it lies and its weight (0 outside the
    image). It runs in the frame that brings a new calibration (every 5 to 10 s of driving), so it must be fast too."""
    hh, hw = shape[0] // 2, shape[1] // 2
    grids = list(self.grid)
    if wide:
      p = camera_warp(self.rpy, self.intrinsics) @ WIDE_RAYS
      grids.append(np.stack([p[0] / p[2], p[1] / p[2]], axis=-1).astype(np.float32))   # float32: training's cv2.remap
    x, y = (np.concatenate([np.rint(grid[:, i] * PARTS).astype(np.int32) for grid in grids]) for i in (0, 1))
    part = (y & PARTS - 1) * PARTS + (x & PARTS - 1)
    x >>= PART_BITS
    y >>= PART_BITS
    top, bottom = np.clip([y.min(), y.max() + 1], 0, hh - 1)
    inside = [[(p >= -d) & (p < size - d) for d in (0, 1)] for p, size in ((y, hh), (x, hw))]
    first = (y - top) * hw + x
    corners = [((first + dy * hw + dx).astype(np.intp), weight.take(part) * (inside[0][dy] & inside[1][dx])) for (dy, dx), weight in CORNERS]
    pairs = np.empty((2 * (bottom - top + 1), hw), np.intp)
    self.table = slice(2 * top, 2 * bottom + 2), corners, pairs, np.empty(pairs.shape, np.uint16), np.empty((len(pairs) // 2, hw), np.uint16)
    self.table_for = shape, wide

  def extract(self, luma, wide=False):
    """luma [H, W] uint8 (W, H even) -> [2 sides, 80, 80] uint8, with wide also the wide picture [80, 304] uint8."""
    if self.grid is None:
      raise ValueError("Side strips need a calibration first")
    if self.table is None or self.table_for != (luma.shape, wide):
      self._build(luma.shape, wide)
    lines, corners, pairs, sums, half = self.table
    # full range, then halve by 2x2 mean (cv2.resize INTER_AREA at exactly 2x). clip: no check of the numbers, all are inside
    pairs[:] = luma[lines].view(np.uint16)
    PAIR_SUM.take(pairs, out=sums, mode='clip')
    np.add(sums[::2], sums[1::2], out=half)
    half += 2
    half >>= 2
    v = np.full(len(corners[0][0]), .5, np.float32)
    for number, weight in corners:
      v += half.take(number, mode='clip') * weight   # clip: a corner outside the image has weight 0
    out = v.astype(np.uint8)  # the cast rounds down, v is in [0.5, 255.5]
    strips = out[:2 * SIZE * SIZE].reshape(2, SIZE, SIZE)
    return (strips, out[2 * SIZE * SIZE:].reshape(SIZE, WIDE_SIZE)) if wide else strips
