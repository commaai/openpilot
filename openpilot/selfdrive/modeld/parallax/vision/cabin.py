"""The car's windows in the driver camera, as one luma picture of 80 x 384 pixels: five boxes at fixed places in the calibrated car frame
(BLOCKS), cut with the same live calibration as the side pictures (vision/side.py). The driver camera is an equidistant fisheye that looks
backward. Azimuth goes round the back: -97 deg = left, -180 = straight back, -263 = right. Left in the picture is the car's left, as in a mirror.

NumPy only (no OpenCV on the device). The picture is that of training (fov/cabin.py, fov/widestrip.py Cabin) bit for bit: the rear window from the
full-resolution luma, the other boxes from the half-size luma, each sampled bilinearly at 1/32 pixel, 0 outside of the image."""
import numpy as np

from openpilot.common.transformations.orientation import rot_from_euler

from .side import CORNERS, FULL_RANGE, PAIR_SUM, PART_BITS, PARTS

HEIGHT, WIDTH = 80, 384
PPD = 1 / .384   # pixels per degree of the wide side picture
# first column, first row, columns, rows, azimuth at the left edge, elevation at the top, pixels per degree: the left front side window, the rear
# window, the left and right rear side windows, the right front side window
BLOCKS = ((0, 0, 112, 80, -97., 20.5, PPD), (112, 0, 160, 48, -167.7, 21.6, 6.5), (112, 48, 80, 32, -137., 21., PPD),
          (192, 48, 80, 32, -192.3, 21., PPD), (272, 0, 112, 80, -220., 20.5, PPD))
FINE_PPD = 5.   # a box with more pixels per degree is read from the full-resolution image
LOOK_COLUMNS = WIDTH // 16
LOOK_CELLS = HEIGHT // 16 * LOOK_COLUMNS   # the look cells of the picture, 16 px each


def directions(step=1):
  """azimuth and elevation (deg) of the centres of the squares of step pixels [80 / step, 384 / step], and which of them are in a fine box"""
  az, el, fine = (np.zeros((HEIGHT // step, WIDTH // step), t) for t in (float, float, bool))
  for c, r, n, m, a, e, ppd in BLOCKS:
    here = slice(r // step, (r + m) // step), slice(c // step, (c + n) // step)
    az[here] = a - (np.arange(n // step) + .5) * step / ppd
    el[here] = (e - (np.arange(m // step) + .5) * step / ppd)[:, None]
    fine[here] = ppd > FINE_PPD
  return az, el, fine


_az, _el, _ = directions(16)
# of each look cell: bearing (rad, + = right, round the back) and row as in the side pictures (the horizon at pixel 48)
CABIN_BEARING = np.radians(_az).reshape(-1).astype(np.float32)
CABIN_ROW = (((48. - _el * PPD) / 16. - .5).reshape(-1) / 2. - 1.).astype(np.float32)
_az, _el, FINE = directions()
_az, _el, FINE = np.radians(_az), np.radians(_el), FINE.reshape(-1)
RAYS = np.stack([np.cos(_el) * np.cos(_az), np.cos(_el) * np.sin(_az), -np.sin(_el)]).reshape(3, -1)   # forward, right, down in the calibrated frame


def camera_pixels(rpy, focal, width, height):
  """[80 * 384, (x, y)] float32: where the picture's pixels are in the full-resolution driver camera image"""
  forward, right, down = rot_from_euler(rpy) @ RAYS
  angle, across = np.arccos(np.clip(-forward, -1, 1)), np.hypot(right, down).clip(1e-9)
  r = focal * angle / across
  return np.stack([width / 2 - .5 - r * right, height / 2 - .5 + r * down], -1).astype(np.float32)


def corners(where, shape):
  """for each corner of the bilinear samples at these places: its number in the flat image, and its weight (0 outside of the image)"""
  x, y = (np.rint(where[:, i] * PARTS).astype(np.int32) for i in (0, 1))
  part = (y & PARTS - 1) * PARTS + (x & PARTS - 1)
  x >>= PART_BITS
  y >>= PART_BITS
  out = []
  for (dy, dx), weight in CORNERS:
    r, c = y + dy, x + dx
    inside = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
    out.append((np.where(inside, r * shape[1] + c, 0).astype(np.intp), weight.take(part) * inside))
  return out


class CabinWindows:
  """Holds the sampling tables of the current calibration. extract() takes the driver camera's full-resolution luma"""
  def __init__(self):
    self.made_for = self.tables = None

  def calibrate(self, rpy, focal, shape):
    made_for = (*map(float, rpy), float(focal), *shape)
    if made_for == self.made_for:
      return
    where = camera_pixels(np.asarray(rpy, dtype=float), focal, shape[1], shape[0])
    half = corners(where[~FINE] / 2 - .25, (shape[0] // 2, shape[1] // 2))
    # only the lines that the boxes read are halved
    number = np.concatenate([n[w > 0] for n, w in half])
    top, bottom = (number.min() // (shape[1] // 2), number.max() // (shape[1] // 2)) if len(number) else (0, 0)
    first = top * (shape[1] // 2)
    self.tables = slice(2 * top, 2 * bottom + 2), [(np.where(w > 0, n - first, 0), w) for n, w in half], corners(where[FINE], shape)
    self.made_for = made_for

  def extract(self, luma):
    """luma [H, W] uint8 (W, H even) -> [80, 384] uint8"""
    lines, coarse, fine = self.tables
    # full range, then halve by 2 x 2 mean, as vision/side.py
    sums = PAIR_SUM.take(np.ascontiguousarray(luma[lines]).view(np.uint16))
    half = (sums[::2] + sums[1::2] + 2) >> 2
    v = np.full(WIDTH * HEIGHT, .5, np.float32)
    v[~FINE] += sum(half.take(number) * weight for number, weight in coarse)
    luma = np.ascontiguousarray(luma)
    v[FINE] += sum(FULL_RANGE.take(luma.take(number)) * weight for number, weight in fine)
    return v.astype(np.uint8).reshape(HEIGHT, WIDTH)
