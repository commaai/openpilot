"""The part of a camera picture that the warp to the big model reads. Only that part goes to the Chestnut: the whole pictures take
11 ms a frame over USB, and the warp uses a sixth of them. The warp takes single pixels (the nearest one), so from a window that holds all of
them it makes the same bytes as from the whole picture.

Why it matters: in the car the whole loop took 50 ms and more after 15 minutes. Then the model falls behind the camera, drives on pictures
over 100 ms old and drops one now and then. The window takes 7 ms off the loop (measured on a rack, 41.1 to 33.8 ms)."""
from pathlib import Path

import numpy as np

from openpilot.common.transformations.model import MEDMODEL_INPUT_SIZE

# rows, columns for the narrow and the wide camera: room for every calibration that calibrationd allows (337 x 662, 263 x 519 pixels)
SIZES = ((368, 704), (288, 544))
MARGIN = 4  # px, for the rounding of the warp, two in the chroma
CORNERS = np.array([[x, y, 1.] for x in (0, MEDMODEL_INPUT_SIZE[0] - 1) for y in (0, MEDMODEL_INPUT_SIZE[1] - 1)]).T


def window_warp_path(width: int, height: int) -> Path:
  """made by compile_window_warp.py. Make it again when SIZES or tinygrad changes"""
  return Path(__file__).with_name(f'big_window_{width}x{height}_tinygrad.pkl')


def window_bytes(size: tuple[int, int]) -> int:
  return size[0] * size[1] * 3 // 2


def window_start(transform: np.ndarray, size: tuple[int, int], width: int, height: int) -> tuple[int, int] | None:
  """The first row and column (even) of the window with all the pixels that the warp reads, or None if they do not fit. The warp maps
  lines to lines, so the outermost pixels are those of the corners"""
  x, y, w = transform.astype(np.float64) @ CORNERS
  if not (np.isfinite(transform).all() and (w > 1e-6).all()):
    return None
  start = []
  for at, n, most in ((y / w, size[0], height), (x / w, size[1], width)):
    first, last = (int(np.clip(v, 0, most - 1)) for v in (np.floor(at.min()) - MARGIN, np.ceil(at.max()) + MARGIN))
    s = int(np.clip((first + last + 1 - n) // 4 * 2, 0, most - n))
    if first < s or last >= s + n:
      return None
    start.append(s)
  return start[0], start[1]


def cut(out: np.ndarray, picture: np.ndarray, start: tuple[int, int], size: tuple[int, int], stride: int, y_height: int) -> None:
  """copy the window of an NV12 picture: luma, then the chroma of the same place"""
  (row, col), (h, w) = start, size
  rows = picture.reshape(-1, stride)
  out[:h * w].reshape(h, w)[:] = rows[row:row + h, col:col + w]
  out[h * w:].reshape(h // 2, w)[:] = rows[y_height + row // 2:y_height + (row + h) // 2, col:col + w]
