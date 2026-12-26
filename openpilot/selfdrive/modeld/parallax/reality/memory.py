"""Shared memory between modeld (Features), realityviewd and the screen (Pictures). No one waits for another: the newest wins.
The files stay when a process ends, so that the others keep their hold on them."""
import os
import time
from typing import NamedTuple

import numpy as np

from openpilot.common.swaglog import cloudlog
from .pose import EYE, HEIGHT, WIDTH

FOLDER = '/dev/shm' if os.path.isdir('/dev/shm') else '/tmp'
# the vision features in the head's input row (context/indexes.py FRAME_LAYOUT): the narrow and the wide camera's cells
CELLS, GRID = slice(18456, 21528), slice(2066, 18450)
N_CELLS, N_GRID = CELLS.stop - CELLS.start, GRID.stop - GRID.start
HEAD = 64  # bytes


def shared(name, size):
  path = f'{FOLDER}/{name}.{size}'
  if not os.path.exists(path):
    new = f'{path}.{os.getpid()}'
    with open(new, 'wb') as f:
      f.truncate(size)
    try:
      os.link(new, path)
    except FileExistsError:   # another process was faster: all must hold the same file
      pass
    os.unlink(new)
  return np.memmap(path, np.uint8, 'r+')


class Features:
  """the vision features of modeld's newest frame"""
  def __init__(self):
    m = shared('reality_view_features', HEAD + (N_CELLS + N_GRID) * 4)
    self.head, self.x = m[:HEAD].view(np.int64), m[HEAD:].view(np.float32)   # head: started, done, frame

  def write(self, row, frame_id):
    n = self.head[0] = self.head[0] + 1
    self.x[:N_CELLS] = row[CELLS]
    self.x[N_CELLS:] = row[GRID]
    self.head[2] = frame_id
    self.head[1] = n

  def frame(self):
    return int(self.head[2])

  def read(self, frame_id):
    """the features of this frame, or None when they are not there"""
    n = int(self.head[1])
    if self.frame() != frame_id:
      return None
    x = np.array(self.x)
    if self.head[0] != n:   # written while we read
      return None
    return x[:N_CELLS].reshape(1, 128, 24), x[N_CELLS:].reshape(1, 32, 512)

  def newest(self):
    """modeld's newest frame and its features. When modeld is just writing them, a little later"""
    for _ in range(20):
      frame = self.frame()
      seen = self.read(frame)
      if seen is not None:
        break
      time.sleep(.002)
    return frame, seen


class ModelFeatures:
  """Features for modeld: driving goes on when this fails"""
  def __init__(self):
    self.features = None
    try:
      self.features = Features()
    except Exception:
      cloudlog.exception("reality view gets no features")

  def write(self, row, frame_id):
    if self.features is None or row is None:
      return
    try:
      self.features.write(row, frame_id)
    except Exception:
      cloudlog.exception("reality view gets no more features")
      self.features = None


class Wish(NamedTuple):
  """what the screen wants to see"""
  angle: float = 0.   # radians that the camera is swung around the car to the left
  height: float = EYE[2]   # m over the road
  brake: float = 0.   # the lamps of our own car, 1: lit
  left: float = 0.
  right: float = 0.
  touched: float = 0.   # 1: a finger turns the view


class Pictures:
  """two pictures in turn, and what the screen asks for"""
  def __init__(self):
    m = shared('reality_view_pictures', 2 * HEAD + 2 * HEIGHT * WIDTH * 4)   # room for the largest
    self.head, self.wish = m[:HEAD].view(np.float64), m[HEAD:2 * HEAD].view(np.float64)   # head: number, time, both angles and heights, rows, columns
    self.pictures = m[2 * HEAD:].reshape(2, -1)

  # realityviewd
  def clear(self):
    self.head[:] = 0

  def write(self, picture, wish):
    """picture: uint8 [rows, columns, 4], at most HEIGHT x WIDTH: colour, and how much our own car covers. wish: what it was drawn for"""
    n = int(self.head[0]) + 1
    k = n % 2
    self.head[6:8] = picture.shape[:2]
    self.pictures[k, :picture.size] = picture.ravel()
    self.head[2 + 2 * k:4 + 2 * k] = wish.angle, wish.height
    self.head[1] = time.monotonic()
    self.head[0] = n

  def wished(self):
    """what the screen wants, or None when no screen shows the view"""
    return Wish(*self.wish[1:1 + len(Wish._fields)].tolist()) if time.monotonic() - self.wish[0] < 1. else None

  # the screen
  def ask(self, wish):
    self.wish[1:1 + len(wish)] = wish
    self.wish[0] = time.monotonic()

  def newest(self):
    """(number of the picture, the picture, its angle and height, s since it was drawn), or None"""
    n = int(self.head[0])
    if not n:
      return None
    k, rows, columns = n % 2, *(int(a) for a in self.head[6:8])
    picture = self.pictures[k, :rows * columns * 4].reshape(rows, columns, 4)
    return n, picture, tuple(self.head[2 + 2 * k:4 + 2 * k].tolist()), time.monotonic() - float(self.head[1])
