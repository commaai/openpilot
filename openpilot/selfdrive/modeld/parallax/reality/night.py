"""Makes the pictures of a dark street brighter, after the net. By day it changes nothing. A net that learned to do this itself has 'night' in its file"""
import numpy as np

# HOW STRONG: what the mean brightness of a darker street is lifted to, 0 to 1, and how many times the darkest places at most. Weaker: .20, 4
TARGET, MOST_GAIN = .28, 7.
SECONDS = 6.   # it follows the street so slowly: a street lamp must not make the picture pump
NEAR_BLACK = 2.   # percent of the street that become black. The net's black is a dark olive, and lifted with the rest that is a grey veil over the picture


def needed(weights):
  with np.load(weights) as f:
    return 'night' not in f.files


class Night:
  def __init__(self):
    self.time, self.mean, self.black = -np.inf, 0., 0.   # of the street over the last seconds, 0 to 1

  def curve(self):
    """[256]: how many times brighter each brightness gets, or None by day"""
    dark = (TARGET - self.mean) / TARGET
    if dark <= 0:
      return None
    black = self.black * dark ** .5   # comes in slowly at dusk
    mean = max((self.mean - black) / (1 - black), .01)
    gain = np.clip(TARGET * (1 - mean) / (mean * (1 - TARGET)), 1, MOST_GAIN)
    x = np.arange(256) / 255
    y = ((x - black) / (1 - black)).clip(0)
    return gain * y / (1 + (gain - 1) * y) / np.maximum(x, 1 / 255)   # begins with the slope gain and ends at 1: lamps and signs keep their shape

  def __call__(self, picture, now):
    """uint8 [rows, columns, 4], the last one: how much our own car covers. now: s"""
    brightest = np.maximum(np.maximum(picture[..., 0], picture[..., 1]), picture[..., 2])   # all three get its factor, so the hue stays
    street = np.bincount(brightest[::2, ::2][picture[::2, ::2, 3] < 128], minlength=256)
    if not street.any():
      return picture
    part = 1 - np.exp((self.time - now) / SECONDS)
    self.time = now
    mean = max(street @ np.arange(256) / street.sum() / 255, .01)
    self.mean = mean if part == 1 else self.mean ** (1 - part) * mean ** part   # as logarithms: a bright moment counts less
    self.black += part * (np.searchsorted(street.cumsum(), NEAR_BLACK / 100 * street.sum()) / 255 - self.black)
    curve = self.curve()
    if curve is None:
      return picture
    factor, new = np.round(curve * 256).astype(np.uint32).take(brightest), picture.copy()
    for k in range(3):   # one by one: 20 times faster than all at once
      new[..., k] = np.minimum(factor * picture[..., k] >> 8, 255)
    return new
