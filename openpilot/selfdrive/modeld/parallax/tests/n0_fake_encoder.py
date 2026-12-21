"""A stand-in encoder for the N0 encoder process tests (test_n0.py): features = the mean of the planes, after a delay. The encoder
path's file name gives the delay in seconds ('0', '0.3'); 'fail' makes the load fail, 'runfail' every run after the warm-up (an OSError,
as a USB error of the Chestnut)."""
import time
from pathlib import Path

import numpy as np


class FakeEncoder:
  def __init__(self, path: Path, sha256: str, shape=None):
    if path.name == 'fail':
      raise ValueError('the fake encoder does not load')
    self.run_fails = path.name == 'runfail'
    self.delay = 0. if self.run_fails else float(path.name)
    self.runs = 0
    self.shape = None if shape is None else tuple(shape)

  def run(self, planes):
    assert self.shape is None or planes.shape == self.shape, (planes.shape, self.shape)
    self.runs += 1
    if self.run_fails and self.runs > 1:
      raise OSError('the fake encoder fails')
    time.sleep(self.delay)
    return np.full((160, 256), planes.mean(), np.float32)
