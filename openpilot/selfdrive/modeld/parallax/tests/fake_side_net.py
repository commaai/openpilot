"""A stand-in for SideViews in the side net process tests (test_sidenet.py): the answer is the mean of the newest pictures, after a
delay. The weights path's file name gives the delay in seconds ('0', '0.3'); 'fail' does not load, 'runfail' fails on every run."""
import time

import numpy as np

from ..heads.edge import C
from ..vision.sidenet import LOOKS, answer_size, side_weights
from .test_sidenet import side_params


class FakeSideNet:
  def __init__(self, path, sha256, shape):
    if path.name == 'fail':
      raise ValueError('the fake net does not load')
    self.name, self.shape, self.runs = path.name, shape, 0
    self.size = answer_size(side_weights(side_params(wide=len(shape) == 1))) + LOOKS * C   # the wide pictures come as one row of bytes

  def run(self, pictures):
    assert pictures.shape == self.shape
    self.runs += 1
    if self.runs > 1:   # the first is the process's own warm-up
      if self.name == 'runfail':
        raise OSError('the fake net fails')
      time.sleep(float(self.name))
    return np.full(self.size, pictures[0].mean(), np.float32)
