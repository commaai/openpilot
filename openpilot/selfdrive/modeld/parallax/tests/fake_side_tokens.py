"""A stand-in for SideTokens in test_sidetokens.py: every token is the mean of the pictures, after a delay. The weights path's file name
gives the delay in seconds ('0', '30'); 'fail' does not load"""
import time

import numpy as np

from ..vision.sidetokens import TOKENS


class FakeSideTokens:
  def __init__(self, path, sha256, shape):
    if path.name == 'fail':
      raise ValueError('the fake encoder does not load')
    self.delay, self.runs = float(path.name), 0

  def run(self, pair):
    self.runs += 1
    if self.runs > 1:   # the first is the process's own warm-up
      time.sleep(self.delay)
    return np.full(TOKENS, pair.mean(), np.float32)
