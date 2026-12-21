"""A stand-in encoder for the N0 encoder process tests (test_n0.py): features = the mean of the planes, after a delay. The encoder
path's file name gives the delay in seconds ('0', '0.3'); 'fail' makes the load fail."""
import time
from pathlib import Path

import numpy as np


class FakeEncoder:
  def __init__(self, path: Path, sha256: str):
    if path.name == 'fail':
      raise ValueError('the fake encoder does not load')
    self.delay = float(path.name)

  def run(self, planes):
    time.sleep(self.delay)
    return np.full((160, 256), planes.mean(), np.float32)
