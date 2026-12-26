"""Stand-ins for a camera (Camera) and for SideViews in the side net process tests (test_sidenet.py): the answer is the mean of the job's
bytes, after a delay. The weights path is size/what: the size of the net's answer, then the delay in seconds ('0', '0.3'); 'fail' does not
load, 'runfail' fails on every run."""
import time
from types import SimpleNamespace

import numpy as np

from ..heads.edge import C
from ..vision.sidenet import LOOKS, SIDE_JOB


class FakeSideNet:
  def __init__(self, path, sha256, shape):
    if path.name == 'fail':
      raise ValueError('the fake net does not load')
    self.name, self.runs = path.name, 0
    self.size = 1 + int(path.parent.name) + LOOKS * C

  def run(self, job):
    assert job.shape == SIDE_JOB
    self.runs += 1
    if self.runs > 1:   # the first is the process's own warm-up
      if self.name == 'runfail':
        raise OSError('the fake net fails')
      time.sleep(float(self.name))
    return np.full(self.size, job.mean(), np.float32)


class Camera:
  """a camera's VisionIpc client with these frames; the picture of frame f is full of grey f, or luma(f)"""
  def __init__(self, frames, connects=True, luma=None, shape=(760, 1344)):
    self.frames, self.connects, self.frame_id = list(frames), connects, -1
    self.luma, self.shape = luma, shape

  def is_connected(self):
    return self.connects

  def connect(self, wait):
    return self.connects

  def recv(self, timeout_ms):
    if not self.frames:
      return None
    f = self.frames.pop(0)
    self.frame_id = f
    luma = np.full(self.shape[0] * 1408, f, np.uint8) if self.luma is None else self.luma(f)
    return SimpleNamespace(data=luma, stride=1408, width=self.shape[1], height=self.shape[0])
