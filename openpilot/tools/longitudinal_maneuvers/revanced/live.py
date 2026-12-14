"""Run the wheel fit one model frame at a time in modeld."""
from collections import deque

import numpy as np

from openpilot.tools.longitudinal_maneuvers.revanced.fit import history
from openpilot.tools.longitudinal_maneuvers.revanced.wheel_fit import WARMUP, WEIGHTS, design, features, predict, tree_features

# 550 ms after publication. this covers the actuator delay plus the smoothing in modeld
HEAD = 2


class LongFit:
  def __init__(self):
    with np.load(WEIGHTS, allow_pickle=False) as params:
      self.params = dict(params)
    self.frames = deque(maxlen=WARMUP + 1)

  def reset(self):
    self.frames.clear()

  def update(self, model) -> float | None:
    """model is a modelV2 with the action from master, as in the training logs. None until there is enough history."""
    row = np.asarray(features(model), dtype=np.float32)
    if not np.isfinite(row).all():
      self.reset()
      return None
    self.frames.append(row)
    if len(self.frames) < self.frames.maxlen:
      return None
    inputs = np.asarray(self.frames)
    regression, trees = design(history(inputs), tree_features(inputs))
    return float(predict(regression[-1:], trees[-1:], self.params)[0, HEAD])
