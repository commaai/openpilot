"""Run the wheel fit one model frame at a time in modeld."""
from collections import deque

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.tools.longitudinal_maneuvers.revanced.fit import history
from openpilot.tools.longitudinal_maneuvers.revanced.wheel_fit import WARMUP, WEIGHTS, design, features, predict, tree_features

# First wheel target, 150 ms after publication on the training route.
HEAD = 0
INPUT_WIDTH = 1234  # Feature layout used to train wheel_fit.npz
MAX_FRAME_GAP_NS = round(1.7 * DT_MDL * 1e9)


class LongFit:
  def __init__(self):
    with np.load(WEIGHTS, allow_pickle=False) as params:
      self.params = dict(params)
    self.frames = deque(maxlen=WARMUP + 1)
    self.reset()

  def reset(self):
    self.frames.clear()
    self.last_frame_id = None
    self.last_eof = None

  def update(self, model) -> float | None:
    """model is a modelV2 with the action from master, as in the training logs. None until there is enough history."""
    if model.big or not model.timestampEof:
      self.reset()
      return None
    if self.last_frame_id is not None and (model.frameId != self.last_frame_id + 1 or
                                          not 0 < model.timestampEof - self.last_eof < MAX_FRAME_GAP_NS):
      self.reset()

    row = np.asarray(features(model), dtype=np.float32)
    if row.shape != (INPUT_WIDTH,) or not np.isfinite(row).all():
      self.reset()
      return None
    self.last_frame_id = model.frameId
    self.last_eof = model.timestampEof
    self.frames.append(row)
    if len(self.frames) < self.frames.maxlen:
      return None
    inputs = np.asarray(self.frames)
    regression, trees = design(history(inputs), tree_features(inputs))
    accel = float(predict(regression[-1:], trees[-1:], self.params)[0, HEAD])
    if not np.isfinite(accel):
      self.reset()
      return None
    return accel
