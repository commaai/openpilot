"""Run the wheel fit one model frame at a time in modeld."""
from collections import deque

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.tools.longitudinal_maneuvers.revanced.fit import history
from openpilot.tools.longitudinal_maneuvers.revanced.lateral import LateralFit
from openpilot.tools.longitudinal_maneuvers.revanced.wheel_fit import WARMUP, WEIGHTS, design, features, predict, tree_features

# First wheel target, 150 ms after publication on the training route.
HEAD = 0
INPUT_WIDTH = 1234  # Feature layout used to train wheel_fit.npz
MAX_FRAME_GAP_NS = round(1.7 * DT_MDL * 1e9)
BIG_CHECKPOINT = 'f22e06e5-3b3f-48d2-a6b9-2f32dc20e707/56320/96459b27-133d-440c-9c50-3eb0f95bcb58/32768'


class LongFit:
  def __init__(self, *, big=False):
    self.big = big
    with np.load(WEIGHTS.with_name('big_wheel_fit.npz') if big else WEIGHTS, allow_pickle=False) as params:
      self.params = dict(params)
    self.frames = deque(maxlen=WARMUP + 1)
    self.reset()

  def reset(self):
    self.frames.clear()
    self.last_frame_id = None
    self.last_eof = None

  def update(self, model) -> float | None:
    """model is a modelV2 with the action from master, as in the training logs. None until there is enough history."""
    return self.estimate() if self.observe(model) else None

  def observe(self, model) -> bool:
    """Add one frame to the history without a prediction. True when the history is full."""
    if model.big != self.big or not model.timestampEof:
      self.reset()
      return False
    if self.last_frame_id is not None and (model.frameId != self.last_frame_id + 1 or
                                          not 0 < model.timestampEof - self.last_eof < MAX_FRAME_GAP_NS):
      self.reset()

    row = np.asarray(features(model), dtype=np.float32)
    if row.shape != (INPUT_WIDTH,) or not np.isfinite(row).all():
      self.reset()
      return False
    self.last_frame_id = model.frameId
    self.last_eof = model.timestampEof
    self.frames.append(row)
    return len(self.frames) == self.frames.maxlen

  def estimate(self) -> float | None:
    """The fit for the last observed frame. Call only after observe returned True."""
    inputs = np.asarray(self.frames)
    regression, trees = design(history(inputs), tree_features(inputs))
    accel = float(predict(regression[-1:], trees[-1:], self.params)[0, HEAD])
    if not np.isfinite(accel):
      self.reset()
      return None
    return accel


def load_fits(model_y: bool, big: bool, checkpoint: str = '') -> tuple[LongFit | None, LateralFit | None]:
  # The big pair was trained on the Model Y with one specific vision model and actor.
  if big and (not model_y or checkpoint != BIG_CHECKPOINT):
    return None, None
  return LongFit(big=big), LateralFit(big=big) if model_y else None
