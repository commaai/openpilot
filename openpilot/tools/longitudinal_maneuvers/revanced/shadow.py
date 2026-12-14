"""Independent, model-only shadow observer. Prints predictions and never publishes vehicle commands."""
import argparse
from collections import deque
from pathlib import Path

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.drive_helpers import should_stop, smooth_value
from openpilot.tools.longitudinal_maneuvers.revanced.baseline import SMOOTH_SECONDS
from openpilot.tools.longitudinal_maneuvers.revanced.extract import features
from openpilot.tools.longitudinal_maneuvers.revanced.fit import LAGS, WINDOW, history, predict, bounded_action

FRAMES = round(max(LAGS) / DT_MDL) + WINDOW
WEIGHTS = Path(__file__).with_name('weights.npz')


class Predictor:
  def __init__(self, weights=WEIGHTS):
    with np.load(weights) as archive:
      self.params = dict(archive)
    self.frames = deque(maxlen=FRAMES)
    self.reset()

  def reset(self):
    self.frames.clear()
    self.last_time = None
    self.filtered_action = 0.

  def update(self, timestamp, row):
    if self.last_time is not None and not 0 < timestamp - self.last_time < 1.7 * DT_MDL:
      self.reset()
    if not np.isfinite(row).all():
      self.reset()
      return None
    self.last_time = timestamp
    self.frames.append(row)
    if len(self.frames) < FRAMES:
      return None
    vector = history(np.asarray(self.frames, dtype=np.float32))[-1:]
    current = predict(vector, self.params)[0]
    return bounded_action(current)

  def observe(self, model, timestamp, v_ego, plan_long):
    if model.big or not len(model.position.x):
      self.reset()
      return None
    if self.last_time is not None and not 0 < timestamp - self.last_time < 1.7 * DT_MDL:
      self.reset()
    row = features(model)
    if plan_long:
      # On this branch desiredAcceleration has already passed through plan-long.
      # Restore the smoothed action used on the master logs that trained the fit.
      raw = model.action.actionAcceleration
      if not np.isfinite(raw):
        self.reset()
        return None
      self.filtered_action = smooth_value(raw, self.filtered_action, SMOOTH_SECONDS)
      row[0] = self.filtered_action
      row[2] = float(should_stop(v_ego, raw))
    return self.update(timestamp, row)


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('--master', action='store_true', help='modelV2 contains the original smoothed action')
  args = parser.parse_args()
  predictor = Predictor()
  sm = messaging.SubMaster(['modelV2', 'carState'], poll='modelV2')
  print('modelMonoTime,a150,a350,a550,a1000')
  while True:
    sm.update()
    if not sm.updated['modelV2'] or not sm.all_checks():
      predictor.reset()
      continue
    stamp = sm.logMonoTime['modelV2']
    result = predictor.observe(sm['modelV2'], stamp * 1e-9, sm['carState'].vEgo, not args.master)
    if result is not None:
      print(stamp, *result, sep=',', flush=True)
