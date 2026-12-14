"""Estimate plan-long at the model output, before cruise, curve or lead limits."""
import numpy as np

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.drive_helpers import get_accel_from_plan, get_accel_from_plan_horizon, smooth_value
from openpilot.selfdrive.modeld.constants import ModelConstants

SMOOTH_SECONDS = 0.3  # modeld on the recorded master commit


def plan_long(inputs, delay, speed):
  times = np.asarray(ModelConstants.T_IDXS)
  action_time = delay + SMOOTH_SECONDS + 1.5 * DT_MDL
  alpha = smooth_value(1., 0., SMOOTH_SECONDS)
  logged = inputs[:, 0].astype(float)
  raw = logged + (1 / alpha - 1) * np.diff(logged, prepend=0.)
  offset = FirstOrderFilter(0., 3., DT_MDL)
  result = np.zeros(len(inputs))
  plan = inputs[:, 3:3 + 18 * len(times)].reshape(len(inputs), 18, -1).astype(float)
  boost = np.interp(speed, [10., 20., 25.], [0.2, 0.3, 0.42]) * np.clip(raw - 0.2, 0., 2.8)
  for i, row in enumerate(plan):
    near = get_accel_from_plan(row[6], row[9], times, action_time)
    near += boost[i] - offset.update(near - raw[i])
    accel = get_accel_from_plan_horizon(near, row[6], row[9], row[0], row[1], row[3], times, action_time)
    result[i] = smooth_value(accel, result[i-1], SMOOTH_SECONDS)
  return result
