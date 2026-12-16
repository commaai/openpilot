"""Predict steering curvature 200 ms after publication from the driving model's outputs."""
from pathlib import Path

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants as MC
from openpilot.tools.longitudinal_maneuvers.revanced.wheel_fit import PLAN_END, WARMUP

WEIGHTS = Path(__file__).with_name('lateral.npz')
SPEED_FLOOR = 4.  # Keep curvature errors visible at low speed.
MAX_ACTION_DELTA = .9
KNOTS = np.array([0, 4, 6, 8, 10, 12, 15, 19])
TIMES = np.asarray(MC.T_IDXS, dtype=np.float32)
LAGS = (1, 2, 5, 10)
LEAD_END = PLAN_END + len(MC.LEAD_T_OFFSETS) * (1 + 8 * MC.LEAD_TRAJ_LEN)
EDGE_END = LEAD_END + 2 * (MC.NUM_LANE_LINES + MC.NUM_ROAD_EDGES) * MC.IDX_N
NOMINAL = 4  # Scaled yaw rate at knot 6, 352 ms into the plan.
DESIRE_DECAY = .65  # seconds
DESIRE_FAMILIES = 3  # turn, lane change, keep
DESIRE_STATE = -(1 + MC.DESIRE_PRED_LEN) * DESIRE_FAMILIES
YAW_TREND = LAGS.index(5) * 16 + NOMINAL - 2  # Plan at 352 ms compared to five frames ago.


def scale(speed):
  return np.maximum(speed, SPEED_FLOOR)**2


def motion_features(plan, action, speed):
  # wheel_fit.features packs xyz, position spreads, velocity, acceleration, orientation and rate.
  velocity = np.hypot(plan[:, 6], plan[:, 7])
  v = np.maximum(velocity[:, 0], SPEED_FLOOR)
  rate = plan[:, 17, KNOTS]
  scaled = rate * v[:, None]**2 / np.maximum(velocity[:, KNOTS], 1.5)
  heading = plan[:, 14, KNOTS[1:]] * v[:, None] / TIMES[KNOTS[1:]]
  motion = np.column_stack([scaled, rate[:, [0, 2, 4, 6]] * v[:, None], heading[:, [0, 1, 3, 5]],
                            plan[:, 10, KNOTS[:5]], plan[:, 7, KNOTS[:4]], plan[:, 12, KNOTS[:4]], plan[:, 15, KNOTS[:4]]])
  motion = np.clip(motion, -8., 8.)
  current = np.column_stack([action * scale(speed), np.clip(action * v**2, -8., 8.), motion])
  curvature = motion[:, 1] / v**2
  context = np.column_stack([1 / (1 + (speed / 4.)**2), 1 / (1 + (speed / 12.)**2), np.tanh((speed - 21.) / 6.),
                             np.tanh(abs(curvature) * 35.), np.tanh(abs(motion[:, 1]) / 1.5), np.tanh(plan[:, 9, 0])])
  interactions = current[:, :10, None] * context[:, None, :]
  # Past actions can contain held steering at standstill. Only difference the model's planned motion.
  index = np.arange(len(plan))
  history = np.column_stack([motion[:, :16] - motion[np.maximum(index - lag, 0), :16] for lag in LAGS])
  return np.column_stack([current, interactions.reshape(len(plan), -1)]), history


def context_features(inputs, plan):
  # Pool the entire ten-second plan. Keep the farthest point in the last bin.
  pooled = plan[:, :, :-1].reshape(len(plan), 18, 8, 4).mean(-1)
  pooled[:, :, -1] = (pooled[:, :, -1] * 4 + plan[:, :, -1]) / 5
  leads = inputs[:, PLAN_END:LEAD_END].reshape(len(plan), len(MC.LEAD_T_OFFSETS), -1)
  lines = inputs[:, LEAD_END:EDGE_END].reshape(len(plan), MC.NUM_LANE_LINES + MC.NUM_ROAD_EDGES, 2, MC.IDX_N)
  lines = np.concatenate([lines[..., :-1].reshape(*lines.shape[:-1], 8, 4).mean(-1), lines[..., -1:]], axis=-1)
  prob = inputs[:, EDGE_END:EDGE_END + 10]
  meta = inputs[:, EDGE_END + 10:]
  end = 2 + (1 + MC.DESIRE_PRED_LEN) * MC.DESIRE_LEN
  desire = meta[:, 2:end].reshape(len(plan), -1, MC.DESIRE_LEN)

  # Reflection swaps left and right, negates lateral positions, roll and yaw, and preserves spreads.
  left, right = lines[:, [0, 1, 4]], lines[:, [3, 2, 5]]
  lane_odd = np.concatenate([left[:, :, 0] + right[:, :, 0], left[:, :, 1] - right[:, :, 1]], axis=2)
  lane_even = np.concatenate([left[:, :, 0] - right[:, :, 0], left[:, :, 1] + right[:, :, 1]], axis=2)
  p_left, p_right = prob[:, [0, 1, 4, 5, 8]], prob[:, [3, 2, 7, 6, 9]]
  d_left, d_right = desire[:, :, 1:7:2], desire[:, :, 2:7:2]
  first_y = 1 + MC.LEAD_TRAJ_LEN
  last_y = first_y + MC.LEAD_TRAJ_LEN

  def stack(*blocks):
    return np.column_stack([block.reshape(len(plan), -1) for block in blocks])

  odd = stack(pooled[:, [1, 7, 10, 12, 14, 15, 17]], leads[:, :, first_y:last_y], lane_odd, p_left - p_right, d_left - d_right)
  even = stack(inputs[:, [0, 2]], pooled[:, [0, 2, 3, 4, 5, 6, 8, 9, 11, 13, 16]], leads[:, :, :first_y], leads[:, :, last_y:],
               lane_even, p_left + p_right, d_left + d_right, desire[:, :, [0, 7]], meta[:, :2], meta[:, end:])
  return odd, even


def design(inputs, speed, *, latest=False):
  plan = inputs[:, 3:PLAN_END].reshape(len(inputs), 18, MC.IDX_N)
  current, history = motion_features(plan, inputs[:, 1], speed)
  rows = slice(-1, None) if latest else slice(None)
  return current[rows], history[rows], *context_features(inputs[rows], plan[rows])


def normalize(parts, center, spread):
  matrix = np.clip((np.column_stack(parts) - center) / spread, -6., 6.)
  # Unsigned context can modulate an existing curve. It cannot learn a permanent steering bias.
  matrix[:, -parts[-1].shape[1]:] *= np.tanh(parts[0][:, NOMINAL:NOMINAL+1])
  return matrix


def desire_features(parts, desire, age):
  motion, history, odd, _ = parts
  # Each family shares weights for mirrored left/right maneuvers. The model
  # reports left minus right, while positive curvature turns to the right.
  family = (desire - 1) // 2
  direction = -1 if desire % 2 else 1
  support = np.clip(-direction * odd[:, DESIRE_STATE + family], 0., 1.)
  gain = min(1., (age + 1) / 2.) * support
  recent = np.exp(-age * DT_MDL / DESIRE_DECAY)
  disagreement = np.tanh((motion[:, NOMINAL] - motion[:, 0]) / .45)
  trend = np.tanh(history[:, YAW_TREND] / .35)
  shape = np.tanh((motion[:, 9] - motion[:, 7]) / .6)  # 3.53 s versus 1.41 s
  return np.column_stack([direction * gain * recent, disagreement * gain, disagreement * gain * recent,
                          trend * gain * recent, shape * gain * recent]).astype(np.float32)


def predict(parts, speed, params, desire=0, age=0):
  normalized = normalize(parts, params['center'], params['spread'])
  estimate = parts[0][:, NOMINAL] + normalized @ params['coeff']
  if 1 <= desire <= 2 * DESIRE_FAMILIES:
    estimate += desire_features(parts, desire, age) @ params['intent'][(desire - 1) // 2]
  # Bound the change from the original action in speed-scaled curvature units.
  # Retain some response to the model even when the plan disagrees with it.
  action = parts[0][:, 0]
  return (action + MAX_ACTION_DELTA * np.tanh(estimate - action)) / scale(speed)


class LateralFit:
  def __init__(self, *, big=False):
    with np.load(WEIGHTS.with_name('big_lateral.npz') if big else WEIGHTS, allow_pickle=False) as archive:
      self.params = dict(archive)

  def curvature(self, frames, speed: float, desire: int = 0, age: int = 0) -> float | None:
    # LongFit already checks width, finiteness and continuity, and clears its deque on every reset.
    if len(frames) <= WARMUP or not np.isfinite(speed):
      return None
    inputs = np.stack([frames[i] for i in range(-max(LAGS)-1, 0)])
    speeds = np.full(len(inputs), speed, dtype=np.float32)  # Only the current action depends on measured speed.
    value = float(predict(design(inputs, speeds, latest=True), speeds[-1:], self.params, desire, age)[0])
    return value if np.isfinite(value) else None
