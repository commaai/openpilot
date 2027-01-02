"""Springbok's result is older than that of the small model (vision 80 ms, policy 22 ms) and comes at 10 Hz. Consumers expect 20 Hz and an image age of 50 ms.

Every result makes two modelV2 messages, 50 ms apart. message() is the only place that decides what is in them.
"""
import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.drive_helpers import get_curvature_from_plan
from openpilot.selfdrive.modeld.constants import ModelConstants, Plan

T_IDXS = np.array(ModelConstants.T_IDXS)
X_IDXS = np.array(ModelConstants.X_IDXS)
FRAME_STEP = 2         # camera frames between two runs: 10 Hz
CONTEXT_STEP = 4       # camera frames between the two images the model sees: 0.2 s
STOCK_AGE = DT_MDL     # s, age of the image that the consumers of modelV2 are made for
MAX_AGE = 0.3          # s, a result that is older than this is not sent at all
MIN_SPEED = 1.0        # m/s, below it nothing is moved
MIN_LEAD_PROB = 0.5    # as radard


def next_frame(last: int | None, newest: int) -> int | None:
  """The frame to run on: the newest one that keeps the parity of the context. None: nothing new yet."""
  if last is None or newest < last:  # start, or camerad restarted
    return newest
  f = last + (newest - last) // FRAME_STEP * FRAME_STEP
  return f if f > last else None


class ImageHistory:
  """The warped images of the last frames. A missing one is replaced by the next older one, before the start by zeros."""
  def __init__(self):
    self.images: dict[int, np.ndarray] = {}  # [128, 256, 12 = narrow, wide]

  def update(self, frame: int, warped: np.ndarray) -> np.ndarray:
    """-> vision's input [128, 256, 24 = narrow old, narrow new, wide old, wide new]"""
    if self.images and frame <= max(self.images):
      self.images = {}  # never mix two clocks
    self.images = {f: x for f, x in self.images.items() if f > frame - 2 * CONTEXT_STEP}
    self.images[frame] = np.ascontiguousarray(warped.reshape(12, 128, 256).transpose(1, 2, 0))
    old = max((f for f in self.images if f <= frame - CONTEXT_STEP), default=None)
    x = np.empty((128, 256, 24), np.uint8)
    six = np.dtype('V6')  # the 6 channels of a camera move as one item
    for i, f in enumerate((old, frame)):
      x.view(six)[..., i::2] = np.zeros((), dtype=six) if f is None else self.images[f].view(six)
    return x


def move(outputs: dict[str, np.ndarray], s: float, v_ego: float) -> dict[str, np.ndarray]:
  """The parsed outputs as they would look s seconds later if the car follows the plan and every lead keeps its acceleration. Standing still: unchanged.
  Positions are in the car's frame at the time of the image, velocities, accelerations and rates in its frame at each time of the plan."""
  plan = outputs['plan'][0]
  if s <= 0. or v_ego < MIN_SPEED or plan[0, Plan.VELOCITY][0] < MIN_SPEED or not np.isfinite(plan).all():
    return outputs
  out = dict(outputs)
  t = T_IDXS + s
  new = np.stack([np.interp(t, T_IDXS, plan[:, i]) for i in range(plan.shape[1])], axis=1)
  # the car at s (t[0] == s); the plan does not start exactly at 0
  start = new[0, :3] - plan[0, :3]
  yaw = new[0, 11] - plan[0, 11]
  c, sn = np.cos(yaw), np.sin(yaw)

  def to_new_frame(x, y):
    dx, dy = x - start[0], y - start[1]
    return c * dx + sn * dy, -sn * dx + c * dy

  new[:, 0] += np.maximum(t - T_IDXS[-1], 0.) * plan[-1, Plan.VELOCITY][0]
  new[:, 0], new[:, 1] = to_new_frame(new[:, 0], new[:, 1])
  new[:, 2] -= start[2]
  new[:, 11] -= yaw
  out['plan'] = new.astype(plan.dtype)[None]

  # lines at fixed distances, [1, n, 33, (y, z)]
  for name in ('lane_lines', 'road_edges'):
    lines = outputs[name].copy()
    for line in lines[0]:
      x, y = to_new_frame(X_IDXS, line[:, 0])
      if np.all(np.diff(x) > 0):
        line[:, 0] = np.interp(X_IDXS, x, y)
        line[:, 1] = np.interp(X_IDXS, x, line[:, 1])
    out[name] = lines

  # leads [1, 3, 6, (x, y, v, a)], lead i is the one in LEAD_T_OFFSETS[i] seconds
  lead = outputs['lead'].copy()
  for i, prob in enumerate(outputs['lead_prob'][0]):
    if prob > MIN_LEAD_PROB:
      x, y, v, a = lead[0, i].T
      ds = np.maximum(v * s + .5 * a * s**2, 0.)  # a braking lead stops, it does not go back
      # it follows the road: the direction is that of the plan at its distance
      way = np.interp(x, np.maximum.accumulate(plan[:, 0]), plan[:, 11])
      lead[0, i, :, 0], lead[0, i, :, 1] = to_new_frame(x + ds * np.cos(way), y + ds * np.sin(way))
      lead[0, i, :, 2] = np.maximum(v + a * s, np.minimum(v, 0.))
  out['lead'] = lead
  return out


def lateral_accel_from_plan(plan: np.ndarray, action_t: float, v_ego: float) -> float:
  """what the action head's first value means (lateral acceleration at action_t), from the plan"""
  curv = get_curvature_from_plan(plan[:, Plan.T_FROM_CURRENT_EULER][:, 2], plan[:, Plan.ORIENTATION_RATE][:, 2], ModelConstants.T_IDXS, v_ego, action_t)
  return float(curv) * max(2.5, v_ego)**2


def message(outputs: dict[str, np.ndarray], age: float, v_ego: float, lat_action_t: float, later: float) -> dict[str, np.ndarray]:
  """The outputs for one message. age: of the image when the message is sent; later: seconds since the first message of this result (0: this is the first);
  lat_action_t: the lateral action_t the model was asked for. The action itself is for the time of the first message, its acceleration stays:
  neither the action head nor the plan knows how it changes within 50 ms."""
  out = move(outputs, age - STOCK_AGE, v_ego)
  if later > 0. and v_ego >= MIN_SPEED:
    plan = outputs['plan'][0]
    action = outputs['action'].copy()
    action[0, 0] += lateral_accel_from_plan(plan, lat_action_t + later, v_ego) - lateral_accel_from_plan(plan, lat_action_t, v_ego)
    out = out | {'action': action}
  return out
