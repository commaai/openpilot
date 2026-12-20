"""Causal 20 Hz Parallax v3 inputs in the original simulator's camera and signal convention."""
from bisect import bisect_right
from collections import deque
from functools import lru_cache
import hashlib
from operator import itemgetter
from pathlib import Path

import numpy as np
from .bank import PoseBank
from ..heads.geometry import cells_from_slots, from_grid, prepare_slot

STATS_SHA256 = '3b064a8db6e4f3130898155fdf47e7bbff0eda4968f5f50141498613b0cf8d0e'
POWERS = np.array([1., 2., 3., 5.])[:, None] ** np.arange(5)
DERIV = POWERS[:, :4] * np.arange(1, 5)
MOTION = np.delete(np.arange(48), [19, 20, 21, 22, 43, 44, 45, 46])
SLOTS_S = np.array([3., 8., 20.])
SLOTS_M = np.array([15., 40., 80.])
TTL = 300.
RATE = 20
SIDE_PAST = 10  # the older side strip, frames before the slot frame (training: strips.PAST)
SIDE_REUSE = 4  # frames: a slot frame without tokens reads the newest tokens up to 0.2 s older
SIDE_KEEP = 24  # frames of strips kept: the source frame lags the newest by 3 frames, plus SIDE_PAST and a bridge
# history slots: only frames 4k back from the source frame, and a frame may serve several slots (training holds 5 Hz frames)
SLOT_STRIDE = 4
SLOT_REUSE = True
MEMORY_PHASE = 2


@lru_cache(maxsize=1)
def statistics():
  path = Path(__file__).with_name('stats.npz')
  if hashlib.sha256(path.read_bytes()).hexdigest() != STATS_SHA256:
    raise ValueError('Unexpected v3 normalization data')
  with np.load(path, allow_pickle=False) as archive:
    return dict(archive)


def project(summary):
  s = statistics()
  row = (np.asarray(summary, dtype=float) - s['mean']) / s['std']
  return (row.clip(-6., 6.) @ s['proj']).clip(-6., 6.).astype(np.float32)


class History:
  def __init__(self):
    self.rows = deque()
    self.distance = 0.
    self.tick = -1

  def update(self, speed, summary, frame_id):
    self.tick += 1
    self.now = self.tick / RATE
    self.station = self.distance
    # keep every 4th camera frame by frame ID, as the training taps (5 Hz), also after a restart
    if frame_id % 4 == MEMORY_PHASE:
      self.rows.append((self.now, self.station, self.tick + 1 >= 136, project(summary)))
    while self.rows and self.now - self.rows[0][0] > 20.215 and (
        self.now - self.rows[0][0] > TTL or self.station - self.rows[0][1] > 88.):
      self.rows.popleft()
    self.distance += min(45., max(0., speed)) * .05

  def context(self):
    # binary search on the rows: copying all of them every frame costs ~1 ms on the device after a few minutes stopped
    rows = self.rows
    index = np.array([bisect_right(rows, self.now - s, key=itemgetter(0)) for s in SLOTS_S] +
                     [bisect_right(rows, self.station - s, key=itemgetter(1)) for s in SLOTS_M]) - 1
    idx = index.clip(min=0)
    t, m = np.array([rows[j][0] for j in idx]), np.array([rows[j][1] for j in idx])
    eligible, memory = [rows[j][2] for j in idx], [rows[j][3] for j in idx]
    ages, distance = self.now - t, self.station - m
    valid = (index >= 0) & np.array(eligible) & (ages >= 2.) & (self.now - rows[-1][0] <= .215)
    valid[:3] &= ages[:3] <= SLOTS_S + .215
    valid[3:] &= (ages[3:] <= TTL) & (distance[3:] <= SLOTS_M + 8.)
    tags = np.column_stack((np.eye(6), np.log1p(ages) / 3., np.log1p(distance) / 5.))
    older = np.column_stack((np.stack(memory), tags)).astype(np.float32)
    older[~valid] = 0.
    return older, valid


class Context:
  """One instance per camera stream. Feed each consecutive Big inference exactly once.

  max_bridge: skipped frames filled with the last inputs instead of a reset (0 for offline replay,
  where Big restarts with the context)."""

  def __init__(self, max_bridge=0):
    self.stats = statistics()
    self.max_bridge = max_bridge
    # traffic side, as driverMonitoringState.isRHD. Training gives 0 for left-hand drive, 1 for right-hand drive
    self.rhd = False
    self.reset()

  def reset(self):
    self.last_frame_id = self.timestamp_ns = None
    self.history = History()
    self.snap = PoseBank(max_age=TTL, stride=SLOT_STRIDE, reuse=SLOT_REUSE)
    self.frames = {}
    self.views = deque(maxlen=4)
    self.motion = deque(maxlen=27)
    self.tokens = deque(maxlen=31)
    self.side = self.lamp_ticks = 0
    self.lamp_distance = self.previous_speed = 0.
    self.source_frame = self.source_timestamp_ns = None
    self.last_inputs = None
    # side view: the strips of the recent frames, the tokens of each source frame and the frame ID of each tick, by frame ID
    self.strips = {}
    self.side_tokens = {}
    self.tick_frame = {}
    self.side_inputs = None
    # driver camera: the resized frames of the recent frames and the tokens of each source frame, by frame ID
    self.driver = {}
    self.dcam_tokens = {}
    self.dcam_inputs = None

  def _observe(self, v, k, left, right, lanes, poly):
    side = int(right) - int(left)
    if side and side == self.side:
      self.lamp_ticks += 1
      self.lamp_distance += (self.previous_speed + max(0., v)) / (2 * RATE)
    else:
      self.lamp_ticks = 0
      self.lamp_distance = 0.
    self.side, self.previous_speed = side, max(0., v)
    lamps = [side, float(side != 0), np.log1p(self.lamp_ticks / RATE), np.log1p(self.lamp_distance)]
    self.motion.append([v, k * v])
    motion = np.asarray(self.motion)
    velocity_change = v - motion[-21, 0] if len(motion) > 20 else 0.
    dh = 0.
    if len(motion) == 27:
      yaw = motion[:-6, 1]
      dh = np.sum((1 / RATE) * (yaw[1:] + yaw[:-1]) / 2.)
    velocity = DERIV @ poly[:, 1:].T
    path = np.column_stack((POWERS[:, 1:] @ poly[1, 1:], np.linalg.norm(velocity, axis=1) - v,
                            np.degrees(np.arctan2(velocity[:, 1], np.maximum(velocity[:, 0], 1.)))))
    self.tokens.append(np.r_[v, velocity_change, np.degrees(dh), lanes, path.ravel(), lamps, v * dh])

  def _inputs(self):
    states = np.asarray(self.tokens)[[30, 20, 10, 0]]
    s = self.stats
    x = np.column_stack(((states - s['center']) / s['scale'],
                         (states[0] - states - s['diffmean']) / s['diffstd'])).clip(-6., 6.).astype(np.float32)
    raw = states[:, 19:23]
    lamps = np.column_stack((raw[:, 0] < 0, raw[:, 0] > 0, raw[:, 2] / 3., raw[:, 3] / 5., np.full(4, float(self.rhd)))).astype(np.float32)
    self.source_frame, self.source_timestamp_ns, grid, summary, (idx, mask, delta) = self.views[0]
    visual = (grid - s['grid_mean']) / s['grid_std']
    older, available = self.history.context()
    cells = cells_from_slots([self.frames[int(j)] for j in idx], delta)
    # side view: the tokens of each slot's frame (None where that frame has none) and the slot poses, for heads with a side view
    self.side_inputs = ([self.slot_tokens(self.tick_frame.get(int(j), -1)) for j in idx], np.asarray(delta, np.float64))
    self.dcam_inputs = [self.dcam_tokens.get(self.tick_frame.get(int(j), -1)) for j in idx]
    base = (x[:, MOTION], np.ones(4, bool), lamps, project(summary), visual, older, available)
    return tuple(np.ascontiguousarray(v[None]) for v in base) + (cells, mask[None])

  def add_strips(self, frame_id, strips):
    """Store the side strips [2 sides, 80, 80] of one camera frame (modeld, every frame)."""
    self.strips[int(frame_id)] = strips
    for old in [f for f in self.strips if f < int(frame_id) - SIDE_KEEP]:
      del self.strips[old]

  def side_pair(self, frame_id):
    """[2 times (the frame, 10 frames before), 2 sides, 80, 80] as in training, or None when the frame's strips are missing.
    The older strip repeats the newer one when it is missing (training does the same at a segment start)."""
    now = self.strips.get(int(frame_id))
    if now is None:
      return None
    return np.stack([now, self.strips.get(int(frame_id) - SIDE_PAST, now)])

  def slot_tokens(self, frame_id):
    """The tokens of a slot's frame. A frame whose encode was skipped (late or failed) takes the tokens of the newest frame up to
    SIDE_REUSE frames before it, so one late frame does not read as a dark side view; None (black strips) only without any."""
    for f in range(int(frame_id), int(frame_id) - SIDE_REUSE - 1, -1):
      if f in self.side_tokens:
        return self.side_tokens[f]
    return None

  def add_side_tokens(self, frame_id, tokens):
    """Keep the tokens of one frame for as long as its tick can be a history slot."""
    self.side_tokens[int(frame_id)] = tokens
    oldest = min(self.tick_frame.values()) if self.tick_frame else int(frame_id)
    for old in [f for f in self.side_tokens if f < oldest - SIDE_KEEP]:
      del self.side_tokens[old]

  def add_driver(self, frame_id, frame):
    """Store one resized driver-camera frame [96, 160] (modeld, every frame it receives)."""
    self.driver[int(frame_id)] = frame
    for old in [f for f in self.driver if f < int(frame_id) - SIDE_KEEP]:
      del self.driver[old]

  def driver_pair(self, frame_id):
    """[2 times (the frame, 10 frames before), 96, 160], or None without that frame; the older repeats it when missing."""
    now = self.driver.get(int(frame_id))
    if now is None:
      return None
    return np.stack([now, self.driver.get(int(frame_id) - SIDE_PAST, now)])

  def add_dcam_tokens(self, frame_id, tokens):
    self.dcam_tokens[int(frame_id)] = tokens
    oldest = min(self.tick_frame.values()) if self.tick_frame else int(frame_id)
    for old in [f for f in self.dcam_tokens if f < oldest - SIDE_KEEP]:
      del self.dcam_tokens[old]

  def discontinuous(self, frame_id, timestamp_ns):
    if type(frame_id) is bool or type(timestamp_ns) is bool or not isinstance(frame_id, (int, np.integer)) or not isinstance(timestamp_ns, (int, np.integer)):
      raise ValueError('Expected integer frame ID and timestamp')
    frame_id, timestamp_ns = int(frame_id), int(timestamp_ns)
    if frame_id < 0 or timestamp_ns < 0:
      raise ValueError('Negative camera sample')
    if self.last_frame_id is None:
      return False
    if frame_id <= self.last_frame_id or timestamp_ns <= self.timestamp_ns:
      raise ValueError('Duplicate or out-of-order camera sample')
    step = frame_id - self.last_frame_id
    bridge = self.max_bridge if self.last_inputs is not None else 0
    return not (step <= bridge + 1 and 35_000_000 * step <= timestamp_ns - self.timestamp_ns <= 65_000_000 * step)

  def step(self, frame_id, timestamp_ns, speed, curvature, left, right, lanes, path, visual, early, off_summary, *, prefix=False):
    """Use frame IDs for continuity and the nominal 20 Hz step for all historical cutoffs.

    Speed is in m/s. Curvature is positive right. Lane order is leftY, rightY, leftProb, rightProb.
    Path holds the two drivingModelData polynomials in x then y order. Optional prefix advances
    visual and summary history before the ordinary 100-frame camera warmup.
    """
    try:
      if self.discontinuous(frame_id, timestamp_ns):
        self.reset()
    except ValueError:
      self.reset()
      raise
    frame_id, timestamp_ns = int(frame_id), int(timestamp_ns)
    if prefix and self.tokens:
      raise ValueError('Extra prefix must precede the main sequence')
    v, k = float(speed), float(curvature)
    grid = np.asarray(visual, dtype=np.float32).reshape(32, 512).copy()
    summary = np.asarray(off_summary).reshape(512).copy()
    stage = np.asarray(early).reshape(128, 24).astype(np.float16)
    if not (np.isfinite([v, k]).all() and np.isfinite(stage).all() and np.isfinite(grid).all() and np.isfinite(summary).all()):
      self.reset()
      raise ValueError('Nonfinite motion or image taps')
    poly = lines = None
    if not prefix:
      poly = np.asarray(path, dtype=float).reshape(2, 5)
      lines = np.asarray(lanes, dtype=float).reshape(4)
      if left not in (0, 1) or right not in (0, 1) or not np.isfinite(poly).all() or not np.isfinite(lines).all():
        self.reset()
        raise ValueError('Invalid lane, path or signal data')
    if self.last_frame_id is not None and frame_id > self.last_frame_id + 1:
      # a short gap: repeat the last inputs on the 20 Hz grid so the history keeps going
      first_id, first_ts, missing = self.last_frame_id, self.timestamp_ns, frame_id - self.last_frame_id
      for j in range(1, missing):
        self._advance(first_id + j, first_ts + (timestamp_ns - first_ts) * j // missing, *self.last_inputs, False)
    return self._advance(frame_id, timestamp_ns, v, k, left, right, lines, poly, grid, summary, stage, prefix)

  def _advance(self, frame_id, timestamp_ns, v, k, left, right, lines, poly, grid, summary, stage, prefix):
    self.last_frame_id, self.timestamp_ns = frame_id, timestamp_ns
    self.history.update(v, summary, frame_id)
    i = self.history.tick
    item = self.snap.step(i, i / RATE, max(0., v), v * k, decision_t=(i + 3) / RATE)
    # store each frame's frame-only cell data once, instead of rebuilding it for every history slot each step
    self.frames[i] = prepare_slot(stage.astype(np.float32), from_grid(grid))
    self.frames.pop(i - int(TTL * RATE) - 6, None)
    self.tick_frame[i] = frame_id
    self.tick_frame.pop(i - int(TTL * RATE) - 6, None)
    self.views.append((frame_id, timestamp_ns, grid, summary, item))
    if prefix:
      return None
    self.last_inputs = (v, k, left, right, lines, poly, grid, summary, stage)
    self._observe(v, k, left, right, lines, poly)
    return self._inputs() if len(self.tokens) == 31 else None
