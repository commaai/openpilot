"""Causal 20 Hz Parallax v3 inputs in the original simulator's camera and signal convention."""
from bisect import bisect_right
from collections import OrderedDict, deque
from functools import lru_cache
import hashlib
from operator import itemgetter
from pathlib import Path

import numpy as np

from .indexes import (DECISION_TICKS, DH_LAG, DH_WINDOW, DV_TICKS, MEMORY_PHASE, MEMORY_STEP, MEMORY_WARM, MOTION_TICKS, RATE,
                      SIDE_KEEP, SIDE_LOOKS, SIDE_PAST, SIDE_REUSE, SLOT_KEEP_M, SLOT_KEEP_S, SLOT_SLACK_M, SLOT_SLACK_S, SLOT_STRIDE, SLOTS_M, SLOTS_S,
                      SOURCE_LAG, TTL)
from .bank import Places, PoseBank
from ..heads.geometry import cells_from_slots, from_grid, prepare_slot

STATS_SHA256 = '3b064a8db6e4f3130898155fdf47e7bbff0eda4968f5f50141498613b0cf8d0e'
POWERS = np.array([1., 2., 3., 5.])[:, None] ** np.arange(5)
DERIV = POWERS[:, :4] * np.arange(1, 5)
MOTION = np.delete(np.arange(48), [19, 20, 21, 22, 43, 44, 45, 46])
# history slots: only frames SLOT_STRIDE x k back from the source frame, and a frame may serve several slots (training holds 5 Hz frames)
SLOT_REUSE = True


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


def prune_front(store, bound):
  """Drop the entries with a frame ID below bound from an OrderedDict filled in frame ID order, oldest first: only the dropped
  entries are visited, so the cost does not grow with the store (a plain dict's first entry is found by skipping the entries
  deleted before it, which grows over a drive)."""
  while store and next(iter(store)) < bound:
    store.popitem(last=False)


class History:
  def __init__(self):
    self.rows = deque()
    self.places, self.pruned = Places(), 0   # entry number = position in rows + the number of rows pruned
    self.distance = 0.   # metres along the driven path: reverse takes them back
    self.tick = -1

  def update(self, speed, summary, frame_id):
    self.advance(speed)
    self.add_row(summary, frame_id)

  def advance(self, speed):
    """The tick of a new frame: time, station and pruning; its memory row comes with add_row (after Big, for an early step)."""
    self.tick += 1
    self.now = self.tick / RATE
    self.station = self.distance
    # rows go by their age alone: a car that backs up needs a row again that was too far behind it a moment ago
    while self.rows and self.now - self.rows[0][0] > TTL:
      self.rows.popleft()
      self.pruned += 1
    self.places.prune(self.pruned)
    self.distance += min(45., max(-45., speed)) * .05

  def add_row(self, summary, frame_id):
    # keep every 4th camera frame by frame ID, as the training taps (5 Hz), also after a restart
    if frame_id % MEMORY_STEP == MEMORY_PHASE:
      self.rows.append((self.now, self.station, self.tick + 1 >= MEMORY_WARM, self.project_row(summary)))
      self.places.add(self.station, self.pruned + len(self.rows) - 1)

  def project_row(self, summary):
    return project(summary)

  def find(self):
    """the position in rows of each slot: the newest row at least 3 / 8 / 20 s old, or at least 15 / 40 / 80 m behind; negative = none"""
    # binary search on the rows: copying all of them every frame costs ~1 ms on the device after a few minutes stopped
    return np.array([bisect_right(self.rows, self.now - s, key=itemgetter(0)) - 1 for s in SLOTS_S] +
                    [self.places.newest(self.station - s) - self.pruned for s in SLOTS_M])

  def context(self):
    rows, index = self.rows, self.find()
    idx = index.clip(min=0)
    t, m = np.array([rows[j][0] for j in idx]), np.array([rows[j][1] for j in idx])
    eligible, memory = [rows[j][2] for j in idx], [rows[j][3] for j in idx]
    ages, distance = self.now - t, self.station - m
    valid = (index >= 0) & np.array(eligible) & (ages >= 2.) & (self.now - rows[-1][0] <= .215)
    valid[:3] &= ages[:3] <= SLOTS_S + SLOT_SLACK_S
    valid[3:] &= (ages[3:] <= TTL) & (distance[3:] <= SLOTS_M + SLOT_SLACK_M)
    tags = np.column_stack((np.eye(6), np.log1p(ages) / 3., np.log1p(distance.clip(min=0.)) / 5.))   # 0 m for a row ahead of the car
    older = np.column_stack((np.stack(memory), tags)).astype(np.float32)
    older[~valid] = 0.
    return older, valid


class SidePictures:
  """The pictures cut from the wide camera in the recent frames, by frame ID: the strips, and the wide pictures of a wide side net"""
  def __init__(self):
    self.strips, self.wides = {}, {}

  def add_strips(self, frame_id, strips, wide=None):
    """Store the side strips [2 sides, 80, 80] of one camera frame (every frame), and its wide picture [80, 304], if any."""
    self.strips[int(frame_id)] = strips
    if wide is not None:
      self.wides[int(frame_id)] = wide
    for kept in (self.strips, self.wides):
      for old in [f for f in kept if f < int(frame_id) - SIDE_KEEP]:
        del kept[old]

  def side_pair(self, frame_id):
    """[2 times (the frame, 10 frames before), 2 sides, 80, 80] as in training, or None when the frame's strips are missing.
    The older strip repeats the newer one when it is missing (training does the same at a segment start)."""
    now = self.strips.get(int(frame_id))
    if now is None:
      return None
    return np.stack([now, self.strips.get(int(frame_id) - SIDE_PAST, now)])

  def side_pictures(self, frame_id):
    """[3 times, 2 sides, 80, 80] of SIDE_LOOKS for the newest slot's own net, as in training: without the picture .5 s before, the
    frame's own; without the one .2 s before, black. None without the frame's own strips."""
    now = self.strips.get(int(frame_id))
    if now is None:
      return None
    _, past, recent = SIDE_LOOKS
    return np.stack([now, self.strips.get(int(frame_id) - past, now), self.strips.get(int(frame_id) - recent, np.zeros_like(now))])

  def wide_pictures(self, frame_id):
    """[3 times, 80, 304] of SIDE_LOOKS for a wide side net; as in training a missing older one is black. None without the frame's own"""
    now = self.wides.get(int(frame_id))
    if now is None:
      return None
    return np.stack([self.wides.get(int(frame_id) - back, np.zeros_like(now)) for back in SIDE_LOOKS])


class Context(SidePictures):
  """One instance per camera stream. Feed each consecutive Big inference exactly once.

  max_bridge: skipped frames filled with the last inputs instead of a reset (0 for offline replay,
  where Big restarts with the context)."""

  # True for a context whose head can run before this frame's Big outputs exist (begin / finish); the v3 head reads them
  EARLY = False

  def __init__(self, max_bridge=0):
    self.stats = statistics()
    self.max_bridge = max_bridge
    # traffic side, as driverMonitoringState.isRHD. Training gives 0 for left-hand drive, 1 for right-hand drive
    self.rhd = False
    self.reset()

  def reset(self):
    self.last_frame_id = self.timestamp_ns = None
    self.history = History()
    self.snap = PoseBank(max_age=TTL, stride=SLOT_STRIDE, reuse=SLOT_REUSE, keep=(SLOT_KEEP_S, SLOT_KEEP_M))
    self.frames = {}
    # (frame ID, timestamp, grid, summary, slot item, real): real is False for a skipped frame filled with the last inputs
    self.views = deque(maxlen=SOURCE_LAG + self.max_bridge + 2)
    self.pending = None
    self.motion = deque(maxlen=DH_WINDOW)
    self.tokens = deque(maxlen=MOTION_TICKS[0] + 1)
    self.side = self.lamp_ticks = 0
    self.lamp_distance = self.previous_speed = 0.
    self.source_frame = self.source_timestamp_ns = None
    self.last_inputs = None
    # side view: the strips of the recent frames, the tokens of each source frame and the frame ID of each tick, by frame ID
    self.strips = {}
    self.wides = {}   # the wide pictures, for weights with a wide side net
    self.side_tokens = OrderedDict()
    self.tick_frame = OrderedDict()
    self.side_inputs = None
    self.side_answers = {}   # of the newest slot's own net (vision/sidenet.py), by frame ID
    self.side_answer = None
    # the driver camera's windows: the answer of their net (vision/sidenet.py) for each source frame, by frame ID, and those of the 8 slots
    self.cabin_answers = OrderedDict()
    self.cabin_inputs = None
    # driver camera: the resized frames of the recent frames and the tokens of each source frame, by frame ID
    self.driver = {}
    self.dcam_tokens = OrderedDict()
    self.dcam_inputs = None

  def _observe(self, v, k, left, right, lanes, poly):
    signed, v = v, max(0., v)   # the metres count reverse as negative; the head's speed and heading inputs read reverse as standing
    side = int(right) - int(left)
    if side and side == self.side:
      self.lamp_ticks += 1
      self.lamp_distance += (self.previous_speed + signed) / (2 * RATE)
    else:
      self.lamp_ticks = 0
      self.lamp_distance = 0.
    self.side, self.previous_speed = side, signed
    lamps = [side, float(side != 0), np.log1p(self.lamp_ticks / RATE), np.log1p(max(0., self.lamp_distance))]
    self.motion.append([v, k * v])
    motion = np.asarray(self.motion)
    velocity_change = v - motion[-DV_TICKS - 1, 0] if len(motion) > DV_TICKS else 0.
    dh = 0.
    if len(motion) == DH_WINDOW:
      yaw = motion[:-DH_LAG, 1]
      dh = np.sum((1 / RATE) * (yaw[1:] + yaw[:-1]) / 2.)
    velocity = DERIV @ poly[:, 1:].T
    path = np.column_stack((POWERS[:, 1:] @ poly[1, 1:], np.linalg.norm(velocity, axis=1) - v,
                            np.degrees(np.arctan2(velocity[:, 1], np.maximum(velocity[:, 0], 1.)))))
    self.tokens.append(np.r_[v, velocity_change, np.degrees(dh), lanes, path.ravel(), lamps, v * dh])

  def _inputs(self):
    states = np.asarray(self.tokens)[list(MOTION_TICKS)]
    s = self.stats
    x = np.column_stack(((states - s['center']) / s['scale'],
                         (states[0] - states - s['diffmean']) / s['diffstd'])).clip(-6., 6.).astype(np.float32)
    raw = states[:, 19:23]
    lamps = np.column_stack((raw[:, 0] < 0, raw[:, 0] > 0, raw[:, 2] / 3., raw[:, 3] / 5., np.full(4, float(self.rhd)))).astype(np.float32)
    self.source_frame, self.source_timestamp_ns, grid, summary, (idx, mask, delta) = self.source()
    visual = (grid - s['grid_mean']) / s['grid_std']
    older, available = self.history.context()
    cells = cells_from_slots([self.frames[int(j)] for j in idx], delta)
    # side view: the tokens of each slot's frame (None where that frame has none) and the slot poses, for heads with a side view
    self.side_inputs = ([self.slot_tokens(self.tick_frame.get(int(j), -1)) for j in idx], np.asarray(delta, np.float64))
    self.dcam_inputs = [self.dcam_tokens.get(self.tick_frame.get(int(j), -1)) for j in idx]
    base = (x[:, MOTION], np.ones(4, bool), lamps, project(summary), visual, older, available)
    return tuple(np.ascontiguousarray(v[None]) for v in base) + (cells, mask[None])

  def source(self):
    """(frame ID, timestamp, grid, summary, slot item) of the source frame: SOURCE_LAG frames older than the newest, or, when that
    frame was skipped (filled with the last inputs), the newest real frame before it. The views hold the whole bridge, so after
    max_bridge skipped frames in a row the source is still a frame that was received."""
    for k in range(1 + SOURCE_LAG, len(self.views) + 1):
      view = self.views[-k]
      if view is not None and view[5]:
        return view[:5]
    return self.views[-1 - SOURCE_LAG][:5]

  def add_side_answer(self, frame_id, answer):
    self.side_answers[int(frame_id)] = answer
    for old in [f for f in self.side_answers if f < int(frame_id) - SIDE_KEEP]:
      del self.side_answers[old]

  @staticmethod
  def last_of(kept, frame_id):
    """the entry of a frame, or the last one up to SIDE_REUSE frames before it, or None"""
    return next((kept[f] for f in range(int(frame_id), int(frame_id) - SIDE_REUSE - 1, -1) if f in kept), None)

  def answer_of(self, frame_id):
    """the side net's answer for the newest slot's frame, or the last one up to SIDE_REUSE frames before it, or None"""
    return self.last_of(self.side_answers, frame_id)

  def add_cabin_answer(self, frame_id, answer):
    """Keep the answer of the net on the driver camera's windows for as long as its frame can be a history slot."""
    self.cabin_answers[int(frame_id)] = answer
    prune_front(self.cabin_answers, self.oldest_frame(frame_id) - SIDE_KEEP)

  def slot_tokens(self, frame_id):
    """The tokens of a slot's frame. A frame whose encode was skipped (late or failed) takes the tokens of the newest frame up to
    SIDE_REUSE frames before it, so one late frame does not read as a dark side view; None (black strips) only without any."""
    return self.last_of(self.side_tokens, frame_id)

  def add_side_tokens(self, frame_id, tokens):
    """Keep the tokens of one frame for as long as its tick can be a history slot."""
    self.side_tokens[int(frame_id)] = tokens
    prune_front(self.side_tokens, self.oldest_frame(frame_id) - SIDE_KEEP)

  def oldest_frame(self, frame_id):
    """The frame ID of the oldest tick that can still be a history slot: tick_frame is filled and pruned in tick order, so it is
    the first entry (a scan of all entries grew to a few ms per frame on the device over a drive)"""
    return next(iter(self.tick_frame.values())) if self.tick_frame else int(frame_id)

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
    prune_front(self.dcam_tokens, self.oldest_frame(frame_id) - SIDE_KEEP)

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

    Speed is in m/s, negative in reverse. Curvature is positive right. Lane order is leftY, rightY, leftProb, rightProb.
    Path holds the two drivingModelData polynomials in x then y order. Optional prefix advances
    visual and summary history before the ordinary 100-frame camera warmup.
    """
    frame_id, timestamp_ns = self._continue(frame_id, timestamp_ns)
    if prefix and self.tokens:
      raise ValueError('Extra prefix must precede the main sequence')
    v, k = self._motion(speed, curvature)
    grid, summary, stage = self._taps(visual, early, off_summary)
    poly = lines = None
    if not prefix:
      lines, poly = self._plan(lanes, path, left, right)
    self._bridge(frame_id, timestamp_ns)
    return self._advance(frame_id, timestamp_ns, v, k, left, right, lines, poly, grid, summary, stage, prefix)

  def begin(self, frame_id, timestamp_ns, speed, curvature, left, right):
    """The first half of step() for a head that reads no output of this frame's Big run (V4: the source frame is SOURCE_LAG
    frames old, the memory rows at least 2 s old, and its lane and path columns are hidden): the inputs of this frame from the
    car state alone, so the head can run while the GPU runs Big. finish() then adds this frame's Big outputs; finish_missing()
    when the frame has none. The lane and path token columns of this frame repeat the last ones (the head does not read them)."""
    if self.pending is not None:
      raise ValueError('begin() without finish()')
    frame_id, timestamp_ns = self._continue(frame_id, timestamp_ns)
    v, k = self._motion(speed, curvature)
    if left not in (0, 1) or right not in (0, 1):
      self.reset()
      raise ValueError('Invalid signal data')
    self._bridge(frame_id, timestamp_ns)
    lines, poly = (self.last_inputs[4], self.last_inputs[5]) if self.last_inputs is not None else (np.zeros(4), np.zeros((2, 5)))
    i, item = self._advance_pre(frame_id, timestamp_ns, v, k)
    self.views.append((frame_id, timestamp_ns, None, None, item, False))
    self.pending = (i, frame_id, timestamp_ns, item, v, k, left, right)
    self._observe(v, k, left, right, lines, poly)
    return self._inputs() if len(self.tokens) == MOTION_TICKS[0] + 1 else None

  def finish(self, lanes, path, visual, early, off_summary):
    """Add the Big outputs of the frame begin() started (as step() would have)."""
    if self.pending is None:
      raise ValueError('finish() without begin()')
    i, frame_id, timestamp_ns, item, v, k, left, right = self.pending
    grid, summary, stage = self._taps(visual, early, off_summary)
    lines, poly = self._plan(lanes, path, left, right)
    self.pending = None
    self._advance_post(i, frame_id, timestamp_ns, item, grid, summary, stage, True)
    self.last_inputs = (v, k, left, right, lines, poly, grid, summary, stage)

  def finish_missing(self):
    """The frame begin() started has no Big outputs: it holds the last ones, marked not real (as a skipped frame)."""
    if self.pending is None:
      raise ValueError('finish_missing() without begin()')
    i, frame_id, timestamp_ns, item, *_ = self.pending
    self.pending = None
    grid, summary, stage = self.last_inputs[6:9]
    self._advance_post(i, frame_id, timestamp_ns, item, grid, summary, stage, False)

  def _continue(self, frame_id, timestamp_ns):
    try:
      if self.discontinuous(frame_id, timestamp_ns):
        self.reset()
    except ValueError:
      self.reset()
      raise
    return int(frame_id), int(timestamp_ns)

  def _motion(self, speed, curvature):
    v, k = float(speed), float(curvature)
    if not np.isfinite([v, k]).all():
      self.reset()
      raise ValueError('Nonfinite motion or image taps')
    return v, k

  def _taps(self, visual, early, off_summary):
    grid = np.asarray(visual, dtype=np.float32).reshape(32, 512).copy()
    summary = np.asarray(off_summary).reshape(512).copy()
    stage = np.asarray(early).reshape(128, 24).astype(np.float16)
    if not (np.isfinite(stage).all() and np.isfinite(grid).all() and np.isfinite(summary).all()):
      self.reset()
      raise ValueError('Nonfinite motion or image taps')
    return grid, summary, stage

  def _plan(self, lanes, path, left, right):
    poly = np.asarray(path, dtype=float).reshape(2, 5)
    lines = np.asarray(lanes, dtype=float).reshape(4)
    if left not in (0, 1) or right not in (0, 1) or not np.isfinite(poly).all() or not np.isfinite(lines).all():
      self.reset()
      raise ValueError('Invalid lane, path or signal data')
    return lines, poly

  def _bridge(self, frame_id, timestamp_ns):
    if self.last_frame_id is not None and frame_id > self.last_frame_id + 1:
      # a short gap: each skipped frame holds the last inputs on the 20 Hz grid, so every history stays indexed by frame ID;
      # its view is marked not real, so the head never reads it as a new source frame
      first_id, first_ts, missing = self.last_frame_id, self.timestamp_ns, frame_id - self.last_frame_id
      for j in range(1, missing):
        self._advance(first_id + j, first_ts + (timestamp_ns - first_ts) * j // missing, *self.last_inputs, False, real=False)

  def _advance(self, frame_id, timestamp_ns, v, k, left, right, lines, poly, grid, summary, stage, prefix, real=True):
    i, item = self._advance_pre(frame_id, timestamp_ns, v, k)
    self.views.append(None)
    self._advance_post(i, frame_id, timestamp_ns, item, grid, summary, stage, real)
    if prefix:
      return None
    self.last_inputs = (v, k, left, right, lines, poly, grid, summary, stage)
    self._observe(v, k, left, right, lines, poly)
    return self._inputs() if len(self.tokens) == MOTION_TICKS[0] + 1 else None

  def _advance_pre(self, frame_id, timestamp_ns, v, k):
    self.last_frame_id, self.timestamp_ns = frame_id, timestamp_ns
    self.history.advance(v)
    i = self.history.tick
    item = self.snap.step(i, i / RATE, v, v * k, decision_t=(i + DECISION_TICKS) / RATE)
    self.tick_frame[i] = frame_id
    # forget the frames that no slot can take any more (6 ticks later: the source frame's slots are a few ticks old). The answers and tokens of
    # the side views go with them (oldest_frame): 300 s of all these were 170 MB
    while next(iter(self.tick_frame)) < self.snap.oldest - 6:
      self.frames.pop(self.tick_frame.popitem(last=False)[0], None)
    return i, item

  def _advance_post(self, i, frame_id, timestamp_ns, item, grid, summary, stage, real):
    self.history.add_row(summary, frame_id)
    # store each frame's frame-only cell data once, instead of rebuilding it for every history slot each step; a skipped
    # frame holds the last frame's data, so it shares that frame's prepared slot
    if not real and len(self.views) > 1 and self.views[-2] is not None and self.views[-2][2] is grid and i - 1 in self.frames:
      self.frames[i] = self.frames[i - 1]
    else:
      self.frames[i] = prepare_slot(stage.astype(np.float32), from_grid(grid))
    self.views[-1] = (frame_id, timestamp_ns, grid, summary, item, real)
