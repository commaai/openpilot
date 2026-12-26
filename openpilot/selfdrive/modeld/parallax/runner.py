"""Parallax v3 forecasts from consecutive Big camera outputs. No messaging or actuation."""
from dataclasses import dataclass

import numpy as np

from openpilot.selfdrive.controls.lib.drive_helpers import MIN_SPEED, should_stop
from openpilot.selfdrive.modeld.constants import ModelConstants, Plan
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from .context.runtime import SOURCE_LAG, Context
from .heads.head import Head
from .plan_view import PlanView, head_views
from .vision.sidenet import SideNet, side_weights
from .vision.taps import WIDTH, unpack

MIN_ACCEL = -3.5
MAX_ACCEL = 2.0
# heads trained with the k2 curvature output: curvature below K2_LOW m/s, yaw output above K2_HIGH, linear between
K2_LOW, K2_HIGH = 3., 5.
# Big's plan point is about this far ahead of the rear axle the head's plan is trained on (plan accuracy study)
PLAN_REFERENCE = 1.75
# Verified Big output_slices for the graph accepted by vision.taps.
SLICES = {'lane_lines': slice(0, 528), 'lane_lines_prob': slice(528, 536), 'plan': slice(917, 1907)}
# horizons of Forecast.blinker, seconds from the frame
BLINKER_T = (0., 2., 4., 6., 8., 10.)


@dataclass(frozen=True)
class Forecast:
  # Acceleration, yaw rate (deg/s), lateral acceleration, lateral position, speed change, heading change (deg).
  prediction: np.ndarray
  acceleration: float
  curvature: float
  should_stop: bool
  source_frame: int
  source_timestamp_ns: int
  # the head's own plan of the driver's path, heads.head.Head.path, None without plan weights
  plan: np.ndarray | None = None
  # probability of the left and right blinker on at BLINKER_T, float32 [len(BLINKER_T), 2], None without blinker weights
  blinker: np.ndarray | None = None
  # the head's plan by distance along the path: distance (m), y right (m), heading right (deg), time to get there (s),
  # from the same point as plan. None without distance plan weights
  distance_plan: np.ndarray | None = None
  # probability that the car is in reverse at BLINKER_T, float32 [len(BLINKER_T)], None without reverse weights
  reverse: np.ndarray | None = None
  # the head's lane lines, road edges and leads (heads.v4.V4Head.scene), None without those weights; the UI draws them
  scene: dict | None = None

  def ui_plan(self):
    """The head's plan moved to Big's plan point, so it starts where Big's path starts. Columns as Head.path."""
    if self.plan is None:
      return None
    t, x, y, speed, accel, heading = self.plan.T.astype(float)
    x, y = to_big_plan_point(x, y, heading)
    return np.column_stack((t, x, y, speed, accel, heading)).astype(np.float32)

  def ui_distance_plan(self):
    """The distance plan with x added, moved to Big's plan point like ui_plan.
    Columns: distance (m), x forward (m), y right (m), heading right (deg), time to get there (s)."""
    if self.distance_plan is None:
      return None
    distance, y, heading, time_to = self.distance_plan.T.astype(float)
    x = distance_x(distance, heading)
    x, y = to_big_plan_point(x, y, heading)
    return np.column_stack((distance, x, y, heading, time_to)).astype(np.float32)

  def as_action(self):
    """Create fields for a local ModelDataV2.Action builder without sending a message."""
    return {'desiredAcceleration': self.acceleration, 'desiredCurvature': self.curvature, 'shouldStop': self.should_stop}


def to_big_plan_point(x, y, heading):
  """Move plan points from the head's reference point to Big's plan point, PLAN_REFERENCE further forward on the car."""
  psi = np.radians(heading)
  return x + PLAN_REFERENCE * (np.cos(psi) - 1.), y + PLAN_REFERENCE * np.sin(psi)


def distance_x(distance, heading):
  """Forward position of points at these distances along the path, from the heading: the heading is taken to change
  linearly between the points, starting at 0 at the car."""
  s = np.r_[0., distance]
  psi = np.radians(np.r_[0., heading])
  return np.cumsum(np.diff(s) * np.cos((psi[1:] + psi[:-1]) / 2.))


PARSER = Parser(ignore_missing=True)
# the plan times never change, so the least-squares path fit is a fixed matrix (same result as np.polyfit, ~1 ms less on device)
PATH_FIT = np.linalg.pinv(np.polynomial.polynomial.polyvander(np.asarray(ModelConstants.T_IDXS, dtype=float), ModelConstants.POLY_PATH_DEGREE))


def decode_plan(row):
  """Mirror fill_model_msg and drivingModelData float32 rounding without serializing a message."""
  parsed = PARSER.parse_outputs({key: row[None, section].copy() for key, section in SLICES.items()})
  trajectory = parsed['plan'][0]
  lane_y = parsed['lane_lines'][0, 1:3, 0, 0]
  lane_probs = parsed['lane_lines_prob'][0, 3:6:2]
  lanes = np.concatenate((lane_y, lane_probs))
  path = PATH_FIT @ trajectory[:, Plan.POSITION].astype(float)
  return lanes, path[:, :2].T.astype(np.float32)


class ParallaxRunner:
  """A single replay stream. Use measured speed (negative in reverse), right-positive curvature and current switch states."""

  def __init__(self, context=None, heads=None):
    self.context = Context() if context is None else context
    self.heads = Head() if heads is None else heads
    self.last_action = None  # the last forecast's controls, modeld holds them through short skips
    self.last_plan = None  # the last forecast's Forecast.ui_plan, held with the controls
    self.last_distance_plan = None  # the last forecast's Forecast.ui_distance_plan, held with the controls
    self.last_requests = None  # the last forecast's Forecast.blinker, held with the controls
    self.last_reverse = None  # the last forecast's Forecast.reverse, held with the controls
    self.last_scene = None  # the last forecast's Forecast.scene, held with the controls
    self.held = 0
    # the newest slot's own side net, for weights with one: in this thread here, in a process of its own in modeld (sidenet.SideProcess)
    self.side_net = SideNet(side_weights(self.heads.params)) if getattr(self.heads, 'has_side_net', False) else None
    self.cabin_net = None  # the net on the driver camera's windows, a process of its own: modeld sets it (sidenet.CabinProcess)
    self.kept_row = None  # the Big row of the last frame, not in the context yet (finish_later)
    self.kept_error = None  # what went wrong with it in finish_ahead, for begin()
    self.nav = None  # the map input of the next forecast (navinput.encode), None = no map; modeld sets it on every frame

  def reset(self):
    self.context.reset()
    self.kept_row = self.kept_error = None
    self.last_action = None
    self.last_plan = None
    self.last_distance_plan = None
    self.last_requests = None
    self.last_reverse = None
    self.last_scene = None
    self.held = 0

  def plan_views(self) -> set[PlanView]:
    """The UI plan views this head fills"""
    return head_views(self.heads)

  def step(self, frame_id, timestamp_ns, speed, curvature, left, right, lanes, path, visual, early, off_summary, *, prefix=False,
           audio=None):
    """The first 30 motion frames and optional earlier prefix return None. audio = audio.AudioBuffer.features() or None."""
    try:
      self._check(speed, curvature, left, right, prefix)
      inputs = self.context.step(frame_id, timestamp_ns, speed, curvature, left, right, lanes, path, visual, early, off_summary,
                                 prefix=prefix)
      return None if inputs is None else self._forecast(inputs, speed, audio)
    except Exception:
      self.reset()
      raise

  def set_blindspot(self, left, right):
    """carState left / rightBlindspot of the next frame (heads with blind-spot history read it; others ignore it)"""
    self.context.blindspot = (bool(left), bool(right))

  def begin(self, frame_id, timestamp_ns, speed, curvature, left, right, *, audio=None):
    """The forecast of this frame before its Big outputs exist (a context with EARLY: V4), for modeld to run during the Big
    wait; finish() or finish_missing() must follow after Big. Equal to step() on the same frames."""
    try:
      self._finish_kept()
      self._check(speed, curvature, left, right, False)
      inputs = self.context.begin(frame_id, timestamp_ns, speed, curvature, left, right)
      return None if inputs is None else self._forecast(inputs, speed, audio)
    except Exception:
      self.reset()
      raise

  def finish_later(self, output):
    """finish() for modeld: keep the row, the next begin() (or finish_ahead) adds it first. No forecast reads the row before that, so every number is the
    same, and the work is done while the GPU runs Big and not after it (a frame over 50 ms makes modeld late)."""
    self.kept_row = output

  def finish_ahead(self):
    """The first part of the next begin(), for modeld's second thread: add the kept row. An error is raised in begin()."""
    try:
      self._finish_kept()
    except Exception as e:
      self.kept_error = e

  def _finish_kept(self):
    if self.kept_error is not None:
      raise self.kept_error
    if self.kept_row is not None:
      row, self.kept_row = self.kept_row, None
      self.finish(row)

  def finish(self, output):
    """Add this frame's augmented Big row to the context begin() advanced."""
    try:
      row = np.asarray(output)
      if row.shape == (1, WIDTH):
        row = row[0]
      taps = unpack(row)
      lanes, path = decode_plan(row)
      self.context.finish(lanes, path, **taps)
    except Exception:
      self.reset()
      raise

  def finish_features(self, grid, early):
    """Add this frame's own-encoder outputs (N0: grid [32, 256], early [128, 256]; no Big row) to the context begin() advanced."""
    try:
      self.context.finish(None, None, grid, early, None)
    except Exception:
      self.reset()
      raise

  def step_features(self, frame_id, timestamp_ns, speed, curvature, left, right, grid, early, *, audio=None):
    """step() on one frame's own-encoder outputs (N0: no Big row, no lanes or path)"""
    return self.step(frame_id, timestamp_ns, speed, curvature, left, right, None, None, grid, early, None, audio=audio)

  def finish_missing(self):
    """This frame has no Big row: the context holds the last one, as for a skipped frame."""
    try:
      self.context.finish_missing()
    except Exception:
      self.reset()
      raise

  def _check(self, speed, curvature, left, right, prefix):
    if not np.isfinite([speed, curvature]).all():
      raise ValueError('Invalid measured speed or curvature')
    if left not in (0, 1) or right not in (0, 1) or not isinstance(prefix, (bool, np.bool_)):
      raise ValueError('Invalid blinker or history prefix')

  def _forecast(self, inputs, speed, audio):
    speed = max(0., speed)
    # extra inputs go only to a head that reads them; V4 and heads without audio / side weights run as before
    kw = {}
    if audio is not None and getattr(self.heads, 'has_audio', False):
      kw['audio'] = audio
    if self.nav is not None and getattr(self.heads, 'has_nav', False):
      kw['nav'] = self.nav
    if getattr(self.heads, 'past', 0) and getattr(self.context, 'past_inputs', None) is not None:
      kw['past'] = self.context.past_inputs   # rich memory: the past grids and their validity
    if getattr(self.heads, 'lamp_hist', 0) and getattr(self.context, 'lamp_inputs', None) is not None:
      kw['lamp_history'] = self.context.lamp_inputs   # the blinker history columns
    if getattr(self.heads, 'side', None) is not None:
      # side view: the tokens prepare_side made for each slot frame (black strips where a slot frame has none)
      kw['side_tokens'], kw['delta'] = self.context.side_inputs
      if self.side_net is not None:
        kw['side_answer'] = self.context.side_answer
      if getattr(self.heads, 'has_cabin', False):
        kw['cabin'] = self.context.cabin_inputs
      if getattr(self.heads, 'dcam', None) is not None:
        kw['dcam_tokens'] = self.context.dcam_inputs
    prediction = self.heads.predict(*inputs, **kw)
    if prediction.shape != (6,) or not np.isfinite(prediction).all():
      raise ValueError('Invalid prediction')
    # Preserve the simulator's direct policy. Do not blend a second plan or apply a steering smoother. The planner limits curve speed.
    acceleration = float(np.clip(prediction[0], MIN_ACCEL, MAX_ACCEL))
    # walking pace: steer from the curvature output (column 2 = 2 x degrees of curvature); above it from yaw / speed
    blend = float(np.clip((K2_HIGH - speed) / (K2_HIGH - K2_LOW), 0., 1.))
    from_yaw = np.deg2rad(prediction[1]) / max(speed, MIN_SPEED)
    from_curvature = np.deg2rad(prediction[2] / 2.)
    # also when stopped: the curvature output needs no speed, so the wheel can move before the car does
    desired_curvature = float(blend * from_curvature + (1. - blend) * from_yaw)
    plan = self.heads.path(speed)
    # heads without these outputs (or without the methods, as V4) give None: modeld then publishes no requests / distance plan
    blinker = self.heads.blinker_probs() if hasattr(self.heads, 'blinker_probs') else None
    distance_plan = self.heads.distance_path() if hasattr(self.heads, 'distance_path') else None
    reverse = self.heads.reverse_probs() if hasattr(self.heads, 'reverse_probs') else None
    scene = self.heads.scene(speed) if hasattr(self.heads, 'scene') else None
    return Forecast(prediction, acceleration, desired_curvature, should_stop(speed, acceleration),
                    self.context.source_frame, self.context.source_timestamp_ns, plan, blinker, distance_plan, reverse, scene)

  @property
  def side_wide(self):
    """the side net reads a wide picture: prepare_side takes it too (vision/side.py)"""
    return getattr(self.heads, 'wide', False)

  def prepare_side(self, frame_id, strips, encode=True, wide=None):
    """Store this frame's side strips and encode the pair of the source frame the next step will use (frame_id - SOURCE_LAG),
    so the encoder runs while the GPU runs Big. Each source frame is encoded once; its tokens stay for as long as it can be a history slot.
    With encode off or after an error, that frame has no tokens (its slot reads black strips).
    Heads without a side view ignore this."""
    if getattr(self.heads, 'side', None) is None:
      return
    self.context.add_strips(frame_id, strips, wide)
    if self.side_net is not None:
      self.prepare_side_view(frame_id, self.context.wide_pictures(frame_id) if self.side_wide else self.context.side_pictures(frame_id))
    source = int(frame_id) - SOURCE_LAG
    pair = self.context.side_pair(source)
    if encode and pair is not None:
      self.context.add_side_tokens(source, self.heads.side.tokens(pair))

  def prepare_side_view(self, frame_id, job):
    """Take the side net's answer for the frame before (the source frame of this frame's forecast), with the tokens where its process makes them,
    and send it this frame: a sidenet.side_job to the process, which cuts the pictures itself, else the pictures."""
    answer = self.side_net.collect()
    if answer is not None:
      source, look, tokens = answer
      self.context.add_side_answer(source, look)
      if tokens is not None:
        self.context.add_side_tokens(source, tokens)
    if self.side_net.free():
      self.side_net.enqueue(job, frame_id)

  def prepare_cabin(self, frame_id, job):
    """Take the answer for the driver camera's windows of the frame before (the source frame of this frame's forecast) and send the job of this frame
    (sidenet.cabin_job). Without a picture or an answer in time the head goes on without that frame's windows."""
    answer = self.cabin_net.collect()
    if answer is not None:
      self.context.add_cabin_answer(*answer)
    if self.cabin_net.free():
      self.cabin_net.enqueue(job, frame_id)

  def prepare_driver(self, frame_id, frame, encode=True):
    """Store a resized driver-camera frame [96, 160] and encode the pair of the source frame the next step will use (frame_id - SOURCE_LAG),
    while the GPU runs Big. A frame without tokens has its driver cells masked. Heads without a driver view ignore this."""
    if getattr(self.heads, 'dcam', None) is None:
      return
    self.context.add_driver(frame_id, frame)
    source = int(frame_id) - SOURCE_LAG
    pair = self.context.driver_pair(source)
    if encode and pair is not None and source not in self.context.dcam_tokens:
      self.context.add_dcam_tokens(source, self.heads.dcam.tokens(pair))

  def step_output(self, frame_id, timestamp_ns, speed, curvature, left, right, output, *, prefix=False, audio=None):
    """Accept one augmented Big row before parsing. An older 18,456-value Big row has no taps."""
    try:
      row = np.asarray(output)
      if row.shape == (1, WIDTH):
        row = row[0]
      taps = unpack(row)
      lanes, path = (None, None) if prefix else decode_plan(row)
    except Exception:
      self.reset()
      raise
    return self.step(frame_id, timestamp_ns, speed, curvature, left, right, lanes, path, **taps, prefix=prefix, audio=audio)
