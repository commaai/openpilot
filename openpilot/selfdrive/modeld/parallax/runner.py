"""Parallax v3 forecasts from consecutive Big camera outputs. No messaging or actuation."""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.curve_speed import CurveSpeed
from openpilot.selfdrive.controls.lib.drive_helpers import MIN_SPEED, should_stop
from openpilot.selfdrive.modeld.constants import ModelConstants, Plan
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from .context.runtime import Context
from .heads.head import Head
from .vision.taps import WIDTH, unpack

MIN_STEER_SPEED = 0.3
MIN_ACCEL = -3.5
MAX_ACCEL = 2.0
# Verified Big output_slices for the graph accepted by vision.taps.
SLICES = {'lane_lines': slice(0, 528), 'lane_lines_prob': slice(528, 536), 'plan': slice(917, 1907)}


class CurvePlan:
  """Only the fields consumed by the existing curve-speed limiter."""

  def __init__(self, plan_t, plan_v, plan_yaw_rate):
    times, speed, yaw_rate = (np.asarray(values, dtype=float) for values in (plan_t, plan_v, plan_yaw_rate))
    if any(values.shape != (ModelConstants.IDX_N,) or not np.isfinite(values).all() for values in (times, speed, yaw_rate)):
      raise ValueError('Expected a finite Big trajectory')
    if not np.all(np.diff(times) > 0):
      raise ValueError('Plan time must increase')
    self.position = SimpleNamespace(t=times)
    self.velocity = SimpleNamespace(x=speed)
    self.orientationRate = SimpleNamespace(z=yaw_rate)


@dataclass(frozen=True)
class Forecast:
  # Acceleration, yaw rate (deg/s), lateral acceleration, lateral position, speed change, heading change (deg).
  prediction: np.ndarray
  acceleration: float
  curvature: float
  should_stop: bool
  curve_correction: float
  source_frame: int
  source_timestamp_ns: int

  def as_action(self):
    """Create fields for a local ModelDataV2.Action builder without sending a message."""
    return {'desiredAcceleration': self.acceleration, 'desiredCurvature': self.curvature, 'shouldStop': self.should_stop}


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
  model = CurvePlan(np.asarray(ModelConstants.T_IDXS, dtype=np.float32), trajectory[:, Plan.VELOCITY][:, 0],
                    trajectory[:, Plan.ORIENTATION_RATE][:, 2])
  return lanes, path[:, :2].T.astype(np.float32), model


class ParallaxRunner:
  """A single replay stream. Use measured speed, right-positive curvature and current switch states."""

  def __init__(self, context=None, heads=None):
    self.context = Context() if context is None else context
    self.heads = Head() if heads is None else heads
    self.curve = CurveSpeed(DT_MDL)
    self.last_action = None  # the last forecast's controls, modeld holds them through short skips
    self.held = 0

  def reset(self):
    self.context.reset()
    self.curve.reset()
    self.last_action = None
    self.held = 0

  def step(self, frame_id, timestamp_ns, speed, curvature, left, right, lanes, path, visual, early, off_summary, *, model, prefix=False):
    """Supply modelV2 or a CurvePlan. The first 30 motion frames and optional earlier prefix return None."""
    try:
      if not np.isfinite([speed, curvature]).all() or speed < 0:
        raise ValueError('Invalid measured speed or curvature')
      if left not in (0, 1) or right not in (0, 1) or not isinstance(prefix, (bool, np.bool_)):
        raise ValueError('Invalid blinker or history prefix')
      inputs = self.context.step(frame_id, timestamp_ns, speed, curvature, left, right, lanes, path, visual, early, off_summary,
                                 prefix=prefix)
      if inputs is None:
        self.curve.reset()
        return None
      prediction = self.heads.predict(*inputs)
      if prediction.shape != (6,) or not np.isfinite(prediction).all():
        raise ValueError('Invalid prediction')
      if not isinstance(model, CurvePlan):
        model = CurvePlan(model.position.t, model.velocity.x, model.orientationRate.z)
      # Preserve the simulator's direct policy. Do not blend a second plan or apply a steering smoother.
      request = self.curve.update(model, 0., float(prediction[0]))
      acceleration = float(np.clip(request, MIN_ACCEL, MAX_ACCEL))
      desired_curvature = float(np.deg2rad(prediction[1]) / max(speed, MIN_SPEED)) if speed > MIN_STEER_SPEED else 0.
      return Forecast(prediction, acceleration, desired_curvature, should_stop(speed, acceleration),
                      self.curve.correction, self.context.source_frame, self.context.source_timestamp_ns)
    except Exception:
      self.reset()
      raise

  def step_output(self, frame_id, timestamp_ns, speed, curvature, left, right, output, *, prefix=False):
    """Accept one augmented Big row before parsing. An older 18,456-value Big row has no taps."""
    try:
      row = np.asarray(output)
      if row.shape == (1, WIDTH):
        row = row[0]
      taps = unpack(row)
      lanes, path, model = (None, None, None) if prefix else decode_plan(row)
    except Exception:
      self.reset()
      raise
    return self.step(frame_id, timestamp_ns, speed, curvature, left, right, lanes, path, **taps, model=model, prefix=prefix)
