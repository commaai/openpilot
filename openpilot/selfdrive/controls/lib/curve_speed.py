import numpy as np

from opendbc.car.lateral import AVERAGE_ROAD_ROLL
from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.controls.lib.drive_helpers import MAX_LATERAL_ACCEL_NO_ROLL

MAX_LAT_ACCEL = 2.8  # m/s^2
MIN_CURVE_ACCEL = -2.0  # m/s^2
MAX_CURVE_JERK = 2.0  # m/s^3
COAST_CORRECTION = 0.3  # m/s^2
STEER_LIMIT_MARGIN = 0.85  # share of the steering lateral accel limit the speed is held under
STEER_LIMIT_TIME = 1.0  # s, time to slow down to the speed that fits the steering limit
STEER_LIMIT_ACCEL_TIME = 1.5  # s, speeding up must not reach the steering limit sooner than this

# for the icon on the screen
LIMITED_MARGIN = 0.3  # m/s^2
LIMITED_TIME = 0.25  # s
LIMITED_HOLD = 1.5  # s, long enough to see it at a glance


def driven_plan(model):
  """times, speed and yaw rate (right positive) of the path of the model that drives: the Parallax head's own plan when it drives, else the
  plan of the stock model"""
  t = np.array(model.position.t)
  own = model.parallaxPlan
  if len(own.t) == 0:
    return t, np.array(model.velocity.x), np.array(model.orientationRate.z)
  # the head's plan starts at its first point: at the car the heading is 0 and the speed is the first one
  own_t = np.append(0.0, own.t)
  yaw = np.radians(np.interp(t, own_t, np.append(0.0, own.heading)))
  return t, np.interp(t, own.t, own.speed), np.gradient(yaw, t)


class CurveSpeed:
  # slows down only as much as the model's plan is too fast for a curve
  def __init__(self, dt):
    self.dt = dt
    self.gap = FirstOrderFilter(0.0, 0.2, dt)
    self.correction = 0.0

  def reset(self):
    self.gap.x = 0.0
    self.correction = 0.0

  def update(self, model, roll, a_e2e, v_ego):
    plan_t, plan_v, yaw_rate = driven_plan(model)
    # controls clips the steering at this lateral accel. over it the car runs wide, so slow down to fit the curve
    curvature_now = model.action.desiredCurvature
    steer_limit = STEER_LIMIT_MARGIN * max(MAX_LATERAL_ACCEL_NO_ROLL + np.sign(curvature_now) * roll * ACCELERATION_DUE_TO_GRAVITY, 1.0)
    v_fit = np.sqrt(steer_limit / max(abs(curvature_now), 1e-4))
    gap = max(v_ego - v_fit, 0.0) / STEER_LIMIT_TIME
    # in a curve, only speed up as far as the steering can still follow
    a_e2e = min(a_e2e, max((v_fit - v_ego) / STEER_LIMIT_ACCEL_TIME, 0.0)) if a_e2e > 0.0 else a_e2e
    if len(plan_t) == len(plan_v) == len(yaw_rate):
      ahead = (plan_t > 0.5) & (plan_t < 6.0)
      # banked curves allow more speed, up to the bank angle safety allows for. the roll is the road under the car now, not
      # the curve's, so it never lowers the curve speed
      bank = np.clip(roll * np.sign(yaw_rate[ahead]), 0., AVERAGE_ROAD_ROLL)
      curvature = np.abs(yaw_rate[ahead]) / np.maximum(plan_v[ahead], 1.0)
      v_max = np.sqrt((MAX_LAT_ACCEL + ACCELERATION_DUE_TO_GRAVITY * bank) / np.maximum(curvature, 1e-4))
      # extra decel needed to hit the curve speed
      gap = max(np.max((plan_v[ahead] - v_max) / plan_t[ahead], initial=0.0), gap)
    max_step = MAX_CURVE_JERK * self.dt
    self.correction = float(np.clip(self.gap.update(gap), self.correction - max_step, self.correction + max_step))
    # the model often doesn't slow down later like it plans, so stop accelerating first
    coast = max(a_e2e, 0.0) * np.interp(self.correction, [0.0, COAST_CORRECTION], [1.0, 0.0]) + min(a_e2e, 0.0)
    return min(coast, max(a_e2e - self.correction, MIN_CURVE_ACCEL))


class CurveSpeedLimited:
  # whether the curve speed is clearly what slows the car. only shown, it does not change the accel
  def __init__(self, dt):
    self.dt = dt
    self.reset()

  def reset(self):
    self.frames = 0
    self.hold_frames = 0

  @property
  def active(self):
    return self.hold_frames > 0

  def update(self, a_without, a_target):
    limited = a_without - a_target > LIMITED_MARGIN and a_target <= 0.0
    self.frames = self.frames + 1 if limited else 0
    if self.frames >= round(LIMITED_TIME / self.dt):
      self.hold_frames = round(LIMITED_HOLD / self.dt)
    else:
      self.hold_frames = max(self.hold_frames - 1, 0)
