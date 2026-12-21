"""Highway lane centering assist for the Parallax head.

The head steers from its own curvature. On the highway it can drift slowly off the lane center in both directions.
This adds a small curvature correction toward the lane center. It is bounded, it fades in and out, and it is on only at
highway speed with sane lane lines and no blinker. Signs: y + = right, curvature + = right (same as desiredCurvature).
The driver turns it on and off with the param ParallaxLaneAssist (on by default), also while driving: off fades it out like any
other gate, then the head's command goes out unchanged.
"""
import numpy as np

from openpilot.common.realtime import DT_MDL

ENABLED = True
PARAM = "ParallaxLaneAssist"
READ_PERIOD_S = 1.0                   # s: the switch param is read at most this often

MIN_SPEED, FULL_SPEED = 20., 22.      # m/s: off below MIN_SPEED, full weight above FULL_SPEED
MIN_PROB, FULL_PROB = 0.5, 0.7        # probability of the better ego line: off below MIN_PROB, full weight above FULL_PROB
MIN_WIDTH, MAX_WIDTH = 2.8, 4.5       # m: lane width from the two ego lines
MAX_OFFSET = 1.5                      # m: a car this far from the lane center is in a lane change or has a wrong line
FIT_DIST = 61.                        # m: the lane line points up to this distance give the lane center fit
LOOK_AHEAD_T = 2.5                    # s: the error is the lane center offset this far ahead, without the road curve
GAIN = 0.3                            # m/s^2 of lateral acceleration per m of error
MAX_LAT_ACCEL = 0.3                   # m/s^2: hard bound of the correction
BLINKER_HOLD_T = 3.0                  # s: off while a blinker is on and for this time after
FADE_IN_T, FADE_OUT_T = 2.0, 0.5      # s from zero to full weight and back
FILTER_T = 0.2                        # s: time constant of the correction filter


def lane_error(v_ego, x, left_y, right_y):
  """From a quadratic fit of the lane center: the error (m), which is the lane center offset at LOOK_AHEAD_T without the road
  curve term, the lane center offset at the car (m), and the lane width (m). + = the center is right of the car."""
  near = x <= FIT_DIST
  center = (left_y[near] + right_y[near]) / 2.
  c0, c1, _ = np.polynomial.polynomial.polyfit(x[near], center, 2)
  width = float(np.median(right_y[near] - left_y[near]))
  return float(c0 + c1 * v_ego * LOOK_AHEAD_T), float(c0), width


class Switch:
  """The driver's on / off switch: the param PARAM, read at most once per READ_PERIOD_S (not every frame)."""
  def __init__(self, params):
    self.params = params
    self.on = True
    self.read_t = -np.inf

  def update(self, t):
    if t - self.read_t >= READ_PERIOD_S:
      self.read_t = t
      self.on = bool(self.params.get(PARAM, return_default=True))
    return self.on


class LaneAssist:
  def __init__(self):
    self.weight = 0.
    self.correction = 0.
    self.blinker_t = BLINKER_HOLD_T

  def reset(self):
    self.weight = 0.
    self.correction = 0.

  def update(self, v_ego, x, left_y, right_y, left_prob, right_prob, blinker, lane_change, active):
    """Return the curvature correction (1/m, + = right). x, left_y, right_y: ego lane line points (m)."""
    self.blinker_t = 0. if blinker else self.blinker_t + DT_MDL
    target = 0.
    if ENABLED and active and v_ego > MIN_SPEED and not lane_change and self.blinker_t >= BLINKER_HOLD_T:
      error, offset, width = lane_error(v_ego, x, left_y, right_y)
      prob = max(left_prob, right_prob)
      if np.isfinite(error) and abs(offset) <= MAX_OFFSET and MIN_WIDTH <= width <= MAX_WIDTH and prob > MIN_PROB:
        target = np.interp(v_ego, [MIN_SPEED, FULL_SPEED], [0., 1.]) * np.interp(prob, [MIN_PROB, FULL_PROB], [0., 1.])
        accel = float(np.clip(GAIN * error, -MAX_LAT_ACCEL, MAX_LAT_ACCEL))
        self.correction += (accel - self.correction) * DT_MDL / (FILTER_T + DT_MDL)

    # the weight moves at a limited rate, so the correction never steps
    step = DT_MDL / FADE_IN_T if target > self.weight else DT_MDL / FADE_OUT_T
    self.weight = float(np.clip(target, self.weight - step, self.weight + step))
    if self.weight == 0.:
      self.correction = 0.
    return self.weight * self.correction / max(v_ego, 1.) ** 2
