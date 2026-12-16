"""Lane-change entry correction for the small Model Y steering fit."""
from math import hypot, isfinite

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.tools.longitudinal_maneuvers.revanced.lateral import MAX_ACTION_DELTA, SPEED_FLOOR

Desire = log.Desire
LANE_SIGN = {Desire.laneChangeLeft: -1, Desire.laneChangeRight: 1}
LANE_FRAMES = round(2.5 / DT_MDL)
LANE_KNOT = 8  # 625 ms


def bound(value, limit):
  return min(limit, max(-limit, value))


class LaneEntry:
  """Adjust the pre-centering fit only during a confirmed lane change, once per desire edge."""

  def __init__(self):
    self.last_desire = Desire.none
    self.last_id = None
    self.frame = LANE_FRAMES
    self.entry = 0.
    self.used_signal = False

  def update(self, fit, measured, car, model, desire, active):
    speed = car.vEgo
    direction = LANE_SIGN.get(desire, 0)
    # A held signal can take DesireHelper back to preLaneChange and start another pulse.
    if not car.leftBlinker and not car.rightBlinker:
      self.used_signal = False
    edge = self.last_desire == Desire.none and direction != 0 and not self.used_signal
    if direction:
      self.used_signal = True
    gap = self.last_id is not None and model.frameId != self.last_id + 1
    if desire != self.last_desire:
      self.frame = LANE_FRAMES
    self.last_desire, self.last_id = desire, model.frameId
    signaled = int(car.rightBlinker) - int(car.leftBlinker)
    blocked = car.leftBlindspot if direction < 0 else car.rightBlindspot
    # Driver steering torque is positive to the left, opposite the curvature convention.
    opposed = car.steeringPressed and direction * car.steeringTorque > 0
    if (not active or not direction or signaled != direction or blocked or opposed or gap or
        fit is None or speed < SPEED_FLOOR or not all(map(isfinite, (fit, speed, measured)))):
      self.frame = LANE_FRAMES
      return fit
    if edge:
      self.frame = 0
      # Retain the initial steering discrepancy before this correction can affect the car.
      self.entry = .12456386 * direction + .26482256 * bound((measured - fit) * speed**2, .5)
    if self.frame >= LANE_FRAMES:
      return fit

    # Same scaled yaw-rate feature as lateral.motion_features. Positive means right.
    velocity = model.velocity
    current = max(hypot(velocity.x[0], velocity.y[0]), SPEED_FLOOR)
    future = max(hypot(velocity.x[LANE_KNOT], velocity.y[LANE_KNOT]), 1.5)
    planned = model.orientationRate.z[LANE_KNOT] * current**2 / future
    raw = model.action.desiredCurvature
    if not isfinite(planned) or not isfinite(raw):
      self.frame = LANE_FRAMES
      return fit

    gain = min(1., (self.frame + 1) * DT_MDL / .2, (LANE_FRAMES - self.frame) * DT_MDL / .5)
    # Fade measured feedback out by the end of the first second. The car can be following our own commands.
    remaining = max(1. - self.frame * DT_MDL, 0.)
    correction = self.entry * remaining
    correction += .2 * min(1., remaining / .5) * bound((measured - fit) * speed**2, .5)
    correction += .19938055 * bound(bound(planned, 8.) - fit * speed**2, .8)
    self.frame += 1
    change = (fit - raw) * speed**2 + bound(gain * correction, .2)
    return raw + bound(change, MAX_ACTION_DELTA) / speed**2
