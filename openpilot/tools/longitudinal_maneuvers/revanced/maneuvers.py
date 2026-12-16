"""Track the command sent to the driving model and its age in model frames."""
from math import isfinite

from openpilot.cereal import log
from openpilot.tools.longitudinal_maneuvers.revanced.lateral import SPEED_FLOOR

Desire = log.Desire
LANE_SIGN = {Desire.laneChangeLeft: -1, Desire.laneChangeRight: 1}


class DesireTracker:
  def __init__(self):
    self.last_desire = Desire.none
    self.last_id = None
    self.age = -1
    self.used_signal = False

  def update(self, desire: int, frame_id: int, car, active: bool) -> tuple[int, int]:
    edge = desire != self.last_desire
    gap = self.last_id is not None and frame_id != self.last_id + 1
    allowed = active and not gap and Desire.turnLeft <= desire <= Desire.keepRight
    if not car.leftBlinker and not car.rightBlinker:
      self.used_signal = False

    direction = LANE_SIGN.get(desire, 0)
    if direction:
      # The helper can emit a second pulse while the same signal is held.
      if edge and (self.last_desire != Desire.none or self.used_signal):
        allowed = False
      self.used_signal = True
      signaled = int(car.rightBlinker) - int(car.leftBlinker)
      blocked = car.leftBlindspot if direction < 0 else car.rightBlindspot
      # Driver steering torque is positive to the left.
      opposed = car.steeringPressed and direction * car.steeringTorque > 0
      allowed = allowed and signaled == direction and not blocked and not opposed and isfinite(car.vEgo) and car.vEgo >= SPEED_FLOOR

    self.last_desire, self.last_id = desire, frame_id
    # Once interrupted, wait for a new edge instead of restarting mid-maneuver.
    if not allowed or (not edge and self.age < 0):
      self.age = -1
      return Desire.none, 0
    self.age = 0 if edge else self.age + 1
    return desire, self.age
