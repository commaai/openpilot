"""The alert while the driver's blinker is on and a Parallax head drives (modelV2.parallaxHead is set).

A Parallax head decides itself when it changes lanes or turns: a wheel nudge does not start it. So there is one alert while
one blinker is on, and a nudge does not change it. It shows "Turning left / right" when the head's own plan turns to the
blinker side: the plan heading at TURN_DISTANCE stays at TURN_HEADING or more for TURN_TIME. Then the turn text stays until
the blinker goes off. Else the alert tells the driver that the model sees the blinker.
There is no lane change text: no model output tells a lane change before the car moves (the head's plan has almost no
lateral offset then, and the stock model's lane change probabilities are near 0 until a nudge starts its lane change).
With a car in the blind spot on the blinker side, laneChangeBlocked shows in its place, as with the stock model. The head
reads the blind spot as an input, but nothing holds its command for it: the alert is a warning only."""
import math

import numpy as np

from opendbc.car.structs import car
from openpilot.cereal import log
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.lib.desire_helper import LANE_CHANGE_SPEED_MIN

EventName = log.OnroadEvent.EventName

TURN_DISTANCE = 45.  # m along the plan
TURN_HEADING = 45.  # deg to the blinker side
TURN_TIME = 0.25  # s

BLINKER_EVENTS = {'left': EventName.parallaxBlinkerLeft, 'right': EventName.parallaxBlinkerRight}
TURN_EVENTS = {'left': EventName.parallaxTurnLeft, 'right': EventName.parallaxTurnRight}


def plan_heading(plan: log.ModelDataV2.ParallaxPlan) -> float:
  """Heading of the head's plan at TURN_DISTANCE (deg, right is positive). nan when the plan has no distance points."""
  distance = list(plan.distance)
  heading = list(plan.distanceHeading)
  if len(distance) == 0 or len(distance) != len(heading):
    return math.nan
  return float(np.interp(TURN_DISTANCE, distance, heading))


def blinker_side(CS: car.CarState) -> str | None:
  if CS.leftBlinker == CS.rightBlinker:
    return None
  return 'left' if CS.leftBlinker else 'right'


class BlinkerAlert:
  """Call update() every selfdrived cycle (DT_CTRL) while a Parallax head drives. It returns the event of the alert to show."""
  def __init__(self):
    self.side: str | None = None
    self.heading = math.nan
    self.turn_time = 0.
    self.turning = False

  def update(self, model_v2: log.ModelDataV2, updated: bool, CS: car.CarState) -> list[int]:
    side = blinker_side(CS)
    if side != self.side:
      self.side = side
      self.turn_time = 0.
      self.turning = False
    if updated:
      self.heading = plan_heading(model_v2.parallaxPlan)
    if side is None:
      return []

    heading_to_side = -self.heading if side == 'left' else self.heading
    self.turn_time = self.turn_time + DT_CTRL if heading_to_side >= TURN_HEADING else 0.
    # the sum of DT_CTRL steps can be a little less than TURN_TIME
    self.turning = self.turning or self.turn_time >= TURN_TIME - DT_CTRL / 2

    blindspot = CS.leftBlindspot if side == 'left' else CS.rightBlindspot
    if blindspot and CS.vEgo >= LANE_CHANGE_SPEED_MIN:
      return [EventName.laneChangeBlocked]
    return [TURN_EVENTS[side] if self.turning else BLINKER_EVENTS[side]]
