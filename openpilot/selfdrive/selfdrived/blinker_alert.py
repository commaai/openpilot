"""The alert while the driver's blinker is on and a Parallax head drives (modelV2.parallaxHead is set).

A Parallax head decides itself when it changes lanes or turns: a wheel nudge does not start it. So there is one alert while
one blinker is on, with the same text for a lane change, a turn or a stop, and a nudge does not change it.
With a car in the blind spot on the blinker side, laneChangeBlocked shows in its place, as with the stock model. The head
reads the blind spot as an input, but nothing holds its command for it: the alert is a warning only."""
from opendbc.car.structs import car
from openpilot.cereal import log
from openpilot.selfdrive.controls.lib.desire_helper import LANE_CHANGE_SPEED_MIN

EventName = log.OnroadEvent.EventName


def blinker_events(CS: car.CarState) -> list[int]:
  """The event of the alert to show while a Parallax head drives"""
  if CS.leftBlinker == CS.rightBlinker:
    return []
  left = CS.leftBlinker
  blindspot = CS.leftBlindspot if left else CS.rightBlindspot
  if blindspot and CS.vEgo >= LANE_CHANGE_SPEED_MIN:
    return [EventName.laneChangeBlocked]
  return [EventName.parallaxBlinkerLeft if left else EventName.parallaxBlinkerRight]
