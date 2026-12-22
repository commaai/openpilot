from opendbc.car.structs import car
from openpilot.cereal import log
from openpilot.selfdrive.controls.lib.desire_helper import LANE_CHANGE_SPEED_MIN
from openpilot.selfdrive.selfdrived.blinker_alert import blinker_events
from openpilot.selfdrive.selfdrived.events import EVENTS, ET

EventName = log.OnroadEvent.EventName
LEFT = EventName.parallaxBlinkerLeft
RIGHT = EventName.parallaxBlinkerRight


def car_state(left=False, right=False, left_blindspot=False, right_blindspot=False, v_ego=20., steering_pressed=False):
  CS = car.CarState.new_message()
  CS.leftBlinker, CS.rightBlinker = left, right
  CS.leftBlindspot, CS.rightBlindspot = left_blindspot, right_blindspot
  CS.vEgo = v_ego
  CS.steeringPressed = steering_pressed
  CS.steeringTorque = 100. if steering_pressed else 0.
  return CS


def test_alerts_defined():
  # shown only while openpilot is engaged, small, silent and one short text for every move
  texts = set()
  for event in (LEFT, RIGHT):
    alert = EVENTS[event][ET.WARNING]
    assert alert.alert_size == log.SelfdriveState.AlertSize.small
    assert alert.audible_alert == log.SelfdriveState.AudibleAlert.none
    assert alert.alert_text_2 == ''
    assert len(alert.alert_text_1.split()) <= 2
    texts.add(alert.alert_text_1)
  assert len(texts) == 1


def test_no_blinker():
  assert blinker_events(car_state()) == []
  # both blinkers (hazards) is not a signal
  assert blinker_events(car_state(left=True, right=True)) == []


def test_blinker_side():
  assert blinker_events(car_state(left=True)) == [LEFT]
  assert blinker_events(car_state(right=True)) == [RIGHT]


def test_any_speed():
  # turns from a stop: the same alert at standstill
  assert blinker_events(car_state(left=True, v_ego=0.)) == [LEFT]


def test_nudge_no_change():
  # a wheel nudge does not change the alert
  assert blinker_events(car_state(left=True, steering_pressed=True)) == blinker_events(car_state(left=True))


def test_blindspot():
  # a car in the blind spot on the blinker side: the stock blind spot warning, above the stock lane change speed
  assert blinker_events(car_state(left=True, left_blindspot=True)) == [EventName.laneChangeBlocked]
  assert blinker_events(car_state(left=True, right_blindspot=True)) == [LEFT]
  slow = car_state(right=True, right_blindspot=True, v_ego=LANE_CHANGE_SPEED_MIN - 0.5)
  assert blinker_events(slow) == [RIGHT]
