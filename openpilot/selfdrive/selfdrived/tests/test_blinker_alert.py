import math

from opendbc.car.structs import car
from openpilot.cereal import log
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.selfdrived.blinker_alert import (BlinkerAlert, BLINKER_EVENTS, TURN_DISTANCE, TURN_EVENTS, TURN_HEADING,
                                                          TURN_TIME, plan_heading)
from openpilot.selfdrive.selfdrived.events import EVENTS, ET
from openpilot.selfdrive.controls.lib.desire_helper import LANE_CHANGE_SPEED_MIN

EventName = log.OnroadEvent.EventName
DISTANCES = [5., 10., 20., 30., 45., 60., 80., 100., 150., 200.]


def model_msg(heading_at_turn_distance=0.):
  """A modelV2 with the head's plan: every distance point has this heading (deg, right is positive)."""
  msg = log.ModelDataV2.new_message()
  msg.parallaxHead = 'test'
  msg.parallaxPlan.distance = DISTANCES
  msg.parallaxPlan.distanceHeading = [heading_at_turn_distance] * len(DISTANCES)
  return msg


def car_state(left=False, right=False, left_blindspot=False, right_blindspot=False, v_ego=20.):
  CS = car.CarState.new_message()
  CS.leftBlinker, CS.rightBlinker = left, right
  CS.leftBlindspot, CS.rightBlindspot = left_blindspot, right_blindspot
  CS.vEgo = v_ego
  return CS


def run(alert, msg, CS, seconds):
  """Feed one model message for this long, as selfdrived does with 20 Hz model frames. Returns the events of every cycle."""
  return [alert.update(msg, i % 5 == 0, CS) for i in range(round(seconds / DT_CTRL))]


def test_alerts_defined():
  # shown only while openpilot is engaged, small and silent, as the stock lane change alert
  for event in (*BLINKER_EVENTS.values(), *TURN_EVENTS.values()):
    alert = EVENTS[event][ET.WARNING]
    assert alert.alert_size == log.SelfdriveState.AlertSize.small
    assert alert.audible_alert == log.SelfdriveState.AudibleAlert.none
    assert alert.alert_text_2 == ''


def test_plan_heading():
  # heading = distance at every point: the heading at TURN_DISTANCE is TURN_DISTANCE
  msg = model_msg()
  msg.parallaxPlan.distanceHeading = DISTANCES
  assert plan_heading(msg.parallaxPlan) == TURN_DISTANCE
  assert math.isnan(plan_heading(log.ModelDataV2.new_message().parallaxPlan))
  msg.parallaxPlan.distanceHeading = [0.]
  assert math.isnan(plan_heading(msg.parallaxPlan))


def test_no_blinker():
  alert = BlinkerAlert()
  assert all(e == [] for e in run(alert, model_msg(-90.), car_state(), 1.))
  # both blinkers (hazards) is not a signal
  assert all(e == [] for e in run(alert, model_msg(-90.), car_state(left=True, right=True), 1.))


def test_blinker_seen():
  # a straight plan (a lane change, or a turn the head does not plan yet): the blinker alert on the blinker side
  for side, CS in (('left', car_state(left=True)), ('right', car_state(right=True))):
    alert = BlinkerAlert()
    assert all(e == [BLINKER_EVENTS[side]] for e in run(alert, model_msg(5.), CS, 2.))


def test_turn():
  # the plan turns left: the turn text after TURN_TIME, and it stays while the plan goes back straight (a nudge has no effect)
  alert = BlinkerAlert()
  CS = car_state(left=True)
  events = run(alert, model_msg(-TURN_HEADING - 1.), CS, 1.)
  first = next(i for i, e in enumerate(events) if e == [TURN_EVENTS['left']])
  assert abs(first * DT_CTRL - TURN_TIME) < 2 * DT_CTRL
  assert all(e == [BLINKER_EVENTS['left']] for e in events[:first])
  assert all(e == [TURN_EVENTS['left']] for e in events[first:])
  assert all(e == [TURN_EVENTS['left']] for e in run(alert, model_msg(0.), CS, 2.))

  # a new blinker starts over
  assert run(alert, model_msg(0.), car_state(), 0.1)[-1] == []
  assert all(e == [BLINKER_EVENTS['left']] for e in run(alert, model_msg(0.), CS, 1.))


def test_turn_needs_blinker_side():
  # a plan that turns right while the left blinker is on does not show a turn
  alert = BlinkerAlert()
  assert all(e == [BLINKER_EVENTS['left']] for e in run(alert, model_msg(TURN_HEADING + 30.), car_state(left=True), 2.))
  alert = BlinkerAlert()
  assert run(alert, model_msg(TURN_HEADING + 1.), car_state(right=True), 1.)[-1] == [TURN_EVENTS['right']]


def test_short_peak():
  # the plan must stay turned for TURN_TIME: a single model frame does not latch the turn text
  alert = BlinkerAlert()
  CS = car_state(right=True)
  run(alert, model_msg(TURN_HEADING + 10.), CS, TURN_TIME / 2)
  assert all(e == [BLINKER_EVENTS['right']] for e in run(alert, model_msg(0.), CS, 1.))


def test_no_plan():
  # no plan from the head (it has no command): the blinker alert
  alert = BlinkerAlert()
  msg = log.ModelDataV2.new_message()
  msg.parallaxHead = 'test'
  assert all(e == [BLINKER_EVENTS['left']] for e in run(alert, msg, car_state(left=True), 1.))


def test_blindspot():
  # a car in the blind spot on the blinker side: the stock blind spot warning, above the stock lane change speed
  alert = BlinkerAlert()
  assert run(alert, model_msg(), car_state(left=True, left_blindspot=True), 0.1)[-1] == [EventName.laneChangeBlocked]
  assert run(alert, model_msg(), car_state(left=True, right_blindspot=True), 0.1)[-1] == [BLINKER_EVENTS['left']]
  slow = car_state(right=True, right_blindspot=True, v_ego=LANE_CHANGE_SPEED_MIN - 0.5)
  assert run(alert, model_msg(), slow, 0.1)[-1] == [BLINKER_EVENTS['right']]
