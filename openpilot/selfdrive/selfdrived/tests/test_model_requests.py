from opendbc.car.structs import car
from openpilot.cereal import log
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.selfdrived.alertmanager import AlertManager
from openpilot.selfdrive.selfdrived.events import EVENTS, ET, Events
from openpilot.selfdrive.selfdrived.model_requests import (BLINKER_HORIZON, BLINKER_ON_PROB, BLINKER_ON_PROB_HIGHWAY, HIGHWAY_SPEED, MAX_TIME, OFF_TIME,
                                                           ON_TIME, RECENT_BLINKER_TIME, RECENT_REVERSE_TIME, REQUESTS, REVERSE_HORIZON, REVERSE_ON_PROB,
                                                           ModelRequests, request_score)
from openpilot.selfdrive.selfdrived.state import StateMachine

EventName = log.OnroadEvent.EventName
GearShifter = car.CarState.GearShifter
State = log.SelfdriveState.OpenpilotState
HORIZONS = [0., 2., 4., 6., 8., 10.]
LEFT = EventName.modelRequestLeftBlinker
RIGHT = EventName.modelRequestRightBlinker


def requests_msg(left=0., right=0., far=0.):
  """Left and right probabilities up to BLINKER_HORIZON, far at the later horizons."""
  msg = log.ModelDataV2.new_message().modelRequests
  msg.t = HORIZONS
  msg.leftBlinkerProbs = [left if t <= BLINKER_HORIZON else far for t in HORIZONS]
  msg.rightBlinkerProbs = [right if t <= BLINKER_HORIZON else far for t in HORIZONS]
  return msg


def run(model_requests, msg, seconds, CS=None, enabled=True):
  """Feed one message for this long, as selfdrived does with 20 Hz model frames. Returns the events of every cycle."""
  CS = car.CarState.new_message() if CS is None else CS
  return [model_requests.update(msg, i % 5 == 0, CS, enabled) for i in range(round(seconds / DT_CTRL))]


def test_turned_off():
  # the driver's setting off: no alert, and the request shows when it is turned back on while the model still asks
  mr = ModelRequests()
  assert all(len(e) == 0 for e in run(mr, requests_msg(left=0.9), 1., enabled=False))
  assert LEFT in run(mr, requests_msg(left=0.9), 0.1)[0]


def test_turned_off_keeps_reverse():
  # the setting is only for the blinker requests
  msg = requests_msg(left=0.9)
  msg.reverseProbs = [0.9] * len(HORIZONS)
  events = run(ModelRequests(), msg, 1., enabled=False)
  assert EventName.modelRequestReverse in events[-1]
  assert not any(LEFT in e or RIGHT in e for e in events)


def first_cycle(events_per_cycle, event):
  return next((i for i, events in enumerate(events_per_cycle) if event in events), None)


def test_same_alert_engaged_or_not():
  for request in REQUESTS:
    shown = []
    for state in (State.disabled, State.enabled):
      state_machine = StateMachine()
      state_machine.state = state
      events = Events()
      events.add(request.event)
      state_machine.update(events)
      shown.append(events.create_alerts(state_machine.current_alert_types))
    assert shown[0] == shown[1] == [EVENTS[request.event][ET.PERMANENT]]


def test_score():
  assert request_score([], [], 4.) == 0.
  assert request_score([0., 2.], [0.9], 4.) == 0.
  assert request_score(HORIZONS, [0.1, 0.7, 0.9, 0.9, 0.9, 0.9], 2.) == 0.7
  assert request_score(HORIZONS, [0.1, 0.7, 0.8, 0.9, 0.9, 0.9], 4.) == 0.8
  assert request_score([0., 2.], [float('nan'), 0.4], 4.) == 0.4


def test_no_field():
  # a model without request outputs: no events
  msg = log.ModelDataV2.new_message().modelRequests
  assert all(len(events) == 0 for events in run(ModelRequests(), msg, 5.))


def test_raise_after_on_time():
  cycles = run(ModelRequests(), requests_msg(left=0.9), 2.)
  assert abs(first_cycle(cycles, LEFT) * DT_CTRL - ON_TIME) < 2 * DT_CTRL
  assert all(RIGHT not in events for events in cycles)


def test_short_spike_and_far_horizon_ignored():
  mr = ModelRequests()
  assert all(len(e) == 0 for e in run(mr, requests_msg(left=0.9), ON_TIME * 0.6))
  assert all(len(e) == 0 for e in run(mr, requests_msg(), 2.))
  assert all(len(e) == 0 for e in run(mr, requests_msg(far=0.99), 5.))


def test_hysteresis():
  mr = ModelRequests()
  run(mr, requests_msg(left=0.9), 1.)
  # between the thresholds it stays on
  assert all(LEFT in e for e in run(mr, requests_msg(left=0.75 * BLINKER_ON_PROB), 3.))
  # below half of BLINKER_ON_PROB it clears after OFF_TIME
  cycles = run(mr, requests_msg(left=0.4 * BLINKER_ON_PROB), 2.)
  cleared = next(i for i, e in enumerate(cycles) if LEFT not in e)
  assert abs(cleared * DT_CTRL - OFF_TIME) < 2 * DT_CTRL
  # and comes back when the probability rises again
  assert first_cycle(run(mr, requests_msg(left=0.9), 1.), LEFT) is not None


def test_driver_signals():
  mr = ModelRequests()
  assert RIGHT in run(mr, requests_msg(right=0.9), 1.)[-1]
  # either blinker clears a showing request at once
  cycles = run(mr, requests_msg(right=0.95), 3., car.CarState.new_message(leftBlinker=True))
  assert all(RIGHT not in e for e in cycles)
  # blinker off again while the probability stays high: no new request until it has been low, and not in the recent window
  assert all(RIGHT not in e for e in run(mr, requests_msg(right=0.95), 3.))
  run(mr, requests_msg(), RECENT_BLINKER_TIME)
  assert first_cycle(run(mr, requests_msg(right=0.95), 1.), RIGHT) is not None


def test_no_request_while_signalling():
  # either blinker on: no blinker request on either side
  for CS in (car.CarState.new_message(leftBlinker=True), car.CarState.new_message(rightBlinker=True)):
    cycles = run(ModelRequests(), requests_msg(left=0.99, right=0.99), 3., CS)
    assert all(LEFT not in e and RIGHT not in e for e in cycles)


def test_recent_blinker():
  mr = ModelRequests()
  run(mr, requests_msg(), 1., car.CarState.new_message(leftBlinker=True))
  # the blinker just went off: no request in the recent window, then it starts after ON_TIME
  cycles = run(mr, requests_msg(right=0.95), RECENT_BLINKER_TIME + 2.)
  start = first_cycle(cycles, RIGHT)
  assert start is not None and abs(start * DT_CTRL - RECENT_BLINKER_TIME) < 2 * DT_CTRL
  # the reverse request does not depend on the blinkers
  msg = log.ModelDataV2.new_message().modelRequests
  msg.t = HORIZONS
  msg.reverseProbs = [0.9] * len(HORIZONS)
  cycles = run(ModelRequests(), msg, 1., car.CarState.new_message(leftBlinker=True))
  assert first_cycle(cycles, EventName.modelRequestReverse) is not None


def test_timeout():
  mr = ModelRequests()
  cycles = run(mr, requests_msg(left=0.9), MAX_TIME + 3.)
  on = [LEFT in e for e in cycles]
  assert abs(sum(on) * DT_CTRL - MAX_TIME) < 2 * DT_CTRL
  assert not any(on[-int(1. / DT_CTRL):])


def test_reverse():
  mr = ModelRequests()
  msg = log.ModelDataV2.new_message().modelRequests
  msg.t = HORIZONS
  msg.reverseProbs = [0.9] * len(HORIZONS)
  assert first_cycle(run(mr, msg, 1.), EventName.modelRequestReverse) is not None
  CS = car.CarState.new_message(gearShifter=GearShifter.reverse)
  assert all(EventName.modelRequestReverse not in e for e in run(mr, msg, 1., CS))


def reverse_msg(prob, now=None):
  msg = log.ModelDataV2.new_message().modelRequests
  msg.t = HORIZONS
  msg.reverseProbs = [prob if now is None else now] + [prob] * (len(HORIZONS) - 1)
  return msg


def test_leaving_reverse():
  # the driver shifts out of reverse while the model still says reverse: no alert, however long the probability stays high
  REVERSE = EventName.modelRequestReverse
  for gear in (GearShifter.drive, GearShifter.park, GearShifter.neutral):
    mr = ModelRequests()
    out = car.CarState.new_message(gearShifter=gear)
    # the shift into reverse came without a request: the model is sure only while the car is in reverse
    assert first_cycle(run(mr, reverse_msg(0.), 2., out), REVERSE) is None
    run(mr, reverse_msg(0.99), 5., car.CarState.new_message(gearShifter=GearShifter.reverse))
    assert first_cycle(run(mr, reverse_msg(0.99), RECENT_REVERSE_TIME + 10., out), REVERSE) is None
    # low once, then high again: a new request, as in a three-point turn
    run(mr, reverse_msg(0.), OFF_TIME + 0.1, out)
    assert first_cycle(run(mr, reverse_msg(0.9), 1., out), REVERSE) is not None


def test_recent_reverse():
  # low right after reverse and high again: still nothing in the RECENT_REVERSE_TIME after reverse
  mr = ModelRequests()
  run(mr, reverse_msg(0.9), 1., car.CarState.new_message(gearShifter=GearShifter.reverse))
  run(mr, reverse_msg(0.), OFF_TIME + 0.1)
  start = first_cycle(run(mr, reverse_msg(0.9), RECENT_REVERSE_TIME), EventName.modelRequestReverse)
  assert start is not None and abs(start * DT_CTRL + OFF_TIME + 0.1 - RECENT_REVERSE_TIME) < 2 * DT_CTRL


def test_reverse_now_ignored():
  # the probability of being in reverse now is no forecast
  assert first_cycle(run(ModelRequests(), reverse_msg(0., now=0.99), 3.), EventName.modelRequestReverse) is None


def test_blinker_threshold():
  # a blinker request needs only BLINKER_ON_PROB, at any horizon up to BLINKER_HORIZON
  msg = log.ModelDataV2.new_message().modelRequests
  msg.t = HORIZONS
  msg.leftBlinkerProbs = [BLINKER_ON_PROB + 0.02 if t == BLINKER_HORIZON else 0. for t in HORIZONS]
  msg.rightBlinkerProbs = [BLINKER_ON_PROB - 0.02] * len(HORIZONS)
  cycles = run(ModelRequests(), msg, 1.)
  assert abs(first_cycle(cycles, LEFT) * DT_CTRL - ON_TIME) < 2 * DT_CTRL
  assert first_cycle(cycles, RIGHT) is None


def test_blinker_threshold_highway():
  # between the two thresholds a blinker request shows only at highway speed
  msg = requests_msg(right=(BLINKER_ON_PROB_HIGHWAY + BLINKER_ON_PROB) / 2)
  assert first_cycle(run(ModelRequests(), msg, 1., car.CarState.new_message(vEgo=HIGHWAY_SPEED + 1.)), RIGHT) is not None
  assert first_cycle(run(ModelRequests(), msg, 1., car.CarState.new_message(vEgo=HIGHWAY_SPEED - 1.)), RIGHT) is None
  msg = requests_msg(right=BLINKER_ON_PROB_HIGHWAY - 0.02)
  assert first_cycle(run(ModelRequests(), msg, 1., car.CarState.new_message(vEgo=HIGHWAY_SPEED + 1.)), RIGHT) is None


def test_reverse_threshold():
  # the reverse request has its own horizon and threshold
  def cycles(prob, start=0.):
    msg = log.ModelDataV2.new_message().modelRequests
    msg.t = HORIZONS
    msg.reverseProbs = [prob if t >= start else 0. for t in HORIZONS]
    return run(ModelRequests(), msg, 1.)
  assert first_cycle(cycles(REVERSE_ON_PROB + 0.02), EventName.modelRequestReverse) is not None
  assert first_cycle(cycles(REVERSE_ON_PROB - 0.02), EventName.modelRequestReverse) is None
  assert first_cycle(cycles(0.99, REVERSE_HORIZON + 1.), EventName.modelRequestReverse) is None


DRIVE = EventName.modelRequestDrive
IN_REVERSE = car.CarState.new_message(gearShifter=GearShifter.reverse)


def test_drive_request():
  # high and then low while in reverse: asks for drive after ON_TIME, no matter the blinker setting
  mr = ModelRequests()
  assert first_cycle(run(mr, reverse_msg(0.9), 3., IN_REVERSE, enabled=False), DRIVE) is None
  start = first_cycle(run(mr, reverse_msg(0.4), 2., IN_REVERSE, enabled=False), DRIVE)
  assert start is not None and abs(start * DT_CTRL - ON_TIME) < 2 * DT_CTRL


def test_drive_request_needs_high_first():
  # never high in this stretch of reverse, or only for a moment
  mr = ModelRequests()
  run(mr, reverse_msg(0.9), 3.)
  assert first_cycle(run(mr, reverse_msg(0.1), 5., IN_REVERSE), DRIVE) is None
  run(mr, reverse_msg(0.9), ON_TIME * 0.6, IN_REVERSE)
  assert first_cycle(run(mr, reverse_msg(0.1), 5., IN_REVERSE), DRIVE) is None


def test_drive_request_flicker():
  mr = ModelRequests()
  run(mr, reverse_msg(0.9), 1., IN_REVERSE)
  for _ in range(10):
    assert first_cycle(run(mr, reverse_msg(0.1), ON_TIME * 0.6, IN_REVERSE), DRIVE) is None
    assert first_cycle(run(mr, reverse_msg(0.9), ON_TIME * 0.4, IN_REVERSE), DRIVE) is None


def test_drive_request_clears():
  for gear in (GearShifter.drive, GearShifter.park, GearShifter.neutral):
    mr = ModelRequests()
    run(mr, reverse_msg(0.9), 1., IN_REVERSE)
    assert DRIVE in run(mr, reverse_msg(0.1), 1., IN_REVERSE)[-1]
    # at once when the driver leaves reverse, and the next stretch of reverse starts from scratch
    assert first_cycle(run(mr, reverse_msg(0.1), 1., car.CarState.new_message(gearShifter=gear)), DRIVE) is None
    assert first_cycle(run(mr, reverse_msg(0.1), 3., IN_REVERSE), DRIVE) is None

  # the model wants to back up again: off after ON_TIME, on again when it falls again
  mr = ModelRequests()
  run(mr, reverse_msg(0.9), 1., IN_REVERSE)
  run(mr, reverse_msg(0.1), 1., IN_REVERSE)
  cycles = run(mr, reverse_msg(0.9), 1., IN_REVERSE)
  cleared = next(i for i, e in enumerate(cycles) if DRIVE not in e)
  assert abs(cleared * DT_CTRL - ON_TIME) < 2 * DT_CTRL
  assert first_cycle(run(mr, reverse_msg(0.1), 1., IN_REVERSE), DRIVE) is not None

  # the driver keeps backing up: not longer than MAX_TIME, and it does not come back by itself
  mr = ModelRequests()
  run(mr, reverse_msg(0.9), 1., IN_REVERSE)
  on = [DRIVE in e for e in run(mr, reverse_msg(0.1), 3 * MAX_TIME, IN_REVERSE)]
  assert abs(sum(on) * DT_CTRL - MAX_TIME) < 2 * DT_CTRL and not on[-1]


def test_drive_request_without_reverse_output():
  # the other model takes over in reverse and has no reverse probabilities: no alert
  mr = ModelRequests()
  run(mr, reverse_msg(0.9), 1., IN_REVERSE)
  assert first_cycle(run(mr, log.ModelDataV2.new_message().modelRequests, 3., IN_REVERSE), DRIVE) is None


def test_alerts_in_reverse():
  # the gear alone shows nothing, so the view behind the car is free. A request to drive and real faults do show
  AM = AlertManager()
  events = Events()
  shown = []
  for frame in range(500):
    events.clear()
    events.add(EventName.reverseGear)
    if 100 <= frame < 200:
      events.add(DRIVE)
    if 300 <= frame < 400:
      events.add(EventName.steerUnavailable)
    AM.add_many(frame, events.create_alerts([ET.PERMANENT], [None, None, None, False, 0, None]))
    AM.process_alerts(frame, set())
    shown.append(AM.current_alert.alert_type)
  assert not any(shown[:100]) and all("modelRequestDrive" in alert_type for alert_type in shown[101:200])
  assert all("steerUnavailable" in alert_type for alert_type in shown[301:400]) and not shown[-1]


def test_reverse_gear_still_disengages():
  events = Events()
  events.add(EventName.reverseGear)
  assert events.contains(ET.NO_ENTRY) and events.contains(ET.USER_DISABLE)


def test_no_reverse_request_in_reverse():
  mr = ModelRequests()
  assert EventName.modelRequestReverse in run(mr, reverse_msg(0.9), 1.)[-1]
  assert first_cycle(run(mr, reverse_msg(0.9), 20., IN_REVERSE), EventName.modelRequestReverse) is None
  assert first_cycle(run(ModelRequests(), reverse_msg(0.9), 20., IN_REVERSE), EventName.modelRequestReverse) is None
