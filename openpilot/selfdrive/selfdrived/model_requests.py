"""Requests from the driving model to the driver, like a blinker or reverse, shown as normal alerts (events.py).

The model publishes modelV2.modelRequests: for each request, the probability that the driver has it on at a few horizons.
A request turns on when its probability stays high, and clears when the driver does it, when the probability
stays low, or after a timeout. After a request clears, it can come back only once its probability has been low again.
The driver's blinker already tells where he goes: no blinker request starts while a blinker is on or was on in the
last RECENT_BLINKER_TIME, and a blinker request clears when either blinker comes on.
The model does not know the gear: its reverse probabilities stay high for some seconds after the driver leaves reverse. So a
reverse request does not use the probability for now, and none starts in the RECENT_REVERSE_TIME after reverse, or before the
probability has been low once since.
In reverse the same probabilities tell when the model has backed up enough: once they were high and then fall, the drive
request asks the driver to stop reversing. It says nothing about what is behind the car.
To add a request: a probability list in ModelRequests, an event with its alert, and a row in REQUESTS."""
import math
from collections.abc import Callable
from dataclasses import dataclass

from opendbc.car.structs import car
from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_CTRL

EventName = log.OnroadEvent.EventName
GearShifter = car.CarState.GearShifter

ON_TIME = 0.5  # s, a request turns on after its probability stays above its on_prob for this long
OFF_TIME = 1.0  # s, a request clears after its probability stays below half its on_prob for this long
MAX_TIME = 8.0  # s, a request clears after this even if the probability stays high
BLINKER_HORIZON = 4.0  # s, the blinker requests look this far ahead
BLINKER_ON_PROB = 0.20  # low, the model is rarely sure of a blinker. A higher value gives fewer requests
BLINKER_ON_PROB_HIGHWAY = 0.10  # at highway speed the model is even less sure, for example to go back to the right after a pass
HIGHWAY_SPEED = 55 * CV.MPH_TO_MS
REVERSE_HORIZON = 4.0  # s
REVERSE_ON_PROB = 0.5
RECENT_BLINKER_TIME = 10.0  # s, no blinker request starts this soon after either blinker was on
RECENT_REVERSE_TIME = 5.0  # s, no reverse request starts this soon after the car was in reverse


@dataclass(frozen=True)
class Request:
  field: str  # probability list in ModelRequests, one value for each horizon in t
  event: int
  done: Callable[[car.CarState], bool]  # the driver did what the model asks
  blinker: bool  # a blinker request: quiet while a blinker is on or was on recently
  horizon: float  # s, the request uses the highest probability at the horizons up to this far ahead
  on_prob: float
  now: bool = True  # also use the probability at horizon 0


def any_blinker(CS: car.CarState) -> bool:
  return CS.leftBlinker or CS.rightBlinker


def in_reverse(CS: car.CarState) -> bool:
  return CS.gearShifter == GearShifter.reverse


REQUESTS = (
  Request('leftBlinkerProbs', EventName.modelRequestLeftBlinker, any_blinker, True, BLINKER_HORIZON, BLINKER_ON_PROB),
  Request('rightBlinkerProbs', EventName.modelRequestRightBlinker, any_blinker, True, BLINKER_HORIZON, BLINKER_ON_PROB),
  Request('reverseProbs', EventName.modelRequestReverse, in_reverse, False, REVERSE_HORIZON, REVERSE_ON_PROB, now=False),
)
REVERSE = next(i for i, request in enumerate(REQUESTS) if request.event == EventName.modelRequestReverse)


def request_score(t, probs, max_horizon: float, now: bool = True) -> float:
  """Highest probability at the horizons up to max_horizon, horizon 0 only with now. 0 when the lists are empty or do not match."""
  if len(t) == 0 or len(t) != len(probs):
    return 0.
  score = 0.
  for horizon, prob in zip(t, probs, strict=True):
    if horizon <= max_horizon and (now or horizon > 0.) and math.isfinite(prob):
      score = max(score, prob)
  return score


class RequestState:
  def __init__(self, on_prob: float):
    self.on_prob = on_prob
    self.active = False
    self.armed = True
    self.high_time = 0.
    self.low_time = 0.
    self.active_time = 0.

  def restart(self):
    """Forget the past: a request can start only after its probability has been low, then high."""
    self.active = False
    self.armed = False
    self.high_time = 0.
    self.low_time = 0.

  def update(self, score: float, done: bool, can_start: bool = True) -> bool:
    self.high_time = self.high_time + DT_CTRL if score > self.on_prob else 0.
    self.low_time = self.low_time + DT_CTRL if score < self.on_prob / 2 else 0.
    if self.low_time >= OFF_TIME:
      self.armed = True

    if self.active:
      self.active_time += DT_CTRL
      if done or self.low_time >= OFF_TIME or self.active_time >= MAX_TIME:
        self.active = False
        self.armed = self.low_time >= OFF_TIME
    elif self.armed and can_start and not done and self.high_time >= ON_TIME:
      self.active = True
      self.armed = False
      self.active_time = 0.
    return self.active


class DriveRequest:
  """In reverse: on when the reverse probability was high in this stretch of reverse and then fell. Off when the driver leaves
  reverse, when it is high again, or after a timeout. After that it needs to be high once more before it can come back."""
  def __init__(self):
    self.restart()

  def restart(self):
    self.active = False
    self.seen_high = False
    self.high_time = 0.
    self.low_time = 0.
    self.active_time = 0.

  def update(self, score: float, reverse: bool) -> bool:
    if not reverse:
      self.restart()
      return False

    self.high_time = self.high_time + DT_CTRL if score > REVERSE_ON_PROB else 0.
    self.low_time = self.low_time + DT_CTRL if score < REVERSE_ON_PROB else 0.
    if self.high_time >= ON_TIME:
      self.active = False
      self.seen_high = True
    elif self.active:
      self.active_time += DT_CTRL
      self.active = self.active_time < MAX_TIME
    elif self.seen_high and self.low_time >= ON_TIME:
      self.active = True
      self.seen_high = False
      self.active_time = 0.
    return self.active


class ModelRequests:
  """Call update() every selfdrived cycle (DT_CTRL). It returns the events of the requests that are on."""
  def __init__(self):
    self.states = [RequestState(request.on_prob) for request in REQUESTS]
    self.scores = [0.] * len(REQUESTS)
    self.drive = DriveRequest()
    self.has_reverse = False  # the last model frame had reverse probabilities
    self.blinker_off_time = float('inf')  # s since either blinker was last on
    self.reverse_off_time = float('inf')  # s since the car was last in reverse

  def update(self, requests: log.ModelDataV2.ModelRequests, updated: bool, CS: car.CarState, enabled: bool = True) -> list[int]:
    """enabled: the driver's setting for the blinker requests (param ParallaxModelRequests). Off still follows them, it only
    shows nothing. The reverse and drive requests always show."""
    if updated:
      t = list(requests.t)
      self.scores = [request_score(t, list(getattr(requests, request.field)), request.horizon, request.now)
                     for request in REQUESTS]
      self.has_reverse = len(t) > 0 and len(t) == len(requests.reverseProbs)
    self.blinker_off_time = 0. if any_blinker(CS) else self.blinker_off_time + DT_CTRL
    blinker_quiet = self.blinker_off_time < RECENT_BLINKER_TIME
    self.reverse_off_time = 0. if in_reverse(CS) else self.reverse_off_time + DT_CTRL
    reverse_quiet = self.reverse_off_time < RECENT_REVERSE_TIME

    events = []
    for request, state, score in zip(REQUESTS, self.states, self.scores, strict=True):
      if not request.blinker and in_reverse(CS):
        state.restart()
      if request.blinker:
        state.on_prob = BLINKER_ON_PROB_HIGHWAY if CS.vEgo > HIGHWAY_SPEED else request.on_prob
      if state.update(score, request.done(CS), not (blinker_quiet if request.blinker else reverse_quiet)) and (enabled or not request.blinker):
        events.append(request.event)

    # a model without reverse probabilities scores 0, that is not a model that wants to stop reversing
    if self.drive.update(self.scores[REVERSE], in_reverse(CS) and self.has_reverse):
      events.append(EventName.modelRequestDrive)
    return events
