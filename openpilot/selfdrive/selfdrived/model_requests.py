"""Requests from the driving model to the driver, like a blinker or reverse, shown as normal alerts (events.py).

The model publishes modelV2.modelRequests: for each request, the probability that the driver has it on at a few horizons.
A request turns on when its probability stays high, and clears when the driver does it, when the probability
stays low, or after a timeout. After a request clears, it can come back only once its probability has been low again.
The driver's blinker already tells where he goes: no blinker request starts while a blinker is on or was on in the
last RECENT_BLINKER_TIME, and a blinker request clears when either blinker comes on.
To add a request: a probability list in ModelRequests, an event with its alert, and a row in REQUESTS."""
import math
from collections.abc import Callable
from dataclasses import dataclass

from opendbc.car.structs import car
from openpilot.cereal import log
from openpilot.common.realtime import DT_CTRL

EventName = log.OnroadEvent.EventName
GearShifter = car.CarState.GearShifter

ON_TIME = 0.5  # s, a request turns on after its probability stays above its on_prob for this long
OFF_TIME = 1.0  # s, a request clears after its probability stays below half its on_prob for this long
MAX_TIME = 8.0  # s, a request clears after this even if the probability stays high
BLINKER_HORIZON = 4.0  # s, the blinker requests look this far ahead
BLINKER_ON_PROB = 0.10  # low, the model is rarely sure of a blinker. A higher value gives fewer requests
REVERSE_HORIZON = 2.0  # s
REVERSE_ON_PROB = 0.75
RECENT_BLINKER_TIME = 10.0  # s, no blinker request starts this soon after either blinker was on


@dataclass(frozen=True)
class Request:
  field: str  # probability list in ModelRequests, one value for each horizon in t
  event: int
  done: Callable[[car.CarState], bool]  # the driver did what the model asks
  blinker: bool  # a blinker request: quiet while a blinker is on or was on recently
  horizon: float  # s, the request uses the highest probability at the horizons up to this far ahead
  on_prob: float


def any_blinker(CS: car.CarState) -> bool:
  return CS.leftBlinker or CS.rightBlinker


REQUESTS = (
  Request('leftBlinkerProbs', EventName.modelRequestLeftBlinker, any_blinker, True, BLINKER_HORIZON, BLINKER_ON_PROB),
  Request('rightBlinkerProbs', EventName.modelRequestRightBlinker, any_blinker, True, BLINKER_HORIZON, BLINKER_ON_PROB),
  Request('reverseProbs', EventName.modelRequestReverse, lambda CS: CS.gearShifter == GearShifter.reverse, False, REVERSE_HORIZON, REVERSE_ON_PROB),
)


def request_score(t, probs, max_horizon: float) -> float:
  """Highest probability at the horizons up to max_horizon. 0 when the lists are empty or do not match."""
  if len(t) == 0 or len(t) != len(probs):
    return 0.
  score = 0.
  for horizon, prob in zip(t, probs, strict=True):
    if horizon <= max_horizon and math.isfinite(prob):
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


class ModelRequests:
  """Call update() every selfdrived cycle (DT_CTRL). It returns the events of the requests that are on."""
  def __init__(self):
    self.states = [RequestState(request.on_prob) for request in REQUESTS]
    self.scores = [0.] * len(REQUESTS)
    self.blinker_off_time = float('inf')  # s since either blinker was last on

  def update(self, requests: log.ModelDataV2.ModelRequests, updated: bool, CS: car.CarState, enabled: bool = True) -> list[int]:
    """enabled: the driver's setting for the blinker requests (param ParallaxModelRequests). Off still follows them, it only
    shows nothing. The reverse request always shows."""
    if updated:
      t = list(requests.t)
      self.scores = [request_score(t, list(getattr(requests, request.field)), request.horizon) for request in REQUESTS]
    self.blinker_off_time = 0. if any_blinker(CS) else self.blinker_off_time + DT_CTRL
    blinker_quiet = self.blinker_off_time < RECENT_BLINKER_TIME

    events = []
    for request, state, score in zip(REQUESTS, self.states, self.scores, strict=True):
      if state.update(score, request.done(CS), not (request.blinker and blinker_quiet)) and (enabled or not request.blinker):
        events.append(request.event)
    return events
