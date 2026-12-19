"""Time one driver-signaled turn or keep from completed model predictions."""
from collections import deque
from math import isfinite
from pathlib import Path

import numpy as np

from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants as MC
from openpilot.tools.longitudinal_maneuvers.revanced.live import MAX_FRAME_GAP_NS

Desire = log.Desire
WINDOW = round(2. / DT_MDL)
BINS = ((0, 6), (6, 20), (20, WINDOW))
LANE_HISTORY = round(4. / DT_MDL)
PULSE_MEMORY = 132  # Frames in the model's desire queue.
CONFIRM = 4
LANE_THRESHOLD = .2
VISUAL_THRESHOLD = .35
APPROACH_HISTORY = round(.5 / DT_MDL)
APPROACH_MIN_SIGNAL = round(.8 / DT_MDL)
APPROACH_MAX_SPEED = 8.  # m/s
APPROACH_SUPPORT = .75
OPPOSITE_SUPPORT = .05
TURN_SPEED_MAX = 20 * CV.MPH_TO_MS  # a blinker never selects a turn above this speed
WEIGHTS = Path(__file__).with_name('blinker.npz')


def timing_features(prediction, speed, side):
  """Mirror by requested direction. Last two seconds end at the previous completed model frame."""
  paired = np.concatenate([prediction[..., side:7:2], prediction[..., 3-side:7:2]], axis=-1)
  pooled = np.concatenate([paired[..., :2, :], paired[..., 2:, :].mean(axis=-2, keepdims=True)], axis=-2)
  pooled = pooled.reshape(*pooled.shape[:-2], -1)
  history = [np.log1p(50 * pooled[..., WINDOW-end:WINDOW-start, :].mean(axis=-2)) for start, end in BINS]
  recent, early = speed[..., -6:].mean(axis=-1), speed[..., :10].mean(axis=-1)
  motion = np.stack([recent, recent-early, np.minimum(recent, 3.), np.minimum(recent, 13.)], axis=-1)
  return np.concatenate([motion, *history], axis=-1)


class BlinkerTiming:
  """Select a single pulse using a live directional blinker. Never initiate a lane change."""

  def __init__(self, big=False):
    with np.load(WEIGHTS, allow_pickle=False) as params:
      self.weights = params['weights']
      self.approach_weights = params['approach'] if big else None
    self.predictions = deque(maxlen=WINDOW)
    self.speed = deque(maxlen=WINDOW)
    self.lane_evidence = deque(maxlen=LANE_HISTORY)
    self.approach_evidence = deque(maxlen=PULSE_MEMORY)
    self.last_frame = None
    self.last_eof = None
    self.cooldown = 0
    self.side = 0
    self.fired = False
    self.pending = Desire.none
    self.count = 0
    self.held = 0

  def observe(self, model, speed, valid):
    """Record the current output after inference. It can first affect the following tick."""
    if valid and isfinite(speed):
      pred = np.asarray(model.meta.desirePrediction, dtype=np.float32)
      if pred.size == MC.DESIRE_PRED_LEN * MC.DESIRE_LEN and np.isfinite(pred).all():
        pred = pred.reshape(MC.DESIRE_PRED_LEN, MC.DESIRE_LEN)
        self.predictions.append(pred)
        self.speed.append(speed)
        self.lane_evidence.append(pred[:2, Desire.laneChangeLeft:Desire.laneChangeRight+1].max(axis=0))
        if self.approach_weights is not None:
          self.approach_evidence.append(pred[:2, Desire.laneChangeLeft:Desire.keepRight+1].max(axis=0))
        self.last_frame, self.last_eof = model.frameId, model.timestampEof
        return
    self.last_frame = None

  def candidate(self, side, speed, features):
    logits = self.weights[:, :-1] @ features + self.weights[:, -1]
    turn, keep = 1. / (1. + np.exp(-np.clip(logits, -40., 40.)))
    # Positive windows are oversampled in training. These scores are not probabilities.
    if turn >= .75 and turn > keep + .05 and self.speed[-1] <= TURN_SPEED_MAX:
      # Don't spend the single pulse while still slowing into a stop.
      if speed[-5:].mean() < speed[-15:-10].mean() - .1:
        return Desire.none
      command = Desire.turnLeft if side == 1 else Desire.turnRight
    elif keep >= .55 and keep > turn + .05:
      command = Desire.keepLeft if side == 1 else Desire.keepRight
    else:
      return Desire.none

    # Require the same class and direction in the near-term visual prediction.
    visual = self.predictions[-1][0]
    if visual[command] <= VISUAL_THRESHOLD or any(visual[i] >= visual[command] for i in range(Desire.turnLeft, Desire.keepRight+1) if i != command):
      return Desire.none
    return command

  def approach(self, side, current_speed, speed, predictions, features):
    # Only supplement a silent frame. The original turn and keep classifier runs first.
    if current_speed >= APPROACH_MAX_SPEED or self.held < APPROACH_MIN_SIGNAL - CONFIRM + 1:
      return Desire.none
    evidence = np.asarray(self.approach_evidence)
    if evidence[:, side-1].max() >= LANE_THRESHOLD or evidence[-LANE_HISTORY:, side+1].max() >= VISUAL_THRESHOLD:
      return Desire.none

    history = predictions[-APPROACH_HISTORY:, :2].mean(axis=0)
    support = history.mean(axis=0)
    if history[0, side] <= APPROACH_SUPPORT or support[3-side] >= OPPOSITE_SUPPORT:
      return Desire.none
    change = speed[-5:].mean() - speed[-15:-10].mean()
    if current_speed >= 3. and change >= -.65 and support[side] <= .5:
      return Desire.none
    if change <= -.15 and current_speed + 5. * change <= 1.5:
      return Desire.none
    if speed[-1] > TURN_SPEED_MAX and change >= -.2:
      return Desire.none

    # Path-trained turn score competes with the keep score, but never issues a keep.
    logits = self.approach_weights[:, :-1] @ features + self.approach_weights[:, -1]
    turn, keep = 1. / (1. + np.exp(-np.clip(logits, -40., 40.)))
    visual = predictions[-1, :2].max(axis=0)
    if turn < .75 or turn <= keep + .05 or visual[side] <= .15:
      return Desire.none
    if any(visual[i] >= visual[side] for i in range(Desire.turnLeft, Desire.keepRight+1) if i != side):
      return Desire.none
    return Desire.turnLeft if side == 1 else Desire.turnRight

  def select(self, car, desire, active, frame, eof):
    continuous = self.last_frame is not None and frame == self.last_frame + 1 and 0 < eof - self.last_eof < MAX_FRAME_GAP_NS
    if not continuous:
      self.predictions.clear()
      self.speed.clear()
      self.lane_evidence.clear()
      self.approach_evidence.clear()
      self.count = 0

    side = int(car.leftBlinker) + 2 * int(car.rightBlinker)
    self.cooldown = max(0, self.cooldown - 1)
    if side != self.side:
      self.side, self.held, self.count = side, 0, 0
      self.fired = False
    else:
      self.held += 1

    # Never reinterpret a lane-change nudge as a request to turn at the next junction.
    if desire != Desire.none or (side in (1, 2) and car.steeringPressed and car.vEgo >= TURN_SPEED_MAX):
      self.cooldown = PULSE_MEMORY
    if not active or not car.canValid or not continuous or not isfinite(car.vEgo) or desire != Desire.none:
      self.fired = True
    blocked = car.leftBlindspot if side == 1 else car.rightBlindspot
    allowed = (side in (1, 2) and not self.fired and not self.cooldown and not blocked and not car.steeringPressed
               and not car.standstill and car.vEgo > .5 and len(self.lane_evidence) == LANE_HISTORY
               and np.max(np.asarray(self.lane_evidence)[:, side-1]) < LANE_THRESHOLD)
    candidate = Desire.none
    if allowed:
      speed = np.asarray(self.speed, dtype=np.float32)
      predictions = np.asarray(self.predictions)
      features = timing_features(predictions, speed, side)
      candidate = self.candidate(side, speed, features)
      if candidate == Desire.none and self.approach_weights is not None:
        candidate = self.approach(side, car.vEgo, speed, predictions, features)
    if candidate in (Desire.turnLeft, Desire.turnRight) and car.vEgo > TURN_SPEED_MAX:
      candidate = Desire.none
    self.count = self.count + 1 if candidate == self.pending else 1
    self.pending = candidate
    if candidate != Desire.none and self.count >= CONFIRM and self.held >= CONFIRM:
      self.fired = True
      self.cooldown = PULSE_MEMORY
      return candidate
    return desire
