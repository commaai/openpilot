"""Read old features by past travel and time. Unit conventions are FRD, radians and seconds."""
from bisect import bisect_right
from math import atan2, cos, isfinite, sin

import numpy as np

from .indexes import CELL_SLOTS_M, CELL_SLOTS_S

TIMES = CELL_SLOTS_S
DISTANCES = CELL_SLOTS_M
LABELS = ('now', '0.5s', '1s', '1.5s', '3s', '15m', '40m', '80m')
MAX_AGE = 180.
MAX_GAP = .65


def relative(old, now, age):
  """SE(2) previous rig pose expressed in the current rig. Positive y and yaw both point right."""
  dx, dy, angle = old[0]-now[0], old[1]-now[1], old[2]-now[2]
  c, s = cos(now[2]), sin(now[2])
  return dx*c+dy*s, dy*c-dx*s, atan2(sin(angle), cos(angle)), age


class PoseBank:
  """One stream of feature references, no image allocation and no network state.

  Use step for every available source frame. It returns row ids, a mask, and
  (old forward, old right, old yaw, elapsed seconds) relative to this source.
  A masked id points back to the current row. Always use the mask.
  """
  def __init__(self, max_age=MAX_AGE, max_gap=MAX_GAP, stride=1, reuse=False):
    self.max_age = max_age
    self.max_gap = max_gap
    # slots use only frames a multiple of stride back from the source. Stride 4 = the 5 Hz frames that training has
    self.stride = stride
    # reuse: each slot takes its own frame, also when another slot already took it
    self.reuse = reuse
    self.reset()

  def reset(self):
    self.times = []
    self.stations = []
    self.decisions = []
    self.poses = []
    self.rows = []
    self.distance = np.zeros(len(LABELS), np.float32)
    self.speed = self.yaw_rate = 0.

  def step(self, index, t, speed, yaw_rate, pose=None, station=None, decision_t=None):
    """Use an absolute [x,y,yaw] if supplied, otherwise integrate right-positive yaw rate."""
    if not (index >= 0 and all(map(isfinite, (t, speed, yaw_rate)))) or speed < 0:
      raise ValueError('Invalid source row or motion')
    if decision_t is None:
      decision_t = t
    if decision_t < t or not isfinite(decision_t):
      raise ValueError('Decision clock must not precede source')
    if self.times and (t <= self.times[-1] or decision_t <= self.decisions[-1]):
      raise ValueError('Source times must increase. Reset before changing routes')
    if self.times and t-self.times[-1] > self.max_gap:
      self.reset()
    if self.times:
      dt = t-self.times[-1]
      travel = .5 * dt * (speed+self.speed)
      if station is None:
        station = self.stations[-1] + travel
      if pose is None:
        x, y, angle = self.poses[-1]
        turn = .5 * dt * (yaw_rate+self.yaw_rate)
        pose = x+travel*cos(angle+.5*turn), y+travel*sin(angle+.5*turn), angle+turn
    else:
      if station is None:
        station = 0.
      if pose is None:
        pose = (0., 0., 0.)
    if len(pose) != 3 or not all(map(isfinite, pose)) or not isfinite(station):
      raise ValueError('Non-finite position')
    if self.stations and station < self.stations[-1]:
      raise ValueError('Path distance must not decrease')
    self.speed, self.yaw_rate = speed, yaw_rate
    # Prune in blocks to keep updates cheap even for recordings at 20 Hz.
    if self.times and self.times[0] < t-self.max_age-8.:
      n = bisect_right(self.times, t-self.max_age)
      for items in (self.times, self.stations, self.poses, self.rows, self.decisions):
        del items[:n]
    self.times.append(float(t))
    self.decisions.append(float(decision_t))
    self.stations.append(float(station))
    self.poses.append(tuple(pose))
    self.rows.append(int(index))
    return self.lookup()

  def lookup(self):
    if not self.rows:
      raise ValueError('Observe a frame before querying')
    t, station, pose = self.times[-1], self.stations[-1], self.poses[-1]
    indices = np.full(len(LABELS), self.rows[-1], np.int32)
    delta = np.zeros((len(LABELS), 4), np.float32)
    valid = np.zeros(len(LABELS), bool)
    valid[0] = True
    self.distance.fill(0.)
    used = {self.rows[-1]}

    def add(slot, values, threshold, tolerance):
      # small margin: (i + 3) / 20 rounding must not push an exact step one frame further back
      pos = bisect_right(values, threshold + 1.e-6)-1
      # The next older usable observation is legal only inside the tolerance.
      while pos >= 0 and ((not self.reuse and self.rows[pos] in used) or (self.rows[-1] - self.rows[pos]) % self.stride):
        pos -= 1
      if pos < 0 or threshold-values[pos] > tolerance or t-self.times[pos] > self.max_age:
        return
      row = self.rows[pos]
      used.add(row)
      indices[slot] = row
      self.distance[slot] = station-self.stations[pos]
      delta[slot] = relative(self.poses[pos], pose, t-self.times[pos])
      valid[slot] = True

    for slot, age in enumerate(TIMES, 1):
      add(slot, self.decisions, self.decisions[-1]-age, .62)
    for slot, length in enumerate(DISTANCES, 1+len(TIMES)):
      add(slot, self.stations, station-length, 8.)
    return indices, valid, delta
