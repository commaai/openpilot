"""Read old features by past travel and time. Unit conventions are FRD, radians and seconds."""
from bisect import bisect_right
from math import atan2, cos, isfinite, sin
from operator import itemgetter

import numpy as np

from .indexes import CELL_SLOTS_M, CELL_SLOTS_S

TIMES = CELL_SLOTS_S
DISTANCES = CELL_SLOTS_M
LABELS = ('now', '0.5s', '1s', '1.5s', '3s', '15m', '40m', '80m')
MAX_AGE = 180.
MAX_GAP = .65
MARGIN = 1.e-6   # small margin: (i + 3) / 20 rounding must not push an exact step one frame further back


def relative(old, now, age):
  """SE(2) previous rig pose expressed in the current rig. Positive y and yaw both point right."""
  dx, dy, angle = old[0]-now[0], old[1]-now[1], old[2]-now[2]
  c, s = cos(now[2]), sin(now[2])
  return dx*c+dy*s, dy*c-dx*s, atan2(sin(angle), cos(angle)), age


class Places:
  """Finds the newest entry at or behind a place on the driven path. The car also drives backwards (a negative speed takes the metres
  back), so the stations do not only rise. An entry with a newer one at the same place or further back can never be the answer
  and is dropped: what stays rises in both numbers and is searched by halving."""
  def __init__(self):
    self.items = []   # (station, entry number)

  def add(self, station, number):
    while self.items and self.items[-1][0] >= station:
      self.items.pop()
    self.items.append((station, number))

  def newest(self, station):
    """the entry number, or -1"""
    k = bisect_right(self.items, station, key=itemgetter(0)) - 1
    return self.items[k][1] if k >= 0 else -1

  def prune(self, oldest):
    """forget the entries with a number below oldest"""
    del self.items[:bisect_right(self.items, oldest - 1, key=itemgetter(1))]


class PoseBank:
  """One stream of feature references, no image allocation and no network state.

  Use step for every available source frame. It returns row ids, a mask, and
  (old forward, old right, old yaw, elapsed seconds) relative to this source.
  A masked id points back to the current row. Always use the mask.
  """
  def __init__(self, max_age=MAX_AGE, max_gap=MAX_GAP, stride=1, reuse=False, keep=(np.inf, np.inf)):
    self.max_age = max_age
    self.keep = keep   # (s, m): a row that is older and further behind than both is no slot's any more
    self.max_gap = max_gap
    # slots use only frames a multiple of stride back from the source. Stride 4 = the 5 Hz frames that training has
    self.stride = stride
    # reuse: each slot takes its own frame, also when another slot already took it
    self.reuse = reuse
    self.reset()

  def reset(self):
    self.times = []
    self.stations = []
    self.places, self.pruned = Places(), 0   # entry number = position in the lists + the number of entries pruned
    self.first = 0   # position of the oldest row that a slot can still take
    self.decisions = []
    self.poses = []
    self.rows = []
    self.distance = np.zeros(len(LABELS), np.float32)
    self.speed = self.yaw_rate = 0.

  def step(self, index, t, speed, yaw_rate, pose=None, station=None, decision_t=None):
    """Use an absolute [x,y,yaw] if supplied, otherwise integrate right-positive yaw rate. A negative speed is reverse: the car
    goes back along its path, so a distance slot reads the picture taken that far behind the place where the car is now."""
    if not (index >= 0 and all(map(isfinite, (t, speed, yaw_rate)))):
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
    self.speed, self.yaw_rate = speed, yaw_rate
    # Prune in blocks to keep updates cheap even for recordings at 20 Hz.
    if self.times and self.times[0] < t-self.max_age-8.:
      n = bisect_right(self.times, t-self.max_age)
      for items in (self.times, self.stations, self.poses, self.rows, self.decisions):
        del items[:n]
      self.pruned += n
      self.first = max(0, self.first - n)
      self.places.prune(self.pruned)
    self.times.append(float(t))
    self.decisions.append(float(decision_t))
    self.stations.append(float(station))
    self.places.add(self.stations[-1], self.pruned + len(self.stations) - 1)
    self.poses.append(tuple(pose))
    self.rows.append(int(index))
    while t-self.times[self.first] > self.max_age or (t-self.times[self.first] > self.keep[0] and station-self.stations[self.first] > self.keep[1]):
      self.first += 1
    return self.lookup()

  @property
  def oldest(self):
    """the row id of the oldest row that a slot can still take"""
    return self.rows[self.first]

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

    def add(slot, pos, values, threshold, tolerance):
      # The next older usable observation is legal only inside the tolerance.
      while pos >= 0 and ((not self.reuse and self.rows[pos] in used) or (self.rows[-1] - self.rows[pos]) % self.stride
                          or values[pos] > threshold + MARGIN):
        pos -= 1
      if pos < self.first or threshold-values[pos] > tolerance:
        return
      row = self.rows[pos]
      used.add(row)
      indices[slot] = row
      self.distance[slot] = station-self.stations[pos]
      delta[slot] = relative(self.poses[pos], pose, t-self.times[pos])
      valid[slot] = True

    for slot, age in enumerate(TIMES, 1):
      threshold = self.decisions[-1]-age
      add(slot, bisect_right(self.decisions, threshold + MARGIN)-1, self.decisions, threshold, .62)
    for slot, length in enumerate(DISTANCES, 1+len(TIMES)):
      add(slot, self.places.newest(station-length + MARGIN)-self.pruned, self.stations, station-length, 8.)
    return indices, valid, delta
