import time
from collections import deque

import numpy as np

COURSE_SPEED = 1.5  # m/s, slower than this the first GPS course is noise
COURSE_UPDATE_SPEED = 3.0  # m/s, below this a known course turned with the car is better
STANDSTILL_SPEED = 0.1  # m/s, the yaw rate is noise below it
GPS_DELAY = 0.14  # seconds from the moment a fix measures to its message, against the wheel speed


def latest_gps_source(sm) -> str | None:
  """The service with the freshest usable GPS fix, or None."""
  now = time.monotonic()
  sources = [s for s in ('gpsLocation', 'gpsLocationExternal')
             if sm.valid[s] and sm[s].hasFix and 0 <= now - sm.recv_time[s] < 2]
  return max(sources, key=lambda s: sm.logMonoTime[s]) if sources else None


class DrivenDistance:
  """Meters driven since a moment, to carry a GPS fix to the present: in training the map is where the car is at the camera frame."""
  def __init__(self):
    self.history: deque[tuple[float, float]] = deque([(time.monotonic(), 0.0)], maxlen=100)

  def update(self, v_ego: float):
    last, distance = self.history[-1]
    now = time.monotonic()
    self.history.append((now, distance + max(v_ego, 0.0) * min(now - last, 0.5)))

  def at_fix(self, recv_time: float) -> float:
    times, distances = zip(*self.history, strict=True)
    return float(np.interp(recv_time - GPS_DELAY, times, distances))

  def since_fix(self, recv_time: float) -> float:
    return self.history[-1][1] - self.at_fix(recv_time)


class CarCourse:
  """Degrees from north the car points to: the GPS course while it drives, turned with the car since that fix. None until it drove."""
  def __init__(self):
    self.history: deque[tuple[float, float]] = deque([(time.monotonic(), 0.0)], maxlen=100)
    self.north: float | None = None  # the course when the car had not turned yet
    self.last_fix = 0.0

  def update(self, yaw_rate: float, v_ego: float):
    """yaw_rate: degrees per second to the right"""
    last, turned = self.history[-1]
    now = time.monotonic()
    self.history.append((now, turned + (yaw_rate * min(now - last, 0.5) if abs(v_ego) > STANDSTILL_SPEED else 0.0)))

  def fix(self, bearing: float, speed: float, recv_time: float):
    if recv_time != self.last_fix and speed > (COURSE_SPEED if self.north is None else COURSE_UPDATE_SPEED):
      times, turned = zip(*self.history, strict=True)
      self.north = bearing - float(np.interp(recv_time - GPS_DELAY, times, turned))
    self.last_fix = recv_time

  @property
  def degrees(self) -> float | None:
    return None if self.north is None else (self.north + self.history[-1][1]) % 360
