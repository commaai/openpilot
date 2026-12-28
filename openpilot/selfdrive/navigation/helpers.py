import time
from collections import deque

import numpy as np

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
