"""The car's own course: where its front points, from the GPS and the gear. navd asks for a route with it, mapsd draws the map of the model with it."""
import json
import time
from pathlib import Path

import numpy as np

from opendbc.car.structs import car
from openpilot.common.hardware import PC
from openpilot.common.hardware.hw import Paths
from openpilot.common.swaglog import cloudlog
from openpilot.common.utils import atomic_write
from openpilot.selfdrive.modeld.parallax import navinput
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.route import local_meters

GearShifter = car.CarState.GearShifter

GPS_ACCURACY_M = 20.
GEAR_S = 1.  # just after a gear change the car can still roll the other way, and the GPS speed is late
STANDS = .1  # m/s of the wheels
MAX_GAP_S = 2.  # between two updates
PARKED_M = 50.  # the course at the end of a drive is the course at the start of the next one, when the place is the same


class CarCourse:
  def __init__(self, save=False):
    self.degrees: float | None = None  # navinput.hold_course, None = it did not drive yet
    self.gear = False, -np.inf  # (reverse, since when)
    self.last = -np.inf  # the last update
    self.save = save  # one process keeps the file
    self.parked = Path(Paths.comma_home() if PC else '/data') / 'navigation' / 'parked.json'
    self.parked_course = None  # the one in the file
    self.failed = False

  def look(self, sm):
    """Called on every update. An error with the file never stops the caller."""
    try:
      source, turning = latest_gps_source(sm), sm['deviceMotion'].angularVelocityDevice
      self.turn(sm[source] if source is not None else None, sm['carState'].gearShifter == GearShifter.reverse, time.monotonic(),
                abs(sm['carState'].vEgo), np.degrees(turning.z) if turning.valid else 0.)
    except Exception:
      if not self.failed:
        cloudlog.exception("navigation: the car's course failed")
      self.failed = True

  def turn(self, gps, reverse, now, speed, yaw):
    """speed: of the wheels, m/s; yaw: deg/s to the right. The GPS gives the course while the car drives. Else (into a parking space, no good fix)
    the last course turns with the car. A parked car does not turn: its last course is there again at the next start."""
    elapsed, self.last = now - self.last, now
    if reverse != self.gear[0]:
      self.gear = reverse, now
    good = gps is not None and gps.horizontalAccuracy <= GPS_ACCURACY_M  # the first fixes of a car that stands can have a speed
    if good and gps.speed > navinput.COURSE_SPEED and now - self.gear[1] > GEAR_S:
      self.degrees = navinput.hold_course(self.degrees, gps.bearingDeg, gps.speed, reverse)
    elif self.degrees is not None and speed > STANDS and elapsed < MAX_GAP_S:
      self.degrees = float(self.degrees + yaw * elapsed) % 360
    if not good or speed > STANDS:
      return
    if self.degrees is None:
      if self.parked.exists():
        longitude, latitude, course = json.loads(self.parked.read_text())
        if np.hypot(*local_meters((longitude, latitude), (gps.longitude, gps.latitude))) < PARKED_M:
          self.degrees = self.parked_course = course
    elif self.save and self.degrees != self.parked_course:
      self.parked_course = self.degrees
      self.parked.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
      with atomic_write(str(self.parked), overwrite=True) as f:  # navd reads it too
        json.dump([gps.longitude, gps.latitude, self.degrees], f)
