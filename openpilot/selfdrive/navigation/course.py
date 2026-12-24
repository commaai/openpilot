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
from openpilot.selfdrive.modeld.parallax import mapinput
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.route import local_meters

GearShifter = car.CarState.GearShifter

GPS_ACCURACY_M = mapinput.COURSE_ACCURACY_M
GEAR_S = 1.  # just after a gear change the car can still roll the other way, and the GPS speed is late
MAX_GAP_S = 2.  # between two updates
PARKED_M = 50.  # the course at the end of a drive is the course at the start of the next one, when the place is the same


class CarCourse:
  """turns: the held course turns with the car, and a fix that is not good gives no course. False: the rule before that, for a head whose maps were drawn
  with it in training (model_map.py)"""
  def __init__(self, save=False, turns=True):
    self.turns = turns
    self.degrees: float | None = None  # mapinput.hold_course, None = it did not drive yet
    self.gear = False, -np.inf  # (reverse, since when)
    self.last = -np.inf  # the last update
    self.turned = 0.  # degrees to the right since the start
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
    drives = speed > mapinput.STANDS
    turned = float(yaw * elapsed) if self.turns and drives and elapsed < MAX_GAP_S else 0.
    self.turned += turned
    bearing, gps_speed, accuracy = (gps.bearingDeg, gps.speed, gps.horizontalAccuracy) if gps is not None else (0., 0., np.inf)
    if now - self.gear[1] <= GEAR_S:
      gps_speed = 0.
    self.degrees = mapinput.hold_course(self.degrees, bearing, gps_speed, reverse, accuracy if self.turns else 0., turned)
    if accuracy > GPS_ACCURACY_M or (drives if self.turns else gps.speed > mapinput.COURSE_SPEED):
      return
    if self.degrees is None:
      if self.parked.exists():
        longitude, latitude, course = json.loads(self.parked.read_text())
        if np.hypot(*local_meters((longitude, latitude), (gps.longitude, gps.latitude))) < PARKED_M:
          self.parked_course, self.degrees = course, (course + self.turned) % 360  # it can creep before the first good fix
    elif self.save and self.degrees != self.parked_course:
      self.parked_course = self.degrees
      self.parked.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
      with atomic_write(str(self.parked), overwrite=True) as f:  # navd reads it too
        json.dump([gps.longitude, gps.latitude, self.degrees], f)
