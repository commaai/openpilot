"""Tells when the car will not follow the asked path, for Tesla, where the car's code limits the wheel angle by lateral accel.

At the limit the model often asks for only a little more than the car gives, so the size of the gap says little. A car that sits
at the limit and still follows its path needs no alert. So this has two steps:
- Primed: the car is at a lateral accel limit, and the model asks for more than the car sends to the wheel. This is silent.
- Alert: while primed, the request goes up by MORE_ACCEL, and the car will be MISS_DIST off the asked path in LOOK_AHEAD.
The lateral jerk and wheel speed limits do not count: they only delay the start of a turn, and the car catches up.

It also tells when the wheel does not follow the angle that was sent (weak or stuck steering that the car does not report)."""
import math
from collections import deque

from opendbc.car.lateral import MAX_LATERAL_ACCEL
from opendbc.car.tesla.carcontroller import get_safety_CP
from opendbc.car.vehicle_model import VehicleModel
from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.lib.drive_helpers import MAX_LATERAL_ACCEL_NO_ROLL

LOOK_AHEAD = 1.0  # s
MISS_DIST = 0.2  # m, sideways distance to the asked path after LOOK_AHEAD
MORE_ACCEL = 0.15  # m/s^2, how far the request goes up from its lowest value since the car is at the limit
MIN_LOST_ACCEL = 0.05  # m/s^2, less than this between the request and the wheel command is noise
FORGET_TIME = 1.0  # s, the model sees where the car is and corrects for older misses itself
RESET_TIME = 0.3  # s, away from the limit for this long starts over
MIN_ACCEL = 1.0  # m/s^2
MIN_SPEED = 5.0  # m/s

WHEEL_DELAY = 0.4  # s, a wheel that follows is inside the range of the angles sent in this time
WHEEL_GAP = 2.0  # deg, how far outside that range
WHEEL_GAP_TIME = 0.5  # s


class SteerLimit:
  def __init__(self):
    self.VM = VehicleModel(get_safety_CP())  # the car's code limits every Tesla with this one
    self.angles_sent: deque[float] = deque(maxlen=round(WHEEL_DELAY / DT_CTRL) + 1)
    self.wheel_gap_time = 0.0
    self.reset_limit()

  def reset_limit(self):
    self.lost_speed = 0.0  # m/s, sideways speed the car is short of
    self.lowest_accel = math.inf
    self.away_time = 0.0

  def update(self, active: bool, CS, roll: float, model_curvature: float, desired_curvature: float, angle: float, angle_sent: float) -> bool:
    """model_curvature goes through the limits in controlsd (desired_curvature, angle) and in the car's code (angle_sent)"""
    if not active or CS.steeringPressed or CS.vEgo < MIN_SPEED:
      self.angles_sent.clear()
      self.wheel_gap_time = 0.0
      self.reset_limit()
      return False

    wheel_lost = self.update_wheel(CS.steeringAngleDeg, angle_sent)
    runs_wide = self.update_limit(CS, roll, model_curvature, desired_curvature, angle, angle_sent)
    return wheel_lost or runs_wide

  def update_wheel(self, wheel_angle: float, angle_sent: float) -> bool:
    self.angles_sent.append(angle_sent)
    gap = max(wheel_angle - max(self.angles_sent), min(self.angles_sent) - wheel_angle)
    self.wheel_gap_time = self.wheel_gap_time + DT_CTRL if gap > WHEEL_GAP else 0.0
    return self.wheel_gap_time > WHEEL_GAP_TIME

  def update_limit(self, CS, roll: float, model_curvature: float, desired_curvature: float, angle: float, angle_sent: float) -> bool:
    # lateral accel toward the side the model asks for. curvature is right positive, steering angles are left positive
    side = math.copysign(1.0, model_curvature)
    asked = side * model_curvature * CS.vEgo ** 2
    lost_controls = asked - side * desired_curvature * CS.vEgo ** 2
    lost_car = -side * self.VM.calc_curvature(math.radians(angle - angle_sent), CS.vEgo, 0.0) * CS.vEgo ** 2
    lost = max(lost_controls, 0.0) + max(lost_car, 0.0)

    at_controls_limit = asked > MAX_LATERAL_ACCEL_NO_ROLL + side * roll * ACCELERATION_DUE_TO_GRAVITY
    sent_accel = self.VM.calc_curvature(math.radians(angle_sent), CS.vEgoRaw, 0.0) * CS.vEgoRaw ** 2
    at_car_limit = abs(sent_accel) > 0.99 * MAX_LATERAL_ACCEL
    primed = (at_controls_limit or at_car_limit) and lost > MIN_LOST_ACCEL and asked > MIN_ACCEL

    self.lost_speed *= 1.0 - DT_CTRL / FORGET_TIME
    if not primed:
      self.away_time += DT_CTRL
      if self.away_time > RESET_TIME:
        self.reset_limit()
      return False

    self.away_time = 0.0
    self.lost_speed += lost * DT_CTRL
    self.lowest_accel = min(self.lowest_accel, asked)
    miss_dist = self.lost_speed * LOOK_AHEAD + lost * LOOK_AHEAD ** 2 / 2
    return miss_dist > MISS_DIST and asked - self.lowest_accel > MORE_ACCEL
