import math
from itertools import product

from opendbc.car.lateral import apply_steer_angle_limits_vm
from opendbc.car.structs import car
from opendbc.car.tesla.interface import CarInterface
from opendbc.car.tesla.values import CAR, CarControllerParams
from opendbc.car.vehicle_model import VehicleModel
from openpilot.cereal import log
from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.lib.drive_helpers import MAX_LATERAL_ACCEL_NO_ROLL, clip_curvature
from openpilot.selfdrive.selfdrived.alertmanager import AlertManager
from openpilot.selfdrive.selfdrived.events import ET, Events
from openpilot.selfdrive.selfdrived.steer_limit import WHEEL_GAP, WHEEL_GAP_TIME, SteerLimit

CP = CarInterface.get_non_essential_params(CAR.TESLA_MODEL_Y)
MPH = 0.44704
SPEEDS_AND_SIDES = list(product([15, 30, 52, 70], [-1, 1]))
WHEEL_LATE = 0.2  # s, the wheel is this far behind its command


def bend(asked, mph, side=1, roll=0., hand=False, learned_ratio=1., weak_from=math.inf, weak_by=0.):
  """Drive a list of requested lateral accels, one for each cycle, through the limits of controlsd and the car's code.
  From weak_from (s) on, the wheel stops weak_by (deg) short of its command. Returns the times of the alert and the wheel angles that were sent."""
  VM = VehicleModel(CP)  # the car's code uses this one
  learned_VM = VehicleModel(CP)
  learned_VM.update_params(1., CP.steerRatio * learned_ratio)
  steer_limit = SteerLimit()
  v = mph * MPH
  CS = car.CarState.new_message(vEgo=v, vEgoRaw=v, steeringPressed=hand)
  curvature, sent, alerts, angles = 0., 0., [], []
  for i, accel in enumerate(asked):
    model_curvature = side * accel / v ** 2
    curvature, _ = clip_curvature(v, curvature, model_curvature, side * roll)
    angle = math.degrees(learned_VM.get_steer_from_curvature(-curvature, v, side * roll))
    if i % CarControllerParams.STEER_STEP == 0:
      sent = apply_steer_angle_limits_vm(angle, sent, v, angle, True, CarControllerParams, VM)
    angles.append(sent)
    CS.steeringAngleDeg = angles[max(i - round(WHEEL_LATE / DT_CTRL), 0)]
    if i * DT_CTRL >= weak_from:
      CS.steeringAngleDeg -= math.copysign(weak_by, CS.steeringAngleDeg)
    if steer_limit.update(True, CS, side * roll, model_curvature, curvature, angle, sent):
      alerts.append(i * DT_CTRL)
  return alerts, angles


def ramp(start, end, seconds):
  n = round(seconds / DT_CTRL)
  return [start + (end - start) * i / n for i in range(n)]


def test_holds_the_bend_at_the_limit():
  # a little over the limit, but the request stays where it is: the car follows its path
  for mph, side in SPEEDS_AND_SIDES:
    alerts, _ = bend(ramp(0., 3.1, 3.) + [3.1] * 500, mph, side)
    assert not alerts, (mph, side)


def test_wants_more_at_the_limit():
  # the same bend, then the model asks for more because the car runs wide. The request goes up for 1 s
  before = ramp(0., 3.1, 3.) + [3.1] * 300
  start = len(before) * DT_CTRL
  for mph, side in SPEEDS_AND_SIDES:
    alerts, angles = bend(before + ramp(3.1, 3.6, 1.) + [3.6] * 100, mph, side)
    assert alerts and start < alerts[0] < start + 0.7, (mph, side)
    assert max(map(abs, angles)) - abs(angles[len(before) - 1]) < 0.1, (mph, side)  # the wheel did not follow


def test_below_the_limit():
  # the start of a sharp turn and a fast change of direction: slow wheel, but no steering limit
  for mph, side in SPEEDS_AND_SIDES:
    alerts, _ = bend([0.] * 50 + [2.5] * 200 + [-2.5] * 200 + [0.] * 100, mph, side)
    assert not alerts, (mph, side)


def test_driver_steers():
  for mph, side in SPEEDS_AND_SIDES:
    alerts, _ = bend(ramp(0., 4.5, 3.) + [4.5] * 100, mph, side, hand=True, weak_from=1., weak_by=5.)
    assert not alerts, (mph, side)


def test_only_the_car_limit():
  # the learned steering ratio needs more wheel angle than the car's code allows, and the bank gives controlsd more room:
  # controlsd does not limit the request, only the wheel command is cut
  roll = 0.05
  asked = ramp(0., 3.4, 4.)
  assert max(asked) < MAX_LATERAL_ACCEL_NO_ROLL + roll * ACCELERATION_DUE_TO_GRAVITY
  alerts, angles = bend(asked, 52, roll=roll, learned_ratio=1.4)
  assert alerts
  assert abs(angles[-1] - angles[-20]) < 1e-3
  assert not bend(asked, 52, roll=roll)[0]


def test_wheel_does_not_follow():
  # weak steering in a bend far below the limit, nothing is cut
  asked = ramp(0., 1.5, 2.) + [1.5] * 400
  for mph, side in SPEEDS_AND_SIDES:
    alerts, _ = bend(asked, mph, side, weak_from=4., weak_by=WHEEL_GAP + 0.5)
    assert alerts and abs(alerts[0] - (4. + WHEEL_GAP_TIME)) < 0.05, (mph, side)
    assert not bend(asked, mph, side, weak_from=4., weak_by=WHEEL_GAP - 0.5)[0], (mph, side)
  # for a moment only, as on a rut
  assert not bend(asked[:400 + round(WHEEL_GAP_TIME / DT_CTRL) - 5], 30, weak_from=4., weak_by=10.)[0]


def test_shown_while_the_driver_presses_gas():
  EventName = log.OnroadEvent.EventName
  events, AM = Events(), AlertManager()
  events.add(EventName.gasPressedOverride)
  events.add(EventName.steerSaturated)
  AM.add_many(0, events.create_alerts([ET.OVERRIDE_LONGITUDINAL, ET.WARNING], [CP, car.CarState.new_message(), None, False, 0, None]))
  AM.process_alerts(0, set())
  assert AM.current_alert.alert_type.startswith("steerSaturated")
