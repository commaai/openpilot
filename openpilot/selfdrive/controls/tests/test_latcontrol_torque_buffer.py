from openpilot.common.test import OpenpilotTestCase
from openpilot.common.parameterized import parameterized

from openpilot.cereal import log
from opendbc.car.structs import car
from opendbc.car.car_helpers import interfaces
from opendbc.car.toyota.values import CAR as TOYOTA
from opendbc.car.vehicle_model import VehicleModel
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.lib.latcontrol_torque import LatControlTorque, LAT_ACCEL_REQUEST_BUFFER_SECONDS

def get_controller(car_name):
  CarInterface = interfaces[car_name]
  CP = CarInterface.get_non_essential_params(car_name)
  CI = CarInterface(CP)
  VM = VehicleModel(CP)
  controller = LatControlTorque(CP.as_reader(), CI, DT_CTRL)
  return controller, VM

class TestLatControlTorqueBuffer(OpenpilotTestCase):

  @parameterized.expand([(TOYOTA.TOYOTA_COROLLA_TSS2,)])
  def test_request_buffer_consistency(self, car_name):
    buffer_steps = int(LAT_ACCEL_REQUEST_BUFFER_SECONDS / DT_CTRL)
    controller, VM = get_controller(car_name)

    CS = car.CarState.new_message()
    CS.vEgo = 30
    CS.steeringPressed = False
    params = log.VehicleParameters.new_message()

    for _ in range(buffer_steps):
      controller.update(True, CS, VM, params, False, 0.001, False, 0.2)
    assert all(val != 0 for val in controller.lat_accel_request_buffer)

    for _ in range(buffer_steps):
      controller.update(False, CS, VM, params, False, 0.0, False, 0.2)
    assert all(val == 0 for val in controller.lat_accel_request_buffer)


  @parameterized.expand([(TOYOTA.TOYOTA_COROLLA_TSS2,)])
  def test_high_delay_scales_jerk_lookahead_while_preserving_nominal(self, car_name):
    ctrl_nom, vm = get_controller(car_name)
    ctrl_hi, _ = get_controller(car_name)
    cs = car.CarState.new_message()
    cs.vEgo = 25.0
    cs.steeringPressed = False
    params = log.VehicleParameters.new_message()

    # Feed zeros, then ramp curvature for 30 ticks: at lat_delay=0.55 s (delay_frames=56),
    # fixed 0.19 s lookahead (idx=-37) would still read 0.0, whereas scaled 0.30 s (idx=-26) sees the ramp.
    for _ in range(80):
      ctrl_nom.update(True, cs, vm, params, False, 0.0, False, 0.25)
      ctrl_hi.update(True, cs, vm, params, False, 0.0, False, 0.55)
    for step in range(30):
      curv = 0.002 * (step + 1) / 30.0
      _, _, log_nom = ctrl_nom.update(True, cs, vm, params, False, curv, False, 0.25)
      _, _, log_hi = ctrl_hi.update(True, cs, vm, params, False, curv, False, 0.55)
    assert log_nom.desiredLateralJerk > 0.0
    assert log_hi.desiredLateralJerk > 0.0
