from collections import deque
from openpilot.common.test import OpenpilotTestCase
from openpilot.common.parameterized import parameterized

from openpilot.cereal import log
from opendbc.car.structs import car
from opendbc.car.car_helpers import interfaces
from opendbc.car.honda.values import CAR as HONDA
from opendbc.car.toyota.values import CAR as TOYOTA
from opendbc.car.nissan.values import CAR as NISSAN
from opendbc.car.gm.values import CAR as GM
from opendbc.car.volkswagen.values import CAR as VOLKSWAGEN
from opendbc.car.vehicle_model import VehicleModel
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.controlsd import Controls
from openpilot.selfdrive.controls.lib.latcontrol_pid import LatControlPID
from openpilot.selfdrive.controls.lib.latcontrol_torque import (
  LatControlTorque, FF_GAIN_MIN, FF_GAIN_MAX, FF_GAIN_MIN_LAT_ACCEL,
)
from openpilot.selfdrive.controls.lib.latcontrol_angle import LatControlAngle
from openpilot.selfdrive.controls.lib.latcontrol_curvature import LatControlCurvature
from openpilot.selfdrive.controls.lib.longcontrol import LongControl


class TestLatControl(OpenpilotTestCase):

  @parameterized.expand([(HONDA.HONDA_CIVIC, LatControlPID), (TOYOTA.TOYOTA_RAV4, LatControlTorque),
                         (NISSAN.NISSAN_LEAF, LatControlAngle), (GM.CHEVROLET_BOLT_EUV, LatControlTorque),
                         (VOLKSWAGEN.VOLKSWAGEN_ID4_MK2, LatControlCurvature)])
  def test_saturation(self, car_name, controller):
    CarInterface = interfaces[car_name]
    CP = CarInterface.get_non_essential_params(car_name)
    CI = CarInterface(CP)
    VM = VehicleModel(CP)

    controller = controller(CP.as_reader(), CI, DT_CTRL)

    CS = car.CarState.new_message()
    CS.vEgo = 30
    CS.steeringPressed = False

    params = log.VehicleParameters.new_message()

    # Saturate for curvature limited and controller limited
    for _ in range(1000):
      _, _, lac_log = controller.update(True, CS, VM, params, False, 0, True, 0.2)
    assert lac_log.saturated

    for _ in range(1000):
      _, _, lac_log = controller.update(True, CS, VM, params, False, 0, False, 0.2)
    assert not lac_log.saturated

    for _ in range(1000):
      _, _, lac_log = controller.update(True, CS, VM, params, False, 1, False, 0.2)
    assert lac_log.saturated

  def test_integrator_unwinds_while_safety_limited(self):
    CarInterface = interfaces[TOYOTA.TOYOTA_RAV4]
    CP = CarInterface.get_non_essential_params(TOYOTA.TOYOTA_RAV4)
    CI = CarInterface(CP)
    VM = VehicleModel(CP)
    controller = LatControlTorque(CP.as_reader(), CI, DT_CTRL)

    CS = car.CarState.new_message()
    CS.vEgo = 25.0
    params = log.VehicleParameters.new_message()

    # Unsaturated positive error (0 < measurement < setpoint) winds up +i
    desired_curv = 0.8 / (CS.vEgo ** 2)
    CS.steeringAngleDeg = -2.0
    for _ in range(200):
      controller.update(True, CS, VM, params, False, desired_curv, False, 0.2)
    i_before = controller.pid.i
    assert i_before > 0.05

    # Negative error (car turning harder than setpoint) with steer_limited_by_safety=True -> should unwind toward 0
    CS.steeringAngleDeg = -10.0
    controller.update(True, CS, VM, params, True, desired_curv, False, 0.2)
    assert controller.pid.i < i_before

    # Once i reaches 0 or has same sign as error, safety limit must freeze further windup
    controller.pid.i = -0.1
    controller.update(True, CS, VM, params, True, desired_curv, False, 0.2)
    assert controller.pid.i == -0.1

    # Driver steeringPressed must freeze even when unwinding
    controller.pid.i = 0.2
    CS.steeringPressed = True
    controller.update(True, CS, VM, params, False, desired_curv, False, 0.2)
    assert controller.pid.i == 0.2

  def test_ff_gain_adaptation(self):
    CarInterface = interfaces[TOYOTA.TOYOTA_RAV4]
    CP = CarInterface.get_non_essential_params(TOYOTA.TOYOTA_RAV4)
    CI = CarInterface(CP)
    VM = VehicleModel(CP)
    controller = LatControlTorque(CP.as_reader(), CI, DT_CTRL)

    CS = car.CarState.new_message()
    CS.vEgo = 25.0
    params = log.VehicleParameters.new_message()
    desired_curv = 1.5 / (CS.vEgo ** 2)

    # Warm request buffer so setpoint == 1.5 m/s^2
    for _ in range(30):
      controller.update(True, CS, VM, params, True, desired_curv, False, 0.2)
    assert controller.ff_gain == 1.0  # frozen while steer_limited_by_safety=True

    # Car oversteers (measured lat_accel > setpoint -> error < 0 while setpoint > 0) -> ff_gain decreases
    CS.steeringAngleDeg = -12.0
    for _ in range(200):
      controller.update(True, CS, VM, params, False, desired_curv, False, 0.2)
    assert FF_GAIN_MIN <= controller.ff_gain < 0.9

    # Freezes on steeringPressed, low speed, small lat accel, and output saturation
    g = controller.ff_gain
    CS.steeringPressed = True
    controller.update(True, CS, VM, params, False, desired_curv, False, 0.2)
    assert controller.ff_gain == g
    CS.steeringPressed = False
    CS.vEgo = 3.0
    controller.update(True, CS, VM, params, False, desired_curv, False, 0.2)
    assert controller.ff_gain == g
    CS.vEgo = 25.0
    small_curv = (0.5 * FF_GAIN_MIN_LAT_ACCEL) / (CS.vEgo ** 2)
    for _ in range(30):
      controller.update(True, CS, VM, params, True, small_curv, False, 0.2)
    controller.update(True, CS, VM, params, False, small_curv, False, 0.2)
    assert controller.ff_gain == g

    # Saturated output freezes ff_gain
    CS.steeringAngleDeg = 0.0
    big_curv = 3.0 / (CS.vEgo ** 2)
    for _ in range(30):
      controller.update(True, CS, VM, params, True, big_curv, False, 0.2)
    controller.update(True, CS, VM, params, False, big_curv, False, 0.2)
    assert controller.ff_gain == g

    # Car understeers without saturating (0 < measurement < setpoint) -> ff_gain increases
    under_curv = 0.8 / (CS.vEgo ** 2)
    CS.steeringAngleDeg = -2.0
    for _ in range(30):
      controller.update(True, CS, VM, params, True, under_curv, False, 0.2)
    for _ in range(500):
      controller.update(True, CS, VM, params, False, under_curv, False, 0.2)
    assert g < controller.ff_gain <= FF_GAIN_MAX

    # Rescales toward 1.0 when torqued updates latAccelFactor, without undoing cached torqued params at ff_gain=1.0
    old_fac = controller.torque_params.latAccelFactor
    controller.ff_gain = 1.0
    controller.update_torque_parameters(old_fac * 0.85, 0.0, controller.torque_params.friction)
    assert controller.ff_gain == 1.0
    controller.ff_gain = 0.7
    new_fac = controller.torque_params.latAccelFactor * 1.25
    controller.update_torque_parameters(new_fac, 0.0, controller.torque_params.friction)
    assert abs(controller.ff_gain - 0.7 * 1.25) < 1e-6
    controller.update_torque_parameters(new_fac * 1.5, 0.0, controller.torque_params.friction)
    assert controller.ff_gain == 1.0

  def test_controlsd_steer_limited_by_safety_lag(self):
    CarInterface = interfaces[TOYOTA.TOYOTA_RAV4]
    CP = CarInterface.get_non_essential_params(TOYOTA.TOYOTA_RAV4)
    CI = CarInterface(CP)

    class FakeSM(dict):
      def __init__(self, data):
        super().__init__(data)
        self.valid = dict.fromkeys(data, False)
      def all_checks(self, _keys):
        return False

    controls = Controls.__new__(Controls)
    controls.CP = CP.as_reader()
    controls.CI = CI
    controls.VM = VehicleModel(controls.CP)
    controls.LoC = LongControl(controls.CP)
    controls.LaC = LatControlTorque(controls.CP, CI, DT_CTRL)
    controls.steer_limited_by_safety = False
    controls.steer_request_history = deque(maxlen=2)
    controls.curvature = 0.0
    controls.desired_curvature = 0.0

    cs = car.CarState.new_message()
    cs.vEgo = 25.0
    ss = log.SelfdriveState.new_message()
    ss.enabled = True
    ss.active = True
    vp = log.VehicleParameters.new_message()
    vp.stiffnessFactor = 1.0
    vp.steerRatio = CP.steerRatio
    co = car.CarOutput.new_message()
    mv2 = log.ModelDataV2.new_message()
    ld = log.LateralDelay.new_message()
    ld.lateralDelay = 0.1
    controls.sm = FakeSM({
      'carState': cs, 'selfdriveState': ss, 'vehicleParameters': vp,
      'lateralTorqueParameters': log.LateralTorqueParameters.new_message(),
      'longitudinalPlan': log.LongitudinalPlan.new_message(),
      'modelV2': mv2, 'lateralManeuverPlan': log.LateralManeuverPlan.new_message(),
      'lateralDelay': ld, 'carOutput': co, 'onroadEvents': [],
    })

    # Ramp desired curvature; echo CC torque back in carOutput with 2-step card pipeline lag (no limiting)
    sent = []
    for step in range(15):
      mv2.action.desiredCurvature = 0.0005 * (step + 1)
      co.actuatorsOutput.torque = sent[step - 2] if step >= 2 else 0.0
      cc, _ = controls.state_control()
      sent.append(cc.actuators.torque)
      assert not controls.steer_limited_by_safety, f"false positive at step {step}"

    # Now clamp carOutput relative to the 2-step-old request -> must detect safety limiting
    co.actuatorsOutput.torque = sent[-2] - 0.05
    controls.state_control()
    assert controls.steer_limited_by_safety

    # Disengaging resets flag and history
    ss.active = False
    controls.state_control()
    assert not controls.steer_limited_by_safety
    assert len(controls.steer_request_history) == 0
