import math
import unittest
from unittest.mock import Mock

from opendbc.car import gen_empty_fingerprint
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR
from opendbc.car.structs import car
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.tools.sim.lib.camerad import Camerad
from openpilot.tools.sim.lib.common import SimulatorState, vec3
from openpilot.tools.sim.lib.simulated_car import SimulatedCar


class TestSimControls(unittest.TestCase):
  def test_pid_car_uses_published_angle(self):
    cp = CarInterface.get_params(CAR.HONDA_CIVIC_2022, gen_empty_fingerprint(), [], True, False, False)
    cc = car.CarControl.new_message()
    cc.actuators.steeringAngleDeg = 12.5
    sim = SimulatedCar.__new__(SimulatedCar)
    sim.sm = {'carParams': cp, 'carControl': cc}
    sim.vehicle_model, sim.torque_tuning = None, None
    steer, ratio = sim.get_steer_angle(SimulatorState())
    self.assertEqual(steer, 12.5)
    self.assertEqual(ratio, cp.steerRatio)

  def test_torque_car_output_drives_steering(self):
    cp = CarInterface.get_params(CAR.HONDA_CIVIC_2022, gen_empty_fingerprint(), [], True, False, False)
    CarInterface.configure_torque_tune(CAR.HONDA_CIVIC_2022, cp.lateralTuning)
    cc = car.CarControl.new_message()
    cc.actuators.torque = 0.5
    sim = SimulatedCar.__new__(SimulatedCar)
    sim.sm = {'carParams': cp, 'carControl': cc}
    sim.vehicle_model = None
    state = SimulatorState()
    state.velocity = vec3(10, 0, 0)
    steer, ratio = sim.get_steer_angle(state)
    self.assertNotEqual(steer, 0)
    self.assertEqual(ratio, cp.steerRatio)
    actual = -sim.vehicle_model.calc_curvature(math.radians(steer), state.speed, 0)
    tuning = cp.lateralTuning.torque
    self.assertAlmostEqual(actual, -(cc.actuators.torque - tuning.friction) * tuning.latAccelFactor / 100)

  def test_paired_frames_share_capture_timestamp(self):
    camera = Camerad.__new__(Camerad)
    camera.pm, camera.vipc_server = Mock(), Mock()
    timestamp = 1234567890
    for topic, stream in [('narrowRoadCameraState', VisionStreamType.VISION_STREAM_NARROW_ROAD),
                          ('wideRoadCameraState', VisionStreamType.VISION_STREAM_WIDE_ROAD)]:
      camera._send_yuv(b'frame', 42, topic, stream, timestamp)
      self.assertEqual(camera.pm.send.call_args.args[1].logMonoTime, timestamp)
      self.assertEqual(camera.vipc_server.send.call_args.args[2:], (42, timestamp, timestamp))
