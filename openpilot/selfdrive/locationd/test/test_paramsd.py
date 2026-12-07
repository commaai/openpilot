import random
import unittest
import numpy as np

from opendbc.car.structs import car
from opendbc.car.vin import VIN_UNKNOWN
from openpilot.common.test import OpenpilotTestCase
from openpilot.cereal import messaging
from openpilot.selfdrive.locationd.helpers import same_vehicle
from openpilot.selfdrive.locationd.paramsd import retrieve_initial_vehicle_params
from openpilot.selfdrive.locationd.models.car_kf import CarKalman
from openpilot.common.params import Params
from opendbc.car.structs import car


def get_random_vehicle_parameters(CP):
  msg = messaging.new_message("vehicleParameters")
  msg.vehicleParameters.steerRatio = (random.random() + 0.5) * CP.steerRatio
  msg.vehicleParameters.stiffnessFactor = random.random()
  msg.vehicleParameters.angleOffsetAverageDeg = random.random()
  msg.vehicleParameters.debugFilterState.std = [random.random() for _ in range(CarKalman.P_initial.shape[0])]
  return msg


class TestParamsd(OpenpilotTestCase):
  def test_read_saved_params(self):
    params = Params()

    CP = car.CarParams(carFingerprint="HONDA_CIVIC", steerRatio=15.38)

    msg = get_random_vehicle_parameters(CP)
    params.put("LiveParametersV2", msg.to_bytes(), block=True)
    params.put("CarParamsPrevRoute", CP.to_bytes(), block=True)

    sr, sf, offset, p_init = retrieve_initial_vehicle_params(params, CP, replay=True, debug=True)
    np.testing.assert_allclose(sr, msg.vehicleParameters.steerRatio)
    np.testing.assert_allclose(sf, msg.vehicleParameters.stiffnessFactor)
    np.testing.assert_allclose(offset, msg.vehicleParameters.angleOffsetAverageDeg)
    np.testing.assert_equal(p_init.shape, CarKalman.P_initial.shape)
    np.testing.assert_allclose(np.diagonal(p_init), msg.vehicleParameters.debugFilterState.std)


VIN_A, VIN_B = "3C6MRVJG3RE100001", "3C6LRVVG3TE100002"


def make_car_params(vin, fingerprint="RAM_PROMASTER"):
  return car.CarParams.new_message(carFingerprint=fingerprint, carVin=vin, steerRatio=18.8)


class TestSameVehicle(unittest.TestCase):
  def test_same_vehicle(self):
    assert same_vehicle(make_car_params(VIN_A), make_car_params(VIN_A))
    assert not same_vehicle(make_car_params(VIN_A), make_car_params(VIN_B))
    assert not same_vehicle(make_car_params(VIN_A), make_car_params(VIN_A, fingerprint="MOCK"))

  def test_unknown_vin_matches_platform(self):
    # a failed VIN query on either route falls back to matching the platform
    for vins in ((VIN_UNKNOWN, VIN_A), (VIN_A, VIN_UNKNOWN), ("", VIN_A), (VIN_UNKNOWN, VIN_UNKNOWN)):
      assert same_vehicle(make_car_params(vins[0]), make_car_params(vins[1])), vins


class TestParamsdVin(OpenpilotTestCase):
  def test_vin_change_resets(self):
    params = Params()
    CP = make_car_params(VIN_B)
    msg = get_random_vehicle_parameters(CP)
    params.put("LiveParametersV2", msg.to_bytes(), block=True)
    params.put("CarParamsPrevRoute", make_car_params(VIN_A).to_bytes(), block=True)

    sr, sf, offset, _ = retrieve_initial_vehicle_params(params, CP, replay=True, debug=False)
    assert (sr, sf, offset) == (CP.steerRatio, 1.0, 0.0)
    assert params.get("LiveParametersV2") is None

  def test_same_vin_restores(self):
    params = Params()
    CP = make_car_params(VIN_A)
    msg = get_random_vehicle_parameters(CP)
    params.put("LiveParametersV2", msg.to_bytes(), block=True)
    params.put("CarParamsPrevRoute", make_car_params(VIN_A).to_bytes(), block=True)

    sr, _, _, _ = retrieve_initial_vehicle_params(params, CP, replay=True, debug=False)
    np.testing.assert_allclose(sr, msg.vehicleParameters.steerRatio)
