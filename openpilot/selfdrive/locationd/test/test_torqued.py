from openpilot.cereal import log
from opendbc.car.structs import car
from openpilot.common.parameterized import parameterized
from openpilot.common.realtime import DT_CTRL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.locationd.torqued import TorqueEstimator, HISTORY, MIN_ENGAGE_BUFFER

LAG = 0.3


def get_point_times(bad_frame=None, lat_active=True, steering_pressed=False):
  """Feeds 100Hz car messages and 20Hz poses, returns the times at which a point was added"""
  est = TorqueEstimator(car.CarParams())
  est.handle_log(0.0, "lateralDelay", log.LateralDelay(lateralDelay=LAG))
  valid = log.DeviceMotion.XYZMeasurement(valid=True)

  times = []
  for frame in range(1, int(2 * (HISTORY + MIN_ENGAGE_BUFFER) / DT_CTRL)):
    t = frame * DT_CTRL
    bad = frame == bad_frame
    est.handle_log(t, "carControl", car.CarControl(latActive=lat_active if bad else True))
    if frame % 5 == 0:
      est.handle_log(t, "carOutput", car.CarOutput(actuatorsOutput=car.CarControl.Actuators(torque=0.15)))
    est.handle_log(t, "carState", car.CarState(vEgo=25.0, steeringPressed=steering_pressed if bad else False))
    if frame % 5 == 0:
      n_points = len(est.filtered_points)
      est.handle_log(t, "deviceMotion", log.DeviceMotion(angularVelocityDevice=valid, orientationNED=valid, timestamp=int(t * 1e9),
                                                         inputsOK=True, sensorsOK=True, posenetOK=True))
      if len(est.filtered_points) > n_points:
        times.append(t)
  return times


class TestTorqued(OpenpilotTestCase):
  def test_cal_percent(self):
    est = TorqueEstimator(car.CarParams())
    msg = est.get_msg()
    assert msg.lateralTorqueParameters.calPerc == 0

    for (low, high), min_pts in zip(est.filtered_points.buckets.keys(),
                                    est.filtered_points.buckets_min_points.values(), strict=True):
      for _ in range(int(min_pts)):
        est.filtered_points.add_point((low + high) / 2.0, 0.0)

    # enough bucket points, but not enough total points
    msg = est.get_msg()
    assert msg.lateralTorqueParameters.calPerc == (len(est.filtered_points) / est.min_points_total * 100 + 100) / 2

    # add enough points to bucket with most capacity
    key = list(est.filtered_points.buckets)[0]
    for _ in range(est.min_points_total - len(est.filtered_points)):
      est.filtered_points.add_point((key[0] + key[1]) / 2.0, 0.0)

    msg = est.get_msg()
    assert msg.lateralTorqueParameters.calPerc == 100

  @parameterized.expand([
    ("lat_inactive", {"lat_active": False}),
    ("steering_pressed", {"steering_pressed": True}),
  ])
  def test_single_frame_rejected(self, _, kwargs):
    # frames in between two poses
    for bad_frame in range(801, 805):
      bad_t = bad_frame * DT_CTRL
      expected = [t for t in get_point_times() if not bad_t <= t <= bad_t + MIN_ENGAGE_BUFFER + LAG]
      assert get_point_times(bad_frame, **kwargs) == expected
