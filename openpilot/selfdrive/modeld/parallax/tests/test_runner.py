"""Exercise the bundled model with generated data only. No camera, device or network needed."""
import unittest

import numpy as np

from ..context.runtime import SOURCE_LAG, Context
from ..pipeline import CameraRunner
from ..runner import K2_HIGH, K2_LOW, ParallaxRunner, decode_plan
from ..vision.taps import WIDTH

TICK_NS = 50_000_000


class Camera:
  """Synthetic Big output for stream ordering and reset tests."""

  def reset(self):
    self.frames = 0

  def step(self, *_):
    self.frames += 1
    return np.zeros(WIDTH, np.float32)


def sample(frame, *, timestamp=None, left=False, right=False):
  return (frame, frame * TICK_NS if timestamp is None else timestamp, 9., .001, left, right,
          np.zeros((2, 6, 128, 256), np.uint8), np.zeros(8), np.array([.37651372, .525]), np.array([1., 0.]))


class TestRunner(unittest.TestCase):
  def setUp(self):
    self.camera = Camera()
    self.runner = CameraRunner(self.camera)

  def test_camera(self):
    for i in range(30):
      self.assertIsNone(self.runner.step(*sample(i)))
    forecast = self.runner.step(*sample(30, right=True))
    self.assertTrue(np.isfinite(forecast.prediction).all())
    self.assertEqual(forecast.source_frame, 30 - SOURCE_LAG)
    self.assertEqual(forecast.source_timestamp_ns, (30 - SOURCE_LAG) * TICK_NS)
    self.assertEqual(self.runner.policy.context.side, 1)
    self.assertEqual(forecast.as_action()['desiredAcceleration'], forecast.acceleration)
    self.runner.reset()
    for i in range(31):
      repeated = self.runner.step(*sample(i, right=i == 30))
    np.testing.assert_array_equal(repeated.prediction, forecast.prediction)

  def test_gap(self):
    for i in range(31):
      self.runner.step(*sample(i))
    self.assertIsNone(self.runner.step(*sample(32)))
    self.assertEqual(self.camera.frames, 1)
    self.assertIsNone(self.runner.step(*sample(33, timestamp=34 * TICK_NS)))
    self.assertEqual(self.camera.frames, 1)
    with self.assertRaises(ValueError):
      self.runner.step(*sample(33, timestamp=35 * TICK_NS))
    self.assertEqual(self.camera.frames, 0)
    self.assertIsNone(self.runner.policy.context.last_frame_id)

  def test_bridge(self):
    # modeld keeps Big running through short gaps, so the context bridges up to max_bridge skipped frames
    self.runner.policy = ParallaxRunner(context=Context(max_bridge=2))
    for i in range(31):
      self.runner.step(*sample(i))
    for i in (33, 34, 37):  # two skipped, none, two skipped
      self.assertIsNotNone(self.runner.step(*sample(i)))
      self.assertEqual(self.runner.policy.context.last_frame_id, i)
    self.assertEqual(self.camera.frames, 34)
    self.assertIsNone(self.runner.step(*sample(41)))  # three skipped restarts the warm-up
    self.assertEqual(self.camera.frames, 1)
    self.assertIsNone(self.runner.step(*sample(43, timestamp=46 * TICK_NS)))  # timestamps must match the skip

  def test_bad_data(self):
    for field in (0, 1, 2, 3, 4, 5, 7, 8, 9):
      self.runner.step(*sample(0))
      invalid = list(sample(1))
      if field >= 7:
        invalid[field][0] = np.nan
      else:
        invalid[field] = np.nan
      with self.assertRaises(ValueError):
        self.runner.step(*invalid)
      self.assertEqual(self.camera.frames, 0)
      self.assertIsNone(self.runner.policy.context.last_frame_id)
    with self.assertRaises(ValueError):
      self.runner.policy.step_output(*sample(0)[:6], np.zeros(WIDTH - 1, np.float32))

  def test_prefix(self):
    for i in range(5):
      self.assertIsNone(self.runner.step(*sample(i), prefix=True))
    for i in range(5, 35):
      self.assertIsNone(self.runner.step(*sample(i)))
    self.assertEqual(self.runner.step(*sample(35)).source_frame, 35 - SOURCE_LAG)
    with self.assertRaises(ValueError):
      self.runner.step(*sample(36), prefix=True)
    self.assertEqual(self.camera.frames, 0)

  def test_controls_and_stop(self):
    row = np.zeros(WIDTH, np.float32)
    lanes, path = decode_plan(row)
    runner = ParallaxRunner()
    # Inject a known head output after all temporal features become eligible.
    runner.heads.predict = lambda *_, **__: np.array([3., 10., 0., 0., 0., 0.], np.float32)

    def step(frame, speed):
      return runner.step(frame, frame * TICK_NS, speed, .0, False, False, lanes, path, np.zeros((32, 512)),
                         np.zeros((128, 24)), np.zeros(512))

    for i in range(31):
      command = step(i, .3)
    self.assertEqual(command.curvature, 0.)
    self.assertEqual(command.acceleration, 2.)
    self.assertFalse(command.should_stop)
    # no curve speed limit: the head's acceleration goes out as is, also in a turn
    runner.heads.predict = lambda *_, **__: np.array([1.5, 40., 0., 0., 0., 0.], np.float32)
    command = step(31, 10.)
    self.assertAlmostEqual(command.curvature, np.deg2rad(40.) / 10.)
    self.assertEqual(command.acceleration, 1.5)
    runner.heads.predict = lambda *_, **__: np.array([-4., 0., 0., 0., 0., 0.], np.float32)
    command = step(32, .299)
    self.assertTrue(command.should_stop)
    self.assertEqual(command.acceleration, -3.5)


def test_curvature_output_blend():
  row = np.zeros(WIDTH, np.float32)
  lanes, path = decode_plan(row)
  runner = ParallaxRunner()
  # yaw 20 deg/s, curvature output 2 x 3 deg/m: two different curvatures, so the blend is visible
  runner.heads.predict = lambda *_, **__: np.array([0., 20., 6., 0., 0., 0.], np.float32)
  from_curvature = np.deg2rad(3.)

  def curvature(frame, speed):
    command = runner.step(frame, frame * TICK_NS, speed, .0, False, False, lanes, path, np.zeros((32, 512)),
                          np.zeros((128, 24)), np.zeros(512))
    return None if command is None else command.curvature

  for i in range(30):
    curvature(i, 2.)
  speeds = [0., .3, 1., K2_LOW - .5, K2_LOW, (K2_LOW + K2_HIGH) / 2, K2_HIGH, K2_HIGH + 3.]
  values = [curvature(30 + i, v) for i, v in enumerate(speeds)]
  assert np.isfinite(values).all()
  # below K2_LOW, also when stopped: the curvature output, above K2_HIGH: yaw / speed, linear between
  np.testing.assert_allclose(values[:5], from_curvature, rtol=1e-6)
  mid = (K2_LOW + K2_HIGH) / 2
  np.testing.assert_allclose(values[5], .5 * from_curvature + .5 * np.deg2rad(20.) / mid, rtol=1e-6)
  np.testing.assert_allclose(values[6], np.deg2rad(20.) / K2_HIGH, rtol=1e-6)
  np.testing.assert_allclose(values[7], np.deg2rad(20.) / (K2_HIGH + 3.), rtol=1e-6)
  # continuous at both edges of the window
  for i, edge in enumerate((K2_LOW, K2_HIGH)):
    below, above = curvature(38 + 2 * i, edge - 1e-6), curvature(39 + 2 * i, edge + 1e-6)
    assert abs(below - above) < 1e-6
