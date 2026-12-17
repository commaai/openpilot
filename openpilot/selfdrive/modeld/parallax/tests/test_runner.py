"""Exercise the bundled model with generated data only. No camera, device or network needed."""
import unittest

import numpy as np

from ..context.runtime import Context
from ..pipeline import CameraRunner
from ..runner import CurvePlan, ParallaxRunner, decode_plan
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
    self.assertEqual(forecast.source_frame, 27)
    self.assertEqual(forecast.source_timestamp_ns, 27 * TICK_NS)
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
    self.assertEqual(self.runner.policy.curve.correction, 0.)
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
    self.assertEqual(self.runner.step(*sample(35)).source_frame, 32)
    with self.assertRaises(ValueError):
      self.runner.step(*sample(36), prefix=True)
    self.assertEqual(self.camera.frames, 0)

  def test_curve_and_stop(self):
    row = np.zeros(WIDTH, np.float32)
    lanes, path, _ = decode_plan(row)
    runner = ParallaxRunner()
    # Inject a known head output after all temporal features become eligible.
    runner.heads.predict = lambda *_: np.array([3., 10., 0., 0., 0., 0.], np.float32)
    straight = CurvePlan(np.linspace(0, 10, 33), np.full(33, 15.), np.zeros(33))
    turn = CurvePlan(straight.position.t, straight.velocity.x, np.full(33, .8))

    def step(frame, speed, plan):
      return runner.step(frame, frame * TICK_NS, speed, .0, False, False, lanes, path, np.zeros((32, 512)),
                         np.zeros((128, 24)), np.zeros(512), model=plan)

    for i in range(31):
      command = step(i, .3, straight)
    self.assertEqual(command.curvature, 0.)
    self.assertEqual(command.acceleration, 2.)
    self.assertFalse(command.should_stop)
    command = step(31, 10., turn)
    self.assertAlmostEqual(command.curvature, np.deg2rad(10.) / 10.)
    self.assertGreater(command.curve_correction, 0.)
    runner.heads.predict = lambda *_: np.array([-4., 0., 0., 0., 0., 0.], np.float32)
    command = step(32, .299, straight)
    self.assertTrue(command.should_stop)
    self.assertEqual(command.acceleration, -3.5)
