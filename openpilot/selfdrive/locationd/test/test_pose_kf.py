import unittest

import numpy as np

from openpilot.selfdrive.locationd.models.constants import GENERATED_DIR, ObservationKind
from openpilot.selfdrive.locationd.models.pose_kf import PoseKalman


class TestPoseKalman(unittest.TestCase):
  def test_delayed_camera(self):
    reference, paired = (PoseKalman(GENERATED_DIR, max_rewind_age=1.) for _ in range(2))
    for kf in (reference, paired):
      for i in range(30):
        kf.predict_and_observe(i / 100, ObservationKind.PHONE_GYRO, np.array([0.02, 0.01, -0.03]))

    rot, trans = np.array([0.02, 0.04, 0.01]), np.array([10., 0.05, -0.1])
    rot_noise, trans_noise = np.array([0.001, 0.002, 0.003]), np.array([0.04, 0.02, 0.03])
    for t in (0.125, 0.125, 0.105, 0.3):
      expected = (reference.predict_and_observe(t, ObservationKind.CAMERA_ODO_ROTATION, rot, np.diag(rot_noise)[None]),
                  reference.predict_and_observe(t, ObservationKind.CAMERA_ODO_TRANSLATION, trans, np.diag(trans_noise)[None]))
      actual = paired.observe_camera(t, rot, rot_noise, trans, trans_noise)
      for a, b in zip(expected, actual, strict=True):
        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        for x, y in zip(a, b, strict=True):
          np.testing.assert_array_equal(x, y)
      self.assertEqual(reference.t, paired.t)
      self.assertEqual(reference.x.tobytes(), paired.x.tobytes())
      self.assertEqual(reference.P.tobytes(), paired.P.tobytes())

    with self.assertRaises(ValueError):
      paired.observe_camera(0.2, rot, rot_noise, trans[:2], trans_noise[:2])
    self.assertEqual(reference.x.tobytes(), paired.x.tobytes())
    self.assertEqual(reference.P.tobytes(), paired.P.tobytes())
