import unittest
import numpy as np

from openpilot.cereal import log
from openpilot.selfdrive.modeld.constants import ModelConstants, Plan
from openpilot.selfdrive.modeld.fill_model_msg import fill_driving_model_data


class TestDrivingModelData(unittest.TestCase):
  def test_path_matches_published_position(self):
    rng = np.random.default_rng(0)
    for dtype in (np.float16, np.float32, np.float64):
      position = rng.normal(size=(ModelConstants.IDX_N, ModelConstants.PLAN_WIDTH)).astype(dtype)[:, Plan.POSITION]
      msg = log.Event.new_message()
      model = msg.init('modelV2')
      model.position.x, model.position.y, model.position.z = position.T.tolist()
      model.init('laneLines', 4)
      model.laneLines[1].y, model.laneLines[2].y = [-1.8], [1.8]
      model.laneLineProbs = [0., 1., 1., 0.]

      data = log.Event.new_message()
      path = data.init('drivingModelData').path
      fill_driving_model_data(data, msg, position)
      xyz = np.stack([model.position.x, model.position.y, model.position.z], axis=1)
      expected = np.polynomial.polynomial.polyfit(ModelConstants.T_IDXS, xyz, deg=ModelConstants.POLY_PATH_DEGREE)
      actual = np.array([path.xCoefficients, path.yCoefficients, path.zCoefficients], dtype=np.float32)
      self.assertEqual(actual.tobytes(), expected.T.astype(np.float32).tobytes())
