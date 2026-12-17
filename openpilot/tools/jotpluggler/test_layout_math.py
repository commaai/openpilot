import json
import unittest
from pathlib import Path

import numpy as np

from openpilot.tools.jotpluggler.math_eval import _evaluate_user_code


class TestLayoutMath(unittest.TestCase):
  def test_gps_distance(self):
    layout = json.loads((Path(__file__).parent / "layouts/gps_vs_llk.json").read_text())
    curve = layout["tabs"][0]["root"]["children"][0]["curves"][0]["custom_python"]
    # Identical positions, one degree east on the equator, one degree north, and across the date line.
    env = {"np": np, "time": np.arange(6), "value": np.zeros(6), "v1": np.array([0., 0., 0., 179.5, 0., 0.]),
           "v2": np.array([0., 0., 1., 0., 60., 60.]), "v3": np.array([0., 1., 0., -179.5, 60., 60.]),
           "v4": np.array([1, 1, 1, 0, 0, 1]), "v5": np.array([0, 0, 0, 1, 0, 0]), "v6": np.array([1, 1, 1, 1, 1, 0])}
    exec(curve["globals_code"], env)
    times, distances = _evaluate_user_code(curve["function_code"], env)
    np.testing.assert_array_equal(times, np.arange(4))
    np.testing.assert_allclose(distances, [0., 111319.490793, 111319.490793, 111319.490793], atol=1e-6, rtol=0)
