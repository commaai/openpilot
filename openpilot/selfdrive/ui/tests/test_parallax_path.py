"""The road height under the Parallax path comes from Big's path, also where that path turns back toward the car"""
from types import SimpleNamespace

import numpy as np

from openpilot.selfdrive.ui.onroad.model_renderer import PARALLAX_PATH_POINTS, ModelRenderer

RADIUS = 10.0  # m
SLOPE = 0.04  # m down for each meter along the path


def draw_path(big: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
  renderer = SimpleNamespace(_path=SimpleNamespace(raw_points=big.astype(np.float32)))
  ModelRenderer._set_parallax_path(renderer, x, y, np.zeros_like(x))
  return renderer._path.raw_points


def test_height_in_a_turn_that_comes_back():
  # a left turn of 270 degrees: x goes out to RADIUS, then back behind the car
  angle = np.radians(270) * np.linspace(0, 1, 33) ** 2
  big = np.column_stack((RADIUS * np.sin(angle), -RADIUS * (1 - np.cos(angle)), SLOPE * RADIUS * angle))
  assert np.diff(big[:, 0]).min() < 0

  # our path is the same road up to where x stops growing
  ours = np.radians(90) * np.linspace(0, 1, PARALLAX_PATH_POINTS)
  path = draw_path(big, RADIUS * np.sin(ours), -RADIUS * (1 - np.cos(ours)))
  np.testing.assert_allclose(path[:, 2], SLOPE * RADIUS * ours, atol=0.01)


def test_height_on_a_straight_road():
  x = np.linspace(0, 100, 33)
  big = np.column_stack((x, np.zeros_like(x), 0.02 * x))
  x_draw = np.linspace(0, 60, PARALLAX_PATH_POINTS)
  path = draw_path(big, x_draw, np.zeros_like(x_draw))
  np.testing.assert_allclose(path[:, 2], 0.02 * x_draw, atol=1e-4)


def test_no_height_change_when_big_stands_still():
  x_draw = np.linspace(0, 20, PARALLAX_PATH_POINTS)
  path = draw_path(np.tile([0., 0., 1.2], (33, 1)), x_draw, np.zeros_like(x_draw))
  np.testing.assert_allclose(path[:, 2], 1.2, atol=1e-6)
