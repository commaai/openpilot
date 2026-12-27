"""How far the Reality View turns by itself"""
import numpy as np
import pytest

from openpilot.selfdrive.modeld.parallax.reality.pose import HEIGHT, WIDTH, project, swung
from openpilot.selfdrive.ui.mici.onroad import reality_view


def test_turn_of_a_standing_car():
  """its plan points anywhere: the view goes back to straight and stays there"""
  def path(angle, length=12.0):
    s = np.linspace(0, length, 33)
    return np.stack((s * np.cos(angle), s * np.sin(angle), 0 * s), 1)
  turn = reality_view.Turn()
  for _ in range(20):
    turn.update(path(0.4), 8.0)
  assert turn.x == pytest.approx(reality_view.turn_of(path(0.4), 8.0))
  held = turn.x
  for angle in (-0.5, 0.5) * 10:   # slowing down
    assert turn.update(path(angle), 1.5) == held
  rng, last = np.random.default_rng(0), held
  for frame in range(200):   # it stands
    new = turn.update(path(rng.uniform(-1.5, 1.5)), 0.0)
    assert 0 <= new <= last and (frame < 60 or new < np.radians(1))
    last = new
  steps = np.diff([turn.update(path(0.4), v) for v in np.linspace(0.3, 8.0, 100)])   # it drives off
  assert -1e-9 < steps.min() and steps.max() < np.radians(5)
  assert turn.x == pytest.approx(reality_view.turn_of(path(0.4), 8.0), abs=1e-3)


def test_shown_picture_goes_with_the_finger():
  seen_from, angle = (0.3, 3.7), np.radians(8)
  # white points on the ground, some at our car and some far ahead of it
  points = np.array([(d * np.cos(0.3), d * np.sin(0.3), 0.0) for d in (0.0, 8.0, 40.0)])
  before, _ = project(points, *swung(*seen_from))
  after, _ = project(points, *swung(seen_from[0] + angle, seen_from[1]))
  street = np.zeros((HEIGHT, WIDTH, 4), np.uint8)
  street[..., 3] = 255
  for x, y in before:
    street[int(y) - 1:int(y) + 2, int(x) - 1:int(x) + 2, :3] = 255
  assert np.array_equal(reality_view.turned(street, seen_from, 0.0), street)
  shown = reality_view.turned(street, seen_from, angle)
  for x, (x_before, row) in zip(after[:, 0], before, strict=True):
    found = np.flatnonzero(shown[int(row), :, 0]).mean()
    assert abs(found - x) < 0.1 * abs(x - x_before) + 2
  assert after[2, 0] - before[2, 0] > 40 and abs(after[0, 0] - before[0, 0]) < 1

  own_car = np.zeros_like(street)
  own_car[150:200, 200:300, 3] = 200
  street[:, :, 0] = np.linspace(0, 200, WIDTH)
  with_car = street.copy()
  with_car[150:200, 200:300, :3] = 7
  assert np.abs(reality_view.without_car(with_car, own_car).astype(int) - street)[..., 0].max() <= 2
