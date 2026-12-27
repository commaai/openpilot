"""How far the Reality View turns by itself"""
import numpy as np
import pytest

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
