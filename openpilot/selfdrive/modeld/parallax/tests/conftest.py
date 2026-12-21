"""Tests run a head whose composed plan is placed with the measured speed (plan_hyp.use_v) at the references' speed, unless a test
gives its own: the car always gives it (runner.py)."""
import functools

import pytest

from ..heads.v4 import V4Head

REF_SPEED = 10.   # m/s: as pack_ref_v405.py REF_SPEED and test_v4.REF_SPEED


@pytest.fixture(autouse=True)
def composed_plan_speed(monkeypatch):
  predict = V4Head.predict

  @functools.wraps(predict)
  def with_speed(self, *args, **kwargs):
    if self.comp_speed and kwargs.get('speed') is None:
      kwargs['speed'] = REF_SPEED
    return predict(self, *args, **kwargs)

  monkeypatch.setattr(V4Head, 'predict', with_speed)
