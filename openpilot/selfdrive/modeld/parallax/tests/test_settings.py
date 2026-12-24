"""The package's settings (settings.package_settings) come from its own code and weights, for the push gate's comparison with the fit."""
import numpy as np

from ..heads import v4
from ..settings import INDEX_KEYS, motion_inputs, package_settings


def test_package_settings_of_the_shipped_weights():
  s = package_settings(v4.weights())
  assert set(INDEX_KEYS) <= set(s)
  assert s['car_grid_age'] >= 0 and 'action' in s['heads']
  if s['past_count']:
    assert s['past_stride'] >= 1


def test_path_speed():
  weights = {k: v for k, v in v4.weights().items() if k != 'plan_own_speed'}
  assert 'path_speed' not in package_settings(weights)
  assert package_settings(weights | {'plan_own_speed': np.ones(1, np.float32)})['path_speed'] == 'own'


def test_motion_inputs():
  mask = np.zeros((1, 4, 40), np.float32)
  assert motion_inputs({}) == 'all'
  assert motion_inputs({'ctx.motion_mask': mask}) == 'none'
  mask[0, 0, 0] = 1.
  assert motion_inputs({'ctx.motion_mask': mask}) == 'speed_now'
