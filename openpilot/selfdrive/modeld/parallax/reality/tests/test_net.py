"""The net against the training code's own answers. REALITY_TEST: its file with weights, inputs and answers"""
import os
import unittest

import numpy as np

from openpilot.selfdrive.modeld.parallax.reality.net import View

NEAR = .02   # of the memory: the chip counts in half precision, training does not


@unittest.skipUnless('REALITY_TEST' in os.environ, 'no answers of the training code')
class TestNet(unittest.TestCase):
  def test_same_as_training(self):
    f = np.load(os.environ['REALITY_TEST'])
    view = View(os.environ['REALITY_TEST'])
    view.warm_up()
    view.calibrate(f['t_rpy'])
    self.assertFalse(view.map.numpy().any() or view.ring.numpy().any() or view.road.numpy().any())
    for c, g, motion in zip(f['t_c'], f['t_g'], f['t_motion'], strict=True):
      view.move(motion)
      view.look(c, g)
    np.testing.assert_allclose(view.map.numpy(), f['t_map'], atol=NEAR)
    np.testing.assert_allclose(view.ring.numpy(), f['t_ring'], atol=NEAR)
    np.testing.assert_allclose(view.road.numpy(), f['t_road'], atol=NEAR)
    for eye, at, lamps, training, cover in zip(*(f['t_' + k] for k in ('eye', 'at', 'lamps', 'picture', 'cover')), strict=True):
      picture = view.draw(eye, at, lamps)
      self.assertLess(np.abs(picture[..., :3].transpose(2, 0, 1) - training * 255).max(), 1.)
      # our own car: one number for four by four pixels
      self.assertLess(np.abs(picture[2::4, 2::4, 3] / 255 - cover).max(), .15)


if __name__ == '__main__':
  unittest.main()
