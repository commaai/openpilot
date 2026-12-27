"""The net against the training code's own answers. REALITY_TEST: its file with weights, inputs and answers"""
import os
import unittest

import numpy as np

from openpilot.selfdrive.modeld.parallax.reality.net import View

NEAR = .03   # of the memory: the chip counts in half precision, training does not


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
      self.assertLess(np.abs(picture[..., :3].transpose(2, 0, 1) - training * 255).max(), 3.)
      # our own car: one number for four by four pixels
      self.assertLess(np.abs(picture[2::4, 2::4, 3] / 255 - cover).max(), .15)

  def test_car_moves_during_a_look(self):
    """what a look brings into the memory belongs to the place where it began"""
    f, maps = np.load(os.environ['REALITY_TEST']), []
    for moves in (False, True):
      view = View(os.environ['REALITY_TEST'])
      view.calibrate(f['t_rpy'])
      for _ in view.look_in_parts(f['t_c'][0], f['t_g'][0]):
        if moves:
          view.move((4., .1, .03))
      maps.append((view.map.numpy(), view.ring.numpy(), view.road.numpy()))
    for still, moved in zip(*maps, strict=True):
      np.testing.assert_allclose(moved, still, atol=1e-3)

  def test_from_an_earlier_place(self):
    """the car drives on, and the picture still shows it where it was. The memory does not notice"""
    f = np.load(os.environ['REALITY_TEST'])
    view, seen_from = View(os.environ['REALITY_TEST']), (f['t_eye'][0], f['t_at'][0], f['t_lamps'][0])
    view.calibrate(f['t_rpy'])
    for c, g in zip(f['t_c'], f['t_g'], strict=True):
      view.move((3., .1, .05))
      view.look(c, g)
    before, moved = view.draw(*seen_from), (8., -.6, .2)
    view.move(moved)
    places = [way.copy() for way in view.ways()]
    self.assertGreater(np.abs(view.draw(*seen_from).astype(float) - before).max(), 20)
    s, k = np.sin(moved[2]), np.cos(moved[2])
    back = -(k * moved[0] + s * moved[1]), s * moved[0] - k * moved[1], -moved[2]
    self.assertLess(np.abs(view.draw(*seen_from, back=back).astype(float) - before).max(), 3)
    for place, way in zip(places, view.ways(), strict=True):
      np.testing.assert_array_equal(place, way)


if __name__ == '__main__':
  unittest.main()
