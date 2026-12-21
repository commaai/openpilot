"""The composed multi-hypothesis plan (heads.plancomp) on synthetic weights: a straight anchor composes a straight path at the head's own
speed, a stopped speed plan stays at the car, the action is read from the composed path, and the pick rule holds a slot until another
leads by the margin for the hold time or the held one falls below the floor."""
import unittest

import numpy as np

from ..heads.plancomp import FLOOR, HOLD, MARGIN, TT, ClusterPicker, PlanCompNP, Picker, near_anchors

GRID = np.array([.5, 1, 2, 3.5, 5, 7.5, 10, 15, 20, 30, 45, 70, 100, 150, 200, 250, 350.], np.float32)


def synthetic(width=8, k_lat=3, k_long=2, turn_deg=30.):
  """weights whose offsets are 0: slot 0 lateral = straight, slot 1 = a turn to the right of turn_deg at 30 m and after; longitudinal
  slot 0 = keep speed, slot 1 = stay stopped (s - v0 t and speed - v0 cancel v0)"""
  rng = np.random.default_rng(0)
  n = len(GRID)
  lat = np.zeros((k_lat, n), np.float32)
  lat[1] = np.interp(GRID, [0, 10, 30, 350], [0, 0, turn_deg, turn_deg])
  lon = np.zeros((k_long, 30), np.float32)
  w = {"lat_anchor": lat, "lat_mean": np.zeros(n, np.float32), "lat_std": np.ones(n, np.float32), "grid": GRID,
       "long_anchor": lon, "long_mean": np.zeros(30, np.float32), "long_std": np.ones(30, np.float32),
       "body.0.weight": np.ones(width, np.float32), "body.0.bias": np.zeros(width, np.float32),
       "body.1.weight": rng.normal(0, .1, (256, width)).astype(np.float32), "body.1.bias": np.zeros(256, np.float32),
       "out_lat.weight": np.zeros((k_lat*n, 256), np.float32), "out_lat.bias": np.zeros(k_lat*n, np.float32),
       "out_long.weight": np.zeros((k_long*30, 256), np.float32), "out_long.bias": np.zeros(k_long*30, np.float32),
       "pick_lat.weight": np.zeros((k_lat, 256), np.float32), "pick_lat.bias": np.zeros(k_lat, np.float32),
       "pick_long.weight": np.zeros((k_long, 256), np.float32), "pick_long.bias": np.zeros(k_long, np.float32),
       "speed_now.weight": np.zeros((1, 256), np.float32), "speed_now.bias": np.array([np.log(np.expm1(15.))], np.float32),
       "yaw_w": np.array([1.37143, .97143, .17143, 0.], np.float32)}
  return w


class TestPlanComp(unittest.TestCase):
  def test_straight_and_turn(self):
    head = PlanCompNP(synthetic())
    out = head.forward(np.zeros(8, np.float32), np.zeros(6, np.float32))
    self.assertAlmostEqual(out["v0"], 15., places=3)
    np.testing.assert_allclose(out["time"][:, 0], 15. * TT, rtol=1e-4)   # keep speed, straight: x = v0 t, y = 0
    np.testing.assert_allclose(out["time"][:, 1], 0., atol=1e-4)
    lat, lon, _, _, v0 = head.slots(np.zeros(8, np.float32))
    time, _ = head.compose(lat[1], lon[0], v0)
    self.assertGreater(time[-1, 1], 20.)   # the turn slot ends well to the right
    self.assertAlmostEqual(time[1, 4], 0., places=4)   # it starts to turn after 10 m: the heading at 0.5 s (7.5 m) is still 0
    np.testing.assert_allclose(time[2, 4], 7.5, atol=1e-3)   # the heading at 1 s (15 m): a quarter of the 30 deg from 10 m to 30 m

  def test_measured_speed(self):
    w = synthetic()
    w["use_v"] = np.array(1., np.float32)   # the fit places its plan with the measured speed; its own v0 (15 m/s) is not used
    head = PlanCompNP(w)
    out = head.forward(np.zeros(8, np.float32), np.zeros(6, np.float32), speed=22.)
    np.testing.assert_allclose(out["time"][:, 0], 22. * TT, rtol=1e-4)
    np.testing.assert_allclose(out["time"][:, 2], 22., atol=1e-4)
    self.assertAlmostEqual(float(out["action"][4]), 0., places=4)   # speed change at 2 s: relative to the measured speed
    with self.assertRaises(ValueError):
      head.forward(np.zeros(8, np.float32), np.zeros(6, np.float32))

  def test_stopped(self):
    w = synthetic()
    w["speed_now.bias"] = np.array([-20.], np.float32)   # v0 about 0
    head = PlanCompNP(w)
    out = head.forward(np.zeros(8, np.float32), np.zeros(6, np.float32))
    self.assertLess(np.abs(out["time"][:, :2]).max(), .01)
    self.assertLess(abs(out["action"][1]), 1e-3)

  def test_picker(self):
    pick = Picker()
    self.assertEqual(pick(np.array([.6, .4])), 0)
    for _ in range(HOLD - 1):   # another slot leads by the margin, but not yet for the hold time
      self.assertEqual(pick(np.array([.5 - MARGIN, .5 + MARGIN])), 0)
    self.assertEqual(pick(np.array([.5 - MARGIN, .5 + MARGIN])), 1)
    self.assertEqual(pick(np.array([1. - FLOOR / 2 - .1, FLOOR / 2, .1])), 0)   # the held slot (1) below the floor: the most probable at once

  def test_cluster_pick(self):
    near = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], bool)   # slots 0 and 1 are one cluster, slot 2 another
    pick = ClusterPicker(near)
    np.testing.assert_allclose(pick(np.array([.3, .3, .4])), [.3, .3, 0.])   # cluster {0, 1} holds 0.6 > 0.4
    for _ in range(HOLD - 1):   # the other cluster leads by the margin, but not yet for the hold time
      np.testing.assert_allclose(pick(np.array([.1, .1, .8])), [.1, .1, 0.])
    np.testing.assert_allclose(pick(np.array([.1, .1, .8])), [0., 0., .8])

  def test_cluster_mean_plan(self):
    w = synthetic()
    head = PlanCompNP(w)
    lat, lon, pl, pg, v0 = head.slots(np.zeros(8, np.float32))
    near = np.ones((3, 3), bool)   # one cluster: the plan is the probability mean of all lateral slots
    out = head.forward(np.zeros(8, np.float32), np.zeros(6, np.float32), ClusterPicker(near), None)
    want, _ = head.compose((pl[:, None] * lat).sum(0) / pl.sum(), lon[int(pg.argmax())], v0)
    np.testing.assert_allclose(out["time"], want, atol=1e-5)
    self.assertEqual(near_anchors(w["lat_anchor"]).shape, (3, 3))


if __name__ == "__main__":
  unittest.main()
