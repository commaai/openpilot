"""The head's own plan: its values, that it leaves the driving outputs and controls alone, and that the UI falls back safely."""
import multiprocessing
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.modeld.parallax.heads import head as head_module
from openpilot.selfdrive.modeld.parallax.heads.geometry import from_grid, make_cells
from openpilot.selfdrive.modeld.parallax.tests.test_can import replay_can
from openpilot.selfdrive.modeld.parallax.tests.test_head import fixture
from openpilot.selfdrive.modeld.parallax.tests.test_modeld import simulated_messages

HORIZONS = [0.25, 0.5, 1., 1.5, 2., 3., 4., 6.]
SPEED = 8.5
# x, y, speed, accel, heading at HORIZONS for the three test_head fixtures at 8.5 m/s, from the packaged head
PLAN_REFERENCE = [
  [
    [2.0836, -0.0100, 8.2013, -1.0341, -0.0462],
    [4.1050, -0.0484, 7.9743, -0.7421, -0.2917],
    [8.0506, -0.2286, 7.7350, -0.1536, -1.1240],
    [11.9345, -0.5606, 7.7380, 0.3855, -1.6919],
    [15.8350, -1.0349, 8.0845, 0.5727, -2.8286],
    [24.0515, -2.4871, 8.9530, 0.5932, -4.7976],
    [33.8495, -4.4790, 9.2837, 0.2298, -6.6722],
    [52.7992, -9.1537, 8.8384, -0.5586, -7.9166],
  ],
  [
    [2.0788, -0.0141, 8.1651, -1.1817, -0.6412],
    [4.0881, -0.0571, 7.8970, -1.0445, -1.3940],
    [7.9038, -0.2921, 7.3897, -0.8992, -3.7045],
    [11.5272, -0.6379, 6.9281, -0.6053, -5.4782],
    [14.8313, -1.0781, 6.8284, -0.4655, -7.2922],
    [21.2708, -2.2626, 6.7046, -0.1752, -7.4981],
    [28.2655, -3.3111, 6.6796, 0.1382, -6.6129],
    [40.8947, -3.8994, 7.1107, 0.3963, -1.7682],
  ],
  [
    [2.0867, -0.0047, 8.2391, -0.6764, 0.0482],
    [4.1291, -0.0080, 8.1299, -0.4555, 0.2156],
    [8.1456, 0.0125, 8.0125, 0.0411, 0.9508],
    [12.1681, 0.1243, 8.1500, 0.5380, 1.8447],
    [16.3652, 0.3851, 8.6505, 1.0953, 2.5477],
    [25.5804, 1.2258, 10.1209, 1.7456, 4.5855],
    [36.2178, 2.8414, 12.0964, 1.8877, 9.6838],
    [61.8686, 7.7675, 14.7811, 0.5587, 17.4656],
  ],
]


def fixture_args(case):
  base, raw, early, delta = fixture(case)
  occ = np.stack([from_grid(grid) for grid in raw])
  cells = make_cells(early, occ, delta)
  return (*base[:-1], cells[0], base[-1])


def test_head_plan():
  model = head_module.Head()
  assert model.path(SPEED) is None
  for case, expected in enumerate(PLAN_REFERENCE):
    model.predict(*fixture_args(case))
    plan = model.path(SPEED)
    assert plan.shape == (len(HORIZONS), 6) and plan.dtype == np.float32
    np.testing.assert_array_equal(plan[:, 0], np.float32(HORIZONS))
    np.testing.assert_allclose(plan[:, 1:], expected, atol=.002)


def test_plan_leaves_driving_outputs():
  model = head_module.Head()
  without = {k: v for k, v in head_module.weights().items() if not k.startswith("plan_")}
  with patch.object(head_module, "weights", return_value=without):
    plain = head_module.Head()
  assert model.has_plan and not plain.has_plan
  for case in range(3):
    args = fixture_args(case)
    np.testing.assert_array_equal(model.predict(*args), plain.predict(*args))
    assert plain.path(SPEED) is None


def test_modeld_publishes_plan():
  for i, (model, _) in enumerate(simulated_messages()):
    plan = model.modelV2.parallaxPlan
    if i < 30:
      assert len(plan.x) == 0
      continue
    np.testing.assert_allclose(list(plan.t), HORIZONS)
    values = np.array([plan.x, plan.y, plan.speed, plan.accel, plan.heading])
    assert values.shape == (5, len(HORIZONS)) and np.isfinite(values).all()
    assert (np.diff(plan.x) > 0).all()
  assert all(len(model.modelV2.parallaxPlan.x) == 0 for model, _ in simulated_messages(parallax=False))


def test_plan_field_leaves_controls():
  # the planner, controls and CAN packer give the same output with the plan field present or cleared
  present = list(simulated_messages())
  assert any(len(model.modelV2.parallaxPlan.x) for model, _ in present)
  cleared = []
  for model, driving in present:
    copy = model.copy()
    copy.modelV2.init("parallaxPlan")
    assert len(copy.modelV2.parallaxPlan.x) == 0
    cleared.append((copy, driving))
  speeds = np.full(len(present), SPEED)
  records = replay_can(present, speeds)
  assert all(len(frames) for frames in records.values())
  assert records == replay_can(cleared, speeds)


def renderer_with_big_path(renderer_class):
  renderer = renderer_class()
  x = np.linspace(0., 80., 33)
  renderer._path.raw_points = np.column_stack((x, np.zeros_like(x), np.full_like(x, .1))).astype(np.float32)
  renderer._acceleration_x = np.zeros(33, np.float32)
  return renderer


def plan_of(x, y, accel, t=None):
  return SimpleNamespace(t=HORIZONS[:len(x)] if t is None else t, x=x, y=y, accel=accel)


def renderer_checks():
  # the UI module starts raylib on import, keep that out of the test process: a later forked UI process can crash on it
  from openpilot.selfdrive.ui.onroad.model_renderer import PARALLAX_PATH_POINTS, ModelRenderer, monotone_cubic

  # the curve goes through every point and stays between neighbouring points, also around a sharp corner
  t = np.array([0., .25, .5, 1., 1.5, 2., 3., 4., 6.])
  corner = np.array([0., .1, .3, 1., 3., 3.2, 3.2, 1., 0.])
  np.testing.assert_allclose(monotone_cubic(t, corner, t), corner, atol=1e-12)
  dense = np.linspace(0., 6., 601)
  curve = monotone_cubic(t, corner, dense)
  i = np.clip(np.searchsorted(t, dense, side='right') - 1, 0, len(t) - 2)
  assert (curve >= np.minimum(corner[i], corner[i + 1]) - 1e-9).all() and (curve <= np.maximum(corner[i], corner[i + 1]) + 1e-9).all()

  # a valid plan replaces Big's points: a smooth curve from the frame's own point to the plan's last point, on Big's road height
  renderer = renderer_with_big_path(ModelRenderer)
  renderer._use_parallax_plan(plan_of([2., 4., 8., 12.], [0., .1, .3, .6], [.1, .2, .2, .1]))
  points = renderer._path.raw_points
  assert points.shape == (PARALLAX_PATH_POINTS, 3)
  np.testing.assert_allclose(points[[0, -1], :2], [[0., 0.], [12., .6]], atol=1e-6)
  assert (np.diff(points[:, 0]) >= 0).all() and (np.diff(points[:, 1]) >= -1e-6).all()
  np.testing.assert_allclose(points[:, 2], .1)
  assert len(renderer._acceleration_x) == PARALLAX_PATH_POINTS
  np.testing.assert_allclose(renderer._acceleration_x[[0, -1]], [.1, .1], atol=1e-6)

  # missing, NaN, inf, mismatched or out-of-order plans keep Big's path
  bad = [plan_of([], [], []), plan_of([2., np.nan], [0., 0.], [0., 0.]), plan_of([2., 4.], [0., np.inf], [0., 0.]),
         plan_of([2., 4.], [0.], [0., 0.]), plan_of([2., 4.], [0., 0.], [0.]), plan_of([2., 4.], [0., 0.], [0., 0.], t=[.25]),
         plan_of([2., 4.], [0., 0.], [0., 0.], t=[.5, .5]), plan_of([2., 4.], [0., 0.], [0., 0.], t=[.25, np.nan])]
  for plan in bad:
    renderer = renderer_with_big_path(ModelRenderer)
    big = renderer._path.raw_points.copy()
    renderer._use_parallax_plan(plan)
    np.testing.assert_array_equal(renderer._path.raw_points, big)
  # no Big path yet: nothing to take the height from, keep the empty path
  renderer = ModelRenderer()
  renderer._use_parallax_plan(plan_of([2.], [0.], [0.]))
  assert renderer._path.raw_points.shape == (0, 3)

  # modelV2 messages without the field (warm-up) and with it, through the renderer's normal update
  for model, _ in list(simulated_messages())[29:32]:
    renderer = ModelRenderer()
    renderer._update_raw_points(model.modelV2)
    plan_points = len(model.modelV2.parallaxPlan.x)
    assert len(renderer._path.raw_points) == (PARALLAX_PATH_POINTS if plan_points else len(model.modelV2.position.x))


def test_renderer():
  process = multiprocessing.get_context("spawn").Process(target=renderer_checks)
  process.start()
  process.join(60)
  assert process.exitcode == 0
