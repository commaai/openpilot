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
    [2.0939, -0.0163, 8.2670, -0.6954, -0.2216],
    [4.1472, -0.0670, 8.1308, -0.5598, -0.5213],
    [8.1636, -0.2904, 7.9525, -0.2207, -1.1704],
    [12.1407, -0.6239, 7.9376, 0.1654, -2.1640],
    [16.3062, -1.1140, 8.1568, 0.3421, -2.8645],
    [24.6914, -2.0492, 8.9450, 0.5836, -2.9826],
    [34.4156, -3.7836, 9.2812, 0.1919, -5.5412],
    [54.0058, -7.7430, 8.5581, -0.8258, -14.5681],
  ],
  [
    [2.0820, -0.0055, 8.2107, -0.9904, -0.6984],
    [4.0951, -0.0255, 7.9514, -1.0598, -1.2767],
    [7.9782, -0.1463, 7.4160, -0.9483, -3.4711],
    [11.5889, -0.3095, 6.9988, -0.6125, -5.4264],
    [14.9670, -0.6880, 6.7056, -0.4741, -7.2607],
    [21.7827, -1.2808, 6.7988, -0.0196, -8.6850],
    [29.4535, -2.3444, 6.7479, 0.0509, -11.0243],
    [43.2316, -3.5215, 7.0453, 0.1626, -14.1691],
  ],
  [
    [2.0952, 0.0049, 8.2762, -0.5156, 0.1907],
    [4.1687, 0.0260, 8.2428, -0.2098, 0.4215],
    [8.3020, 0.1305, 8.3821, 0.4818, 1.4664],
    [12.5827, 0.3088, 8.5654, 0.7857, 2.2472],
    [17.1355, 0.6990, 9.0675, 0.9291, 2.2509],
    [26.2597, 1.4326, 9.9786, 0.8593, 1.2491],
    [37.1554, 2.5191, 10.7779, 0.7877, -0.6317],
    [59.0143, 5.2398, 12.1594, -0.0326, -5.0092],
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
