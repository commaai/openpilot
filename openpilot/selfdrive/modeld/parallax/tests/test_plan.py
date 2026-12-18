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
    [2.0857, -0.0062, 8.2250, -0.9162, 0.2149],
    [4.1126, -0.0305, 8.0225, -0.8759, 0.5691],
    [7.9788, -0.1051, 7.6022, -0.5992, 0.9652],
    [11.7524, -0.2523, 7.3355, -0.1481, 0.3493],
    [15.4203, -0.4484, 7.3851, 0.0927, 1.3697],
    [23.1585, -0.7389, 7.6587, 0.1097, 2.9110],
    [30.6029, -1.2479, 7.5876, -0.3373, 6.3571],
    [43.9808, -1.4326, 6.2562, -0.8334, 7.1149],
  ],
  [
    [2.0636, -0.0168, 8.0794, -1.3325, -0.5298],
    [4.0432, -0.0706, 7.7431, -1.3360, -0.9663],
    [7.7436, -0.2436, 7.1873, -1.0226, -2.4333],
    [11.1157, -0.5647, 6.6909, -0.6879, -4.0217],
    [14.3827, -1.0831, 6.3430, -0.3038, -5.4073],
    [21.1133, -2.3948, 6.5147, -0.0509, -9.1177],
    [27.2497, -4.7118, 6.4911, -0.0300, -12.9970],
    [38.2336, -13.5991, 6.7844, 0.3425, -24.9311],
  ],
  [
    [2.0988, -0.0077, 8.3285, -0.4415, 0.0088],
    [4.1685, -0.0215, 8.2467, -0.2968, 0.3157],
    [8.2538, -0.0317, 8.2594, 0.0664, 1.0608],
    [12.4093, -0.0649, 8.3625, 0.4418, 1.2965],
    [16.6333, -0.0782, 8.6109, 0.4846, 2.5504],
    [25.4961, -0.1447, 9.0345, 0.3921, 2.6422],
    [34.4293, -0.4108, 9.2676, 0.1457, 1.2855],
    [53.2857, -3.1046, 8.7063, -0.5349, -5.4550],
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
