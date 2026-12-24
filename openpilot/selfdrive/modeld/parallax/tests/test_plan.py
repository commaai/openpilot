"""The head's own plan: its values, that it leaves the driving outputs and controls alone, and that the UI falls back safely."""
import multiprocessing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.modeld.parallax.heads import head as head_module
from openpilot.selfdrive.modeld.parallax.heads.geometry import from_grid, make_cells
from openpilot.selfdrive.modeld.parallax.plan_view import PlanView, format_views, next_view, parse_views
from openpilot.selfdrive.modeld.parallax.runner import PLAN_REFERENCE as BIG_PLAN_POINT, Forecast, ParallaxRunner
from openpilot.selfdrive.modeld.parallax.tests.test_can import replay_can
from openpilot.selfdrive.modeld.parallax.tests.test_head import fixture
from openpilot.selfdrive.modeld.parallax.tests.test_modeld import simulated_messages

HORIZONS = [0.25, 0.5, 1., 1.5, 2., 3., 4., 6.]
SPEED = 8.5
# x, y, speed, accel, heading at HORIZONS for the three test_head fixtures at 8.5 m/s, from the packaged head
PLAN_REFERENCE = [
  [
    [2.0991, -0.0078, 8.2951, -0.7543, -0.9739],
    [4.1470, -0.0378, 8.1407, -0.5584, -2.1685],
    [8.1657, -0.1852, 7.9346, 0.0121, -4.6326],
    [12.1649, -0.4569, 8.0407, 0.4367, -5.5349],
    [16.2693, -0.7641, 8.4008, 0.4988, -5.4469],
    [24.8941, -1.2705, 8.8715, 0.4152, -2.5202],
    [34.2352, -1.5162, 9.2174, 0.2144, 1.6758],
    [53.7424, -0.9953, 8.9118, -0.3992, -2.3943],
  ],
  [
    [2.0855, -0.0016, 8.2317, -1.0675, -0.6619],
    [4.1088, -0.0079, 7.9403, -0.9556, -1.5093],
    [7.9727, -0.0833, 7.4021, -0.9357, -3.8779],
    [11.6013, -0.1393, 6.9619, -0.8163, -5.8799],
    [14.9515, -0.3323, 6.5839, -0.8655, -7.7541],
    [21.3196, -0.9227, 5.9017, -0.6273, -9.7779],
    [26.8110, -1.4342, 5.2294, -0.3574, -8.6167],
    [38.1746, -2.1051, 4.8739, -0.0313, -9.0050],
  ],
  [
    [2.0899, -0.0108, 8.2655, -0.7219, -0.0154],
    [4.1369, -0.0310, 8.1067, -0.4944, 0.3088],
    [8.1497, -0.0677, 8.0455, 0.3258, 1.3870],
    [12.2673, -0.0862, 8.3424, 0.9093, 2.4810],
    [16.6160, -0.1168, 9.1042, 1.1537, 3.0152],
    [26.3826, -0.0756, 10.2100, 0.9846, 3.6152],
    [37.0655, -0.3204, 11.1392, 0.5925, 3.2203],
    [60.6023, -0.5407, 11.7452, 0.2842, -5.1188],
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


def test_plan_with_real_speeds():
  """logged frames of a fit whose plan holds the real speeds (path_own_speed.npz: the net's plan outputs, the measured speed, and the path
  that the training code makes of them): the car makes the same path"""
  with np.load(Path(__file__).with_name("path_own_speed.npz")) as z:
    frames = {k: z[k] for k in z.files}
  model = head_module.Head()
  model.params = model.params | {k: frames[k] for k in ("plan_mean", "plan_std", "plan_horizons")} | {"plan_own_speed": np.ones(1, np.float32)}
  for plan, speed, expected in zip(frames["plan"], frames["speed"], frames["path"], strict=True):
    model.plan = plan
    path = model.path(speed)
    np.testing.assert_array_equal(path[:, 0], frames["plan_horizons"])
    np.testing.assert_allclose(path[:, 1:], expected, atol=2e-4)
    # another measured speed moves every speed by the same amount and changes nothing else but the distance
    faster = model.path(speed + 3.)
    np.testing.assert_allclose(faster[:, 3] - path[:, 3], 3., atol=1e-4)
    np.testing.assert_array_equal(faster[:, [2, 4, 5]], path[:, [2, 4, 5]])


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


TIME_10S = [0.25, 0.5, 1., 1.5, 2., 3., 4., 6., 8., 10.]
DISTANCES = [5., 10., 20., 30., 45., 60., 80., 100., 150., 200.]


def full_plan(speed, curve=0.):
  """A 10 s time plan and a distance plan at constant speed on a curve of this curvature (1/m, + right)."""
  def on_curve(s):
    if curve == 0.:
      return s, np.zeros_like(s)
    return np.sin(curve * s) / curve, (1. - np.cos(curve * s)) / curve

  t, d = np.array(TIME_10S), np.array(DISTANCES)
  x, y = on_curve(speed * t)
  dx, dy = on_curve(d)
  time_to = d / speed if speed > 0 else np.full_like(d, 1e3)
  return SimpleNamespace(t=t.tolist(), x=x.tolist(), y=y.tolist(), accel=[.3] * 10, distance=d.tolist(), distanceX=dx.tolist(),
                         distanceY=dy.tolist(), distanceHeading=np.degrees(curve * d).tolist(), distanceTime=time_to.tolist())


def plan_view_checks():
  from openpilot.selfdrive.ui.onroad.model_renderer import DISTANCE_VIEW_MIN, DISTANCE_VIEW_TIME, PARALLAX_PATH_POINTS, ModelRenderer
  from openpilot.selfdrive.ui.ui_state import ui_state

  def drawn(plan, view):
    renderer = renderer_with_big_path(ModelRenderer)
    renderer._plan_view = view
    renderer._use_parallax_plan(plan)
    return renderer._path.raw_points

  plan = full_plan(10., curve=.01)
  # a 6 s plan with no distance plan (heads up to v3.10): drawn to its end in either view
  cut = SimpleNamespace(t=plan.t[:8], x=plan.x[:8], y=plan.y[:8], accel=plan.accel[:8], distance=[], distanceX=[], distanceY=[],
                        distanceHeading=[], distanceTime=[])
  np.testing.assert_allclose(drawn(cut, PlanView.TIME)[-1, :2], [plan.x[7], plan.y[7]], atol=1e-4)
  # time view: the whole time plan, to the 10 s point
  np.testing.assert_allclose(drawn(plan, PlanView.TIME)[-1, :2], [plan.x[9], plan.y[9]], atol=1e-4)
  # distance plan: as far as the car gets in DISTANCE_VIEW_TIME, on the right for a right curve, like the time plan
  points = drawn(plan, PlanView.DISTANCE)
  assert points.shape == (PARALLAX_PATH_POINTS, 3)
  arc = .01 * 10. * DISTANCE_VIEW_TIME
  np.testing.assert_allclose(points[-1, :2], [np.sin(arc) / .01, (1. - np.cos(arc)) / .01], atol=.05)
  assert (points[1:, 1] > 0).all()
  np.testing.assert_allclose(np.interp(30., points[:, 0], points[:, 1]), np.interp(30., plan.x, plan.y), atol=.1)
  # stopped: the time plan has no length, the distance plan still shows the path ahead
  stopped = full_plan(0., curve=-.02)
  assert drawn(stopped, PlanView.TIME)[:, 0].max() < 1e-6
  points = drawn(stopped, PlanView.DISTANCE)
  arc = -.02 * DISTANCE_VIEW_MIN
  np.testing.assert_allclose(points[-1, :2], [np.sin(arc) / -.02, (1. - np.cos(arc)) / -.02], atol=.05)
  assert points[-1, 1] < 0
  # no distance fields: the distance view draws the time plan
  np.testing.assert_array_equal(drawn(cut, PlanView.DISTANCE), drawn(cut, PlanView.TIME))

  # the view the settings pick applies at the next model frame, with no restart
  model = next(m.modelV2 for m, _ in simulated_messages() if len(m.modelV2.parallaxPlan.x))
  renderer = ModelRenderer()
  for view in (PlanView.DISTANCE, PlanView.TIME):
    ui_state.parallax_plan_view = view
    renderer._update_raw_points(model)
    assert renderer._plan_view == view

def test_plan_views():
  process = multiprocessing.get_context("spawn").Process(target=plan_view_checks)
  process.start()
  process.join(60)
  assert process.exitcode == 0


def test_distance_plan_points():
  heading = np.array([0., 0., 5., 10., 20.])
  distance = np.array([5., 10., 20., 30., 45.])
  forecast = SimpleNamespace(distance_plan=np.column_stack((distance, np.zeros(5), np.zeros(5), np.ones(5))).astype(np.float32))
  # straight: x is the distance, the same as the time plan's points
  np.testing.assert_allclose(Forecast.ui_distance_plan(forecast)[:, 1], distance, atol=1e-4)
  # turning: x falls behind the distance, and the move to Big's plan point matches the time plan's
  forecast.distance_plan[:, 2] = heading
  ui = Forecast.ui_distance_plan(forecast)
  assert (ui[2:, 1] < distance[2:]).all() and (np.diff(ui[:, 1]) > 0).all()
  np.testing.assert_allclose(ui[:, 2], BIG_PLAN_POINT * np.sin(np.radians(heading)), atol=1e-5)


def test_plan_views_param():
  assert parse_views(None) == set()
  assert parse_views("1,x,9") == {PlanView.DISTANCE}
  assert parse_views(format_views(set(PlanView))) == set(PlanView)
  # the packaged head plans to 6 s and has no distance plan: no view
  runner = ParallaxRunner(heads=head_module.Head())
  assert runner.plan_views() == set()
  runner.heads.params = dict(runner.heads.params, plan_horizons=np.array(TIME_10S, np.float32))
  assert runner.plan_views() == {PlanView.TIME}


def test_next_view():
  # the settings row steps only through the views the model fills
  assert next_view(PlanView.TIME, set(PlanView)) == PlanView.DISTANCE
  assert next_view(PlanView.DISTANCE, set(PlanView)) == PlanView.TIME
  assert next_view(PlanView.DISTANCE, {PlanView.TIME}) == PlanView.TIME
  assert next_view(PlanView.TIME, {PlanView.TIME}) == PlanView.TIME
  assert next_view(PlanView.TIME, set()) == PlanView.TIME
