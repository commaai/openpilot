"""The V4 head's lane lines, road edges and leads: decoding, no effect on the driving outputs, modelV2.parallaxScene, and the road
view drawing them in place of the driving model's (only when on, and only lines / edges / leads)."""
import dataclasses
import multiprocessing
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.modeld.parallax.heads import v4
from openpilot.selfdrive.modeld.parallax.heads.v4 import LANE_REG, LANE_X, LEAD_T, V4Head
from openpilot.selfdrive.modeld.parallax.runner import ParallaxRunner
from openpilot.selfdrive.modeld.parallax.tests.test_modeld import simulated_messages
from openpilot.selfdrive.modeld.parallax.tests.test_plan import renderer_with_big_path
from openpilot.selfdrive.modeld.parallax.tests.test_v4 import inputs

PACKAGED = v4.weights   # the packaged loader, kept before a test patches it


def without_scene():
  return {k: v for k, v in PACKAGED().items() if not k.startswith(("lane_head.", "lead_head.", "lane_mean", "lane_std"))}


def test_packaged_head_has_a_scene():
  p = PACKAGED()
  assert p["lane_head.3.weight"].shape[1] == LANE_REG + 4 and p["lead_head.3.weight"].shape[1] == 3 * (1 + len(LEAD_T) * 4)
  m = V4Head()
  m.predict(*inputs(0))
  scene = m.scene(10.)
  assert scene["lane_y"].shape == (4, len(LANE_X)) and scene["edge_y"].shape == (2, len(LANE_X)) and scene["lead"].shape == (3, len(LEAD_T), 4)
  assert all(np.isfinite(v).all() for v in scene.values())
  assert ((scene["lane_prob"] >= 0) & (scene["lane_prob"] <= 1)).all() and (scene["lane_std"] > 0).all()


def test_scene_does_not_change_actions():
  with_scene = V4Head()
  with patch.object(v4, "weights", without_scene):
    plain = V4Head()
  for case in range(3):
    args = inputs(case)
    np.testing.assert_array_equal(plain.predict(*args), with_scene.predict(*args))
    np.testing.assert_array_equal(plain.path(10.), with_scene.path(10.))
    assert plain.scene(10.) is None


def test_scene_decode():
  m = V4Head()
  m.predict(*inputs(0))
  p = m.params
  lane = np.zeros(LANE_REG + 4, np.float32)
  lane[LANE_REG:] = (-10., 0., 10., 0.)
  lead = np.zeros((3, 1 + len(LEAD_T) * 4), np.float32)
  lead[0, 0], lead[0, 1:5] = 10., (.6, -.2, .1, -.5)   # first time point: 30 m, y -1 m, 1 m/s faster than ego, -1.5 m/s²
  m.scene_raw = (lane, lead.reshape(-1))
  scene = m.scene(12.)
  np.testing.assert_allclose(scene["lane_y"].ravel(), p["lane_mean"][:20], rtol=1e-6)
  np.testing.assert_allclose(scene["lane_std"].ravel(), np.exp(p["lane_mean"][20:40]), rtol=1e-5)
  np.testing.assert_allclose(scene["edge_y"].ravel(), p["lane_mean"][40:50], rtol=1e-6)
  np.testing.assert_allclose(scene["lane_prob"], 1. / (1. + np.exp(-np.array([-10., 0., 10., 0.]))), rtol=1e-6)
  np.testing.assert_allclose(scene["lead"][0, 0], (30., -1., 13., -1.5), rtol=1e-6)
  assert scene["lead_prob"][0] > .99 and abs(scene["lead_prob"][1] - .5) < 1e-6


SCENE = {"x": LANE_X.copy(), "lane_y": np.array([[-5.4] * 5, [-1.8] * 5, [1.8] * 5, [5.4] * 5], np.float32), "lane_std": np.full((4, 5), .1, np.float32),
         "lane_prob": np.array([.2, .9, .9, .2], np.float32), "edge_y": np.array([[-7.] * 5, [7.] * 5], np.float32),
         "edge_std": np.full((2, 5), .3, np.float32), "lead_prob": np.array([.9, .1, .1], np.float32),
         "lead": np.tile(np.array([25., -.5, 10., 0.], np.float32), (3, len(LEAD_T), 1))}


def test_scene_published(monkeypatch):
  step = ParallaxRunner.step

  def step_with_scene(self, *args, **kwargs):
    result = step(self, *args, **kwargs)
    return None if result is None else dataclasses.replace(result, scene=SCENE)

  monkeypatch.setattr(ParallaxRunner, 'step', step_with_scene)
  messages = [model.modelV2 for model, _ in simulated_messages()]
  with_plan = [m for m in messages if len(m.parallaxPlan.x)]
  assert len(with_plan) > 0
  for m in messages:
    # the scene comes with the head's plan: both from the same forecast
    assert (len(m.parallaxScene.x) > 0) == (len(m.parallaxPlan.x) > 0)
  for m in with_plan:
    s = m.parallaxScene
    np.testing.assert_allclose(s.x, LANE_X)
    np.testing.assert_allclose(s.laneLinesY, SCENE["lane_y"].ravel())
    np.testing.assert_allclose(s.roadEdgesY, SCENE["edge_y"].ravel())
    assert len(s.leads) == 3 and abs(s.leads[0].prob - .9) < 1e-6
    np.testing.assert_allclose(s.leads[0].t, LEAD_T)
    np.testing.assert_allclose(s.leads[0].x, [25.] * len(LEAD_T))
    # the driving model's own fields stay as they are
    assert len(m.laneLines) == 0 or all(len(line.y) for line in m.laneLines)


def scene_message():
  s = SCENE
  return SimpleNamespace(x=s["x"].tolist(), laneLinesY=s["lane_y"].ravel().tolist(), laneLineStds=s["lane_std"].ravel().tolist(),
                         laneLineProbs=s["lane_prob"].tolist(), roadEdgesY=s["edge_y"].ravel().tolist(), roadEdgeStds=s["edge_std"].ravel().tolist(),
                         leads=[])


def renderer_scene_checks():
  # the UI module starts raylib on import, keep that out of the test process
  from openpilot.selfdrive.ui.onroad.model_renderer import ModelRenderer

  renderer = renderer_with_big_path(ModelRenderer)
  x = np.linspace(0., 80., 33)
  for i, line in enumerate(renderer._lane_lines):
    line.raw_points = np.column_stack((x, np.full_like(x, -3. + 2. * i), np.full_like(x, .2))).astype(np.float32)
  for line in renderer._road_edges:
    line.raw_points = np.column_stack((x, np.zeros_like(x), np.full_like(x, .3))).astype(np.float32)
  renderer._use_parallax_scene(scene_message())
  for i, line in enumerate(renderer._lane_lines):
    np.testing.assert_allclose(line.raw_points[:, :2], np.column_stack((LANE_X, SCENE["lane_y"][i])), atol=1e-6)
    np.testing.assert_allclose(line.raw_points[:, 2], .2, atol=1e-6)   # the driving model's height
  np.testing.assert_allclose(renderer._road_edges[1].raw_points[:, 1], 7., atol=1e-6)
  np.testing.assert_allclose(renderer._lane_line_probs, SCENE["lane_prob"])
  np.testing.assert_allclose(renderer._road_edge_stds, [.3, .3])
  # a broken or empty scene: the driving model's lines stay
  before = renderer._lane_lines[0].raw_points.copy()
  renderer._use_parallax_scene(SimpleNamespace(x=[], laneLinesY=[], laneLineStds=[], laneLineProbs=[], roadEdgesY=[], roadEdgeStds=[], leads=[]))
  np.testing.assert_array_equal(renderer._lane_lines[0].raw_points, before)


def test_renderer_scene():
  process = multiprocessing.get_context("spawn").Process(target=renderer_scene_checks)
  process.start()
  process.join(60)
  assert process.exitcode == 0
