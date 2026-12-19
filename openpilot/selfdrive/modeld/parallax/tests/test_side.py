"""Side view: the head's edge term against its PyTorch network, the early-encoded tokens path, and the strip sampler."""
from types import SimpleNamespace

import numpy as np

from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.selfdrive.modeld import modeld
from ..heads.edge import LAYERS
from ..heads.geometry import from_grid, make_cells
from ..heads.head import Head
from ..runner import ParallaxRunner
from ..vision.side import SIZE, SideStrips
from ..vision.taps import WIDTH
from .test_head import fixture

# EdgeWide (W/park54/fov/edgenet.py, edge on) with the packaged weights, seed-4242 strips
EDGE_REFERENCE = [
  [-0.44388866424560547, -1.045891284942627, -0.28546491265296936, -0.8477608561515808, 0.41207268834114075, -1.3013134002685547],
  [-1.2441654205322266, -3.3446807861328125, -1.4034700393676758, -0.5497507452964783, -1.821869134902954, -7.456809997558594],
  [-0.2705000340938568, 0.08725222200155258, 0.31418919563293457, 0.151778444647789, 0.6947594881057739, 1.2481350898742676],
]

def side():
  return np.random.RandomState(4242).randint(0, 256, size=(2, 2, 80, 80)).astype(np.uint8)


def args_for(case):
  base, raw, early, delta = fixture(case)
  cells = make_cells(early, np.stack([from_grid(g) for g in raw]), delta)
  return (*base[:-1], cells[0], base[-1])


def test_edge_forecast():
  head = Head()
  assert head.edge is not None
  for case, expected in enumerate(EDGE_REFERENCE):
    args = args_for(case)
    actual = head.predict(*args, side=side())
    np.testing.assert_allclose(actual, expected, atol=.0002, rtol=.0001)
    # tokens encoded early (as modeld does while the GPU runs) give the same forecast
    np.testing.assert_array_equal(head.predict(*args, side_tokens=head.edge.tokens(side())), actual)
    assert head.side_used
    # without strips the head runs without the side term (offline tools)
    head.predict(*args)
    assert not head.side_used


def test_strips():
  cam = DEVICE_CAMERAS[('mici', 'os04c10')].wide_road
  strips = SideStrips(cam.intrinsics)
  luma = np.full((cam.height, cam.width), 200, np.uint8)
  strips.calibrate(np.array([0., -.025, .025]))
  out = strips.extract(luma)
  assert out.shape == (2, SIZE, SIZE) and out.dtype == np.uint8
  # inside the sensor the flat image stays flat; the outer edge of each strip leaves the sensor: black there
  assert (out[1, :, :20] == 200).all() and (out[:, :, -1] == 0).any()
  grid = strips.grid.copy()
  strips.calibrate(np.array([0., -.025, .025]))
  assert strips.grid is not None and np.array_equal(grid, strips.grid)
  strips.calibrate(np.array([0., -.025, .035]))
  assert not np.array_equal(grid, strips.grid)


def test_encoder_matches_plain_conv():
  # the matmul encoder against the direct sum over kernel taps
  edge = Head().edge
  for strips in (side(), np.zeros((2, 2, 80, 80), np.uint8), np.full((2, 2, 80, 80), 255, np.uint8)):
    x = strips.astype(float)
    x = (x - x.mean(axis=(-1, -2), keepdims=True)) / (x.std(axis=(-1, -2), keepdims=True, ddof=1) + 4.)
    x = np.stack([x[:, 0, :, ::-1], x[:, 1]]).transpose(0, 2, 3, 1)
    for i, (conv, (k, stride, pad)) in enumerate(zip(edge.convs, LAYERS, strict=True)):
      weight = conv.weight.reshape(k, k, x.shape[-1], -1)
      x = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
      out = conv.out_size
      x = conv.bias + sum(x[:, dy:dy + stride * out:stride, dx:dx + stride * out:stride] @ weight[dy, dx] for dy in range(k) for dx in range(k))
      if i < 3:
        x = x / (1. + np.exp(-x))
    np.testing.assert_allclose(edge.tokens(strips), x.reshape(50, -1) + edge.position, atol=1e-4)


def test_strips_match_direct_sampling():
  cam = DEVICE_CAMERAS[('mici', 'os04c10')].wide_road
  strips = SideStrips(cam.intrinsics)
  luma = np.random.default_rng(7).integers(0, 256, (cam.height, cam.width), dtype=np.uint8)
  half = np.floor(luma.reshape(cam.height // 2, 2, cam.width // 2, 2).astype(float).mean(axis=(1, 3)) + .5)
  padded = np.pad(half, 400)  # 0 outside the image
  for rpy in ([0., 0., 0.], [.01, .06, -.05], [0., -.09, .08]):
    strips.calibrate(np.array(rpy))
    x, y = strips.grid[..., 0], strips.grid[..., 1]
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    x0, y0 = x0 + 400, y0 + 400
    expected = (padded[y0, x0] * (1 - fx) * (1 - fy) + padded[y0, x0 + 1] * fx * (1 - fy) +
                padded[y0 + 1, x0] * (1 - fx) * fy + padded[y0 + 1, x0 + 1] * fx * fy)
    np.testing.assert_array_equal(strips.extract(luma), np.floor(expected + .5).reshape(2, SIZE, SIZE))


def test_modeld_side_failures(monkeypatch):
  """A slow or failed side view never stops v3, and the head never encodes after Big is done."""
  cam = DEVICE_CAMERAS[('mici', 'os04c10')].wide_road
  stride = cam.width + 32
  frames = np.random.default_rng(5).integers(0, 256, (cam.height, stride), dtype=np.uint8)
  buf = SimpleNamespace(data=frames, stride=stride, height=cam.height, width=cam.width)
  row = np.zeros(WIDTH, np.float32)

  def drive(prepare):
    runner, strips = ParallaxRunner(), SideStrips(cam.intrinsics)
    encode = runner.heads.edge.tokens
    for i in range(36):
      runner.heads.edge.tokens = encode
      prepare(i, runner, strips)
      runner.heads.edge.tokens = None  # not callable: step must not encode
      forecast = runner.step_output(i, i * 50_000_000, 8.5, 0., False, False, row)
    return forecast.prediction, runner.heads.side_used

  def normal(i, runner, strips):
    modeld.prepare_side(runner, strips, np.zeros(3), buf, i)

  def no_encoder(i, runner, strips):
    if i == 35:
      runner.heads.edge.tokens = None
    normal(i, runner, strips)

  def no_cut(i, runner, strips):
    if i == 35:
      strips.extract = None
    normal(i, runner, strips)

  def slow(i, runner, strips):
    monkeypatch.setattr(modeld, 'SIDE_CUT_LIMIT', -1. if i == 35 else 10.)
    normal(i, runner, strips)

  def lost_frame(i, runner, strips):
    if i != 32:  # the source frame of the last step
      normal(i, runner, strips)

  monkeypatch.setattr(modeld, 'SIDE_CUT_LIMIT', 10.)
  without, used = drive(lambda *_: None)
  assert not used
  with_side, used = drive(normal)
  assert used and not np.array_equal(with_side, without)
  for failure in (no_encoder, no_cut, slow, lost_frame):
    actual, used = drive(failure)
    assert not used, failure.__name__
    np.testing.assert_array_equal(actual, without)
