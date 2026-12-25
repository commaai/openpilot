"""Side view (wide camera strips at the head's 8 history slots): the head against its PyTorch network, the per-frame token store,
the strip sampler and modeld's side path."""
import hashlib
from types import SimpleNamespace

import numpy as np

from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.selfdrive.modeld import modeld
from ..context.runtime import SOURCE_LAG
from ..heads.edge import LAYERS
from ..heads.geometry import from_grid, make_cells
from ..heads.head import Head
from ..runner import ParallaxRunner
from ..vision.side import FULL_RANGE, SIZE, SideStrips
from ..vision.taps import WIDTH
from .test_head import fixture

# armc.SideHistoryWide (W/park54/fov/fixed/armc.py) with the packaged weights, seed-4242 strips at every slot (side_refs.py)
SIDE_REFERENCE = [
  [-0.32444122433662415, -2.7008094787597656, -0.8885446190834045, -0.982865035533905, 0.07293007522821426, -2.1354613304138184],
  [-0.9405257701873779, -2.2059926986694336, -1.357006549835205, -0.5209400057792664, -2.414433479309082, -5.77468204498291],
  [-0.4175519645214081, 2.8917856216430664, 1.881614089012146, 0.06928101927042007, 0.17028500139713287, 3.2385940551757812],
]
# the same network with black strips at every slot (no wide camera)
BLACK_REFERENCE = [
  [-0.3202972412109375, -2.7235138416290283, -0.9001145958900452, -0.9888741374015808, 0.07537678629159927, -2.1523916721343994],
  [-0.9368695616722107, -2.1689298152923584, -1.3448593616485596, -0.5220453143119812, -2.4272375106811523, -5.789246559143066],
  [-0.41869527101516724, 2.908259630203247, 1.8896682262420654, 0.06862153112888336, 0.17015932500362396, 3.25335955619812],
]


def strips(seed=4242):
  return np.random.RandomState(seed).randint(0, 256, size=(8, 2, 2, 80, 80)).astype(np.uint8)


def args_for(case):
  base, raw, early, delta = fixture(case)
  cells = make_cells(early, np.stack([from_grid(g) for g in raw]), delta)
  return (*base[:-1], cells[0], base[-1]), delta


def test_side_forecast():
  head = Head()
  assert head.side is not None
  s = strips()
  for case in range(3):
    args, delta = args_for(case)
    tokens = [head.side.tokens(s[j]) for j in range(8)]
    actual = head.predict(*args, side_tokens=tokens, delta=delta)
    np.testing.assert_allclose(actual, SIDE_REFERENCE[case], atol=.0002, rtol=.0001)
    # no tokens at all and no token at any slot are both the black-strip network
    black = head.predict(*args, side_tokens=None, delta=delta)
    np.testing.assert_allclose(black, BLACK_REFERENCE[case], atol=.0002, rtol=.0001)
    np.testing.assert_array_equal(head.predict(*args, side_tokens=[None] * 8, delta=delta), black)
    # one slot without tokens reads black strips there only
    partial = list(tokens)
    partial[3] = None
    expected = list(tokens)
    expected[3] = head.side.tokens(np.zeros((2, 2, 80, 80), np.uint8))
    np.testing.assert_array_equal(head.predict(*args, side_tokens=partial, delta=delta), head.predict(*args, side_tokens=expected, delta=delta))


def test_strips():
  cam = DEVICE_CAMERAS[('mici', 'os04c10')].wide_road
  side = SideStrips(cam.intrinsics)
  luma = np.full((cam.height, cam.width), 200, np.uint8)
  side.calibrate(np.array([0., -.025, .025]))
  out = side.extract(luma)
  assert out.shape == (2, SIZE, SIZE) and out.dtype == np.uint8
  # inside the sensor the flat image stays flat (in training's full-range luma); the outer edge of each strip leaves the sensor: black
  assert (out[1, :, :20] == FULL_RANGE[200]).all() and (out[:, :, -1] == 0).any()
  grid = side.grid.copy()
  side.calibrate(np.array([0., -.025, .025]))
  assert side.grid is not None and np.array_equal(grid, side.grid)
  side.calibrate(np.array([0., -.025, .035]))
  assert not np.array_equal(grid, side.grid)


def test_the_table_stays_while_the_calibration_hardly_moves():
  """small steps of the live calibration: the same table and the same bytes; .02 deg away from the table's calibration, also in many small
  steps, a new table with the bytes of a fresh start"""
  cam, rng = DEVICE_CAMERAS[('mici', 'os04c10')].wide_road, np.random.default_rng(3)
  luma, rpy = rng.integers(0, 256, (cam.height, cam.width), dtype=np.uint8), np.array([0., .02, -.01])
  side = SideStrips(cam.intrinsics)
  side.calibrate(rpy)
  first, table = side.extract(luma, wide=True), side.table
  for k in range(1, 7):   # .003 deg a step, as in the car
    side.calibrate(rpy + [0., np.radians(.003) * k, 0.])
    same = side.extract(luma, wide=True)
    assert side.table is table and np.array_equal(same[0], first[0]) and np.array_equal(same[1], first[1])
  moved, fresh = rpy + [0., np.radians(.003) * 7, 0.], SideStrips(cam.intrinsics)
  side.calibrate(moved)
  fresh.calibrate(moved)
  got, want = side.extract(luma, wide=True), fresh.extract(luma, wide=True)
  assert side.table is not table and np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])


def test_encoder_matches_plain_conv():
  # the matmul encoder against the direct sum over kernel taps
  enc = Head().side
  for pair in (strips()[0], np.zeros((2, 2, 80, 80), np.uint8), np.full((2, 2, 80, 80), 255, np.uint8)):
    x = pair.astype(float)
    x = (x - x.mean(axis=(-1, -2), keepdims=True)) / (x.std(axis=(-1, -2), keepdims=True, ddof=1) + 4.)
    x = np.stack([x[:, 0, :, ::-1], x[:, 1]]).transpose(0, 2, 3, 1)
    for i, (conv, (k, stride, pad)) in enumerate(zip(enc.convs, LAYERS, strict=True)):
      weight = conv.weight.reshape(k, k, x.shape[-1], -1)
      x = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
      out = conv.out_size
      x = conv.bias + sum(x[:, dy:dy + stride * out:stride, dx:dx + stride * out:stride] @ weight[dy, dx] for dy in range(k) for dx in range(k))
      if i < 3:
        x = x / (1. + np.exp(-x))
    np.testing.assert_allclose(enc.tokens(pair), x.reshape(50, -1) + enc.position, atol=1e-4)


def test_strips_are_those_of_training():
  """the hashes are of the training code's strips (OpenCV: full range, resize INTER_AREA, warpPerspective) of the same pictures. night: a picture
  of a few grey levels, where one level of rounding is a large part of its spread"""
  cam, rng = DEVICE_CAMERAS[('mici', 'os04c10')].wide_road, np.random.default_rng(7)
  side, rpys = SideStrips(cam.intrinsics), ([0., 0., 0.], [.01, .06, -.05], [0., -.09, .08])
  for levels, want in (((0, 256), ('ed9d02ab3fd5f1b8', '54a30e9492cdf94a', '50f28f4d2684d303')),
                       ((14, 24), ('8ce8aa162a87dde9', '3d592a275cf5aeec', '1969551919d82894'))):
    luma = rng.integers(*levels, (cam.height, cam.width), dtype=np.uint8)
    for rpy, sha in zip(rpys, want, strict=True):
      side.calibrate(np.array(rpy))
      assert hashlib.sha256(side.extract(luma).tobytes()).hexdigest()[:16] == sha


def test_the_wide_picture_is_that_of_training():
  """as above, against training's fov/widestrip.py (cv2.remap). The strips cut beside it stay the same"""
  cam, rng = DEVICE_CAMERAS[('mici', 'os04c10')].wide_road, np.random.default_rng(7)
  side, rpys = SideStrips(cam.intrinsics), ([0., 0., 0.], [.01, .06, -.05], [0., -.09, .08])
  for levels, want in (((0, 256), ('36ac9987be416f31', '3deda402e7f26ab7', '21da0dfb33e85f91')),
                       ((14, 24), ('abfcd971bd9470eb', 'd90e42b5257a6c3f', '25ff8fddff371dc3'))):
    luma = rng.integers(*levels, (cam.height, cam.width), dtype=np.uint8)
    for rpy, sha in zip(rpys, want, strict=True):
      side.calibrate(np.array(rpy))
      strips, wide = side.extract(luma, wide=True)
      assert wide.shape == (SIZE, 304) and hashlib.sha256(wide.tobytes()).hexdigest()[:16] == sha
      assert np.array_equal(strips, side.extract(luma))


def test_full_range_map():
  # PyAV 'gray' (training) on limited-range luma: (Y - 16) * 255 / 219, rounded and clipped
  assert FULL_RANGE[16] == 0 and FULL_RANGE[235] == 255 and FULL_RANGE[0] == 0 and FULL_RANGE[255] == 255 and FULL_RANGE[126] == 128


def drive(prepare, frames=60):
  """the runner over synthetic Big rows with modeld's side path; returns the last forecast and the context."""
  cam = DEVICE_CAMERAS[('mici', 'os04c10')].wide_road
  stride = cam.width + 32
  rng = np.random.default_rng(5)
  row = np.zeros(WIDTH, np.float32)
  runner, side = ParallaxRunner(), SideStrips(cam.intrinsics)
  forecast = None
  for i in range(frames):
    buf = SimpleNamespace(data=rng.integers(0, 256, (cam.height, stride), dtype=np.uint8), stride=stride, height=cam.height, width=cam.width)
    prepare(i, runner, side, buf)
    forecast = runner.step_output(i, i * 50_000_000, 8.5, 0., False, False, row)
  return forecast, runner


def test_token_store(monkeypatch):
  """each source frame is encoded once while Big runs; the slots read the tokens of their own frames; step never encodes."""
  monkeypatch.setattr(modeld, 'SIDE_CUT_LIMIT', 10.)
  encoded, original = [], {}

  def normal(i, runner, side, buf):
    encode = original.setdefault('tokens', runner.heads.side.tokens)

    def counting(pair):
      encoded.append(i)
      return encode(pair)
    runner.heads.side.tokens = counting
    modeld.prepare_side(runner, side, np.zeros(3), buf, i)
    runner.heads.side.tokens = None  # not callable: step must not encode
  forecast, runner = drive(normal)
  assert encoded == list(range(SOURCE_LAG, 60))  # frame i encodes its source frame i - SOURCE_LAG
  ctx = runner.context
  tokens, _ = ctx.side_inputs
  assert tokens[0] is not None and all(t is None or t.shape == (50, 32) for t in tokens)
  # the current slot reads the source frame's tokens
  assert np.array_equal(tokens[0], ctx.side_tokens[ctx.source_frame])
  assert forecast is not None


def test_modeld_side_failures(monkeypatch):
  """a slow or failed side view never stops v3: that frame has no tokens and its slots read black strips."""
  monkeypatch.setattr(modeld, 'SIDE_CUT_LIMIT', 10.)

  def normal(i, runner, side, buf):
    modeld.prepare_side(runner, side, np.zeros(3), buf, i)

  def no_cut(i, runner, side, buf):
    if i == 59:
      side.extract = None
    normal(i, runner, side, buf)

  def slow(i, runner, side, buf):
    monkeypatch.setattr(modeld, 'SIDE_CUT_LIMIT', -1. if i == 59 else 10.)
    normal(i, runner, side, buf)

  reference, _ = drive(normal)
  for failure in (no_cut, slow):
    actual, runner = drive(failure)
    assert actual is not None, failure.__name__
    # frame 59 would have encoded its source frame: it has no tokens now, and its slot reads the frame before's tokens (not black strips)
    source = 59 - SOURCE_LAG
    assert source not in runner.context.side_tokens and source - 1 in runner.context.side_tokens, failure.__name__
    assert runner.context.side_inputs[0][0] is runner.context.side_tokens[source - 1], failure.__name__
  without, _ = drive(lambda *_: None)
  assert not np.array_equal(reference.prediction, without.prediction)
