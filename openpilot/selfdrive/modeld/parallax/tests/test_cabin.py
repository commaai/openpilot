"""The driver camera's windows (vision/cabin.py, CabinViews in vision/sidenet.py): the picture, which frame of the camera it is from, and that the model goes on
without the camera. The shipped weights may not have the net: cabin_params() makes one of random numbers."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.common.transformations.orientation import rot_from_euler
from ..context.indexes import SIDE_REUSE, SOURCE_LAG
from ..context.runtime import Context
from ..heads import v4
from ..runner import ParallaxRunner
from ..vision import cabin, sidenet
from ..vision.side import FULL_RANGE
from .test_sidenet import side_params
from .test_v4 import side_inputs

SHAPE, FOCAL = (760, 1344), 425.25
RPY = np.radians([.6, -1.2, 2.3]).astype(np.float32)


@pytest.fixture
def with_cabin(monkeypatch):
  """the shipped weights with a net of random numbers on the wide picture and one on the windows"""
  r = np.random.default_rng(8)
  p = {k: v for k, v in v4.weights().items() if not k.startswith(('side_new.', 'side_cabin.'))} | side_params(wide=True)
  p |= {k.replace('side_new.', 'side_cabin.'): v[..., ::-1].copy() for k, v in side_params(wide=True).items()}
  p['side_new.raw'] = np.ones((1, 1), np.float32)
  p['side_cabin.read.where'] = r.normal(0, .05, (1, 1, 480, 64)).astype(np.float32)
  p['side_cabin.slot'], p['side_cabin.older'] = (r.normal(size=s).astype(np.float32) for s in ((1, 1, 1, 28), (1, 1, 7, 1, 28)))
  heads = p['read_where'].shape[1]
  p['read_where'] = r.normal(size=(1, heads, 8, 128 + 95 + 120)).astype(np.float32)
  wide = (heads + 5) * 36
  p['read_out.0.weight'], p['read_out.0.bias'] = np.ones((1, wide), np.float32), np.zeros((1, wide), np.float32)
  p['read_out.2.weight'] = r.normal(0, .01, (1, p['read_out.2.weight'].shape[1], wide)).astype(np.float32)
  monkeypatch.setattr(v4, 'weights', lambda: p)
  monkeypatch.setattr(v4, 'use_package', lambda *_: None)
  return p


def test_picture_matches_its_definition():
  """every pixel from its direction: the fisheye's place, then the four neighbours by their weights, at 1/32 pixel"""
  luma = np.random.default_rng(1).integers(0, 256, SHAPE, np.uint8)
  luma[:, :700] = np.linspace(0, 255, 700)   # smooth where the left half is
  windows = cabin.CabinWindows()
  windows.calibrate(RPY, FOCAL, SHAPE)
  got = windows.extract(luma)
  full = FULL_RANGE[luma].astype(float)
  half = np.floor(full.reshape(380, 2, 672, 2).mean((1, 3)) + .5)
  rot, checked = rot_from_euler(RPY.astype(float)), 0
  for c, r, n, m, azimuth, elevation, ppd in cabin.BLOCKS:
    for row, col in ((r, c), (r + m - 1, c + n - 1), (r + m // 2, c + n // 3), (r + 5, c + n - 9)):
      a, e = np.radians(azimuth - (col - c + .5) / ppd), np.radians(elevation - (row - r + .5) / ppd)
      forward, right, down = rot @ (np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), -np.sin(e))
      far = FOCAL * np.arccos(-forward) / np.hypot(right, down)
      x, y, image = SHAPE[1] / 2 - .5 - far * right, SHAPE[0] / 2 - .5 + far * down, full
      if ppd != 6.5:
        x, y, image = x / 2 - .25, y / 2 - .25, half
      x, y = round(x * 32) / 32, round(y * 32) / 32
      i, j = int(np.floor(y)), int(np.floor(x))
      want = sum(image[i + dy, j + dx] * abs(1 - dy - (y - i)) * abs(1 - dx - (x - j)) for dy in (0, 1) for dx in (0, 1)
                 if 0 <= i + dy < image.shape[0] and 0 <= j + dx < image.shape[1])
      assert abs(int(got[row, col]) - want) <= .51, (row, col)
      checked += 1
  assert checked == 20 and got.std() > 20


def test_outside_of_the_image_is_black_and_the_tables_follow_the_calibration():
  luma, windows = np.full(SHAPE, 235, np.uint8), cabin.CabinWindows()
  windows.calibrate(np.radians([0., 60., 0.]), FOCAL, SHAPE)
  assert set(np.unique(windows.extract(luma))) >= {0, 255}
  windows.calibrate(RPY, FOCAL, SHAPE)
  tables = windows.tables
  windows.calibrate(RPY.copy(), FOCAL, SHAPE)
  assert windows.tables is tables and (windows.extract(luma)[20:60] == 255).all()


class Camera:
  """a driver camera whose picture of frame f is full of grey f"""
  def __init__(self, frames, connects=True):
    self.frames, self.connects, self.frame_id = list(frames), connects, -1

  def is_connected(self):
    return self.connects

  def connect(self, wait):
    return self.connects

  def recv(self, timeout_ms):
    if not self.frames:
      return None
    f = self.frames.pop(0)
    self.frame_id = f
    return SimpleNamespace(data=np.full(SHAPE[0] * 1408, f, np.uint8), stride=1408, width=SHAPE[1], height=SHAPE[0])


@pytest.fixture
def views(with_cabin, monkeypatch):
  monkeypatch.setattr(sidenet, 'CABIN_WAIT', .01)
  v = sidenet.CabinViews(Path('/none'), '', client=Camera([]))
  v.seen = []
  run = v.net.run
  v.net.run = lambda pictures: (v.seen.append(pictures[:, 40, 50].tolist()), run(pictures))[1]
  return v


def test_the_pictures_are_of_the_frame(views, with_cabin):
  grey = lambda f: int(FULL_RANGE[f])   # noqa: E731
  views.client = Camera(range(98, 120))
  assert not views.run(np.zeros(sidenet.CABIN_JOB, np.uint8)).any() and len(views.client.frames) == 22   # the warm-up does not touch the camera
  for f in (100, 106, 107, 110):
    out = views.run(sidenet.cabin_job(f, RPY, FOCAL))
    assert out[0] == 1 and out.shape == (1 + sidenet.answer_size(sidenet.cabin_weights(with_cabin)),) and out.dtype == np.float32
  # the frame's own, the one 10 and the one 4 frames before, black where there is none
  assert views.seen == [[grey(100), 0, 0], [grey(106), 0, 0], [grey(107), 0, 0], [grey(110), grey(100), grey(106)]]
  # the camera is ahead: no picture of an old frame, and the newer one is kept for its own frame
  assert not views.run(sidenet.cabin_job(109, RPY, FOCAL)).any()
  assert views.run(sidenet.cabin_job(111, RPY, FOCAL))[0] == 1
  assert views.seen[-1] == [grey(111), 0, grey(107)]


@pytest.mark.parametrize('camera', (Camera([]), Camera([], connects=False), Camera([1, 2, 3])), ids=('silent', 'away', 'behind'))
def test_no_picture_no_answer(views, camera):
  views.client = camera
  out = views.run(sidenet.cabin_job(50, RPY, FOCAL))
  assert not out.any() and not views.seen
  views.client = Camera([51])   # it comes back
  assert views.run(sidenet.cabin_job(51, RPY, FOCAL))[0] == 1
  views.client = Camera([0, 1, 2])   # the cameras start again: their numbers too
  assert views.run(sidenet.cabin_job(2, RPY, FOCAL))[0] == 1


def test_gpu_net_matches_its_definition(views, with_cabin):
  w = sidenet.cabin_weights(with_cabin)
  x = np.random.default_rng(2).integers(0, 256, (3, 80, 384), np.uint8)
  np.testing.assert_allclose(sidenet.GpuSideNet(Path('/none'), '', sidenet.cabin_weights).run(x), sidenet.SideNet(w)(x), atol=1e-4)
  assert sidenet.looks(w) == 120 == v4.CABIN_CELLS


def test_head(with_cabin):
  head = v4.V4Head()
  args, delta = side_inputs(0)
  size = sidenet.answer_size(sidenet.cabin_weights(with_cabin))
  r = np.random.default_rng(3)
  answers = [r.normal(size=size).astype(np.float32) for _ in range(8)]
  plain_out = head.predict(*args, delta=delta)
  # without a picture in any slot: the head without the driver camera, exactly
  np.testing.assert_array_equal(head.predict(*args, delta=delta, cabin=[None] * 8), plain_out)
  out = head.predict(*args, delta=delta, cabin=answers)
  assert not np.array_equal(out, plain_out)
  j = int(np.flatnonzero(args[8])[-1])
  # without the newest slot's too: no driver camera at all
  np.testing.assert_array_equal(head.predict(*args, delta=delta, cabin=[None, *answers[1:]]), plain_out)
  if j:
    some = list(answers)
    some[j] = None
    assert not np.array_equal(head.predict(*args, delta=delta, cabin=some), out)
  # the root term comes from the newest slot only
  if j:
    other = [a.copy() for a in answers]
    other[j][:head.params['side_cabin.root.weight'].shape[1]] += 1.
    np.testing.assert_array_equal(head.predict(*args, delta=delta, cabin=other), out)
  bad = answers[0].copy()
  bad[5] = np.nan
  for wrong in (answers[:7], [answers[0][1:], *answers[1:]], [bad, *answers[1:]]):
    with pytest.raises(ValueError):
      head.predict(*args, delta=delta, cabin=wrong)


class Net:
  def __init__(self):
    self.sent, self.can = [], True

  def collect(self):
    return (self.sent[-1][1], np.float32(self.sent[-1][1])) if self.sent and self.sent[-1][1] != 13 else None   # frame 13 has no picture

  def free(self):
    return self.can

  def enqueue(self, job, frame_id):
    self.sent.append((job, frame_id))


def test_the_answers_are_for_the_frame_of_the_forecast():
  runner = ParallaxRunner(context=Context(), heads=SimpleNamespace(params={}))
  runner.cabin_net = Net()
  for f in range(10, 16):
    runner.prepare_cabin(f, sidenet.cabin_job(f, RPY, FOCAL))
    want = f - SOURCE_LAG
    assert runner.context.last_of(runner.context.cabin_answers, want) == (None if f == 10 else 12 if want == 13 else want)
  assert runner.cabin_net.sent[0][0].view(np.float64)[0] == 10
  assert runner.context.last_of(runner.context.cabin_answers, 14 + SIDE_REUSE + 1) is None
  runner.reset()
  assert not runner.context.cabin_answers
