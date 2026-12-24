"""The newest history slot's own side net (vision/sidenet.py): the net, the pictures it gets, the frame its answer is for, and what the
head does without an answer. The shipped weights may not have the net: side_params() makes one of random numbers."""
import functools
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ..context.indexes import SIDE_LOOKS, SIDE_PAST, SIDE_REUSE, SOURCE_LAG
from ..context.runtime import Context
from ..heads import edge, v4
from ..runner import ParallaxRunner
from ..vision import sidenet
from .test_v4 import side_inputs, strips

FAKE = 'openpilot.selfdrive.modeld.parallax.tests.fake_side_net:FakeSideNet'
SHAPES = {'slot': (1, 1, 28), 'enc.net.0.weight': (32, 3, 5, 5), 'enc.net.0.bias': (32,), 'enc.net.2.weight': (48, 32, 3, 3), 'enc.net.2.bias': (48,),
          'enc.net.4.weight': (64, 48, 3, 3), 'enc.net.4.bias': (64,), 'enc.net.6.weight': (64, 64, 3, 3), 'enc.net.6.bias': (64,),
          'read.where': (1, 100, 64), 'read.inp.0.weight': (64,), 'read.inp.0.bias': (64,), 'read.inp.1.weight': (64, 64), 'read.inp.1.bias': (64,),
          'read.score.weight': (4, 64), 'read.score.bias': (4,), 'read.out.0.weight': (640,), 'read.out.0.bias': (640,),
          'read.out.1.weight': (256, 640), 'read.out.1.bias': (256,), 'cell.weight': (28, 64), 'cell.bias': (28,)}


@functools.cache
def side_params():
  r = np.random.default_rng(5)
  shapes = {**SHAPES, 'root.weight': (v4.weights()['summary.1.weight'].shape[1], 256)}
  return {f'side_new.{k}': (r.normal(0, .3 / max(1, np.prod(s[1:]))**.5, s) + ('norm' in k)).astype(np.float32)[None] for k, s in shapes.items()}


def token_params():
  """what each conv adds per side and channel (training: conv10s)"""
  r = np.random.default_rng(6)
  return {f'side_new.enc.token.{i}': r.normal(0, .3, (1, 2, c, 1, 1)).astype(np.float32) for i, c in enumerate((32, 48, 64, 64))}


@pytest.fixture
def with_net(monkeypatch):
  p = {k: v for k, v in v4.weights().items() if not k.startswith('side_new.')} | side_params()
  monkeypatch.setattr(v4, 'weights', lambda: p)
  return p


def plain(w, pictures):
  """the net from its definition, in float64 with direct sums"""
  x = pictures.astype(float)
  x = (x - 64) / 64 if 'raw' in w else (x - x.mean((-1, -2), keepdims=True)) / (x.std((-1, -2), keepdims=True, ddof=1) + 4.)
  x = np.stack([x[:, 0, :, ::-1], x[:, 1]])
  for i, (n, stride, pad) in enumerate(sidenet.CONVS):
    weight = w[f'enc.net.{n}.weight'].astype(float)
    k, x = weight.shape[-1], np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    size = (x.shape[-1] - k) // stride + 1
    x = sum(np.einsum('oc,schw->sohw', weight[:, :, a, b], x[:, :, a:a + stride * size:stride, b:b + stride * size:stride]) for a in range(k) for b in range(k))
    x = x + w[f'enc.net.{n}.bias'][:, None, None] + (w[f'enc.token.{i}'] if 'enc.token.0' in w else 0)
    x = x / (1 + np.exp(-x))

  def norm(n, y):
    return (y - y.mean(-1, keepdims=True)) / np.sqrt(y.var(-1, keepdims=True) + 1e-5) * w[n + '.weight'] + w[n + '.bias']

  def line(n, y):
    return y @ w[n + '.weight'].T + w[n + '.bias']

  def silu(y):
    return y / (1 + np.exp(-y))

  cells, seen = x.reshape(2, 64, 100).transpose(0, 2, 1), []
  for side in range(2):
    y = silu(line('read.inp.1', norm('read.inp.0', cells[side])) + w['read.where'][0])
    a = np.exp(line('read.score', y))
    seen += [((a[:, h] / a[:, h].sum())[:, None] * y).sum(0) for h in range(4)] + [y.max(0)]
  root = silu(line('read.out.1', norm('read.out.0', np.concatenate(seen)))) @ w['root.weight'].T
  small = np.stack([x[s, :, 2 * i:2 * i + 2, 2 * j:2 * j + 2].mean((1, 2)) for s in range(2) for i in range(5) for j in range(5)])
  return np.concatenate((root, (line('cell', small) + w['slot'][0]).ravel()))


@pytest.mark.parametrize('raw, token', ((False, False), (True, False), (False, True), (True, True)))
def test_net_matches_its_definition(raw, token):
  w = sidenet.side_weights(side_params() | ({'side_new.raw': np.ones((1, 1), np.float32)} if raw else {}) | (token_params() if token else {}))
  net, r = sidenet.SideNet(w), np.random.default_rng(1)
  for pictures in (r.integers(0, 256, sidenet.PICTURES, np.uint8), np.zeros(sidenet.PICTURES, np.uint8)):
    got = net(pictures)
    assert got.shape == (sidenet.answer_size(w),) and got.dtype == np.float32
    np.testing.assert_allclose(got, plain(w, pictures), atol=2e-5)


@pytest.mark.parametrize('token', (False, True))
def test_the_gpu_net_is_the_same(with_net, monkeypatch, token):
  if token:
    with_net.update(token_params())
  monkeypatch.setattr(v4, 'use_package', lambda *_: None)
  net, w = sidenet.GpuSideNet(Path('/none'), ''), sidenet.side_weights(with_net)
  pictures = np.random.default_rng(2).integers(0, 256, sidenet.PICTURES, np.uint8)
  np.testing.assert_allclose(net.run(pictures), plain(w, pictures), atol=1e-4)
  # with the numbers the same picture on the other side is another answer
  same = pictures.copy()
  same[:, 1] = same[:, 0, :, ::-1]
  cells = sidenet.SideNet(w)(same)[-sidenet.LOOKS * sidenet.CELL_OUT:].reshape(2, -1)
  assert np.allclose(cells[0], cells[1], atol=1e-5) != token


def test_raw_pixels(with_net):
  """the marker of the weights file turns both nets of the side view to (brightness - 64) / 64: a light at one edge of the picture does
  not change the tokens far away from it"""
  dark = np.random.default_rng(3).integers(0, 40, (2, 2, 80, 80), np.uint8)
  light = dark.copy()
  light[:, 1, :, 70:] = 255
  assert np.array_equal(edge.scale(np.array([[[[0, 64, 128]]]], np.uint8), True), [[[[-1., 0., 1.]]]])
  for raw in (False, True):
    if raw:
      with_net['side_new.raw'] = np.ones((1, 1), np.float32)
    side = v4.V4Head().side
    a, b = (side.tokens(x)[25:].reshape(5, 5, -1)[:, :2] for x in (dark, light))
    assert np.allclose(a, b, atol=1e-6) == raw


def test_pictures():
  c = Context()
  assert c.side_pictures(100) is None
  frames = {f: np.full((2, 80, 80), f, np.uint8) for f in range(100, 112)}
  for f, x in frames.items():
    c.add_strips(f, x)
  assert SIDE_LOOKS == (0, 10, 4)   # the order the net was trained with
  assert c.side_pictures(110)[:, 0, 0, 0].tolist() == [110, 100, 106]
  # as in training: without the older frame its own strip again, without the .2 s one black
  assert c.side_pictures(105)[:, 0, 0, 0].tolist() == [105, 105, 101]
  assert c.side_pictures(103)[:, 0, 0, 0].tolist() == [103, 103, 0]


def test_head_reads_the_answer(with_net):
  head = v4.V4Head()
  assert head.has_side_net
  s = strips()
  tokens = [head.side.tokens(x) for x in s]
  width = with_net['side_new.root.weight'].shape[1]
  answer = sidenet.SideNet(sidenet.side_weights(with_net))(np.stack((*s[0], s[1, 0])))
  args, delta = side_inputs(0)
  out = head.predict(*args, side_tokens=tokens, delta=delta, side_answer=answer)
  # the small net's tokens of slot 0 are not read; the root term and the look cells are
  np.testing.assert_array_equal(out, head.predict(*args, side_tokens=[None, *tokens[1:]], delta=delta, side_answer=answer))
  for part in (slice(0, width), slice(width, None)):
    other = answer.copy()
    other[part] += .5
    assert not np.array_equal(out, head.predict(*args, side_tokens=tokens, delta=delta, side_answer=other))
  # no answer: the head without any side view
  np.testing.assert_array_equal(head.predict(*args, side_tokens=tokens, delta=delta), head.predict(*args))
  with pytest.raises(ValueError):
    head.predict(*args, side_tokens=tokens, delta=delta, side_answer=answer[1:])


def test_the_process_makes_the_small_encoders_tokens(with_net, monkeypatch):
  """the tokens of the older history slots from the process are those of the head's own encoder, bit for bit, for every source frame, and the
  runner makes none itself"""
  monkeypatch.setattr(v4, 'use_package', lambda *_: None)
  here, there = (ParallaxRunner(context=Context(), heads=v4.V4Head()) for _ in range(2))
  views = sidenet.SideViews(Path('/none'), '')

  class InProcess(Net):
    encodes = True
    done = None

    def enqueue(self, pictures, frame_id):
      out, n = views.run(pictures), sidenet.answer_size(sidenet.side_weights(with_net))
      self.done = frame_id, out[:n], out[n:].reshape(sidenet.LOOKS, edge.C)

    def collect(self, timeout=0.):
      return self.done

  there.side_net = InProcess()
  monkeypatch.setattr(there.heads.side, 'tokens', None)
  r = np.random.default_rng(4)
  for f in range(200, 216):
    cut = r.integers(0, 256, (2, 80, 80), np.uint8)
    here.prepare_side(f, cut)
    there.prepare_side(f, cut)
    want, got = here.context.slot_tokens(f - SOURCE_LAG), there.context.slot_tokens(f - SOURCE_LAG)
    assert (want is None) == (got is None) == (f == 200)
    if want is not None:
      np.testing.assert_array_equal(want, got)
      np.testing.assert_allclose(here.context.answer_of(f - SOURCE_LAG), there.context.answer_of(f - SOURCE_LAG), atol=1e-4)


class Net:
  """answers in the next frame, the frames in late one frame later still"""
  encodes = False

  def __init__(self):
    self.late, self.sent = [], []

  def free(self):
    return True

  def enqueue(self, pictures, frame_id):
    self.sent.append(frame_id)

  def collect(self, timeout=0.):
    done = [f for f in self.sent if f not in self.late]
    self.sent = [f for f in self.sent if f in self.late]
    self.late = [f for f in self.late if f not in self.sent]
    return (done[-1], np.float32(done[-1]), None) if done else None


def test_the_answer_is_for_the_frame_of_the_forecast(with_net):
  runner = ParallaxRunner(context=Context(), heads=v4.V4Head())
  runner.side_net = Net()
  for f in range(50, 60):
    runner.prepare_side(f, np.full((2, 80, 80), f, np.uint8), encode=False)
    want = f - SOURCE_LAG
    assert runner.context.answer_of(want) == (want if want >= 50 else None)
  # one late answer: the forecast of that frame reads the one before; an answer older than SIDE_REUSE is not read
  runner.side_net.late = [60]
  runner.prepare_side(60, np.zeros((2, 80, 80), np.uint8), encode=False)
  runner.prepare_side(61, np.zeros((2, 80, 80), np.uint8), encode=False)
  assert runner.context.answer_of(60) == 59
  runner.side_net = None
  assert runner.context.answer_of(59 + SIDE_REUSE) == 59 and runner.context.answer_of(60 + SIDE_REUSE) is None
  runner.reset()
  assert runner.context.answer_of(59) is None


def wait(what, seconds=60.):
  end = time.monotonic() + seconds
  while not what():
    assert time.monotonic() < end
    time.sleep(.02)


def test_process(with_net):
  p = sidenet.SideProcess(FAKE, '0', env={})
  try:
    assert not p.free() and p.collect() is None   # modeld goes on while it loads
    wait(p.free)
    for f in range(3):
      p.enqueue(np.full(sidenet.PICTURES, f + 7, np.uint8), f)
      frame, answer, tokens = p.collect(5.)
      assert frame == f and (answer == f + 7).all()
      assert len(answer) == p.size and tokens.shape == (sidenet.LOOKS, edge.C) and (tokens == f + 7).all()
    first = p.worker
    first.proc.kill()
    first.proc.wait()
    p.enqueue(np.zeros(sidenet.PICTURES, np.uint8), 3)
    assert p.collect(1.) is None   # dead: no answer, no exception, a new process
    wait(p.free)
    assert p.worker is not first
    p.enqueue(np.full(sidenet.PICTURES, 9, np.uint8), 4)
    assert p.collect(5.)[0] == 4
    p.worker.proc.kill()
    p.worker.proc.wait()
    p.enqueue(np.zeros(sidenet.PICTURES, np.uint8), 5)
    p.collect(1.)
    p.thread.join(10.)
    assert p.worker is None and not p.free()   # one restart only
  finally:
    p.close()


def test_process_that_does_not_load_or_hangs(with_net):
  p = sidenet.SideProcess(FAKE, 'fail', env={})
  p.thread.join(60.)
  assert p.worker is None and not p.free() and p.collect() is None
  p.close()
  p = sidenet.SideProcess(FAKE, '30', env={})
  try:
    wait(p.free)
    first = p.worker
    p.enqueue(np.zeros(sidenet.PICTURES, np.uint8), 0)
    t = time.monotonic()
    assert p.free() and p.collect() is None and time.monotonic() - t < .05   # modeld never waits
    time.sleep(.6)
    assert not p.free() and p.worker is not first
  finally:
    p.close()


def test_history_weights_are_as_before():
  """weights without the net: the runner makes none"""
  if 'side_new.root.weight' in v4.weights():
    pytest.skip('the shipped weights have the net')
  assert ParallaxRunner(context=SimpleNamespace(), heads=v4.V4Head()).side_net is None
  assert SIDE_PAST == SIDE_LOOKS[1] and Path(v4.WEIGHTS).exists()
