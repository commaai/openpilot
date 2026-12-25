"""The net of the side view at the newest history slot (weights side_new.*): four convs on three pictures of each side strip, SIDE_LOOKS
frames apart, the left strip mirrored, so that one net serves both sides. It gives the head two things: a term of the root (a read of its
own over the 2 x 100 cells) and the slot's 50 look cells. Same network as training (fov/fixed/side_eff.py 'conv10t', on raw pixels 'conv10r').
Weights with enc.token ('conv10s') tell the net which side it sees: each conv adds the numbers of that side.
Wide weights ('wide10r', a read over 380 places): the same net on three wide pictures (vision/side.py), 58 deg left to 58 deg
right in one, in place of the two sides: 10 x 38 cells, the slot has 5 x 19 look cells. The older slots read the strips as before.

SideNet is the net in NumPy (offline replay, tests), GpuSideNet the same on the comma's GPU, SideProcess runs GpuSideNet in a process of
its own (n0worker.FrameWorker). modeld sends the pictures of frame f in frame f and reads the answer in frame f + 1, whose forecast
reads frame f (SOURCE_LAG), so the process has a whole frame of time and nothing is older than in training. The process also makes the
frame's tokens of the head's small encoder (heads/edge.py, the older history slots), from two of the same pictures: work that modeld's
own core has no time for (SideViews).

An answer that is late, or a process that died: the head reads the last good one for SIDE_REUSE frames, then no side view at all, as
the training rows without one. The process is started again once."""
import os
import threading
from pathlib import Path

import numpy as np

from openpilot.common.swaglog import cloudlog
from .n0worker import FrameWorker, N0WorkerError
from ..context.indexes import SIDE_LOOKS
from .side import WIDE_SIZE
from ..heads import edge, v4
from ..heads.edge import Conv, SIZE, _silu
from ..heads.head import WIDE_CELLS

CONVS = ((0, 2, 2), (2, 2, 1), (4, 2, 1), (6, 1, 1))   # number in side_new.enc.net, stride, padding
PICTURES = (len(SIDE_LOOKS), 2, SIZE, SIZE)
WIDE_PICTURES = (len(SIDE_LOOKS), SIZE, WIDE_SIZE)
PAIR = (2, 2, SIZE, SIZE)   # the strips of the frame and of the one .5 s before, for the small encoder: behind the wide pictures in one row of bytes
GRID, CELLS, CELL_OUT, WIDTH = 10, 100, 28, 64
WIDE_COLUMNS = 38
LOOKS = CELLS // 2   # the slot's cells: the mean of 2 x 2, both sides. Also the small encoder's tokens
CORES = (0, 1, 2, 3)   # the small cores: the work on the CPU is copies
RESTARTS = 1
GPU_ENV = {'DEV': 'QCOM', 'FLOAT16': '1', 'IMAGE': '1', 'NOLOCALS': '1', 'JIT_BATCH_SIZE': '0', 'OPENPILOT_HACKS': '1'}   # as SConscript
MODULE = 'openpilot.selfdrive.modeld.parallax.vision.sidenet'


def scale(pictures, raw):
  """uint8 [times, 2 sides, 80, 80] -> float32 [2 sides, times, 80, 80], the left side mirrored (raw: heads/edge.py scale)"""
  x = edge.scale(pictures, raw)
  return np.ascontiguousarray(np.stack((x[:, 0, :, ::-1], x[:, 1])))


def side_weights(p):
  """the net's entries of the head's weights file, without the leading seed axis"""
  return {k[len('side_new.'):]: v[0] for k, v in p.items() if k.startswith('side_new.')}


def has_net():
  """the head's weights file has the net"""
  return 'side_new.root.weight' in v4.weights()


def is_wide(w):
  return w['read.where'].shape[1] == GRID * WIDE_COLUMNS


def looks(w):
  """the look cells of the newest slot"""
  return WIDE_CELLS if is_wide(w) else LOOKS


def shape(w):
  """of the pictures that the process gets for one frame"""
  return (int(np.prod(WIDE_PICTURES) + np.prod(PAIR)),) if is_wide(w) else PICTURES


def together(wide, pair):
  """the wide pictures and the strips of one frame as one row of bytes (shape)"""
  return np.concatenate((wide.ravel(), pair.ravel()))


def apart(pictures):
  size = int(np.prod(WIDE_PICTURES))
  return pictures[:size].reshape(WIDE_PICTURES), pictures[size:].reshape(PAIR)


def answer_size(w):
  return w['root.weight'].shape[0] + looks(w) * CELL_OUT


def side_numbers(w):
  """what each conv adds per side and channel: 4 x float32 [2 sides, channels, 1, 1], None = weights that do not know the side"""
  return [w[f'enc.token.{i}'] for i in range(len(CONVS))] if 'enc.token.0' in w else None


class SideNet:
  """pictures uint8 [3 times, 2 sides, 80, 80] (wide: [3 times, 80, 304]) -> float32 [root term, then the look cells]. With
  enqueue / free / collect it takes the place of SideProcess where no process runs"""
  encodes = False   # the runner makes the tokens itself

  def __init__(self, w):
    self.w, self.wide = w, is_wide(w)
    self.pictures, size = (1, SIZE, WIDE_SIZE) if self.wide else (2, SIZE, SIZE), (SIZE, WIDE_SIZE) if self.wide else SIZE
    self.convs = []
    for n, stride, pad in CONVS:
      self.convs.append(Conv(w[f'enc.net.{n}.weight'], w[f'enc.net.{n}.bias'], stride, pad, size))
      size = self.convs[-1].out_size
    self.side, self.last = side_numbers(w), None

  def conv(self, i):
    """[2 sides (wide: 1), places, channels], in the conv's own buffer"""
    out = self.convs[i]().reshape(self.pictures[0], -1, self.convs[i].out.shape[1])
    if self.side is not None:
      out += self.side[i][:, None, :, 0, 0]
    return out

  def norm(self, name, x):
    y = x - x.mean(-1, keepdims=True)
    return y / np.sqrt((y * y).mean(-1, keepdims=True) + 1e-5) * self.w[name + '.weight'] + self.w[name + '.bias']

  def linear(self, name, x):
    return x @ self.w[name + '.weight'].T + self.w[name + '.bias']

  def __call__(self, pictures):
    x = edge.scale(pictures, 'raw' in self.w)[None] if self.wide else scale(pictures, 'raw' in self.w)
    self.convs[0].inside[...] = x.transpose(0, 2, 3, 1)
    for i, after in enumerate(self.convs[1:]):
      x = self.conv(i)
      after.inside[...] = _silu(x, self.convs[i].scratch.reshape(x.shape)).reshape(after.inside.shape)
    x = self.conv(-1)
    cells = _silu(x, self.convs[-1].scratch.reshape(x.shape))
    x = self.linear('read.inp.1', self.norm('read.inp.0', cells)) + self.w['read.where']
    x = _silu(x, np.empty_like(x))
    a = self.linear('read.score', x)
    a = np.exp(a - a.max(1, keepdims=True))
    a /= a.sum(1, keepdims=True)
    seen = a.transpose(0, 2, 1) @ x
    if self.wide:   # twice the scores, and a peak of the left and of the right half
      y = np.concatenate((seen.reshape(-1), x.reshape(GRID, 2, -1, WIDTH).max((0, 2)).reshape(-1)))
    else:
      y = np.concatenate((seen.reshape(2, -1), x.max(1)), 1).reshape(-1)
    y = self.linear('read.out.1', self.norm('read.out.0', y))
    root = _silu(y, np.empty_like(y)) @ self.w['root.weight'].T
    small = cells.reshape(len(cells), GRID // 2, 2, -1, 2, WIDTH).mean((2, 4)).reshape(-1, WIDTH)
    return np.concatenate((root, (self.linear('cell', small) + self.w['slot'][0]).ravel())).astype(np.float32)

  def free(self):
    return True

  def enqueue(self, pictures, frame_id):
    self.last = int(frame_id), self(pictures), None

  def collect(self, timeout=0.):
    last, self.last = self.last, None
    return last

  def close(self):
    pass


class GpuSideNet:
  """SideNet in tinygrad on the default device (GPU_ENV), made from the head's weights file: run(pictures) -> as SideNet"""
  def __init__(self, path: Path, sha256: str):
    from tinygrad import Tensor, TinyJit
    v4.use_package(path, path.with_suffix('.json'))   # checked against the manifest there
    w = {k: Tensor(np.array(v)).realize() for k, v in side_weights(v4.weights()).items()}
    side, self.wide = side_numbers(w), is_wide(w)
    wide = self.wide

    def norm(name, x):
      return x.layernorm() * w[name + '.weight'] + w[name + '.bias']

    def linear(name, x):
      return x @ w[name + '.weight'].T + w[name + '.bias']

    @TinyJit
    def net(x):
      for i, (n, stride, pad) in enumerate(CONVS):
        x = x.conv2d(w[f'enc.net.{n}.weight'], w[f'enc.net.{n}.bias'], stride=stride, padding=pad)
        x = (x if side is None else x + side[i]).silu()
      cells = x.flatten(2).transpose(1, 2)
      y = (linear('read.inp.1', norm('read.inp.0', cells)) + w['read.where']).silu()
      a = linear('read.score', y).softmax(1)
      peak = y.reshape(GRID, 2, -1, WIDTH).max((0, 2)).reshape(1, -1) if wide else y.max(1)
      y = (a.transpose(1, 2) @ y).flatten(1).cat(peak, dim=1).reshape(1, -1)
      root = linear('read.out.1', norm('read.out.0', y)).silu() @ w['root.weight'].T
      small = x.avg_pool2d(2).flatten(2).transpose(1, 2).reshape(-1, WIDTH)
      return root.flatten().cat((linear('cell', small) + w['slot'][0]).flatten()).cast('float32').realize()

    self.net, self.tensor, self.raw = net, Tensor, 'raw' in w
    for _ in range(3):   # compile, capture, first run of the captured graph
      self.run(np.zeros(WIDE_PICTURES if wide else PICTURES, np.uint8))

  def run(self, pictures):
    x = edge.scale(pictures, self.raw)[None] if self.wide else scale(pictures, self.raw)
    out = self.net(self.tensor(x).realize()).numpy()
    if not np.isfinite(out).all():
      raise RuntimeError('side net output not finite')
    return out


class SideViews:
  """run(pictures) -> GpuSideNet's answer, then the tokens of the small encoder for the same frame, on the CPU as the head makes them"""
  def __init__(self, path: Path, sha256: str, shape: tuple | None = None):
    self.net, self.encoder = GpuSideNet(path, sha256), v4.side_encoder(v4.weights())

  def run(self, pictures):
    pictures, pair = apart(pictures) if self.net.wide else (pictures, pictures[:2])   # [:2]: the frame and the one .5 s before
    return np.concatenate((self.net.run(pictures), self.encoder.tokens(pair).ravel()))


class SideProcess:
  """SideViews in a process of its own; it never raises and never makes modeld wait. collect() -> (frame id, answer, tokens) or None"""
  encodes = True

  def __init__(self, net=MODULE + ':SideViews', path=None, env=GPU_ENV):
    w = side_weights(v4.weights())
    self.size = answer_size(w)
    self.args = Path(v4.WEIGHTS if path is None else path), '', net, shape(w), (self.size + LOOKS * edge.C,), CORES, env
    self.worker, self.starts = None, 0
    self.start(None)

  def start(self, old):
    def run():
      try:   # modeld's frame thread is realtime on a core of its own: the process must be an ordinary one
        os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
        os.sched_setaffinity(0, CORES)
      except OSError:
        pass
      if old is not None:
        old.close()
      if self.starts > RESTARTS:
        return
      self.starts += 1
      try:
        self.worker = FrameWorker(*self.args)
      except Exception:
        cloudlog.exception('side net process did not start')
    self.thread = threading.Thread(target=run, daemon=True)
    self.thread.start()

  def failed(self, why):
    cloudlog.error(f'side net process failed: {why}')
    old, self.worker = self.worker, None
    self.start(old)

  def free(self):
    try:
      return self.worker is not None and self.worker.free()
    except N0WorkerError as e:
      self.failed(e)
      return False

  def enqueue(self, pictures, frame_id):
    try:
      self.worker.enqueue(pictures, frame_id)
    except N0WorkerError as e:
      self.failed(e)

  def collect(self, timeout=0.):
    try:
      newest = None if self.worker is None else self.worker.collect(timeout)
      return None if newest is None else (newest[0], newest[1][:self.size], newest[1][self.size:].reshape(LOOKS, edge.C))
    except N0WorkerError as e:
      self.failed(e)
      return None

  def close(self):
    self.starts = RESTARTS + 1
    self.thread.join()
    if self.worker is not None:
      self.worker.close()
      self.worker = None
