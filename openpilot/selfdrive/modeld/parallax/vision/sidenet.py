"""The net of the side view at the newest history slot (weights side_new.*): four convs on three pictures of each side strip, SIDE_LOOKS
frames apart, the left strip mirrored, so that one net serves both sides. It gives the head two things: a term of the root (a read of its
own over the 2 x 100 cells) and the slot's 50 look cells. Same network as training (fov/fixed/side_eff.py 'conv10t', on raw pixels 'conv10r').
Weights with enc.token ('conv10s') tell the net which side it sees: each conv adds the numbers of that side.
Wide weights ('wide10r', a read over 380 places): the same net on three wide pictures (vision/side.py), 58 deg left to 58 deg
right in one, in place of the two sides: 10 x 38 cells, the slot has 5 x 19 look cells. The older slots read the strips as before.

SideNet is the net in NumPy (offline replay, tests), GpuSideNet the same on the comma's GPU, SideProcess runs GpuSideNet in a process of
its own (frameworker.FrameWorker). modeld sends the number of frame f in frame f and reads the answer in frame f + 1, whose forecast
reads frame f (SOURCE_LAG), so the process has a whole frame of time and nothing is older than in training. The process reads that frame of
the wide camera, cuts its pictures and also makes the frame's tokens of the head's small encoder (heads/edge.py, the older history slots):
work that modeld's own core has no time for (SideViews).

An answer that is late, or a process that died: the head reads the last good one for SIDE_REUSE frames, then no side view at all, as
the training rows without one. The process is started again once.

Weights with side_cabin.* have a second net of the same kind on the car's windows in the driver camera (vision/cabin.py), 10 x 48 cells, in
all history slots. CabinViews does the same work for that camera, in a process of its own (CabinProcess). Without a picture of that frame there
is no answer, as in the training rows without driver video, and a camera or process that fails takes nothing from the side view."""
import os
import threading
import time
from pathlib import Path

import numpy as np

from msgq.visionipc import VisionIpcClient
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common.swaglog import cloudlog
from . import cabin
from .frameworker import FrameWorker, FrameWorkerError
from ..context.indexes import SIDE_LOOKS
from ..context.runtime import SidePictures
from .side import SideStrips
from ..heads import edge, v4
from ..heads.edge import Conv, SIZE, _silu

CONVS = ((0, 2, 2), (2, 2, 1), (4, 2, 1), (6, 1, 1))   # number in side_new.enc.net, stride, padding
PICTURES = (len(SIDE_LOOKS), 2, SIZE, SIZE)
GRID, CELLS, CELL_OUT, WIDTH = 10, 100, 28, 64
WIDE_COLUMNS = 38
LOOKS = CELLS // 2   # the slot's cells: the mean of 2 x 2, both sides. Also the small encoder's tokens
CORES = (0, 1, 2, 3)   # the small cores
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


def cabin_weights(p):
  """the same of the net on the driver camera's windows. Its cells come without the number of a history slot: the head adds it, and it differs"""
  w = {k[len('side_cabin.'):]: v[0] for k, v in p.items() if k.startswith('side_cabin.')}
  if w:
    del w['older']
    w['slot'] = np.zeros_like(w['slot'])
    if 'side_new.raw' in p:
      w['raw'] = p['side_new.raw'][0]
  return w


def has_net():
  """the head's weights file has the net"""
  return 'side_new.root.weight' in v4.weights()


def has_cabin():
  """the head's weights file has the net on the driver camera's windows"""
  return 'side_cabin.root.weight' in v4.weights()


def is_wide(w):
  """one picture, not two sides"""
  return w['read.where'].shape[1] > CELLS


def width(w):
  """of the net's one picture, in pixels"""
  return w['read.where'].shape[1] // GRID * 8


def looks(w):
  """the look cells of the newest slot"""
  return w['read.where'].shape[1] // 4 if is_wide(w) else LOOKS


def answer_size(w):
  return w['root.weight'].shape[0] + looks(w) * CELL_OUT


def side_numbers(w):
  """what each conv adds per side and channel: 4 x float32 [2 sides, channels, 1, 1], None = weights that do not know the side"""
  return [w[f'enc.token.{i}'] for i in range(len(CONVS))] if 'enc.token.0' in w else None


class SideNet:
  """pictures uint8 [3 times, 2 sides, 80, 80] (wide: [3 times, 80, 304]) -> float32 [root term, then the look cells]. With
  enqueue / free / collect it takes the place of SideProcess where no process runs"""
  takes_job = False   # it gets the pictures, and the runner makes the tokens itself

  def __init__(self, w):
    self.w, self.wide = w, is_wide(w)
    self.pictures, size = (1, SIZE, width(w)) if self.wide else (2, SIZE, SIZE), (SIZE, width(w)) if self.wide else SIZE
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
  def __init__(self, path: Path, sha256: str, weights=side_weights):
    from tinygrad import Tensor, TinyJit
    v4.use_package(path, path.with_suffix('.json'))   # checked against the manifest there
    w = {k: Tensor(np.array(v)).realize() for k, v in weights(v4.weights()).items()}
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
      self.run(np.zeros((len(SIDE_LOOKS), SIZE, width(w)) if wide else PICTURES, np.uint8))

  def run(self, pictures):
    x = edge.scale(pictures, self.raw)[None] if self.wide else scale(pictures, self.raw)
    out = self.net(self.tensor(x).realize()).numpy()
    if not np.isfinite(out).all():
      raise RuntimeError('side net output not finite')
    return out


class CameraFrames:
  """The camera's pictures by frame number, for a process that gets the numbers of the frames to read"""
  def __init__(self, stream, client=None):
    self.client = VisionIpcClient("camerad", stream, False) if client is None else client
    self.buf, self.number = None, -1

  def read(self, frame_id, wait, passed=None):
    """the camera's buffer of this frame, or None when it is not there within wait seconds. The camera's queue is read up to it (passed(number, buffer)
    gets those before it); a newer one is kept for its own frame"""
    end = time.monotonic() + wait
    while self.buf is None or not 0 <= self.number - frame_id < 20:   # far ahead: from before the cameras started again
      left = end - time.monotonic()
      if left <= 0 or not (self.client.is_connected() or self.client.connect(False)):
        return None
      buf = self.client.recv(max(1, int(left * 1e3)))
      if buf is not None:
        self.buf, self.number = buf, self.client.frame_id
        if passed is not None and self.number < frame_id:
          passed(self.number, buf)
    return self.buf if self.number == frame_id else None


def luma_of(buf):
  return np.frombuffer(buf.data, dtype=np.uint8, count=buf.stride * buf.height).reshape(buf.height, buf.stride)[:, :buf.width]


def side_job(frame_id, wide_id, rpy, intrinsics):
  """what SideViews needs for one frame, as bytes: the frame's number, the number of its wide camera picture, the calibration, the wide camera"""
  return np.array([frame_id, wide_id, *rpy, *np.ravel(intrinsics)], np.float64).view(np.uint8)


SIDE_JOB = (14 * 8,)
SIDE_WAIT = .02   # s: the wide camera's picture is there before the job, modeld has read it


class SideViews:
  """run(side_job) -> [1, GpuSideNet's answer, the tokens of the small encoder for the same frame, made on the CPU as the head makes them], or zeros
  when there is no picture of that frame. It reads the wide camera and cuts the pictures itself: in modeld that took 3 ms of every frame"""
  def __init__(self, path: Path, sha256: str, shape: tuple | None = None, client=None):
    self.net, self.encoder = GpuSideNet(path, sha256), v4.side_encoder(v4.weights())
    self.camera, self.cut, self.kept = CameraFrames(VisionStreamType.VISION_STREAM_WIDE_ROAD, client), None, SidePictures()
    self.nothing = np.zeros(1 + answer_size(side_weights(v4.weights())) + LOOKS * edge.C, np.float32)

  def picture(self, frame_id, buf):
    cut = self.cut.extract(luma_of(buf), self.net.wide)
    self.kept.add_strips(frame_id, *(cut if self.net.wide else (cut,)))

  def run(self, job):
    frame_id, wide_id, *rest = job.view(np.float64)
    if not rest[-1]:   # the process's own warm-up
      return self.nothing
    frame_id, wide_id, intrinsics = int(frame_id), int(wide_id), np.reshape(rest[3:], (3, 3))
    if self.cut is None or not np.array_equal(self.cut.intrinsics, intrinsics):
      self.cut = SideStrips(intrinsics)
    self.cut.calibrate(rest[:3])
    if frame_id < max(self.kept.strips, default=0):   # the cameras started again
      self.kept = SidePictures()

    def passed(number, buf):   # a frame that this process was not asked for: a later frame can look back to it
      if wide_id - number <= max(SIDE_LOOKS):
        self.picture(number + frame_id - wide_id, buf)
    buf = self.camera.read(wide_id, SIDE_WAIT, passed)
    if buf is None:
      return self.nothing
    self.picture(frame_id, buf)
    pictures = self.kept.wide_pictures(frame_id) if self.net.wide else self.kept.side_pictures(frame_id)
    return np.concatenate((np.ones(1, np.float32), self.net.run(pictures), self.encoder.tokens(self.kept.side_pair(frame_id)).ravel()))


def cabin_job(frame_id, rpy, focal):
  """what CabinViews needs for one frame, as bytes: numbers below 2^53 are exact in float64"""
  return np.array([frame_id, *rpy, focal], np.float64).view(np.uint8)


CABIN_JOB = (5 * 8,)
# s: how long the driver camera's picture may take after the job is there. The cameras take turns: the driver camera starts 25 ms after the road cameras
# (its frame has the same number, as in the videos of the training), and its picture comes 28 to 33 ms after theirs
CABIN_WAIT = .035


class CabinViews:
  """run(cabin_job) -> [1, the root term, the look cells of the driver camera's windows], or zeros when there is no picture of that frame"""
  def __init__(self, path: Path, sha256: str, shape: tuple | None = None, client=None):
    self.net, self.windows = GpuSideNet(path, sha256, cabin_weights), cabin.CabinWindows()
    self.camera = CameraFrames(VisionStreamType.VISION_STREAM_CABIN, client)
    self.nothing = np.zeros(1 + answer_size(cabin_weights(v4.weights())), np.float32)
    self.pictures = {}

  def run(self, job):
    frame_id, *rpy, focal = job.view(np.float64)
    if not focal:   # the process's own warm-up
      return self.nothing
    frame_id, buf = int(frame_id), self.camera.read(int(frame_id), CABIN_WAIT)
    # an older picture that is not there is black, as in training
    self.pictures = {f: x for f, x in self.pictures.items() if 0 < frame_id - f <= max(SIDE_LOOKS)}
    if buf is None:
      return self.nothing
    luma = luma_of(buf)
    self.windows.calibrate(rpy, focal, luma.shape)
    now = self.pictures[frame_id] = self.windows.extract(luma)
    return np.concatenate((np.ones(1, np.float32), self.net.run(np.stack([self.pictures.get(frame_id - back, np.zeros_like(now)) for back in SIDE_LOOKS]))))


class SideProcess:
  """SideViews in a process of its own; it never raises and never makes modeld wait. enqueue(side_job, frame_id); collect() -> (frame id, answer,
  tokens) or None, also for a frame without a picture"""
  takes_job = True
  name = 'side net'

  def __init__(self, net=MODULE + ':SideViews', path=None, env=GPU_ENV):
    self.size = answer_size(side_weights(v4.weights()))
    self.begin(net, path, env, SIDE_JOB, 1 + self.size + LOOKS * edge.C)

  def begin(self, net, path, env, takes, gives):
    self.args = Path(v4.WEIGHTS if path is None else path), '', net, takes, (gives,), CORES, env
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
        cloudlog.exception(f'{self.name} process did not start')
    self.thread = threading.Thread(target=run, daemon=True)
    self.thread.start()

  def failed(self, why):
    cloudlog.error(f'{self.name} process failed: {why}')
    old, self.worker = self.worker, None
    self.start(old)

  def free(self):
    try:
      return self.worker is not None and self.worker.free()
    except FrameWorkerError as e:
      self.failed(e)
      return False

  def enqueue(self, job, frame_id):
    try:
      self.worker.enqueue(job, frame_id)
    except FrameWorkerError as e:
      self.failed(e)

  def newest(self, timeout=0.):
    """(frame id, all that the process gave) or None"""
    try:
      return None if self.worker is None else self.worker.collect(timeout)
    except FrameWorkerError as e:
      self.failed(e)
      return None

  def collect(self, timeout=0.):
    newest = self.newest(timeout)
    if newest is None or not newest[1][0]:
      return None
    return newest[0], newest[1][1:1 + self.size], newest[1][1 + self.size:].reshape(LOOKS, edge.C)

  def close(self):
    self.starts = RESTARTS + 1
    self.thread.join()
    if self.worker is not None:
      self.worker.close()
      self.worker = None


class CabinProcess(SideProcess):
  """CabinViews in a process of its own. enqueue(cabin_job, frame_id); collect() -> (frame id, answer) or None, also for a frame without a picture"""
  name = 'driver camera net'

  def __init__(self, net=MODULE + ':CabinViews', path=None, env=GPU_ENV):
    self.begin(net, path, env, CABIN_JOB, 1 + answer_size(cabin_weights(v4.weights())))

  def collect(self, timeout=0.):
    newest = self.newest(timeout)
    return (newest[0], newest[1][1:]) if newest is not None and newest[1][0] else None
