"""N0's encoder in its own process, so its Chestnut work (the 393 KB upload, the encoder launch, the read back) never takes modeld's core.

modeld starts it (N0Worker) as a program of its own (this module, run with -m) and owns its lifetime. modeld starts it from a thread
with ordinary scheduling (never with modeld's realtime priority), and the process runs on its own core with ordinary scheduling. It
exits as soon as modeld is gone: its socket closes, or modeld is no longer its parent. It is the only process of the two that opens
the Chestnut, so a later modeld (another head) can open it again. modeld writes the newest frame's crops [2, 6, 128, 256]
(vision/n0crops.py; a two-frame encoder: [2, 12, 128, 256], the newest frame's crops, then the frame before it) into one of SLOTS
shared memory slots and sends their camera frame id and the slot. The process uploads the crops,
runs the encoder, writes features [160, 256] (grid rows 0-31, early rows 32-159) and that frame id into the same slot of its shared
memory, and sends the frame id and slot back. It takes the frames in the order they were sent. modeld reads the answer in the next
frame's wait and adds it only if it is for the frame the head's context waits for.

Failures: an answer that is not there in time gives that frame no outputs (the head holds its last command, then gives the neutral
command and the takeover alert). The next frame goes into the free slot, so the process starts it as soon as the late one is done
and a late answer costs only its own frame. With both slots busy no frame is sent. A process that is dead, gives a wrong answer, or
does not answer for HUNG_TIMEOUT is stopped, and modeld starts it again once.

FrameWorker is the process for any net that takes one array and gives one array per frame; the side view's net uses it too
(vision/sidenet.py: the comma's own GPU, other cores)."""
import fcntl
import glob
import hashlib
import math
import mmap
import os
import select
import socket
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import cast

import numpy as np
from tinygrad.codegen.compile import lower_and_compile
from tinygrad.device import Buffer, Device
from tinygrad.dtype import DType, dtypes
from tinygrad.engine.jit import CapturedJit
from tinygrad.tensor import Tensor
from tinygrad.uop.ops import UOp

from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.modeld.helpers import load_oob

MODULE = 'openpilot.selfdrive.modeld.parallax.vision.n0worker'
DEFAULT_ENCODER = f'{MODULE}:ChestnutEncoder'
PLANES_SHAPE = (2, 6, 128, 256)
# a two-frame encoder (package flag ctx.two_frame): the newest frame's 6 planes, then the 6 planes of the frame before it
TWO_FRAME_SHAPE = (2, 12, 128, 256)
FEATURES_SHAPE = (160, 256)
# a big core where the process is not held off: camerad's isolated core (camerad is not realtime; plannerd and radard use ~10 %).
# Core 5 is the UI's realtime core (68-77 % busy onroad): there the encoder answers came late and the head fell back
WORKER_CORE = 6
LOAD_TIMEOUT = 60.   # s: the encoder load and warm-up
ANSWER_WAIT = .005   # s: the longest modeld waits in its frame for an answer (the process had the frame for ~50 ms)
HUNG_TIMEOUT = .5   # s: a frame with no answer after this means the process is hung
PARENT_CHECK = 1.   # s: how often an idle process checks that modeld is still its parent
STATS_FRAMES = 1200   # the process logs its encoder times once per this many frames
READY = -1
SLOTS = 2   # frames the process can hold: the late one and the next
MSG = struct.Struct('<qq')   # (frame id, slot); the ready message is (READY, 0)
CHESTNUT_LOCKS = '/tmp/am_usb*.lock'   # tinygrad's lock of the Chestnut (runtime/support/system.py, flock_acquire)
CHESTNUT_FREE_TIMEOUT = 30.   # s: how long the process waits for an earlier holder of the Chestnut to let it go
SHM_DIR = '/dev/shm'


class N0WorkerError(RuntimeError):
  pass


class FrameWorker:
  """modeld's side. free() says whether the process can take a frame, enqueue(planes, frame_id) hands it one, and collect() returns the
  answer (frame id, features) of the newest frame that has one, or None. Each raises N0WorkerError when the process is dead, hung or
  wrong."""
  def __init__(self, encoder_path: Path, encoder_sha256: str, encoder: str, planes_shape: tuple, features_shape: tuple, cores: tuple,
               env: dict | None = None):
    """encoder: 'module:Class' the process makes from (path, sha256, planes_shape) to run(planes uint8 planes_shape) -> features
    float32 features_shape. cores: those the process may run on. env: more environment of the process"""
    self.pid: int | None = None
    self.shape, self.features_shape = tuple(planes_shape), tuple(features_shape)
    features_bytes = slot_bytes(self.features_shape)
    # unnamed shared memory: files with no name in /dev/shm, gone with the last process that has them open
    self.files = [tempfile.TemporaryFile(dir=SHM_DIR if os.path.isdir(SHM_DIR) else None) for _ in range(2)]
    self.planes_fd, self.features_fd = (f.fileno() for f in self.files)
    os.ftruncate(self.planes_fd, SLOTS * math.prod(self.shape))
    os.ftruncate(self.features_fd, SLOTS * features_bytes)
    self.planes_map = mmap.mmap(self.planes_fd, SLOTS * math.prod(self.shape))
    self.features_map = mmap.mmap(self.features_fd, SLOTS * features_bytes)
    self.planes, self.features_frame, self.features = slot_views(self.planes_map, self.features_map, self.shape, self.features_shape)
    self.sock, child = socket.socketpair()
    self.busy: list[tuple[int, int, float]] = []   # (frame id, slot, time sent) of the frames sent and not answered yet, oldest first
    fds = (self.planes_fd, self.features_fd, child.fileno())
    argv = [sys.executable, '-m', MODULE, *map(str, fds), str(encoder_path), encoder_sha256, encoder,
            *(','.join(map(str, v)) for v in (self.shape, self.features_shape, cores))]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p), **(env or {}))
    try:   # the process gets the scheduling of the calling thread: an ordinary one (modeld calls this from a non-realtime thread)
      self.proc = subprocess.Popen(argv, env=env, pass_fds=fds)
    finally:
      child.close()
    self.pid = self.proc.pid
    try:
      os.sched_setaffinity(self.pid, cores)
    except OSError:   # a PC with fewer cores
      pass
    try:
      ready = self._answer(LOAD_TIMEOUT)
    except N0WorkerError:
      ready = None
    if ready != (READY, 0):
      self.close()
      raise N0WorkerError('frame process did not load')

  def _answer(self, timeout: float):
    """the next (frame id, slot) from the process, or None when none came within timeout"""
    if not select.select([self.sock], [], [], max(0., timeout))[0]:
      return None
    try:
      data = self.sock.recv(MSG.size, socket.MSG_WAITALL)
    except OSError:
      data = b''
    if len(data) < MSG.size:
      try:   # its exit status: it is gone, or in a moment
        self.proc.wait(.05)
      except subprocess.TimeoutExpired:
        pass
      raise N0WorkerError(f'frame process died (exit status {self.proc.poll()})')
    return MSG.unpack(data)

  def free(self) -> bool:
    """True when the process can take a frame, False while both slots hold earlier frames"""
    if self.busy and time.monotonic() - self.busy[0][2] > HUNG_TIMEOUT:
      raise N0WorkerError(f'frame process hung on frame {self.busy[0][0]}')
    return len(self.busy) < SLOTS

  def enqueue(self, planes, frame_id: int) -> None:
    if not self.free():
      raise N0WorkerError(f'frame process is still on frames {[b[0] for b in self.busy]}')
    slot = next(i for i in range(SLOTS) if i not in {b[1] for b in self.busy})
    np.copyto(self.planes[slot], planes)
    try:
      self.sock.sendall(MSG.pack(int(frame_id), slot))
    except OSError:
      raise N0WorkerError(f'frame process died (exit status {self.proc.poll()})') from None
    self.busy.append((int(frame_id), slot, time.monotonic()))

  def collect(self, timeout: float = ANSWER_WAIT):
    """(frame id, features) of the newest frame sent that has its answer, or None when none came within timeout. It waits (up to
    timeout) until the newest frame sent is answered; the answers of older frames (late ones) are read and dropped."""
    deadline = time.monotonic() + timeout
    newest = None
    while self.busy:
      answer = self._answer(deadline - time.monotonic())
      if answer is None:
        break
      want, slot, _ = self.busy.pop(0)
      got = int(self.features_frame[slot][0])
      if answer != (want, slot) or got != want:
        raise N0WorkerError(f'frame process answered frame {answer[0]} slot {answer[1]} (features of {got}) for frame {want} slot {slot}')
      newest = want, self.features[slot].copy()
    return newest

  def close(self) -> None:
    if self.pid is not None:
      self.proc.terminate()
      try:
        self.proc.wait(2.)
      except subprocess.TimeoutExpired:
        self.proc.kill()
        self.proc.wait(2.)
      self.pid = None
    self.sock.close()
    del self.planes, self.features, self.features_frame
    self.planes_map.close()
    self.features_map.close()
    for f in self.files:
      f.close()


class N0Worker(FrameWorker):
  """the encoder process of N0: collect() -> (frame id, grid [32, 256], early [128, 256]) or None"""
  def __init__(self, encoder_path: Path, encoder_sha256: str, encoder: str = DEFAULT_ENCODER, planes_shape: tuple = PLANES_SHAPE):
    """planes_shape: the encoder's input, PLANES_SHAPE or TWO_FRAME_SHAPE (an encoder graph of another input does not load)"""
    assert tuple(planes_shape) in (PLANES_SHAPE, TWO_FRAME_SHAPE), planes_shape
    super().__init__(encoder_path, encoder_sha256, encoder, planes_shape, FEATURES_SHAPE, (WORKER_CORE,))

  def collect(self, timeout: float = ANSWER_WAIT):
    newest = super().collect(timeout)
    return None if newest is None else (newest[0], newest[1][:32], newest[1][32:])


def slot_bytes(features_shape):
  """one slot of the answers: the frame id (int64), then the features (float32)"""
  return 8 + math.prod(features_shape) * 4


def slot_views(planes_map, features_map, shape, features_shape):
  """the slots of the shared memory: planes [SLOTS] of shape uint8, and per slot its features' frame id [1] int64 and features
  features_shape float32"""
  size = slot_bytes(features_shape)
  planes = [np.ndarray(shape, np.uint8, buffer=planes_map, offset=i * math.prod(shape)) for i in range(SLOTS)]
  frames = [np.ndarray((1,), np.int64, buffer=features_map, offset=i * size) for i in range(SLOTS)]
  features = [np.ndarray(features_shape, np.float32, buffer=features_map, offset=i * size + 8) for i in range(SLOTS)]
  return planes, frames, features


def _input_view(buffer: Buffer, shape: tuple[int, ...], dtype: DType, offset: int) -> Tensor:
  """as modeld.input_view: a Tensor over part of a device buffer"""
  view = buffer.view(math.prod(shape) * dtype.itemsize, offset).ensure_allocated()
  return Tensor(UOp.from_buffer(view, dtype)).reshape(shape)


def _compile_copy(tensor: Tensor) -> Callable[[], Tensor]:
  """as modeld.compile_copy: one compiled copy of a tensor (an upload or a read back)"""
  fn, externs = Tensor.export(tensor)
  jit = CapturedJit(tensor, Tensor.compile(fn), externs, [], [], {})
  return lambda: jit([], {})


class ChestnutEncoder:
  """the encoder graph (sha-checked) on the Chestnut: run(planes [2, 6 or 12, 128, 256] uint8) -> features [160, 256] float32"""
  def __init__(self, path: Path, sha256: str, shape: tuple = PLANES_SHAPE):
    waited, held = wait_chestnut_free(CHESTNUT_FREE_TIMEOUT)
    if waited > .1:
      cloudlog.warning(f"N0 encoder process: waited {waited:.1f} s for the Chestnut (still held: {held})")
    with path.open('rb') as f:
      if hashlib.file_digest(f, 'sha256').hexdigest() != sha256:
        raise ValueError('N0 encoder failed SHA-256 verification')
    jits = load_oob(path, True)
    specs, outs = jits['input_specs'], jits['output_specs']
    if tuple(specs['new_img'][0]) != tuple(shape) or tuple(outs['features'][0]) != FEATURES_SHAPE:
      raise ValueError('Unexpected N0 encoder shapes')
    self.run_encoder = jits['run']
    self.run_encoder.captured._linear = lower_and_compile(self.run_encoder.captured._linear)
    self.outputs = {name: Tensor(np.zeros(s, dtype=dtype), device=device).realize() for name, (s, dtype, device) in outs.items()}
    self.copy_features = _compile_copy(self.outputs['features'].to('CPU'))
    self.planes = np.zeros(shape, dtype=np.uint8)
    self.input_host = Tensor(self.planes, device='NPY')
    self.input_device = self.input_host.to(specs['new_img'][2])
    self.copy_inputs = _compile_copy(self.input_device)
    self.copy_inputs()
    self.new_img = _input_view(self.input_device._buffer(), tuple(shape), dtypes.uint8, 0)

  def run(self, planes):
    np.copyto(self.planes, planes)
    self.copy_inputs()
    self.run_encoder(output_buffers=self.outputs, new_img=self.new_img)
    if (err := Device[cast(str, self.outputs['features'].device)].error_state.host.view(fmt='q')[0]):
      raise RuntimeError(f"chestnut failed with {err}")
    features = self.copy_features().numpy()
    if not np.isfinite(features).all():
      raise RuntimeError("N0 encoder output not finite")
    return features


def wait_chestnut_free(timeout: float) -> tuple[float, list[str]]:
  """a process that is stopping (an earlier modeld or encoder process) can hold the Chestnut for some seconds: wait until no process
  holds its lock (at most timeout). Returns the seconds waited and the locks still held."""
  start = time.monotonic()
  while True:
    held = []
    for path in glob.glob(CHESTNUT_LOCKS):
      fd = os.open(path, os.O_RDONLY)
      try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
      except OSError:
        held.append(path)
      finally:
        os.close(fd)
    if not held or time.monotonic() - start > timeout:
      return time.monotonic() - start, held
    time.sleep(.2)


def send(sock: socket.socket, value: int, slot: int) -> bool:
  """send one message to modeld; False when modeld is gone"""
  try:
    sock.sendall(MSG.pack(value, slot))
    return True
  except OSError:
    cloudlog.warning("frame process: modeld is gone (send failed)")
    return False


def worker_main(argv: list[str]) -> int:
  """the encoder process: argv = planes fd, features fd, socket fd, encoder path, encoder sha256, encoder 'module:Class', planes
  shape ('2,6,128,256'), features shape, cores"""
  parent = os.getppid()
  shape, features_shape, cores = (tuple(int(n) for n in a.split(',')) for a in argv[6:9])
  try:
    os.sched_setaffinity(0, cores)
  except OSError:   # a PC
    pass
  planes_fd, features_fd, sock_fd = map(int, argv[:3])
  sock = socket.socket(fileno=sock_fd)
  planes, features_frame, features = slot_views(mmap.mmap(planes_fd, SLOTS * math.prod(shape)),
                                                mmap.mmap(features_fd, SLOTS * slot_bytes(features_shape)), shape, features_shape)
  module, name = argv[5].split(':')
  try:
    encoder = getattr(import_module(module), name)(Path(argv[3]), argv[4], shape)
    encoder.run(np.zeros(shape, np.uint8))   # warm-up
  except Exception:
    cloudlog.exception(f"frame process {name}: load failed")
    return 1
  times = []
  if not send(sock, READY, 0):
    return 0
  while True:
    try:
      if not select.select([sock], [], [], PARENT_CHECK)[0]:
        if os.getppid() != parent:
          cloudlog.warning(f"frame process {name}: modeld is gone (not the parent)")
          return 0
        continue
      data = sock.recv(MSG.size, socket.MSG_WAITALL)
    except OSError:
      data = b''
    if len(data) < MSG.size:
      cloudlog.warning(f"frame process {name}: modeld is gone (socket closed)")
      return 0
    frame_id, slot = MSG.unpack(data)
    if not 0 <= slot < SLOTS:
      cloudlog.error(f"frame process {name}: frame {frame_id} in slot {slot}, there are {SLOTS}")
      return 1
    t = time.monotonic()
    try:
      features[slot][:] = encoder.run(planes[slot])
    except Exception:   # also an OSError of the Chestnut's USB: the process ends, modeld sees it and restarts it once
      cloudlog.exception(f"frame process {name}: run failed on frame {frame_id}")
      return 1
    features_frame[slot][0] = frame_id
    if not send(sock, frame_id, slot):
      return 0
    times.append(time.monotonic() - t)
    if len(times) == STATS_FRAMES:
      ms = np.percentile(np.array(times) * 1e3, [50, 95, 99, 100])
      cloudlog.warning(f"frame process {name}: run ms p50 {ms[0]:.2f} p95 {ms[1]:.2f} p99 {ms[2]:.2f} max {ms[3]:.2f}")
      times = []

if __name__ == '__main__':
  # out at once, with no interpreter clean up: tinygrad's clean up of the Chestnut at exit can take seconds, and the Chestnut must be
  # free for the next process (the kernel lets the lock go at exit, as after a SIGKILL)
  status = worker_main(sys.argv[1:])
  sys.stdout.flush()
  sys.stderr.flush()
  os._exit(status)
