"""N0's encoder in its own process, so its Chestnut work (the 393 KB upload, the encoder launch, the read back) never takes modeld's core.

modeld starts it (N0Worker) as a program of its own (this module, run with -m) and owns its lifetime. modeld starts it from a thread
with ordinary scheduling (never with modeld's realtime priority), and the process runs on its own core with ordinary scheduling. It
exits as soon as modeld is gone: its socket closes, or modeld is no longer its parent. It is the only process of the two that opens
the Chestnut, so a later modeld (another head) can open it again. modeld writes the newest frame's crops [2, 6, 128, 256]
(vision/n0crops.py) into shared memory and sends their camera frame id. The process uploads the crops, runs the encoder, writes features [160, 256] (grid rows
0-31, early rows 32-159) and that frame id into shared memory, and sends the frame id back. modeld reads the answer in the next frame's
wait and adds it only if it is for the frame the head's context waits for.

Failures: an answer that is not there in time gives that frame no outputs (the head holds its last command, then gives the neutral
command and the takeover alert), and no frame is sent until the process answers. A process that is dead, gives a wrong answer, or does
not answer for HUNG_TIMEOUT is stopped, and modeld starts it again once."""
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
FEATURES_SHAPE = (160, 256)
PLANES_BYTES = math.prod(PLANES_SHAPE)
FEATURES_BYTES = 8 + math.prod(FEATURES_SHAPE) * 4   # the frame id (int64), then the features (float32)
# a big core where the process is not held off: camerad's isolated core (camerad is not realtime; plannerd and radard use ~10 %).
# Core 5 is the UI's realtime core (68-77 % busy onroad): there the encoder answers came late and the head fell back
WORKER_CORE = 6
LOAD_TIMEOUT = 60.   # s: the encoder load and warm-up
ANSWER_WAIT = .005   # s: the longest modeld waits in its frame for an answer (the process had the frame for ~50 ms)
HUNG_TIMEOUT = .5   # s: a frame with no answer after this means the process is hung
PARENT_CHECK = 1.   # s: how often an idle process checks that modeld is still its parent
STATS_FRAMES = 1200   # the process logs its encoder times once per this many frames
READY = -1
MSG = struct.Struct('<q')
CHESTNUT_LOCKS = '/tmp/am_usb*.lock'   # tinygrad's lock of the Chestnut (runtime/support/system.py, flock_acquire)
CHESTNUT_FREE_TIMEOUT = 30.   # s: how long the process waits for an earlier holder of the Chestnut to let it go
SHM_DIR = '/dev/shm'


class N0WorkerError(RuntimeError):
  pass


class N0Worker:
  """modeld's side. free() says whether the process can take a frame, enqueue(planes, frame_id) hands it one, and collect() returns its
  answer (frame id, grid [32, 256], early [128, 256]) or None. Each raises N0WorkerError when the process is dead, hung or wrong."""
  def __init__(self, encoder_path: Path, encoder_sha256: str, encoder: str = DEFAULT_ENCODER):
    """encoder: 'module:Class' the process makes from (path, sha256) to run(planes) -> features (tests give their own)"""
    self.pid: int | None = None
    # unnamed shared memory: files with no name in /dev/shm, gone with the last process that has them open
    self.files = [tempfile.TemporaryFile(dir=SHM_DIR if os.path.isdir(SHM_DIR) else None) for _ in range(2)]
    self.planes_fd, self.features_fd = (f.fileno() for f in self.files)
    os.ftruncate(self.planes_fd, PLANES_BYTES)
    os.ftruncate(self.features_fd, FEATURES_BYTES)
    self.planes_map = mmap.mmap(self.planes_fd, PLANES_BYTES)
    self.features_map = mmap.mmap(self.features_fd, FEATURES_BYTES)
    self.planes = np.ndarray(PLANES_SHAPE, np.uint8, buffer=self.planes_map)
    self.features_frame = np.ndarray((1,), np.int64, buffer=self.features_map)
    self.features = np.ndarray(FEATURES_SHAPE, np.float32, buffer=self.features_map, offset=8)
    self.sock, child = socket.socketpair()
    self.busy: int | None = None   # the frame id sent and not answered yet
    self.busy_since = 0.
    fds = (self.planes_fd, self.features_fd, child.fileno())
    argv = [sys.executable, '-m', MODULE, *map(str, fds), str(encoder_path), encoder_sha256, encoder]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    try:   # the process gets the scheduling of the calling thread: an ordinary one (modeld calls this from a non-realtime thread)
      self.proc = subprocess.Popen(argv, env=env, pass_fds=fds)
    finally:
      child.close()
    self.pid = self.proc.pid
    try:
      os.sched_setaffinity(self.pid, {WORKER_CORE})
    except OSError:   # a PC with fewer cores
      pass
    try:
      ready = self._answer(LOAD_TIMEOUT)
    except N0WorkerError:
      ready = None
    if ready != READY:
      self.close()
      raise N0WorkerError('N0 encoder process did not load')

  def _answer(self, timeout: float):
    """the next frame id from the process, or None when none came within timeout"""
    if not select.select([self.sock], [], [], timeout)[0]:
      return None
    try:
      data = self.sock.recv(MSG.size, socket.MSG_WAITALL)
    except OSError:
      data = b''
    if len(data) < MSG.size:
      time.sleep(.05)   # its exit status, when it is already gone
      raise N0WorkerError(f'N0 encoder process died (exit status {self.proc.poll()})')
    return MSG.unpack(data)[0]

  def free(self) -> bool:
    """True when the process can take a frame, False while it is on an earlier one"""
    if self.busy is not None and time.monotonic() - self.busy_since > HUNG_TIMEOUT:
      raise N0WorkerError(f'N0 encoder process hung on frame {self.busy}')
    return self.busy is None

  def enqueue(self, planes, frame_id: int) -> None:
    if not self.free():
      raise N0WorkerError(f'N0 encoder process is still on frame {self.busy}')
    np.copyto(self.planes, planes)
    try:
      self.sock.sendall(MSG.pack(int(frame_id)))
    except OSError:
      raise N0WorkerError(f'N0 encoder process died (exit status {self.proc.poll()})') from None
    self.busy, self.busy_since = int(frame_id), time.monotonic()

  def collect(self, timeout: float = ANSWER_WAIT):
    """(frame id, grid, early) of the frame the process had, or None when it has none or did not answer within timeout"""
    if self.busy is None:
      return None
    answer = self._answer(timeout)
    if answer is None:
      return None
    want, self.busy = self.busy, None
    if answer != want or int(self.features_frame[0]) != want:
      raise N0WorkerError(f'N0 encoder process answered frame {answer} (features of {int(self.features_frame[0])}) for frame {want}')
    features = self.features.copy()
    return want, features[:32], features[32:]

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
  """the encoder graph (sha-checked) on the Chestnut: run(planes [2, 6, 128, 256] uint8) -> features [160, 256] float32"""
  def __init__(self, path: Path, sha256: str):
    with path.open('rb') as f:
      if hashlib.file_digest(f, 'sha256').hexdigest() != sha256:
        raise ValueError('N0 encoder failed SHA-256 verification')
    jits = load_oob(path, True)
    specs, outs = jits['input_specs'], jits['output_specs']
    if tuple(specs['new_img'][0]) != PLANES_SHAPE or tuple(outs['features'][0]) != FEATURES_SHAPE:
      raise ValueError('Unexpected N0 encoder shapes')
    self.run_encoder = jits['run']
    self.run_encoder.captured._linear = lower_and_compile(self.run_encoder.captured._linear)
    self.outputs = {name: Tensor(np.zeros(shape, dtype=dtype), device=device).realize() for name, (shape, dtype, device) in outs.items()}
    self.copy_features = _compile_copy(self.outputs['features'].to('CPU'))
    self.planes = np.zeros(PLANES_SHAPE, dtype=np.uint8)
    self.input_host = Tensor(self.planes, device='NPY')
    self.input_device = self.input_host.to(specs['new_img'][2])
    self.copy_inputs = _compile_copy(self.input_device)
    self.copy_inputs()
    self.new_img = _input_view(self.input_device._buffer(), PLANES_SHAPE, dtypes.uint8, 0)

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


def send(sock: socket.socket, value: int) -> bool:
  """send one message to modeld; False when modeld is gone"""
  try:
    sock.sendall(MSG.pack(value))
    return True
  except OSError:
    cloudlog.warning("N0 encoder process: modeld is gone (send failed)")
    return False


def worker_main(argv: list[str]) -> int:
  """the encoder process: argv = planes fd, features fd, socket fd, encoder path, encoder sha256, encoder 'module:Class'"""
  parent = os.getppid()
  try:
    os.sched_setaffinity(0, {WORKER_CORE})
  except OSError:   # a PC
    pass
  planes_fd, features_fd, sock_fd = map(int, argv[:3])
  sock = socket.socket(fileno=sock_fd)
  planes = np.ndarray(PLANES_SHAPE, np.uint8, buffer=mmap.mmap(planes_fd, PLANES_BYTES))
  features_map = mmap.mmap(features_fd, FEATURES_BYTES)
  features_frame = np.ndarray((1,), np.int64, buffer=features_map)
  features = np.ndarray(FEATURES_SHAPE, np.float32, buffer=features_map, offset=8)
  module, name = argv[5].split(':')
  waited, held = wait_chestnut_free(CHESTNUT_FREE_TIMEOUT)
  if waited > .1:
    cloudlog.warning(f"N0 encoder process: waited {waited:.1f} s for the Chestnut (still held: {held})")
  try:
    encoder = getattr(import_module(module), name)(Path(argv[3]), argv[4])
    encoder.run(np.zeros(PLANES_SHAPE, np.uint8))   # warm-up
  except Exception:
    cloudlog.exception("N0 encoder process: load failed")
    return 1
  times = []
  if not send(sock, READY):
    return 0
  while True:
    try:
      if not select.select([sock], [], [], PARENT_CHECK)[0]:
        if os.getppid() != parent:
          cloudlog.warning("N0 encoder process: modeld is gone (not the parent)")
          return 0
        continue
      data = sock.recv(MSG.size, socket.MSG_WAITALL)
    except OSError:
      data = b''
    if len(data) < MSG.size:
      cloudlog.warning("N0 encoder process: modeld is gone (socket closed)")
      return 0
    frame_id = MSG.unpack(data)[0]
    t = time.monotonic()
    try:
      features[:] = encoder.run(planes)
    except Exception:   # also an OSError of the Chestnut's USB: the process ends, modeld sees it and restarts it once
      cloudlog.exception(f"N0 encoder process: run failed on frame {frame_id}")
      return 1
    features_frame[0] = frame_id
    if not send(sock, frame_id):
      return 0
    times.append(time.monotonic() - t)
    if len(times) == STATS_FRAMES:
      ms = np.percentile(np.array(times) * 1e3, [50, 95, 99, 100])
      cloudlog.warning(f"N0 encoder process: run ms p50 {ms[0]:.2f} p95 {ms[1]:.2f} p99 {ms[2]:.2f} max {ms[3]:.2f}")
      times = []

if __name__ == '__main__':
  # out at once, with no interpreter clean up: tinygrad's clean up of the Chestnut at exit can take seconds, and the Chestnut must be
  # free for the next process (the kernel lets the lock go at exit, as after a SIGKILL)
  status = worker_main(sys.argv[1:])
  sys.stdout.flush()
  sys.stderr.flush()
  os._exit(status)
