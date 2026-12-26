"""A net in a process of its own, so its work never takes modeld's core. The side view's and the driver camera's nets use it
(vision/sidenet.py: the comma's own GPU).

modeld starts it (FrameWorker) as a program of its own (this module, run with -m) and owns its lifetime. modeld starts it from a thread
with ordinary scheduling (never with modeld's realtime priority), and the process runs on its own cores with ordinary scheduling. It
exits as soon as modeld is gone: its socket closes, or modeld is no longer its parent. modeld writes the newest frame's input into one of
SLOTS shared memory slots and sends its camera frame id and the slot. The process runs the net, writes the answer and that frame id into
the same slot of its shared memory, and sends the frame id and slot back. It takes the frames in the order they were sent. modeld reads
the answer in the next frame.

Failures: an answer that is not there in time gives that frame no answer. The next frame goes into the free slot, so the process starts it
as soon as the late one is done and a late answer costs only its own frame. With both slots busy no frame is sent. A process that is dead,
gives a wrong answer, or does not answer for HUNG_TIMEOUT is stopped (sidenet.py starts it again once)."""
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
from importlib import import_module
from pathlib import Path

import numpy as np

from openpilot.common.swaglog import cloudlog

MODULE = 'openpilot.selfdrive.modeld.parallax.vision.frameworker'
LOAD_TIMEOUT = 60.   # s: the net's load and warm-up
ANSWER_WAIT = .005   # s: the longest modeld waits in its frame for an answer (the process had the frame for ~50 ms)
HUNG_TIMEOUT = .5   # s: a frame with no answer after this means the process is hung
PARENT_CHECK = 1.   # s: how often an idle process checks that modeld is still its parent
STATS_FRAMES = 1200   # the process logs its run times once per this many frames
READY = -1
SLOTS = 2   # frames the process can hold: the late one and the next
MSG = struct.Struct('<qq')   # (frame id, slot); the ready message is (READY, 0)
SHM_DIR = '/dev/shm'


class FrameWorkerError(RuntimeError):
  pass


class FrameWorker:
  """modeld's side. free() says whether the process can take a frame, enqueue(planes, frame_id) hands it one, and collect() returns the
  answer (frame id, features) of the newest frame that has one, or None. Each raises FrameWorkerError when the process is dead, hung or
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
    except FrameWorkerError:
      ready = None
    if ready != (READY, 0):
      self.close()
      raise FrameWorkerError('frame process did not load')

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
      raise FrameWorkerError(f'frame process died (exit status {self.proc.poll()})')
    return MSG.unpack(data)

  def free(self) -> bool:
    """True when the process can take a frame, False while both slots hold earlier frames"""
    if self.busy and time.monotonic() - self.busy[0][2] > HUNG_TIMEOUT:
      raise FrameWorkerError(f'frame process hung on frame {self.busy[0][0]}')
    return len(self.busy) < SLOTS

  def enqueue(self, planes, frame_id: int) -> None:
    if not self.free():
      raise FrameWorkerError(f'frame process is still on frames {[b[0] for b in self.busy]}')
    slot = next(i for i in range(SLOTS) if i not in {b[1] for b in self.busy})
    np.copyto(self.planes[slot], planes)
    try:
      self.sock.sendall(MSG.pack(int(frame_id), slot))
    except OSError:
      raise FrameWorkerError(f'frame process died (exit status {self.proc.poll()})') from None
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
        raise FrameWorkerError(f'frame process answered frame {answer[0]} slot {answer[1]} (features of {got}) for frame {want} slot {slot}')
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
  shape ('2,1,96,96'), features shape, cores"""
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
    except Exception:   # the process ends, modeld sees it and restarts it once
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
  # out at once, with no interpreter clean up: tinygrad's clean up of a device at exit can take seconds
  status = worker_main(sys.argv[1:])
  sys.stdout.flush()
  sys.stderr.flush()
  os._exit(status)
