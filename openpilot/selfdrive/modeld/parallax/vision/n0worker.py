"""N0's encoder in its own process, so its Chestnut work (the 393 KB upload, the encoder launch, the read back) never takes modeld's core.

modeld starts it (N0Worker) and owns its lifetime: the child is pinned to its own core, exits as soon as modeld is gone (its pipe
closes, or its parent changes: also when modeld is killed), and is the only process of the two that opens the Chestnut, so a later
modeld (another head) can open it again. Per frame modeld writes the newest frame's crops [2, 6, 128, 256] (vision/n0crops.py) into
shared memory and sends their camera frame id; the child uploads them, runs the encoder, reads features [160, 256] (grid rows 0-31,
early rows 32-159) back into shared memory with that frame id, and answers. modeld reads them in the next frame's wait and checks the frame id is the frame it sent. A
dead, hung or wrong answer is an error: modeld then has no features (the head's last command is held, then the neutral command and the
takeover alert) and starts the child again once."""
import hashlib
import math
import multiprocessing
import os
from collections.abc import Callable
from multiprocessing import shared_memory
from pathlib import Path
from typing import cast

import numpy as np
from tinygrad.codegen.compile import lower_and_compile
from tinygrad.device import Buffer, Device
from tinygrad.dtype import DType, dtypes
from tinygrad.engine.jit import CapturedJit
from tinygrad.tensor import Tensor
from tinygrad.uop.ops import UOp

from openpilot.selfdrive.modeld.helpers import load_oob

PLANES_SHAPE = (2, 6, 128, 256)
FEATURES_SHAPE = (160, 256)
WORKER_CORE = 5   # a big core that neither modeld (7) nor camerad (6) uses
LOAD_TIMEOUT = 60.   # s: the encoder load and warm-up in the child
FRAME_TIMEOUT = .02   # s: an answer is late after this, in the next frame's wait (the encoder needs ~10 ms of the 50)
PARENT_CHECK = 1.   # s: how often an idle child checks that modeld is still its parent


class N0WorkerError(RuntimeError):
  pass


class N0Worker:
  """modeld's side: enqueue(planes, frame_id) hands one frame to the child; collect() returns (frame id, grid [32, 256], early [128,
  256]) of that frame, or raises N0WorkerError (child dead, late, failed, or the answer is for another frame)"""
  def __init__(self, encoder_path: Path, encoder_sha256: str, encoder: Callable | None = None):
    """encoder: what the child builds from (path, sha256) to run(planes) -> features (default ChestnutEncoder; tests give their own)"""
    ctx = multiprocessing.get_context('spawn')
    self.planes_shm = shared_memory.SharedMemory(create=True, size=math.prod(PLANES_SHAPE))
    self.features_shm = shared_memory.SharedMemory(create=True, size=math.prod(FEATURES_SHAPE) * 4 + 8)
    self.planes = np.ndarray(PLANES_SHAPE, np.uint8, buffer=self.planes_shm.buf)
    self.features_frame = np.ndarray((1,), np.int64, buffer=self.features_shm.buf, offset=0)
    self.features = np.ndarray(FEATURES_SHAPE, np.float32, buffer=self.features_shm.buf, offset=8)
    self.conn, child = ctx.Pipe()
    self.proc = ctx.Process(target=worker_main, args=(child, self.planes_shm.name, self.features_shm.name, str(encoder_path),
                                                      encoder_sha256, encoder or ChestnutEncoder), daemon=True, name='n0encoder')
    self.proc.start()
    child.close()
    self.pending = None   # the frame id handed to the child and not collected yet
    if not self.conn.poll(LOAD_TIMEOUT):
      self.close()
      raise N0WorkerError('N0 encoder process did not load')
    msg = self.conn.recv()
    if msg[0] != 'ready':
      self.close()
      raise N0WorkerError(f'N0 encoder process failed to load: {msg}')

  def enqueue(self, planes, frame_id: int) -> None:
    if self.pending is not None:
      raise N0WorkerError('N0 encoder: the last frame was not collected')
    np.copyto(self.planes, planes)
    try:
      self.conn.send(int(frame_id))
    except OSError:   # the child is gone (a broken pipe)
      raise N0WorkerError('N0 encoder process died') from None
    self.pending = int(frame_id)

  def collect(self, timeout: float = FRAME_TIMEOUT):
    if self.pending is None:
      return None
    want, self.pending = self.pending, None
    if not self.conn.poll(timeout):
      raise N0WorkerError(f'N0 encoder process {"died" if not self.proc.is_alive() else "late"} on frame {want}')
    try:
      msg = self.conn.recv()
    except EOFError:
      raise N0WorkerError('N0 encoder process died') from None
    if msg[0] != 'done' or msg[1] != want or int(self.features_frame[0]) != want:
      raise N0WorkerError(f'N0 encoder answer {msg} for frame {want} (features of frame {int(self.features_frame[0])})')
    features = self.features.copy()
    return want, features[:32], features[32:]

  def close(self) -> None:
    if self.proc.is_alive():
      self.proc.terminate()
      self.proc.join(2.)
      if self.proc.is_alive():
        self.proc.kill()
        self.proc.join(2.)
    self.conn.close()
    for shm in (self.planes_shm, self.features_shm):
      shm.close()
      shm.unlink()


def worker_main(conn, planes_name, features_name, encoder_path, encoder_sha256, encoder_type):
  """the child: runs on its own core, owns the Chestnut, exits when modeld is gone"""
  parent = os.getppid()
  try:
    os.sched_setaffinity(0, {WORKER_CORE})
  except OSError:
    pass
  planes_shm = shared_memory.SharedMemory(name=planes_name)
  features_shm = shared_memory.SharedMemory(name=features_name)
  planes = np.ndarray(PLANES_SHAPE, np.uint8, buffer=planes_shm.buf)
  features_frame = np.ndarray((1,), np.int64, buffer=features_shm.buf, offset=0)
  features = np.ndarray(FEATURES_SHAPE, np.float32, buffer=features_shm.buf, offset=8)
  try:
    encoder = encoder_type(Path(encoder_path), encoder_sha256)
    encoder.run(np.zeros(PLANES_SHAPE, np.uint8))   # warm-up
  except Exception as e:
    conn.send(('error', repr(e)))
    return
  conn.send(('ready',))
  while True:
    try:
      if not conn.poll(PARENT_CHECK):
        if os.getppid() != parent:   # modeld is gone (killed: its pipe may stay open in no process)
          return
        continue
      frame_id = conn.recv()
    except (EOFError, OSError):   # modeld is gone
      return
    try:
      features[:] = encoder.run(planes)
      features_frame[0] = frame_id
      conn.send(('done', frame_id))
    except Exception as e:
      conn.send(('error', repr(e)))
      return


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
