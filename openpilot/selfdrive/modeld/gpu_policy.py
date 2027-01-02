"""Springbok's policy on the GPU, next to tinygrad: springbok_policy_gpu.safetensors holds the finished commands, kernels and weights as one piece of memory.

tinygrad has one GPU context per process. This is a second one, so that the warp can go before the policy.
"""
import contextlib
import ctypes
import time

import numpy as np
from tinygrad.runtime import ops_qcom
from tinygrad.runtime.autogen import kgsl

PRIORITY = 4  # 1 is first, 15 last, 4 levels apart: 1-3, 4-7, 8-11, 12-15
CONTEXT = 8   # moments of the history that the policy sees, 0.2 s apart


@contextlib.contextmanager
def gpu_priority(priority: int):
  """for the GPU context that is opened inside; tinygrad's own value is 8"""
  flag = ops_qcom.flag
  ops_qcom.flag = lambda name, value: flag(name, priority if name == "KGSL_CONTEXT_PRIORITY" else value)
  try:
    yield
  finally:
    ops_qcom.flag = flag


class Policy:
  """features: uint16 [32, 512], the value of q is (q - zero) * scale"""
  def __init__(self, arrays: dict[str, np.ndarray], meta: dict, scale: float, zero: int):
    self.meta, self.step = meta, meta['hz'] // 5
    with gpu_priority(PRIORITY):
      self.gpu = ops_qcom.KGSLIface(None, 0)
    self.address = self.gpu.alloc(meta['size'], fill_zeroes=True).buf
    self.mem = np.frombuffer((ctypes.c_uint8 * meta['size']).from_address(self.address), np.uint8)
    self.words = self.mem.view(np.uint32)
    image, at = arrays['image'], arrays['addresses']
    self.mem[:image.size] = image
    self._point(at, image.view(np.uint32)[at] | image.view(np.uint32)[at + 1].astype(np.uint64) << np.uint64(32))
    for i in meta['scale_zero']:
      self.words[i:i + 2] = np.array([65535. * scale, -zero * scale], np.float32).view(np.uint32)  # the texture unit gives q / 65535
    offset, size = meta['commands']
    self.commands = kgsl.struct_kgsl_command_object(gpuaddr=self.address + offset, size=size, flags=kgsl.KGSL_CMDLIST_IB)
    self.reset()

  def _point(self, at, offsets) -> None:
    """the addresses at these words -> these places in the memory"""
    a = np.asarray(offsets, np.uint64) + np.uint64(self.address)
    self.words[at], self.words[np.asarray(at) + 1] = a & np.uint64(0xffffffff), a >> np.uint64(32)

  def _view(self, offset: int, shape: tuple[int, ...], dtype) -> np.ndarray:
    return np.ndarray(shape, dtype, self.mem, offset)

  def reset(self) -> None:
    """forget the history: features and desires are zero, as at the start of openpilot's modeld"""
    self.frame: int | None = None
    self.desires = np.zeros((33 * self.step, 8), np.float32)
    self.history = [0] * (CONTEXT * self.step)  # slots of the last runs, oldest first
    self.last = 0
    for h in self.meta['history']:
      self._view(h['at'], (self.meta['slots'], 32, 512), np.float16)[:] = 0

  def submit(self, features: np.ndarray, desire: np.ndarray, traffic: np.ndarray, action_t: np.ndarray, frame: int) -> None:
    """frame: number of this run in time. Where numbers are missing the features of the last run stand in, without a desire. desire: the pulse of this run"""
    gap = 0 if self.frame is None else frame - self.frame - 1
    assert gap >= 0, f"frame {frame} after frame {self.frame}"
    history = (self.history + [self.last] * min(gap, len(self.history)))[-len(self.history):]
    slot = min(set(range(self.meta['slots'])) - set(history) - {self.last})
    lost = min(gap, len(self.desires) - 1)
    desires = np.concatenate([self.desires[lost + 1:], np.zeros((lost, 8), np.float32), desire[np.newaxis]])
    for h in self.meta['history']:
      self._point(h['write'], h['at'] + slot * 32768)
      self._point(h['read'], [h['at'] + i * 32768 for i in history[::self.step]])

    self._view(self.meta['features'], (32, 512), np.uint16)[:] = features
    pools = desires.reshape(33, self.step, 8).max(1)  # the largest pulse in 0.2 s
    windows = np.stack([pools[i:i + 25].ravel() for i in range(CONTEXT + 1)])
    self._view(self.meta['desire'], (50, 16, 4), np.float16)[:, :CONTEXT + 1] = windows.reshape(CONTEXT + 1, 50, 4).transpose(1, 0, 2)
    small = self._view(self.meta['traffic_action'], (4, 8, 4), np.float16)
    small[0, 0, :2], small[2, 0, :2] = traffic, action_t
    self._view(self.meta['done'], (1,), np.uint64)[:] = 0
    self.timestamp = kgsl.IOCTL_KGSL_GPU_COMMAND(self.gpu.fd, cmdlist=ctypes.addressof(self.commands), cmdsize=ctypes.sizeof(self.commands), numcmds=1,
                                                 context_id=self.gpu.ctx).timestamp
    self.next = history[1:] + [slot], slot, desires, frame

  def wait(self, timeout_ms: int) -> dict[str, np.ndarray]:
    end = time.monotonic() + timeout_ms * 1e-3
    done = self._view(self.meta['done'], (1,), np.uint64)  # the GPU writes the time here after everything else
    kgsl.IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID(self.gpu.fd, context_id=self.gpu.ctx, timestamp=self.timestamp, timeout=timeout_ms)
    while not done[0]:
      if time.monotonic() > end:
        raise RuntimeError(f"the GPU has not finished after {timeout_ms} ms")
      time.sleep(.0002)
    self.history, self.last, self.desires, self.frame = self.next
    outputs = {name: self._view(offset, (n,), np.float32).copy() for name, (offset, n) in self.meta['outputs'].items()}
    if not all(np.isfinite(x).all() for x in outputs.values()):
      raise RuntimeError("the policy's outputs are not finite")
    return outputs
