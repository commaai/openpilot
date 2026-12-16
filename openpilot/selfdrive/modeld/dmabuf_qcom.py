import contextlib
import os
import select
from typing import Any

from tinygrad.device import Allocator, Buffer, BufferSpec, BufferStorage, Device
from tinygrad.dtype import dtypes
from tinygrad.helpers import round_up
from tinygrad.tensor import Tensor
from tinygrad.uop.ops import UOp


class _QcomDmabufAllocator(Allocator):
  def __init__(self, dev):
    super().__init__(dev)

  def _free(self, storage: BufferStorage, options: BufferSpec):
    self.dev.synchronize()
    iface = self.dev.iface
    handle, aligned_size = storage.meta
    from tinygrad.runtime.autogen import msm_drm
    with contextlib.suppress(OSError, RuntimeError):
      unmap_op = msm_drm.struct_drm_msm_vm_bind_op(op=msm_drm.MSM_VM_BIND_OP_UNMAP, iova=storage.buf, range=aligned_size)
      msm_drm.DRM_IOCTL_MSM_VM_BIND(iface.fd, nr_ops=1, queue_id=iface.bind_queue, op=unmap_op)
    iface.va_allocator.free(storage.buf)
    with contextlib.suppress(OSError, RuntimeError):
      msm_drm.DRM_IOCTL_GEM_CLOSE(iface.fd, handle=handle)

  def _offset(self, buf: int, size: int, offset: int) -> int:
    return buf + offset


_DMABUF_ALLOCATORS: dict[str, _QcomDmabufAllocator] = {}


def supports_qcom_dmabuf(device: str) -> bool:
  if device != 'QCOM':
    return False
  iface = getattr(Device[device], 'iface', None)
  return iface is not None and hasattr(iface, 'va_allocator') and hasattr(iface, 'bind_queue')


def import_qcom_dmabuf_tensor(device: str, buf: Any, nbytes: int) -> Tensor:
  dev = Device[device]
  iface: Any = getattr(dev, 'iface')
  from tinygrad.runtime.autogen import msm_drm

  fd = int(buf.fd)
  map_size = max(nbytes, len(buf.data))
  aligned_size = round_up(map_size, 0x1000)

  prime = msm_drm.DRM_IOCTL_PRIME_FD_TO_HANDLE(iface.fd, fd=fd, flags=0)
  va_addr = iface.va_allocator.alloc(aligned_size)
  try:
    bind_op = msm_drm.struct_drm_msm_vm_bind_op(
      op=msm_drm.MSM_VM_BIND_OP_MAP, handle=prime.handle, iova=va_addr, range=aligned_size,
    )
    bind = msm_drm.DRM_IOCTL_MSM_VM_BIND(
      iface.fd, flags=msm_drm.MSM_VM_BIND_FENCE_FD_OUT, nr_ops=1, queue_id=iface.bind_queue, op=bind_op,
    )
    try:
      select.select([bind.fence_fd], [], [])
    finally:
      os.close(bind.fence_fd)
  except Exception:
    iface.va_allocator.free(va_addr)
    with contextlib.suppress(OSError, RuntimeError):
      msm_drm.DRM_IOCTL_GEM_CLOSE(iface.fd, handle=prime.handle)
    raise

  alloc = _DMABUF_ALLOCATORS.get(device)
  if alloc is None:
    alloc = _QcomDmabufAllocator(dev)
    _DMABUF_ALLOCATORS[device] = alloc

  # host=None prevents tinygrad from attempting CPU munmap on VisionIPC's mapping.
  storage = BufferStorage(va_addr, (prime.handle, aligned_size), None)
  tg_buf = Buffer(device, nbytes, opaque=storage, allocator=alloc)
  return Tensor(UOp.from_buffer(tg_buf, dtypes.uint8))
