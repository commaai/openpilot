import ctypes
import sys
import time
from pathlib import Path
from typing import cast

from openpilot.common.hardware import AGNOS
from openpilot.common.hardware.usb import CHESTNUT_USB_PRODUCT, USB_DEVICES_PATH, is_chestnut_usb_id
from openpilot.common.swaglog import cloudlog

MODELS_DIR = Path(__file__).resolve().parent / 'models'


def model_path(name: str, chestnut: bool = False):
  prefix = 'big_' if chestnut else ''
  return MODELS_DIR / f'{prefix}{name}_tinygrad.safetensors'

def load_model(name: str, chestnut: bool = False):
  from tinygrad import Context
  device = 'USB+AMD:LLVM' if chestnut else 'QCOM:IR3' if AGNOS else 'METAL' if sys.platform == 'darwin' else 'CPU:LLVM'
  with Context(DEV=device):
    from tinygrad_repo.examples.openpilot.helpers import load_artifact, retarget
    artifact = load_artifact(model_path(name, chestnut))
    if chestnut:
      retarget(artifact['run'])
    return artifact

def chestnut_present() -> bool:
  for d in USB_DEVICES_PATH.glob("*"):
    try:
      usb_id = (int((d / "idVendor").read_text(), 16), int((d / "idProduct").read_text(), 16))
      product = (d / "product").read_text().strip()
      if is_chestnut_usb_id(*usb_id) and product == CHESTNUT_USB_PRODUCT:
        return True
    except Exception:
      pass
  return False

def wait_for_chestnut(timeout: float = 10.) -> None:
  # the cable is detected before chestnut enumerates
  st = time.monotonic()
  while not chestnut_present():
    if time.monotonic() - st > timeout:
      raise TimeoutError("chestnut did not enumerate")
    time.sleep(0.1)

def chestnut_compiled() -> bool:
  path = model_path('driving', chestnut=True)
  # the big model is only built for releases, in a dev checkout it's a git LFS pointer
  return path.is_file() and path.stat().st_size > 1024 and all(
    model_path(f'driving_warp_{size}', chestnut=True).is_file() for size in ('1344x760', '1928x1208'))

def reset_chestnut(dev) -> bool:
  from tinygrad.codegen.hcq2 import to_name
  from tinygrad.device import Buffer, Compiled
  from tinygrad.runtime.autogen import libusb
  from tinygrad.runtime.support.usb import USB3

  err = int(dev.error_state.host.view(fmt='q')[0])
  if err in (libusb.LIBUSB_TRANSFER_NO_DEVICE, libusb.LIBUSB_ERROR_NO_DEVICE) or not chestnut_present():
    return False

  host = Compiled.link_bufs.get(to_name(dev.device, "usb_host"))
  if host is None:
    return False
  host_buf = cast(Buffer, host)

  handle = dev.iface.pci_dev.usb.usb.handle
  ctx = USB3.ctx()
  xfers = [ctypes.cast(int(p), ctypes.POINTER(libusb.struct_libusb_transfer)) for p in host_buf.host.view(fmt='Q')[3:5] if p]

  # Cancel any still-pending async bulk transfers before resetting SRAM
  pending = [xp for xp in xfers if xp.contents.status == 0xff]
  canceled, not_found = [], []
  for xp in pending:
    rc = libusb.libusb_cancel_transfer(xp)
    if rc == libusb.LIBUSB_ERROR_NO_DEVICE:
      return False
    if rc == libusb.LIBUSB_ERROR_NOT_FOUND:
      not_found.append(xp)
    elif rc < 0:
      cloudlog.error(f"chestnut cancel_transfer failed: {rc}")
      return False
    else:
      canceled.append(xp)
  if pending:
    tv = libusb.struct_timeval(tv_sec=0, tv_usec=0)
    deadline = time.monotonic() + 0.1
    while True:
      rc = libusb.libusb_handle_events_timeout(ctx, ctypes.pointer(tv))
      if rc == libusb.LIBUSB_ERROR_INTERRUPTED:
        if time.monotonic() >= deadline:
          cloudlog.error("chestnut handle_events interrupted until timeout")
          return False
        continue
      if rc < 0:
        cloudlog.error(f"chestnut handle_events failed: {rc}")
        return False
      if not any(xp.contents.status == 0xff for xp in canceled):
        break
      if time.monotonic() >= deadline:
        cloudlog.error("chestnut transfer still pending after cancel")
        return False
      time.sleep(0.001)
    # Failed libusb_submit_transfer leaves status=0xff with nothing queued in libusb
    for xp in not_found:
      if xp.contents.status == 0xff:
        xp.contents.status = 0

  # Clear halt on bulk endpoints before usb_reset writes SRAM over bulk OUT 0x02
  for ep in (0x02, 0x81):
    rc = libusb.libusb_clear_halt(handle, ep)
    if rc < 0:
      cloudlog.warning(f"chestnut clear_halt({ep:#x}) failed: {rc}")
      if rc == libusb.LIBUSB_ERROR_NO_DEVICE:
        return False

  # Reset GPU rings/timelines, clear error_state, and reset USB SRAM/fence/transfers
  dev.iface._collect_interrupts(reset=True)
  if int(dev.error_state.host.view(fmt='q')[0]) != 0:
    return False

  # Clear usb_go in case the failure happened after arming a copyout
  go = Compiled.link_bufs.get(to_name(dev.device, "usb_go"))
  if go is not None:
    cast(Buffer, go).host.view(0, 4)[:] = bytes(4)
  return True
