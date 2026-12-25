import sys
import time
from pathlib import Path

from openpilot.common.hardware import AGNOS
from openpilot.common.hardware.usb import (
  CHESTNUT_USB_PRODUCT,
  USB_DEVICES_PATH,
  cable_connected,
  is_chestnut_usb_id,
  other_usb_device_connected,
  usb_host_connected,
)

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

def chestnut_connected(present: bool, cable: bool, host: bool, other_device: bool) -> bool:
  # The cable shows up before the ASM2464 enumerates, so a bare cable is still a chestnut
  # on its way. A keyboard, controller, or drive has already enumerated as something else,
  # and a USB host is a PC on the port. modeld must not wait 10s on those.
  return present or (cable and not host and not other_device)

def use_chestnut_model() -> bool:
  return chestnut_compiled() and chestnut_connected(
    chestnut_present(), cable_connected(), usb_host_connected(), other_usb_device_connected())
