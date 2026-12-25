import sys
import time
from pathlib import Path

from openpilot.common.hardware import AGNOS
from openpilot.common.hardware.usb import CHESTNUT_USB_PRODUCT, USB_DEVICES_PATH, is_chestnut_usb_id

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

def chestnut_after_load(loaded: bool, already_retried: bool) -> tuple[bool, bool]:
  # ChestnutActive false is what raises bigModelFailed. The first failed load
  # still has to set it, or that drive only shows commIssue and mtbf counts
  # the miss against the four. One onroad cycle retries a crank that cut power.
  if loaded:
    return True, False
  return False, not already_retried
