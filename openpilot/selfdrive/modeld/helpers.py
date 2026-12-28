import io
import json
import math
import pickle
import struct
import sys
import time
from pathlib import Path

from openpilot.common.hardware import AGNOS
from openpilot.common.hardware.usb import CHESTNUT_USB_PRODUCT, USB_DEVICES_PATH, is_chestnut_usb_id

MODELS_DIR = Path(__file__).resolve().parent / 'models'


def model_path(name: str, chestnut: bool = False):
  prefix = 'big_' if chestnut else ''
  return MODELS_DIR / f'{prefix}{name}_tinygrad.safetensors'


class _StubObject:
  def __init__(self, *args, **kwargs):
    pass
  def __setstate__(self, state):
    pass
  def __setitem__(self, key, value):
    pass


class _MetadataUnpickler(pickle.Unpickler):
  def find_class(self, module: str, name: str):
    if module in ('builtins', 'collections'):
      return super().find_class(module, name)
    return _StubObject

  def persistent_load(self, pid):
    return None


def _read_varint_stream(f) -> int | None:
  val = shift = 0
  while True:
    b = f.read(1)
    if not b:
      return None if shift == 0 else (_ for _ in ()).throw(EOFError())
    byte = b[0]
    val |= (byte & 0x7F) << shift
    if not (byte & 0x80):
      return val
    shift += 7


def _read_onnx_metadata(path: Path) -> dict[str, str]:
  """Read ONNX ModelProto.metadata_props (field 14) in O(1) seeks without loading weights."""
  meta: dict[str, str] = {}
  with open(path, 'rb') as f:
    while True:
      tag = _read_varint_stream(f)
      if tag is None:
        break
      field_num, wire = tag >> 3, tag & 7
      if wire == 0:
        _read_varint_stream(f)
      elif wire == 1:
        f.seek(8, io.SEEK_CUR)
      elif wire == 5:
        f.seek(4, io.SEEK_CUR)
      elif wire == 2:
        length = _read_varint_stream(f)
        if length is None:
          break
        if field_num == 14:
          raw = f.read(length)
          bio = io.BytesIO(raw)
          key = val = ''
          while bio.tell() < len(raw):
            sub_tag = _read_varint_stream(bio)
            if sub_tag is None:
              break
            sf, sw = sub_tag >> 3, sub_tag & 7
            if sw == 2:
              slen = _read_varint_stream(bio)
              assert slen is not None
              sval = bio.read(slen).decode('utf-8', errors='replace')
              if sf == 1:
                key = sval
              elif sf == 2:
                val = sval
            elif sw == 0:
              _read_varint_stream(bio)
            elif sw == 1:
              bio.seek(8, io.SEEK_CUR)
            elif sw == 5:
              bio.seek(4, io.SEEK_CUR)
          if key:
            meta[key] = val
        else:
          f.seek(length, io.SEEK_CUR)
      else:
        break
  return meta


def _extract_metadata_dict(obj: object) -> dict[str, str]:
  if not isinstance(obj, dict):
    return {}
  md = obj.get('metadata', obj)
  if isinstance(md, str):
    try:
      md = json.loads(md)
    except Exception:
      return {}
  if isinstance(md, dict) and isinstance(md.get('metadata'), dict):
    return {str(k): str(v) for k, v in md['metadata'].items()}
  if isinstance(md, dict):
    return {str(k): str(v) for k, v in md.items() if isinstance(v, (str, int, float))}
  return {}


def _read_safetensors_metadata(path: Path) -> dict[str, str]:
  """Read __metadata__ from a tinygrad .safetensors artifact header without loading weights."""
  with open(path, 'rb') as f:
    header = f.read(8)
    if len(header) < 8 or header.startswith(b'version '):
      return {}
    header_len = struct.unpack('<Q', header)[0]
    file_size = path.stat().st_size
    if header_len == 0 or header_len > file_size - 8:
      return {}
    hdr = json.loads(f.read(header_len).decode('utf-8'))
  if isinstance(hdr, dict) and isinstance(hdr.get('__metadata__'), dict):
    return _extract_metadata_dict(hdr['__metadata__'])
  return {}


def read_model_metadata(path: Path) -> dict[str, str]:
  """Read string metadata dict from a compiled tinygrad .safetensors/.pkl or .onnx without GPU/weights."""
  try:
    if not path.is_file() or path.stat().st_size < 16:
      return {}
    if path.suffix == '.onnx':
      return _read_onnx_metadata(path)
    if path.suffix == '.safetensors':
      return _read_safetensors_metadata(path)
    with open(path, 'rb') as f:
      header = f.read(8)
      if header.startswith(b'version '):
        return {}
      opcodes_len = struct.unpack('<q', header)[0]
      file_size = path.stat().st_size
      if 0 < opcodes_len <= file_size - 8:
        opcodes = f.read(opcodes_len)
      else:
        f.seek(0)
        opcodes = f.read()
    obj = _MetadataUnpickler(io.BytesIO(opcodes)).load()
    return _extract_metadata_dict(obj)
  except Exception:
    return {}


def _nav_metadata(path: Path | None, chestnut: bool):
  candidates = [path] if path is not None else [model_path('driving', chestnut)] + ([] if chestnut else [MODELS_DIR / 'driving_supercombo.onnx'])
  return (read_model_metadata(candidate) for candidate in candidates)


def model_nav_mode(path: Path | None = None) -> str:
  """Read which map the small model was trained on from its metadata."""
  return next((meta.get('nav_mode', '') for meta in _nav_metadata(path, False) if meta), '')


def model_nav_heading_half_window(path: Path | None = None, *, chestnut: bool = False) -> float | None:
  """Read nav_heading_half_window (meters) from model metadata, returning None if absent."""
  for meta in _nav_metadata(path, chestnut):
    raw = meta.get('nav_heading_half_window')
    if raw is not None:
      try:
        val = float(raw)
        if math.isfinite(val) and val > 0.0:
          return val
      except ValueError:
        pass
  return None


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
