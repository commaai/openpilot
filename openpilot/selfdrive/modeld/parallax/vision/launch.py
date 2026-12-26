"""One launch for the upload, the warp and the big model on a Chestnut.

Over USB each launch of a tinygrad program costs about 20 small transfers (2.5 to 5 ms) before the GPU starts, whatever the program does. Upload, warp
and model were three launches in a row. Here their kernels are in one queue program, and the GPU starts the warp when the last piece of the pictures is
there. compile_launch.py makes the file with this program."""
import io
import pickle
import struct
from collections.abc import Callable, Mapping
from pathlib import Path
from unittest import mock

from tinygrad.codegen.compile import lower_and_compile
from tinygrad.dtype import truncate
from tinygrad.engine.jit import CapturedJit
from tinygrad.runtime.support import hcq2
from tinygrad.runtime.support.hcq2 import unwrap_view
from tinygrad.tensor import Tensor
from tinygrad.uop.ops import Ops, PatternMatcher, UOp, UPat

from openpilot.selfdrive.modeld.parallax.vision.cache_clear import clear_caches_when_idle


# For the first run of a launch. tinygrad then writes each address in its commands to the Chestnut by itself, 3,700 small USB transfers for the big model.
# These rules come before its own ones: the addresses go into a copy in our memory first, and from there in one piece, while the driver waits.
def write_all(ctx, place, blob):
  base, start = unwrap_view(place)
  if start == 0 and len(blob.arg) == base.buffer.nbytes:
    vars(ctx).setdefault('contents', {})[base] = bytearray(blob.arg)  # all of its content is known from here on
  return hcq2._write_host(place, [(0, blob.arg)])


def write_words(ctx, place, offsets, words):
  base, start = unwrap_view(place)
  content = vars(ctx).get('contents', {}).get(base)
  if content is None:
    return hcq2.fold_words(place, offsets, words)
  size = words.src[0].dtype.itemsize
  at = [start + offset.val * size for offset in offsets.src]
  for first, word in zip(at, words.src, strict=True):
    content[first:first + size] = struct.pack(word.dtype.fmt, truncate[word.dtype](word.val))
  first, last = min(at) // 4 * 4, max(at) + size
  base.buffer.ensure_allocated().host.view(fmt='B')[first:last] = bytes(content[first:last])
  return UOp(Ops.NOOP)


ONE_PIECE = PatternMatcher([
  (UPat(name='place').store(UPat(Ops.BINARY, name='blob').or_bitcasted()), write_all),
  (UPat(name='place').index(UPat(Ops.STACK, src=UPat.cvar(), name='offsets')).store(UPat(Ops.STACK, src=UPat.cvar().or_casted(), name='words')), write_words),
  (UPat(name='place').index(UPat.cvar('offset')).store(UPat.cvar().or_casted('word')),
   lambda ctx, place, offset, word: write_words(ctx, place, UOp.stack(offset), UOp.stack(word))),
]) + hcq2.pm_resolve_link


def addresses_in_one_piece():
  return mock.patch.object(hcq2, 'pm_resolve_link', ONE_PIECE)


def launch_path(cam_w: int, cam_h: int) -> Path:
  return Path(__file__).with_name(f'big_launch_{cam_w}x{cam_h}_tinygrad.pkl')


def one_launch(path: Path, run_model, offsets: Mapping[str, int], buffers: Mapping[str, Tensor], state_pairs: Mapping[str, str]) -> list[Callable[[], None]]:
  """Two launches, one for each order of the state buffers. They change places every frame (#39534), and tinygrad sends a changed address to the
  Chestnut again, word by word. A buffer always has the same address in a launch, so nothing is sent again.
  run_model: the big model, the file names the places of the weights in its memory. offsets: the byte where each input starts in the upload."""
  weights = next(u.buffer._base for u in run_model.captured._externs if u.buffer._base is not None)
  unpickler = pickle.Unpickler(io.BytesIO(path.read_bytes()))
  unpickler.persistent_load = lambda place: weights.view(*place)
  program = unpickler.load()
  if program['offsets'] != dict(offsets):
    raise ValueError(f"the inputs lie at {dict(offsets)}, the program reads them at {program['offsets']}")
  linear = clear_caches_when_idle(lower_and_compile(program['linear']))
  other = dict(state_pairs) | {next_name: name for name, next_name in state_pairs.items()}
  orders = [tuple(buffers[names.get(place, place)].uop.base if isinstance(place, str) else place for place in program['places']) for names in ({}, other)]
  jits = [CapturedJit(None, linear, order, [], [], {}) for order in orders]
  return [lambda jit=jit: jit([], {}) for jit in jits]
