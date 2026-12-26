"""One launch for the upload, the warp and the big model on a Chestnut.

Over USB each launch of a tinygrad program costs about 20 small transfers (2.5 to 5 ms) before the GPU starts, whatever the program does. Upload, warp
and model were three launches in a row. Here their kernels are in one queue program, and the GPU starts the warp when the last piece of the pictures is
there. compile_launch.py makes the file with this program."""
import io
import pickle
from collections.abc import Callable, Mapping
from pathlib import Path

from tinygrad.codegen.compile import lower_and_compile
from tinygrad.engine.jit import CapturedJit
from tinygrad.tensor import Tensor

from openpilot.selfdrive.modeld.parallax.vision.cache_clear import clear_caches_when_idle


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
