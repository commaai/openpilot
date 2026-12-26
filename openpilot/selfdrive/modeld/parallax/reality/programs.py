"""The view's net with its programs made, kept in a file. To make them takes five minutes on the small cores, so they come with the code. When those do not fit,
because the net's code, its weights or tinygrad changed, the comma makes its own once, with the car off"""
import functools
import hashlib
import importlib.util
import pickle
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import zstandard

from openpilot.common.hardware import PC
from openpilot.common.hardware.hw import Paths
from openpilot.common.swaglog import cloudlog

WEIGHTS = Path(__file__).with_name('view.npz')
# as vision/sidenet.py. SPLIT_REDUCEOP: else reading a table of more than 32768 rows takes ten times the memory
GPU_ENV = {'DEV': 'QCOM', 'FLOAT16': '1', 'IMAGE': '1', 'NOLOCALS': '1', 'SPLIT_REDUCEOP': '0', 'OPENPILOT_HACKS': '1'}
PART = 4.5   # ms of the chip's work that is handed over at once. A driving net that comes waits for so long at most
HAND_OVER = .8   # ms that it takes to hand over one program and to see its end
FOLDER = Path(Paths.comma_home() if PC else '/data') / 'reality_view'
COMPILE_ALL = RUN_ALL = None   # tinygrad's own functions


@functools.cache
def key() -> str:
  """of this net, its weights and this tinygrad: programs of another key do not fit. No import of tinygrad: the manager asks too"""
  tinygrad = Path(importlib.util.find_spec('tinygrad').origin).parent
  digest = hashlib.sha256(repr(GPU_ENV).encode())
  for p in (WEIGHTS, *(Path(__file__).with_name(name) for name in ('net.py', 'lens.py', 'pose.py')), *sorted(tinygrad.rglob('*.py'))):
    digest.update(p.read_bytes())
  return digest.hexdigest()[:16]


def ready() -> Path:
  """those that come with the code"""
  return WEIGHTS.with_name(f'programs_{key()}.pkl.zst')


def own() -> Path:
  """those that this comma made"""
  return FOLDER / f'{key()}.pkl'


def file() -> Path | None:
  """the programs that fit, None: they have to be made"""
  for path in (ready(), own()):
    if path.exists():
      with open(path, 'rb') as f:
        if not f.read(7) == b'version':   # git LFS did not bring the file, only the note that stands for it
          return path
  return None


def missing() -> bool:
  """there are weights, but their programs have not been made yet. The manager asks: no error may get to it"""
  try:
    return WEIGHTS.exists() and file() is None
  except Exception:
    cloudlog.exception("reality view cannot tell whether its programs are there")
    return False


def in_parts(parts, stage):
  """from now on tinygrad hands the graphics chip a net's programs in parts, not all of them at once: in between the chip is free for others.
  parts: how many programs in a row go together, for each stage of the view. stage(): the one that is made now"""
  from tinygrad.engine import jit

  def compile_parts(linear, *args, **kwargs):
    sizes = parts.get(stage(), [])
    ends = np.cumsum(sizes if sum(sizes) == len(linear.src) else [1] * len(linear.src)).tolist()
    return linear.replace(src=tuple(done for a, b in zip([0, *ends], ends, strict=False)
                                    for done in COMPILE_ALL(linear.replace(src=linear.src[a:b]), *args, **kwargs).src))
  global COMPILE_ALL
  COMPILE_ALL = COMPILE_ALL or jit.compile_linear
  jit.compile_linear = compile_parts


def in_turns(view, turn):
  """from now on each part that in_parts has made runs inside of turn(its stage, its place in it)"""
  from tinygrad.engine import jit
  global RUN_ALL
  RUN_ALL, cut = RUN_ALL or jit.run_linear, {}

  def run_each(linear, *args, **kwargs):
    if id(linear) not in cut:
      cut[id(linear)] = linear, [linear.replace(src=(call,)) for call in linear.src]
    for i, one in enumerate(cut[id(linear)][1]):
      with turn((view.stage, i)):
        RUN_ALL(one, *args, **kwargs)
  jit.run_linear = run_each


def together(ms, most):
  """how many programs in a row make each part: as many as take up to most ms"""
  parts, full = [], np.inf
  for x in ms:
    if full + x > most:
      parts.append(0)
      full = 0.
    parts[-1] += 1
    full += x
  return parts


def measured(new_view, synchronize, parts):
  """-> a view with its programs made in these parts. It notes how long each part takes: while the car drives that cannot be seen, others use the chip too"""
  view = new_view()

  @contextmanager
  def turn(name):
    synchronize()
    start = time.monotonic()
    yield
    synchronize()
    view.ms[name] = min((time.monotonic() - start) * 1e3, view.ms.get(name, 1e3))
  in_parts(parts, lambda: view.stage)
  in_turns(view, turn)
  view.warm_up()
  view.ms.clear()
  for _ in range(3):
    view.warm_up(1)
  return view


def make(new_view, synchronize):
  """each program by itself first, to see how long it takes, then the short ones together"""
  each = {}
  for (stage, _), ms in measured(new_view, synchronize, {}).ms.items():   # in the order in which they ran
    each.setdefault(stage, []).append(max(ms - HAND_OVER, 0.))
  view = measured(new_view, synchronize, {stage: together(ms, PART) for stage, ms in each.items()})
  FOLDER.mkdir(parents=True, exist_ok=True)
  new = own().with_suffix('.new')
  with open(new, 'wb') as f:
    pickle.dump(view, f)
  if own().exists():   # it came from elsewhere meanwhile, and is perhaps being read
    new.unlink()
  else:
    new.replace(own())


def share_scratch(view):
  """tinygrad gives each jit its own memory for what lies between its programs. The view's stages run one after the other, so one piece is enough"""
  from tinygrad.device import Buffer
  from tinygrad.dtype import dtypes
  from tinygrad.uop.ops import Ops, UOp
  jits = [stage.captured for stage in view.stages.values()]
  scratch = [[u for u in jit._linear.toposort() if u.op is Ops.ALLOC and u.arg.name is None] for jit in jits]
  sizes = [sum(u.nbytes() for u in own) for own in scratch]
  one = Buffer(jits[0]._externs[0].device, max(sizes)).allocate()
  for jit, own in zip(jits, scratch, strict=True):
    start, inputs, names, parts = 0, len(jit.expected_input_info) + len(jit._externs), {}, []
    for u in own:
      assert u.dtype == dtypes.int8
      parts.append(UOp.from_buffer(one.view(u.nbytes(), start), dtypes.int8))
      names[u] = parts[-1].as_extern(inputs + len(names))
      start += u.nbytes()
    jit._linear = jit._linear.substitute(names, walk=True)
    jit._externs += tuple(parts)


def load():
  path = file()
  with open(path, 'rb') as f:
    view = pickle.load(zstandard.ZstdDecompressor().stream_reader(f) if path.suffix == '.zst' else f)
  for p in (*FOLDER.glob('*.pkl'), *FOLDER.glob('*.new')):   # of older nets, 70 MB each
    if p != own():
      p.unlink(missing_ok=True)
  share_scratch(view)
  view.forget()   # tinygrad: a loaded memory does not fit the programs, a new one does
  return view
